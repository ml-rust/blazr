//! Shared application state: model registries, inflight-token budget, and
//! per-request slot bookkeeping.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use tokio::sync::RwLock;

use crate::config::resolve::resolve_reasoning_format;
use crate::config::{FileConfig, LiveConfig, ReasoningFormat};
use crate::engine::load::gate::LoadGates;
use crate::engine::{Executor, GrammarCache, Scheduler, SlotManager};

use super::budget::{BudgetPermit, TokenBudget};
use super::route::{Route, Serving};

/// The runtime and device the server loads every model onto.
pub use crate::runtime::{ServerDevice, ServerRuntime};

/// Standalone vision embedder (SigLIP/CLIP) keyed by model name.
pub type VisionEmbedder = boostr::model::vision::ImageEmbedder<ServerRuntime>;

/// Standalone cross-encoder reranker keyed by model name.
pub type Reranker = boostr::model::RerankerPipeline<ServerRuntime>;

/// Standalone ASR bundle (Whisper or Moonshine v2) keyed by model name.
#[cfg(feature = "audio")]
pub type ServerAsrBundle = crate::loader::AsrBundle<ServerRuntime>;

/// Standalone TTS bundle keyed by model name.
#[cfg(feature = "audio")]
pub type TtsBundle = voxr::TtsBundle;

/// Shared application state
pub struct AppState {
    pub scheduler: Arc<Scheduler<ServerRuntime>>,
    pub metrics_handle: metrics_exporter_prometheus::PrometheusHandle,
    /// The user config file, swapped whole on each hot reload. Requests
    /// read their live defaults from it.
    pub live_config: Arc<LiveConfig>,
    /// `--reasoning-format`. Wins over `server.reasoning_format`.
    reasoning_format_flag: Option<ReasoningFormat>,
    /// In-flight token budget (prompt + estimated decode tokens). 0 is unlimited.
    pub budget: Arc<TokenBudget>,
    /// Compiled constraint DFAs, shared by every model and request.
    pub grammar_cache: Arc<GrammarCache>,
    /// Inference slot manager
    pub slot_manager: SlotManager,
    /// The executors loaded at start and their batching schedulers.
    pub serving: Serving,
    /// Standalone vision embedders (SigLIP/CLIP) keyed by model name, used by
    /// `/v1/embeddings` for image inputs. Populated at server startup from CLI
    /// or config.
    pub vision_embedders: Arc<RwLock<HashMap<String, Arc<VisionEmbedder>>>>,
    /// Source directory each vision embedder was loaded from, keyed by model
    /// name. Recorded at registration time so `/v1/models`, `/api/tags` and
    /// `/api/ps` can report it without the loader itself keeping a path.
    pub(super) vision_paths: Arc<RwLock<HashMap<String, PathBuf>>>,
    /// Cross-encoder rerankers loaded on demand from GGUF, keyed by model name.
    /// `Some(r)` holds a loaded reranker; `None` caches that the GGUF has no
    /// classifier head so later requests skip probing disk.
    pub rerankers: Arc<RwLock<HashMap<String, Option<Arc<Reranker>>>>>,
    /// Per-model single-flight gates for on-demand reranker loads.
    pub(crate) reranker_loads: LoadGates,
    /// Standalone ASR bundles keyed by model name, used by
    /// `/v1/audio/transcriptions`. Populated at server startup from `--asr-model`.
    #[cfg(feature = "audio")]
    pub asr_models: Arc<RwLock<HashMap<String, Arc<ServerAsrBundle>>>>,
    /// Source directory each ASR bundle was loaded from, keyed by model name.
    #[cfg(feature = "audio")]
    pub(super) asr_paths: Arc<RwLock<HashMap<String, PathBuf>>>,
    /// Standalone TTS bundles keyed by model name, used by `/v1/audio/speech`.
    /// Populated at server startup from `--tts-model`.
    #[cfg(feature = "audio")]
    pub tts_models: Arc<RwLock<HashMap<String, Arc<TtsBundle>>>>,
    /// Source directory each TTS bundle was loaded from, keyed by model name.
    #[cfg(feature = "audio")]
    pub(super) tts_paths: Arc<RwLock<HashMap<String, PathBuf>>>,
    /// Directory searched first for Kokoro voice files when the request
    /// names a bare voice ID (e.g. `af_alloy`): `--voice-dir`, else
    /// `$BLAZR_VOICE_DIR`. The model directory's `voices/` comes after it.
    pub voice_dir: Option<PathBuf>,
}

impl AppState {
    pub fn new(
        scheduler: Arc<Scheduler<ServerRuntime>>,
        metrics_handle: metrics_exporter_prometheus::PrometheusHandle,
    ) -> Self {
        Self {
            scheduler,
            metrics_handle,
            live_config: Arc::new(LiveConfig::default()),
            reasoning_format_flag: None,
            budget: TokenBudget::new(0),
            grammar_cache: Arc::new(GrammarCache::default()),
            slot_manager: SlotManager::new(0), // unlimited by default
            serving: Serving::OnDemand,
            vision_embedders: Arc::new(RwLock::new(HashMap::new())),
            vision_paths: Arc::new(RwLock::new(HashMap::new())),
            rerankers: Arc::new(RwLock::new(HashMap::new())),
            reranker_loads: LoadGates::default(),
            #[cfg(feature = "audio")]
            asr_models: Arc::new(RwLock::new(HashMap::new())),
            #[cfg(feature = "audio")]
            asr_paths: Arc::new(RwLock::new(HashMap::new())),
            #[cfg(feature = "audio")]
            tts_models: Arc::new(RwLock::new(HashMap::new())),
            #[cfg(feature = "audio")]
            tts_paths: Arc::new(RwLock::new(HashMap::new())),
            voice_dir: None,
        }
    }

    /// Serve from `live` and keep `--reasoning-format` over it.
    pub fn with_live_config(
        mut self,
        live: Arc<LiveConfig>,
        reasoning_format_flag: Option<ReasoningFormat>,
    ) -> Self {
        self.live_config = live;
        self.reasoning_format_flag = reasoning_format_flag;
        self
    }

    /// The current user config. One request holds one snapshot.
    pub fn config(&self) -> Arc<FileConfig> {
        self.live_config.snapshot()
    }

    /// The [`ReasoningFormat`] for a chat request that sets none:
    /// `--reasoning-format`, then the live `server.reasoning_format`.
    pub fn reasoning_format(&self) -> ReasoningFormat {
        resolve_reasoning_format(self.reasoning_format_flag, &self.config().server)
    }

    /// Attach a voice directory (see [`AppState::voice_dir`]). Fluent builder
    /// for server startup.
    pub fn with_voice_dir(mut self, dir: Option<PathBuf>) -> Self {
        self.voice_dir = dir;
        self
    }

    /// Register a vision embedder under `model_name`, recording the
    /// directory it was loaded from for the model-listing endpoints.
    pub async fn register_vision_embedder(
        &self,
        model_name: String,
        embedder: Arc<VisionEmbedder>,
        path: PathBuf,
    ) {
        self.vision_embedders
            .write()
            .await
            .insert(model_name.clone(), embedder);
        self.vision_paths.write().await.insert(model_name, path);
    }

    /// Look up a vision embedder by model name.
    pub async fn vision_embedder(&self, model_name: &str) -> Option<Arc<VisionEmbedder>> {
        self.vision_embedders.read().await.get(model_name).cloned()
    }

    /// Cache a cross-encoder reranker under `model_name`.
    pub async fn register_reranker(&self, model_name: String, reranker: Arc<Reranker>) {
        self.rerankers
            .write()
            .await
            .insert(model_name, Some(reranker));
    }

    /// Record that `model_name` resolved to a GGUF without a classifier head.
    pub async fn register_reranker_absent(&self, model_name: String) {
        self.rerankers.write().await.insert(model_name, None);
    }

    /// Look up a cached cross-encoder reranker entry by model name.
    /// Returns `None` if unprobed, `Some(None)` if probed with no classifier
    /// head, or `Some(Some(r))` if loaded.
    pub async fn reranker(&self, model_name: &str) -> Option<Option<Arc<Reranker>>> {
        self.rerankers.read().await.get(model_name).cloned()
    }

    /// Register an ASR bundle under `model_name`, recording the
    /// directory it was loaded from for the model-listing endpoints.
    #[cfg(feature = "audio")]
    pub async fn register_asr_model(
        &self,
        model_name: String,
        bundle: Arc<ServerAsrBundle>,
        path: PathBuf,
    ) {
        self.asr_models
            .write()
            .await
            .insert(model_name.clone(), bundle);
        self.asr_paths.write().await.insert(model_name, path);
    }

    /// Look up an ASR bundle by model name.
    #[cfg(feature = "audio")]
    pub async fn asr_model(&self, model_name: &str) -> Option<Arc<ServerAsrBundle>> {
        self.asr_models.read().await.get(model_name).cloned()
    }

    /// Register a TTS bundle under `model_name`, recording the directory it
    /// was loaded from for the model-listing endpoints.
    #[cfg(feature = "audio")]
    pub async fn register_tts_model(
        &self,
        model_name: String,
        bundle: Arc<TtsBundle>,
        path: PathBuf,
    ) {
        self.tts_models
            .write()
            .await
            .insert(model_name.clone(), bundle);
        self.tts_paths.write().await.insert(model_name, path);
    }

    /// Look up a TTS bundle by model name.
    #[cfg(feature = "audio")]
    pub async fn tts_model(&self, model_name: &str) -> Option<Arc<TtsBundle>> {
        self.tts_models.read().await.get(model_name).cloned()
    }

    /// The directory a TTS model was loaded from, by model name.
    #[cfg(feature = "audio")]
    pub async fn tts_path(&self, model_name: &str) -> Option<PathBuf> {
        self.tts_paths.read().await.get(model_name).cloned()
    }

    /// Limit the tokens in flight to `max`. 0 is unlimited.
    pub fn with_max_inflight_tokens(mut self, max: usize) -> Self {
        self.budget = TokenBudget::new(max);
        self
    }

    /// Serve the start model from `serving`.
    pub fn with_serving(mut self, serving: Serving) -> Self {
        self.serving = serving;
        self
    }

    /// The executor and scheduler for a request `executor` resolved to.
    pub fn route(&self, executor: Arc<Executor<ServerRuntime>>, prompt_tokens: &[u32]) -> Route {
        self.serving.route(executor, prompt_tokens)
    }

    /// Try to admit a request with the given token budget.
    /// Returns `None`, and reserves nothing, if the budget would be exceeded.
    /// The permit releases the tokens when dropped.
    pub fn try_admit(&self, tokens: usize) -> Option<BudgetPermit> {
        self.budget.try_admit(tokens)
    }
}

/// An [`AppState`] whose scheduler searches `dir` for models, for the
/// server tests. It holds a device handle only. No model loads.
#[cfg(test)]
pub(crate) fn test_state(dir: &std::path::Path) -> AppState {
    #[cfg(feature = "cuda")]
    let device = boostr::CudaDevice::new(0);
    #[cfg(all(feature = "wgpu", not(feature = "cuda")))]
    let device = boostr::runtime::wgpu::WgpuDevice::new(0);
    #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
    let device = boostr::CpuDevice::new();
    let scheduler = Arc::new(Scheduler::<ServerRuntime>::new(dir.to_path_buf(), device));
    let metrics_handle = metrics_exporter_prometheus::PrometheusBuilder::new()
        .build_recorder()
        .handle();
    AppState::new(scheduler, metrics_handle)
}
