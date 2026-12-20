//! One single-sequence generation, owned, ready to move to its decode thread.
//!
//! The job builds its stream on the thread that pumps it. The stream's
//! prefill reads the job's channel before each prompt chunk, so a reader
//! that drops its receiver stops the prefill at the next chunk boundary.

use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use tokio::sync::mpsc;

use boostr::{DType, Runtime};

use crate::config::GenerationConfig;

use super::super::executor::{EngineClient, Executor};
use super::super::types::PrefillCancel;
use super::decode_output::{forward_tokens, DecodeOutput};

/// A test hook that runs on the decode thread after each engine item.
#[cfg(test)]
pub(crate) type StepHook = Arc<dyn Fn(usize) + Send + Sync>;

/// A test hook that runs on the decode thread before each prefill chunk.
#[cfg(test)]
pub(crate) type PrefillHook = Arc<dyn Fn() + Send + Sync>;

/// The inputs a generation path takes beside the prompt ids.
pub(in crate::engine::executors) enum DecodeMedia {
    /// Text only: `Executor::generate`.
    Text,
    /// Images and audio: `Executor::generate_multimodal`.
    Multimodal {
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<f32>>,
    },
    /// Images through the vision tower: `Executor::generate_with_images`.
    Images { images: Vec<Vec<u8>> },
}

/// One generation, owned, ready to move to its decode thread.
pub(crate) struct DecodeJob<R: Runtime<DType = DType>> {
    pub(in crate::engine::executors) executor: Arc<Executor<R>>,
    pub(in crate::engine::executors) prompt: Vec<u32>,
    pub(in crate::engine::executors) config: GenerationConfig,
    pub(in crate::engine::executors) media: DecodeMedia,
    /// How long a send waits for room. `None` waits without limit.
    pub(in crate::engine::executors) idle: Option<Duration>,
    #[cfg(test)]
    pub(in crate::engine::executors) on_step: Option<StepHook>,
    #[cfg(test)]
    pub(in crate::engine::executors) on_prefill: Option<PrefillHook>,
}

impl<R> DecodeJob<R>
where
    R: Runtime<DType = DType>,
    R::Client: EngineClient<R>,
{
    /// A text generation of `prompt`.
    pub(crate) fn text(
        executor: Arc<Executor<R>>,
        prompt: Vec<u32>,
        config: GenerationConfig,
    ) -> Self {
        Self::new(executor, prompt, config, DecodeMedia::Text)
    }

    /// A generation of `prompt` with `images` and `audio` through the
    /// model's own encoders.
    pub(crate) fn multimodal(
        executor: Arc<Executor<R>>,
        prompt: Vec<u32>,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<f32>>,
        config: GenerationConfig,
    ) -> Self {
        let media = DecodeMedia::Multimodal { images, audio };
        Self::new(executor, prompt, config, media)
    }

    /// A generation of `prompt` with `images` through the vision tower.
    pub(crate) fn images(
        executor: Arc<Executor<R>>,
        prompt: Vec<u32>,
        images: Vec<Vec<u8>>,
        config: GenerationConfig,
    ) -> Self {
        Self::new(executor, prompt, config, DecodeMedia::Images { images })
    }

    fn new(
        executor: Arc<Executor<R>>,
        prompt: Vec<u32>,
        config: GenerationConfig,
        media: DecodeMedia,
    ) -> Self {
        let secs = executor.config().inference.decode_idle_timeout_secs;
        Self {
            executor,
            prompt,
            config,
            media,
            idle: (secs > 0).then(|| Duration::from_secs(secs)),
            #[cfg(test)]
            on_step: None,
            #[cfg(test)]
            on_prefill: None,
        }
    }

    /// Run `hook` on the decode thread after each engine item.
    #[cfg(test)]
    pub(crate) fn with_step_hook(mut self, hook: StepHook) -> Self {
        self.on_step = Some(hook);
        self
    }

    /// Run `hook` on the decode thread before each prefill chunk.
    #[cfg(test)]
    pub(crate) fn with_prefill_hook(mut self, hook: PrefillHook) -> Self {
        self.on_prefill = Some(hook);
        self
    }

    /// Replace the idle timeout the executor config set.
    #[cfg(test)]
    pub(crate) fn with_idle_timeout(mut self, idle: Option<Duration>) -> Self {
        self.idle = idle;
        self
    }

    /// Check whether this job can run on the single-sequence CUDA graph path.
    #[cfg(feature = "cuda")]
    fn can_use_cuda_graph(
        cuda_exec: &Executor<boostr::CudaRuntime>,
        config: &GenerationConfig,
        media: &DecodeMedia,
    ) -> bool {
        let Ok(model) = cuda_exec.model() else {
            return false;
        };
        let inf = &cuda_exec.config().inference;
        let (is_text, is_images) = match media {
            DecodeMedia::Text => (true, false),
            DecodeMedia::Images { .. } => (false, true),
            DecodeMedia::Multimodal { .. } => (false, false),
        };
        is_cuda_graph_eligible(
            inf.graphs,
            inf.max_batch_size,
            inf.paged_attention,
            config,
            is_text,
            is_images,
            model.needs_gdn_state(),
            model.supports_gdn_graph_mode(),
            model.supports_mrope_graph_mode(),
            model.supports_hybrid_rows(),
            model.needs_ssm_state(),
        )
    }

    /// Build the stream and forward it through `out` to `tx`, on the thread
    /// that calls this.
    ///
    /// The prefill stops at its next chunk once `tx`'s receiver is gone.
    pub(in crate::engine::executors) async fn pump<O: DecodeOutput>(
        self,
        out: &mut O,
        tx: &mpsc::Sender<O::Item>,
    ) {
        #[cfg(test)]
        let hook = self.on_step.clone();
        let on_step = move |step: usize| {
            #[cfg(test)]
            if let Some(hook) = &hook {
                hook(step);
            }
            let _ = step;
        };
        #[cfg(test)]
        let before_chunk = self.on_prefill.clone();
        let left = move || {
            #[cfg(test)]
            if let Some(hook) = &before_chunk {
                hook();
            }
            tx.is_closed()
        };
        let cancel = PrefillCancel::when(&left);
        let Self {
            executor,
            prompt,
            config,
            media,
            idle,
            ..
        } = self;
        #[cfg(feature = "cuda")]
        if let Some(cuda_exec) =
            (&*executor as &dyn std::any::Any).downcast_ref::<Executor<boostr::CudaRuntime>>()
        {
            if Self::can_use_cuda_graph(cuda_exec, &config, &media) {
                let graph_stream = match &media {
                    DecodeMedia::Text => cuda_exec.try_generate_with_graphs(&prompt, &config),
                    DecodeMedia::Images { images } => {
                        cuda_exec.try_generate_with_graphs_images(&prompt, images, &config)
                    }
                    DecodeMedia::Multimodal { .. } => None,
                };
                if let Some(stream) = graph_stream {
                    forward_tokens(stream, out, tx, idle, on_step).await;
                    return;
                }
            }
        }
        let stream = match &media {
            DecodeMedia::Text => executor
                .generate_cancellable(&prompt, &config, cancel)
                .boxed_local(),
            DecodeMedia::Multimodal { images, audio } => executor
                .generate_multimodal_cancellable(&prompt, images, audio, &config, cancel)
                .boxed_local(),
            DecodeMedia::Images { images } => executor
                .generate_with_images_cancellable(&prompt, images, &config, cancel)
                .boxed_local(),
        };
        forward_tokens(stream, out, tx, idle, on_step).await;
    }
}

/// Pure predicate checking whether a single-sequence request satisfies CUDA
/// graph capture/replay preconditions.
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(super) fn is_cuda_graph_eligible(
    graphs_enabled: bool,
    max_batch_size: usize,
    paged_attention: bool,
    gen_config: &GenerationConfig,
    is_text: bool,
    is_images: bool,
    needs_gdn_state: bool,
    supports_gdn_graph_mode: bool,
    supports_mrope_graph_mode: bool,
    supports_hybrid_rows: bool,
    needs_ssm_state: bool,
) -> bool {
    if !graphs_enabled || max_batch_size != 1 || paged_attention {
        return false;
    }
    if !gen_config.is_greedy()
        || gen_config.has_penalties()
        || gen_config.constraint.is_some()
        || gen_config.logprobs
        || !gen_config.logit_bias.is_empty()
    {
        return false;
    }
    let model_ok = (needs_gdn_state && supports_gdn_graph_mode)
        || supports_mrope_graph_mode
        || (!needs_gdn_state && !supports_hybrid_rows && !needs_ssm_state);
    if !model_ok {
        return false;
    }
    if is_text {
        return true;
    }
    if is_images {
        return (needs_gdn_state && supports_gdn_graph_mode) || supports_mrope_graph_mode;
    }
    false
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    use anyhow::Result;

    use super::*;
    use crate::engine::blocking_stream::{stream_on_decode_thread, DECODE_CHANNEL_CAPACITY};
    use crate::engine::decode_stream::decode_output::RawTokens;
    use crate::engine::requests::batch_test_rig::{greedy, POOL, SEED};
    use crate::engine::test_support::{free_pool_blocks, seeded_executor, WAIT_LIMIT};

    /// Chunks of two over a nine-token prompt. The receiver drops before
    /// the second chunk, so one chunk runs, nothing is sent, and the KV
    /// lease returns its blocks.
    #[tokio::test]
    async fn a_receiver_dropped_mid_prefill_stops_it_at_the_next_chunk() -> Result<()> {
        let mut exec = seeded_executor(SEED, Some(POOL))?;
        exec.config.inference.prefill_chunk_size = 2;
        let exec = Arc::new(exec);
        let (tx, rx) = mpsc::channel(DECODE_CHANNEL_CAPACITY);
        let reads = Arc::new(AtomicUsize::new(0));
        let hook: PrefillHook = {
            let (reads, held) = (Arc::clone(&reads), Mutex::new(Some(rx)));
            Arc::new(move || {
                if reads.fetch_add(1, Ordering::SeqCst) == 1 {
                    if let Ok(mut held) = held.lock() {
                        drop(held.take());
                    }
                }
            })
        };
        let steps = Arc::new(AtomicUsize::new(0));
        let on_step: StepHook = {
            let steps = Arc::clone(&steps);
            Arc::new(move |_| {
                steps.fetch_add(1, Ordering::SeqCst);
            })
        };
        let job = DecodeJob::text(Arc::clone(&exec), (1..=9).collect(), greedy(4))
            .with_prefill_hook(hook)
            .with_step_hook(on_step);
        tokio::time::timeout(WAIT_LIMIT, stream_on_decode_thread(job, RawTokens, tx)).await?;

        assert_eq!(reads.load(Ordering::SeqCst), 2, "one of five chunks ran");
        assert_eq!(steps.load(Ordering::SeqCst), 0, "no token was produced");
        assert_eq!(free_pool_blocks(&exec)?, POOL.blocks);
        Ok(())
    }

    fn graph_ready_gen() -> GenerationConfig {
        let mut cfg = GenerationConfig::greedy();
        cfg.repeat_penalty = 1.0;
        cfg
    }

    #[test]
    fn cuda_graph_eligibility_accepts_llama_and_qwen35_text() {
        let cfg = graph_ready_gen();
        // Llama text.
        assert!(is_cuda_graph_eligible(
            true, 1, false, &cfg, true, false, false, false, false, false, false
        ));
        // Qwen3.5 text with graph mode.
        assert!(is_cuda_graph_eligible(
            true, 1, false, &cfg, true, false, true, true, false, false, false
        ));
        // Qwen3.5 images without paged attention.
        assert!(is_cuda_graph_eligible(
            true, 1, false, &cfg, false, true, true, true, false, false, false
        ));
        // Qwen3-VL IMROPE text and images without paged attention.
        assert!(is_cuda_graph_eligible(
            true, 1, false, &cfg, true, false, false, false, true, false, false
        ));
        assert!(is_cuda_graph_eligible(
            true, 1, false, &cfg, false, true, false, false, true, false, false
        ));
    }

    #[test]
    fn cuda_graph_eligibility_rejects_disallowed_configs_and_models() {
        let cfg = graph_ready_gen();
        // Graphs disabled, batch > 1, paged attention on.
        assert!(!is_cuda_graph_eligible(
            false, 1, false, &cfg, true, false, false, false, false, false, false
        ));
        assert!(!is_cuda_graph_eligible(
            true, 2, false, &cfg, true, false, false, false, false, false, false
        ));
        assert!(!is_cuda_graph_eligible(
            true, 1, true, &cfg, true, false, false, false, false, false, false
        ));
        // Unsupported model families.
        assert!(!is_cuda_graph_eligible(
            true, 1, false, &cfg, true, false, true, false, false, false, false
        ));
        assert!(!is_cuda_graph_eligible(
            true, 1, false, &cfg, true, false, false, false, false, true, false
        ));
        assert!(!is_cuda_graph_eligible(
            true, 1, false, &cfg, true, false, false, false, false, false, true
        ));
        // Multimodal never eligible; plain Llama images never eligible.
        assert!(!is_cuda_graph_eligible(
            true, 1, false, &cfg, false, false, true, true, false, false, false
        ));
        assert!(!is_cuda_graph_eligible(
            true, 1, false, &cfg, false, false, false, false, true, false, false
        ));
        assert!(!is_cuda_graph_eligible(
            true, 1, false, &cfg, false, true, false, false, false, false, false
        ));
        // Non-greedy, penalties, logprobs, logit bias.
        let mut non_greedy = cfg.clone();
        non_greedy.temperature = 0.7;
        assert!(!is_cuda_graph_eligible(
            true,
            1,
            false,
            &non_greedy,
            true,
            false,
            false,
            false,
            false,
            false,
            false
        ));
        let mut penalized = cfg.clone();
        penalized.repeat_penalty = 1.1;
        assert!(!is_cuda_graph_eligible(
            true, 1, false, &penalized, true, false, false, false, false, false, false
        ));
        let mut logprobs = cfg.clone();
        logprobs.logprobs = true;
        assert!(!is_cuda_graph_eligible(
            true, 1, false, &logprobs, true, false, false, false, false, false, false
        ));
        let mut with_stop = cfg.clone();
        with_stop.stop_sequences.push("STOP".to_string());
        assert!(is_cuda_graph_eligible(
            true, 1, false, &with_stop, true, false, false, false, false, false, false
        ));
        let mut with_bias = cfg;
        with_bias.logit_bias.insert(42, 1.0);
        assert!(!is_cuda_graph_eligible(
            true, 1, false, &with_bias, true, false, false, false, false, false, false
        ));
    }
}
