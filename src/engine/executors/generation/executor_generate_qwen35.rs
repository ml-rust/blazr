//! `qwen35` arm of [`Executor::generate`]: KV cache for the attention
//! layers plus `LayeredGdnState` for the Gated DeltaNet layers.
//!
//! The sampling, grammar, stop and streaming steps mirror the contiguous
//! KV branch in `executor_generate.rs`. A prompt with images arrives as a
//! [`Qwen35PromptPlan`] and prefills through the embeddings forward; the
//! decode loop is the same either way.

use anyhow::{anyhow, Result};
use async_stream::stream;
use futures::Stream;

use boostr::inference::{LayeredGdnState, LayeredKvCache, LayeredKvCacheConfig};
use boostr::model::qwen35::Qwen35PromptPlan;
use boostr::model::ModelClient;
use boostr::ops::TensorOps;
use boostr::{
    ActivationOps, BinaryOps, ConvOps, DType, NormalizationOps, RoPEPackedOps, Runtime,
    SamplingOps, ScalarOps, Tensor, TypeConversionOps, UnaryOps,
};

use crate::config::GenerationConfig;

use super::super::executor::Executor;
use super::super::sampler::sampler_state::SamplerState;
use super::super::types::{FinishReason, GeneratedToken, PrefillCancel};

/// What a caller does after a token prefill fails, which is most often device
/// memory.
const PREFILL_NEXT_ACTION: &str = "Shorten the prompt, or lower inference.max_batch_size or \
                                   inference.max_context_len to free device memory";
/// What a caller does after an image prefill fails.
const IMAGE_NEXT_ACTION: &str = "Send fewer or smaller images, or lower --image-max-tokens to \
                                 free device memory";

/// Per-request state `generate` builds before it picks a decode arm.
pub(in crate::engine) struct DecodeSetup<R: Runtime<DType = DType>> {
    /// Prompt ids as a `[1, prompt_len]` tensor on the executor device.
    pub input: Tensor<R>,
    /// Decode steps, already capped to the context window.
    pub max_tokens: usize,
    pub sampler: SamplerState<R>,
    /// The prompt expanded around image rows; `None` prefills `input`.
    pub plan: Option<Qwen35PromptPlan<R>>,
    /// Combined SHA-256 digest of attached images; `None` for text-only prompts.
    pub media_digest: Option<[u8; 32]>,
}

impl<R: Runtime<DType = DType>> Executor<R>
where
    R::Client: TensorOps<R>
        + ScalarOps<R>
        + ConvOps<R>
        + NormalizationOps<R>
        + UnaryOps<R>
        + ActivationOps<R>
        + BinaryOps<R>
        + TypeConversionOps<R>
        + SamplingOps<R>
        + boostr::GrammarDfaOps<R>
        + ModelClient<R>
        + RoPEPackedOps<R>
        + boostr::quant::traits::DequantOps<R>,
{
    /// KV cache sized for the attention layers only, and zeroed GDN state
    /// for the GDN layers. `num_layers()` counts both, so sizing the KV
    /// cache by it over-allocates on any model where GDN layers outnumber
    /// attention layers.
    pub(in crate::engine) fn qwen35_caches(
        &self,
        initial_capacity: usize,
        max_seq_len: usize,
    ) -> Result<(LayeredKvCache<R>, LayeredGdnState<R>)> {
        self.qwen35_caches_at(1, initial_capacity, max_seq_len)
    }

    /// The same caches at `batch` lanes: one KV lane and one GDN row per
    /// sequence a batched decode step serves.
    pub(in crate::engine) fn qwen35_caches_at(
        &self,
        batch: usize,
        initial_capacity: usize,
        max_seq_len: usize,
    ) -> Result<(LayeredKvCache<R>, LayeredGdnState<R>)> {
        let model = self.model()?;
        let num_attention = model
            .num_attention_layers()
            .ok_or_else(|| anyhow!("qwen35 model missing attention layer count"))?;
        let num_gdn = model
            .num_gdn_layers()
            .ok_or_else(|| anyhow!("qwen35 model missing GDN layer count"))?;
        let gdn_config = model
            .gdn_config()
            .ok_or_else(|| anyhow!("qwen35 model missing GDN config"))?;
        let num_kv_heads = model
            .num_kv_heads()
            .ok_or_else(|| anyhow!("qwen35 model missing KV head count"))?;
        let head_dim = model
            .head_dim()
            .ok_or_else(|| anyhow!("qwen35 model missing head dim"))?;
        let dtype = self.config.kv_cache_dtype()?;

        let kv_config = LayeredKvCacheConfig {
            batch_size: batch,
            num_kv_heads,
            initial_capacity,
            max_seq_len,
            head_dim,
            dtype,
        };
        let kv_cache = LayeredKvCache::new(num_attention, &kv_config, &self.device)
            .map_err(|e| anyhow!("Failed to create KV cache: {}", e))?;
        let gdn_state = LayeredGdnState::zeros(num_gdn, gdn_config, batch, dtype, &self.device)
            .map_err(|e| anyhow!("Failed to create GDN state: {}", e))?;
        Ok((kv_cache, gdn_state))
    }

    /// The `qwen35` model itself, whether it is loaded bare or as the LLM
    /// backbone of a multimodal model.
    ///
    /// # Errors
    ///
    /// An error naming the loaded model when it is not `qwen35`.
    #[cfg(feature = "cuda")]
    pub(in crate::engine) fn qwen35_backbone(
        &self,
    ) -> Result<&boostr::model::qwen35::Qwen35Model<R>> {
        match self.model()? {
            boostr::model::LoadedModel::Qwen35(m) => Ok(m),
            boostr::model::LoadedModel::Multimodal(m) => match m.llm() {
                boostr::model::LoadedModel::Qwen35(inner) => Ok(inner),
                other => Err(anyhow!(
                    "multimodal backbone {other:?} is not qwen35; load a qwen35 model to run \
                     the qwen35 decode path"
                )),
            },
            other => Err(anyhow!(
                "model {other:?} is not qwen35; load a qwen35 model to run the qwen35 decode \
                 path"
            )),
        }
    }

    /// Prefill at rope position 0: `plan` through the embeddings forward,
    /// else `input` through the token forward. Returns the logits of the
    /// last row, `[1, 1, vocab]`.
    pub(in crate::engine) fn qwen35_prefill(
        &self,
        input: &Tensor<R>,
        plan: Option<&Qwen35PromptPlan<R>>,
        kv_cache: &mut LayeredKvCache<R>,
        gdn_state: &mut LayeredGdnState<R>,
    ) -> Result<Tensor<R>> {
        match plan {
            Some(plan) => self
                .model()?
                .forward_qwen35_embeds_last(&plan.embeds, &plan.positions, kv_cache, gdn_state)
                .map_err(|e| {
                    anyhow!(
                        "qwen35 image prefill of {} rows failed: {e}. {IMAGE_NEXT_ACTION}",
                        plan.seq_len()
                    )
                }),
            None => self.qwen35_prefill_at(input, 0, kv_cache, gdn_state),
        }
    }

    /// Prefill `input` at rope position `rope_pos`, continuing whatever
    /// `kv_cache` and `gdn_state` already hold.
    ///
    /// `rope_pos` is the position of `input`'s first token, which for a
    /// text-only prompt is the number of tokens already cached. The
    /// attention layers offset their causal mask by the keys in the cache,
    /// and each GDN layer carries its conv window and delta-rule state
    /// forward, so feeding a prompt as successive slices leaves the same
    /// state as feeding all of it in one call.
    ///
    /// Returns the logits of the last token in `input`, `[1, 1, vocab]`.
    pub(in crate::engine) fn qwen35_prefill_at(
        &self,
        input: &Tensor<R>,
        rope_pos: usize,
        kv_cache: &mut LayeredKvCache<R>,
        gdn_state: &mut LayeredGdnState<R>,
    ) -> Result<Tensor<R>> {
        self.model()?
            .forward_qwen35_last(input, kv_cache, gdn_state, rope_pos)
            .map_err(|e| {
                anyhow!(
                    "qwen35 prefill of {} tokens at rope position {rope_pos} failed: {e}. \
                     {PREFILL_NEXT_ACTION}",
                    input.shape().last().copied().unwrap_or(0)
                )
            })
    }

    /// [`Self::qwen35_prefill_at`] for a chunk that is not the last one: it
    /// advances `kv_cache` and `gdn_state` and computes no logits.
    pub(in crate::engine) fn qwen35_advance_at(
        &self,
        input: &Tensor<R>,
        rope_pos: usize,
        kv_cache: &mut LayeredKvCache<R>,
        gdn_state: &mut LayeredGdnState<R>,
    ) -> Result<()> {
        self.model()?
            .advance_qwen35(input, kv_cache, gdn_state, rope_pos)
            .map_err(|e| {
                anyhow!(
                    "qwen35 prefill of {} tokens at rope position {rope_pos} failed: {e}. \
                     {PREFILL_NEXT_ACTION}",
                    input.shape().last().copied().unwrap_or(0)
                )
            })
    }

    /// [`Self::qwen35_prefill`] in chunks of `inference.prefill_chunk_size`
    /// rows, reading `cancel` before each chunk.
    ///
    /// Each chunk continues the KV cache and the GDN state the chunks
    /// before it left. An image plan's chunk takes its rows of the plan's
    /// embeddings and positions. Only the last chunk computes logits, of its
    /// last row. Returns them, or `None` when `cancel` stopped the prefill.
    ///
    /// # Errors
    ///
    /// An error when a chunk's forward fails.
    pub(in crate::engine) fn qwen35_prefill_chunked(
        &self,
        input: &Tensor<R>,
        plan: Option<&Qwen35PromptPlan<R>>,
        kv_cache: &mut LayeredKvCache<R>,
        gdn_state: &mut LayeredGdnState<R>,
        start_pos: usize,
        cancel: PrefillCancel<'_>,
    ) -> Result<Option<Tensor<R>>> {
        let chunk = self.config.inference.prefill_chunk_size;
        let rows = plan.map_or_else(
            || input.shape().last().copied().unwrap_or(0),
            Qwen35PromptPlan::seq_len,
        );
        let last = cancel.run(0..rows, chunk, |r| {
            if r == (0..rows) && (plan.is_some() || start_pos == 0) {
                return self
                    .qwen35_prefill(input, plan, kv_cache, gdn_state)
                    .map(Some);
            }
            let is_last = r.end == rows;
            match plan {
                Some(plan) => {
                    let embeds = plan.embeds.narrow(1, r.start, r.len())?.contiguous()?;
                    let positions = plan.positions.narrow(1, r.start, r.len())?.contiguous()?;
                    let model = self.model()?;
                    let logits = if is_last {
                        model
                            .forward_qwen35_embeds_last(&embeds, &positions, kv_cache, gdn_state)
                            .map(Some)
                    } else {
                        model
                            .advance_qwen35_embeds(&embeds, &positions, kv_cache, gdn_state)
                            .map(|()| None)
                    };
                    logits.map_err(|e| {
                        anyhow!(
                            "qwen35 image prefill of rows {r:?} failed: {e}. {IMAGE_NEXT_ACTION}"
                        )
                    })
                }
                None => {
                    let rope_pos = start_pos.saturating_add(r.start);
                    let piece = if r == (0..rows) {
                        input.clone()
                    } else {
                        input.narrow(1, r.start, r.len())?.contiguous()?
                    };
                    if is_last {
                        self.qwen35_prefill_at(&piece, rope_pos, kv_cache, gdn_state)
                            .map(Some)
                    } else {
                        self.qwen35_advance_at(&piece, rope_pos, kv_cache, gdn_state)
                            .map(|()| None)
                    }
                }
            }
        })?;
        Ok(last.flatten())
    }

    /// True when `token` is not one of the loaded vision tower's marker ids.
    pub(in crate::engine) fn qwen35_is_text_token(&self, token: u32) -> bool {
        self.vision_tower.as_ref().is_none_or(|tower| {
            let m = tower.markers();
            token != m.vision_start && token != m.image_pad && token != m.vision_end
        })
    }

    /// True when no token in `tokens` matches the loaded vision tower's marker ids.
    pub(in crate::engine) fn qwen35_all_text_tokens(&self, tokens: &[u32]) -> bool {
        self.vision_tower.as_ref().is_none_or(|tower| {
            let m = tower.markers();
            tokens
                .iter()
                .all(|&t| t != m.vision_start && t != m.image_pad && t != m.vision_end)
        })
    }

    /// Advance `kv_cache` and `gdn_state` through the first `row_count` rows of
    /// `plan` in chunks of `inference.prefill_chunk_size`, checking `cancel`
    /// before each chunk. Returns `Ok(false)` when cancelled.
    pub(in crate::engine) fn qwen35_advance_plan_chunked(
        &self,
        plan: &Qwen35PromptPlan<R>,
        row_count: usize,
        kv_cache: &mut LayeredKvCache<R>,
        gdn_state: &mut LayeredGdnState<R>,
        cancel: PrefillCancel<'_>,
    ) -> Result<bool> {
        let chunk = self.config.inference.prefill_chunk_size;
        let completed = cancel.run(0..row_count, chunk, |r| {
            let embeds = plan.embeds.narrow(1, r.start, r.len())?.contiguous()?;
            let positions = plan.positions.narrow(1, r.start, r.len())?.contiguous()?;
            self.model()?
                .advance_qwen35_embeds(&embeds, &positions, kv_cache, gdn_state)
                .map_err(|e| {
                    anyhow!("qwen35 image prefill of rows {r:?} failed: {e}. {IMAGE_NEXT_ACTION}")
                })
        })?;
        Ok(completed.is_some())
    }

    /// Peek `self.gdn_prefix_cache` for the longest strict prefix matching
    /// `(prompt_tokens, media_digest)` without cloning KV or GDN tensors.
    ///
    /// For multimodal lookups (`media_digest.is_some()`), rejects entries with
    /// `fed == 0`, non-text suffix tokens, or expanded row count
    /// (`kv_rows + (prompt_tokens.len() - fed)`) exceeding `max_seq_len`.
    /// Returns `Some((fed_tokens, kv_rows, rope_lag))` on a hit.
    pub(in crate::engine) fn has_gdn_prefix_hit(
        &self,
        prompt_tokens: &[u32],
        media_digest: Option<[u8; 32]>,
    ) -> Option<(usize, usize, usize)> {
        let cache_mutex = self.gdn_prefix_cache.as_ref()?;
        let n = prompt_tokens.len();
        if n < 2 {
            return None;
        }
        let max_seq_len = self.config.max_seq_len();
        let mut cache = cache_mutex.lock().ok()?;
        let entry = cache.lookup_longest(prompt_tokens, media_digest)?;
        let fed = entry.tokens.len();
        if fed == 0 {
            return None;
        }
        if media_digest.is_some() && !self.qwen35_all_text_tokens(&prompt_tokens[fed..]) {
            return None;
        }
        let kv_rows = entry.kv.seq_len();
        if kv_rows
            .checked_add(n - fed)
            .is_none_or(|rows| rows > max_seq_len)
        {
            return None;
        }
        Some((fed, kv_rows, entry.rope_lag))
    }

    /// Restore the longest strict prefix snapshot matching `(prompt_tokens, media_digest)`
    /// from `self.gdn_prefix_cache` into `(kv_cache, gdn_state)`.
    ///
    /// For multimodal hits (`media_digest.is_some()`), rejects any entry whose
    /// remaining suffix contains vision marker tokens so suffix prefill stays
    /// pure text. Returns `Some((fed_tokens, kv_rows, rope_lag))` on a hit, or
    /// `None` on a miss or when disabled.
    pub(in crate::engine) fn restore_gdn_prefix(
        &self,
        prompt_tokens: &[u32],
        media_digest: Option<[u8; 32]>,
        kv_cache: &mut LayeredKvCache<R>,
        gdn_state: &mut LayeredGdnState<R>,
    ) -> Result<Option<(usize, usize, usize)>> {
        let Some(cache_mutex) = self.gdn_prefix_cache.as_ref() else {
            return Ok(None);
        };
        if prompt_tokens.len() < 2 {
            return Ok(None);
        }
        let max_seq_len = self.config.max_seq_len();
        let client = R::default_client(&self.device);
        let restored = {
            let mut cache = cache_mutex
                .lock()
                .map_err(|_| anyhow!("gdn_prefix_cache mutex poisoned"))?;
            let Some(entry) = cache.lookup_longest(prompt_tokens, media_digest) else {
                return Ok(None);
            };
            let prefix_len = entry.tokens.len();
            if prefix_len == 0 {
                return Ok(None);
            }
            if media_digest.is_some() && !self.qwen35_all_text_tokens(&prompt_tokens[prefix_len..])
            {
                return Ok(None);
            }
            let kv_rows = entry.kv.seq_len();
            if kv_rows
                .checked_add(prompt_tokens.len() - prefix_len)
                .is_none_or(|rows| rows > max_seq_len)
            {
                return Ok(None);
            }
            let rope_lag = entry.rope_lag;
            kv_cache
                .install_lane(&entry.kv, 0, &client)
                .map_err(|e| anyhow!("restoring cached KV prefix into qwen35 cache: {e}"))?;
            gdn_state
                .install_lane(&client, 0, &entry.gdn)
                .map_err(|e| anyhow!("restoring cached GDN prefix into qwen35 state: {e}"))?;
            (prefix_len, kv_rows, rope_lag)
        };
        Ok(Some(restored))
    }

    /// Snapshot batch-1 `(kv_cache, gdn_state)` at exact `(prompt_tokens, media_digest)`
    /// into `self.gdn_prefix_cache`.
    ///
    /// Uses `kv_cache.seq_len()` as the KV prefix row count so multimodal
    /// expanded image rows are captured faithfully. Skips when disabled,
    /// `prompt_tokens.len() <= 1`, `kv_cache.seq_len() == 0`, or the snapshot
    /// exceeds the configured byte budget.
    pub(in crate::engine) fn store_gdn_prefix(
        &self,
        prompt_tokens: &[u32],
        media_digest: Option<[u8; 32]>,
        rope_lag: usize,
        kv_cache: &LayeredKvCache<R>,
        gdn_state: &LayeredGdnState<R>,
    ) -> Result<bool> {
        let Some(cache_mutex) = self.gdn_prefix_cache.as_ref() else {
            return Ok(false);
        };
        let kv_rows = kv_cache.seq_len();
        if prompt_tokens.len() <= 1 || kv_rows == 0 {
            return Ok(false);
        }
        let max_bytes = {
            let cache = cache_mutex
                .lock()
                .map_err(|_| anyhow!("gdn_prefix_cache mutex poisoned"))?;
            if !cache.config().is_enabled() {
                return Ok(false);
            }
            cache.config().max_bytes
        };
        let bytes =
            crate::engine::lanes::gdn_prefix_cache::snapshot_bytes(kv_cache, gdn_state, kv_rows);
        if bytes > max_bytes {
            return Ok(false);
        }
        let gdn_config = self
            .model()?
            .gdn_config()
            .ok_or_else(|| anyhow!("qwen35 model missing GDN config for prefix snapshot"))?;
        let client = R::default_client(&self.device);
        let kv_snap =
            crate::engine::lanes::gdn_prefix_cache::clone_kv_prefix(&client, kv_cache, kv_rows)?;
        let gdn_snap = crate::engine::lanes::gdn_prefix_cache::clone_gdn_state(
            &client, gdn_state, gdn_config,
        )?;
        let mut cache = cache_mutex
            .lock()
            .map_err(|_| anyhow!("gdn_prefix_cache mutex poisoned"))?;
        Ok(cache.insert(
            prompt_tokens.to_vec(),
            media_digest,
            rope_lag,
            kv_snap,
            gdn_snap,
            bytes,
        ))
    }

    /// Rope position of the first decode token after a prefill: the plan's
    /// next position, or the KV slot for a text-only prompt.
    pub(in crate::engine) fn qwen35_first_rope_pos(
        plan: Option<&Qwen35PromptPlan<R>>,
        kv_cache: &LayeredKvCache<R>,
    ) -> usize {
        plan.map_or(kv_cache.seq_len(), Qwen35PromptPlan::next_rope_pos)
    }

    /// Prefill then greedy/sampled decode through `forward_qwen35`.
    ///
    /// The rope position of a decode step is the KV slot minus the lag the
    /// prefill left: zero for text, `sum(n_i - max(nx_i, ny_i))` after
    /// images.
    ///
    /// The prefill runs in chunks and reads `cancel` before each one. A
    /// cancelled prefill ends the stream with no item.
    pub(in crate::engine) fn generate_qwen35<'a>(
        &'a self,
        prompt_tokens: &'a [u32],
        gen_config: &'a GenerationConfig,
        setup: DecodeSetup<R>,
        cancel: PrefillCancel<'a>,
    ) -> impl Stream<Item = Result<GeneratedToken>> + 'a {
        self.generate_qwen35_with_fallback(
            prompt_tokens,
            gen_config,
            setup,
            None::<fn() -> Result<(Qwen35PromptPlan<R>, [u8; 32])>>,
            cancel,
        )
    }

    /// [`Self::generate_qwen35`] with an optional closure that rebuilds a
    /// multimodal [`Qwen35PromptPlan`] if a prefix snapshot was evicted between
    /// the lightweight peek and `restore_gdn_prefix`.
    pub(in crate::engine) fn generate_qwen35_with_fallback<'a, F>(
        &'a self,
        prompt_tokens: &'a [u32],
        gen_config: &'a GenerationConfig,
        setup: DecodeSetup<R>,
        fallback_plan: Option<F>,
        cancel: PrefillCancel<'a>,
    ) -> impl Stream<Item = Result<GeneratedToken>> + 'a
    where
        F: FnOnce() -> Result<(Qwen35PromptPlan<R>, [u8; 32])> + 'a,
    {
        stream! {
            let DecodeSetup {
                input,
                mut max_tokens,
                mut sampler,
                plan,
                media_digest,
            } = setup;

            let n = prompt_tokens.len();
            let hit_hint = if plan.is_none() && media_digest.is_some() {
                self.has_gdn_prefix_hit(prompt_tokens, media_digest)
            } else {
                None
            };
            let mut prompt_rows = match (&plan, hit_hint) {
                (Some(p), _) => p.seq_len(),
                (None, Some((fed, kv_rows, _))) => kv_rows.saturating_add(n - fed),
                (None, None) => n,
            };
            let max_seq_len = self.config.max_seq_len();
            let initial_capacity = prompt_rows.saturating_add(max_tokens).min(max_seq_len);
            let (mut kv_cache, mut gdn_state) = self.qwen35_caches(initial_capacity, max_seq_len)?;

            let hit = self.restore_gdn_prefix(
                prompt_tokens,
                media_digest,
                &mut kv_cache,
                &mut gdn_state,
            )?;
            let (plan, media_digest, hit) = match (plan, media_digest, hit) {
                (None, Some(_), None) => {
                    let Some(build_plan) = fallback_plan else {
                        yield Err(anyhow!(
                            "multimodal GDN prefix evicted before restore and no fallback plan builder provided"
                        ));
                        return;
                    };
                    let (fb_plan, fb_digest) = build_plan()?;
                    let fb_rows = fb_plan.seq_len();
                    prompt_rows = fb_rows;
                    max_tokens =
                        crate::engine::token_budget(gen_config.max_tokens, max_seq_len, fb_rows);
                    let needed = fb_rows.saturating_add(max_tokens).min(max_seq_len);
                    if needed > initial_capacity {
                        let (new_kv, new_gdn) = self.qwen35_caches(needed, max_seq_len)?;
                        kv_cache = new_kv;
                        gdn_state = new_gdn;
                    }
                    (Some(fb_plan), Some(fb_digest), None)
                }
                (plan, media_digest, Some((fed, kv_rows, cached_lag))) => {
                    prompt_rows = kv_rows.saturating_add(n - fed);
                    max_tokens = crate::engine::token_budget(
                        gen_config.max_tokens,
                        max_seq_len,
                        prompt_rows,
                    );
                    (plan, media_digest, Some((fed, kv_rows, cached_lag)))
                }
                other => other,
            };

            let can_split = n > 1
                && self.gdn_prefix_cache.is_some()
                && (plan.is_none() || self.qwen35_is_text_token(prompt_tokens[n - 1]));

            tracing::info!(
                phase = "prefill_start",
                backend = "qwen35",
                prompt_tokens = n,
                prompt_rows = prompt_rows,
                cache_hit_tokens = hit.map_or(0, |(fed, _, _)| fed),
            );
            let t0 = std::time::Instant::now();
            let (mut logits, rope_lag) = if let Some((fed, kv_rows, cached_lag)) = hit {
                let start_rope = kv_rows.saturating_sub(cached_lag);
                let out = if can_split {
                    if fed < n - 1 {
                        let prefix_input = self.create_input_tensor(&prompt_tokens[fed..n - 1])?;
                        if self
                            .qwen35_prefill_chunked(
                                &prefix_input,
                                None,
                                &mut kv_cache,
                                &mut gdn_state,
                                start_rope,
                                cancel,
                            )?
                            .is_none()
                        {
                            return;
                        }
                        if let Err(e) = self.store_gdn_prefix(
                            &prompt_tokens[..n - 1],
                            media_digest,
                            cached_lag,
                            &kv_cache,
                            &gdn_state,
                        ) {
                            tracing::warn!("qwen35 GDN prefix cache insert skipped: {e}");
                        }
                    }
                    let last_input = self.create_input_tensor(&prompt_tokens[n - 1..])?;
                    let last_rope = kv_cache.seq_len().saturating_sub(cached_lag);
                    let Some(logits) = self.qwen35_prefill_chunked(
                        &last_input,
                        None,
                        &mut kv_cache,
                        &mut gdn_state,
                        last_rope,
                        cancel,
                    )?
                    else {
                        return;
                    };
                    logits
                } else {
                    let suffix_input = self.create_input_tensor(&prompt_tokens[fed..])?;
                    let Some(logits) = self.qwen35_prefill_chunked(
                        &suffix_input,
                        None,
                        &mut kv_cache,
                        &mut gdn_state,
                        start_rope,
                        cancel,
                    )?
                    else {
                        return;
                    };
                    logits
                };
                (out, cached_lag)
            } else if can_split {
                if let Some(ref p) = plan {
                    let rows = p.seq_len();
                    let prefix_rows = rows.saturating_sub(1);
                    let lag = rows.saturating_sub(p.next_rope_pos());
                    if prefix_rows > 0
                        && !self.qwen35_advance_plan_chunked(
                            p,
                            prefix_rows,
                            &mut kv_cache,
                            &mut gdn_state,
                            cancel,
                        )?
                    {
                        return;
                    }
                    if let Err(e) = self.store_gdn_prefix(
                        &prompt_tokens[..n - 1],
                        media_digest,
                        lag,
                        &kv_cache,
                        &gdn_state,
                    ) {
                        tracing::warn!("qwen35 GDN prefix cache insert skipped: {e}");
                    }
                    let last_input = self.create_input_tensor(&prompt_tokens[n - 1..])?;
                    let last_rope = kv_cache.seq_len().saturating_sub(lag);
                    let logits = self.qwen35_prefill_at(
                        &last_input,
                        last_rope,
                        &mut kv_cache,
                        &mut gdn_state,
                    )?;
                    (logits, lag)
                } else {
                    let prefix_input = self.create_input_tensor(&prompt_tokens[..n - 1])?;
                    if self
                        .qwen35_prefill_chunked(
                            &prefix_input,
                            None,
                            &mut kv_cache,
                            &mut gdn_state,
                            0,
                            cancel,
                        )?
                        .is_none()
                    {
                        return;
                    }
                    if let Err(e) = self.store_gdn_prefix(
                        &prompt_tokens[..n - 1],
                        None,
                        0,
                        &kv_cache,
                        &gdn_state,
                    ) {
                        tracing::warn!("qwen35 GDN prefix cache insert skipped: {e}");
                    }
                    let last_input = self.create_input_tensor(&prompt_tokens[n - 1..])?;
                    let Some(logits) = self.qwen35_prefill_chunked(
                        &last_input,
                        None,
                        &mut kv_cache,
                        &mut gdn_state,
                        n - 1,
                        cancel,
                    )?
                    else {
                        return;
                    };
                    (logits, 0)
                }
            } else {
                let Some(logits) = self.qwen35_prefill_chunked(
                    &input,
                    plan.as_ref(),
                    &mut kv_cache,
                    &mut gdn_state,
                    0,
                    cancel,
                )?
                else {
                    return;
                };
                let lag = kv_cache
                    .seq_len()
                    .saturating_sub(Self::qwen35_first_rope_pos(plan.as_ref(), &kv_cache));
                (logits, lag)
            };
            drop(plan);
            tracing::info!("Prefill: {:?} (seq_len={}, kv={})", t0.elapsed(), prompt_rows, kv_cache.seq_len());
            tracing::info!(phase = "prefill_end", backend = "qwen35");
            tracing::info!(phase = "decode_start", backend = "qwen35", max_tokens = max_tokens);
            for i in 0..max_tokens {
                let t1 = std::time::Instant::now();

                let cur_logits = &logits;
                let pending = self.sample_begin(cur_logits, &mut sampler, gen_config, None)?;

                let next_input = pending.tensor.reshape(&[1, 1])?;
                let rope_pos = kv_cache.seq_len() - rope_lag;
                let next_logits = self.model()?.forward_qwen35(&next_input, &mut kv_cache, &mut gdn_state, rope_pos)
                    .map_err(|e| anyhow!("Forward pass failed: {}", e))?;
                let fwd_time = t1.elapsed();

                let t2 = std::time::Instant::now();
                let next_token = self.sample_finish(&pending, &mut sampler)?;
                tracing::trace!("Token {}: id={} fwd_launch={:?} sync={:?} total={:?}", i+1, next_token, fwd_time, t2.elapsed(), t1.elapsed());

                let finish = self.decode_finish_reason(next_token, i, max_tokens);

                yield Ok(self.make_token(next_token, &mut sampler.text, cur_logits, gen_config, finish)?);
                if finish == Some(FinishReason::Eos) { break; }
                logits = next_logits;
            }
            tracing::info!(phase = "decode_end", backend = "qwen35");
        }
    }
}

/// Reads `$BOOSTR_MODELS_DIR/Qwen3.5-4B-Q8_0.gguf`, and skips when it is absent
/// or no CUDA device answers.
#[cfg(all(test, feature = "cuda"))]
mod tests {
    use std::path::PathBuf;

    use boostr::runtime::cuda::{is_cuda_available, CudaDevice, CudaRuntime};
    use boostr::Tensor;

    use crate::engine::Executor;
    use crate::loader::load_gguf_with_tokenizer_as;

    const PROMPT_ROWS: usize = 600;
    const NUM_CTX: usize = 640;

    fn real_executor() -> Option<Executor<CudaRuntime>> {
        let dir = std::env::var("BOOSTR_MODELS_DIR").ok()?;
        let file = PathBuf::from(dir).join("Qwen3.5-4B-Q8_0.gguf");
        if !file.is_file() || !is_cuda_available() {
            eprintln!("skip: {} or a CUDA device is absent", file.display());
            return None;
        }
        let device = CudaDevice::new(0);
        let (model, config, tokenizer) =
            load_gguf_with_tokenizer_as::<CudaRuntime, _>(&file, &device, None)
                .expect("model loads");
        Some(Executor::new(model, config, tokenizer, device, NUM_CTX).expect("executor starts"))
    }

    /// A prefill keeps logits for its last token only: every row of a 600 row
    /// prompt costs `vocab` floats of device memory otherwise.
    #[test]
    fn a_prefill_returns_the_logits_of_its_last_token_only() {
        let Some(executor) = real_executor() else {
            return;
        };
        let ids: Vec<i64> = (0..PROMPT_ROWS as i64)
            .map(|i| 1000 + (i * 37) % 5000)
            .collect();
        let device = executor.device().clone();
        let input =
            Tensor::<CudaRuntime>::from_slice(&ids, &[1, PROMPT_ROWS], &device).expect("ids");
        let vocab = executor.vocab_size();

        let (mut kv, mut gdn) = executor
            .qwen35_caches(PROMPT_ROWS + 1, NUM_CTX)
            .expect("caches");
        let logits = executor
            .qwen35_prefill_at(&input, 0, &mut kv, &mut gdn)
            .expect("prefill");
        assert_eq!(logits.shape(), [1, 1, vocab]);
    }
}
