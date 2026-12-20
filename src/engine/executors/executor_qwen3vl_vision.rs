//! Image inputs for a Qwen3-VL `Llama` executor: encode images with
//! DeepStack features through the vision tower, build a [`Qwen3VlPromptPlan`],
//! prefill via [`Llama::forward_embeds_with_kv_cache`], then decode with
//! [`Llama::forward_with_kv_cache`] starting at `plan.next_rope_pos`.

use anyhow::{anyhow, Result};
use async_stream::stream;
use futures::Stream;

use boostr::inference::LayeredKvCache;
use boostr::model::llama::Llama;
use boostr::model::qwen35::{plan_positions_only, ImageGrid};
use boostr::model::vision::qwen3vl::Qwen3VlPromptPlan;
use boostr::model::{LoadedModel, Model, ModelClient};
use boostr::ops::TensorOps;
use boostr::quant::{DequantOps, QuantMatmulOps};
use boostr::{
    ActivationOps, BinaryOps, ConvOps, DType, NormalizationOps, RoPEPackedOps, Runtime,
    SamplingOps, ScalarOps, Tensor, TypeConversionOps, UnaryOps,
};

use crate::config::GenerationConfig;

use super::executor::Executor;
use super::qwen3vl_prefix_cache::{kv_snapshot_bytes, Qwen3VlPrefixEntry};
use super::types::{FinishReason, GeneratedToken, PrefillCancel};
use super::vision_tower::NO_TOWER_ERROR;
use crate::engine::lanes::gdn_prefix_cache::clone_kv_prefix;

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
        + DequantOps<R>
        + QuantMatmulOps<R>
        + boostr::inference::speculative::SpeculativeClient<R>,
{
    /// Returns the inner [`Llama`] when a vision tower is loaded and the
    /// model configures M-RoPE `rope_sections`.
    pub(in crate::engine) fn qwen3vl_mrope_llama(&self) -> Option<&Llama<R>> {
        self.vision_tower.as_ref()?;
        let LoadedModel::Llama(llama) = self.model().ok()? else {
            return None;
        };
        llama
            .config()
            .attention
            .as_ref()
            .and_then(|a| a.rope_sections)
            .map(|_| llama.as_ref())
    }

    /// Encode `images` (with DeepStack features) and build a
    /// [`Qwen3VlPromptPlan`] for `llama`, returning the combined SHA-256 media
    /// digest for KV prefix caching.
    ///
    /// Checks the vision embedding cache before decoding/resizing any image.
    pub(in crate::engine) fn qwen3vl_image_plan(
        &self,
        llama: &Llama<R>,
        prompt_tokens: &[u32],
        images: &[Vec<u8>],
    ) -> Result<(Qwen3VlPromptPlan<R>, [u8; 32])> {
        let tower = self
            .vision_tower
            .as_ref()
            .ok_or_else(|| anyhow!("{NO_TOWER_ERROR}"))?;
        let markers = tower.markers();
        let client = R::default_client(&self.device);
        let (images_with_deepstack, media_digest) =
            tower.encode_raw_cached_with_deepstack(&client, images)?;
        let grids: Vec<ImageGrid> = images_with_deepstack
            .iter()
            .map(|(img, _)| img.grid)
            .collect();
        let layout = plan_positions_only(prompt_tokens, &grids, &markers, 0)
            .map_err(|e| anyhow!("image prompt layout: {e}"))?;
        let max_seq_len = self.config.max_seq_len();
        if layout.seq_len > max_seq_len {
            return Err(anyhow!(
                "image prompt of {} rows ({} ids, {} image rows) exceeds the context of {max_seq_len}",
                layout.seq_len,
                prompt_tokens.len(),
                layout.seq_len + images.len() - prompt_tokens.len(),
            ));
        }
        let plan = Qwen3VlPromptPlan::build(
            llama,
            &client,
            prompt_tokens,
            &images_with_deepstack,
            markers,
        )
        .map_err(|e| anyhow!("qwen3vl image prompt plan: {e}"))?;
        Ok((plan, media_digest))
    }

    /// Lock `self.qwen3vl_prefix_cache`, find the longest valid strict prefix
    /// for `(prompt_tokens, media_digest)`, and run `f` on the validated entry
    /// and its `(prefix_len, kv_rows, rope_lag)`.
    ///
    /// Rejects entries with `prefix_len == 0`, non-text suffix tokens, or
    /// expanded row count (`kv_rows + (prompt_tokens.len() - prefix_len)`)
    /// exceeding `max_seq_len`.
    fn with_qwen3vl_prefix_entry<T>(
        &self,
        prompt_tokens: &[u32],
        media_digest: [u8; 32],
        max_seq_len: usize,
        f: impl FnOnce(&Qwen3VlPrefixEntry<R>, (usize, usize, usize)) -> Result<T>,
    ) -> Result<Option<T>> {
        let Some(cache_mutex) = self.qwen3vl_prefix_cache.as_ref() else {
            return Ok(None);
        };
        let n = prompt_tokens.len();
        if n < 2 {
            return Ok(None);
        }
        let mut cache = cache_mutex
            .lock()
            .map_err(|_| anyhow!("qwen3vl_prefix_cache mutex poisoned"))?;
        let Some(entry) = cache.lookup_longest(prompt_tokens, media_digest) else {
            return Ok(None);
        };
        let prefix_len = entry.tokens.len();
        if prefix_len == 0 || !self.qwen35_all_text_tokens(&prompt_tokens[prefix_len..]) {
            return Ok(None);
        }
        let kv_rows = entry.kv_rows;
        if kv_rows
            .checked_add(n - prefix_len)
            .is_none_or(|rows| rows > max_seq_len)
        {
            return Ok(None);
        }
        f(entry, (prefix_len, kv_rows, entry.rope_lag)).map(Some)
    }

    /// Peek `self.qwen3vl_prefix_cache` for the longest strict prefix matching
    /// `(prompt_tokens, media_digest)` without allocating a KV cache or cloning
    /// tensors.
    ///
    /// Rejects entries with `fed == 0`, non-text suffix tokens, or expanded row
    /// count (`kv_rows + (prompt_tokens.len() - fed)`) exceeding `max_seq_len`.
    /// Returns `Some((fed_tokens, kv_rows, rope_lag))` on a hit.
    pub(in crate::engine) fn peek_qwen3vl_prefix(
        &self,
        prompt_tokens: &[u32],
        media_digest: [u8; 32],
        max_seq_len: usize,
    ) -> Result<Option<(usize, usize, usize)>> {
        self.with_qwen3vl_prefix_entry(prompt_tokens, media_digest, max_seq_len, |_, hit| Ok(hit))
    }

    /// Restore the longest strict prefix snapshot matching `(prompt_tokens, media_digest)`
    /// from `self.qwen3vl_prefix_cache` into `kv_cache`.
    ///
    /// Rejects any entry with `fed == 0`, whose remaining suffix contains vision
    /// markers, or whose expanded row count exceeds `max_seq_len`. Returns
    /// `Some((fed_tokens, kv_rows, rope_lag))` on a hit, or `None` on a miss or
    /// when disabled.
    pub(in crate::engine) fn restore_qwen3vl_prefix(
        &self,
        prompt_tokens: &[u32],
        media_digest: [u8; 32],
        max_seq_len: usize,
        kv_cache: &mut LayeredKvCache<R>,
    ) -> Result<Option<(usize, usize, usize)>> {
        self.with_qwen3vl_prefix_entry(prompt_tokens, media_digest, max_seq_len, |entry, hit| {
            let client = R::default_client(&self.device);
            kv_cache
                .install_lane(&entry.kv, 0, &client)
                .map_err(|e| anyhow!("restoring cached KV prefix into qwen3vl cache: {e}"))?;
            Ok(hit)
        })
    }

    /// Snapshot batch-1 `kv_cache` at exact `(prompt_tokens, media_digest)` into
    /// `self.qwen3vl_prefix_cache`.
    pub(in crate::engine) fn store_qwen3vl_prefix(
        &self,
        prompt_tokens: &[u32],
        media_digest: [u8; 32],
        rope_lag: usize,
        kv_cache: &LayeredKvCache<R>,
    ) -> Result<bool> {
        let Some(cache_mutex) = self.qwen3vl_prefix_cache.as_ref() else {
            return Ok(false);
        };
        let kv_rows = kv_cache.seq_len();
        if prompt_tokens.len() <= 1 || kv_rows == 0 {
            return Ok(false);
        }
        let max_bytes = {
            let cache = cache_mutex
                .lock()
                .map_err(|_| anyhow!("qwen3vl_prefix_cache mutex poisoned"))?;
            if !cache.config().is_enabled() {
                return Ok(false);
            }
            cache.config().max_bytes
        };
        let bytes = kv_snapshot_bytes(kv_cache, kv_rows);
        if bytes > max_bytes {
            return Ok(false);
        }
        let client = R::default_client(&self.device);
        let kv_snap = clone_kv_prefix(&client, kv_cache, kv_rows)?;
        let mut cache = cache_mutex
            .lock()
            .map_err(|_| anyhow!("qwen3vl_prefix_cache mutex poisoned"))?;
        Ok(cache.insert(
            prompt_tokens.to_vec(),
            media_digest,
            rope_lag,
            kv_snap,
            bytes,
        ))
    }

    /// Prefill pure text tokens through `llama.forward_embed` with `[p, p, p, 0]`
    /// IMROPE positions starting at `start_rope_pos` and no DeepStack features.
    pub(in crate::engine) fn prefill_qwen3vl_text_tokens(
        &self,
        llama: &Llama<R>,
        client: &R::Client,
        tokens: &[u32],
        kv_cache: &mut LayeredKvCache<R>,
        start_rope_pos: usize,
    ) -> Result<Tensor<R>> {
        let len = tokens.len();
        let token_tensor = self.create_input_tensor(tokens)?;
        let embeds = llama
            .forward_embed(client, &token_tensor)
            .map_err(|e| anyhow!("Embed lookup failed: {e}"))?
            .tensor()
            .clone();
        let mut pos_data = Vec::with_capacity(4 * len);
        for _ in 0..3 {
            for idx in 0..len {
                let p_usize = start_rope_pos.saturating_add(idx);
                let p = i32::try_from(p_usize)
                    .map_err(|_| anyhow!("rope position {p_usize} exceeds i32::MAX"))?;
                pos_data.push(p);
            }
        }
        pos_data.resize(4 * len, 0i32);
        let pos = Tensor::<R>::from_slice(&pos_data, &[4, len], &self.device)
            .map_err(|e| anyhow!("IMROPE position tensor failed: {e}"))?;
        llama
            .forward_embeds_with_kv_cache(client, &embeds, kv_cache, Some(&pos), start_rope_pos, None)
            .map_err(|e| {
                anyhow!("qwen3vl text suffix prefill of {len} tokens at rope_pos={start_rope_pos} failed: {e}")
            })
    }

    /// Prefill a Qwen3-VL image prompt with DeepStack injection and decode
    /// subsequent tokens via [`Llama::forward_embeds_with_kv_cache`] starting at
    /// `next_rope_pos`.
    pub(super) fn generate_qwen3vl_images<'a>(
        &'a self,
        llama: &'a Llama<R>,
        prompt_tokens: &'a [u32],
        images: &'a [Vec<u8>],
        gen_config: &'a GenerationConfig,
        cancel: PrefillCancel<'a>,
    ) -> impl Stream<Item = Result<GeneratedToken>> + 'a {
        stream! {
            let media_digest = self
                .vision_tower
                .as_ref()
                .ok_or_else(|| anyhow!("{NO_TOWER_ERROR}"))?
                .media_digest_for_raw(images);
            let max_seq_len = self.config.max_seq_len();
            let n = prompt_tokens.len();
            let mut sampler = self.sampler_state(prompt_tokens, gen_config)?;
            let client = R::default_client(&self.device);

            let peek = self.peek_qwen3vl_prefix(prompt_tokens, media_digest, max_seq_len)?;
            let restored = if let Some((peek_fed, peek_kv_rows, _)) = peek {
                let prompt_rows = peek_kv_rows.saturating_add(n - peek_fed);
                let max_tokens =
                    crate::engine::token_budget(gen_config.max_tokens, max_seq_len, prompt_rows);
                let (mut kv_cache, _fresh_cache) =
                    self.contiguous_kv_cache(prompt_rows, max_tokens)?;
                match self.restore_qwen3vl_prefix(
                    prompt_tokens,
                    media_digest,
                    max_seq_len,
                    &mut kv_cache,
                )? {
                    Some((fed, kv_rows, rope_lag)) => {
                        let actual_rows = kv_rows.saturating_add(n - fed);
                        let actual_max_tokens = crate::engine::token_budget(
                            gen_config.max_tokens,
                            max_seq_len,
                            actual_rows,
                        );
                        Some((kv_cache, actual_rows, actual_max_tokens, (fed, kv_rows, rope_lag)))
                    }
                    None => None,
                }
            } else {
                None
            };

            let (plan, mut kv_cache, prompt_rows, max_tokens, hit) =
                if let Some((kv_cache, rows, max_tokens, hit_info)) = restored {
                    (None, kv_cache, rows, max_tokens, Some(hit_info))
                } else {
                    let (plan, _) = self.qwen3vl_image_plan(llama, prompt_tokens, images)?;
                    let rows = plan.seq_len;
                    let max_tokens =
                        crate::engine::token_budget(gen_config.max_tokens, max_seq_len, rows);
                    let (kv_cache, _fresh_cache) = self.contiguous_kv_cache(rows, max_tokens)?;
                    (Some(plan), kv_cache, rows, max_tokens, None)
                };

            let can_split = n > 1
                && prompt_rows > 1
                && self.qwen3vl_prefix_cache.is_some()
                && self.qwen35_is_text_token(prompt_tokens[n - 1]);
            let deepstack_layers = plan.as_ref().map_or(0, |p| p.deepstack_layers.len());

            tracing::info!(
                phase = "prefill_start",
                backend = "qwen3vl",
                prompt_tokens = n,
                prompt_rows = prompt_rows,
                deepstack_layers = deepstack_layers,
                cache_hit_tokens = hit.map_or(0, |(fed, _, _)| fed),
            );
            let t0 = std::time::Instant::now();
            let (prefilled, next_rope_pos) = if let Some((fed, kv_rows, rope_lag)) = hit {
                let start_rope = kv_rows.saturating_sub(rope_lag);
                let out = cancel.run(0..1, 0, |_| {
                    if can_split && fed < n - 1 {
                        self.prefill_qwen3vl_text_tokens(
                            llama,
                            &client,
                            &prompt_tokens[fed..n - 1],
                            &mut kv_cache,
                            start_rope,
                        )?;
                        if let Err(e) = self.store_qwen3vl_prefix(
                            &prompt_tokens[..n - 1],
                            media_digest,
                            rope_lag,
                            &kv_cache,
                        ) {
                            tracing::warn!("qwen3vl KV prefix cache insert skipped: {e}");
                        }
                        let tail_rope = kv_cache.seq_len().saturating_sub(rope_lag);
                        self.prefill_qwen3vl_text_tokens(
                            llama,
                            &client,
                            &prompt_tokens[n - 1..],
                            &mut kv_cache,
                            tail_rope,
                        )
                    } else {
                        self.prefill_qwen3vl_text_tokens(
                            llama,
                            &client,
                            &prompt_tokens[fed..],
                            &mut kv_cache,
                            start_rope,
                        )
                    }
                })?;
                let next_rope = start_rope.saturating_add(n - fed);
                (out, next_rope)
            } else if let Some(ref plan) = plan {
                if can_split {
                    let rows = plan.seq_len;
                    let prefix_rows = rows - 1;
                    let rope_lag = rows.saturating_sub(plan.next_rope_pos);
                    let out = cancel.run(0..1, 0, |_| {
                        let prefix_embeds = plan
                            .embeds
                            .narrow(1, 0, prefix_rows)
                            .map_err(|e| anyhow!("slicing qwen3vl prefix embeds failed: {e}"))?
                            .contiguous()
                            .map_err(|e| anyhow!("contiguous qwen3vl prefix embeds failed: {e}"))?;
                        let prefix_pos = plan
                            .positions
                            .narrow(1, 0, prefix_rows)
                            .map_err(|e| anyhow!("slicing qwen3vl prefix positions failed: {e}"))?
                            .contiguous()
                            .map_err(|e| {
                                anyhow!("contiguous qwen3vl prefix positions failed: {e}")
                            })?;
                        let deepstack_opt = if plan.deepstack_layers.is_empty() {
                            None
                        } else {
                            Some((plan.deepstack_layers.as_slice(), &plan.visual_token_indices))
                        };
                        llama
                            .forward_embeds_with_kv_cache(
                                &client,
                                &prefix_embeds,
                                &mut kv_cache,
                                Some(&prefix_pos),
                                0,
                                deepstack_opt,
                            )
                            .map_err(|e| {
                                anyhow!(
                                    "qwen3vl image prefix prefill of {prefix_rows} rows failed: {e}"
                                )
                            })?;
                        if let Err(e) = self.store_qwen3vl_prefix(
                            &prompt_tokens[..n - 1],
                            media_digest,
                            rope_lag,
                            &kv_cache,
                        ) {
                            tracing::warn!("qwen3vl KV prefix cache insert skipped: {e}");
                        }
                        let tail_rope = prefix_rows.saturating_sub(rope_lag);
                        self.prefill_qwen3vl_text_tokens(
                            llama,
                            &client,
                            &prompt_tokens[n - 1..],
                            &mut kv_cache,
                            tail_rope,
                        )
                    })?;
                    (out, plan.next_rope_pos)
                } else {
                    let out = cancel.run(0..1, 0, |_| {
                        let deepstack_opt = if plan.deepstack_layers.is_empty() {
                            None
                        } else {
                            Some((plan.deepstack_layers.as_slice(), &plan.visual_token_indices))
                        };
                        llama
                            .forward_embeds_with_kv_cache(
                                &client,
                                &plan.embeds,
                                &mut kv_cache,
                                Some(&plan.positions),
                                0,
                                deepstack_opt,
                            )
                            .map_err(|e| {
                                anyhow!(
                                    "qwen3vl image prefill of {} rows failed: {e}",
                                    plan.seq_len
                                )
                            })
                    })?;
                    (out, plan.next_rope_pos)
                }
            } else {
                unreachable!("qwen3vl prefix miss always builds a prompt plan");
            };
            let Some(mut logits) = prefilled else {
                return;
            };
            drop(plan);
            tracing::info!(
                "Prefill: {:?} (kv={}, next_rope_pos={})",
                t0.elapsed(),
                kv_cache.seq_len(),
                next_rope_pos
            );
            tracing::info!(phase = "prefill_end", backend = "qwen3vl");
            tracing::info!(phase = "decode_start", backend = "qwen3vl", max_tokens = max_tokens);

            for (rope_pos, i) in (next_rope_pos..).zip(0..max_tokens) {
                let t1 = std::time::Instant::now();

                let cur_logits = &logits;
                let pending = self.sample_begin(cur_logits, &mut sampler, gen_config, None)?;

                if i == 0 {
                    let next_token = self.sample_finish(&pending, &mut sampler)?;
                    let finish = self.decode_finish_reason(next_token, i, max_tokens);
                    tracing::trace!(
                        "Token {}: id={} sync={:?} total={:?}",
                        i + 1,
                        next_token,
                        t1.elapsed(),
                        t1.elapsed()
                    );
                    yield Ok(self.make_token(
                        next_token,
                        &mut sampler.text,
                        cur_logits,
                        gen_config,
                        finish,
                    )?);
                    if finish == Some(FinishReason::Eos) || i + 1 == max_tokens {
                        break;
                    }
                    logits = self.qwen3vl_decode_step(
                        llama,
                        &client,
                        &pending.tensor,
                        &mut kv_cache,
                        rope_pos,
                    )?;
                    continue;
                }

                let next_logits = self.qwen3vl_decode_step(
                    llama,
                    &client,
                    &pending.tensor,
                    &mut kv_cache,
                    rope_pos,
                )?;
                let fwd_time = t1.elapsed();

                let t2 = std::time::Instant::now();
                let next_token = self.sample_finish(&pending, &mut sampler)?;
                tracing::trace!(
                    "Token {}: id={} fwd_launch={:?} sync={:?} total={:?}",
                    i + 1,
                    next_token,
                    fwd_time,
                    t2.elapsed(),
                    t1.elapsed()
                );

                let finish = self.decode_finish_reason(next_token, i, max_tokens);

                yield Ok(self.make_token(
                    next_token,
                    &mut sampler.text,
                    cur_logits,
                    gen_config,
                    finish,
                )?);
                if finish == Some(FinishReason::Eos) {
                    break;
                }
                logits = next_logits;
            }
            tracing::info!(phase = "decode_end", backend = "qwen3vl");
        }
    }

    fn qwen3vl_decode_step(
        &self,
        llama: &Llama<R>,
        client: &R::Client,
        pending_token: &Tensor<R>,
        kv_cache: &mut LayeredKvCache<R>,
        rope_pos: usize,
    ) -> Result<Tensor<R>> {
        let next_input = pending_token.reshape(&[1, 1])?;
        let step_embeds = llama
            .forward_embed(client, &next_input)
            .map_err(|e| anyhow!("Embed lookup failed: {e}"))?
            .tensor()
            .clone();
        let p = i32::try_from(rope_pos)
            .map_err(|_| anyhow!("rope position {rope_pos} exceeds i32::MAX"))?;
        let step_pos = Tensor::<R>::from_slice(&[p, p, p, 0i32], &[4, 1], &self.device)
            .map_err(|e| anyhow!("IMROPE position tensor failed: {e}"))?;
        llama
            .forward_embeds_with_kv_cache(
                client,
                &step_embeds,
                kv_cache,
                Some(&step_pos),
                rope_pos,
                None,
            )
            .map_err(|e| anyhow!("Forward pass failed: {e}"))
    }
}
