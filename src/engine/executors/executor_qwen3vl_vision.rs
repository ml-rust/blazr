//! Image inputs for a Qwen3-VL `Llama` executor: encode images with
//! DeepStack features through the vision tower, build a [`Qwen3VlPromptPlan`],
//! prefill via [`Llama::forward_embeds_with_kv_cache`], then decode with
//! [`Llama::forward_with_kv_cache`] starting at `plan.next_rope_pos`.

use anyhow::{anyhow, Result};
use async_stream::stream;
use futures::Stream;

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
use super::types::{FinishReason, GeneratedToken, PrefillCancel};
use super::vision_tower::{grid_of, NO_TOWER_ERROR};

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
    pub(super) fn qwen3vl_mrope_llama(&self) -> Option<&Llama<R>> {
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
    /// [`Qwen3VlPromptPlan`] for `llama`.
    ///
    /// Checks marker layout and context length before running the vision
    /// encoder.
    pub(super) fn qwen3vl_image_plan(
        &self,
        llama: &Llama<R>,
        prompt_tokens: &[u32],
        images: &[Vec<u8>],
    ) -> Result<Qwen3VlPromptPlan<R>> {
        let tower = self
            .vision_tower
            .as_ref()
            .ok_or_else(|| anyhow!("{NO_TOWER_ERROR}"))?;
        let markers = tower.markers();
        let prepared = tower.preprocess(images)?;
        let grids: Vec<ImageGrid> = prepared.iter().map(grid_of).collect();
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
        let client = R::default_client(&self.device);
        let (images_with_deepstack, _media_digest) =
            tower.encode_cached_with_deepstack(&client, images, &prepared)?;
        Qwen3VlPromptPlan::build(
            llama,
            &client,
            prompt_tokens,
            &images_with_deepstack,
            markers,
        )
        .map_err(|e| anyhow!("qwen3vl image prompt plan: {e}"))
    }

    /// Prefill a Qwen3-VL image prompt with DeepStack injection and decode
    /// subsequent tokens via [`Llama::forward_with_kv_cache`] starting at
    /// `plan.next_rope_pos`.
    pub(super) fn generate_qwen3vl_images<'a>(
        &'a self,
        llama: &'a Llama<R>,
        prompt_tokens: &'a [u32],
        images: &'a [Vec<u8>],
        gen_config: &'a GenerationConfig,
        cancel: PrefillCancel<'a>,
    ) -> impl Stream<Item = Result<GeneratedToken>> + 'a {
        stream! {
            let plan = self.qwen3vl_image_plan(llama, prompt_tokens, images)?;
            let max_seq_len = self.config.max_seq_len();
            let max_tokens =
                crate::engine::token_budget(gen_config.max_tokens, max_seq_len, plan.seq_len);
            let mut sampler = self.sampler_state(prompt_tokens, gen_config)?;
            let (mut kv_cache, _fresh_cache) =
                self.contiguous_kv_cache(plan.seq_len, max_tokens)?;
            let client = R::default_client(&self.device);

            tracing::info!(
                phase = "prefill_start",
                backend = "qwen3vl",
                prompt_tokens = prompt_tokens.len(),
                prompt_rows = plan.seq_len,
                deepstack_layers = plan.deepstack_layers.len(),
            );
            let t0 = std::time::Instant::now();
            let prefilled = cancel.run(0..1, 0, |_| {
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
            let Some(mut logits) = prefilled else {
                return;
            };
            let next_rope_pos = plan.next_rope_pos;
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

                let next_input = pending.tensor.reshape(&[1, 1])?;
                let step_embeds = llama
                    .forward_embed(&client, &next_input)
                    .map_err(|e| anyhow!("Embed lookup failed: {e}"))?
                    .tensor()
                    .clone();
                let p = i32::try_from(rope_pos)
                    .map_err(|_| anyhow!("rope position {rope_pos} exceeds i32::MAX"))?;
                let step_pos = Tensor::<R>::from_slice(&[p, p, p, 0i32], &[4, 1], &self.device)
                    .map_err(|e| anyhow!("IMROPE position tensor failed: {e}"))?;
                let next_logits = llama
                    .forward_embeds_with_kv_cache(
                        &client,
                        &step_embeds,
                        &mut kv_cache,
                        Some(&step_pos),
                        rope_pos,
                        None,
                    )
                    .map_err(|e| anyhow!("Forward pass failed: {e}"))?;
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
}
