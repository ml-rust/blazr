//! Image inputs for a `qwen35` executor: encode the images through the
//! vision tower, expand the prompt ids around their rows, then run the
//! eager `qwen35` decode arm from that plan.

use anyhow::{anyhow, Result};
use async_stream::stream;
use futures::Stream;

use boostr::model::qwen35::{plan_positions_only, ImageGrid, Qwen35PromptPlan};
use boostr::model::{LoadedModel, ModelClient};
use boostr::ops::TensorOps;
use boostr::quant::{DequantOps, QuantMatmulOps};
use boostr::{
    ActivationOps, BinaryOps, ConvOps, DType, NormalizationOps, RoPEPackedOps, Runtime,
    SamplingOps, ScalarOps, TypeConversionOps, UnaryOps,
};

use crate::config::GenerationConfig;

use super::executor::Executor;
use super::generation::executor_generate_qwen35::DecodeSetup;
use super::types::{GeneratedToken, PrefillCancel};
use super::vision_tower::NO_TOWER_ERROR;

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
    /// Encode `images` and expand `prompt_tokens` (one `<|image_pad|>` per
    /// image, in order) into a prefill plan at rope position 0, returning the
    /// combined SHA-256 media digest for prefix caching.
    ///
    /// The layout is checked before the tower runs: a marker mismatch or a
    /// plan longer than the context window is refused without encoding.
    ///
    /// # Errors
    ///
    /// No vision tower is loaded, the model is not `qwen35`, an image does
    /// not decode, the placeholders and images differ in count or order,
    /// or the expanded prompt exceeds `max_seq_len`.
    pub(crate) fn qwen35_image_plan(
        &self,
        prompt_tokens: &[u32],
        images: &[Vec<u8>],
    ) -> Result<(Qwen35PromptPlan<R>, [u8; 32])> {
        let tower = self
            .vision_tower
            .as_ref()
            .ok_or_else(|| anyhow!("{NO_TOWER_ERROR}"))?;
        let loaded = self.model()?;
        let LoadedModel::Qwen35(model) = loaded else {
            return Err(anyhow!(
                "image input needs a qwen35 model; the loaded model is {}",
                loaded.model_type()
            ));
        };
        let markers = tower.markers();
        let client = R::default_client(&self.device);
        let (embeds, media_digest) = tower.encode_raw_cached(&client, images)?;
        let grids: Vec<ImageGrid> = embeds.iter().map(|e| e.grid).collect();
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
        let plan = Qwen35PromptPlan::build(&client, model, prompt_tokens, &embeds, &markers, 0)
            .map_err(|e| anyhow!("image prompt plan: {e}"))?;
        Ok((plan, media_digest))
    }

    /// Generate from prompt ids that hold one `<|image_pad|>` per entry of
    /// `images`, encoded bytes in prompt order. Empty `images` runs
    /// [`Executor::generate`] unchanged.
    pub fn generate_with_images<'a>(
        &'a self,
        prompt_tokens: &'a [u32],
        images: &'a [Vec<u8>],
        gen_config: &'a GenerationConfig,
    ) -> impl Stream<Item = Result<GeneratedToken>> + 'a {
        self.generate_with_images_cancellable(
            prompt_tokens,
            images,
            gen_config,
            PrefillCancel::never(),
        )
    }

    /// [`Self::generate_with_images`], with a prefill that stops once
    /// `cancel` trips, as [`Executor::generate_cancellable`] stops.
    pub fn generate_with_images_cancellable<'a>(
        &'a self,
        prompt_tokens: &'a [u32],
        images: &'a [Vec<u8>],
        gen_config: &'a GenerationConfig,
        cancel: PrefillCancel<'a>,
    ) -> impl Stream<Item = Result<GeneratedToken>> + 'a {
        stream! {
            if images.is_empty() {
                let inner = self.generate_cancellable(prompt_tokens, gen_config, cancel);
                for await item in inner {
                    yield item;
                }
                return;
            }
            if prompt_tokens.is_empty() {
                yield Err(anyhow!("image prompt has no ids: the markers alone are missing"));
                return;
            }
            if let Some(llama) = self.qwen3vl_mrope_llama() {
                let inner =
                    self.generate_qwen3vl_images(llama, prompt_tokens, images, gen_config, cancel);
                for await item in inner {
                    yield item;
                }
                return;
            }
            let media_digest = self
                .vision_tower
                .as_ref()
                .ok_or_else(|| anyhow!("{NO_TOWER_ERROR}"))?
                .media_digest_for_raw(images);
            let max_seq_len = self.config.max_seq_len();
            let (plan, media_digest, prompt_rows) =
                if let Some((fed, kv_rows, _)) =
                    self.has_gdn_prefix_hit(prompt_tokens, Some(media_digest))
                {
                    (
                        None,
                        media_digest,
                        kv_rows.saturating_add(prompt_tokens.len() - fed),
                    )
                } else {
                    let (p, d) = self.qwen35_image_plan(prompt_tokens, images)?;
                    let rows = p.seq_len();
                    (Some(p), d, rows)
                };
            let max_tokens =
                crate::engine::token_budget(gen_config.max_tokens, max_seq_len, prompt_rows);
            let input = self.create_input_tensor(prompt_tokens)?;
            let sampler = self.sampler_state(prompt_tokens, gen_config)?;
            let setup = DecodeSetup {
                input,
                max_tokens,
                sampler,
                plan,
                media_digest: Some(media_digest),
            };
            let inner = self.generate_qwen35_with_fallback(
                prompt_tokens,
                gen_config,
                setup,
                Some(|| self.qwen35_image_plan(prompt_tokens, images)),
                cancel,
            );
            for await item in inner {
                yield item;
            }
        }
    }
}
