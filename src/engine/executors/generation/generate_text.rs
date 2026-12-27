//! Non-streaming generation: each `*_text` method collects one stream.

use std::sync::Arc;

use anyhow::Result;
use futures::StreamExt;

use boostr::inference::speculative::SpeculativeClient;
use boostr::model::ModelClient;
use boostr::ops::TensorOps;
use boostr::quant::{DequantOps, QuantMatmulOps};
use boostr::{
    ActivationOps, BinaryOps, ConvOps, DType, NormalizationOps, RoPEPackedOps, Runtime,
    SamplingOps, ScalarOps, TypeConversionOps, UnaryOps,
};

use crate::config::GenerationConfig;
use crate::engine::StopMatcher;

use super::super::blocking_stream::{collect_on_decode_thread, DecodeJob};
use super::super::executor::Executor;
use super::super::types::{FinishReason, GeneratedToken, GenerationResult};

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
        + SpeculativeClient<R>,
{
    /// Generate text from already-encoded prompt ids and return the complete
    /// result with metadata.
    ///
    /// The ids come from the handler's checked encode. This path never
    /// re-tokenizes. The decode runs on its own thread, see
    /// `blocking_stream`.
    pub async fn generate_text(
        self: &Arc<Self>,
        prompt_tokens: &[u32],
        gen_config: &GenerationConfig,
    ) -> Result<GenerationResult>
    where
        Self: Send + Sync + 'static,
    {
        let job = DecodeJob::text(Arc::clone(self), prompt_tokens.to_vec(), gen_config.clone());
        collect_on_decode_thread(job).await
    }

    /// Non-streaming form of [`Executor::generate_multimodal`], with the
    /// stop-sequence and logprob handling of `generate_text`.
    pub async fn generate_multimodal_text(
        self: &Arc<Self>,
        prompt_tokens: &[u32],
        images: &[Vec<u8>],
        audio_segments: &[Vec<f32>],
        gen_config: &GenerationConfig,
    ) -> Result<GenerationResult>
    where
        Self: Send + Sync + 'static,
    {
        let job = DecodeJob::multimodal(
            Arc::clone(self),
            prompt_tokens.to_vec(),
            images.to_vec(),
            audio_segments.to_vec(),
            gen_config.clone(),
        );
        collect_on_decode_thread(job).await
    }

    /// Non-streaming form of [`Executor::generate_with_images`], with the
    /// stop-sequence and logprob handling of `generate_text`.
    pub async fn generate_images_text(
        self: &Arc<Self>,
        prompt_tokens: &[u32],
        images: &[Vec<u8>],
        gen_config: &GenerationConfig,
    ) -> Result<GenerationResult>
    where
        Self: Send + Sync + 'static,
    {
        let job = DecodeJob::images(
            Arc::clone(self),
            prompt_tokens.to_vec(),
            images.to_vec(),
            gen_config.clone(),
        );
        collect_on_decode_thread(job).await
    }
}

/// Drain a token stream into one `GenerationResult`: stop sequences cut the
/// text and finish with `Stop`, logprobs are kept when asked for, and the
/// prompt eval time is the time to the first token.
pub(in crate::engine) async fn collect_generation<S>(
    stream: S,
    prompt_token_count: usize,
    gen_config: &GenerationConfig,
) -> Result<GenerationResult>
where
    S: futures::Stream<Item = Result<GeneratedToken>>,
{
    let mut result = String::new();
    let mut matcher = StopMatcher::new(&gen_config.stop_sequences);
    let mut completion_tokens = 0usize;
    let mut finish_reason = FinishReason::Length;
    let mut stream = std::pin::pin!(stream);
    let prefill_start = std::time::Instant::now();
    let mut prompt_eval_duration_ms = 0u64;
    let mut token_logprobs: Vec<GeneratedToken> = Vec::new();
    let mut last_token = prefill_start;

    while let Some(token_result) = stream.next().await {
        let token = token_result?;
        completion_tokens += 1;

        // The first token closes the prompt eval. Each later one is an ITL
        // sample for the metrics and the SLO checks.
        let now = std::time::Instant::now();
        if completion_tokens == 1 {
            prompt_eval_duration_ms = now.duration_since(prefill_start).as_millis() as u64;
        } else {
            crate::telemetry::record::record_itl(now.duration_since(last_token).as_secs_f64());
        }
        last_token = now;

        let step = matcher.push(&token.text);
        result.push_str(&step.emit);

        if let Some(reason) = token.finish_reason {
            finish_reason = reason;
        }

        if gen_config.logprobs {
            token_logprobs.push(token);
        }

        // The text ends at the first stop, even when it sits inside a token.
        if step.stopped {
            return Ok(GenerationResult {
                text: result,
                prompt_tokens: prompt_token_count,
                completion_tokens,
                finish_reason: FinishReason::Stop,
                stop_sequence: step.stop_sequence,
                prompt_eval_duration_ms,
                token_logprobs: if gen_config.logprobs {
                    Some(token_logprobs)
                } else {
                    None
                },
            });
        }
    }

    // No stop matched: held-back text is part of the result.
    result.push_str(&matcher.finish());

    Ok(GenerationResult {
        text: result,
        prompt_tokens: prompt_token_count,
        completion_tokens,
        finish_reason,
        stop_sequence: None,
        prompt_eval_duration_ms,
        token_logprobs: if gen_config.logprobs {
            Some(token_logprobs)
        } else {
            None
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SpeculativeDecodingConfig;
    use crate::engine::test_support::seeded_executor;

    /// Token ids generated from a fixed prompt, greedy.
    async fn greedy_count(exec: &Arc<Executor<boostr::CpuRuntime>>) -> Result<(String, usize)> {
        let cfg = GenerationConfig {
            max_tokens: 6,
            temperature: 0.0,
            ..GenerationConfig::default()
        };
        let result = exec.generate_text(&[1, 2, 3], &cfg).await?;
        Ok((result.text, result.completion_tokens))
    }

    #[tokio::test]
    async fn enabled_speculation_leaves_greedy_text_unchanged() -> Result<()> {
        let plain = seeded_executor(0x5bec, None)?;
        let mut with_spec = seeded_executor(0x5bec, None)?;
        with_spec.config.inference.speculative = Some(SpeculativeDecodingConfig {
            enabled: true,
            ..SpeculativeDecodingConfig::default()
        });
        let (plain, with_spec) = (Arc::new(plain), Arc::new(with_spec));
        assert_eq!(greedy_count(&plain).await?, greedy_count(&with_spec).await?);
        Ok(())
    }
}
