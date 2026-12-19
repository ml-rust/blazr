//! The speculative plan of one request and the target each plan runs over.

use anyhow::Result;
use async_stream::stream;
use futures::Stream;

use boostr::inference::speculative::{Drafter, SpeculativeConfig, SpeculativeModel};
use boostr::{DType, RoPEPackedOps, Runtime};

use crate::config::{DrafterSpec, GenerationConfig};
use crate::engine::executor::Executor;
use crate::engine::executors::sampler::sampler_grammar::GrammarState;
use crate::engine::speculative::target_glue::{bias_tensor, LastLogits, TargetClient};
use crate::engine::speculative::{
    ContiguousTarget, Fallback, MtpDraftSource, PagedTarget, Qwen35MtpTarget, SpeculativePlan,
};
use crate::engine::types::{GeneratedToken, PrefillCancel};
use crate::telemetry::record::record_speculative_fallback;

/// Wraps a model-free [`Drafter`] and truncates proposals at the first token
/// forbidden by the grammar DFA.
struct GrammarLookup<R: Runtime<DType = DType>, D> {
    inner: D,
    grammar: GrammarState<R>,
    prompt_len: usize,
    start_state: u32,
    cached_gen_len: usize,
    cached_state: u32,
}

impl<R: Runtime<DType = DType>, D> GrammarLookup<R, D> {
    fn new(inner: D, grammar: GrammarState<R>, prompt_len: usize) -> Self {
        let start_state = grammar.snapshot();
        Self {
            inner,
            grammar,
            prompt_len,
            start_state,
            cached_gen_len: 0,
            cached_state: start_state,
        }
    }

    fn state_for(&mut self, context: &[u32]) -> Option<u32> {
        let generated = context.get(self.prompt_len..).unwrap_or_default();
        if generated.len() < self.cached_gen_len {
            self.cached_gen_len = 0;
            self.cached_state = self.start_state;
        }
        let mut state = self.cached_state;
        for &tok in &generated[self.cached_gen_len..] {
            state = self.grammar.try_step(state, tok)?;
        }
        self.cached_gen_len = generated.len();
        self.cached_state = state;
        Some(state)
    }
}

impl<R: Runtime<DType = DType>, D: Drafter> Drafter for GrammarLookup<R, D> {
    fn propose(&mut self, context: &[u32], k: usize) -> Vec<u32> {
        let Some(mut state) = self.state_for(context) else {
            return Vec::new();
        };
        let raw = self.inner.propose(context, k);
        let mut out = Vec::with_capacity(raw.len());
        for tok in raw {
            let Some(next) = self.grammar.try_step(state, tok) else {
                break;
            };
            out.push(tok);
            state = next;
            if self.grammar.is_eos(tok) {
                break;
            }
        }
        out
    }
}

impl<R: Runtime<DType = DType>> Executor<R>
where
    R::Client: TargetClient<R> + RoPEPackedOps<R>,
{
    /// The speculative plan of one request, or `None` for the plain path.
    ///
    /// With speculation on, a fallback logs its reason at debug level and
    /// counts in `blazr_speculative_fallbacks_total`. With it off, nothing
    /// logs or counts.
    pub(in crate::engine) fn speculative_route(
        &self,
        gen: &GenerationConfig,
        prompt: &[u32],
        max_tokens: usize,
    ) -> Option<SpeculativePlan> {
        match self.speculative_plan(gen, prompt, max_tokens) {
            Ok(plan) => Some(plan),
            Err(Fallback::Disabled) => None,
            Err(fallback) => {
                let reason = fallback.reason();
                tracing::debug!(reason, "speculative decoding skipped");
                record_speculative_fallback(reason);
                None
            }
        }
    }

    /// Decode `prompt` speculatively under `plan`.
    ///
    /// The target is a [`PagedTarget`] when the executor runs paged attention
    /// and a [`ContiguousTarget`] otherwise. A paged pool that cannot cover a
    /// step, or a model the paged kernel cannot serve, ends the stream with
    /// the error the plain paged path returns. Nothing falls back to plain
    /// decoding mid-request. A model drafter runs the draft model over its
    /// own contiguous KV cache, whatever cache the target uses.
    ///
    /// Each step runs one target forward and yields one or more tokens.
    /// Emitted token `j` of a step takes row `j` of that forward's logits
    /// for its logprobs. The last token of the final step carries the
    /// finish reason. Dropping the stream drops the request's KV cache.
    ///
    /// The target and the draft model run each extend in chunks of
    /// `inference.prefill_chunk_size` tokens and read `cancel` before each
    /// chunk. A cancel ends the stream with no item.
    pub(in crate::engine) fn generate_speculative<'a>(
        &'a self,
        prompt: &'a [u32],
        gen: &'a GenerationConfig,
        plan: SpeculativePlan,
        cancel: PrefillCancel<'a>,
    ) -> impl Stream<Item = Result<GeneratedToken>> + 'a {
        stream! {
            let SpeculativePlan { config, drafter } = plan;
            let paged = self.config.inference.paged_attention;
            let grammar = self.grammar_state(gen)?;
            let prompt_len = prompt.len();
            match drafter {
                DrafterSpec::PromptLookup(lookup) if paged => {
                    let target = PagedTarget::new(self, gen, prompt_len)?.with_cancel(cancel);
                    for await item in self.drive_prompt_lookup(
                        target,
                        lookup,
                        grammar,
                        PagedTarget::with_grammar,
                        prompt,
                        gen,
                        config,
                        cancel,
                    ) {
                        yield item;
                    }
                }
                DrafterSpec::PromptLookup(lookup) => {
                    let target = ContiguousTarget::new(self, gen, prompt_len, config.max_tokens)?
                        .with_cancel(cancel);
                    for await item in self.drive_prompt_lookup(
                        target,
                        lookup,
                        grammar,
                        move |t, g| t.with_grammar(g, prompt_len),
                        prompt,
                        gen,
                        config,
                        cancel,
                    ) {
                        yield item;
                    }
                }
                DrafterSpec::Model if paged => {
                    let target = PagedTarget::new(self, gen, prompt.len())?.with_cancel(cancel);
                    let drafter = self.model_drafter(gen, prompt.len(), &config, cancel)?;
                    for await item in self.drive_speculative(target, prompt, gen, config, drafter, cancel) {
                        yield item;
                    }
                }
                DrafterSpec::Model => {
                    let target = ContiguousTarget::new(self, gen, prompt.len(), config.max_tokens)?
                        .with_cancel(cancel);
                    let drafter = self.model_drafter(gen, prompt.len(), &config, cancel)?;
                    for await item in self.drive_speculative(target, prompt, gen, config, drafter, cancel) {
                        yield item;
                    }
                }
                DrafterSpec::Mtp => {
                    let qwen35 = match self.model()? {
                        boostr::model::LoadedModel::Qwen35(m) => m.as_ref(),
                        boostr::model::LoadedModel::Multimodal(m) => match m.llm() {
                            boostr::model::LoadedModel::Qwen35(inner) => inner.as_ref(),
                            other => {
                                yield Err(anyhow::anyhow!(
                                    "speculative mtp drafter requires qwen35 model, got {other:?}"
                                ));
                                return;
                            }
                        },
                        other => {
                            yield Err(anyhow::anyhow!(
                                "speculative mtp drafter requires qwen35 model, got {other:?}"
                            ));
                            return;
                        }
                    };
                    let dtype = self.config.kv_cache_dtype()?;
                    let bias = bias_tensor(self, gen)?;
                    let max_seq_len = prompt_len
                        .saturating_add(config.max_tokens)
                        .saturating_add(config.num_draft_tokens)
                        .min(self.config.max_seq_len());
                    let target =
                        Qwen35MtpTarget::new(qwen35, self.device().clone(), max_seq_len, dtype)?
                            .with_bias(bias);
                    for await item in
                        self.drive_speculative(target, prompt, gen, config, MtpDraftSource, cancel)
                    {
                        yield item;
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn drive_prompt_lookup<'a, M, D>(
        &'a self,
        target: M,
        lookup: D,
        grammar: Option<GrammarState<R>>,
        attach_grammar: impl FnOnce(M, GrammarState<R>) -> M + 'a,
        prompt: &'a [u32],
        gen: &'a GenerationConfig,
        config: SpeculativeConfig,
        cancel: PrefillCancel<'a>,
    ) -> impl Stream<Item = Result<GeneratedToken>> + 'a
    where
        M: SpeculativeModel + LastLogits<R> + 'a,
        D: Drafter + 'a,
    {
        stream! {
            if let Some(grammar) = grammar {
                let draft_grammar = grammar.clone_cursor();
                let target = attach_grammar(target, grammar);
                let drafter = GrammarLookup::new(lookup, draft_grammar, prompt.len());
                for await item in self.drive_speculative(target, prompt, gen, config, drafter, cancel) {
                    yield item;
                }
            } else {
                for await item in self.drive_speculative(target, prompt, gen, config, lookup, cancel) {
                    yield item;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use anyhow::anyhow;
    use boostr::inference::BlockAllocator;

    use super::super::test_rig::{
        assert_logprobs_close, count, shape, speculating, tie_free, twins, with_logprobs, CTX,
        REPETITIVE, SEED,
    };
    use super::*;
    use crate::config::Constraint;
    use crate::engine::requests::batch_test_rig::{
        alone_tokens, drain, greedy, ids, rig, rig_on, POOL, SEED as RIG_SEED, TINY_CTX,
    };
    use crate::engine::test_support::{
        check_two_field_instance, full_vocab_executor, seeded_executor, seeded_paged,
        two_field_bias, two_field_schema, PagedPool,
    };
    use crate::engine::FinishReason;
    use crate::telemetry::names;
    use crate::telemetry::test_recorder::TestRecorder;

    fn fallbacks(recorder: &TestRecorder, reason: &str) -> f64 {
        recorder
            .value(names::SPECULATIVE_FALLBACKS_TOTAL, &[("reason", reason)])
            .unwrap_or(0.0)
    }

    #[tokio::test]
    async fn host_sampler_features_fall_back_unchanged_and_count() -> Result<()> {
        let recorder = TestRecorder::install();
        let (plain, spec) = twins(CTX, 5)?;
        let base = GenerationConfig {
            temperature: 0.8,
            seed: Some(11),
            max_tokens: 12,
            ..GenerationConfig::default()
        };
        let cases = [
            (
                "mirostat",
                GenerationConfig {
                    mirostat_mode: 2,
                    ..base.clone()
                },
            ),
            (
                "dry",
                GenerationConfig {
                    dry_multiplier: 0.8,
                    ..base.clone()
                },
            ),
            (
                "typical",
                GenerationConfig {
                    typical_p: 0.95,
                    ..base.clone()
                },
            ),
            (
                "dynatemp",
                GenerationConfig {
                    dynatemp_range: 0.5,
                    ..base.clone()
                },
            ),
        ];
        let prompt = REPETITIVE[0];
        for (reason, cfg) in cases {
            let want = alone_tokens(&plain, prompt, &cfg).await?;
            let got = alone_tokens(&spec, prompt, &cfg).await?;
            assert_eq!(shape(&got), shape(&want), "{reason}");
            assert_eq!(fallbacks(&recorder, reason), 1.0, "{reason}");
        }
        assert_eq!(
            fallbacks(&recorder, "disabled"),
            0.0,
            "speculation off never counts"
        );
        assert_eq!(recorder.value(names::SPECULATIVE_EMITTED_TOTAL, &[]), None);
        Ok(())
    }

    #[tokio::test]
    async fn grammar_speculation_matches_plain_on_contiguous_and_paged_targets() -> Result<()> {
        let recorder = TestRecorder::install();
        let pool = PagedPool {
            block_size: 4,
            blocks: 16,
        };
        for paged in [None, Some(pool)] {
            let plain = std::sync::Arc::new(full_vocab_executor(paged)?);
            let spec = std::sync::Arc::new(speculating(full_vocab_executor(paged)?, 4));
            let bias = two_field_bias(&plain)?;
            let label = if paged.is_some() {
                "paged"
            } else {
                "contiguous"
            };
            for (temperature, seed) in [(0.0, None), (0.7, Some(11))] {
                let schema_cfg = GenerationConfig {
                    max_tokens: 40,
                    temperature,
                    seed,
                    repeat_penalty: 1.0,
                    logit_bias: bias.clone(),
                    constraint: Some(Constraint::JsonSchema(two_field_schema())),
                    ..GenerationConfig::default()
                };
                let want = plain.generate_text(&[1], &schema_cfg).await?;
                let got = spec.generate_text(&[1], &schema_cfg).await?;
                check_two_field_instance(&got.text)?;
                assert_eq!(got.finish_reason, FinishReason::Eos, "{label} schema");
                if temperature == 0.0 {
                    assert_eq!(got.text, want.text, "{label} schema greedy parity");
                }
            }
            let json_cfg = GenerationConfig {
                max_tokens: 40,
                repeat_penalty: 1.0,
                logit_bias: bias.clone(),
                constraint: Some(Constraint::JsonObject),
                ..GenerationConfig::greedy()
            };
            let want = plain.generate_text(&[1], &json_cfg).await?;
            let got = spec.generate_text(&[1], &json_cfg).await?;
            let parsed: serde_json::Value = serde_json::from_str(&got.text)?;
            assert!(parsed.is_object(), "{label} json_object: {:?}", got.text);
            assert_eq!(got.finish_reason, FinishReason::Eos, "{label} json_object");
            assert_eq!(got.text, want.text, "{label} json_object greedy parity");

            let gbnf_cfg = GenerationConfig {
                max_tokens: 16,
                repeat_penalty: 1.0,
                constraint: Some(Constraint::Gbnf(r#"root ::= "ok""#.to_string())),
                ..GenerationConfig::greedy()
            };
            let got = spec.generate_text(&[1], &gbnf_cfg).await?;
            assert_eq!(got.text, "ok", "{label} gbnf");
            assert_eq!(got.finish_reason, FinishReason::Eos, "{label} gbnf");

            // Multi-token prompt exercises fed_before < base on both targets;
            // the second call hits the paged prefix cache (skipped > 0).
            let multi_prompt = &[1, 2, 3, 4, 5, 6];
            let want_multi = plain.generate_text(multi_prompt, &gbnf_cfg).await?;
            for run in 0..2 {
                let got_multi = spec.generate_text(multi_prompt, &gbnf_cfg).await?;
                assert_eq!(got_multi.text, "ok", "{label} multi gbnf run {run}");
                assert_eq!(
                    got_multi.text, want_multi.text,
                    "{label} multi gbnf parity run {run}"
                );
                assert_eq!(
                    got_multi.finish_reason,
                    FinishReason::Eos,
                    "{label} multi gbnf run {run}"
                );
            }
        }
        // Record metrics on the test thread; generate_text runs on a separate decode thread.
        let spec_meas = speculating(full_vocab_executor(None)?, 4);
        let gbnf_meas = GenerationConfig {
            max_tokens: 16,
            repeat_penalty: 1.0,
            constraint: Some(Constraint::Gbnf(r#"root ::= "ok""#.to_string())),
            ..GenerationConfig::greedy()
        };
        let tokens = alone_tokens(&spec_meas, &[1], &gbnf_meas).await?;
        let text: String = tokens.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(text, "ok");
        assert_eq!(
            tokens.last().and_then(|t| t.finish_reason),
            Some(FinishReason::Eos)
        );
        assert!(count(&recorder, names::SPECULATIVE_EMITTED_TOTAL) > 0.0);
        assert_eq!(fallbacks(&recorder, "grammar"), 0.0);
        Ok(())
    }

    #[tokio::test]
    async fn the_batched_route_ignores_the_setting() -> Result<()> {
        let recorder = TestRecorder::install();
        let mut plain = rig(POOL)?;
        let on = speculating(seeded_executor(RIG_SEED, Some(POOL))?, 5);
        let mut on = rig_on(on, POOL, TINY_CTX)?;
        let prompt = [1, 2, 3];
        let mut a = plain.scheduler.submit(prompt.to_vec(), greedy(6))?;
        drain(&mut plain).await?;
        let mut b = on.scheduler.submit(prompt.to_vec(), greedy(6))?;
        drain(&mut on).await?;
        assert_eq!(ids(&mut b)?, ids(&mut a)?);
        assert!(!recorder.render().contains("blazr_speculative_"));
        // The single-sequence paged path speculates and counts no fallback.
        let want = alone_tokens(&plain.executor, &prompt, &greedy(6)).await?;
        let got = alone_tokens(&on.executor, &prompt, &greedy(6)).await?;
        assert_eq!(shape(&got), shape(&want));
        assert_eq!(fallbacks(&recorder, "paged_attention"), 0.0);
        Ok(())
    }

    #[tokio::test]
    async fn a_paged_executor_speculates_as_plain_paged_greedy() -> Result<()> {
        let recorder = TestRecorder::install();
        let pool = PagedPool {
            block_size: 4,
            blocks: 16,
        };
        let plain = seeded_paged(SEED, pool, CTX, false)?;
        let spec = speculating(seeded_paged(SEED, pool, CTX, false)?, 5);
        let prompt = tie_free(&plain, &REPETITIVE, 12).await?;
        let gen = with_logprobs(12);
        let want = alone_tokens(&plain, prompt, &gen).await?;
        let got = alone_tokens(&spec, prompt, &gen).await?;
        assert_eq!(shape(&got), shape(&want));
        assert_logprobs_close(&got, &want, "paged");
        assert!(count(&recorder, names::SPECULATIVE_EMITTED_TOTAL) > 0.0);
        assert!(!recorder
            .render()
            .contains(names::SPECULATIVE_FALLBACKS_TOTAL));
        let free = spec
            .shared_allocator()
            .ok_or_else(|| anyhow!("the executor has no shared allocator"))?
            .lock()
            .map_err(|e| anyhow!("lock poisoned: {e}"))?
            .free_block_count();
        assert_eq!(free, pool.blocks, "the request returned its blocks");
        Ok(())
    }
}
