//! The parts of a speculative target that do not depend on the KV cache: the
//! client bound, the chunked forward, the logit bias, the greedy read and
//! the verify call.

use std::ops::Range;

use anyhow::anyhow;

use boostr::error::{Error, Result};
use boostr::inference::sampling::LogitBias;
use boostr::inference::speculative::{verify_logits, Draw, SampleRule, SpeculativeClient, Verdict};
use boostr::model::ModelClient;
use boostr::ops::TensorOps;
use boostr::{
    ActivationOps, BinaryOps, ConvOps, DType, GrammarDfaOps, NormalizationOps, Runtime,
    SamplingOps, ScalarOps, Tensor, TypeConversionOps, UnaryOps,
};

use crate::config::GenerationConfig;
use crate::engine::executor::Executor;
use crate::engine::executors::sampler::sampler_grammar::GrammarState;
use crate::engine::types::PrefillCancel;

/// The device client a speculative target needs.
pub trait TargetClient<R: Runtime<DType = DType>>:
    TensorOps<R>
    + ScalarOps<R>
    + ConvOps<R>
    + NormalizationOps<R>
    + UnaryOps<R>
    + ActivationOps<R>
    + BinaryOps<R>
    + TypeConversionOps<R>
    + SamplingOps<R>
    + GrammarDfaOps<R>
    + ModelClient<R>
    + boostr::quant::traits::DequantOps<R>
    + SpeculativeClient<R>
{
}

impl<R, C> TargetClient<R> for C
where
    R: Runtime<DType = DType>,
    C: TensorOps<R>
        + ScalarOps<R>
        + ConvOps<R>
        + NormalizationOps<R>
        + UnaryOps<R>
        + ActivationOps<R>
        + BinaryOps<R>
        + TypeConversionOps<R>
        + SamplingOps<R>
        + GrammarDfaOps<R>
        + ModelClient<R>
        + boostr::quant::traits::DequantOps<R>
        + SpeculativeClient<R>,
{
}

/// Read access to the logits of a target's last extend.
///
/// The decode loop reads logprobs through it, whatever cache the target uses.
pub(in crate::engine) trait LastLogits<R: Runtime<DType = DType>> {
    /// The `[1, M, vocab]` logits of the last extend before the bias, if any.
    ///
    /// Row `i` scores the prefix that ends with fed token `i`. The plain
    /// decode loops report logprobs from unbiased logits too.
    fn last_logits(&self) -> Option<&Tensor<R>>;
}

/// An anyhow error as a boostr inference error.
pub(super) fn inference_error(e: anyhow::Error) -> Error {
    Error::InferenceError {
        reason: format!("{e:#}"),
    }
}

/// Run `forward` over the token positions `0..len` in chunks of
/// `inference.prefill_chunk_size`, and join the logits rows in order.
///
/// `cancel` is read before each chunk, so a long prompt extend stops at a
/// chunk boundary once the caller leaves. A chunk size of 0 runs one forward.
///
/// # Errors
///
/// An error when a chunk's forward fails, the rows cannot be joined, or
/// `cancel` stopped the forward.
pub(super) fn chunked_logits<R>(
    exec: &Executor<R>,
    cancel: &PrefillCancel<'_>,
    len: usize,
    mut forward: impl FnMut(Range<usize>) -> anyhow::Result<Tensor<R>>,
) -> anyhow::Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    R::Client: TargetClient<R>,
{
    let chunk = exec.config().inference.prefill_chunk_size;
    let mut rows = Vec::new();
    let ran = cancel.run(0..len, chunk, |r| {
        rows.push(forward(r)?);
        Ok(())
    })?;
    if ran.is_none() {
        return Err(match len {
            0 => anyhow!("a forward needs at least one token; got none"),
            _ => anyhow!(
                "the forward over {len} tokens stopped at a chunk boundary: the caller left"
            ),
        });
    }
    if rows.len() == 1 {
        if let Some(only) = rows.pop() {
            return Ok(only);
        }
    }
    let refs: Vec<&Tensor<R>> = rows.iter().collect();
    Tensor::cat(&refs, 1)
        .map_err(|e| anyhow!("joining the logits of {} chunks failed: {e}", rows.len()))
}

/// The `[1, 1, vocab]` logit bias of `gen`, or none when it sets no bias.
///
/// # Errors
///
/// An error when the bias tensor cannot be built.
pub(in crate::engine::speculative) fn bias_tensor<R>(
    exec: &Executor<R>,
    gen: &GenerationConfig,
) -> anyhow::Result<Option<Tensor<R>>>
where
    R: Runtime<DType = DType>,
    R::Client: TargetClient<R>,
{
    if gen.logit_bias.is_empty() {
        return Ok(None);
    }
    let bias = LogitBias::new(&gen.logit_bias).to_tensor::<R>(
        exec.vocab_size(),
        DType::F32,
        exec.device(),
    )?;
    Ok(Some(bias))
}

/// Check that `logits` has one row per fed token, then add the bias.
///
/// Returns the logits and the biased logits. The bias casts to the logits
/// dtype on first use.
///
/// # Errors
///
/// An error when the logits shape has no row per token, or the cast or the
/// add fails.
pub(super) fn biased_rows<R>(
    exec: &Executor<R>,
    bias: &mut Option<Tensor<R>>,
    logits: Tensor<R>,
    rows: usize,
) -> anyhow::Result<(Tensor<R>, Tensor<R>)>
where
    R: Runtime<DType = DType>,
    R::Client: TargetClient<R>,
{
    let shape = logits.shape();
    if shape.len() != 3 || shape[1] != rows {
        return Err(anyhow!(
            "the forward over {rows} tokens returned logits of shape {shape:?}; \
             speculative verification needs one row per token"
        ));
    }
    let Some(bias) = bias.as_mut() else {
        return Ok((logits.clone(), logits));
    };
    if bias.dtype() != logits.dtype() {
        *bias = R::default_client(exec.device())
            .cast(bias, logits.dtype())
            .map_err(|e| anyhow!("casting logit_bias to {:?} failed: {e}", logits.dtype()))?;
    }
    let biased = logits
        .add(bias)
        .map_err(|e| anyhow!("logit_bias add failed: {e}"))?;
    Ok((logits, biased))
}

/// The greedy id of every row of `logits`, read to the host.
///
/// # Errors
///
/// An error when the argmax or the host read fails, or an id is outside the
/// `u32` range.
pub(super) fn greedy_ids<R>(exec: &Executor<R>, logits: &Tensor<R>) -> anyhow::Result<Vec<u32>>
where
    R: Runtime<DType = DType>,
    R::Client: TargetClient<R>,
{
    // [1, n, vocab] -> [1, n] ids on the device; n ids cross to the host.
    let ids = exec
        .argmax_ids(logits, 2)?
        .contiguous()?
        .try_to_vec::<i64>()?;
    ids.into_iter()
        .map(|id| {
            u32::try_from(id)
                .map_err(|_| anyhow!("argmax returned id {id}, outside the u32 token range"))
        })
        .collect()
}

/// The error of a verify forward that got no tokens.
pub(super) fn no_verify_tokens() -> Error {
    Error::InvalidArgument {
        arg: "tokens",
        reason: "a verify forward needs the last committed token; got no tokens".into(),
    }
}

/// Verify the drafts of `tokens` against the biased `rows` of their forward.
///
/// `fed` is the target's token history, with `tokens` already appended. Row 0
/// scores the cached tokens plus the last committed token. `draft_probs` is
/// the `[1, drafts, V]` draft distributions of a draft model, or `None` for
/// one-hot drafts.
///
/// # Errors
///
/// An error when the verify fails.
pub(super) fn verify_rows<R>(
    exec: &Executor<R>,
    biased: &Tensor<R>,
    fed: &[u32],
    tokens: &[u32],
    rule: &SampleRule,
    draw: Draw,
    draft_probs: Option<&Tensor<R>>,
) -> Result<Verdict>
where
    R: Runtime<DType = DType>,
    R::Client: TargetClient<R>,
{
    let drafts = tokens.get(1..).unwrap_or_default();
    let context = &fed[..fed.len().saturating_sub(drafts.len())];
    let client = R::default_client(exec.device());
    verify_logits(&client, biased, context, drafts, rule, draw, draft_probs)
}

/// Tracks the DFA state at each token position from `prompt_len - 1` onward,
/// aligned 1:1 with a target's `fed` token history.
///
/// Entry 0 of `state_after` holds the start state (corresponding to the last
/// prompt token `prompt[prompt_len - 1]`). Each subsequent entry holds the
/// state after stepping the generated or drafted token at that position.
pub(in crate::engine) struct GrammarCursor<R: Runtime<DType = DType>> {
    grammar: GrammarState<R>,
    prompt_len: usize,
    state_after: Vec<u32>,
}

impl<R: Runtime<DType = DType>> GrammarCursor<R> {
    /// Create a cursor anchored at `prompt_len`.
    pub(in crate::engine) fn new(grammar: GrammarState<R>, prompt_len: usize) -> Self {
        Self {
            grammar,
            prompt_len,
            state_after: Vec::new(),
        }
    }

    /// Truncate tracked DFA states to match a target rollback to `keep` tokens.
    pub(in crate::engine) fn truncate(&mut self, keep: usize) {
        let base = self.prompt_len.saturating_sub(1);
        self.state_after.truncate(keep.saturating_sub(base));
    }

    /// Mask `biased` (`[1, tokens.len(), vocab]`) for a decode step starting at
    /// `fed_before`. Prompt prefill forwards (`fed_before < prompt_len - 1`)
    /// are left unmasked.
    pub(in crate::engine) fn mask_step(
        &mut self,
        exec: &Executor<R>,
        biased: Tensor<R>,
        fed_before: usize,
        tokens: &[u32],
    ) -> anyhow::Result<Tensor<R>>
    where
        R::Client: TargetClient<R>,
    {
        if tokens.is_empty() {
            return Ok(biased);
        }
        let base = self.prompt_len.saturating_sub(1);
        if fed_before < base {
            if fed_before.saturating_add(tokens.len()) >= self.prompt_len {
                return Err(anyhow!(
                    "grammar error: forward {fed_before}..{} crosses prompt boundary {}; expected prefill to end before {}",
                    fed_before.saturating_add(tokens.len()),
                    base,
                    self.prompt_len,
                ));
            }
            return Ok(biased);
        }
        let first = tokens[0];
        let s0 = if fed_before == base {
            self.grammar.snapshot()
        } else {
            let prev = *self.state_after.last().ok_or_else(|| {
                anyhow!("grammar error: missing DFA state at position {fed_before}")
            })?;
            self.grammar.try_step(prev, first).ok_or_else(|| {
                anyhow!(
                    "grammar error: committed token {first} has no transition from DFA state {prev}"
                )
            })?
        };
        let mut row_states = Vec::with_capacity(tokens.len());
        row_states.push(s0);
        let mut cur = s0;
        for &draft in &tokens[1..] {
            let next = self.grammar.try_step(cur, draft).ok_or_else(|| {
                anyhow!("grammar error: draft token {draft} has no transition from DFA state {cur}")
            })?;
            row_states.push(next);
            cur = next;
        }
        let masked = mask_verify_rows(exec, &biased, &mut self.grammar, &row_states)?;
        self.state_after.extend_from_slice(&row_states);
        Ok(masked)
    }

    #[cfg(test)]
    pub(in crate::engine) fn state_after(&self) -> &[u32] {
        &self.state_after
    }

    #[cfg(test)]
    pub(in crate::engine) fn current_state(&self) -> u32 {
        self.grammar.snapshot()
    }
}

/// Mask each row `i` of `biased` (`[1, M, vocab]`) with `row_states[i]`.
///
/// Restores `grammar`'s original state before returning, including on error.
pub(in crate::engine) fn mask_verify_rows<R>(
    exec: &Executor<R>,
    biased: &Tensor<R>,
    grammar: &mut GrammarState<R>,
    row_states: &[u32],
) -> anyhow::Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    R::Client: TargetClient<R>,
{
    let shape = biased.shape();
    if shape.len() != 3 || shape[1] != row_states.len() {
        return Err(anyhow!(
            "grammar mask row count mismatch: logits shape {shape:?}, states {}",
            row_states.len()
        ));
    }
    let saved = grammar.snapshot();
    let result = (|| {
        let client = R::default_client(exec.device());
        if row_states.len() == 1 {
            grammar.restore(row_states[0])?;
            return client
                .grammar_dfa_mask_logits(biased, grammar.device())
                .map_err(|e| anyhow!("grammar_dfa_mask_logits failed: {e}"));
        }
        let mut masked = Vec::with_capacity(row_states.len());
        for (i, &state) in row_states.iter().enumerate() {
            grammar.restore(state)?;
            let row = biased.narrow(1, i, 1)?.contiguous()?;
            let m = client
                .grammar_dfa_mask_logits(&row, grammar.device())
                .map_err(|e| anyhow!("grammar_dfa_mask_logits failed: {e}"))?;
            masked.push(m);
        }
        let refs: Vec<&Tensor<R>> = masked.iter().collect();
        Tensor::cat(&refs, 1).map_err(|e| anyhow!("joining grammar-masked verify rows failed: {e}"))
    })();
    let restore_res = grammar.restore(saved);
    let out = result?;
    restore_res?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Constraint;
    use crate::engine::speculative::sample_rule;
    use crate::engine::test_support::full_vocab_executor;
    use boostr::CpuRuntime;

    #[test]
    fn grammar_cursor_tracks_and_rolls_back_across_steps() -> anyhow::Result<()> {
        let exec = full_vocab_executor(None)?;
        let vocab = exec.vocab_size();
        let cfg = GenerationConfig {
            constraint: Some(Constraint::Gbnf(r#"root ::= "abc""#.to_string())),
            ..GenerationConfig::greedy()
        };
        let grammar = exec
            .grammar_state(&cfg)?
            .ok_or_else(|| anyhow!("missing grammar state"))?;
        let tok_a = exec
            .tokenizer()
            .encode("a")
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("token 'a' missing"))?;
        let tok_b = exec
            .tokenizer()
            .encode("b")
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("token 'b' missing"))?;
        let tok_c = exec
            .tokenizer()
            .encode("c")
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("token 'c' missing"))?;

        let mut cursor = GrammarCursor::new(grammar, 2);
        // Prompt prefill of [1] leaves logits unmasked and state_after empty.
        let one =
            Tensor::<CpuRuntime>::from_slice(&vec![1.0f32; vocab], &[1, 1, vocab], exec.device())?;
        let prefill = cursor.mask_step(&exec, one, 0, &[1])?;
        assert!(prefill.to_vec::<f32>().iter().all(|&v| v == 1.0));
        assert!(cursor.state_after().is_empty());

        // Step 0: fed_before == prompt_len - 1 == 1, tokens = [prompt_last, 'a', 'b'].
        let three = Tensor::<CpuRuntime>::from_slice(
            &vec![1.0f32; 3 * vocab],
            &[1, 3, vocab],
            exec.device(),
        )?;
        let masked = cursor.mask_step(&exec, three, 1, &[2, tok_a, tok_b])?;
        let rows = masked.to_vec::<f32>();
        assert_eq!(rows[tok_a as usize], 1.0);
        assert_eq!(rows[tok_b as usize], f32::NEG_INFINITY);
        assert_eq!(rows[vocab + tok_b as usize], 1.0);
        assert_eq!(rows[2 * vocab + tok_c as usize], 1.0);
        assert_eq!(cursor.state_after().len(), 3);

        // Partial accept m = 1: truncate to keep = 1 + 2 = 3 -> keeps [s0, s_a].
        cursor.truncate(3);
        assert_eq!(cursor.state_after().len(), 2);

        // Reject all m = 0: truncate to keep = 1 + 1 = 2 -> keeps [s0].
        cursor.truncate(2);
        assert_eq!(cursor.state_after().len(), 1);
        assert_eq!(cursor.current_state(), cursor.state_after()[0]);

        // Step 1 after emitting correction 'a': fed_before == 2, tokens = ['a', 'b'].
        let two = Tensor::<CpuRuntime>::from_slice(
            &vec![1.0f32; 2 * vocab],
            &[1, 2, vocab],
            exec.device(),
        )?;
        let masked1 = cursor.mask_step(&exec, two, 2, &[tok_a, tok_b])?;
        let rows1 = masked1.to_vec::<f32>();
        assert_eq!(rows1[tok_b as usize], 1.0);
        assert_eq!(rows1[vocab + tok_c as usize], 1.0);
        assert_eq!(cursor.state_after().len(), 3);
        Ok(())
    }

    #[test]
    fn mask_verify_rows_restores_state_on_error_and_penalties_keep_neg_inf() -> anyhow::Result<()> {
        let exec = full_vocab_executor(None)?;
        let vocab = exec.vocab_size();
        let cfg = GenerationConfig {
            repeat_penalty: 1.2,
            presence_penalty: 0.5,
            frequency_penalty: 0.3,
            constraint: Some(Constraint::Gbnf(r#"root ::= "a""#.to_string())),
            ..GenerationConfig::greedy()
        };
        let mut grammar = exec
            .grammar_state(&cfg)?
            .ok_or_else(|| anyhow!("missing grammar state"))?;
        let tok_a = exec
            .tokenizer()
            .encode("a")
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("token 'a' missing"))?;
        let s0 = grammar.snapshot();
        let s1 = grammar
            .try_step(s0, tok_a)
            .ok_or_else(|| anyhow!("'a' must be allowed"))?;

        let one =
            Tensor::<CpuRuntime>::from_slice(&vec![0.0f32; vocab], &[1, 1, vocab], exec.device())?;
        // Wrong state count must error and leave grammar cursor at s0.
        assert!(mask_verify_rows(&exec, &one, &mut grammar, &[s1, s0]).is_err());
        assert_eq!(grammar.snapshot(), s0);
        assert_eq!(grammar.device().current_state(), s0);

        // Verify finite penalties preserve -inf mask on forbidden tokens.
        let masked = mask_verify_rows(&exec, &one, &mut grammar, &[s0])?;
        assert_eq!(grammar.snapshot(), s0);
        let rule = sample_rule(&cfg).ok_or_else(|| anyhow!("expected penalty rule"))?;
        let verdict = verify_rows(
            &exec,
            &masked,
            &[1, tok_a],
            &[1],
            &rule,
            Draw::for_step(0, 0),
            None,
        )?;
        assert_eq!(verdict.next, tok_a);
        Ok(())
    }
}
