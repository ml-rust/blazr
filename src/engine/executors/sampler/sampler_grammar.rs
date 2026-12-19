//! One request's grammar state: the compiled DFA, its device copy, and the
//! host-side state the sampler advances after each token.
//!
//! The device mask allows a token by the rules of boostr's
//! `DeviceGrammarDfa`. An EOS id is allowed exactly in an accepting state.
//! A token with no bytes is never allowed. A token outside the mask is an
//! internal error here, never a silent step.

use std::sync::Arc;

use anyhow::{anyhow, Result};

use boostr::inference::grammar::json_schema::SchemaOptions;
use boostr::inference::grammar::{ByteDfa, CompileLimits, VocabBytes};
use boostr::model::ModelClient;
use boostr::ops::TensorOps;
use boostr::{
    ActivationOps, BinaryOps, ConvOps, DType, DeviceGrammarDfa, GrammarDfaOps, NormalizationOps,
    Runtime, SamplingOps, ScalarOps, TypeConversionOps, UnaryOps,
};

use crate::config::GenerationConfig;
use crate::engine::compile_constraint;
use crate::tokenizer::token_piece_bytes;

use super::super::executor::Executor;

/// The grammar a request decodes under, and where it stands.
pub(in crate::engine) struct GrammarState<R: Runtime<DType = DType>> {
    dfa: Arc<ByteDfa>,
    device: DeviceGrammarDfa<R>,
    vocab: VocabBytes,
    eos: Vec<u32>,
    /// The host-side DFA state. The device copy holds the same value.
    state: u32,
}

impl<R: Runtime<DType = DType>> GrammarState<R> {
    /// The device DFA the sampler masks logits with.
    pub(in crate::engine) fn device(&self) -> &DeviceGrammarDfa<R> {
        &self.device
    }

    /// The current DFA state.
    #[cfg(test)]
    pub(in crate::engine) fn state(&self) -> u32 {
        self.state
    }

    /// Snapshot the current DFA state id for O(1) rollback.
    pub(in crate::engine) fn snapshot(&self) -> u32 {
        self.state
    }

    /// Restore the host and device DFA cursor to a previously snapshotted `state`.
    pub(in crate::engine) fn restore(&mut self, state: u32) -> Result<()> {
        self.device
            .set_current_state(state)
            .map_err(|e| anyhow!("grammar error: the device DFA refused state {state}: {e}"))?;
        self.state = state;
        Ok(())
    }

    /// Compute the next DFA state after `token` from `state` without mutating `self`.
    ///
    /// An EOS id is allowed only in an accepting state and does not walk bytes.
    /// A non-EOS token with empty bytes or a forbidden transition returns `None`.
    pub(in crate::engine) fn try_step(&self, state: u32, token: u32) -> Option<u32> {
        if self.eos.contains(&token) {
            return self.dfa.is_accepting(state).then_some(state);
        }
        let bytes = self.vocab.token_bytes(token)?;
        if bytes.is_empty() {
            return None;
        }
        self.dfa.walk(state, bytes)
    }

    /// Clone this grammar cursor, sharing all immutable host and device tables.
    pub(in crate::engine) fn clone_cursor(&self) -> Self {
        Self {
            dfa: Arc::clone(&self.dfa),
            device: self.device.clone(),
            vocab: self.vocab.clone(),
            eos: self.eos.clone(),
            state: self.state,
        }
    }

    /// True when `token` is an EOS token for this grammar.
    pub(in crate::engine) fn is_eos(&self, token: u32) -> bool {
        self.eos.contains(&token)
    }

    /// True when the output so far is a complete match of the grammar.
    pub(in crate::engine) fn is_accepting(&self) -> bool {
        self.dfa.is_accepting(self.state)
    }

    /// Advance past `token`, on the host and on the device.
    ///
    /// An EOS id walks no bytes. A token the mask forbids is an error that
    /// names the token, its bytes and the state.
    pub(in crate::engine) fn advance(&mut self, token: u32) -> Result<()> {
        if self.eos.contains(&token) {
            if !self.is_accepting() {
                return Err(anyhow!(
                    "grammar error: EOS token {token} arrived in DFA state {}, which does not \
                     accept. The grammar mask allows EOS only in an accepting state",
                    self.state
                ));
            }
            return Ok(());
        }
        let bytes = self.vocab.token_bytes(token).ok_or_else(|| {
            anyhow!(
                "grammar error: token {token} is outside the grammar vocabulary of {} ids",
                self.vocab.len()
            )
        })?;
        let next = self
            .dfa
            .walk(self.state, bytes)
            .filter(|_| !bytes.is_empty())
            .ok_or_else(|| {
                anyhow!(
                    "grammar error: token {token} (bytes {bytes:?}) has no transition from DFA \
                     state {}. The grammar mask must forbid it",
                    self.state
                )
            })?;
        self.device
            .set_current_state(next)
            .map_err(|e| anyhow!("grammar error: the device DFA refused state {next}: {e}"))?;
        self.state = next;
        Ok(())
    }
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
        + GrammarDfaOps<R>
        + ModelClient<R>,
{
    /// The bytes every model token id adds to the output text, in id order.
    ///
    /// The first call builds them from the tokenizer. An id the tokenizer
    /// skips on decode, or does not know, gets no bytes, so no grammar
    /// allows it. EOS ids reach the mask through the EOS list instead.
    pub(in crate::engine) fn grammar_vocab(&self) -> Result<&VocabBytes> {
        if let Some(vocab) = self.grammar_vocab.get() {
            return Ok(vocab);
        }
        let tokenizer = self.tokenizer();
        let pieces = (0..self.vocab_size()).map(|id| match u32::try_from(id) {
            Ok(id) => token_piece_bytes(tokenizer, id),
            Err(_) => Vec::new(),
        });
        let vocab = VocabBytes::new(pieces)
            .map_err(|e| anyhow!("building the grammar vocabulary failed: {e}"))?;
        // A concurrent first call can win the set. Both built the same bytes.
        let _ = self.grammar_vocab.set(vocab);
        self.grammar_vocab
            .get()
            .ok_or_else(|| anyhow!("the grammar vocabulary is missing after it was built"))
    }

    /// The grammar state for `gen_config`, or `None` when it sets no constraint.
    ///
    /// Admission puts the compiled DFA in `gen_config.compiled`. Without it,
    /// or when it names another constraint, the constraint compiles here.
    ///
    /// # Errors
    ///
    /// An error when the constraint does not compile or the device upload
    /// fails. The request then never starts unconstrained.
    pub(in crate::engine) fn grammar_state(
        &self,
        gen_config: &GenerationConfig,
    ) -> Result<Option<GrammarState<R>>> {
        let Some(constraint) = gen_config.constraint.as_ref() else {
            return Ok(None);
        };
        let compiled = gen_config
            .compiled
            .as_ref()
            .filter(|compiled| compiled.source() == constraint);
        let dfa = match compiled {
            Some(compiled) => Arc::clone(compiled.dfa()),
            None => {
                let limits = CompileLimits::default();
                let dfa = compile_constraint(constraint, &SchemaOptions::default(), &limits)
                    .map_err(|e| anyhow!("the request's constraint does not compile: {e}"))?;
                Arc::new(dfa)
            }
        };
        let vocab = self.grammar_vocab()?.clone();
        // The mask allows these ids in an accepting state.
        let eos = self.eos_ids();
        let device = DeviceGrammarDfa::<R>::from_byte_dfa(&dfa, &vocab, &eos, self.device())
            .map_err(|e| anyhow!("uploading the grammar DFA failed: {e}"))?;
        tracing::debug!(states = dfa.num_states(), "grammar DFA ready");
        Ok(Some(GrammarState {
            state: dfa.start(),
            dfa,
            device,
            vocab,
            eos,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Constraint;
    use crate::engine::test_support::{
        check_two_field_instance, full_vocab_executor, two_field_bias, two_field_schema,
    };
    use crate::engine::FinishReason;

    #[tokio::test]
    async fn a_json_schema_run_ends_by_eos_on_a_valid_instance() -> Result<()> {
        let exec = std::sync::Arc::new(full_vocab_executor(None)?);
        for (temperature, seed) in [(0.0, None), (0.7, Some(11))] {
            let cfg = GenerationConfig {
                max_tokens: 40,
                temperature,
                seed,
                repeat_penalty: 1.0,
                logit_bias: two_field_bias(&exec)?,
                constraint: Some(Constraint::JsonSchema(two_field_schema())),
                ..GenerationConfig::default()
            };
            let result = exec.generate_text(&[1], &cfg).await?;
            check_two_field_instance(&result.text)?;
            assert_eq!(
                result.finish_reason,
                FinishReason::Eos,
                "temperature {temperature}: {:?}",
                result.text
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn json_object_mode_yields_an_object() -> Result<()> {
        let exec = std::sync::Arc::new(full_vocab_executor(None)?);
        let cfg = GenerationConfig {
            max_tokens: 40,
            repeat_penalty: 1.0,
            logit_bias: two_field_bias(&exec)?,
            constraint: Some(Constraint::JsonObject),
            ..GenerationConfig::greedy()
        };
        let result = exec.generate_text(&[1], &cfg).await?;
        let value: serde_json::Value = serde_json::from_str(&result.text)?;
        assert!(value.is_object(), "{:?}", result.text);
        assert_eq!(result.finish_reason, FinishReason::Eos);
        Ok(())
    }

    #[test]
    fn the_vocabulary_builds_once_per_executor() -> Result<()> {
        let exec = full_vocab_executor(None)?;
        let first = exec.grammar_vocab()?.clone();
        let second = exec.grammar_vocab()?;
        assert!(first.ptr_eq(second));
        assert_eq!(first.len(), exec.vocab_size());
        Ok(())
    }

    #[test]
    fn snapshot_restore_try_step_and_clone_cursor_preserve_state() -> Result<()> {
        let exec = full_vocab_executor(None)?;
        let cfg = GenerationConfig {
            constraint: Some(Constraint::Gbnf(r#"root ::= "ab""#.to_string())),
            ..GenerationConfig::greedy()
        };
        let grammar = exec
            .grammar_state(&cfg)?
            .ok_or_else(|| anyhow!("missing grammar state"))?;
        let eos = *exec
            .eos_ids()
            .first()
            .ok_or_else(|| anyhow!("missing EOS id"))?;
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

        let s0 = grammar.snapshot();
        assert_eq!(s0, grammar.state());
        assert_eq!(grammar.device().current_state(), s0);
        // EOS forbidden in non-accepting start state.
        assert_eq!(grammar.try_step(s0, eos), None);
        // 'b' forbidden in start state.
        assert_eq!(grammar.try_step(s0, tok_b), None);
        // try_step must not mutate self.
        let s1 = grammar
            .try_step(s0, tok_a)
            .ok_or_else(|| anyhow!("'a' must be allowed from start"))?;
        assert_eq!(grammar.state(), s0);
        assert_eq!(grammar.device().current_state(), s0);

        let mut cursor = grammar.clone_cursor();
        cursor.advance(tok_a)?;
        assert_eq!(cursor.state(), s1);
        assert_eq!(grammar.state(), s0);
        assert_eq!(cursor.try_step(s1, eos), None);
        let s2 = cursor
            .try_step(s1, tok_b)
            .ok_or_else(|| anyhow!("'b' must be allowed after 'a'"))?;
        cursor.advance(tok_b)?;
        assert_eq!(cursor.state(), s2);
        // EOS allowed in accepting state without advancing state.
        assert_eq!(cursor.try_step(s2, eos), Some(s2));
        // Rollback restores both host and device state.
        cursor.restore(s0)?;
        assert_eq!(cursor.state(), s0);
        assert_eq!(cursor.device().current_state(), s0);
        // Out-of-range state fails and leaves state unchanged.
        assert!(cursor.restore(u32::MAX).is_err());
        assert_eq!(cursor.state(), s0);
        assert_eq!(cursor.device().current_state(), s0);
        Ok(())
    }
}
