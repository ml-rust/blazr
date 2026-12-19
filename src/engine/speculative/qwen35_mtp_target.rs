//! Rollback-capable Qwen3.5 speculative target with built-in MTP drafting.
//!
//! Full-attention layers use a [`LayeredKvCache`] that truncates in O(1).
//! Gated DeltaNet layers carry fixed-size recurrent `(conv, ssm)` state with
//! no per-position history, so before each multi-token verify forward the
//! target snapshots `gdn` into `gdn_checkpoint`. On [`SpeculativeModel::truncate`],
//! it restores `gdn_checkpoint` in place and replays only the accepted suffix
//! through [`Qwen35Model::forward_qwen35_with_hidden`] so recurrent state is
//! bit-exact with eager greedy decoding.

use boostr::error::{Error, Result};
use boostr::inference::speculative::{
    verify_logits, DraftSource, Draw, SampleRule, SpeculativeModel, Verdict,
};
use boostr::inference::{LayeredGdnState, LayeredKvCache, LayeredKvCacheConfig};
use boostr::model::qwen35::Qwen35Model;
use boostr::{DType, Runtime, Tensor, TypeConversionOps};

use super::target_glue::{no_verify_tokens, LastLogits, TargetClient};

/// One batch-1 Qwen3.5 sequence implementing [`SpeculativeModel`] with
/// checkpoint-and-replay GDN rollback and built-in MTP drafting.
pub(in crate::engine) struct Qwen35MtpTarget<'a, R: Runtime<DType = DType>> {
    model: &'a Qwen35Model<R>,
    device: R::Device,
    kv: LayeredKvCache<R>,
    gdn: LayeredGdnState<R>,
    gdn_checkpoint: LayeredGdnState<R>,
    gdn_checkpoint_len: usize,
    last_hidden_checkpoint: Option<Tensor<R>>,
    mtp_kv: LayeredKvCache<R>,
    last_hidden: Option<Tensor<R>>,
    last_logits: Option<Tensor<R>>,
    bias: Option<Tensor<R>>,
    fed_tokens: Vec<u32>,
    vocab_ids: Option<Tensor<R>>,
}

impl<'a, R> Qwen35MtpTarget<'a, R>
where
    R: Runtime<DType = DType>,
    R::Client: TargetClient<R>,
{
    /// Allocate attention KV, GDN state, GDN checkpoint, and MTP KV caches for
    /// a single sequence of up to `max_seq_len` tokens.
    pub(in crate::engine) fn new(
        model: &'a Qwen35Model<R>,
        device: R::Device,
        max_seq_len: usize,
        dtype: DType,
    ) -> anyhow::Result<Self> {
        let attn = model.attention_config();
        let kv_cfg = LayeredKvCacheConfig {
            batch_size: 1,
            num_kv_heads: attn.num_kv_heads,
            initial_capacity: max_seq_len.max(1),
            max_seq_len: max_seq_len.max(1),
            head_dim: attn.head_dim,
            dtype,
        };
        let kv = LayeredKvCache::new(model.num_attention_layers(), &kv_cfg, &device)?;
        let gdn = LayeredGdnState::zeros(
            model.num_gdn_layers(),
            model.gdn_config(),
            1,
            dtype,
            &device,
        )?;
        let gdn_checkpoint = LayeredGdnState::zeros(
            model.num_gdn_layers(),
            model.gdn_config(),
            1,
            dtype,
            &device,
        )?;
        let mtp_layers = model.mtp().map_or(0, |head| head.num_layers());
        let mtp_kv = LayeredKvCache::new(mtp_layers, &kv_cfg, &device)?;
        Ok(Self {
            model,
            device,
            kv,
            gdn,
            gdn_checkpoint,
            gdn_checkpoint_len: 0,
            last_hidden_checkpoint: None,
            mtp_kv,
            last_hidden: None,
            last_logits: None,
            bias: None,
            fed_tokens: Vec::new(),
            vocab_ids: None,
        })
    }

    /// Attach an optional `[1, 1, vocab]` logit bias tensor added before verify
    /// and argmax.
    pub(in crate::engine) fn with_bias(mut self, bias: Option<Tensor<R>>) -> Self {
        self.bias = bias;
        self
    }

    /// Tokens currently reflected in `kv` and `gdn`.
    #[cfg(test)]
    pub(in crate::engine) fn fed_tokens(&self) -> &[u32] {
        &self.fed_tokens
    }

    /// Current GDN recurrent state (for rollback parity checks).
    #[cfg(test)]
    pub(in crate::engine) fn gdn_state(&self) -> &LayeredGdnState<R> {
        &self.gdn
    }

    /// Last hidden state row `[1, 1, hidden]` (for rollback parity checks).
    #[cfg(test)]
    pub(in crate::engine) fn last_hidden(&self) -> Option<&Tensor<R>> {
        self.last_hidden.as_ref()
    }

    /// Reset the MTP head KV cache so each fresh draft chain starts at position 0.
    pub(in crate::engine) fn reset_mtp_cache(&mut self) -> Result<()> {
        self.mtp_kv.truncate(0)
    }

    /// Propose the next draft token using `model.mtp()` and argmax over the
    /// shared `lm_head`.
    ///
    /// Chains `self.last_hidden` forward with the returned MTP hidden state so
    /// repeated calls propose tokens `1..=k` autoregressively.
    pub(in crate::engine) fn draft_next_token(&mut self, last_token: u32) -> Result<u32> {
        let mtp = self.model.mtp().ok_or_else(|| Error::ModelError {
            reason: "qwen35 mtp: model has no loaded MTP head".into(),
        })?;
        let prev_hidden = self
            .last_hidden
            .clone()
            .ok_or_else(|| Error::InferenceError {
                reason: "qwen35 mtp: draft_next_token called before any forward step".into(),
            })?;
        let client = R::default_client(&self.device);
        let tok = Tensor::<R>::from_slice(&[last_token as i64], &[1, 1], &self.device)?;
        let next_embed = self.model.embed_tokens(&client, &tok)?;
        let pos = self.mtp_kv.seq_len();
        let (mtp_hidden, mtp_normed) =
            mtp.forward_step(&next_embed, &prev_hidden, &mut self.mtp_kv, pos, &client)?;
        let hidden_size = self.model.config().hidden_size;
        let normed_2d = mtp_normed.reshape(&[1, hidden_size])?;
        let vocab = self.model.config().vocab_size;
        if self.vocab_ids.is_none() {
            let ids: Vec<i64> = (0..vocab as i64).collect();
            self.vocab_ids = Some(Tensor::<R>::from_slice(&ids, &[1, vocab], &self.device)?);
        }
        let candidates = self
            .vocab_ids
            .as_ref()
            .ok_or_else(|| Error::InferenceError {
                reason: "qwen35 mtp: missing candidate vocabulary tensor".into(),
            })?;
        let logits = self
            .model
            .candidate_logits(&client, &normed_2d, candidates)?;
        let argmax = logits.argmax(1, false)?.contiguous()?.try_to_vec::<i64>()?;
        let next = *argmax.first().ok_or_else(|| Error::InferenceError {
            reason: "qwen35 mtp: argmax returned no token id".into(),
        })?;
        let next_u32 = u32::try_from(next).map_err(|_| Error::InferenceError {
            reason: format!("qwen35 mtp: argmax returned out-of-range id {next}"),
        })?;
        self.last_hidden = Some(mtp_hidden);
        Ok(next_u32)
    }

    fn apply_bias(&mut self, client: &R::Client, logits: Tensor<R>) -> Result<Tensor<R>> {
        let Some(bias) = self.bias.as_mut() else {
            return Ok(logits);
        };
        if bias.dtype() != logits.dtype() {
            *bias = client.cast(bias, logits.dtype())?;
        }
        Ok(logits.add(bias)?)
    }

    fn forward_and_checkpoint(&mut self, tokens: &[u32]) -> Result<(Tensor<R>, Tensor<R>)> {
        let client = R::default_client(&self.device);
        let start = self.fed_tokens.len();
        self.gdn_checkpoint.copy_from(&client, &self.gdn)?;
        self.gdn_checkpoint_len = start;
        self.last_hidden_checkpoint = self.last_hidden.clone();

        let ids: Vec<i64> = tokens.iter().map(|&id| id as i64).collect();
        let input = Tensor::<R>::from_slice(&ids, &[1, ids.len()], &self.device)?;
        let (logits, hidden) = self.model.forward_qwen35_with_hidden(
            &client,
            &input,
            &mut self.kv,
            &mut self.gdn,
            start,
        )?;
        let last_row = hidden.narrow(1, tokens.len() - 1, 1)?.contiguous()?;
        self.last_hidden = Some(last_row);
        self.last_logits = Some(logits.clone());
        self.fed_tokens.extend_from_slice(tokens);
        let biased = self.apply_bias(&client, logits)?;
        Ok((biased, hidden))
    }

    fn greedy_ids(&self, logits: &Tensor<R>) -> Result<Vec<u32>> {
        let ids = logits.argmax(2, false)?.contiguous()?.try_to_vec::<i64>()?;
        ids.into_iter()
            .map(|id| {
                u32::try_from(id).map_err(|_| Error::InferenceError {
                    reason: format!("qwen35 mtp: argmax returned id {id}, outside u32 range"),
                })
            })
            .collect()
    }
}

impl<R> LastLogits<R> for Qwen35MtpTarget<'_, R>
where
    R: Runtime<DType = DType>,
    R::Client: TargetClient<R>,
{
    fn last_logits(&self) -> Option<&Tensor<R>> {
        self.last_logits.as_ref()
    }
}

impl<R> SpeculativeModel for Qwen35MtpTarget<'_, R>
where
    R: Runtime<DType = DType>,
    R::Client: TargetClient<R>,
{
    fn vocab_size(&self) -> usize {
        self.model.config().vocab_size
    }

    fn len(&self) -> usize {
        self.fed_tokens.len()
    }

    fn truncate(&mut self, len: usize) -> Result<()> {
        let cur = self.fed_tokens.len();
        if len > cur {
            return Err(Error::InvalidArgument {
                arg: "len",
                reason: format!("cannot truncate Qwen3.5 MTP cache of {cur} tokens to {len}"),
            });
        }
        self.kv.truncate(len)?;
        self.mtp_kv.truncate(0)?;
        if len < cur {
            let client = R::default_client(&self.device);
            if len >= self.gdn_checkpoint_len {
                self.gdn.copy_from(&client, &self.gdn_checkpoint)?;
                let ckpt_len = self.gdn_checkpoint_len;
                if len == ckpt_len {
                    self.last_hidden = self.last_hidden_checkpoint.clone();
                } else {
                    let replay_ids: Vec<i64> = self.fed_tokens[ckpt_len..len]
                        .iter()
                        .map(|&id| id as i64)
                        .collect();
                    let input =
                        Tensor::<R>::from_slice(&replay_ids, &[1, replay_ids.len()], &self.device)?;
                    self.kv.truncate(ckpt_len)?;
                    let (_logits, hidden) = self.model.forward_qwen35_with_hidden(
                        &client,
                        &input,
                        &mut self.kv,
                        &mut self.gdn,
                        ckpt_len,
                    )?;
                    let last_row = hidden.narrow(1, replay_ids.len() - 1, 1)?.contiguous()?;
                    self.last_hidden = Some(last_row);
                }
            } else {
                self.gdn.reset(&client)?;
                self.kv.truncate(0)?;
                if len > 0 {
                    let replay_ids: Vec<i64> =
                        self.fed_tokens[..len].iter().map(|&id| id as i64).collect();
                    let input =
                        Tensor::<R>::from_slice(&replay_ids, &[1, replay_ids.len()], &self.device)?;
                    let (_logits, hidden) = self.model.forward_qwen35_with_hidden(
                        &client,
                        &input,
                        &mut self.kv,
                        &mut self.gdn,
                        0,
                    )?;
                    let last_row = hidden.narrow(1, replay_ids.len() - 1, 1)?.contiguous()?;
                    self.last_hidden = Some(last_row);
                } else {
                    self.last_hidden = None;
                }
                self.gdn_checkpoint.copy_from(&client, &self.gdn)?;
                self.gdn_checkpoint_len = len;
                self.last_hidden_checkpoint = self.last_hidden.clone();
            }
            self.fed_tokens.truncate(len);
        }
        Ok(())
    }

    fn extend_greedy(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let (biased, _hidden) = self.forward_and_checkpoint(tokens)?;
        self.greedy_ids(&biased)
    }

    fn extend_sampled(&mut self, tokens: &[u32], rule: &SampleRule, draw: Draw) -> Result<Verdict> {
        if tokens.is_empty() {
            return Err(no_verify_tokens());
        }
        let (biased, _hidden) = self.forward_and_checkpoint(tokens)?;
        let drafts = tokens.get(1..).unwrap_or_default();
        let context = &self.fed_tokens[..self.fed_tokens.len().saturating_sub(drafts.len())];
        let client = R::default_client(&self.device);
        verify_logits(&client, &biased, context, drafts, rule, draw, None)
    }
}

/// Zero-sized [`DraftSource`] that drafts `1..=k` tokens from
/// [`Qwen35MtpTarget::draft_next_token`] and verifies them against the trunk.
pub(in crate::engine) struct MtpDraftSource;

impl<R> DraftSource<Qwen35MtpTarget<'_, R>> for MtpDraftSource
where
    R: Runtime<DType = DType>,
    R::Client: TargetClient<R>,
{
    fn draft_and_verify(
        &mut self,
        model: &mut Qwen35MtpTarget<'_, R>,
        _context: &[u32],
        k: usize,
        rule: Option<&SampleRule>,
        draw: Draw,
        feed: &mut Vec<u32>,
    ) -> Result<Verdict> {
        let vocab = model.vocab_size();
        if k > 0 {
            model.reset_mtp_cache()?;
            let mut last = *feed.last().ok_or_else(no_verify_tokens)?;
            for _ in 0..k {
                let next = model.draft_next_token(last)?;
                if (next as usize) >= vocab {
                    break;
                }
                feed.push(next);
                last = next;
            }
        }
        let drafts = feed.get(1..).ok_or_else(no_verify_tokens)?;
        match rule {
            None => {
                let ids = model.extend_greedy(feed)?;
                if ids.len() != drafts.len() + 1 {
                    return Err(Error::InferenceError {
                        reason: format!(
                            "extend_greedy returned {} ids for {} drafts",
                            ids.len(),
                            drafts.len()
                        ),
                    });
                }
                if let Some((j, &id)) = ids
                    .iter()
                    .enumerate()
                    .find(|&(_, &id)| (id as usize) >= vocab)
                {
                    return Err(Error::InferenceError {
                        reason: format!(
                            "extend_greedy returned id {id} at row {j}, outside vocab {vocab}"
                        ),
                    });
                }
                let accepted = drafts.iter().zip(&ids).take_while(|(d, a)| d == a).count();
                Ok(Verdict {
                    accepted,
                    next: ids[accepted],
                })
            }
            Some(rule) => {
                let verdict = model.extend_sampled(feed, rule, draw)?;
                if verdict.accepted > drafts.len() {
                    return Err(Error::InferenceError {
                        reason: format!(
                            "extend_sampled accepted {} drafts of {}",
                            verdict.accepted,
                            drafts.len()
                        ),
                    });
                }
                if (verdict.next as usize) >= vocab {
                    return Err(Error::InferenceError {
                        reason: format!(
                            "extend_sampled returned id {}, outside vocab {vocab}",
                            verdict.next
                        ),
                    });
                }
                Ok(verdict)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use boostr::model::config::{GdnConfig, HybridConfig, Qwen35AttentionConfig, UniversalConfig};
    use boostr::model::qwen35::Qwen35MtpHead;
    use boostr::model::LoadedModel;
    use boostr::{CpuDevice, CpuRuntime, VarBuilder, VarMap};

    use crate::config::DrafterSpec;
    use crate::engine::speculative::eligibility::load_fallback;
    use crate::engine::speculative::Fallback;

    const HIDDEN: usize = 8;
    const VOCAB: usize = 16;
    const MAX_POS: usize = 32;
    const INTER: usize = 16;
    const H_K: usize = 2;
    const H_V: usize = 4;
    const S: usize = 4;
    const KERNEL: usize = 4;
    const H: usize = 2;
    const H_KV: usize = 1;
    const HD: usize = 8;
    const ROPE_DIM: usize = 4;

    fn tiny_qwen35_config() -> UniversalConfig {
        UniversalConfig {
            model_type: "qwen35".into(),
            vocab_size: VOCAB,
            hidden_size: HIDDEN,
            num_layers: 2,
            max_seq_len: MAX_POS,
            intermediate_size: Some(INTER),
            rms_norm_eps: 1e-6,
            attention: None,
            ssm: None,
            moe: None,
            hybrid_layers: Some(HybridConfig::from_full_attention_interval(2, 2)),
            tie_word_embeddings: false,
            grow_vocab: false,
            vision: None,
            audio: None,
            gdn: Some(GdnConfig {
                hidden_size: HIDDEN,
                conv_kernel: KERNEL,
                state_size: S,
                key_heads: H_K,
                value_heads: H_V,
                inner_size: H_V * S,
                rms_eps: 1e-6,
                chunk_size: 64,
                v_grouped: false,
            }),
            qwen35_attention: Some(Qwen35AttentionConfig {
                hidden_size: HIDDEN,
                num_heads: H,
                num_kv_heads: H_KV,
                head_dim: HD,
                rope_dim: ROPE_DIM,
                rope_sections: [1, 1, 0, 0],
                rope_theta: 10_000.0,
                rms_eps: 1e-6,
            }),
            hadamard: None,
            block: Default::default(),
            quant_formats: Vec::new(),
        }
    }

    fn det_tensor(
        device: &CpuDevice,
        seed: &mut u64,
        shape: &[usize],
        scale: f32,
    ) -> Tensor<CpuRuntime> {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5) * 2.0 * scale
            })
            .collect();
        Tensor::<CpuRuntime>::from_slice(&data, shape, device).unwrap()
    }

    fn insert(
        map: &mut VarMap<CpuRuntime>,
        device: &CpuDevice,
        seed: &mut u64,
        name: &str,
        shape: &[usize],
        scale: f32,
    ) {
        map.insert(name.into(), det_tensor(device, seed, shape, scale));
    }

    fn build_qwen35_model(device: &CpuDevice, with_mtp: bool) -> Qwen35Model<CpuRuntime> {
        let cfg = tiny_qwen35_config();
        let gdn = cfg.gdn.as_ref().unwrap();
        let attn = cfg.qwen35_attention.as_ref().unwrap();
        let mut seed = 0x51a7_3501u64;
        let mut map = VarMap::<CpuRuntime>::new();

        insert(
            &mut map,
            device,
            &mut seed,
            "model.embed_tokens.weight",
            &[VOCAB, HIDDEN],
            0.2,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            "model.norm.weight",
            &[HIDDEN],
            1.0,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            "lm_head.weight",
            &[VOCAB, HIDDEN],
            0.2,
        );

        let p0 = "model.layers.0";
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p0}.input_layernorm.weight"),
            &[HIDDEN],
            1.0,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p0}.post_attention_layernorm.weight"),
            &[HIDDEN],
            1.0,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p0}.mlp.gate_proj.weight"),
            &[INTER, HIDDEN],
            0.1,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p0}.mlp.up_proj.weight"),
            &[INTER, HIDDEN],
            0.1,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p0}.mlp.down_proj.weight"),
            &[HIDDEN, INTER],
            0.1,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p0}.linear_attn.in_proj_qkv.weight"),
            &[gdn.qkv_dim(), HIDDEN],
            0.1,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p0}.linear_attn.conv1d.weight"),
            &[gdn.qkv_dim(), 1, KERNEL],
            0.1,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p0}.linear_attn.in_proj_z.weight"),
            &[gdn.value_dim(), HIDDEN],
            0.1,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p0}.linear_attn.alpha_proj.weight"),
            &[H_V, HIDDEN],
            0.1,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p0}.linear_attn.beta_proj.weight"),
            &[H_V, HIDDEN],
            0.1,
        );
        let a_neg: Vec<f32> = (0..H_V).map(|i| -0.5 - 0.1 * i as f32).collect();
        map.insert(
            format!("{p0}.linear_attn.a_neg_exp"),
            Tensor::<CpuRuntime>::from_slice(&a_neg, &[H_V], device).unwrap(),
        );
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p0}.linear_attn.dt_bias"),
            &[H_V],
            0.1,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p0}.linear_attn.norm.weight"),
            &[S],
            1.0,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p0}.linear_attn.out_proj.weight"),
            &[HIDDEN, gdn.value_dim()],
            0.1,
        );

        let p1 = "model.layers.1";
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p1}.input_layernorm.weight"),
            &[HIDDEN],
            1.0,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p1}.post_attention_layernorm.weight"),
            &[HIDDEN],
            1.0,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p1}.mlp.gate_proj.weight"),
            &[INTER, HIDDEN],
            0.1,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p1}.mlp.up_proj.weight"),
            &[INTER, HIDDEN],
            0.1,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p1}.mlp.down_proj.weight"),
            &[HIDDEN, INTER],
            0.1,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p1}.self_attn.q_proj.weight"),
            &[attn.q_gate_dim(), HIDDEN],
            0.1,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p1}.self_attn.k_proj.weight"),
            &[attn.kv_dim(), HIDDEN],
            0.1,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p1}.self_attn.v_proj.weight"),
            &[attn.kv_dim(), HIDDEN],
            0.1,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p1}.self_attn.o_proj.weight"),
            &[HIDDEN, attn.q_dim()],
            0.1,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p1}.self_attn.q_norm.weight"),
            &[HD],
            1.0,
        );
        insert(
            &mut map,
            device,
            &mut seed,
            &format!("{p1}.self_attn.k_norm.weight"),
            &[HD],
            1.0,
        );

        let mut vb = VarBuilder::new(&mut map, device);
        let model = Qwen35Model::<CpuRuntime>::from_varbuilder(&mut vb, &cfg).unwrap();
        if !with_mtp {
            return model;
        }

        let mut mtp_map = VarMap::<CpuRuntime>::new();
        insert(
            &mut mtp_map,
            device,
            &mut seed,
            "mtp.pre_fc_norm_embedding.weight",
            &[HIDDEN],
            1.0,
        );
        insert(
            &mut mtp_map,
            device,
            &mut seed,
            "mtp.pre_fc_norm_hidden.weight",
            &[HIDDEN],
            1.0,
        );
        insert(
            &mut mtp_map,
            device,
            &mut seed,
            "mtp.fc.weight",
            &[HIDDEN, 2 * HIDDEN],
            0.1,
        );
        insert(
            &mut mtp_map,
            device,
            &mut seed,
            "mtp.norm.weight",
            &[HIDDEN],
            1.0,
        );
        let mp = "mtp.layers.0";
        insert(
            &mut mtp_map,
            device,
            &mut seed,
            &format!("{mp}.input_layernorm.weight"),
            &[HIDDEN],
            1.0,
        );
        insert(
            &mut mtp_map,
            device,
            &mut seed,
            &format!("{mp}.post_attention_layernorm.weight"),
            &[HIDDEN],
            1.0,
        );
        insert(
            &mut mtp_map,
            device,
            &mut seed,
            &format!("{mp}.mlp.gate_proj.weight"),
            &[INTER, HIDDEN],
            0.1,
        );
        insert(
            &mut mtp_map,
            device,
            &mut seed,
            &format!("{mp}.mlp.up_proj.weight"),
            &[INTER, HIDDEN],
            0.1,
        );
        insert(
            &mut mtp_map,
            device,
            &mut seed,
            &format!("{mp}.mlp.down_proj.weight"),
            &[HIDDEN, INTER],
            0.1,
        );
        insert(
            &mut mtp_map,
            device,
            &mut seed,
            &format!("{mp}.self_attn.q_proj.weight"),
            &[attn.q_gate_dim(), HIDDEN],
            0.1,
        );
        insert(
            &mut mtp_map,
            device,
            &mut seed,
            &format!("{mp}.self_attn.k_proj.weight"),
            &[attn.kv_dim(), HIDDEN],
            0.1,
        );
        insert(
            &mut mtp_map,
            device,
            &mut seed,
            &format!("{mp}.self_attn.v_proj.weight"),
            &[attn.kv_dim(), HIDDEN],
            0.1,
        );
        insert(
            &mut mtp_map,
            device,
            &mut seed,
            &format!("{mp}.self_attn.o_proj.weight"),
            &[HIDDEN, attn.q_dim()],
            0.1,
        );
        insert(
            &mut mtp_map,
            device,
            &mut seed,
            &format!("{mp}.self_attn.q_norm.weight"),
            &[HD],
            1.0,
        );
        insert(
            &mut mtp_map,
            device,
            &mut seed,
            &format!("{mp}.self_attn.k_norm.weight"),
            &[HD],
            1.0,
        );
        let mut mtp_vb = VarBuilder::new(&mut mtp_map, device);
        let head = Qwen35MtpHead::<CpuRuntime>::from_varbuilder(&mut mtp_vb, &cfg).unwrap();
        model.with_mtp(head)
    }

    #[test]
    fn eligibility_allows_mtp_on_qwen35_with_weights_only() {
        let device = CpuDevice::new();
        let with_mtp = LoadedModel::Qwen35(Box::new(build_qwen35_model(&device, true)));
        assert_eq!(load_fallback(&with_mtp, Some(DrafterSpec::Mtp)), Ok(()));
        assert_eq!(
            load_fallback(&with_mtp, Some(DrafterSpec::Model)),
            Err(Fallback::Architecture)
        );
        assert_eq!(
            load_fallback(
                &with_mtp,
                Some(DrafterSpec::PromptLookup(Default::default()))
            ),
            Err(Fallback::Architecture)
        );
        assert_eq!(load_fallback(&with_mtp, None), Err(Fallback::Architecture));

        let without_mtp = LoadedModel::Qwen35(Box::new(build_qwen35_model(&device, false)));
        assert_eq!(
            load_fallback(&without_mtp, Some(DrafterSpec::Mtp)),
            Err(Fallback::Architecture)
        );
    }

    #[test]
    fn rollback_restores_gdn_state_and_logits_bit_for_bit() -> anyhow::Result<()> {
        let device = CpuDevice::new();
        let model = build_qwen35_model(&device, true);

        let mut target = Qwen35MtpTarget::new(&model, device.clone(), MAX_POS, DType::F32)?;
        target.extend_greedy(&[1, 2])?;
        target.extend_greedy(&[3, 4, 5])?;
        target.truncate(3)?;
        assert_eq!(target.fed_tokens(), &[1, 2, 3]);
        target.extend_greedy(&[7])?;

        let mut eager = Qwen35MtpTarget::new(&model, device, MAX_POS, DType::F32)?;
        eager.extend_greedy(&[1, 2])?;
        eager.extend_greedy(&[3])?;
        eager.extend_greedy(&[7])?;

        let got_logits: Vec<u32> = target
            .last_logits()
            .ok_or_else(|| anyhow::anyhow!("missing target logits"))?
            .to_vec::<f32>()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let want_logits: Vec<u32> = eager
            .last_logits()
            .ok_or_else(|| anyhow::anyhow!("missing eager logits"))?
            .to_vec::<f32>()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(got_logits, want_logits);

        for i in 0..model.num_gdn_layers() {
            let a = target
                .gdn_state()
                .layer(i)
                .ok_or_else(|| anyhow::anyhow!("missing target gdn layer {i}"))?;
            let b = eager
                .gdn_state()
                .layer(i)
                .ok_or_else(|| anyhow::anyhow!("missing eager gdn layer {i}"))?;
            assert_eq!(
                a.conv()
                    .to_vec::<f32>()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
                b.conv()
                    .to_vec::<f32>()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                a.ssm()
                    .to_vec::<f32>()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
                b.ssm()
                    .to_vec::<f32>()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            );
        }

        // Rolling back to exactly ckpt_len must restore last_hidden from checkpoint.
        let mut at_ckpt = Qwen35MtpTarget::new(&model, CpuDevice::new(), MAX_POS, DType::F32)?;
        at_ckpt.extend_greedy(&[1, 2])?;
        let expected_hidden: Vec<u32> = at_ckpt
            .last_hidden()
            .ok_or_else(|| anyhow::anyhow!("missing checkpoint hidden"))?
            .to_vec::<f32>()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        at_ckpt.extend_greedy(&[3, 4])?;
        at_ckpt.truncate(2)?;
        let restored_hidden: Vec<u32> = at_ckpt
            .last_hidden()
            .ok_or_else(|| anyhow::anyhow!("missing restored hidden"))?
            .to_vec::<f32>()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(restored_hidden, expected_hidden);

        // Arbitrarily rolling back past the last checkpoint must also match eager.
        target.truncate(1)?;
        assert_eq!(target.fed_tokens(), &[1]);
        target.extend_greedy(&[9])?;
        let mut eager2 = Qwen35MtpTarget::new(&model, CpuDevice::new(), MAX_POS, DType::F32)?;
        eager2.extend_greedy(&[1])?;
        eager2.extend_greedy(&[9])?;
        assert_eq!(
            target
                .last_logits()
                .ok_or_else(|| anyhow::anyhow!("missing logits"))?
                .to_vec::<f32>()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            eager2
                .last_logits()
                .ok_or_else(|| anyhow::anyhow!("missing eager2 logits"))?
                .to_vec::<f32>()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn draft_next_token_proposes_valid_chain() -> anyhow::Result<()> {
        let device = CpuDevice::new();
        let model = build_qwen35_model(&device, true);
        let mut target = Qwen35MtpTarget::new(&model, device, MAX_POS, DType::F32)?;
        let initial = target.extend_greedy(&[1, 2, 3])?;
        let mut last = initial[2];
        for _ in 0..3 {
            let next = target.draft_next_token(last)?;
            assert!((next as usize) < VOCAB);
            last = next;
        }
        Ok(())
    }
}
