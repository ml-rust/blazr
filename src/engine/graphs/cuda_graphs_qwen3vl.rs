//! Qwen3-VL IMROPE arm of [`Executor::generate_with_graphs`]: one captured
//! single-token decode step over a full-capacity KV cache, replayed through
//! `MropeDecodeGraph` and kept in `qwen3vl_graph_session` across requests.
//!
//! Prefill reuses `qwen3vl_prefix_cache` and the cache-first vision tower
//! directly into the session's KV cache. Text-only prompts run through
//! `prefill_qwen3vl_text_tokens` with `[p, p, p, 0]` IMROPE positions.

#![cfg(feature = "cuda")]

use anyhow::{anyhow, Result};
use async_stream::stream;

use boostr::inference::decode_graph::{argmax_to_buf, DeviceScalars, MropeDecodeGraph};
use boostr::inference::LayeredKvCache;
use boostr::model::llama::Llama;
use boostr::model::vision::qwen3vl::Qwen3VlPromptPlan;
use boostr::model::LoadedModel;
use boostr::{CudaClient, CudaRuntime, DType, Runtime, Tensor};

use super::graph_session::Qwen3VlGraphSession;
use crate::config::GenerationConfig;
use crate::engine::executor::Executor;
use crate::engine::types::{FinishReason, GeneratedToken};
use crate::engine::vision_tower::NO_TOWER_ERROR;
use crate::tokenizer::TokenTextStream;

impl Executor<CudaRuntime> {
    /// Non-blocking variant of [`Self::generate_with_graphs_qwen3vl`].
    ///
    /// Returns `None` immediately when `qwen3vl_graph_session` is held by
    /// another request so callers fall back to eager decode.
    pub(in crate::engine) fn try_generate_with_graphs_qwen3vl<'a>(
        &'a self,
        prompt_tokens: &'a [u32],
        images: &'a [Vec<u8>],
        gen_config: &'a GenerationConfig,
    ) -> Option<impl futures::Stream<Item = Result<GeneratedToken>> + 'a> {
        let guard = self.qwen3vl_graph_session.try_lock().ok()?;
        Some(self.qwen3vl_graph_stream(guard, prompt_tokens, images, gen_config))
    }

    /// Greedy graph-mode decode for a Qwen3-VL IMROPE `Llama` model.
    ///
    /// Empty `images` runs a text-only IMROPE prefill. Non-empty `images`
    /// requires a loaded vision tower and prefills with DeepStack injection.
    pub(in crate::engine) fn generate_with_graphs_qwen3vl<'a>(
        &'a self,
        prompt_tokens: &'a [u32],
        images: &'a [Vec<u8>],
        gen_config: &'a GenerationConfig,
    ) -> impl futures::Stream<Item = Result<GeneratedToken>> + 'a {
        stream! {
            let guard = self.qwen3vl_graph_session.lock().await;
            let inner = self.qwen3vl_graph_stream(guard, prompt_tokens, images, gen_config);
            for await item in inner {
                yield item;
            }
        }
    }

    /// Prefill `kv_cache` from a prefix-cache `hit`, an image `plan`, or bare
    /// text tokens. Returns `(logits, next_rope_pos)`.
    #[allow(clippy::too_many_arguments)]
    fn qwen3vl_prefill_into_cache(
        &self,
        llama: &Llama<CudaRuntime>,
        client: &CudaClient,
        prompt_tokens: &[u32],
        kv_cache: &mut LayeredKvCache<CudaRuntime>,
        plan: Option<&Qwen3VlPromptPlan<CudaRuntime>>,
        media_digest: Option<[u8; 32]>,
        hit: Option<(usize, usize, usize)>,
        store_prefix: bool,
    ) -> Result<(Tensor<CudaRuntime>, usize)> {
        let n = prompt_tokens.len();
        let can_split = store_prefix
            && n > 1
            && self.qwen3vl_prefix_cache.is_some()
            && self.qwen35_is_text_token(prompt_tokens[n - 1]);

        if let Some((fed, kv_rows, rope_lag)) = hit {
            let start_rope = kv_rows.saturating_sub(rope_lag);
            let logits = if can_split && fed < n - 1 {
                self.prefill_qwen3vl_text_tokens(
                    llama,
                    client,
                    &prompt_tokens[fed..n - 1],
                    kv_cache,
                    start_rope,
                )?;
                if let Some(digest) = media_digest {
                    if let Err(e) = self.store_qwen3vl_prefix(
                        &prompt_tokens[..n - 1],
                        digest,
                        rope_lag,
                        kv_cache,
                    ) {
                        tracing::warn!("qwen3vl graph-mode KV prefix cache insert skipped: {e}");
                    }
                }
                let tail_rope = kv_cache.seq_len().saturating_sub(rope_lag);
                self.prefill_qwen3vl_text_tokens(
                    llama,
                    client,
                    &prompt_tokens[n - 1..],
                    kv_cache,
                    tail_rope,
                )?
            } else {
                self.prefill_qwen3vl_text_tokens(
                    llama,
                    client,
                    &prompt_tokens[fed..],
                    kv_cache,
                    start_rope,
                )?
            };
            let next_rope_pos = start_rope.saturating_add(n - fed);
            return Ok((logits, next_rope_pos));
        }

        if let Some(p) = plan {
            let rows = p.seq_len;
            let deepstack_opt = if p.deepstack_layers.is_empty() {
                None
            } else {
                Some((p.deepstack_layers.as_slice(), &p.visual_token_indices))
            };
            let logits = if can_split && rows > 1 {
                let prefix_rows = rows - 1;
                let rope_lag = rows.saturating_sub(p.next_rope_pos);
                let prefix_embeds = p
                    .embeds
                    .narrow(1, 0, prefix_rows)
                    .map_err(|e| anyhow!("slicing qwen3vl prefix embeds failed: {e}"))?
                    .contiguous()
                    .map_err(|e| anyhow!("contiguous qwen3vl prefix embeds failed: {e}"))?;
                let prefix_pos = p
                    .positions
                    .narrow(1, 0, prefix_rows)
                    .map_err(|e| anyhow!("slicing qwen3vl prefix positions failed: {e}"))?
                    .contiguous()
                    .map_err(|e| anyhow!("contiguous qwen3vl prefix positions failed: {e}"))?;
                llama
                    .forward_embeds_with_kv_cache(
                        client,
                        &prefix_embeds,
                        kv_cache,
                        Some(&prefix_pos),
                        0,
                        deepstack_opt,
                    )
                    .map_err(|e| {
                        anyhow!(
                            "qwen3vl graph-mode prefix prefill of {prefix_rows} rows failed: {e}"
                        )
                    })?;
                if let Some(digest) = media_digest {
                    if let Err(e) = self.store_qwen3vl_prefix(
                        &prompt_tokens[..n - 1],
                        digest,
                        rope_lag,
                        kv_cache,
                    ) {
                        tracing::warn!("qwen3vl graph-mode KV prefix cache insert skipped: {e}");
                    }
                }
                let tail_rope = prefix_rows.saturating_sub(rope_lag);
                self.prefill_qwen3vl_text_tokens(
                    llama,
                    client,
                    &prompt_tokens[n - 1..],
                    kv_cache,
                    tail_rope,
                )?
            } else {
                llama
                    .forward_embeds_with_kv_cache(
                        client,
                        &p.embeds,
                        kv_cache,
                        Some(&p.positions),
                        0,
                        deepstack_opt,
                    )
                    .map_err(|e| anyhow!("qwen3vl graph-mode prefill of {rows} rows failed: {e}"))?
            };
            return Ok((logits, p.next_rope_pos));
        }

        let logits = self.prefill_qwen3vl_text_tokens(llama, client, prompt_tokens, kv_cache, 0)?;
        Ok((logits, n))
    }

    /// Resolve prefix-cache hit or image prompt plan into `session.kv_cache`.
    /// Returns `(prefill_logits, next_rope_pos)`.
    #[allow(clippy::too_many_arguments)]
    fn qwen3vl_session_prefill(
        &self,
        llama: &Llama<CudaRuntime>,
        client: &CudaClient,
        session: &mut Qwen3VlGraphSession,
        prompt_tokens: &[u32],
        images: &[Vec<u8>],
        plan: Option<&Qwen3VlPromptPlan<CudaRuntime>>,
        media_digest: Option<[u8; 32]>,
    ) -> Result<(Tensor<CudaRuntime>, usize)> {
        session.kv_cache.reset();
        let hit = if plan.is_none() {
            if let Some(digest) = media_digest {
                self.restore_qwen3vl_prefix(
                    prompt_tokens,
                    digest,
                    session.capacity,
                    &mut session.kv_cache,
                )?
            } else {
                None
            }
        } else {
            None
        };

        if plan.is_none() && media_digest.is_some() && hit.is_none() {
            let (fb_plan, fb_digest) = self.qwen3vl_image_plan(llama, prompt_tokens, images)?;
            if fb_plan.seq_len >= session.capacity {
                return Err(anyhow!(
                    "prompt of {} rows leaves no room for graph decode at capacity {}",
                    fb_plan.seq_len,
                    session.capacity
                ));
            }
            return self.qwen3vl_prefill_into_cache(
                llama,
                client,
                prompt_tokens,
                &mut session.kv_cache,
                Some(&fb_plan),
                Some(fb_digest),
                None,
                true,
            );
        }

        self.qwen3vl_prefill_into_cache(
            llama,
            client,
            prompt_tokens,
            &mut session.kv_cache,
            plan,
            media_digest,
            hit,
            true,
        )
    }

    /// Build a Qwen3-VL IMROPE session for `capacity`: allocate full-capacity
    /// KV cache, prefill, allocate stable buffers, run an uncaptured warmup
    /// pass, reset plus re-prefill into the same cache, then capture.
    ///
    /// Returns `(session, prefill_logits, next_rope_pos)`.
    #[allow(clippy::too_many_arguments)]
    fn qwen3vl_build_session(
        &self,
        llama: &Llama<CudaRuntime>,
        client: &CudaClient,
        prompt_tokens: &[u32],
        images: &[Vec<u8>],
        plan: Option<&Qwen3VlPromptPlan<CudaRuntime>>,
        media_digest: Option<[u8; 32]>,
        capacity: usize,
    ) -> Result<(Qwen3VlGraphSession, Tensor<CudaRuntime>, usize)> {
        let model = self.model()?;
        let num_layers = model.num_layers();
        let num_kv_heads = model.num_kv_heads().unwrap_or(8);
        let head_dim = model.head_dim().unwrap_or(64);
        let kv_dtype = self.config().kv_cache_dtype()?;
        let device = self.device();

        let mut kv_cache = LayeredKvCache::new_positional(
            num_layers,
            1,
            num_kv_heads,
            capacity,
            capacity,
            head_dim,
            kv_dtype,
            device,
        )
        .map_err(|e| {
            anyhow!("Failed to create full-capacity Qwen3-VL KV cache ({capacity}): {e}")
        })?;

        let hit = if plan.is_none() {
            if let Some(digest) = media_digest {
                self.restore_qwen3vl_prefix(prompt_tokens, digest, capacity, &mut kv_cache)?
            } else {
                None
            }
        } else {
            None
        };

        let t0 = std::time::Instant::now();
        let (warm_logits, warm_rope_pos) =
            if plan.is_none() && media_digest.is_some() && hit.is_none() {
                let (fb_plan, fb_digest) = self.qwen3vl_image_plan(llama, prompt_tokens, images)?;
                if fb_plan.seq_len >= capacity {
                    return Err(anyhow!(
                        "prompt of {} rows leaves no room for graph decode at capacity {capacity}",
                        fb_plan.seq_len
                    ));
                }
                self.qwen3vl_prefill_into_cache(
                    llama,
                    client,
                    prompt_tokens,
                    &mut kv_cache,
                    Some(&fb_plan),
                    Some(fb_digest),
                    None,
                    true,
                )?
            } else {
                self.qwen3vl_prefill_into_cache(
                    llama,
                    client,
                    prompt_tokens,
                    &mut kv_cache,
                    plan,
                    media_digest,
                    hit,
                    true,
                )?
            };
        tracing::info!(
            "Qwen3-VL graph-mode prefill: {:?} (seq_len={}, rope_pos={})",
            t0.elapsed(),
            kv_cache.seq_len(),
            warm_rope_pos
        );
        drop(warm_logits);

        let capture_seq_len = kv_cache.seq_len();
        if capture_seq_len >= capacity {
            return Err(anyhow!(
                "prompt of {capture_seq_len} rows leaves no room for graph decode at capacity {capacity}"
            ));
        }
        let pos_i32 = i32::try_from(warm_rope_pos)
            .map_err(|_| anyhow!("Qwen3-VL rope_pos {warm_rope_pos} exceeds i32::MAX"))?;

        // Stable-address decode inputs, all allocated before capture.
        let token_buf = Tensor::<CudaRuntime>::zeros(&[1, 1], DType::I64, device)?;
        let mrope_pos_buf =
            Tensor::<CudaRuntime>::from_slice(&[pos_i32, pos_i32, pos_i32, 0i32], &[4, 1], device)?;
        let mut device_scalars = DeviceScalars::new(&[capture_seq_len], device)?;
        let next_token_buf = Tensor::<CudaRuntime>::zeros(&[1], DType::I64, device)?;

        // Warmup pass: JIT every kernel, not captured.
        device_scalars
            .update(client, &[capture_seq_len])
            .map_err(|e| anyhow!("DeviceScalars warmup update failed: {e}"))?;
        let warmup_logits = model
            .forward_mrope_graph_mode(
                client,
                &token_buf,
                &kv_cache,
                &device_scalars,
                &mrope_pos_buf,
            )
            .map_err(|e| anyhow!("Qwen3-VL graph-mode warmup forward failed: {e}"))?;
        argmax_to_buf(client, &warmup_logits, &next_token_buf)
            .map_err(|e| anyhow!("Warmup argmax_to_buf failed: {e}"))?;
        drop(warmup_logits);

        // Warmup wrote the KV cache in place: reset and re-prefill so capture
        // starts from the prompt state at the same addresses.
        kv_cache.reset();
        let re_hit = if plan.is_none() {
            if let Some(digest) = media_digest {
                self.restore_qwen3vl_prefix(prompt_tokens, digest, capacity, &mut kv_cache)?
            } else {
                None
            }
        } else {
            None
        };
        let (prefill_logits, capture_rope_pos) =
            if plan.is_none() && media_digest.is_some() && re_hit.is_none() {
                let (fb_plan, fb_digest) = self.qwen3vl_image_plan(llama, prompt_tokens, images)?;
                if fb_plan.seq_len >= capacity {
                    return Err(anyhow!(
                        "prompt of {} rows leaves no room for graph decode at capacity {capacity}",
                        fb_plan.seq_len
                    ));
                }
                self.qwen3vl_prefill_into_cache(
                    llama,
                    client,
                    prompt_tokens,
                    &mut kv_cache,
                    Some(&fb_plan),
                    Some(fb_digest),
                    None,
                    false,
                )?
            } else {
                self.qwen3vl_prefill_into_cache(
                    llama,
                    client,
                    prompt_tokens,
                    &mut kv_cache,
                    plan,
                    media_digest,
                    re_hit,
                    false,
                )?
            };

        let capture_seq_len = kv_cache.seq_len();
        if capture_seq_len >= capacity {
            return Err(anyhow!(
                "prompt of {capture_seq_len} rows leaves no room for graph decode at capacity {capacity}"
            ));
        }
        device_scalars
            .update(client, &[capture_seq_len])
            .map_err(|e| anyhow!("DeviceScalars pre-capture update failed: {e}"))?;

        let graph =
            CudaRuntime::capture_graph_into(client, &[&token_buf], &[&next_token_buf], |c| {
                let logits = model
                    .forward_mrope_graph_mode(
                        c,
                        &token_buf,
                        &kv_cache,
                        &device_scalars,
                        &mrope_pos_buf,
                    )
                    .map_err(|e| {
                        boostr::NumrError::Backend(format!("Capture IMROPE forward failed: {e}"))
                    })?;
                argmax_to_buf(c, &logits, &next_token_buf).map_err(|e| {
                    boostr::NumrError::Backend(format!("Capture argmax_to_buf failed: {e}"))
                })
            })
            .map_err(|e| anyhow!("Qwen3-VL CUDA graph capture failed: {e}"))?;
        self.note_graph_capture();
        tracing::info!(
            "Qwen3-VL CUDA graph captured (seq_len={capture_seq_len}, rope_pos={capture_rope_pos})"
        );

        let decode = MropeDecodeGraph::new(
            graph,
            device_scalars,
            token_buf,
            mrope_pos_buf,
            next_token_buf,
            capture_seq_len,
            capture_rope_pos,
        )
        .map_err(|e| anyhow!("MropeDecodeGraph binding failed: {e}"))?;
        let session = Qwen3VlGraphSession {
            decode,
            kv_cache,
            capacity,
        };
        Ok((session, prefill_logits, capture_rope_pos))
    }

    fn qwen3vl_graph_stream<'a>(
        &'a self,
        mut guard: tokio::sync::MutexGuard<'a, Option<Qwen3VlGraphSession>>,
        prompt_tokens: &'a [u32],
        images: &'a [Vec<u8>],
        gen_config: &'a GenerationConfig,
    ) -> impl futures::Stream<Item = Result<GeneratedToken>> + 'a {
        stream! {
            if prompt_tokens.is_empty() {
                return;
            }
            let model = self.model()?;
            let LoadedModel::Llama(llama) = model else {
                yield Err(anyhow!(
                    "IMROPE CUDA graph mode requires a Llama model; the loaded model is {}",
                    model.model_type()
                ));
                return;
            };

            let max_seq_len = self.config().max_seq_len();
            let graph_capacity = self.num_ctx().min(max_seq_len);
            let reuse = guard.as_ref().is_some_and(|s| s.capacity == graph_capacity);

            let (plan, media_digest, prompt_rows) = if images.is_empty() {
                (None, None, prompt_tokens.len())
            } else {
                let digest = self
                    .vision_tower
                    .as_ref()
                    .ok_or_else(|| anyhow!("{NO_TOWER_ERROR}"))?
                    .media_digest_for_raw(images);
                if let Some((fed, kv_rows, _)) =
                    self.peek_qwen3vl_prefix(prompt_tokens, digest, graph_capacity)?
                {
                    (
                        None,
                        Some(digest),
                        kv_rows.saturating_add(prompt_tokens.len() - fed),
                    )
                } else {
                    let (p, d) = self.qwen3vl_image_plan(llama, prompt_tokens, images)?;
                    let rows = p.seq_len;
                    (Some(p), Some(d), rows)
                }
            };
            if prompt_rows >= graph_capacity {
                yield Err(anyhow!(
                    "prompt of {prompt_rows} rows leaves no room for graph decode at capacity {graph_capacity}"
                ));
                return;
            }

            let client = CudaRuntime::default_client(self.device());
            let (session, prefill_logits, next_rope_pos) = if reuse {
                let session = guard
                    .as_mut()
                    .ok_or_else(|| anyhow!("Qwen3-VL graph session missing after reuse check"))?;
                let (logits, rope_pos) = self.qwen3vl_session_prefill(
                    llama,
                    &client,
                    session,
                    prompt_tokens,
                    images,
                    plan.as_ref(),
                    media_digest,
                )?;
                (session, logits, rope_pos)
            } else {
                *guard = None;
                let (session, logits, rope_pos) = self.qwen3vl_build_session(
                    llama,
                    &client,
                    prompt_tokens,
                    images,
                    plan.as_ref(),
                    media_digest,
                    graph_capacity,
                )?;
                (guard.insert(session), logits, rope_pos)
            };
            drop(plan);

            let mut kv_len = session.kv_cache.seq_len();
            let mut rope_pos = next_rope_pos;
            let max_tokens = gen_config
                .max_tokens
                .min(graph_capacity.saturating_sub(kv_len));
            if max_tokens == 0 {
                return;
            }
            let decode_graph = &mut session.decode;
            decode_graph.seq_len = kv_len;
            decode_graph.rope_pos = rope_pos;

            let mut text = TokenTextStream::new(self.tokenizer(), prompt_tokens);
            let first_token = self.first_token_from_logits(&prefill_logits)?;
            drop(prefill_logits);

            if self.tokenizer().is_eos(first_token) {
                yield Ok(Self::eos_token(first_token, &mut text));
                return;
            }
            let first_finish = if max_tokens == 1 {
                Some(FinishReason::Length)
            } else {
                None
            };
            yield Ok(self.text_token(&mut text, first_token, first_finish));
            if first_finish.is_some() {
                return;
            }

            decode_graph
                .seed_next_token(&client, first_token as i64)
                .map_err(|e| anyhow!("Failed to seed next_token_buf: {e}"))?;

            let graph_max = max_tokens.saturating_sub(1);
            for i in 0..graph_max {
                let t1 = std::time::Instant::now();
                decode_graph
                    .launch_with_rope_pos(&client, kv_len, rope_pos)
                    .map_err(|e| anyhow!("Qwen3-VL graph pre-replay+launch failed: {e}"))?;
                kv_len += 1;
                rope_pos += 1;
                let fwd_time = t1.elapsed();

                let event = decode_graph
                    .next_token_buf
                    .record_event()
                    .map_err(|e| anyhow!("Record event failed: {e}"))?;

                let t2 = std::time::Instant::now();
                let next_token = Self::read_token_id(&decode_graph.next_token_buf, event)?;
                tracing::info!(
                    "Qwen3-VL graph token {}: fwd={:?} sync={:?}",
                    i + 1,
                    fwd_time,
                    t2.elapsed()
                );

                if self.tokenizer().is_eos(next_token) {
                    yield Ok(Self::eos_token(next_token, &mut text));
                    break;
                }

                let is_last = i + 1 == graph_max;
                let finish_reason = if is_last {
                    Some(FinishReason::Length)
                } else {
                    None
                };
                yield Ok(self.text_token(&mut text, next_token, finish_reason));
            }
        }
    }
}
