//! Bounded LRU prefix cache for Qwen3.5 GDN `(conv, ssm)` and KV snapshots.
//!
//! A Gated DeltaNet layer carries a fixed-size recurrent state `(conv, ssm)`
//! with no per-position history, so a snapshot is valid only at the exact
//! `tokens` sequence where it was captured. A lookup requires a strict prefix
//! match (`entry.tokens.len() < prompt.len()`) so the remaining suffix still
//! runs and produces last-token logits.
//!
//! Entries are keyed by a 64-bit FNV-1a hash bucket with full token-slice
//! equality checks on lookup. Eviction enforces both `max_slots` and
//! `max_bytes`. A single entry larger than `max_bytes` is rejected without
//! evicting existing entries.

use std::collections::HashMap;

use anyhow::{anyhow, Result};

use boostr::inference::{LayeredGdnState, LayeredKvCache, LayeredKvCacheConfig};
use boostr::model::config::GdnConfig;
use boostr::{BinaryOps, DType, IndexingOps, KvCacheOps, Runtime};

/// Bounds for a [`GdnPrefixCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GdnPrefixCacheConfig {
    /// Maximum number of snapshots held at once. `0` disables caching.
    pub max_slots: usize,
    /// Maximum total tensor bytes held across all snapshots. `0` disables caching.
    pub max_bytes: usize,
}

impl GdnPrefixCacheConfig {
    /// True when both slot and byte budgets allow storing snapshots.
    pub fn is_enabled(&self) -> bool {
        self.max_slots > 0 && self.max_bytes > 0
    }
}

/// One cached batch-1 prefix snapshot.
pub struct GdnPrefixEntry<R: Runtime<DType = DType>> {
    /// Exact prompt prefix tokens represented by `kv` and `gdn`.
    pub tokens: Vec<u32>,
    /// Combined SHA-256 digest of multimodal inputs, or `None` for text-only prefixes.
    pub media_digest: Option<[u8; 32]>,
    /// KV-slot minus rope-position lag accumulated by the cached prefix (`0` for text-only).
    pub rope_lag: usize,
    /// Batch-1 attention KV cache covering `0..kv.seq_len()`.
    pub kv: LayeredKvCache<R>,
    /// Batch-1 GDN `(conv, ssm)` state at the end of `tokens`.
    pub gdn: LayeredGdnState<R>,
    /// Exact tensor byte size of `kv` and `gdn`.
    pub bytes: usize,
    /// Monotonic access tick for LRU eviction.
    pub last_used: u64,
}

/// Bounded LRU store of exact-prefix `(kv, gdn)` snapshots.
pub struct GdnPrefixCache<R: Runtime<DType = DType>> {
    config: GdnPrefixCacheConfig,
    buckets: HashMap<u64, Vec<GdnPrefixEntry<R>>>,
    len: usize,
    used_bytes: usize,
    clock: u64,
}

impl<R: Runtime<DType = DType>> GdnPrefixCache<R> {
    /// Create an empty cache enforcing `config`.
    pub fn new(config: GdnPrefixCacheConfig) -> Self {
        Self {
            config,
            buckets: HashMap::new(),
            len: 0,
            used_bytes: 0,
            clock: 0,
        }
    }

    /// Active slot and byte bounds.
    pub fn config(&self) -> GdnPrefixCacheConfig {
        self.config
    }

    /// Number of stored prefix snapshots.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when no snapshot is stored.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Total tensor bytes held by stored snapshots.
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// Drop every snapshot and reset byte usage to zero.
    pub fn clear(&mut self) {
        self.buckets.clear();
        self.len = 0;
        self.used_bytes = 0;
    }

    /// Find the longest stored snapshot that is a strict prefix of `prompt`
    /// with an exact `media_digest` match.
    ///
    /// Returns `None` when the cache is disabled, empty, or holds no entry
    /// with `entry.tokens.len() < prompt.len()`, exact token equality, and
    /// `entry.media_digest == media_digest`.
    pub fn lookup_longest(
        &mut self,
        prompt: &[u32],
        media_digest: Option<[u8; 32]>,
    ) -> Option<&GdnPrefixEntry<R>> {
        if !self.config.is_enabled() || self.len == 0 || prompt.len() < 2 {
            return None;
        }

        let mut best: Option<(u64, usize, usize)> = None;
        for (&hash, bucket) in &self.buckets {
            for (idx, entry) in bucket.iter().enumerate() {
                let prefix_len = entry.tokens.len();
                if prefix_len == 0 || prefix_len >= prompt.len() {
                    continue;
                }
                if entry.media_digest != media_digest {
                    continue;
                }
                if best.is_some_and(|(_, _, best_len)| prefix_len <= best_len) {
                    continue;
                }
                if entry.tokens.as_slice() == &prompt[..prefix_len] {
                    best = Some((hash, idx, prefix_len));
                }
            }
        }

        let (hash, idx, _) = best?;
        self.clock = self.clock.saturating_add(1);
        let tick = self.clock;
        let bucket = self.buckets.get_mut(&hash)?;
        let entry = bucket.get_mut(idx)?;
        entry.last_used = tick;
        Some(entry)
    }

    /// Insert or replace a snapshot for `(tokens, media_digest)`.
    ///
    /// Returns `false` without evicting existing entries when caching is
    /// disabled, `tokens` is empty, or `bytes > config.max_bytes`.
    pub fn insert(
        &mut self,
        tokens: Vec<u32>,
        media_digest: Option<[u8; 32]>,
        rope_lag: usize,
        kv: LayeredKvCache<R>,
        gdn: LayeredGdnState<R>,
        bytes: usize,
    ) -> bool {
        if !self.config.is_enabled() || tokens.is_empty() || bytes > self.config.max_bytes {
            return false;
        }

        let hash = hash_prefix_key(&tokens, media_digest);
        self.clock = self.clock.saturating_add(1);
        let tick = self.clock;

        if let Some(existing_pos) = self.buckets.get(&hash).and_then(|bucket| {
            bucket
                .iter()
                .position(|e| e.tokens == tokens && e.media_digest == media_digest)
        }) {
            if let Some(bucket) = self.buckets.get_mut(&hash) {
                let old = bucket.remove(existing_pos);
                self.len = self.len.saturating_sub(1);
                self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
                if bucket.is_empty() {
                    self.buckets.remove(&hash);
                }
            }
        }

        while self.len >= self.config.max_slots
            || self.used_bytes.saturating_add(bytes) > self.config.max_bytes
        {
            if !self.evict_lru() {
                return false;
            }
        }

        self.buckets.entry(hash).or_default().push(GdnPrefixEntry {
            tokens,
            media_digest,
            rope_lag,
            kv,
            gdn,
            bytes,
            last_used: tick,
        });
        self.len = self.len.saturating_add(1);
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        true
    }

    /// Remove the least-recently-used snapshot. Returns `false` when empty.
    fn evict_lru(&mut self) -> bool {
        let mut victim: Option<(u64, usize, u64)> = None;
        for (&hash, bucket) in &self.buckets {
            for (idx, entry) in bucket.iter().enumerate() {
                if victim.is_none_or(|(_, _, tick)| entry.last_used < tick) {
                    victim = Some((hash, idx, entry.last_used));
                }
            }
        }
        let Some((hash, idx, _)) = victim else {
            return false;
        };
        if let Some(bucket) = self.buckets.get_mut(&hash) {
            let removed = bucket.remove(idx);
            self.len = self.len.saturating_sub(1);
            self.used_bytes = self.used_bytes.saturating_sub(removed.bytes);
            if bucket.is_empty() {
                self.buckets.remove(&hash);
            }
            return true;
        }
        false
    }
}

/// FNV-1a 64-bit hash over `tokens`, mixing in length.
pub fn hash_tokens(tokens: &[u32]) -> u64 {
    hash_prefix_key(tokens, None)
}

/// FNV-1a 64-bit hash over `(tokens, media_digest)`, mixing in token length.
pub fn hash_prefix_key(tokens: &[u32], media_digest: Option<[u8; 32]>) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET_BASIS;
    for &tok in tokens {
        for byte in tok.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(PRIME);
        }
    }
    for byte in (tokens.len() as u64).to_le_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(PRIME);
    }
    match media_digest {
        None => {
            hash ^= 0u64;
            hash = hash.wrapping_mul(PRIME);
        }
        Some(digest) => {
            hash ^= 1u64;
            hash = hash.wrapping_mul(PRIME);
            for byte in digest {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(PRIME);
            }
        }
    }
    hash
}

/// Exact byte cost of a batch-1 snapshot of `kv` (sliced to `prefix_len`) and `gdn`.
pub fn snapshot_bytes<R: Runtime<DType = DType>>(
    kv: &LayeredKvCache<R>,
    gdn: &LayeredGdnState<R>,
    prefix_len: usize,
) -> usize
where
    R::Client: IndexingOps<R>,
{
    let kv_bytes: usize = (0..kv.num_layers())
        .filter_map(|idx| kv.layer(idx))
        .map(|layer| {
            let elem_bytes = layer.k_cache_raw().dtype().size_in_bytes();
            2usize
                .saturating_mul(layer.num_kv_heads())
                .saturating_mul(prefix_len)
                .saturating_mul(layer.head_dim())
                .saturating_mul(elem_bytes)
        })
        .fold(0usize, usize::saturating_add);
    let gdn_bytes: usize = (0..gdn.num_layers())
        .filter_map(|idx| gdn.layer(idx))
        .map(|layer| {
            let conv_bytes = layer
                .conv()
                .numel()
                .saturating_mul(layer.conv().dtype().size_in_bytes());
            let ssm_bytes = layer
                .ssm()
                .numel()
                .saturating_mul(layer.ssm().dtype().size_in_bytes());
            conv_bytes.saturating_add(ssm_bytes)
        })
        .fold(0usize, usize::saturating_add);
    kv_bytes.saturating_add(gdn_bytes)
}

/// Clone a batch-1 [`LayeredGdnState`] into freshly allocated tensors on the
/// same device and dtype.
///
/// # Errors
///
/// Returns an error when `src` has no layers, when any layer has batch != 1,
/// or when allocation or copy fails.
pub fn clone_gdn_state<R, C>(
    client: &C,
    src: &LayeredGdnState<R>,
    _gdn_config: &GdnConfig,
) -> Result<LayeredGdnState<R>>
where
    R: Runtime<DType = DType>,
    C: BinaryOps<R>,
{
    let num_layers = src.num_layers();
    if num_layers == 0 {
        return Err(anyhow!("cannot snapshot an empty GDN state (0 layers)"));
    }
    for idx in 0..num_layers {
        let from = src
            .layer(idx)
            .ok_or_else(|| anyhow!("source GDN state missing layer {idx}"))?;
        if from.batch() != 1 {
            return Err(anyhow!(
                "GDN snapshot requires batch=1, got batch={} at layer {idx}",
                from.batch()
            ));
        }
    }
    src.clone_state(client)
        .map_err(|e| anyhow!("cloning GDN snapshot state failed: {e}"))
}

/// Clone the first `prefix_len` tokens of a batch-1 [`LayeredKvCache`] into a
/// freshly allocated batch-1 cache on the same device and dtype.
///
/// # Errors
///
/// Returns an error when `src` has no layers, when any layer has batch != 1,
/// when `prefix_len` is 0 or past `src.seq_len()`, or when allocation or copy
/// fails.
pub fn clone_kv_prefix<R, C>(
    client: &C,
    src: &LayeredKvCache<R>,
    prefix_len: usize,
) -> Result<LayeredKvCache<R>>
where
    R: Runtime<DType = DType>,
    R::Client: IndexingOps<R>,
    C: KvCacheOps<R>,
{
    let num_layers = src.num_layers();
    if num_layers == 0 {
        return Err(anyhow!("cannot snapshot an empty KV cache (0 layers)"));
    }
    if prefix_len == 0 || prefix_len > src.seq_len() {
        return Err(anyhow!(
            "cannot snapshot KV prefix of length {prefix_len} from cache holding {} tokens",
            src.seq_len()
        ));
    }
    let layer0 = src
        .layer(0)
        .ok_or_else(|| anyhow!("source KV cache missing layer 0"))?;
    let dtype = layer0.k_cache_raw().dtype();
    let device = layer0.k_cache_raw().device().clone();
    let kv_config = LayeredKvCacheConfig {
        batch_size: 1,
        num_kv_heads: layer0.num_kv_heads(),
        initial_capacity: prefix_len,
        max_seq_len: prefix_len,
        head_dim: layer0.head_dim(),
        dtype,
    };
    let mut dst = LayeredKvCache::<R>::new(num_layers, &kv_config, &device)
        .map_err(|e| anyhow!("allocating KV prefix snapshot failed: {e}"))?;

    for idx in 0..num_layers {
        let from = src
            .layer(idx)
            .ok_or_else(|| anyhow!("source KV cache missing layer {idx}"))?;
        if from.batch_size() != 1 {
            return Err(anyhow!(
                "KV snapshot requires batch=1, got batch={} at layer {idx}",
                from.batch_size()
            ));
        }
        let k = from
            .k_cache_raw()
            .narrow(2, 0, prefix_len)
            .map_err(|e| anyhow!("narrowing K prefix at layer {idx} failed: {e}"))?
            .contiguous()
            .map_err(|e| anyhow!("making K prefix contiguous at layer {idx} failed: {e}"))?;
        let v = from
            .v_cache_raw()
            .narrow(2, 0, prefix_len)
            .map_err(|e| anyhow!("narrowing V prefix at layer {idx} failed: {e}"))?
            .contiguous()
            .map_err(|e| anyhow!("making V prefix contiguous at layer {idx} failed: {e}"))?;
        let to = dst
            .layer_mut(idx)
            .ok_or_else(|| anyhow!("destination KV snapshot missing layer {idx}"))?;
        to.update_lane(&k, &v, 0, 0, client)
            .map_err(|e| anyhow!("copying KV prefix layer {idx} failed: {e}"))?;
    }
    Ok(dst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use boostr::runtime::cpu::{CpuDevice, CpuRuntime};
    use boostr::Tensor;

    fn test_gdn_config() -> GdnConfig {
        GdnConfig {
            hidden_size: 8,
            conv_kernel: 4,
            state_size: 4,
            key_heads: 2,
            value_heads: 4,
            inner_size: 16,
            rms_eps: 1e-6,
            chunk_size: 64,
            v_grouped: false,
        }
    }

    fn make_snapshot(
        device: &CpuDevice,
        dtype: DType,
        prefix_len: usize,
        seed: f32,
    ) -> Result<(
        LayeredKvCache<CpuRuntime>,
        LayeredGdnState<CpuRuntime>,
        usize,
    )> {
        let client = CpuRuntime::default_client(device);
        let cfg = test_gdn_config();
        let kv_cfg = LayeredKvCacheConfig {
            batch_size: 1,
            num_kv_heads: 2,
            initial_capacity: prefix_len,
            max_seq_len: prefix_len,
            head_dim: 4,
            dtype,
        };
        let mut kv = LayeredKvCache::<CpuRuntime>::new(2, &kv_cfg, device)?;
        let mut gdn = LayeredGdnState::<CpuRuntime>::zeros(2, &cfg, 1, dtype, device)?;

        let kv_len = 2 * prefix_len * 4;
        let k_vals: Vec<f32> = (0..kv_len).map(|i| seed + i as f32).collect();
        let v_vals: Vec<f32> = (0..kv_len).map(|i| seed - i as f32).collect();
        let k = Tensor::<CpuRuntime>::from_slice(&k_vals, &[1, 2, prefix_len, 4], device)?;
        let v = Tensor::<CpuRuntime>::from_slice(&v_vals, &[1, 2, prefix_len, 4], device)?;
        for idx in 0..2 {
            let layer = kv
                .layer_mut(idx)
                .ok_or_else(|| anyhow!("missing kv layer {idx}"))?;
            layer.update_lane(&k, &v, 0, 0, &client)?;
        }

        let conv_vals: Vec<f32> = (0..cfg.qkv_dim() * 3)
            .map(|i| seed + 0.5 * i as f32)
            .collect();
        let ssm_vals: Vec<f32> = (0..4 * 4 * 4).map(|i| seed - 0.25 * i as f32).collect();
        let conv = Tensor::<CpuRuntime>::from_slice(&conv_vals, &[1, cfg.qkv_dim(), 3], device)?;
        let ssm = Tensor::<CpuRuntime>::from_slice(&ssm_vals, &[1, 4, 4, 4], device)?;
        for idx in 0..2 {
            let layer = gdn
                .layer_mut(idx)
                .ok_or_else(|| anyhow!("missing gdn layer {idx}"))?;
            layer.update(&client, &conv, &ssm)?;
        }

        let bytes = snapshot_bytes(&kv, &gdn, prefix_len);
        Ok((kv, gdn, bytes))
    }

    #[test]
    fn exact_prefix_hit_and_strict_prefix_requirement() -> Result<()> {
        let device = CpuDevice::new();
        let (kv, gdn, bytes) = make_snapshot(&device, DType::F32, 3, 1.0)?;
        let mut cache = GdnPrefixCache::new(GdnPrefixCacheConfig {
            max_slots: 4,
            max_bytes: bytes * 4,
        });
        assert!(cache.insert(vec![10, 20, 30], None, 0, kv, gdn, bytes));

        // Exact length equal to prompt length must miss (no suffix left).
        assert!(cache.lookup_longest(&[10, 20, 30], None).is_none());
        // Shorter prompt must miss.
        assert!(cache.lookup_longest(&[10, 20], None).is_none());
        // Different token sequence must miss.
        assert!(cache.lookup_longest(&[10, 21, 30, 40], None).is_none());
        // Strict prefix must hit.
        let hit = cache
            .lookup_longest(&[10, 20, 30, 40], None)
            .ok_or_else(|| anyhow!("expected prefix hit"))?;
        assert_eq!(hit.tokens, vec![10, 20, 30]);
        assert_eq!(hit.media_digest, None);
        assert_eq!(hit.rope_lag, 0);
        Ok(())
    }

    #[test]
    fn hash_collision_rejects_differing_tokens() -> Result<()> {
        let device = CpuDevice::new();
        let (kv, gdn, bytes) = make_snapshot(&device, DType::F32, 3, 2.0)?;
        let mut cache = GdnPrefixCache::new(GdnPrefixCacheConfig {
            max_slots: 4,
            max_bytes: bytes * 4,
        });
        let stored_tokens = vec![1, 2, 3];
        let colliding_hash = hash_prefix_key(&stored_tokens, None);
        // Place an entry under the hash of [1, 2, 3] with different tokens.
        cache.buckets.insert(
            colliding_hash,
            vec![GdnPrefixEntry {
                tokens: vec![9, 9, 9],
                media_digest: None,
                rope_lag: 0,
                kv,
                gdn,
                bytes,
                last_used: 1,
            }],
        );
        cache.len = 1;
        cache.used_bytes = bytes;

        assert!(cache.lookup_longest(&[1, 2, 3, 4], None).is_none());
        let hit = cache
            .lookup_longest(&[9, 9, 9, 4], None)
            .ok_or_else(|| anyhow!("expected hit for exact stored tokens"))?;
        assert_eq!(hit.tokens, vec![9, 9, 9]);
        Ok(())
    }

    #[test]
    fn dual_lru_bounds_and_oversized_rejection() -> Result<()> {
        let device = CpuDevice::new();
        let (kv1, gdn1, b1) = make_snapshot(&device, DType::F32, 2, 1.0)?;
        let (kv2, gdn2, b2) = make_snapshot(&device, DType::F32, 2, 2.0)?;
        let (kv3, gdn3, b3) = make_snapshot(&device, DType::F32, 2, 3.0)?;
        let (kv_big, gdn_big, b_big) = make_snapshot(&device, DType::F32, 32, 4.0)?;
        assert!(b_big > b1 + b2 + b3);

        // Slot-bounded eviction: max_slots = 2.
        let mut slot_cache = GdnPrefixCache::new(GdnPrefixCacheConfig {
            max_slots: 2,
            max_bytes: b1 + b2 + b3,
        });
        assert!(slot_cache.insert(vec![1, 1], None, 0, kv1, gdn1, b1));
        assert!(slot_cache.insert(vec![2, 2], None, 0, kv2, gdn2, b2));
        // Touch [1, 1] so [2, 2] becomes LRU.
        assert!(slot_cache.lookup_longest(&[1, 1, 9], None).is_some());
        assert!(slot_cache.insert(vec![3, 3], None, 0, kv3, gdn3, b3));
        assert_eq!(slot_cache.len(), 2);
        assert!(slot_cache.lookup_longest(&[2, 2, 9], None).is_none());
        assert!(slot_cache.lookup_longest(&[1, 1, 9], None).is_some());
        assert!(slot_cache.lookup_longest(&[3, 3, 9], None).is_some());

        // Oversized single entry must be rejected without evicting existing entries.
        assert!(!slot_cache.insert(vec![9; 32], None, 0, kv_big, gdn_big, b_big));
        assert_eq!(slot_cache.len(), 2);
        assert!(slot_cache.lookup_longest(&[1, 1, 9], None).is_some());
        assert!(slot_cache.lookup_longest(&[3, 3, 9], None).is_some());

        // Byte-bounded eviction: max_bytes fits only one entry.
        let (kv_a, gdn_a, ba) = make_snapshot(&device, DType::F32, 2, 5.0)?;
        let (kv_b, gdn_b, bb) = make_snapshot(&device, DType::F32, 2, 6.0)?;
        let mut byte_cache = GdnPrefixCache::new(GdnPrefixCacheConfig {
            max_slots: 10,
            max_bytes: ba,
        });
        assert!(byte_cache.insert(vec![4, 4], None, 0, kv_a, gdn_a, ba));
        assert!(byte_cache.insert(vec![5, 5], None, 0, kv_b, gdn_b, bb));
        assert_eq!(byte_cache.len(), 1);
        assert_eq!(byte_cache.used_bytes(), bb);
        assert!(byte_cache.lookup_longest(&[4, 4, 9], None).is_none());
        assert!(byte_cache.lookup_longest(&[5, 5, 9], None).is_some());
        Ok(())
    }

    #[test]
    fn snapshot_restore_roundtrip_preserves_exact_values() -> Result<()> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let cfg = test_gdn_config();
        let (kv, gdn, _) = make_snapshot(&device, DType::F32, 4, 3.25)?;

        let kv_snap = clone_kv_prefix(&client, &kv, 4)?;
        let gdn_snap = clone_gdn_state(&client, &gdn, &cfg)?;
        assert_eq!(kv_snap.seq_len(), 4);

        for idx in 0..2 {
            let src_kv = kv
                .layer(idx)
                .ok_or_else(|| anyhow!("missing src kv layer {idx}"))?;
            let dst_kv = kv_snap
                .layer(idx)
                .ok_or_else(|| anyhow!("missing dst kv layer {idx}"))?;
            assert_eq!(
                src_kv.k_cache_raw().to_vec::<f32>(),
                dst_kv.k_cache_raw().to_vec::<f32>()
            );
            assert_eq!(
                src_kv.v_cache_raw().to_vec::<f32>(),
                dst_kv.v_cache_raw().to_vec::<f32>()
            );

            let src_gdn = gdn
                .layer(idx)
                .ok_or_else(|| anyhow!("missing src gdn layer {idx}"))?;
            let dst_gdn = gdn_snap
                .layer(idx)
                .ok_or_else(|| anyhow!("missing dst gdn layer {idx}"))?;
            assert_eq!(
                src_gdn.conv().to_vec::<f32>(),
                dst_gdn.conv().to_vec::<f32>()
            );
            assert_eq!(src_gdn.ssm().to_vec::<f32>(), dst_gdn.ssm().to_vec::<f32>());
        }

        // Restoring into a fresh larger cache must preserve exact prefix values.
        let kv_cfg = LayeredKvCacheConfig {
            batch_size: 1,
            num_kv_heads: 2,
            initial_capacity: 8,
            max_seq_len: 8,
            head_dim: 4,
            dtype: DType::F32,
        };
        let mut restored_kv = LayeredKvCache::<CpuRuntime>::new(2, &kv_cfg, &device)?;
        let mut restored_gdn =
            LayeredGdnState::<CpuRuntime>::zeros(2, &cfg, 1, DType::F32, &device)?;
        restored_kv.install_lane(&kv_snap, 0, &client)?;
        restored_gdn.install_lane(&client, 0, &gdn_snap)?;
        assert_eq!(restored_kv.seq_len(), 4);

        for idx in 0..2 {
            let src_kv = kv_snap
                .layer(idx)
                .ok_or_else(|| anyhow!("missing snap kv layer {idx}"))?;
            let dst_kv = restored_kv
                .layer(idx)
                .ok_or_else(|| anyhow!("missing restored kv layer {idx}"))?;
            let k_slice = dst_kv.k_cache_raw().narrow(2, 0, 4)?.contiguous()?;
            let v_slice = dst_kv.v_cache_raw().narrow(2, 0, 4)?.contiguous()?;
            assert_eq!(
                src_kv.k_cache_raw().to_vec::<f32>(),
                k_slice.to_vec::<f32>()
            );
            assert_eq!(
                src_kv.v_cache_raw().to_vec::<f32>(),
                v_slice.to_vec::<f32>()
            );
            let src_gdn = gdn_snap
                .layer(idx)
                .ok_or_else(|| anyhow!("missing snap gdn layer {idx}"))?;
            let dst_gdn = restored_gdn
                .layer(idx)
                .ok_or_else(|| anyhow!("missing restored gdn layer {idx}"))?;
            assert_eq!(
                src_gdn.conv().to_vec::<f32>(),
                dst_gdn.conv().to_vec::<f32>()
            );
            assert_eq!(src_gdn.ssm().to_vec::<f32>(), dst_gdn.ssm().to_vec::<f32>());
        }
        Ok(())
    }

    #[test]
    fn duplicate_key_replacement_updates_entry_and_bytes() -> Result<()> {
        let device = CpuDevice::new();
        let (kv1, gdn1, b1) = make_snapshot(&device, DType::F32, 2, 1.0)?;
        let (kv2, gdn2, b2) = make_snapshot(&device, DType::F32, 2, 2.0)?;
        let expected_conv = gdn2
            .layer(0)
            .ok_or_else(|| anyhow!("missing gdn layer 0"))?
            .conv()
            .to_vec::<f32>();
        let mut cache = GdnPrefixCache::new(GdnPrefixCacheConfig {
            max_slots: 2,
            max_bytes: b1.saturating_add(b2),
        });
        assert!(cache.insert(vec![7, 8], None, 0, kv1, gdn1, b1));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.used_bytes(), b1);

        assert!(cache.insert(vec![7, 8], None, 0, kv2, gdn2, b2));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.used_bytes(), b2);
        let hit = cache
            .lookup_longest(&[7, 8, 9], None)
            .ok_or_else(|| anyhow!("expected hit after duplicate-key replacement"))?;
        let conv = hit
            .gdn
            .layer(0)
            .ok_or_else(|| anyhow!("missing gdn layer 0"))?
            .conv()
            .to_vec::<f32>();
        assert_eq!(conv, expected_conv);
        Ok(())
    }

    #[test]
    fn zero_capacity_configs_disable_cache() -> Result<()> {
        let device = CpuDevice::new();
        let (kv1, gdn1, b1) = make_snapshot(&device, DType::F32, 2, 1.0)?;
        let (kv2, gdn2, b2) = make_snapshot(&device, DType::F32, 2, 2.0)?;

        let mut zero_slots = GdnPrefixCache::new(GdnPrefixCacheConfig {
            max_slots: 0,
            max_bytes: b1.saturating_mul(4),
        });
        assert!(!zero_slots.config().is_enabled());
        assert!(!zero_slots.insert(vec![1, 2], None, 0, kv1, gdn1, b1));
        assert_eq!(zero_slots.len(), 0);
        assert_eq!(zero_slots.used_bytes(), 0);
        assert!(zero_slots.lookup_longest(&[1, 2, 3], None).is_none());

        let mut zero_bytes = GdnPrefixCache::new(GdnPrefixCacheConfig {
            max_slots: 4,
            max_bytes: 0,
        });
        assert!(!zero_bytes.config().is_enabled());
        assert!(!zero_bytes.insert(vec![1, 2], None, 0, kv2, gdn2, b2));
        assert_eq!(zero_bytes.len(), 0);
        assert_eq!(zero_bytes.used_bytes(), 0);
        assert!(zero_bytes.lookup_longest(&[1, 2, 3], None).is_none());
        Ok(())
    }

    #[test]
    fn media_digest_isolates_multimodal_and_text_entries() -> Result<()> {
        let device = CpuDevice::new();
        let (kv_mm, gdn_mm, b_mm) = make_snapshot(&device, DType::F32, 4, 1.0)?;
        let (kv_mm2, gdn_mm2, b_mm2) = make_snapshot(&device, DType::F32, 4, 2.0)?;
        let digest_a = [0xAA; 32];
        let digest_b = [0xBB; 32];

        let mut cache = GdnPrefixCache::new(GdnPrefixCacheConfig {
            max_slots: 4,
            max_bytes: b_mm.saturating_add(b_mm2).saturating_mul(2),
        });
        assert!(cache.insert(vec![10, 20, 30], Some(digest_a), 17, kv_mm, gdn_mm, b_mm));
        // Same tokens with a different media digest must miss.
        assert!(cache
            .lookup_longest(&[10, 20, 30, 40], Some(digest_b))
            .is_none());
        // Text-only lookup against a multimodal entry must miss.
        assert!(cache.lookup_longest(&[10, 20, 30, 40], None).is_none());
        // Exact match returns stored rope_lag.
        let hit = cache
            .lookup_longest(&[10, 20, 30, 40], Some(digest_a))
            .ok_or_else(|| anyhow!("expected multimodal prefix hit"))?;
        assert_eq!(hit.media_digest, Some(digest_a));
        assert_eq!(hit.rope_lag, 17);

        // Inserting same tokens with another media digest keeps both entries.
        assert!(cache.insert(vec![10, 20, 30], Some(digest_b), 23, kv_mm2, gdn_mm2, b_mm2));
        assert_eq!(cache.len(), 2);
        let hit_a = cache
            .lookup_longest(&[10, 20, 30, 40], Some(digest_a))
            .ok_or_else(|| anyhow!("expected digest_a hit"))?;
        assert_eq!(hit_a.rope_lag, 17);
        let hit_b = cache
            .lookup_longest(&[10, 20, 30, 40], Some(digest_b))
            .ok_or_else(|| anyhow!("expected digest_b hit"))?;
        assert_eq!(hit_b.rope_lag, 23);
        Ok(())
    }
}
