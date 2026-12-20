//! Bounded LRU prefix cache for single-sequence Qwen3-VL multimodal KV snapshots.
//!
//! Entries are keyed by a 64-bit FNV-1a bucket over `(tokens, media_digest)`
//! with exact token-slice and digest checks on lookup. A lookup requires a
//! strict prefix match (`entry.tokens.len() < prompt.len()`) so the remaining
//! suffix runs and produces last-token logits.
//!
//! Eviction enforces both `max_slots` and `max_bytes`. A single entry larger
//! than `max_bytes` is rejected without evicting existing entries.

use std::collections::HashMap;

use boostr::inference::LayeredKvCache;
use boostr::{DType, IndexingOps, Runtime};

use crate::engine::lanes::gdn_prefix_cache::hash_prefix_key;

/// Default maximum number of cached Qwen3-VL KV prefix snapshots.
pub const DEFAULT_QWEN3VL_PREFIX_CACHE_SLOTS: usize = 4;

/// Default maximum tensor bytes retained by a Qwen3-VL KV prefix cache.
pub const DEFAULT_QWEN3VL_PREFIX_CACHE_BYTES: usize = 512 * 1024 * 1024;

/// Bounds for a [`Qwen3VlPrefixCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen3VlPrefixCacheConfig {
    /// Maximum number of snapshots held at once. `0` disables caching.
    pub max_slots: usize,
    /// Maximum total tensor bytes held across all snapshots. `0` disables caching.
    pub max_bytes: usize,
}

impl Default for Qwen3VlPrefixCacheConfig {
    fn default() -> Self {
        Self {
            max_slots: DEFAULT_QWEN3VL_PREFIX_CACHE_SLOTS,
            max_bytes: DEFAULT_QWEN3VL_PREFIX_CACHE_BYTES,
        }
    }
}

impl Qwen3VlPrefixCacheConfig {
    /// True when both slot and byte budgets allow storing snapshots.
    pub fn is_enabled(&self) -> bool {
        self.max_slots > 0 && self.max_bytes > 0
    }
}

/// One cached batch-1 Qwen3-VL multimodal KV prefix snapshot.
pub struct Qwen3VlPrefixEntry<R: Runtime<DType = DType>> {
    /// Exact prompt prefix tokens represented by `kv`.
    pub tokens: Vec<u32>,
    /// Combined SHA-256 digest of attached images and token limits.
    pub media_digest: [u8; 32],
    /// Batch-1 attention KV cache covering `0..kv_rows`.
    pub kv: LayeredKvCache<R>,
    /// Number of KV rows stored in `kv` (`kv.seq_len()`).
    pub kv_rows: usize,
    /// KV-slot minus rope-position lag accumulated by the cached prefix.
    pub rope_lag: usize,
    /// Exact tensor byte size of `kv`.
    pub bytes: usize,
    /// Monotonic access tick for LRU eviction.
    pub last_used: u64,
}

/// Bounded LRU store of exact-prefix Qwen3-VL KV snapshots.
pub struct Qwen3VlPrefixCache<R: Runtime<DType = DType>> {
    config: Qwen3VlPrefixCacheConfig,
    buckets: HashMap<u64, Vec<Qwen3VlPrefixEntry<R>>>,
    len: usize,
    used_bytes: usize,
    clock: u64,
}

impl<R: Runtime<DType = DType>> Qwen3VlPrefixCache<R> {
    /// Create an empty cache enforcing `config`.
    pub fn new(config: Qwen3VlPrefixCacheConfig) -> Self {
        Self {
            config,
            buckets: HashMap::new(),
            len: 0,
            used_bytes: 0,
            clock: 0,
        }
    }

    /// Active slot and byte bounds.
    pub fn config(&self) -> Qwen3VlPrefixCacheConfig {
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
        media_digest: [u8; 32],
    ) -> Option<&Qwen3VlPrefixEntry<R>> {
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
    /// disabled, `tokens` is empty, `kv.seq_len()` is zero, or
    /// `bytes > config.max_bytes`.
    pub fn insert(
        &mut self,
        tokens: Vec<u32>,
        media_digest: [u8; 32],
        rope_lag: usize,
        kv: LayeredKvCache<R>,
        bytes: usize,
    ) -> bool
    where
        R::Client: IndexingOps<R>,
    {
        let kv_rows = kv.seq_len();
        if !self.config.is_enabled()
            || tokens.is_empty()
            || kv_rows == 0
            || bytes > self.config.max_bytes
        {
            return false;
        }

        let hash = hash_prefix_key(&tokens, Some(media_digest));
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

        self.buckets
            .entry(hash)
            .or_default()
            .push(Qwen3VlPrefixEntry {
                tokens,
                media_digest,
                kv,
                kv_rows,
                rope_lag,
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

/// Exact byte cost of a batch-1 KV snapshot holding `prefix_len` rows.
pub(crate) fn kv_snapshot_bytes<R: Runtime<DType = DType>>(
    kv: &LayeredKvCache<R>,
    prefix_len: usize,
) -> usize
where
    R::Client: IndexingOps<R>,
{
    (0..kv.num_layers())
        .filter_map(|idx| kv.layer(idx))
        .map(|layer| {
            let elem_bytes = layer.k_cache_raw().dtype().size_in_bytes();
            2usize
                .saturating_mul(layer.num_kv_heads())
                .saturating_mul(prefix_len)
                .saturating_mul(layer.head_dim())
                .saturating_mul(elem_bytes)
        })
        .fold(0usize, usize::saturating_add)
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::{anyhow, Result};
    use boostr::inference::LayeredKvCacheConfig;
    use boostr::runtime::cpu::{CpuDevice, CpuRuntime};
    use boostr::Tensor;

    fn make_kv(
        device: &CpuDevice,
        dtype: DType,
        prefix_len: usize,
        seed: f32,
    ) -> Result<(LayeredKvCache<CpuRuntime>, usize)> {
        let client = CpuRuntime::default_client(device);
        let kv_cfg = LayeredKvCacheConfig {
            batch_size: 1,
            num_kv_heads: 2,
            initial_capacity: prefix_len,
            max_seq_len: prefix_len,
            head_dim: 4,
            dtype,
        };
        let mut kv = LayeredKvCache::<CpuRuntime>::new(2, &kv_cfg, device)?;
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
        let bytes = kv_snapshot_bytes(&kv, prefix_len);
        Ok((kv, bytes))
    }

    #[test]
    fn exact_prefix_hit_and_strict_prefix_requirement() -> Result<()> {
        let device = CpuDevice::new();
        let (kv, bytes) = make_kv(&device, DType::F32, 3, 1.0)?;
        let digest = [0x11; 32];
        let mut cache = Qwen3VlPrefixCache::new(Qwen3VlPrefixCacheConfig {
            max_slots: 4,
            max_bytes: bytes * 4,
        });
        assert!(cache.insert(vec![10, 20, 30], digest, 5, kv, bytes));

        // Exact length equal to prompt length must miss (no suffix left).
        assert!(cache.lookup_longest(&[10, 20, 30], digest).is_none());
        // Shorter prompt must miss.
        assert!(cache.lookup_longest(&[10, 20], digest).is_none());
        // Different token sequence must miss.
        assert!(cache.lookup_longest(&[10, 21, 30, 40], digest).is_none());
        // Strict prefix must hit with stored metadata.
        let hit = cache
            .lookup_longest(&[10, 20, 30, 40], digest)
            .ok_or_else(|| anyhow!("expected prefix hit"))?;
        assert_eq!(hit.tokens, vec![10, 20, 30]);
        assert_eq!(hit.media_digest, digest);
        assert_eq!(hit.kv_rows, 3);
        assert_eq!(hit.rope_lag, 5);
        Ok(())
    }

    #[test]
    fn media_digest_isolates_entries() -> Result<()> {
        let device = CpuDevice::new();
        let (kv_a, b_a) = make_kv(&device, DType::F32, 4, 1.0)?;
        let (kv_b, b_b) = make_kv(&device, DType::F32, 4, 2.0)?;
        let digest_a = [0xAA; 32];
        let digest_b = [0xBB; 32];

        let mut cache = Qwen3VlPrefixCache::new(Qwen3VlPrefixCacheConfig {
            max_slots: 4,
            max_bytes: b_a.saturating_add(b_b).saturating_mul(2),
        });
        assert!(cache.insert(vec![1, 2, 3], digest_a, 11, kv_a, b_a));
        assert!(cache.lookup_longest(&[1, 2, 3, 4], digest_b).is_none());
        assert!(cache.insert(vec![1, 2, 3], digest_b, 19, kv_b, b_b));
        assert_eq!(cache.len(), 2);

        let hit_a = cache
            .lookup_longest(&[1, 2, 3, 4], digest_a)
            .ok_or_else(|| anyhow!("expected digest_a hit"))?;
        assert_eq!(hit_a.rope_lag, 11);
        let hit_b = cache
            .lookup_longest(&[1, 2, 3, 4], digest_b)
            .ok_or_else(|| anyhow!("expected digest_b hit"))?;
        assert_eq!(hit_b.rope_lag, 19);
        Ok(())
    }

    #[test]
    fn lru_eviction_by_slots_and_bytes_and_oversized_rejection() -> Result<()> {
        let device = CpuDevice::new();
        let (kv1, b1) = make_kv(&device, DType::F32, 2, 1.0)?;
        let (kv2, b2) = make_kv(&device, DType::F32, 2, 2.0)?;
        let (kv3, b3) = make_kv(&device, DType::F32, 2, 3.0)?;
        let (kv_big, b_big) = make_kv(&device, DType::F32, 32, 4.0)?;
        let digest = [0x33; 32];
        assert!(b_big > b1 + b2 + b3);

        // Slot-bounded LRU eviction.
        let mut slot_cache = Qwen3VlPrefixCache::new(Qwen3VlPrefixCacheConfig {
            max_slots: 2,
            max_bytes: b1 + b2 + b3,
        });
        assert!(slot_cache.insert(vec![1, 1], digest, 0, kv1, b1));
        assert!(slot_cache.insert(vec![2, 2], digest, 0, kv2, b2));
        // Touch [1, 1] so [2, 2] becomes LRU.
        assert!(slot_cache.lookup_longest(&[1, 1, 9], digest).is_some());
        assert!(slot_cache.insert(vec![3, 3], digest, 0, kv3, b3));
        assert_eq!(slot_cache.len(), 2);
        assert!(slot_cache.lookup_longest(&[2, 2, 9], digest).is_none());
        assert!(slot_cache.lookup_longest(&[1, 1, 9], digest).is_some());
        assert!(slot_cache.lookup_longest(&[3, 3, 9], digest).is_some());

        // Oversized entry rejected without evicting existing entries.
        assert!(!slot_cache.insert(vec![9; 32], digest, 0, kv_big, b_big));
        assert_eq!(slot_cache.len(), 2);
        assert!(slot_cache.lookup_longest(&[1, 1, 9], digest).is_some());
        assert!(slot_cache.lookup_longest(&[3, 3, 9], digest).is_some());

        // Byte-bounded LRU eviction.
        let (kv_a, ba) = make_kv(&device, DType::F32, 2, 5.0)?;
        let (kv_b, bb) = make_kv(&device, DType::F32, 2, 6.0)?;
        let mut byte_cache = Qwen3VlPrefixCache::new(Qwen3VlPrefixCacheConfig {
            max_slots: 10,
            max_bytes: ba,
        });
        assert!(byte_cache.insert(vec![4, 4], digest, 0, kv_a, ba));
        assert!(byte_cache.insert(vec![5, 5], digest, 0, kv_b, bb));
        assert_eq!(byte_cache.len(), 1);
        assert_eq!(byte_cache.used_bytes(), bb);
        assert!(byte_cache.lookup_longest(&[4, 4, 9], digest).is_none());
        assert!(byte_cache.lookup_longest(&[5, 5, 9], digest).is_some());
        Ok(())
    }

    #[test]
    fn hash_collision_rejects_differing_tokens() -> Result<()> {
        let device = CpuDevice::new();
        let (kv, bytes) = make_kv(&device, DType::F32, 3, 2.0)?;
        let digest = [0x44; 32];
        let mut cache = Qwen3VlPrefixCache::new(Qwen3VlPrefixCacheConfig {
            max_slots: 4,
            max_bytes: bytes * 4,
        });
        let colliding_hash = hash_prefix_key(&[1, 2, 3], Some(digest));
        cache.buckets.insert(
            colliding_hash,
            vec![Qwen3VlPrefixEntry {
                tokens: vec![9, 9, 9],
                media_digest: digest,
                kv,
                kv_rows: 3,
                rope_lag: 0,
                bytes,
                last_used: 1,
            }],
        );
        cache.len = 1;
        cache.used_bytes = bytes;

        assert!(cache.lookup_longest(&[1, 2, 3, 4], digest).is_none());
        let hit = cache
            .lookup_longest(&[9, 9, 9, 4], digest)
            .ok_or_else(|| anyhow!("expected hit for exact stored tokens"))?;
        assert_eq!(hit.tokens, vec![9, 9, 9]);
        Ok(())
    }

    #[test]
    fn zero_capacity_disables_cache() -> Result<()> {
        let device = CpuDevice::new();
        let (kv1, b1) = make_kv(&device, DType::F32, 2, 1.0)?;
        let (kv2, b2) = make_kv(&device, DType::F32, 2, 2.0)?;
        let digest = [0x55; 32];

        let mut zero_slots = Qwen3VlPrefixCache::new(Qwen3VlPrefixCacheConfig {
            max_slots: 0,
            max_bytes: b1.saturating_mul(4),
        });
        assert!(!zero_slots.config().is_enabled());
        assert!(!zero_slots.insert(vec![1, 2], digest, 0, kv1, b1));
        assert!(zero_slots.is_empty());
        assert!(zero_slots.lookup_longest(&[1, 2, 3], digest).is_none());

        let mut zero_bytes = Qwen3VlPrefixCache::new(Qwen3VlPrefixCacheConfig {
            max_slots: 4,
            max_bytes: 0,
        });
        assert!(!zero_bytes.config().is_enabled());
        assert!(!zero_bytes.insert(vec![1, 2], digest, 0, kv2, b2));
        assert!(zero_bytes.is_empty());
        assert!(zero_bytes.lookup_longest(&[1, 2, 3], digest).is_none());
        Ok(())
    }
}
