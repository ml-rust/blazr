//! Bounded LRU cache for encoded vision-tower image embeddings.
//!
//! Entries are keyed by a 64-bit FNV-1a hash, raw byte length, active
//! `(image_min_tokens, image_max_tokens)` limits, and a SHA-256 digest of the
//! raw image bytes so identical images reuse cached tensors without re-running
//! the vision tower and without storing full raw image buffers in memory.
//!
//! Cached values hold [`ImageEmbeds`] whose `Tensor<R>` clones share device
//! storage by reference count. Eviction enforces both `max_entries` and
//! `max_bytes`. A single entry larger than `max_bytes` is rejected without
//! evicting existing entries.

use std::collections::HashMap;

use sha2::{Digest, Sha256};

use boostr::model::qwen35::ImageEmbeds;
use boostr::{DType, Runtime, Tensor};

/// Default maximum number of cached image embeddings per vision tower.
pub const DEFAULT_VISION_CACHE_MAX_ENTRIES: usize = 16;

/// Default maximum tensor bytes retained by a vision tower's embedding cache.
pub const DEFAULT_VISION_CACHE_MAX_BYTES: usize = 256 * 1024 * 1024;

/// Bounds for a [`VisionEmbedCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionEmbedCacheConfig {
    /// Maximum number of cached images held at once. `0` disables caching.
    pub max_entries: usize,
    /// Maximum total tensor bytes held across all entries. `0` disables caching.
    pub max_bytes: usize,
}

impl Default for VisionEmbedCacheConfig {
    fn default() -> Self {
        Self {
            max_entries: DEFAULT_VISION_CACHE_MAX_ENTRIES,
            max_bytes: DEFAULT_VISION_CACHE_MAX_BYTES,
        }
    }
}

impl VisionEmbedCacheConfig {
    /// True when both entry and byte budgets allow storing embeddings.
    pub fn is_enabled(&self) -> bool {
        self.max_entries > 0 && self.max_bytes > 0
    }
}

/// Cache key combining FNV-1a hash, raw length, token limits, and SHA-256 digest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VisionEmbedKey {
    /// 64-bit FNV-1a hash of the raw image bytes.
    pub fnv1a: u64,
    /// Length of the raw image bytes.
    pub len: usize,
    /// Active minimum vision output tokens.
    pub min_tokens: usize,
    /// Active maximum vision output tokens.
    pub max_tokens: usize,
    /// SHA-256 digest of the raw image bytes.
    pub sha256: [u8; 32],
}

impl VisionEmbedKey {
    /// Build a cache key for `image_bytes` encoded under `(min_tokens, max_tokens)`.
    pub fn new(image_bytes: &[u8], min_tokens: usize, max_tokens: usize) -> Self {
        let mut sha256 = [0u8; 32];
        let digest = Sha256::digest(image_bytes);
        sha256.copy_from_slice(digest.as_slice());
        Self {
            fnv1a: fnv1a_hash(image_bytes),
            len: image_bytes.len(),
            min_tokens,
            max_tokens,
            sha256,
        }
    }
}

struct CacheEntry<R: Runtime<DType = DType>> {
    value: ImageEmbeds<R>,
    deepstack: Vec<Tensor<R>>,
    bytes: usize,
    last_used: u64,
}

/// Bounded LRU store of encoded [`ImageEmbeds`].
pub struct VisionEmbedCache<R: Runtime<DType = DType>> {
    config: VisionEmbedCacheConfig,
    entries: HashMap<VisionEmbedKey, CacheEntry<R>>,
    used_bytes: usize,
    clock: u64,
}

impl<R: Runtime<DType = DType>> VisionEmbedCache<R> {
    /// Create an empty cache enforcing `config`.
    pub fn new(config: VisionEmbedCacheConfig) -> Self {
        Self {
            config,
            entries: HashMap::new(),
            used_bytes: 0,
            clock: 0,
        }
    }

    /// Active entry and byte bounds.
    pub fn config(&self) -> VisionEmbedCacheConfig {
        self.config
    }

    /// Number of stored image embeddings.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when no embedding is stored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total tensor bytes held by stored embeddings.
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// Drop every cached embedding and reset byte usage to zero.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.used_bytes = 0;
    }

    /// Look up `key`, refreshing its LRU tick on a hit.
    pub fn get(&mut self, key: &VisionEmbedKey) -> Option<ImageEmbeds<R>> {
        self.get_with_deepstack(key).map(|(value, _)| value)
    }

    /// Look up `key` together with cached DeepStack features, refreshing its
    /// LRU tick on a hit.
    pub fn get_with_deepstack(
        &mut self,
        key: &VisionEmbedKey,
    ) -> Option<(ImageEmbeds<R>, Vec<Tensor<R>>)> {
        if !self.config.is_enabled() {
            return None;
        }
        self.clock = self.clock.saturating_add(1);
        let tick = self.clock;
        let entry = self.entries.get_mut(key)?;
        entry.last_used = tick;
        Some((
            clone_image_embeds(&entry.value),
            clone_deepstack(&entry.deepstack),
        ))
    }

    /// Insert or replace `value` at `key` with no DeepStack features.
    ///
    /// Returns `false` without evicting existing entries when caching is
    /// disabled or the tensor exceeds `config.max_bytes`.
    pub fn insert(&mut self, key: VisionEmbedKey, value: ImageEmbeds<R>) -> bool {
        self.insert_with_deepstack(key, value, Vec::new())
    }

    /// Insert or replace `value` and its DeepStack layer tensors at `key`.
    ///
    /// Returns `false` without evicting existing entries when caching is
    /// disabled or the combined tensor bytes exceed `config.max_bytes`.
    pub fn insert_with_deepstack(
        &mut self,
        key: VisionEmbedKey,
        value: ImageEmbeds<R>,
        deepstack: Vec<Tensor<R>>,
    ) -> bool {
        if !self.config.is_enabled() {
            return false;
        }
        let bytes = entry_byte_size(&value, &deepstack);
        if bytes > self.config.max_bytes {
            return false;
        }

        if let Some(old) = self.entries.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
        }

        while self.entries.len() >= self.config.max_entries
            || self.used_bytes.saturating_add(bytes) > self.config.max_bytes
        {
            if !self.evict_lru() {
                return false;
            }
        }

        self.clock = self.clock.saturating_add(1);
        let tick = self.clock;
        self.entries.insert(
            key,
            CacheEntry {
                value,
                deepstack,
                bytes,
                last_used: tick,
            },
        );
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        true
    }

    fn evict_lru(&mut self) -> bool {
        let victim = self
            .entries
            .iter()
            .min_by_key(|(_, entry)| entry.last_used)
            .map(|(&key, _)| key);
        let Some(key) = victim else {
            return false;
        };
        if let Some(removed) = self.entries.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(removed.bytes);
            return true;
        }
        false
    }
}

/// Clone an [`ImageEmbeds`] handle without copying device tensor memory.
pub(crate) fn clone_image_embeds<R: Runtime<DType = DType>>(
    src: &ImageEmbeds<R>,
) -> ImageEmbeds<R> {
    ImageEmbeds {
        embeds: src.embeds.clone(),
        grid: src.grid,
    }
}

/// Clone DeepStack tensor handles without copying device memory.
pub(crate) fn clone_deepstack<R: Runtime<DType = DType>>(src: &[Tensor<R>]) -> Vec<Tensor<R>> {
    src.to_vec()
}

/// Exact byte cost of the embedding tensor inside `value`.
pub(crate) fn embeds_byte_size<R: Runtime<DType = DType>>(value: &ImageEmbeds<R>) -> usize {
    value
        .embeds
        .numel()
        .saturating_mul(value.embeds.dtype().size_in_bytes())
}

/// Exact byte cost of an image embedding plus all DeepStack layer tensors.
pub(crate) fn entry_byte_size<R: Runtime<DType = DType>>(
    value: &ImageEmbeds<R>,
    deepstack: &[Tensor<R>],
) -> usize {
    deepstack
        .iter()
        .map(|t| t.numel().saturating_mul(t.dtype().size_in_bytes()))
        .fold(embeds_byte_size(value), usize::saturating_add)
}

/// Compute one combined SHA-256 digest over token limits, image count, and
/// per-image SHA-256 digests so multimodal prefix cache keys avoid re-hashing
/// raw image buffers.
pub(crate) fn compute_media_digest(
    min_tokens: usize,
    max_tokens: usize,
    image_sha256s: &[[u8; 32]],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update((min_tokens as u64).to_le_bytes());
    hasher.update((max_tokens as u64).to_le_bytes());
    hasher.update((image_sha256s.len() as u64).to_le_bytes());
    for digest in image_sha256s {
        hasher.update(digest);
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(hasher.finalize().as_slice());
    out
}

/// 64-bit FNV-1a hash of `bytes`.
pub(crate) fn fnv1a_hash(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET_BASIS;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

#[cfg(test)]
mod tests {
    use boostr::model::qwen35::{ImageEmbeds, ImageGrid};
    use boostr::{CpuDevice, CpuRuntime, DType, Tensor};

    use super::*;

    fn make_embeds(
        device: &CpuDevice,
        rows: usize,
        hidden: usize,
        seed: f32,
    ) -> ImageEmbeds<CpuRuntime> {
        let vals: Vec<f32> = (0..(rows * hidden)).map(|i| seed + i as f32).collect();
        let embeds =
            Tensor::<CpuRuntime>::from_slice(&vals, &[rows, hidden], device).expect("tensor");
        ImageEmbeds {
            embeds,
            grid: ImageGrid { nx: rows, ny: 1 },
        }
    }

    #[test]
    fn hit_miss_and_config_key_isolation() {
        let device = CpuDevice::new();
        let mut cache = VisionEmbedCache::<CpuRuntime>::new(VisionEmbedCacheConfig {
            max_entries: 4,
            max_bytes: 1024,
        });

        let key_a = VisionEmbedKey::new(b"img-a", 4, 64);
        let key_a_diff_min = VisionEmbedKey::new(b"img-a", 8, 64);
        let key_a_diff_max = VisionEmbedKey::new(b"img-a", 4, 128);
        let key_b = VisionEmbedKey::new(b"img-b", 4, 64);

        assert!(cache.get(&key_a).is_none());
        assert!(cache.insert(key_a, make_embeds(&device, 2, 4, 1.0)));

        let hit = cache.get(&key_a).expect("cache hit");
        assert_eq!(hit.grid, ImageGrid { nx: 2, ny: 1 });
        assert_eq!(hit.embeds.dtype(), DType::F32);
        assert_eq!(
            hit.embeds.to_vec::<f32>(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        );

        assert!(cache.get(&key_a_diff_min).is_none());
        assert!(cache.get(&key_a_diff_max).is_none());
        assert!(cache.get(&key_b).is_none());
    }

    #[test]
    fn lru_eviction_by_entry_count() {
        let device = CpuDevice::new();
        let mut cache = VisionEmbedCache::<CpuRuntime>::new(VisionEmbedCacheConfig {
            max_entries: 2,
            max_bytes: 1024,
        });

        let k1 = VisionEmbedKey::new(b"1", 4, 64);
        let k2 = VisionEmbedKey::new(b"2", 4, 64);
        let k3 = VisionEmbedKey::new(b"3", 4, 64);

        assert!(cache.insert(k1, make_embeds(&device, 1, 2, 1.0)));
        assert!(cache.insert(k2, make_embeds(&device, 1, 2, 2.0)));
        // Touch k1 so k2 becomes LRU.
        assert!(cache.get(&k1).is_some());
        assert!(cache.insert(k3, make_embeds(&device, 1, 2, 3.0)));

        assert_eq!(cache.len(), 2);
        assert!(cache.get(&k2).is_none());
        assert!(cache.get(&k1).is_some());
        assert!(cache.get(&k3).is_some());
    }

    #[test]
    fn byte_budget_evicts_and_rejects_oversized() {
        let device = CpuDevice::new();
        let e1 = make_embeds(&device, 1, 2, 1.0); // 8 bytes
        let e2 = make_embeds(&device, 1, 2, 2.0); // 8 bytes
        let e_big = make_embeds(&device, 4, 4, 3.0); // 64 bytes
        let entry_bytes = embeds_byte_size(&e1);

        let mut cache = VisionEmbedCache::<CpuRuntime>::new(VisionEmbedCacheConfig {
            max_entries: 10,
            max_bytes: entry_bytes,
        });
        let k1 = VisionEmbedKey::new(b"1", 4, 64);
        let k2 = VisionEmbedKey::new(b"2", 4, 64);
        let k_big = VisionEmbedKey::new(b"big", 4, 64);

        assert!(cache.insert(k1, e1));
        assert_eq!(cache.used_bytes(), entry_bytes);
        // Oversized entry must fail without evicting k1.
        assert!(!cache.insert(k_big, e_big));
        assert_eq!(cache.len(), 1);
        assert!(cache.get(&k1).is_some());

        // Inserting k2 evicts k1 to stay inside max_bytes.
        assert!(cache.insert(k2, e2));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.used_bytes(), entry_bytes);
        assert!(cache.get(&k1).is_none());
        assert!(cache.get(&k2).is_some());
    }

    #[test]
    fn media_digest_changes_on_limits_order_and_content() {
        let a = VisionEmbedKey::new(b"img-a", 4, 64).sha256;
        let b = VisionEmbedKey::new(b"img-b", 4, 64).sha256;
        let base = compute_media_digest(4, 64, &[a, b]);
        assert_eq!(base, compute_media_digest(4, 64, &[a, b]));
        assert_ne!(base, compute_media_digest(8, 64, &[a, b]));
        assert_ne!(base, compute_media_digest(4, 128, &[a, b]));
        assert_ne!(base, compute_media_digest(4, 64, &[b, a]));
        assert_ne!(base, compute_media_digest(4, 64, &[a]));
    }

    #[test]
    fn deepstack_tensors_are_cached_and_counted_in_used_bytes() {
        let device = CpuDevice::new();
        let e = make_embeds(&device, 2, 4, 1.0); // 32 bytes
        let ds0 = Tensor::<CpuRuntime>::from_slice(&[1.0f32; 8], &[2, 4], &device).expect("ds0"); // 32 bytes
        let ds1 = Tensor::<CpuRuntime>::from_slice(&[2.0f32; 8], &[2, 4], &device).expect("ds1"); // 32 bytes
        let expected_bytes = entry_byte_size(&e, &[ds0.clone(), ds1.clone()]);
        assert_eq!(expected_bytes, 96);

        let mut cache = VisionEmbedCache::<CpuRuntime>::new(VisionEmbedCacheConfig {
            max_entries: 4,
            max_bytes: 96,
        });
        let key = VisionEmbedKey::new(b"img-ds", 4, 64);
        assert!(cache.insert_with_deepstack(key, e, vec![ds0, ds1]));
        assert_eq!(cache.used_bytes(), 96);

        let (hit_img, hit_ds) = cache.get_with_deepstack(&key).expect("cache hit");
        assert_eq!(hit_img.grid, ImageGrid { nx: 2, ny: 1 });
        assert_eq!(hit_ds.len(), 2);
        assert_eq!(hit_ds[0].to_vec::<f32>(), vec![1.0; 8]);
        assert_eq!(hit_ds[1].to_vec::<f32>(), vec![2.0; 8]);
    }
}
