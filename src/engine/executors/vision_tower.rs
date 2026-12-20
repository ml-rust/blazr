//! The vision tower an executor holds beside a `qwen35` model: the encoder
//! loaded from an mmproj GGUF, its preprocessing config with the token
//! limits applied, and the three marker ids the tokenizer names.

use std::path::Path;

use anyhow::{anyhow, Result};
use sha2::{Digest, Sha256};

use boostr::model::qwen35::{ImageEmbeds, ImageGrid, VisionMarkers};
use boostr::model::vision::qwen3vl::{
    load_qwen3vl_vision_gguf, preprocess_bytes, PreprocessedImage, Qwen3VlVision,
    Qwen3VlVisionConfig,
};
use boostr::model::ModelClient;
use boostr::{DType, Runtime, Tensor};
use splintr::AnyTokenizer;

use super::vision_embed_cache::{
    clone_deepstack, clone_image_embeds, compute_media_digest, VisionEmbedCache,
    VisionEmbedCacheConfig, VisionEmbedKey,
};

/// Text of the marker before an image's rows.
pub const VISION_START: &str = "<|vision_start|>";
/// Text of the marker after an image's rows.
pub const VISION_END: &str = "<|vision_end|>";
/// Text of the placeholder the prompt plan expands to an image's rows.
pub const IMAGE_PAD: &str = "<|image_pad|>";
/// The three markers in the order the server inserts them per image.
pub const MARKER_NAMES: [&str; 3] = [VISION_START, IMAGE_PAD, VISION_END];
/// What the server writes into a message at each image's position.
pub const IMAGE_MARKER_TEXT: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// Error text for an image request on an executor without a tower.
pub const NO_TOWER_ERROR: &str = "image input is not supported - hint: if this is unexpected, you may need to provide the mmproj (--mmproj)";

/// Output-token bounds a tower resizes every image into.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ImageTokenLimits {
    /// Fewest output tokens; `None` keeps the mmproj default.
    pub min_tokens: Option<usize>,
    /// Most output tokens; `None` keeps the mmproj default.
    pub max_tokens: Option<usize>,
}

/// One encoded image together with its per-layer DeepStack feature tensors.
pub(super) type EncodedImageWithDeepstack<R> = (ImageEmbeds<R>, Vec<Tensor<R>>);

/// A loaded Qwen3-VL tower with its marker ids and bounded embedding cache.
pub struct VisionTower<R: Runtime<DType = DType>> {
    tower: Qwen3VlVision<R>,
    config: Qwen3VlVisionConfig,
    markers: VisionMarkers,
    embed_cache: std::sync::Mutex<VisionEmbedCache<R>>,
}

impl<R: Runtime<DType = DType>> VisionTower<R>
where
    R::Client: ModelClient<R>,
{
    /// Load the tower from `mmproj` onto `device` and look the marker ids up
    /// in `tokenizer`.
    ///
    /// # Errors
    ///
    /// The mmproj does not load, a marker is not a special token of the
    /// tokenizer, or `limits` is empty or inverted.
    pub fn load(
        mmproj: &Path,
        device: &R::Device,
        tokenizer: &AnyTokenizer,
        limits: ImageTokenLimits,
    ) -> Result<Self> {
        let markers = lookup_markers(tokenizer)?;
        let tower = load_qwen3vl_vision_gguf::<R, _>(mmproj, device)
            .map_err(|e| anyhow!("mmproj {} failed to load: {e}", mmproj.display()))?;
        let mut config = tower.config().clone();
        if let Some(min) = limits.min_tokens {
            config.image_min_tokens = min;
        }
        if let Some(max) = limits.max_tokens {
            config.image_max_tokens = max;
        }
        if config.image_min_tokens == 0 || config.image_min_tokens > config.image_max_tokens {
            return Err(anyhow!(
                "image token limits min={} max={} are not 1 <= min <= max",
                config.image_min_tokens,
                config.image_max_tokens
            ));
        }
        Ok(Self {
            tower,
            config,
            markers,
            embed_cache: std::sync::Mutex::new(VisionEmbedCache::new(
                VisionEmbedCacheConfig::default(),
            )),
        })
    }

    /// The preprocessing config in force, token limits applied.
    pub fn config(&self) -> &Qwen3VlVisionConfig {
        &self.config
    }

    /// The marker ids of the tokenizer this tower was loaded against.
    pub fn markers(&self) -> VisionMarkers {
        self.markers
    }

    /// Compute the combined SHA-256 media digest for `raw_images` under the
    /// active token limits without locking `embed_cache`, decoding images, or
    /// running GPU ops.
    pub fn media_digest_for_raw(&self, raw_images: &[Vec<u8>]) -> [u8; 32] {
        media_digest_for_raw_with_limits(
            self.config.image_min_tokens,
            self.config.image_max_tokens,
            raw_images,
        )
    }

    /// Decode, resize, and normalize one image.
    fn preprocess_one(&self, index: usize, bytes: &[u8]) -> Result<PreprocessedImage> {
        preprocess_bytes(bytes, &self.config)
            .map_err(|e| anyhow!("image {index} failed to preprocess: {e}"))
    }

    /// Resize and normalize every image; `images[i]` becomes `out[i]`.
    ///
    /// # Errors
    ///
    /// An image does not decode or has an empty side; the message names its
    /// index.
    pub fn preprocess(&self, images: &[Vec<u8>]) -> Result<Vec<PreprocessedImage>> {
        images
            .iter()
            .enumerate()
            .map(|(index, bytes)| self.preprocess_one(index, bytes))
            .collect()
    }

    /// Encode every preprocessed image, one tower call each, in order.
    pub fn encode<C>(&self, client: &C, images: &[PreprocessedImage]) -> Result<Vec<ImageEmbeds<R>>>
    where
        C: ModelClient<R>,
    {
        images
            .iter()
            .enumerate()
            .map(|(index, image)| {
                let embeds = self
                    .tower
                    .encode_image(client, image)
                    .map_err(|e| anyhow!("image {index} failed to encode: {e}"))?;
                Ok(ImageEmbeds {
                    embeds,
                    grid: grid_of(image),
                })
            })
            .collect()
    }

    /// Build the cache key for `raw` and look up its cached embeddings without
    /// holding the mutex past the lookup.
    fn lookup_cached_with_deepstack(
        &self,
        raw: &[u8],
        min_tokens: usize,
        max_tokens: usize,
    ) -> Result<(VisionEmbedKey, Option<EncodedImageWithDeepstack<R>>)> {
        let key = VisionEmbedKey::new(raw, min_tokens, max_tokens);
        let cached = {
            let mut cache = self
                .embed_cache
                .lock()
                .map_err(|_| anyhow!("vision embed cache mutex poisoned"))?;
            cache.get_with_deepstack(&key)
        };
        Ok((key, cached))
    }

    /// Upload, encode, and cache one preprocessed image with its DeepStack tensors.
    ///
    /// The cache mutex is locked only for the insert, never across the forward pass.
    fn encode_one_and_cache<C>(
        &self,
        client: &C,
        index: usize,
        key: VisionEmbedKey,
        image: &PreprocessedImage,
    ) -> Result<EncodedImageWithDeepstack<R>>
    where
        C: ModelClient<R>,
    {
        if image.pixels.len() != 3 * image.width * image.height {
            return Err(anyhow!(
                "image {index} has {} floats for a {}x{} image, want {}",
                image.pixels.len(),
                image.width,
                image.height,
                3 * image.width * image.height
            ));
        }
        let input = Tensor::<R>::from_slice(
            &image.pixels,
            &[1, 3, image.height, image.width],
            client.device(),
        )
        .map_err(|e| anyhow!("image {index} failed to upload pixels: {e}"))?;
        let (embeds, deepstack) = self
            .tower
            .encode_tensor_with_deepstack(client, &input)
            .map_err(|e| anyhow!("image {index} failed to encode: {e}"))?;
        let entry = ImageEmbeds {
            embeds,
            grid: grid_of(image),
        };
        let to_store = clone_image_embeds(&entry);
        let ds_to_store = clone_deepstack(&deepstack);
        {
            let mut cache = self
                .embed_cache
                .lock()
                .map_err(|_| anyhow!("vision embed cache mutex poisoned"))?;
            cache.insert_with_deepstack(key, to_store, ds_to_store);
        }
        Ok((entry, deepstack))
    }

    /// Encode raw image bytes using the bounded LRU embedding cache, decoding
    /// and resizing an image only on a cache miss.
    ///
    /// Delegates to [`Self::encode_raw_cached_with_deepstack`] and drops the
    /// DeepStack layer tensors for callers that do not use them (Qwen3.5).
    pub fn encode_raw_cached<C>(
        &self,
        client: &C,
        raw_images: &[Vec<u8>],
    ) -> Result<(Vec<ImageEmbeds<R>>, [u8; 32])>
    where
        C: ModelClient<R>,
    {
        let (entries, media_digest) = self.encode_raw_cached_with_deepstack(client, raw_images)?;
        let embeds = entries.into_iter().map(|(img, _)| img).collect();
        Ok((embeds, media_digest))
    }

    /// Encode raw image bytes and their DeepStack layer features using the
    /// bounded LRU embedding cache.
    ///
    /// Checks `embed_cache` first using `(bytes, min_tokens, max_tokens)`. Only
    /// on a cache miss does it decode/resize the image and run the vision tower.
    /// Returns `(ImageEmbeds, deepstack)` pairs and one combined SHA-256 media
    /// digest. The cache mutex is never held across preprocessing or forward.
    pub fn encode_raw_cached_with_deepstack<C>(
        &self,
        client: &C,
        raw_images: &[Vec<u8>],
    ) -> Result<(Vec<EncodedImageWithDeepstack<R>>, [u8; 32])>
    where
        C: ModelClient<R>,
    {
        let min_tokens = self.config.image_min_tokens;
        let max_tokens = self.config.image_max_tokens;
        let mut out = Vec::with_capacity(raw_images.len());
        let mut image_sha256s = Vec::with_capacity(raw_images.len());
        for (index, raw) in raw_images.iter().enumerate() {
            let (key, cached) = self.lookup_cached_with_deepstack(raw, min_tokens, max_tokens)?;
            image_sha256s.push(key.sha256);
            if let Some(hit) = cached {
                out.push(hit);
                continue;
            }
            let image = self.preprocess_one(index, raw)?;
            out.push(self.encode_one_and_cache(client, index, key, &image)?);
        }
        let media_digest = compute_media_digest(min_tokens, max_tokens, &image_sha256s);
        Ok((out, media_digest))
    }

    /// Encode preprocessed images using the bounded LRU embedding cache.
    ///
    /// Delegates to [`Self::encode_cached_with_deepstack`] and drops the
    /// DeepStack layer tensors for callers that do not use them (Qwen3.5).
    pub fn encode_cached<C>(
        &self,
        client: &C,
        raw_images: &[Vec<u8>],
        images: &[PreprocessedImage],
    ) -> Result<(Vec<ImageEmbeds<R>>, [u8; 32])>
    where
        C: ModelClient<R>,
    {
        let (entries, media_digest) =
            self.encode_cached_with_deepstack(client, raw_images, images)?;
        let embeds = entries.into_iter().map(|(img, _)| img).collect();
        Ok((embeds, media_digest))
    }

    /// Encode preprocessed images and their DeepStack layer features using the
    /// bounded LRU embedding cache.
    ///
    /// `raw_images[i]` corresponds to `images[i]`. Lookups key on raw image
    /// bytes and active token limits. Returns `(ImageEmbeds, deepstack)` pairs
    /// and one combined SHA-256 media digest. The cache mutex is never held
    /// across the vision-tower forward pass.
    pub fn encode_cached_with_deepstack<C>(
        &self,
        client: &C,
        raw_images: &[Vec<u8>],
        images: &[PreprocessedImage],
    ) -> Result<(Vec<EncodedImageWithDeepstack<R>>, [u8; 32])>
    where
        C: ModelClient<R>,
    {
        if raw_images.len() != images.len() {
            return Err(anyhow!(
                "image count mismatch: {} raw images vs {} preprocessed images",
                raw_images.len(),
                images.len()
            ));
        }
        let min_tokens = self.config.image_min_tokens;
        let max_tokens = self.config.image_max_tokens;
        let mut out = Vec::with_capacity(images.len());
        let mut image_sha256s = Vec::with_capacity(images.len());
        for (index, (raw, image)) in raw_images.iter().zip(images.iter()).enumerate() {
            let (key, cached) = self.lookup_cached_with_deepstack(raw, min_tokens, max_tokens)?;
            image_sha256s.push(key.sha256);
            if let Some(hit) = cached {
                out.push(hit);
                continue;
            }
            out.push(self.encode_one_and_cache(client, index, key, image)?);
        }
        let media_digest = compute_media_digest(min_tokens, max_tokens, &image_sha256s);
        Ok((out, media_digest))
    }

    /// Check that each marker id appears exactly `n_images` times in `ids`:
    /// the server inserts one group per image, so any other count means the
    /// text spelled a marker itself.
    pub fn check_marker_counts(&self, ids: &[u32], n_images: usize) -> Result<(), String> {
        let m = self.markers;
        for (name, id) in MARKER_NAMES
            .iter()
            .zip([m.vision_start, m.image_pad, m.vision_end])
        {
            let count = ids.iter().filter(|&&t| t == id).count();
            if count != n_images {
                return Err(format!(
                    "message text spells {name}: {count} in the prompt, {n_images} image(s) attached"
                ));
            }
        }
        Ok(())
    }
}

/// Compute the combined SHA-256 media digest for `raw_images` under
/// `(min_tokens, max_tokens)` without locking, decoding, or touching the GPU.
pub(crate) fn media_digest_for_raw_with_limits(
    min_tokens: usize,
    max_tokens: usize,
    raw_images: &[Vec<u8>],
) -> [u8; 32] {
    let sha256s: Vec<[u8; 32]> = raw_images
        .iter()
        .map(|raw| {
            let mut sha256 = [0u8; 32];
            sha256.copy_from_slice(Sha256::digest(raw).as_slice());
            sha256
        })
        .collect();
    compute_media_digest(min_tokens, max_tokens, &sha256s)
}

/// The token grid of a preprocessed image.
pub fn grid_of(image: &PreprocessedImage) -> ImageGrid {
    ImageGrid {
        nx: image.nx,
        ny: image.ny,
    }
}

/// The three marker ids from the tokenizer's special-token table.
fn lookup_markers(tokenizer: &AnyTokenizer) -> Result<VisionMarkers> {
    let id = |name: &str| {
        tokenizer
            .special_token_id(name)
            .ok_or_else(|| anyhow!("tokenizer has no special token {name}; mmproj needs it"))
    };
    Ok(VisionMarkers {
        vision_start: id(VISION_START)?,
        vision_end: id(VISION_END)?,
        image_pad: id(IMAGE_PAD)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marker_text_is_the_three_names_in_order() {
        assert_eq!(IMAGE_MARKER_TEXT, MARKER_NAMES.concat());
    }

    #[test]
    fn media_digest_for_raw_matches_vision_embed_key_digest() {
        let images = vec![b"first-image-bytes".to_vec(), b"second-image".to_vec()];
        let min_tokens = 16;
        let max_tokens = 256;
        let expected_sha256s: Vec<[u8; 32]> = images
            .iter()
            .map(|raw| VisionEmbedKey::new(raw, min_tokens, max_tokens).sha256)
            .collect();
        let expected = compute_media_digest(min_tokens, max_tokens, &expected_sha256s);
        let actual = media_digest_for_raw_with_limits(min_tokens, max_tokens, &images);
        assert_eq!(actual, expected);
        assert_ne!(
            actual,
            media_digest_for_raw_with_limits(min_tokens + 1, max_tokens, &images)
        );
    }
}
