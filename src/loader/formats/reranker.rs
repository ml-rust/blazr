//! Cross-encoder reranker detection and loading from GGUF.

use std::path::Path;

use anyhow::{anyhow, Context, Result};
use boostr::format::Gguf;
use boostr::model::RerankerPipeline;
use boostr::{DType, DequantOps, Runtime, TypeConversionOps};

/// GGUF tensor names that indicate a cross-encoder classification head.
///
/// Mirrors the candidate weight names consumed by `boostr`'s `ClassifierHead`.
const CLASSIFIER_HEAD_TENSORS: &[&str] = &[
    "cls_out.weight",
    "cls.output.weight",
    "classifier.out_proj.weight",
    "classifier.weight",
    "cls.weight",
];

/// Return `true` when `gguf` declares any cross-encoder classifier head tensor.
pub fn has_classifier_head(gguf: &Gguf) -> bool {
    gguf.tensor_names()
        .any(|name| CLASSIFIER_HEAD_TENSORS.contains(&name))
}

/// Load a [`RerankerPipeline`] from a GGUF file if it contains a classifier head.
///
/// Returns `Ok(None)` when the GGUF has no classifier head (so callers can fall
/// back to bi-encoder cosine reranking).
pub fn load_reranker_from_gguf<R, P>(
    path: P,
    device: R::Device,
) -> Result<Option<RerankerPipeline<R>>>
where
    R: Runtime<DType = DType>,
    R::Client: Clone + TypeConversionOps<R> + DequantOps<R>,
    P: AsRef<Path>,
{
    let path = path.as_ref();
    let mut gguf =
        Gguf::open(path).map_err(|e| anyhow!("failed to open GGUF {}: {e}", path.display()))?;
    if !has_classifier_head(&gguf) {
        return Ok(None);
    }
    let pipeline = RerankerPipeline::<R>::from_gguf(&mut gguf, device)
        .map_err(|e| anyhow!("failed to load reranker from {}: {e}", path.display()))
        .context("reranker GGUF load")?;
    Ok(Some(pipeline))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_gguf(tensors: &[(&str, &[usize])]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        let mut offset = 0u64;
        let mut data = Vec::new();
        for (name, dims) in tensors {
            buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            buf.extend_from_slice(name.as_bytes());
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims.iter().rev() {
                buf.extend_from_slice(&(d as u64).to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&offset.to_le_bytes());
            let elem_count: usize = dims.iter().product();
            let byte_len = elem_count * 4;
            data.resize(data.len() + byte_len, 0);
            let pad = (32 - (data.len() % 32)) % 32;
            data.resize(data.len() + pad, 0);
            offset = data.len() as u64;
        }
        let header_pad = (32 - (buf.len() % 32)) % 32;
        buf.resize(buf.len() + header_pad, 0);
        buf.extend_from_slice(&data);
        buf
    }

    #[test]
    fn detects_cls_out_head() {
        let buf = synthetic_gguf(&[("token_embd.weight", &[2, 2]), ("cls_out.weight", &[1, 2])]);
        let gguf = Gguf::from_bytes(buf).unwrap();
        assert!(has_classifier_head(&gguf));
    }

    #[test]
    fn detects_single_linear_cls_head() {
        let buf = synthetic_gguf(&[("cls.weight", &[1, 2])]);
        let gguf = Gguf::from_bytes(buf).unwrap();
        assert!(has_classifier_head(&gguf));
    }

    #[test]
    fn detects_classifier_out_proj_head() {
        let buf = synthetic_gguf(&[("classifier.out_proj.weight", &[1, 2])]);
        let gguf = Gguf::from_bytes(buf).unwrap();
        assert!(has_classifier_head(&gguf));
    }

    #[test]
    fn detects_classifier_weight_head() {
        let buf = synthetic_gguf(&[("classifier.weight", &[1, 2])]);
        let gguf = Gguf::from_bytes(buf).unwrap();
        assert!(has_classifier_head(&gguf));
    }

    #[test]
    fn returns_false_without_head() {
        let buf = synthetic_gguf(&[("token_embd.weight", &[2, 2])]);
        let gguf = Gguf::from_bytes(buf).unwrap();
        assert!(!has_classifier_head(&gguf));
    }
}
