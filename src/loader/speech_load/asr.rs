//! Runtime-agnostic ASR bundle dispatch (Whisper or Moonshine v2 Streaming).

use std::path::Path;

use anyhow::{anyhow, Context, Result};
use boostr::{DType, DequantOps, Runtime, ShapeOps, TypeConversionOps};
use voxr::{MoonshineBundle, WhisperBundle};

use super::whisper_loader::load_whisper_from_dir;

/// Loaded standalone ASR model bundle.
pub enum AsrBundle<R: Runtime<DType = DType>> {
    Whisper(Box<WhisperBundle<R>>),
    Moonshine(Box<MoonshineBundle<R>>),
}

/// Return `true` when `dir/config.json` declares `model_type == "moonshine_streaming"`.
pub fn is_moonshine_dir(dir: &Path) -> bool {
    let config_path = dir.join("config.json");
    let Ok(bytes) = std::fs::read(config_path) else {
        return false;
    };
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return false;
    };
    value
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|t| t == "moonshine_streaming")
}

/// Load a standalone ASR bundle from `dir`, dispatching on `config.json`.
///
/// Directories with `"model_type": "moonshine_streaming"` load as
/// [`AsrBundle::Moonshine`]; all others load as [`AsrBundle::Whisper`].
pub fn load_asr_from_dir<R, P>(dir: P, device: &R::Device) -> Result<AsrBundle<R>>
where
    R: Runtime<DType = DType>,
    R::Client: TypeConversionOps<R> + ShapeOps<R> + DequantOps<R>,
    P: AsRef<Path>,
{
    let dir = dir.as_ref();
    if is_moonshine_dir(dir) {
        let bundle = MoonshineBundle::<R>::from_dir(dir, device.clone())
            .map_err(|e| anyhow!("loading moonshine model from {}: {e}", dir.display()))
            .context("moonshine bundle load")?;
        Ok(AsrBundle::Moonshine(Box::new(bundle)))
    } else {
        let bundle = load_whisper_from_dir::<R, _>(dir, device)?;
        Ok(AsrBundle::Whisper(Box::new(bundle)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_moonshine_streaming_config() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "moonshine_streaming", "hidden_size": 288}"#,
        )
        .unwrap();
        assert!(is_moonshine_dir(dir.path()));
    }

    #[test]
    fn rejects_whisper_config() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "whisper"}"#,
        )
        .unwrap();
        assert!(!is_moonshine_dir(dir.path()));
    }

    #[test]
    fn rejects_missing_or_invalid_config() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!is_moonshine_dir(dir.path()));
        std::fs::write(dir.path().join("config.json"), b"not json").unwrap();
        assert!(!is_moonshine_dir(dir.path()));
    }
}
