//! Audio parts of a chat request: the formats the server reads and the
//! conversion from an `input_audio` payload to f32 samples.

use super::encoding::base64_decode;
use super::multimodal::InputAudio;

/// Supported audio formats per OpenAI API spec.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioFormat {
    Pcm16,
    Wav,
    Mp3,
    Flac,
    Ogg,
}

impl AudioFormat {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "pcm16" => Ok(Self::Pcm16),
            "wav" => Ok(Self::Wav),
            "mp3" => Ok(Self::Mp3),
            "flac" => Ok(Self::Flac),
            "ogg" => Ok(Self::Ogg),
            other => Err(format!(
                "Unsupported audio format '{}'. Supported: pcm16, wav, mp3, flac, ogg",
                other
            )),
        }
    }
}

/// Convert raw PCM16 little-endian bytes to f32 samples normalized to [-1.0, 1.0].
fn pcm16_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| {
            let sample = i16::from_le_bytes(*chunk);
            sample as f32 / 32768.0
        })
        .collect()
}

/// Decode audio from an InputAudio payload into 16 kHz mono f32 samples in
/// [-1.0, 1.0], the input of the audio encoders.
///
/// `pcm16` is raw 16-bit little-endian samples, taken as 16 kHz mono since
/// it names no rate. Every other format is downmixed and resampled from the
/// rate its file declares.
///
/// # Errors
///
/// An unknown format, bad base64, audio that does not decode, or a file
/// format on a build without the `audio` feature.
pub fn decode_audio(input: &InputAudio) -> Result<Vec<f32>, String> {
    let format = AudioFormat::parse(&input.format)?;
    let raw_bytes = base64_decode(&input.data)?;
    if format == AudioFormat::Pcm16 {
        return Ok(pcm16_to_f32(&raw_bytes));
    }
    decode_file(&raw_bytes, &input.format)
}

#[cfg(feature = "audio")]
fn decode_file(bytes: &[u8], format: &str) -> Result<Vec<f32>, String> {
    super::audio_decode::decode_to_whisper_input(bytes, Some(format)).map_err(|e| e.to_string())
}

#[cfg(not(feature = "audio"))]
fn decode_file(_bytes: &[u8], format: &str) -> Result<Vec<f32>, String> {
    Err(format!(
        "this build lacks the `audio` feature, which reads '{format}' files. \
         Rebuild blazr with --features audio"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::encoding::base64_encode;

    #[test]
    fn test_audio_format_parse() {
        assert_eq!(AudioFormat::parse("pcm16").unwrap(), AudioFormat::Pcm16);
        assert_eq!(AudioFormat::parse("wav").unwrap(), AudioFormat::Wav);
        assert_eq!(AudioFormat::parse("mp3").unwrap(), AudioFormat::Mp3);
        assert_eq!(AudioFormat::parse("flac").unwrap(), AudioFormat::Flac);
        assert_eq!(AudioFormat::parse("ogg").unwrap(), AudioFormat::Ogg);
        assert!(AudioFormat::parse("aac").is_err());
        assert!(AudioFormat::parse("").is_err());
    }

    #[test]
    fn test_decode_audio_pcm16() {
        // Two 16-bit LE samples: 0x0100 = 256, 0xFF7F = 32767
        let raw: [u8; 4] = [0x00, 0x01, 0xFF, 0x7F];
        let b64 = base64_encode(&raw);
        let input = InputAudio {
            data: b64,
            format: "pcm16".to_string(),
        };
        let samples = decode_audio(&input).unwrap();
        assert_eq!(samples.len(), 2);
        assert!((samples[0] - 256.0 / 32768.0).abs() < 1e-6);
        assert!((samples[1] - 32767.0 / 32768.0).abs() < 1e-6);
    }

    #[cfg(feature = "audio")]
    #[test]
    fn test_decode_audio_wav() {
        // Minimal valid WAV: 44-byte header + 4 bytes of PCM data (2 samples)
        let mut wav = vec![0u8; 48];
        wav[0..4].copy_from_slice(b"RIFF");
        let file_size: u32 = 40; // total - 8
        wav[4..8].copy_from_slice(&file_size.to_le_bytes());
        wav[8..12].copy_from_slice(b"WAVE");
        wav[12..16].copy_from_slice(b"fmt ");
        wav[16..20].copy_from_slice(&16u32.to_le_bytes()); // fmt chunk size
        wav[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM format
        wav[22..24].copy_from_slice(&1u16.to_le_bytes()); // 1 channel
        wav[24..28].copy_from_slice(&16000u32.to_le_bytes()); // sample rate
        wav[28..32].copy_from_slice(&32000u32.to_le_bytes()); // byte rate
        wav[32..34].copy_from_slice(&2u16.to_le_bytes()); // block align
        wav[34..36].copy_from_slice(&16u16.to_le_bytes()); // bits per sample
        wav[36..40].copy_from_slice(b"data");
        wav[40..44].copy_from_slice(&4u32.to_le_bytes()); // data chunk size
        wav[44..46].copy_from_slice(&256i16.to_le_bytes());
        wav[46..48].copy_from_slice(&(-100i16).to_le_bytes());

        let b64 = base64_encode(&wav);
        let input = InputAudio {
            data: b64,
            format: "wav".to_string(),
        };
        let samples = decode_audio(&input).unwrap();
        assert_eq!(samples.len(), 2);
        assert!((samples[0] - 256.0 / 32768.0).abs() < 1e-6);
        assert!((samples[1] - (-100.0 / 32768.0)).abs() < 1e-6);
    }

    /// One second of a 440 Hz tone at 48 kHz in two channels, the right silent.
    #[cfg(feature = "audio")]
    #[test]
    fn a_wav_at_another_rate_becomes_16_khz_mono() {
        let stereo: Vec<f32> = (0..48_000)
            .flat_map(|i| {
                [
                    (i as f32 * 440.0 / 48_000.0 * std::f32::consts::TAU).sin(),
                    0.0,
                ]
            })
            .collect();
        // The same samples under a stereo header.
        let mut wav = voxr::encode_wav_pcm16(&stereo, 48_000).unwrap();
        wav[22..24].copy_from_slice(&2u16.to_le_bytes());
        wav[28..32].copy_from_slice(&192_000u32.to_le_bytes());
        wav[32..34].copy_from_slice(&4u16.to_le_bytes());
        let input = InputAudio {
            data: base64_encode(&wav),
            format: "wav".to_string(),
        };
        let samples = decode_audio(&input).unwrap();
        assert_eq!(samples.len(), 16_000);
        // Zero crossings upward count the tone's cycles.
        let cycles = samples.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0);
        assert!((438..=441).contains(&cycles.count()));
    }

    #[cfg(not(feature = "audio"))]
    #[test]
    fn a_file_without_the_audio_feature_names_the_feature() {
        let input = InputAudio {
            data: "AAAA".to_string(),
            format: "mp3".to_string(),
        };
        let err = decode_audio(&input).unwrap_err();
        assert!(err.contains("--features audio"), "{err}");
    }

    #[test]
    fn test_decode_audio_invalid_format() {
        let input = InputAudio {
            data: "AAAA".to_string(),
            format: "aac".to_string(),
        };
        let err = decode_audio(&input).unwrap_err();
        assert!(err.contains("Unsupported audio format"));
    }
}
