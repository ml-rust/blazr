use clap::{Parser, Subcommand};

use super::args::{DtypeArgs, LoraArgs, RuntimeArgs, SamplingArgs, VisionArgs};
use super::version::VERSION;

/// Blazr - Blazing-fast inference server for LLMs
#[derive(Parser)]
#[command(name = "blazr")]
#[command(version = VERSION.as_str(), about, long_about = None)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand)]
pub enum Commands {
    /// Run interactive generation with a model
    Run {
        /// Model path [default: default_model]
        model: Option<String>,

        /// Optional initial prompt
        #[arg(long, short)]
        prompt: Option<String>,

        /// Chat template: a built-in name (chatml, llama3, mistral, phi3,
        /// gemma, deepseek, generic) or a Jinja template file. Default: the
        /// model's own template, then the built-in for its model type.
        #[arg(long, value_name = "NAME|FILE")]
        chat_template: Option<String>,

        /// Show debug info (token IDs, timing breakdown)
        #[arg(long, short)]
        verbose: bool,

        #[command(flatten)]
        sampling: SamplingArgs,

        #[command(flatten)]
        runtime: RuntimeArgs,
    },

    /// Start inference server
    #[cfg(feature = "server")]
    Serve {
        /// Model to load at start. Others load on demand. [default: default_model]
        #[arg(long, short)]
        model: Option<String>,

        /// Chat template for every served model: a built-in name (chatml,
        /// llama3, mistral, phi3, gemma, deepseek, generic) or a Jinja
        /// template file. Default: each model's own template, then the
        /// built-in for its model type.
        #[arg(long, value_name = "NAME|FILE")]
        chat_template: Option<String>,

        /// Port to listen on [default: server.port, else 8080]
        #[arg(long)]
        port: Option<u16>,

        /// Host to bind to [default: server.host, else 0.0.0.0]
        #[arg(long)]
        host: Option<String>,

        /// Copies of the start model, one per device: CUDA devices from the
        /// `device` index up, or CPU copies on a CPU build. Requests for it
        /// go to the copy with a warm prefix cache, else the least loaded.
        /// Above 1, needs a start model and tensor parallelism at 1.
        /// [default: inference.data_parallel, else 1]
        #[arg(long, value_name = "N")]
        data_parallel: Option<usize>,

        /// Maximum number of base models kept resident at once. When a request
        /// loads another model beyond this limit, the least-recently-used base
        /// model and its LoRA variants are evicted.
        /// [default: inference.max_loaded, else 1]
        #[arg(long, value_name = "N")]
        max_loaded: Option<usize>,

        /// API key for authentication [default: $BLAZR_API_KEY]
        #[arg(long, value_parser = super::args::parse_api_key)]
        api_key: Option<String>,

        /// File of API keys, one per line. Empty lines and `#` lines are
        /// skipped. A file with no key stops the start.
        #[arg(long)]
        api_key_file: Option<std::path::PathBuf>,

        /// TLS certificate file (PEM format). With a key, enables HTTPS.
        /// [default: server.tls_cert]
        #[arg(long)]
        tls_cert: Option<std::path::PathBuf>,

        /// TLS private key file (PEM format) [default: server.tls_key]
        #[arg(long)]
        tls_key: Option<std::path::PathBuf>,

        /// Register a standalone vision embedder (SigLIP/CLIP) for `/v1/embeddings`
        /// image inputs. Format: `name=/path/to/model_dir` where the directory
        /// contains `config.json` and `model.safetensors`. May be repeated.
        #[arg(long = "vision-model", value_name = "NAME=PATH")]
        vision_models: Vec<String>,

        /// Register a Whisper ASR model for `/v1/audio/transcriptions`.
        /// Format: `name=/path/to/whisper_dir` where the directory contains
        /// `config.json`, `tokenizer.json`, and `model.safetensors`. May be
        /// repeated.
        #[cfg(feature = "audio")]
        #[arg(long = "asr-model", value_name = "NAME=PATH")]
        asr_models: Vec<String>,

        /// Register a TTS model for `/v1/audio/speech`. Format:
        /// `name=/path/to/tts_dir`. Its `config.json` picks the engine: a
        /// VoxCPM2 config (with `dit_config`) loads the voice-cloning engine,
        /// whose voices are the optional recordings under `voices/` (without
        /// them it renders zero-shot); a Kokoro config loads Kokoro. A VoxCPM2
        /// directory's optional `adapters/<one>.safetensors` folds that LoRA
        /// adapter into the bundle at load, apart from --lora: no per-request
        /// switching, so several adapters take several `NAME=DIR` bundles. An
        /// omitted `voice` means zero-shot. May be repeated.
        #[cfg(feature = "audio")]
        #[arg(long = "tts-model", value_name = "NAME=PATH")]
        tts_models: Vec<String>,

        /// Requests one VoxCPM2 batch renders together (rounded down to 1,
        /// 2, 4, or 8). Kokoro is unaffected. Every slot steps on every
        /// iteration, a finished one included, so a wider batch raises
        /// throughput and raises each request's own latency.
        #[cfg(feature = "audio")]
        #[arg(long = "tts-max-batch", value_name = "N", default_value_t = 8)]
        tts_max_batch: usize,

        /// Milliseconds a VoxCPM2 batch waits after its first request
        /// before starting, so late arrivals still join it instead of
        /// opening the next batch. Kokoro is unaffected.
        #[cfg(feature = "audio")]
        #[arg(long = "tts-batch-window-ms", value_name = "MS", default_value_t = 20)]
        tts_batch_window_ms: u64,

        /// Stop keeping a VoxCPM2 engine's batch open across steps.
        ///
        /// By default the batch is persistent, so a request that arrives
        /// mid-generation joins a free slot on the next step instead of
        /// waiting for the running batch to drain. It costs an idle
        /// deployment nothing: the batch steps only the slots actually
        /// seated, and its row allocation opens at one and grows only as far
        /// as concurrency reaches. What a seated row does hold is
        /// --tts-continuous-capacity cache positions for the engine's life.
        /// Pass this where that is worth more than mid-flight admission.
        /// Kokoro is unaffected.
        #[cfg(feature = "audio")]
        #[arg(long = "tts-no-continuous-batching")]
        tts_no_continuous_batching: bool,

        /// Cache positions held per seated batch slot, unless
        /// --tts-no-continuous-batching is passed. Not a per-request limit:
        /// held for two caches (K and V) per layer, for the engine's whole
        /// life, once per row the batch has grown to. Kokoro is unaffected.
        #[cfg(feature = "audio")]
        #[arg(
            long = "tts-continuous-capacity",
            value_name = "N",
            default_value_t = 1024
        )]
        tts_continuous_capacity: usize,

        /// Directory of Kokoro voice files (`.safetensors`, `.pt`, or
        /// `.pth`), searched before the model directory's `voices/`.
        /// [default: $BLAZR_VOICE_DIR]. A bare `voice` id in
        /// `/v1/audio/speech` (e.g. `af_alloy`) is looked up here; a path
        /// is read as given.
        #[arg(long = "voice-dir", value_name = "DIR")]
        voice_dir: Option<std::path::PathBuf>,

        /// Default reasoning split for chat responses: `deepseek` returns the
        /// think block as `reasoning_content` and the answer as `content`,
        /// `none` returns raw output. A request's `reasoning_format` overrides.
        /// [default: server.reasoning_format, else deepseek]
        #[arg(long, value_enum)]
        reasoning_format: Option<crate::config::ReasoningFormat>,

        /// Use compute graph capture for greedy decode
        /// [default: inference.graphs]
        #[arg(long)]
        graphs: bool,

        #[command(flatten)]
        vision: VisionArgs,

        #[command(flatten)]
        dtype: DtypeArgs,

        #[command(flatten)]
        decision: Box<super::DecisionArgs>,

        #[command(flatten)]
        lora: LoraArgs,
    },

    /// List available models
    List {
        /// Show detailed information
        #[arg(long, short)]
        verbose: bool,
    },

    /// Show model information
    Info {
        /// Model name or path
        model: String,
    },

    /// Pull model from HuggingFace Hub
    Pull {
        /// Repository ID (e.g., "TheBloke/Mistral-7B-v0.1-GGUF")
        repo: String,

        /// Specific file to download (e.g., "mistral-7b-v0.1.Q4_K_M.gguf")
        #[arg(long)]
        file: Option<String>,

        /// Output directory [default: $BLAZR_MODEL_DIR, then model_dir, then ./models]
        #[arg(long, short)]
        output: Option<std::path::PathBuf>,
    },

    /// Generate text (non-interactive)
    Generate {
        /// Model path [default: default_model]
        #[arg(long, short)]
        model: Option<String>,

        /// Prompt text
        #[arg(long, short)]
        prompt: String,

        #[command(flatten)]
        sampling: SamplingArgs,

        #[command(flatten)]
        runtime: RuntimeArgs,

        /// Print prompt tokens before generation (like llama-cli --verbose-prompt)
        #[arg(long)]
        verbose_prompt: bool,

        /// Image file to place before the prompt; needs --mmproj. May be repeated.
        #[arg(long = "image", value_name = "PATH")]
        images: Vec<std::path::PathBuf>,
    },

    /// Interactive multi-turn chat with a model
    Chat {
        /// Model path [default: default_model]
        model: Option<String>,

        /// System prompt
        #[arg(long, short)]
        system: Option<String>,

        /// Chat template: a built-in name (chatml, llama3, mistral, phi3,
        /// gemma, deepseek, generic) or a Jinja template file. Default: the
        /// model's own template, then the built-in for its model type.
        #[arg(long, value_name = "NAME|FILE")]
        chat_template: Option<String>,

        /// Maximum tokens per turn [default: generation.max_tokens, else 2048]
        #[arg(long)]
        max_tokens: Option<usize>,

        /// Sampling temperature, 0 = greedy [default: generation.temperature, else 1.0]
        #[arg(long)]
        temperature: Option<f32>,

        /// Top-p nucleus sampling [default: generation.top_p, else 1.0]
        #[arg(long)]
        top_p: Option<f32>,

        /// Initial KV cache size [default: num_ctx, else 2048]
        #[arg(long)]
        num_ctx: Option<usize>,

        /// Show debug info (token IDs, timing breakdown)
        #[arg(long, short)]
        verbose: bool,

        #[command(flatten)]
        vision: VisionArgs,

        #[command(flatten)]
        dtype: DtypeArgs,
    },

    /// Benchmark model performance (tok/s, TTFT, ITL)
    Bench {
        /// Model path [default: default_model]
        model: Option<String>,

        /// Initial KV cache size [default: num_ctx, else 2048]
        #[arg(long)]
        num_ctx: Option<usize>,

        /// Number of tokens to generate per run
        #[arg(long)]
        decode_tokens: Option<usize>,

        /// Number of measurement runs
        #[arg(long)]
        runs: Option<usize>,

        /// Export results to JSON file
        #[arg(long)]
        json: Option<std::path::PathBuf>,

        /// Concurrency levels to sweep (e.g., --concurrency 1 2 4 8)
        #[arg(long, num_args = 1..)]
        concurrency: Option<Vec<usize>>,

        #[command(flatten)]
        dtype: DtypeArgs,
    },

    /// Show running models on a blazr server
    #[cfg(feature = "server")]
    Ps {
        /// Server URL (default: http://localhost:8080)
        #[arg(long, default_value = "http://localhost:8080")]
        server: String,

        /// API key to send [default: the first key of --api-key-file, else
        /// $BLAZR_API_KEY]
        #[arg(long, value_parser = super::args::parse_api_key)]
        api_key: Option<String>,

        /// File of API keys. `ps` sends the first key line. Empty lines and
        /// `#` lines are skipped.
        #[arg(long)]
        api_key_file: Option<std::path::PathBuf>,
    },

    /// Convert model format (delegates to compressr)
    Convert {
        /// Input model path
        input: String,

        /// Output path (default: auto-generated)
        #[arg(long, short)]
        output: Option<String>,

        /// Target format (gguf, awq, gptq, fp8, safetensors)
        #[arg(long, short, default_value = "gguf")]
        format: String,

        /// Quantization method (e.g., q4_k_m, q8_0, q5_k_s)
        #[arg(long, short)]
        quantization: Option<String>,

        /// Debug-level compressr logs (a `RUST_LOG` already set wins)
        #[arg(long, short)]
        verbose: bool,
    },

    /// Join or start a distributed inference swarm
    #[cfg(all(feature = "distributed", feature = "server"))]
    Swarm(super::cluster_args::SwarmArgs),

    /// Run a disaggregated prefill/decode router or worker
    #[cfg(all(feature = "distributed", feature = "server"))]
    Disagg(super::cluster_args::DisaggArgs),

    /// Narration from a script: the voiceover WAV, its script, its phrase
    /// spans, and every phrase heard back with Whisper. Exits 1 when a
    /// problem remains or the run fails, 2 on a bad input, 3 on a model
    /// that blazr does not run.
    #[cfg(feature = "audio")]
    Speak(crate::cli::narration::SpeakArgs),

    /// Word timings for narration from a local Whisper model: one words
    /// file per narration, and the video timeline from a manifest. Exits 1
    /// when the run fails, 2 on a bad input.
    #[cfg(feature = "audio")]
    Transcribe(crate::cli::narration::TranscribeArgs),

    /// The motion-video skill's developer sound review: sharpness, hiss,
    /// tail and true peak of every rendered sound, and a CLAP ranking of the
    /// base variants against their `says` texts (`--no-model` skips it).
    /// Exits 1 when a sound fails a limit or the run fails, 2 with no
    /// directory.
    #[cfg(feature = "audio")]
    SoundReview(crate::cli::narration::SoundReviewArgs),

    /// System One decision model tools (`calibrate` fits answer temperatures)
    #[command(subcommand)]
    Decision(crate::cli::DecisionCommand),

    /// Generate shell completions
    Completions {
        /// Shell to generate completions for
        #[arg(value_enum)]
        shell: clap_complete::Shell,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn serve_parses_max_loaded_flag() {
        let cli = Cli::try_parse_from(["blazr", "serve", "--max-loaded", "3"]).unwrap();
        match cli.command {
            Commands::Serve { max_loaded, .. } => assert_eq!(max_loaded, Some(3)),
            _ => panic!("expected Commands::Serve"),
        }

        let cli = Cli::try_parse_from(["blazr", "serve", "--graphs"]).unwrap();
        match cli.command {
            Commands::Serve { graphs, .. } => assert!(graphs),
            _ => panic!("expected Commands::Serve"),
        }

        let cli = Cli::try_parse_from(["blazr", "serve"]).unwrap();
        match cli.command {
            Commands::Serve {
                max_loaded, graphs, ..
            } => {
                assert_eq!(max_loaded, None);
                assert!(!graphs);
            }
            _ => panic!("expected Commands::Serve"),
        }
    }
}
