//! Checkpoint formats: GGUF (config, rope, template, header info) and SafeTensors.

pub(crate) mod gguf;
pub(super) mod gguf_config;
pub(super) mod gguf_info;
pub(super) mod gguf_rope;
pub(super) mod gguf_template;
mod layer_scope;
pub(super) mod model_meta;
pub(super) mod reranker;
pub(super) mod safetensors;

pub use gguf::{
    load_gguf, load_gguf_bytes_with_tokenizer_as, load_gguf_layers, load_gguf_with_tokenizer,
    load_gguf_with_tokenizer_as, GgufBytesModel,
};
pub use gguf_info::{get_gguf_info, GgufInfo};
pub use gguf_template::{chat_template_from_metadata, gguf_chat_template};
pub use model_meta::load_model_meta;
pub use reranker::{has_classifier_head, load_reranker_from_gguf};
pub use safetensors::{
    load_safetensors, load_safetensors_bytes, load_safetensors_layers, load_safetensors_with_mtp,
    load_safetensors_with_offloading, load_safetensors_with_report, model_config_inference,
    model_torch_dtype, OffloadingInfo, OffloadingOptions, SafeTensorsBytes, TensorLoadReport,
};
