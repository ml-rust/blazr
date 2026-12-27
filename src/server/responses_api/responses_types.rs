//! Request and response types for the Responses API.

use serde::{Deserialize, Serialize};

use boostr::inference::grammar::json_schema::unwrap_response_format;

use crate::config::{Constraint, ReasoningFormat};
use crate::engine::FinishReason;
use crate::server::multimodal::InputAudio;
use crate::server::reasoning::split_reasoning_for_format;

/// OpenAI Responses API request
#[derive(Deserialize)]
pub struct ResponsesRequest {
    /// Model name
    pub model: String,
    /// Input: string prompt or array of input items
    pub input: ResponsesInput,
    /// Max output tokens. Unset takes the live `generation.max_tokens`.
    #[serde(default)]
    pub max_output_tokens: Option<usize>,
    /// Send the reply as server-sent events.
    #[serde(default)]
    pub stream: Option<bool>,
    /// Temperature
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Top-p
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Whether to include reasoning/thinking in output
    #[serde(default)]
    #[allow(dead_code)]
    pub reasoning: Option<ReasoningConfig>,
    /// Instructions (system prompt)
    #[serde(default)]
    pub instructions: Option<String>,
    /// Text response format: `text.format` constrains the output.
    #[serde(default)]
    pub text: Option<TextFormat>,
    /// Stop sequences
    #[serde(default)]
    pub stop: Option<Vec<String>>,
    /// Metadata
    #[serde(default)]
    #[allow(dead_code)]
    pub metadata: Option<serde_json::Value>,
    /// The registered LoRA adapter of `model` to run on: the request runs
    /// on the variant `<model>:<lora_adapter>`. See `ChatRequest`.
    #[serde(default)]
    pub lora_adapter: Option<String>,
}

/// Input can be a string or array of input items
#[derive(Deserialize)]
#[serde(untagged)]
pub enum ResponsesInput {
    Text(String),
    Items(Vec<InputItem>),
}

/// An input item. The output items of an earlier response are valid ones.
#[derive(Deserialize)]
#[serde(untagged)]
pub enum InputItem {
    Message {
        /// Role: "user", "assistant", "system", "developer"
        role: String,
        /// Content: string or array of content parts
        content: ResponsesContent,
    },
    /// The reasoning before an assistant message.
    Reasoning {
        #[allow(dead_code)]
        r#type: ReasoningTag,
        #[serde(default)]
        summary: Vec<InputSummary>,
    },
}

/// The `type` of a reasoning item.
#[derive(Deserialize)]
pub enum ReasoningTag {
    #[serde(rename = "reasoning")]
    Reasoning,
}

/// One part of a reasoning item's summary.
#[derive(Deserialize)]
pub struct InputSummary {
    pub text: String,
}

/// Content: string or array of content parts
#[derive(Deserialize)]
#[serde(untagged)]
pub enum ResponsesContent {
    Text(String),
    Parts(Vec<ResponsesContentPart>),
}

/// Content part types
#[derive(Deserialize)]
#[serde(tag = "type")]
#[allow(clippy::enum_variant_names)]
pub enum ResponsesContentPart {
    /// Text. An earlier response's own text is `output_text`.
    #[serde(rename = "input_text", alias = "output_text")]
    InputText { text: String },
    #[serde(rename = "input_image")]
    InputImage {
        /// A data URL (`data:image/png;base64,...`) or an `http(s)` URL.
        #[serde(default)]
        image_url: Option<String>,
        /// Requested detail level: "auto", "low", "high".
        #[serde(default)]
        #[allow(dead_code)]
        detail: Option<String>,
    },
    #[serde(rename = "input_audio")]
    InputAudio { input_audio: InputAudio },
}

/// Reasoning configuration
#[derive(Deserialize)]
pub struct ReasoningConfig {
    /// Effort level: "low", "medium", "high"
    #[serde(default = "default_effort")]
    #[allow(dead_code)]
    pub effort: String,
}

fn default_effort() -> String {
    "medium".to_string()
}

/// Text format configuration
#[derive(Deserialize)]
pub struct TextFormat {
    /// "text" or "json_object" or "json_schema"
    #[serde(default = "default_text_format")]
    pub format: TextFormatType,
}

#[derive(Deserialize)]
#[serde(tag = "type")]
pub enum TextFormatType {
    #[serde(rename = "text")]
    Text,
    #[serde(rename = "json_object")]
    JsonObject,
    #[serde(rename = "json_schema")]
    JsonSchema { schema: Option<serde_json::Value> },
}

impl ResponsesRequest {
    /// The constraint `text.format` asks for.
    ///
    /// An error string is a request error: the handler answers 400 with it.
    pub fn constraint(&self) -> Result<Option<Constraint>, String> {
        match self.text.as_ref().map(|text| &text.format) {
            None | Some(TextFormatType::Text) => Ok(None),
            Some(TextFormatType::JsonObject) => Ok(Some(Constraint::JsonObject)),
            Some(TextFormatType::JsonSchema {
                schema: Some(schema),
            }) => Ok(Some(Constraint::JsonSchema(
                unwrap_response_format(schema).clone(),
            ))),
            Some(TextFormatType::JsonSchema { schema: None }) => {
                Err("text.format type json_schema has no schema member. Add the schema".to_string())
            }
        }
    }
}

fn default_text_format() -> TextFormatType {
    TextFormatType::Text
}

/// OpenAI Responses API response
#[derive(Serialize)]
pub struct ResponsesResponse {
    pub id: String,
    pub object: &'static str,
    pub created_at: i64,
    pub model: String,
    pub output: Vec<OutputItem>,
    /// Null until the reply is finished.
    pub usage: Option<ResponsesUsage>,
    pub status: Outcome,
    /// Why the status is `incomplete`.
    pub incomplete_details: Option<IncompleteDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<serde_json::Value>,
}

impl ResponsesResponse {
    /// A response of `model` that has no output yet.
    pub(super) fn new(model: String) -> Self {
        Self {
            id: format!("resp_{}", uuid::Uuid::new_v4()),
            object: "response",
            created_at: chrono::Utc::now().timestamp(),
            model,
            output: Vec::new(),
            usage: None,
            status: Outcome::InProgress,
            incomplete_details: None,
            error: None,
        }
    }

    pub(super) fn set_outcome(&mut self, outcome: Outcome) {
        self.status = outcome;
        self.incomplete_details = (outcome == Outcome::Incomplete).then_some(IncompleteDetails {
            reason: "max_output_tokens",
        });
    }
}

/// How far a response or an output item got: its `status`.
#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    InProgress,
    Completed,
    /// The token limit cut the reply.
    Incomplete,
    Failed,
}

impl From<FinishReason> for Outcome {
    fn from(reason: FinishReason) -> Self {
        match reason {
            FinishReason::Length => Outcome::Incomplete,
            FinishReason::Eos | FinishReason::Stop => Outcome::Completed,
        }
    }
}

#[derive(Serialize)]
pub struct IncompleteDetails {
    pub reason: &'static str,
}

#[derive(Serialize)]
#[serde(tag = "type")]
pub enum OutputItem {
    /// The model's reasoning, emitted before its message.
    #[serde(rename = "reasoning")]
    Reasoning {
        id: String,
        summary: Vec<ReasoningSummary>,
        status: Outcome,
    },
    #[serde(rename = "message")]
    Message {
        id: String,
        role: &'static str,
        content: Vec<OutputContent>,
        status: Outcome,
    },
}

impl OutputItem {
    /// A finished reasoning item with `text`, or one just opened with `None`.
    pub(super) fn reasoning(text: Option<String>) -> Self {
        OutputItem::Reasoning {
            id: format!("rs_{}", uuid::Uuid::new_v4()),
            status: match text {
                Some(_) => Outcome::Completed,
                None => Outcome::InProgress,
            },
            summary: Vec::from_iter(text.map(|text| ReasoningSummary {
                r#type: "summary_text",
                text,
            })),
        }
    }

    /// The message of a reply. `None` is a message without content yet.
    pub(super) fn message(text: Option<String>, status: Outcome) -> Self {
        OutputItem::Message {
            id: format!("msg_{}", uuid::Uuid::new_v4()),
            role: "assistant",
            content: Vec::from_iter(text.map(|text| OutputContent {
                r#type: "output_text",
                text,
                annotations: [],
            })),
            status,
        }
    }

    pub(super) fn id(&self) -> &str {
        match self {
            OutputItem::Reasoning { id, .. } | OutputItem::Message { id, .. } => id,
        }
    }

    pub(super) fn with_id(mut self, new: String) -> Self {
        match &mut self {
            OutputItem::Reasoning { id, .. } | OutputItem::Message { id, .. } => *id = new,
        }
        self
    }
}

#[derive(Serialize)]
pub struct ReasoningSummary {
    pub r#type: &'static str,
    pub text: String,
}

#[derive(Serialize)]
pub struct OutputContent {
    pub r#type: &'static str,
    pub text: String,
    /// Always empty. OpenAI clients expect the field.
    pub annotations: [(); 0],
}

/// Output items for one generation: a reasoning item when the model
/// produced one, then the message, which ends with `outcome`.
pub(in crate::server) fn output_items(
    prompt: &str,
    text: String,
    format: ReasoningFormat,
    outcome: Outcome,
) -> Vec<OutputItem> {
    let (reasoning, content) = split_reasoning_for_format(format, prompt, text);
    let mut items = Vec::with_capacity(2);
    if let Some(reasoning) = reasoning {
        items.push(OutputItem::reasoning(Some(reasoning)));
    }
    items.push(OutputItem::message(Some(content), outcome));
    items
}

#[derive(Serialize)]
pub struct ResponsesUsage {
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub total_tokens: usize,
}

impl ResponsesUsage {
    pub(super) fn new(input_tokens: usize, output_tokens: usize) -> Self {
        Self {
            input_tokens,
            output_tokens,
            total_tokens: input_tokens + output_tokens,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The role and text of each chat message `req` holds.
    fn chat(req: &ResponsesRequest) -> Vec<(String, String)> {
        let msgs = req.input.chat_messages(None);
        msgs.into_iter().map(|m| (m.role, m.content)).collect()
    }

    fn pair(role: &str, text: &str) -> (String, String) {
        (role.to_string(), text.to_string())
    }

    #[test]
    fn test_responses_input_text() {
        let json = r#"{"model": "test", "input": "Hello"}"#;
        let req: ResponsesRequest = serde_json::from_str(json).unwrap();
        match req.input {
            ResponsesInput::Text(t) => assert_eq!(t, "Hello"),
            _ => panic!("expected text input"),
        }
    }

    #[test]
    fn test_responses_input_items() {
        let json = r#"{
            "model": "test",
            "input": [
                {"role": "user", "content": "Hello"}
            ]
        }"#;
        let req: ResponsesRequest = serde_json::from_str(json).unwrap();
        assert_eq!(chat(&req), [pair("user", "Hello")]);
    }

    #[test]
    fn test_responses_input_content_parts() {
        let json = r#"{
            "model": "test",
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "Hello"}, {"type": "input_text", "text": "World"}]}
            ]
        }"#;
        let req: ResponsesRequest = serde_json::from_str(json).unwrap();
        assert_eq!(chat(&req), [pair("user", "Hello\nWorld")]);
    }

    #[test]
    fn test_responses_with_instructions() {
        let json = r#"{
            "model": "test",
            "input": "Hi",
            "instructions": "You are helpful",
            "max_output_tokens": 100
        }"#;
        let req: ResponsesRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.instructions.unwrap(), "You are helpful");
        assert_eq!(req.max_output_tokens, Some(100));
    }

    #[test]
    fn test_responses_response_serialization() {
        let mut resp = ResponsesResponse::new("test".to_string());
        let text = Some("Hello!".to_string());
        resp.output = vec![OutputItem::message(text, Outcome::Completed)];
        resp.usage = Some(ResponsesUsage::new(10, 5));
        resp.set_outcome(Outcome::Completed);
        let json = serde_json::to_value(&resp).unwrap();
        assert_eq!(json["object"], "response");
        assert_eq!(json["output"][0]["type"], "message");
        assert_eq!(json["output"][0]["content"][0]["type"], "output_text");
        assert_eq!(json["usage"]["total_tokens"], 15);
        assert_eq!(json["status"], "completed");
    }

    #[test]
    fn test_output_items_split_reasoning() {
        let prompt = "<|im_start|>assistant\n<think>\n";
        let items = output_items(
            prompt,
            "why\n</think>\n\nbecause".to_string(),
            ReasoningFormat::Deepseek,
            Outcome::Completed,
        );
        let json = serde_json::to_value(&items).unwrap();
        assert_eq!(json[0]["type"], "reasoning");
        assert_eq!(json[0]["summary"][0]["text"], "why\n");
        assert_eq!(json[1]["type"], "message");
        assert_eq!(json[1]["content"][0]["text"], "because");

        let raw = output_items(
            prompt,
            "why\n</think>\n\nbecause".to_string(),
            ReasoningFormat::None,
            Outcome::Completed,
        );
        let json = serde_json::to_value(&raw).unwrap();
        assert_eq!(json.as_array().map(Vec::len), Some(1));
        assert_eq!(json[0]["content"][0]["text"], "why\n</think>\n\nbecause");
    }

    #[test]
    fn test_developer_role_mapping() {
        let json = r#"{
            "model": "test",
            "input": [
                {"role": "developer", "content": "System instructions"},
                {"role": "user", "content": "Hi"}
            ]
        }"#;
        let req: ResponsesRequest = serde_json::from_str(json).unwrap();
        assert_eq!(
            chat(&req),
            [pair("system", "System instructions"), pair("user", "Hi")]
        );
    }

    fn with_text(text: &str) -> ResponsesRequest {
        let json = format!(r#"{{"model": "test", "input": "Hi", "text": {text}}}"#);
        serde_json::from_str(&json).unwrap()
    }

    #[test]
    fn text_format_maps_to_a_constraint() {
        let plain: ResponsesRequest =
            serde_json::from_str(r#"{"model": "test", "input": "Hi"}"#).unwrap();
        assert_eq!(plain.constraint(), Ok(None));
        let object = with_text(r#"{"format": {"type": "json_object"}}"#);
        assert_eq!(object.constraint(), Ok(Some(Constraint::JsonObject)));
        let schema = with_text(
            r#"{"format": {"type": "json_schema", "name": "n", "strict": true,
                "schema": {"type": "integer"}}}"#,
        );
        assert_eq!(
            schema.constraint(),
            Ok(Some(Constraint::JsonSchema(
                serde_json::json!({"type": "integer"})
            )))
        );
        let missing = with_text(r#"{"format": {"type": "json_schema"}}"#);
        assert!(missing.constraint().is_err());
    }
}
