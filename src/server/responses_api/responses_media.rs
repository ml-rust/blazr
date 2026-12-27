//! Image parts of a Responses API request: where an `input_image` part's
//! bytes come from, and how the parts render with a marker per image.

use super::responses_types::{InputItem, ResponsesContent, ResponsesContentPart, ResponsesInput};
use crate::model::chat_template::ChatMessage;
use crate::server::chat_vision::{marked_text, ImageSource, MediaPart};

impl ResponsesContent {
    /// The content as the marker helper reads it: `input_text` as text,
    /// `input_image` as an image, `input_audio` dropped. The handler refuses audio first, see [`ResponsesInput::audio_refusal`].
    pub(in crate::server) fn media_parts(&self) -> Vec<MediaPart<'_>> {
        match self {
            ResponsesContent::Text(s) => vec![MediaPart::Text(s.as_str())],
            ResponsesContent::Parts(parts) => parts
                .iter()
                .map(|p| match p {
                    ResponsesContentPart::InputText { text } => MediaPart::Text(text.as_str()),
                    ResponsesContentPart::InputImage { .. } => MediaPart::Image,
                    ResponsesContentPart::InputAudio { .. } => MediaPart::Dropped,
                })
                .collect(),
        }
    }

    /// Where each `input_image` part's bytes come from, in order.
    ///
    /// # Errors
    ///
    /// An `input_image` part carries no `image_url`.
    pub(in crate::server) fn image_sources(&self) -> Result<Vec<ImageSource<'_>>, String> {
        let ResponsesContent::Parts(parts) = self else {
            return Ok(Vec::new());
        };
        let mut sources = Vec::new();
        for (index, part) in parts.iter().enumerate() {
            if let ResponsesContentPart::InputImage { image_url, .. } = part {
                let url = image_url.as_deref().ok_or_else(|| {
                    format!(
                        "input_image part {} has no image_url; send a data URL or an http(s) URL",
                        index + 1
                    )
                })?;
                sources.push(ImageSource::Url(url));
            }
        }
        Ok(sources)
    }
}

impl ResponsesInput {
    /// The 400 message for an `input_audio` part, which this route does not
    /// read. `None` when the input has no audio.
    pub(in crate::server) fn audio_refusal(&self) -> Option<String> {
        let ResponsesInput::Items(items) = self else {
            return None;
        };
        let has_audio = items.iter().any(|item| {
            matches!(item, InputItem::Message { content: ResponsesContent::Parts(parts), .. }
                if parts.iter().any(|p| matches!(p, ResponsesContentPart::InputAudio { .. })))
        });
        has_audio.then(|| {
            "/v1/responses does not read input_audio parts. Send the audio to \
             /v1/chat/completions as an input_audio part"
                .to_string()
        })
    }

    /// Where every `input_image` part's bytes come from, across the items in
    /// order.
    ///
    /// # Errors
    ///
    /// An `input_image` part carries no `image_url`.
    pub(in crate::server) fn image_sources(&self) -> Result<Vec<ImageSource<'_>>, String> {
        let ResponsesInput::Items(items) = self else {
            return Ok(Vec::new());
        };
        let mut sources = Vec::new();
        for item in items {
            if let InputItem::Message { content, .. } = item {
                sources.extend(content.image_sources()?);
            }
        }
        Ok(sources)
    }

    /// The input as chat messages, with `image_marker` written in at each
    /// image part. `developer` reads as `system`. A reasoning item joins the
    /// assistant message after it, and is dropped when none follows.
    pub(in crate::server) fn chat_messages(&self, image_marker: Option<&str>) -> Vec<ChatMessage> {
        let items = match self {
            ResponsesInput::Text(text) => return vec![ChatMessage::new("user", text.clone())],
            ResponsesInput::Items(items) => items,
        };
        let mut msgs = Vec::with_capacity(items.len());
        let mut reasoning: Option<String> = None;
        for item in items {
            match item {
                InputItem::Reasoning { summary, .. } => {
                    let text: Vec<&str> = summary.iter().map(|s| s.text.as_str()).collect();
                    reasoning = Some(text.join("\n")).filter(|t| !t.is_empty());
                }
                InputItem::Message { role, content } => {
                    let role = match role.as_str() {
                        "developer" => "system",
                        other => other,
                    };
                    let text = marked_text(&content.media_parts(), image_marker);
                    let mut msg = ChatMessage::new(role, text);
                    msg.reasoning_content = reasoning.take().filter(|_| role == "assistant");
                    msgs.push(msg);
                }
            }
        }
        msgs
    }
}

#[cfg(test)]
mod tests {
    use super::super::responses_types::ResponsesRequest;
    use super::*;

    /// The output items of one response come back as the next one's input.
    #[test]
    fn a_response_can_be_sent_back_as_input() {
        use super::super::responses_types::output_items;
        use crate::config::ReasoningFormat;
        let text = "<think>two plus two</think>4".to_string();
        let output =
            serde_json::to_value(output_items("", text, ReasoningFormat::Deepseek)).unwrap();
        let mut input = vec![serde_json::json!({"role": "user", "content": "2+2?"})];
        input.extend(output.as_array().unwrap().iter().cloned());
        input.push(serde_json::json!({"role": "user", "content": "and 3+3?"}));
        let req: ResponsesRequest =
            serde_json::from_value(serde_json::json!({"model": "test", "input": input})).unwrap();
        let msgs = req.input.chat_messages(None);
        let got: Vec<(&str, &str, Option<&str>)> = msgs
            .iter()
            .map(|m| (&*m.role, &*m.content, m.reasoning_content.as_deref()))
            .collect();
        assert_eq!(
            got,
            [
                ("user", "2+2?", None),
                ("assistant", "4", Some("two plus two")),
                ("user", "and 3+3?", None),
            ]
        );
        assert_eq!(req.input.image_sources().map(|s| s.len()), Ok(0));
    }

    /// `input_image` parses in both URL forms, and the data URL keeps its
    /// full string so the decoder sees the media type.
    #[test]
    fn test_responses_input_image_url_forms() {
        let json = r#"{
            "model": "test",
            "input": [
                {"role": "user", "content": [
                    {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="},
                    {"type": "input_image", "image_url": "https://example.com/img.png", "detail": "high"}
                ]}
            ]
        }"#;
        let req: ResponsesRequest = serde_json::from_str(json).unwrap();
        let sources = req.input.image_sources().expect("both parts carry a url");
        assert_eq!(sources.len(), 2);
        let urls: Vec<&str> = sources
            .iter()
            .map(|s| match s {
                ImageSource::Url(url) => *url,
                ImageSource::Base64 { .. } => panic!("expected url sources"),
            })
            .collect();
        assert_eq!(urls[0], "data:image/png;base64,iVBORw0KGgo=");
        assert_eq!(urls[1], "https://example.com/img.png");
    }

    /// A mixed item keeps the text and marks the image at its own position.
    #[test]
    fn test_responses_input_mixed_text_and_image() {
        let json = r#"{
            "model": "test",
            "input": [
                {"role": "user", "content": [
                    {"type": "input_text", "text": "What is this?"},
                    {"type": "input_image", "image_url": "https://example.com/a.png"},
                    {"type": "input_text", "text": "Be brief."}
                ]}
            ]
        }"#;
        let req: ResponsesRequest = serde_json::from_str(json).unwrap();
        assert_eq!(
            req.input.chat_messages(None)[0].content,
            "[image]\nWhat is this?\nBe brief."
        );
        assert_eq!(
            req.input.chat_messages(Some("<marker>"))[0].content,
            "What is this?\n<marker>\nBe brief."
        );
        assert_eq!(req.input.image_sources().map(|s| s.len()), Ok(1));
    }

    #[test]
    fn test_responses_input_image_without_url_is_named() {
        let json = r#"{
            "model": "test",
            "input": [
                {"role": "user", "content": [{"type": "input_image"}]}
            ]
        }"#;
        let req: ResponsesRequest = serde_json::from_str(json).unwrap();
        let err = req.input.image_sources().expect_err("no image_url");
        assert!(err.contains("input_image part 1"), "{err}");
    }

    /// An audio part is refused by name, never dropped.
    #[test]
    fn an_audio_part_is_refused() {
        let json = r#"{
            "model": "test",
            "input": [
                {"role": "user", "content": [
                    {"type": "input_text", "text": "What is said?"},
                    {"type": "input_audio", "data": "AAAA"}
                ]}
            ]
        }"#;
        let req: ResponsesRequest = serde_json::from_str(json).unwrap();
        let err = req.input.audio_refusal().expect("audio is refused");
        assert!(err.contains("input_audio"), "{err}");
        let text: ResponsesRequest =
            serde_json::from_str(r#"{"model": "test", "input": "Hello"}"#).unwrap();
        assert_eq!(text.input.audio_refusal(), None);
    }

    /// A plain string input names no images at all.
    #[test]
    fn test_responses_text_input_has_no_image_sources() {
        let json = r#"{"model": "test", "input": "Hello"}"#;
        let req: ResponsesRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.input.image_sources().map(|s| s.len()), Ok(0));
    }
}
