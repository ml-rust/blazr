//! Server-sent events for the Responses route.
//!
//! The stream opens with `response.created` and `response.in_progress`. Each
//! output item then runs from `response.output_item.added` to
//! `response.output_item.done`: a reasoning item when the model produced one,
//! then the message. The last event carries the whole response:
//! `response.completed`, `response.incomplete`, or `response.failed`.

use std::convert::Infallible;

use axum::response::sse::{Event, Sse};
use futures::stream::Stream;
use futures::StreamExt;
use serde_json::{json, Value};

use super::responses_types::{Outcome, OutputItem, ResponsesResponse, ResponsesUsage};
use crate::server::reasoning::ReasoningParser;
use crate::server::streaming::{StreamToken, TokenStream};

/// The two kinds of output item, with the names their events use.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Reasoning,
    Message,
}

impl Kind {
    fn part_added(self) -> &'static str {
        match self {
            Kind::Reasoning => "response.reasoning_summary_part.added",
            Kind::Message => "response.content_part.added",
        }
    }

    fn part_done(self) -> &'static str {
        match self {
            Kind::Reasoning => "response.reasoning_summary_part.done",
            Kind::Message => "response.content_part.done",
        }
    }

    fn text_delta(self) -> &'static str {
        match self {
            Kind::Reasoning => "response.reasoning_summary_text.delta",
            Kind::Message => "response.output_text.delta",
        }
    }

    fn text_done(self) -> &'static str {
        match self {
            Kind::Reasoning => "response.reasoning_summary_text.done",
            Kind::Message => "response.output_text.done",
        }
    }

    /// The field that counts an item's parts.
    fn part_index(self) -> &'static str {
        match self {
            Kind::Reasoning => "summary_index",
            Kind::Message => "content_index",
        }
    }

    fn part(self, text: &str) -> Value {
        match self {
            Kind::Reasoning => json!({"type": "summary_text", "text": text}),
            Kind::Message => json!({"type": "output_text", "text": text, "annotations": []}),
        }
    }
}

/// The output item that receives text.
struct OpenItem {
    kind: Kind,
    id: String,
    text: String,
}

/// Turns generated tokens into Responses events.
struct EventBuilder {
    /// The response so far: its `output` holds the finished items.
    response: ResponsesResponse,
    reasoning: Option<ReasoningParser>,
    open: Option<OpenItem>,
    has_message: bool,
    /// Every event so far. An event's place is its `sequence_number`.
    sequence: usize,
    events: Vec<(&'static str, Value)>,
}

impl EventBuilder {
    fn new(response: ResponsesResponse, reasoning: Option<ReasoningParser>) -> Self {
        Self {
            response,
            reasoning,
            open: None,
            has_message: false,
            sequence: 0,
            events: Vec::new(),
        }
    }

    /// The events since the last call.
    fn take(&mut self) -> Vec<(&'static str, Value)> {
        std::mem::take(&mut self.events)
    }

    fn push(&mut self, name: &'static str, mut payload: Value) {
        payload["type"] = json!(name);
        payload["sequence_number"] = json!(self.sequence);
        self.sequence += 1;
        self.events.push((name, payload));
    }

    /// Push `name` with the whole response as it stands.
    fn push_response(&mut self, name: &'static str) {
        let payload = json!({ "response": self.response });
        self.push(name, payload);
    }

    /// Push `name` for the one part of the item `id`, with `field` set to `value`.
    fn push_part(&mut self, name: &'static str, kind: Kind, id: &str, field: &str, value: Value) {
        let mut payload = json!({
            "item_id": id,
            "output_index": self.response.output.len(),
        });
        payload[kind.part_index()] = json!(0);
        payload[field] = value;
        self.push(name, payload);
    }

    fn start(&mut self) {
        self.push_response("response.created");
        self.push_response("response.in_progress");
    }

    /// The events one generated token produces.
    fn feed(&mut self, token: &StreamToken) {
        let (reasoning, text) = match self.reasoning.as_mut() {
            Some(parser) => {
                let (mut reasoning, mut text) = parser.feed(&token.text);
                if token.finish_reason.is_some() {
                    let (last_reasoning, last_text) = parser.finish();
                    reasoning.push_str(&last_reasoning);
                    text.push_str(&last_text);
                }
                (reasoning, text)
            }
            None => (String::new(), token.text.clone()),
        };
        self.append(Kind::Reasoning, &reasoning);
        self.append(Kind::Message, &text);
    }

    /// Add `text` to the open item of `kind`, and open one if there is none.
    fn append(&mut self, kind: Kind, text: &str) {
        if text.is_empty() {
            return;
        }
        if self.open.as_ref().is_none_or(|item| item.kind != kind) {
            self.close(Outcome::Completed);
            self.open(kind);
        }
        let Some(item) = self.open.as_mut() else {
            return;
        };
        item.text.push_str(text);
        let id = item.id.clone();
        self.push_part(kind.text_delta(), kind, &id, "delta", json!(text));
    }

    fn open(&mut self, kind: Kind) {
        let item = match kind {
            Kind::Reasoning => OutputItem::reasoning(None),
            Kind::Message => OutputItem::message(None, Outcome::InProgress),
        };
        self.has_message |= kind == Kind::Message;
        let id = item.id().to_string();
        let payload = json!({"output_index": self.response.output.len(), "item": item});
        self.push("response.output_item.added", payload);
        self.push_part(kind.part_added(), kind, &id, "part", kind.part(""));
        self.open = Some(OpenItem {
            kind,
            id,
            text: String::new(),
        });
    }

    /// Finish the open item. A message ends with `outcome`.
    fn close(&mut self, outcome: Outcome) {
        let Some(OpenItem { kind, id, text }) = self.open.take() else {
            return;
        };
        self.push_part(kind.text_done(), kind, &id, "text", json!(text));
        self.push_part(kind.part_done(), kind, &id, "part", kind.part(&text));
        let item = match kind {
            Kind::Reasoning => OutputItem::reasoning(Some(text)),
            Kind::Message => OutputItem::message(Some(text), outcome),
        }
        .with_id(id);
        let payload = json!({"output_index": self.response.output.len(), "item": item});
        self.push("response.output_item.done", payload);
        self.response.output.push(item);
    }

    /// The closing events after the final item `last`.
    fn finish(&mut self, last: &StreamToken) {
        let outcome = last.finish_reason.map_or(Outcome::Completed, Outcome::from);
        // The reply always holds a message, as it does without streaming.
        if !self.has_message {
            self.close(Outcome::Completed);
            self.open(Kind::Message);
        }
        self.close(outcome);
        self.response.set_outcome(outcome);
        self.response.usage = last
            .usage
            .map(|u| ResponsesUsage::new(u.prompt_tokens, u.completion_tokens));
        self.push_response(match outcome {
            Outcome::Incomplete => "response.incomplete",
            _ => "response.completed",
        });
    }

    /// The closing event of a generation that failed with `message`.
    fn fail(&mut self, message: &str) {
        self.response.set_outcome(Outcome::Failed);
        self.response.error = Some(json!({"code": "server_error", "message": message}));
        self.push_response("response.failed");
    }
}

/// Stream `tokens` as the events of `response`, which has no output yet.
///
/// With `reasoning` set, reasoning text goes to a reasoning item and the
/// reply to the message. Without it, every token is reply text.
pub(super) fn response_sse(
    response: ResponsesResponse,
    mut tokens: TokenStream,
    reasoning: Option<ReasoningParser>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    Sse::new(async_stream::stream! {
        let mut builder = EventBuilder::new(response, reasoning);
        builder.start();
        let mut open = true;
        while open {
            for (name, payload) in builder.take() {
                yield Ok(Event::default().event(name).data(payload.to_string()));
            }
            match tokens.next().await {
                Some(token) => {
                    if let Some(message) = &token.error {
                        builder.fail(message);
                        open = false;
                    } else {
                        builder.feed(&token);
                        if token.finish_reason.is_some() {
                            builder.finish(&token);
                            open = false;
                        }
                    }
                }
                None => {
                    builder.fail("the generation ended without a finish reason");
                    open = false;
                }
            }
        }
        for (name, payload) in builder.take() {
            yield Ok(Event::default().event(name).data(payload.to_string()));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ReasoningFormat;
    use crate::engine::FinishReason;
    use crate::server::stream_usage::StreamUsage;

    fn builder() -> EventBuilder {
        let parser = ReasoningParser::for_output(ReasoningFormat::Deepseek, "");
        EventBuilder::new(ResponsesResponse::new("m".to_string()), parser)
    }

    fn names(events: &[(&'static str, Value)]) -> Vec<&'static str> {
        events.iter().map(|(name, _)| *name).collect()
    }

    #[test]
    fn reasoning_and_reply_are_separate_items() {
        let mut b = builder();
        b.start();
        b.feed(&StreamToken::text("<think>why</think>".into(), None));
        b.feed(&StreamToken::text("beca".into(), None));
        let last = StreamToken::text("use".into(), Some(FinishReason::Eos))
            .with_usage(StreamUsage::new(3, 5));
        b.feed(&last);
        b.finish(&last);
        let events = b.take();
        assert_eq!(
            names(&events),
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.reasoning_summary_part.added",
                "response.reasoning_summary_text.delta",
                "response.reasoning_summary_text.done",
                "response.reasoning_summary_part.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
            ]
        );
        for (place, (name, payload)) in events.iter().enumerate() {
            assert_eq!(payload["type"], *name);
            assert_eq!(payload["sequence_number"], place);
        }
        assert_eq!(events[0].1["response"]["status"], "in_progress");
        assert_eq!(events[0].1["response"]["usage"], Value::Null);
        assert_eq!(events[8].1["item"]["status"], "in_progress");
        assert_eq!(events[8].1["output_index"], 1);
        assert_eq!(events[12].1["text"], "because");
        // The item keeps its id, and the last event repeats the finished items.
        let item = &events[14].1["item"];
        assert_eq!(item["id"], events[8].1["item"]["id"]);
        assert_eq!(item["id"], events[10].1["item_id"]);
        let whole = &events[15].1["response"];
        assert_eq!(whole["output"][0]["summary"][0]["text"], "why");
        assert_eq!(whole["output"][1], *item);
        assert_eq!(whole["usage"]["total_tokens"], 8);
    }

    #[test]
    fn a_reply_cut_in_its_reasoning_still_has_a_message() {
        let mut b = builder();
        let last = StreamToken::text("<think>wh".into(), Some(FinishReason::Length));
        b.feed(&last);
        b.finish(&last);
        let events = b.take();
        let (name, last) = events.last().expect("events");
        assert_eq!(*name, "response.incomplete");
        let response = &last["response"];
        assert_eq!(response["status"], "incomplete");
        assert_eq!(
            response["incomplete_details"]["reason"],
            "max_output_tokens"
        );
        assert_eq!(response["output"][1]["type"], "message");
        assert_eq!(response["output"][1]["status"], "incomplete");
    }

    #[tokio::test]
    async fn an_error_and_an_early_end_report_a_failure() -> anyhow::Result<()> {
        use crate::server::streaming::sse_test::{feed, parse_events};
        use axum::response::IntoResponse;
        let mut broken = StreamToken::text(String::new(), None);
        broken.error = Some("out of memory".into());
        for (items, message) in [
            (vec![broken], "out of memory"),
            (vec![], "the generation ended without a finish reason"),
        ] {
            let response = ResponsesResponse::new("m".to_string());
            let reply = response_sse(response, feed(items), None).into_response();
            let bytes = axum::body::to_bytes(reply.into_body(), usize::MAX).await?;
            let events = parse_events(std::str::from_utf8(&bytes)?)?;
            assert_eq!(events.len(), 3);
            assert_eq!(events[2]["type"], "response.failed");
            assert_eq!(events[2]["response"]["status"], "failed");
            assert_eq!(events[2]["response"]["error"]["message"], message);
        }
        Ok(())
    }
}
