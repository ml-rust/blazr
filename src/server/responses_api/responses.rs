//! OpenAI Responses API (`POST /v1/responses`)
//!
//! The newer OpenAI API format (used by O1/O3 models). Supports input items
//! (messages), reasoning output, and structured output via text format.
//! This translates to the internal chat completion pipeline. With `stream`
//! the reply is a series of events, see [`super::responses_stream`].

use std::sync::Arc;
use std::time::Instant;

use axum::{
    extract::{Json, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};

use super::responses_stream::response_sse;
use super::responses_types::{
    output_items, Outcome, ResponsesRequest, ResponsesResponse, ResponsesUsage,
};
use crate::model::chat_template::{encode_chat_prompt_with_markers, ChatMessage, RenderOptions};
use crate::server::chat_vision::{
    decode_audio_inputs, decode_image_sources, image_route, ImageRoute, MediaCount,
};
use crate::server::generation::{
    admit_generation, chat_prompt_error_response, error_response, overloaded_response,
    record_generation_metrics, validate_generation_params,
};
use crate::server::handlers::{request_tokens, select_executor, AppState, DecodeSlot};
use crate::server::reasoning::ReasoningParser;
use crate::server::route_stream::{generate_for_media, spawn_media_stream};

/// POST /v1/responses — OpenAI Responses API
pub async fn responses(
    State(state): State<Arc<AppState>>,
    Json(request): Json<ResponsesRequest>,
) -> Response {
    if let Err(e) = validate_generation_params(
        request.temperature,
        request.top_p,
        request.max_output_tokens,
    ) {
        return error_response(StatusCode::BAD_REQUEST, &e, "invalid_request_error");
    }

    let executor =
        match select_executor(&state, &request.model, request.lora_adapter.as_deref()).await {
            Ok(e) => e,
            Err(response) => return *response,
        };

    // Pick the path that serves the image and audio parts (the vision tower,
    // the model's own encoders, or a 400), then decode them. The route is
    // picked first, so a model without image support fetches nothing.
    let (route, media) = {
        let audio = request.input.audio_inputs();
        let sources = match request.input.image_sources() {
            Ok(sources) => sources,
            Err(message) => {
                return error_response(StatusCode::BAD_REQUEST, &message, "invalid_request_error");
            }
        };
        let route = match image_route(
            &request.model,
            executor.vision_tower().is_some(),
            executor.is_multimodal(),
            MediaCount {
                images: sources.len(),
                audio: audio.len(),
            },
        ) {
            Ok(route) => route,
            Err(message) => {
                return error_response(StatusCode::BAD_REQUEST, &message, "invalid_request_error");
            }
        };
        // `sources` borrows the request, so it ends here: the handler moves
        // request fields into the reply below.
        let images = decode_image_sources(&sources, &request.model, route).await;
        let media = images.and_then(|mut media| {
            media.audio = decode_audio_inputs(&audio)?;
            Ok(media)
        });
        match media {
            Ok(media) => (route, media),
            Err(message) => {
                return error_response(StatusCode::BAD_REQUEST, &message, "invalid_request_error");
            }
        }
    };

    // Build chat messages from input
    let mut msgs: Vec<ChatMessage> = Vec::new();

    // Add instructions as system message
    if let Some(ref instructions) = request.instructions {
        msgs.push(ChatMessage::new("system", instructions.clone()));
    }

    msgs.extend(request.input.chat_messages(route.image_marker()));

    // One encode of the assembled prompt, under the template's own allow-list
    // plus whatever markers this route wrote in: any other control token in
    // the caller's text is refused, not promoted.
    let (prompt, prompt_tokens) = match encode_chat_prompt_with_markers(
        executor.chat_template(),
        executor.tokenizer(),
        &msgs,
        "",
        &RenderOptions::default(),
        &route.server_markers(),
    ) {
        Ok(encoded) => encoded,
        Err(e) => return chat_prompt_error_response(&e),
    };
    // The marker allow-list let the caller's text spell a marker too: each
    // one must appear exactly once per image.
    if let (ImageRoute::Tower, Some(tower)) = (route, executor.vision_tower()) {
        if let Err(message) = tower.check_marker_counts(&prompt_tokens, media.images.len()) {
            return error_response(StatusCode::BAD_REQUEST, &message, "invalid_request_error");
        }
    }

    // Each value the request omits takes the live `generation` default.
    let defaults = state.config().generation.clone();
    let mut gen_config = crate::config::GenerationConfig {
        max_tokens: request.max_output_tokens.unwrap_or(defaults.max_tokens),
        temperature: request.temperature.unwrap_or(defaults.temperature),
        top_p: request.top_p.unwrap_or(defaults.top_p),
        stop_sequences: request
            .stop
            .clone()
            .unwrap_or(defaults.stop_sequences.clone()),
        ..defaults
    };
    if let Err(e) = admit_generation(
        &state,
        &mut gen_config,
        request.constraint(),
        executor.tokenizer(),
    )
    .await
    {
        return error_response(StatusCode::BAD_REQUEST, &e, "invalid_request_error");
    }

    // Token budget admission
    let estimated_tokens = request_tokens(prompt_tokens.len(), gen_config.max_tokens);
    let Some(permit) = state.try_admit(estimated_tokens) else {
        return overloaded_response();
    };

    // The executor and scheduler this request runs on. With data
    // parallelism, the router picks a replica here.
    let placement = state.route(executor, &prompt_tokens);
    if let Some(e) = placement.refusal(&gen_config) {
        return error_response(StatusCode::BAD_REQUEST, &e, "invalid_request_error");
    }

    let mut response = ResponsesResponse::new(request.model.clone());
    if request.stream.unwrap_or(false) {
        let nothing_after = std::future::ready(());
        let tokens = spawn_media_stream(
            permit,
            placement,
            route,
            prompt_tokens,
            media,
            gen_config,
            nothing_after,
        );
        let parser = ReasoningParser::for_output(state.reasoning_format(), &prompt);
        return response_sse(response, tokens, parser).into_response();
    }

    let _slot = DecodeSlot::enter();
    let _permit = permit;
    let start = Instant::now();
    let model_name = request.model.clone();

    // The media route picks the generator; text may go through the batching
    // scheduler.
    let gen_result =
        generate_for_media(&placement, route, &prompt_tokens, &media, &gen_config).await;

    match gen_result {
        Ok(result) => {
            let elapsed = start.elapsed();
            record_generation_metrics(
                &model_name,
                &None,
                result.prompt_tokens,
                result.completion_tokens,
                result.prompt_eval_duration_ms,
                elapsed,
            );

            let outcome = Outcome::from(result.finish_reason);
            let format = state.reasoning_format();
            response.output = output_items(&prompt, result.text, format, outcome);
            response.usage = Some(ResponsesUsage::new(
                result.prompt_tokens,
                result.completion_tokens,
            ));
            response.set_outcome(outcome);
            (StatusCode::OK, Json(response)).into_response()
        }
        Err(e) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &e.to_string(),
            "server_error",
        ),
    }
}

/// End-to-end runs through the router on a loaded seeded model.
#[cfg(all(test, not(any(feature = "cuda", feature = "wgpu"))))]
mod tests {
    use anyhow::Result;
    use serde_json::{json, Value};

    use crate::server::ollama_api::e2e_rig::{Rig, MODEL};
    use crate::server::streaming::sse_test::parse_events;

    /// A streamed reply ends with the response a plain request gets.
    #[tokio::test]
    async fn streaming_gives_the_non_streaming_reply() -> Result<()> {
        let rig = Rig::new().await?;
        let mut body = json!({
            "model": MODEL,
            "input": "Hi",
            "max_output_tokens": 6,
            "temperature": 0,
        });
        let whole = rig.ok("/v1/responses", &body).await?;
        assert_eq!(whole["status"], "incomplete", "{whole}");
        assert_eq!(whole["incomplete_details"]["reason"], "max_output_tokens");
        body["stream"] = json!(true);
        let (status, raw) = rig.post("/v1/responses", &body).await?;
        assert_eq!(status, 200, "{raw}");
        let events = parse_events(&raw)?;
        assert_eq!(events[0]["type"], "response.created");

        let last = events.last().expect("events");
        assert_eq!(last["type"], "response.incomplete", "{raw}");
        let streamed = &last["response"];
        assert_eq!(streamed["usage"], whole["usage"]);
        assert_eq!(streamed["id"], events[0]["response"]["id"]);
        let text = |response: &Value| {
            let items = response["output"].as_array().cloned().unwrap_or_default();
            let message = items.into_iter().find(|item| item["type"] == "message");
            message.map(|item| item["content"][0]["text"].clone())
        };
        assert_eq!(text(streamed), text(&whole));
        let deltas: String = events
            .iter()
            .filter(|event| event["type"] == "response.output_text.delta")
            .filter_map(|event| event["delta"].as_str())
            .collect();
        assert_eq!(text(&whole), Some(json!(deltas)));
        Ok(())
    }

    /// A model without an audio encoder names the reason.
    #[tokio::test]
    async fn audio_needs_a_model_that_takes_it() -> Result<()> {
        let rig = Rig::new().await?;
        let body = json!({"model": MODEL, "input": [{"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "pcm16"}},
        ]}]});
        let (status, raw) = rig.post("/v1/responses", &body).await?;
        assert_eq!(status, 400, "{raw}");
        assert!(raw.contains("no audio encoder"), "{raw}");
        Ok(())
    }
}
