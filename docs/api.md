# blazr HTTP API

blazr serves text generation, embeddings, reranking, audio, and model management over HTTP.

## Base URL and transport

- Default base URL: `http://localhost:8080`.
- The server binds `0.0.0.0:8080` by default. Change the bind with `--host` and `--port`.
- Pass `--tls-cert` and `--tls-key` together to serve HTTPS.

## Authentication

Authentication is off until you set an API key. Set keys with `--api-key`, the `BLAZR_API_KEY` environment variable, or `--api-key-file`. The key file holds one key per line.

When any key is set, every route except `GET /health` and `GET /metrics` requires this header:

```
Authorization: Bearer <api-key>
```

A missing or unknown key returns `401`. The examples in this document omit the header.

## Errors

The error body depends on the route family.

| Route family                                            | Body shape                                                |
| ------------------------------------------------------- | --------------------------------------------------------- |
| OpenAI-compatible, slots, LoRA, tokenize, rerank, audio | `{"error":{"message":"...","type":"..."}}`                |
| Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) | `{"type":"error","error":{"type":"...","message":"..."}}` |
| Ollama (`/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `/api/show`, `/api/delete`, `/api/copy`) | `{"error":"..."}` |
| System One (`/v1/systemone`)                            | `{"error":{"message":"...","type":"...","code":"..."}}`   |

The `401` body uses the OpenAI shape with `"type":"invalid_api_key"`.

Some `500` responses from `GET /v1/models` and `GET /api/tags` return the error text as a plain body.

## Streaming

Completions, chat, infill, and Anthropic messages stream with `"stream": true`.

The Ollama routes stream NDJSON instead: see [Ollama API](#ollama-api).

- OpenAI-style routes send Server-Sent Events. Each event is one `data:` line holding a JSON chunk.
- The stream ends with `data: [DONE]`. The Anthropic stream has no `[DONE]` line.
- Anthropic events use named `event:` lines, such as `message_start` and `content_block_delta`.
- A generation error mid-stream sends one error event and ends the stream.

The OpenAI-style error event has this body:

```
data: {"error":{"message":"...","type":"server_error"}}
```

With batching on, a streamed text request runs in the continuous batch, as a non-streamed one does. Requests with images or audio stream from the executor. Both paths give the same text, finish reason and logprobs.

A chat request with tools streams each tool call as `delta.tool_calls`. See [Streaming tool calls](#streaming-tool-calls).

### Streaming logprobs

With `logprobs` set, each completions and chat chunk carries `choices[0].logprobs`. Without it the member is absent. Infill and Anthropic streams send no logprobs.

- `logprobs.content` holds one entry per chunk: the token that chunk carries.
- An entry has `token`, `logprob`, `bytes` (the UTF-8 bytes of `token`), and `top_logprobs`. Each `top_logprobs` item has `token`, `logprob`, and `bytes`. Non-streaming responses use the same entry.
- A stop-sequence prefix, a partial reasoning tag, or a tool call that has not closed holds text back. The chunk for that token then has an empty `delta`, or a `delta.text` of `""`, and still carries the token's entry. The held text arrives in a later chunk.
- Each token's entry appears once. The final chunk carries the last token's entry beside `finish_reason`.

```json
{"id":"chatcmpl-6b1d2e3f-0000-4000-8000-000000000002","object":"chat.completion.chunk","created":1767225600,"model":"llama-3.2-1b","choices":[{"index":0,"delta":{"content":"Blue"},"logprobs":{"content":[{"token":"Blue","logprob":-0.12,"bytes":[66,108,117,101],"top_logprobs":[{"token":"Blue","logprob":-0.12,"bytes":[66,108,117,101]}]}]}}]}
```

```json
{"id":"cmpl-3f2a9c1e-0000-4000-8000-000000000001","object":"text_completion.chunk","created":1767225600,"model":"llama-3.2-1b","choices":[{"index":0,"delta":{"text":" Paris"},"finish_reason":null,"logprobs":{"content":[{"token":" Paris","logprob":-0.31,"bytes":[32,80,97,114,105,115],"top_logprobs":[]}]}}]}
```

### Streaming usage

Completions and chat streams take `"stream_options": {"include_usage": true}`. Infill and Anthropic streams do not.

- Every chunk carries `"usage": null`.
- After the final `finish_reason` chunk, one more chunk has `"choices": []` and `usage` set to `prompt_tokens`, `completion_tokens`, and `total_tokens`. Then `data: [DONE]` follows.
- The counts match the non-streaming `usage`. `completion_tokens` counts every generated token, the tokens of a matched stop sequence included.
- A stream with tool calls sends the usage chunk after its `tool_calls` finish chunk.
- A stream that ends on a generation error sends no usage chunk. A client that disconnects receives nothing more.
- `include_usage` absent, `null`, or `false` leaves every chunk without a `usage` member.
- A non-streaming request accepts `stream_options` and ignores it.

```
data: {"id":"chatcmpl-6b1d2e3f-0000-4000-8000-000000000002","object":"chat.completion.chunk","created":1767225600,"model":"llama-3.2-1b","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":null}

data: {"id":"chatcmpl-6b1d2e3f-0000-4000-8000-000000000002","object":"chat.completion.chunk","created":1767225600,"model":"llama-3.2-1b","choices":[],"usage":{"prompt_tokens":31,"completion_tokens":3,"total_tokens":34}}

data: [DONE]
```

## Endpoint index

| Method    | Path                         | Purpose                            | Gate          |
| --------- | ---------------------------- | ---------------------------------- | ------------- |
| GET       | `/health`                    | Server status and loaded models    | none, no auth |
| GET       | `/metrics`                   | Prometheus metrics                 | none, no auth |
| GET       | `/v1/models`                 | List models                        | none          |
| GET       | `/v1/models/{model_id}`      | Show one model                     | none          |
| POST      | `/v1/completions`            | Text completion                    | none          |
| POST      | `/v1/chat/completions`       | Chat completion                    | none          |
| POST      | `/v1/responses`              | Responses API                      | none          |
| POST      | `/v1/messages`               | Anthropic Messages API             | none          |
| POST      | `/v1/messages/count_tokens`  | Count Anthropic message tokens     | none          |
| POST      | `/v1/embeddings`             | Embeddings                         | none          |
| POST      | `/rerank`, `POST /v1/rerank` | Rerank documents                   | none          |
| POST      | `/v1/infill`                 | Fill-in-the-middle completion      | none          |
| POST      | `/v1/systemone`              | Typed decisions, System One models | none          |
| POST      | `/tokenize`                  | Text to token IDs                  | none          |
| POST      | `/detokenize`                | Token IDs to text                  | none          |
| POST      | `/apply-template`            | Render a chat template             | none          |
| GET, POST | `/api/slots`                 | List or create inference slots     | none          |
| DELETE    | `/api/slots/{slot_id}`       | Free an inference slot             | none          |
| GET, POST | `/v1/lora`                   | List or register LoRA variants     | none          |
| DELETE    | `/v1/lora/{name}`            | Unregister a LoRA variant          | none          |
| POST      | `/api/chat`                  | Ollama chat                        | none          |
| POST      | `/api/generate`              | Ollama prompt completion           | none          |
| POST      | `/api/embed`                 | Ollama embeddings                  | none          |
| POST      | `/api/embeddings`            | Ollama legacy single embedding     | none          |
| GET       | `/api/tags`                  | List local models                  | none          |
| POST      | `/api/show`                  | Show model details                 | none          |
| GET       | `/api/ps`                    | List loaded models                 | none          |
| DELETE    | `/api/delete`                | Remove a local model               | none          |
| POST      | `/api/copy`                  | Copy a local model                 | none          |
| POST      | `/api/pull`                  | Download a model from Hugging Face | none          |
| POST      | `/v1/audio/speech`           | Text to speech                     | `audio`       |
| POST      | `/v1/audio/transcriptions`   | Speech to text                     | `audio`       |
| POST      | `/v1/audio/translations`     | Speech to English text             | `audio`       |
| GET       | `/v1/audio/voices`           | List voices of a TTS model         | `audio`       |

The `audio` gate means the build must include the `audio` feature. Other builds do not register these routes.

## Shared request fields

### Sampling fields

Completions and chat accept these fields. Infill accepts a subset.

| Field                   | Type             | Default | Meaning                                                                       |
| ----------------------- | ---------------- | ------- | ----------------------------------------------------------------------------- |
| `max_tokens`            | integer          | `2048`  | Maximum tokens to generate. Must be greater than `0`. Chat also accepts `max_completion_tokens`. It wins when both are set. |
| `temperature`           | number           | `1.0`   | Sampling temperature. Range `0` to `2`.                                       |
| `top_p`                 | number           | `1.0`   | Nucleus sampling. Range `0` to `1`.                                           |
| `top_k`                 | integer          | `0`     | Top-k sampling limit.                                                         |
| `min_p`                 | number           | `0.05`  | Minimum probability relative to the top token.                                |
| `repeat_penalty`        | number           | `1.1`   | Repetition penalty.                                                           |
| `repeat_last_n`         | integer          | `64`    | Recent tokens the repetition penalty covers.                                  |
| `frequency_penalty`     | number           | `0.0`   | Frequency penalty.                                                            |
| `presence_penalty`      | number           | `0.0`   | Presence penalty.                                                             |
| `typical_p`             | number           | `0.0`   | Typical sampling.                                                             |
| `seed`                  | integer          | none    | Sampling seed. With `n`, choice `i` uses `seed + i`.                          |
| `stop`                  | string or array of strings | none | Stop sequences. At most 4, else `400`. Honored in streaming and non-streaming responses. |
| `logit_bias`            | object           | none    | Map of token ID string to bias. Keys that do not parse as `u32` are dropped.  |
| `logprobs`              | boolean          | `false` | Return token log probabilities. Completions also accepts an integer `0` to `5` that sets the top logprobs count. Another integer returns `400`. |
| `top_logprobs`          | integer          | `5`     | Alternatives per token. Capped at `20`.                                       |
| `mirostat`              | integer          | `0`     | Mirostat mode.                                                                |
| `mirostat_tau`          | number           | `5.0`   | Mirostat target entropy.                                                      |
| `mirostat_eta`          | number           | `0.1`   | Mirostat learning rate.                                                       |
| `dynatemp_range`        | number           | `0.0`   | Dynamic temperature range.                                                    |
| `dynatemp_exponent`     | number           | `1.0`   | Dynamic temperature exponent.                                                 |
| `dry_multiplier`        | number           | `0.0`   | DRY repetition penalty multiplier.                                            |
| `dry_base`              | integer          | `2`     | DRY base.                                                                     |
| `dry_allowed_length`    | integer          | `0`     | DRY allowed repeat length.                                                    |
| `dry_sequence_breakers` | array of strings | none    | DRY sequence breakers. Each string encodes as plain text, and its first token is the breaker, as in llama.cpp. A DRY match never extends across a breaker. With `dry_multiplier` above `0`, an empty string is a `400`. Absent sets no breakers. |
| `grammar`               | string           | none    | GBNF grammar that constrains output. An empty string sets none.               |
| `response_format`       | object           | none    | Structured output. See [Structured output](#structured-output).               |
| `keep_alive`            | string           | none    | Time the model stays loaded after the request. See [keep_alive](#keep_alive). |
| `lora_adapter`          | string           | none    | Registered adapter of `model`: runs on the variant `<model>:<name>`. See [LoRA adapters](#lora-adapters). |
| `user`                  | string           | none    | Caller identifier, passed to generation metrics.                              |

Each field the request omits takes its value from the `generation` section of `~/.blazr/config.yaml`. The table shows the built-in values. Changes to `generation` apply to the next request without a restart.

### Structured output

`response_format` takes one of these types.

| `type`        | Effect                                                                                  |
| ------------- | --------------------------------------------------------------------------------------- |
| `text`        | Default. No constraint.                                                                 |
| `json_object` | Constrains output to one JSON object.                                                   |
| `json_schema` | Constrains output to JSON valid for the schema. Takes `{name, schema, strict}` or the schema itself. |

- Object properties come out in the order the schema declares them.
- `grammar` beside a `response_format` other than `text` is a `400`.
- A grammar or schema that does not compile is a `400` that names the error and its position.
- A schema keyword a grammar cannot enforce, such as `minimum` or `pattern`, is a `400`.
- Generation ends by EOS once the output completes the grammar, or at `max_tokens`.
- A constrained request decodes through the sampler: CUDA graph replay does not run for it.
- `/v1/responses` takes the same constraints from `text.format`.

### keep_alive

`keep_alive` sets how long the model stays loaded after the request. It accepts these forms.

| Value                   | Meaning                                                    |
| ----------------------- | ---------------------------------------------------------- |
| `"0"`                   | Unload immediately.                                        |
| `"-1"`, `"-5m"`         | Keep loaded indefinitely. Any negative value does this.    |
| `"30s"`, `"5m"`, `"1h"` | Keep loaded for the duration.                              |
| `"300"`                 | Keep loaded for 300 seconds. A bare number counts seconds. |

The Ollama routes also take a JSON number of seconds, such as `300`, `0` or `-1`.

Any other value is an error, such as `"5min"`, `"1.5h"`, `"30S"`, or a duration too long to hold. The Ollama routes answer `400`. The OpenAI routes answer `422`, as for any field that does not parse.

## Completions

`POST /v1/completions`

Generates text from a prompt.

| Field             | Type              | Default  | Meaning                                                                 |
| ----------------- | ----------------- | -------- | ----------------------------------------------------------------------- |
| `model`           | string            | required | Model name.                                                             |
| `prompt`          | string, array of strings, array of integers, or array of integer arrays | required | Prompt text, or token IDs that skip the tokenizer. An ID at or above the vocabulary size returns `400`. |
| `stream`          | boolean           | `false`  | Stream the response as SSE.                                             |
| `stream_options`  | object            | none     | `include_usage: true` adds a usage chunk before `[DONE]`. See [Streaming usage](#streaming-usage). |
| `n`               | integer           | `1`      | Choices per prompt, `1` to `128`. Another value returns `400`. See [Streaming several completions](#streaming-several-completions). |
| `best_of`         | integer           | none     | Must not exceed `n`. A larger value returns `400`.                      |
| `echo`            | boolean           | `false`  | Prepend the prompt to each choice. Streaming sends it as the first chunk. Token prompts echo as decoded text. |
| `suffix`          | string            | none     | Text after the completion. The server builds a fill-in-the-middle prompt. The response never repeats it. The tokenizer must define the FIM tokens, else `400` names the missing ones. Not supported with token prompts. |
| `context`         | array of integers | none     | Token IDs decoded and prepended to a text prompt. Token prompts ignore it. |
| `allowed_special` | array of strings  | none     | Control tokens that `prompt` encodes as real tokens. Absent means none. |
| Sampling fields   |                   |          | See [Sampling fields](#sampling-fields).                                |

With several prompts, a non-streaming response holds `n` choices per prompt. Choice `index` is `prompt_index * n + j`, and `usage` sums all prompts. Streaming accepts one prompt.

### Streaming several completions

A streamed request with `n` above `1` sends `n` choices in one stream.

- Each chunk holds one choice. Its `index` names the choice, from `0` to `n - 1`.
- The choices stream in order: choice `i + 1` starts after choice `i` finishes. The server decodes one choice at a time, as the non-streaming request does.
- Each choice ends with its own `finish_reason` chunk. A choice whose generation ends without a finish token ends with an empty-text chunk and `length`. With `echo`, each choice opens with the prompt text.
- With `seed` set, choice `i` samples with `seed + i`. A streamed choice equals the same choice of the non-streaming response.
- With `stream_options.include_usage`, one usage chunk follows the last choice. `prompt_tokens` counts the prompt once. `completion_tokens` sums every choice.
- A generation error in any choice sends one error event and `[DONE]`. No later choice starts.

Special tokens in `prompt` encode as their literal text by default. Name a token in `allowed_special` to allow it. Any other control token returns `400`.

### Response

| Field                     | Meaning                                                       |
| ------------------------- | ------------------------------------------------------------- |
| `id`                      | `cmpl-` followed by a UUID.                                   |
| `object`                  | `text_completion`.                                            |
| `created`                 | Unix timestamp in seconds.                                    |
| `model`                   | Model name from the request.                                  |
| `choices[].text`          | Generated text.                                               |
| `choices[].index`         | Choice index.                                                 |
| `choices[].finish_reason` | `stop` or `length`.                                           |
| `choices[].logprobs`      | Present when `logprobs` is `true`.                            |
| `usage`                   | Token counts and timing. See [Usage](#usage).                 |
| `done_reason`             | Finish reason of the last choice.                             |

```bash
curl http://localhost:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "llama-3.2-1b", "prompt": "The capital of France is", "max_tokens": 16, "temperature": 0}'
```

```json
{
  "id": "cmpl-3f2a9c1e-0000-4000-8000-000000000001",
  "object": "text_completion",
  "created": 1767225600,
  "model": "llama-3.2-1b",
  "choices": [{ "text": " Paris.", "index": 0, "finish_reason": "stop" }],
  "usage": {
    "prompt_tokens": 6,
    "completion_tokens": 3,
    "total_tokens": 9,
    "total_duration_ms": 41,
    "prompt_eval_duration_ms": 12,
    "load_duration_ms": 0,
    "tokens_per_second": 73.1
  },
  "done_reason": "stop"
}
```

Example values are illustrative.

### Streaming chunk

With `"stream": true`, each event has this shape. The stream ends with `data: [DONE]`.

```json
{
  "id": "cmpl-3f2a9c1e-0000-4000-8000-000000000001",
  "object": "text_completion.chunk",
  "created": 1767225600,
  "model": "llama-3.2-1b",
  "choices": [
    { "index": 0, "delta": { "text": " Paris" }, "finish_reason": null }
  ]
}
```

The final chunk sets `finish_reason` to `stop` or `length`. See [Streaming logprobs](#streaming-logprobs) for `logprobs` and [Streaming usage](#streaming-usage) for `stream_options`.

```bash
curl -N http://localhost:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "llama-3.2-1b", "prompt": "The capital of France is", "max_tokens": 16, "stream": true}'
```

## Chat completions

`POST /v1/chat/completions`

Generates an assistant reply from a message list.

| Field                                                               | Type              | Default        | Meaning                                                                                      |
| ------------------------------------------------------------------- | ----------------- | -------------- | -------------------------------------------------------------------------------------------- |
| `model`                                                             | string            | required       | Model name.                                                                                  |
| `messages`                                                          | array             | required       | Messages. Must not be empty.                                                                 |
| `system`                                                            | string            | none           | System prompt. Added only when no message has role `system`.                                 |
| `template`                                                          | string            | model template | Built-in template name or `raw`. See [Chat templates](#chat-templates).                      |
| `raw`                                                               | boolean           | `false`        | Join message text with newlines and skip the template.                                       |
| `tools`                                                             | array             | none           | Tool definitions. See [Tools](#tools).                                                       |
| `tool_choice`                                                       | string or object  | `auto`         | `none`, `auto`, `required`, or a named function. See [Tools](#tools).                        |
| `think`                                                             | boolean           | `false`        | Sets the template variable `enable_thinking`. Returns `thinking` on non-streaming responses. |
| `reasoning_effort`                                                  | string            | none           | Sets the template variable `reasoning_effort`.                                               |
| `chat_template_kwargs`                                              | object            | none           | Extra template variables. Passed to the template as given.                                   |
| `reasoning_format`                                                  | string            | server default | `deepseek` or `none`. See [Reasoning output](#reasoning-output).                             |
| `stream`                                                            | boolean           | `false`        | Stream the response as SSE.                                                                  |
| `stream_options`                                                    | object            | none           | `include_usage: true` adds a usage chunk before `[DONE]`. See [Streaming usage](#streaming-usage). |
| `n`                                                                 | integer           | `1`            | Number of choices, `1` to `128`. Another value returns `400`. See [Streaming several choices](#streaming-several-choices). |
| `context`                                                           | array of integers | none           | Token IDs decoded and prepended to the prompt.                                               |
| `lora_adapter`                                                      | string            | none           | Registered adapter of `model`. See [LoRA adapters](#lora-adapters).                          |
| `grammar`, `response_format`, `keep_alive`, `user`, sampling fields |                   |                | See [Shared request fields](#shared-request-fields).                                         |

### Messages

| Field               | Type            | Meaning                                                                          |
| ------------------- | --------------- | -------------------------------------------------------------------------------- |
| `role`              | string          | Message role, such as `system`, `user`, `assistant`, or `tool`.                  |
| `content`           | string or array | Text, or an array of parts. See [Image and audio input](#image-and-audio-input). |
| `tool_calls`        | array           | Tool calls from an earlier assistant turn.                                       |
| `tool_call_id`      | string          | ID of the tool call this `tool` message answers.                                 |
| `name`              | string          | Function name for a `tool` message.                                              |
| `reasoning_content` | string          | Reasoning from an earlier assistant turn. The template decides how to render it. |

### Response

| Field                     | Meaning                                                                                  |
| ------------------------- | ---------------------------------------------------------------------------------------- |
| `id`                      | `chatcmpl-` followed by a UUID.                                                          |
| `object`                  | `chat.completion`.                                                                       |
| `created`                 | Unix timestamp in seconds.                                                               |
| `model`                   | Model name from the request.                                                             |
| `choices[].message`       | Assistant message with `role`, `content`, `reasoning_content`, and `tool_calls`.         |
| `choices[].finish_reason` | `stop`, `length`, or `tool_calls`.                                                       |
| `choices[].logprobs`      | Present when `logprobs` is `true`.                                                       |
| `thinking`                | First choice reasoning. Present when `think` is `true` and the model produced reasoning. |
| `usage`                   | Token counts and timing. See [Usage](#usage).                                            |
| `done_reason`             | Finish reason of the last choice.                                                        |

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-3.2-1b",
    "messages": [
      {"role": "system", "content": "Answer in one word."},
      {"role": "user", "content": "What color is the sky on a clear day?"}
    ],
    "max_tokens": 8,
    "temperature": 0
  }'
```

```json
{
  "id": "chatcmpl-6b1d2e3f-0000-4000-8000-000000000002",
  "object": "chat.completion",
  "created": 1767225600,
  "model": "llama-3.2-1b",
  "choices": [
    {
      "index": 0,
      "message": { "role": "assistant", "content": "Blue." },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 31,
    "completion_tokens": 3,
    "total_tokens": 34,
    "total_duration_ms": 58,
    "prompt_eval_duration_ms": 22,
    "load_duration_ms": 0,
    "tokens_per_second": 51.7
  },
  "done_reason": "stop"
}
```

Example values are illustrative.

### Streaming chunk

Each chunk has `object` set to `chat.completion.chunk`. The `delta` holds `role`, `content`, or `reasoning_content`, and only the fields with a value appear. `finish_reason` appears only on the final chunk of each choice. See [Streaming logprobs](#streaming-logprobs) for `logprobs` and [Streaming usage](#streaming-usage) for `stream_options`.

```json
{
  "id": "chatcmpl-6b1d2e3f-0000-4000-8000-000000000002",
  "object": "chat.completion.chunk",
  "created": 1767225600,
  "model": "llama-3.2-1b",
  "choices": [{ "index": 0, "delta": { "content": "Blue" } }]
}
```

### Streaming several choices

A streamed request with `n` above `1` sends `n` choices in one stream.

- Each chunk holds one choice. Its `index` names the choice, from `0` to `n - 1`.
- The choices stream in order: choice `i + 1` starts after choice `i` finishes. The server decodes one choice at a time, as the non-streaming request does.
- Each choice opens with its own `role` chunk and ends with its own `finish_reason` chunk. A choice whose generation ends without a finish token ends with `length`.
- Each choice parses its own reasoning and tool calls. A tool call's `index` counts within its choice.
- With `seed` set, choice `i` samples with `seed + i`. A streamed choice equals the same choice of the non-streaming response.
- With `stream_options.include_usage`, one usage chunk follows the last choice. `prompt_tokens` counts the prompt once. `completion_tokens` sums every choice.
- A generation error in any choice sends one error event and `[DONE]`. No later choice starts.

### Chat templates

The server picks the chat template in this order:

- The request field `template`, when set.
- The template the model ships with.
- A built-in template for the model type.

`template` accepts a built-in name or `raw`. Built-in names:

- `llama3`, `llama`, `llama2`
- `mistral`
- `chatml`, `qwen`, `yi`
- `phi3`, `phi`
- `gemma`, `gemma2`
- `deepseek`
- `generic`
- `raw`

An unknown name returns `400`.

Set `raw` to `true` to skip the template. `raw` joins the message text with `\n`. The server encodes the text with control tokens disabled.

With `raw` set, image parts return `400`.

### Tools

Tool definitions use the OpenAI shape.

```json
{
  "type": "function",
  "function": {
    "name": "get_weather",
    "description": "Return the current weather for a city.",
    "parameters": {
      "type": "object",
      "properties": { "city": { "type": "string" } },
      "required": ["city"]
    }
  }
}
```

- A Jinja chat template receives `tools` and renders them.
- A built-in template receives a system prompt that lists the tools.
- The model calls a tool with `<tool_call>{"name": "...", "arguments": {...}}</tool_call>`, anywhere in the output.
- The server also reads `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>`.
- The server reads a bare JSON object with `name` and `arguments` only at the start of the output or at the start of a line. Its first key must be `name` or `arguments`. A bare object mid-line stays content.
- A parsed call returns `finish_reason` `tool_calls`. `message.content` holds the text before the first call. It is `null` when that text is empty.
- Text after the first call is dropped. Further calls still parse.
- A call whose name no declared tool has stays in the content as text.
- A call that is unterminated or not valid JSON stays in the content as text.

`tool_choice` values:

| Value | Effect |
| ----- | ------ |
| `"auto"` (default) | The model decides. |
| `"none"` | The model sees no tools and the server parses no call. |
| `"required"` | The output is constrained to one JSON call to any declared tool. |
| `{"type":"function","function":{"name":"..."}}` | The output is constrained to one JSON call to that tool. |

- A forced call follows the `parameters` schema of the tool. A schema keyword the grammar cannot enforce returns 400.
- `tool_choice` without `tools`, an invalid value, or an unknown function name returns 400.
- A forced call beside `grammar` or a `response_format` other than `text` returns 400.

Each returned call has this shape. The server generates `id`.

```json
{
  "id": "call_5c0e8f1a2b3d4c5e6f708192",
  "type": "function",
  "function": {
    "name": "get_weather",
    "arguments": "{\"city\": \"Kuala Lumpur\"}"
  }
}
```

Send the result back as a `tool` message with `tool_call_id` set to the call `id`.

#### Streaming tool calls

A streamed request with tools reads calls as a complete response does, for `auto`, `required` and a named function alike. `"none"` parses no call.

- Content before a call streams as `delta.content` as it arrives.
- The server holds each call back until its close: `</tool_call>`, or the last brace of a bare object. No piece of a call goes out as `delta.content`.
- Whitespace right before a call is dropped.
- A closed call streams as one `delta.tool_calls` entry with `index`, `id`, `type`, `function.name`, and `function.arguments` of `""`.
- Entries with the same `index` and the next fragment of `function.arguments` follow. The fragments concatenate to the arguments JSON.
- Calls take `index` 0, 1, and so on in output order.
- A stream that sent a call finishes with `finish_reason` `tool_calls`, also when the output hit `max_tokens` or a stop sequence after the call.
- A call still open when the output ends streams as `delta.content`, and the upstream finish reason stays.
- A token whose text the server holds back still sends its logprob entry, in a chunk with an empty `delta`.
- A generation error mid-call drops the held call.

```
data: {"id":"chatcmpl-6b1d2e3f-0000-4000-8000-000000000002","object":"chat.completion.chunk","created":1767225600,"model":"llama-3.2-1b","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_5c0e8f1a2b3d4c5e6f708192","type":"function","function":{"name":"get_weather","arguments":""}}]}}]}

data: {"id":"chatcmpl-6b1d2e3f-0000-4000-8000-000000000002","object":"chat.completion.chunk","created":1767225600,"model":"llama-3.2-1b","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":\"Kuala Lumpur\"}"}}]}}]}

data: {"id":"chatcmpl-6b1d2e3f-0000-4000-8000-000000000002","object":"chat.completion.chunk","created":1767225600,"model":"llama-3.2-1b","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}
```

### Reasoning output

`reasoning_format` sets how the server splits reasoning from the answer.

| Value      | Effect                                                                        |
| ---------- | ----------------------------------------------------------------------------- |
| `deepseek` | Default. Reasoning goes to `reasoning_content`. The answer goes to `content`. |
| `none`     | Raw model output goes to `content`, tags included.                            |

The chat request field overrides the server default. The Responses and Anthropic routes use only the server default. The server default comes from `--reasoning-format`, then `server.reasoning_format`, then `deepseek`.

### Image and audio input

Chat messages accept image and audio parts in `content`.

```json
{
  "role": "user",
  "content": [
    { "type": "text", "text": "Describe this image." },
    {
      "type": "image_url",
      "image_url": { "url": "https://example.com/cat.png" }
    }
  ]
}
```

| Part          | Fields                                   | Source                                                     |
| ------------- | ---------------------------------------- | ---------------------------------------------------------- |
| `image_url`   | `image_url.url`                          | `data:` URI, `http://` or `https://` URL, or plain base64. |
| `input_audio` | `input_audio.data`, `input_audio.format` | Base64 audio: `wav`, `mp3`, `flac`, `ogg`, or `pcm16`.     |

- A value that is neither a `data:` URI nor an `http(s)` URL decodes as plain base64. The server does not read local file paths.
- Raw base64 must decode to a PNG, JPEG, WebP, or GIF image. Any other value fails with this message:

  ```
  Invalid image_url: expected a data: URI, an http(s) URL, or base64 of a PNG, JPEG, WebP, or GIF image
  ```

- Base64 that fails to decode fails with `Invalid image_url: expected a data: URI, an http(s) URL, or base64 (<decode error>)`.
- `pcm16` is raw 16-bit little-endian samples at 16 kHz mono. The other formats keep their own rate and channels. They need a build with the `audio` feature.
- A `http(s)` fetch that returns a non-success status returns `400`.
- With `HF_HUB_OFFLINE` set, an `http(s)` URL returns `400` with a message that names the URL. Send the image inline instead.
- A model with no vision tower and no image encoder returns `400` before the server fetches or decodes any image part. The message names the model. This holds on chat, Responses and Anthropic messages.

Image routing depends on the loaded model:

| Model                             | Images                                                      | Audio    |
| --------------------------------- | ----------------------------------------------------------- | -------- |
| Text only                         | `400`, with no fetch. Load a qwen35 model with `--mmproj`.  | `400`    |
| Vision tower (`--mmproj`, qwen35) | Accepted                                                    | `400`    |
| Multimodal model (own encoders)   | Accepted                                                    | Accepted |

Each image marker must appear once per image when a vision tower handles the request.

## Responses API

`POST /v1/responses`

An OpenAI Responses API request.

| Field               | Type             | Default  | Meaning                                 |
| ------------------- | ---------------- | -------- | --------------------------------------- |
| `model`             | string           | required | Model name.                             |
| `input`             | string or array  | required | User text, or an array of input items.  |
| `instructions`      | string           | none     | System message placed before the input. |
| `max_output_tokens` | integer          | `2048`   | Maximum tokens to generate.             |
| `stream`            | boolean          | `false`  | Send the reply as server-sent events.   |
| `temperature`       | number           | `1.0`    | Same as the sampling field.             |
| `top_p`             | number           | `1.0`    | Same as the sampling field.             |
| `stop`              | array of strings | none     | Stop sequences.                         |
| `reasoning`         | object           | none     | Parsed and not applied.                 |
| `text`              | object           | none     | `text.format` constrains the output.    |
| `metadata`          | object           | none     | Parsed and not applied.                 |
| `lora_adapter`      | string           | none     | Registered adapter of `model`. See [LoRA adapters](#lora-adapters). |

An input item has `role` and `content`. The role `developer` maps to `system`. Content takes a string or parts of these types: `input_text`, `input_image` (with `image_url`), and `input_audio` (with the `input_audio` object of a chat part). See [Image and audio input](#image-and-audio-input). The `output` items of an earlier response are valid input items, so a client can send them back as the conversation.

```bash
curl http://localhost:8080/v1/responses \
  -H "Content-Type: application/json" \
  -d '{"model": "llama-3.2-1b", "input": "Name one prime number.", "max_output_tokens": 32, "temperature": 0}'
```

```json
{
  "id": "resp_9d8c7b6a-0000-4000-8000-000000000003",
  "object": "response",
  "created_at": 1767225600,
  "model": "llama-3.2-1b",
  "output": [
    {
      "type": "message",
      "id": "msg_1a2b3c4d-0000-4000-8000-000000000004",
      "role": "assistant",
      "content": [{ "type": "output_text", "text": "2", "annotations": [] }],
      "status": "completed"
    }
  ],
  "usage": { "input_tokens": 12, "output_tokens": 4, "total_tokens": 16 },
  "status": "completed",
  "incomplete_details": null
}
```

When the token limit cuts the reply, `status` is `incomplete` and `incomplete_details.reason` is `max_output_tokens`.

With `stream` set, each event has its `type` as the event name, and a `sequence_number`:

- `response.created` and `response.in_progress` open the stream.
- `response.output_item.added` and `response.output_item.done` enclose each output item. A model that reasons sends a `reasoning` item before the `message`.
- `response.output_text.delta` carries the text of the message, and `response.reasoning_summary_text.delta` the reasoning.
- `response.completed`, `response.incomplete` or `response.failed` ends the stream. It carries the whole response with its `usage`. No `[DONE]` line follows.

When the model produces reasoning, `output` holds a `reasoning` item before the `message` item. Its `summary` holds one `summary_text` entry.

## Anthropic Messages API

`POST /v1/messages`

An Anthropic Messages API request.

| Field            | Type                           | Default  | Meaning                                                |
| ---------------- | ------------------------------ | -------- | ------------------------------------------------------ |
| `model`          | string                         | required | Model name.                                            |
| `max_tokens`     | integer                        | required | Maximum tokens to generate. Must be greater than `0`.  |
| `messages`       | array                          | required | Messages with `role` and `content`. Must not be empty. |
| `system`         | string or array of text blocks | none     | System prompt.                                         |
| `stop_sequences` | array of strings               | none     | Stop sequences.                                        |
| `stream`         | boolean                        | `false`  | Stream the response as named SSE events.               |
| `temperature`    | number                         | `1.0`    | Range `0` to `2`.                                      |
| `top_p`          | number                         | `1.0`    | Range `0` to `1`.                                      |
| `top_k`          | integer                        | `0`      | Top-k sampling.                                        |

`content` takes a string or an array of blocks. The server reads these block types.

- `{"type": "text", "text": "..."}`
- `{"type": "image", "source": {...}}` with a source of `{"type": "base64", "media_type": "...", "data": "..."}` or `{"type": "url", "url": "..."}`.
- `{"type": "thinking", "thinking": "..."}` from an earlier reply. The chat template decides whether the model sees it.
- `{"type": "redacted_thinking"}`, which is ignored.

A source of any other type returns `400`.

```bash
curl http://localhost:8080/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-3.2-1b",
    "max_tokens": 32,
    "messages": [{"role": "user", "content": "Name one prime number."}],
    "temperature": 0
  }'
```

```json
{
  "id": "msg_5e6f7a8b-0000-4000-8000-000000000005",
  "type": "message",
  "role": "assistant",
  "content": [{ "type": "text", "text": "2" }],
  "model": "llama-3.2-1b",
  "stop_reason": "end_turn",
  "stop_sequence": null,
  "usage": { "input_tokens": 14, "output_tokens": 3 }
}
```

- `stop_reason` is `end_turn` or `max_tokens`.
- `stop_sequence` is always `null`.
- A reasoning split adds a `thinking` block before the `text` block.

### Streaming events

With `"stream": true`, the server sends these events in order.

| Event                 | Purpose                                     |
| --------------------- | ------------------------------------------- |
| `message_start`       | Starts the message.                         |
| `content_block_start` | Starts a `text` or `thinking` block.        |
| `content_block_delta` | Carries a `text_delta` or `thinking_delta`. |
| `content_block_stop`  | Ends a block.                               |
| `message_delta`       | Carries `stop_reason`.                      |
| `message_stop`        | Ends the message.                           |
| `error`               | Sent on a generation error.                 |

### Count tokens

`POST /v1/messages/count_tokens` takes the same body as `POST /v1/messages`. It returns the input token count only.

```bash
curl http://localhost:8080/v1/messages/count_tokens \
  -H "Content-Type: application/json" \
  -d '{"model": "llama-3.2-1b", "max_tokens": 1, "messages": [{"role": "user", "content": "Hello"}]}'
```

```json
{ "input_tokens": 9 }
```

## Embeddings

`POST /v1/embeddings`

| Field             | Type                               | Default  | Meaning                                                                  |
| ----------------- | ---------------------------------- | -------- | ------------------------------------------------------------------------ |
| `model`           | string                             | required | Model name.                                                              |
| `input`           | string, strings, token ids, or parts | required | Text, token ids (`int[]` or `int[][]`), or parts. Token ids skip tokenization and must be below the vocabulary size. Images need a registered vision embedder. |
| `encoding_format` | string                             | `float`  | `float` or `base64`. Any other value returns `400`.                      |
| `pooling`         | string                             | `mean`   | `mean`, `cls`, `last`, or `none`.                                        |
| `normalize`       | boolean                            | `true`   | L2-normalize each vector.                                                |
| `dimensions`      | integer                            | none     | Keep the first `dimensions` values of each vector, then apply `normalize`. Must be from 1 to the model dimension. Not allowed with `pooling` `none`. Quality holds only for Matryoshka-trained models. |
| `user`            | string                             | none     | Caller identifier.                                                       |

Image input needs a vision embedder registered for the model with `--vision-model NAME=PATH`. Without one, the server returns `400` before it fetches or decodes any image.

```bash
curl http://localhost:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model": "bge-small", "input": ["first text", "second text"], "normalize": true}'
```

```json
{
  "object": "list",
  "data": [
    { "object": "embedding", "index": 0, "embedding": [0.012, -0.034, 0.177] },
    { "object": "embedding", "index": 1, "embedding": [0.008, -0.021, 0.163] }
  ],
  "model": "bge-small",
  "usage": { "prompt_tokens": 6, "total_tokens": 6 }
}
```

The example vectors are shortened. Real vectors carry the full model dimension.

## Rerank

`POST /rerank` and `POST /v1/rerank`

Scores documents against a query.

| Field              | Type    | Default  | Meaning                                                     |
| ------------------ | ------- | -------- | ----------------------------------------------------------- |
| `model`            | string  | required | Model name.                                                 |
| `query`            | string  | required | Search query.                                               |
| `documents`        | array   | required | Strings, or objects with a `text` field. Must not be empty. |
| `top_n`            | integer | all      | Number of results to return.                                |
| `return_documents` | boolean | `true`   | Include the document text in each result.                   |

```bash
curl http://localhost:8080/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{"model": "bge-reranker", "query": "capital of France", "documents": ["Paris is in France.", "Bananas are yellow."], "top_n": 1}'
```

```json
{
  "object": "list",
  "results": [
    {
      "index": 0,
      "relevance_score": 0.94,
      "document": { "text": "Paris is in France." }
    }
  ],
  "model": "bge-reranker",
  "usage": { "total_tokens": 14 }
}
```

`document` is absent when `return_documents` is `false`.

## Infill

`POST /v1/infill`

Fills code between a prefix and a suffix. The model tokenizer must define the fill-in-the-middle tokens. Otherwise the server returns `400`.

| Field                                    | Type              | Default           | Meaning                                                         |
| ---------------------------------------- | ----------------- | ----------------- | --------------------------------------------------------------- |
| `model`                                  | string            | required          | Model name.                                                     |
| `prefix`                                 | string            | required          | Text before the cursor.                                         |
| `suffix`                                 | string            | `""`              | Text after the cursor.                                          |
| `max_tokens`                             | integer           | `2048`            | Maximum tokens to generate.                                     |
| `temperature`, `top_p`, `top_k`, `min_p` | number or integer | sampling defaults | See [Sampling fields](#sampling-fields).                        |
| `stream`                                 | boolean           | `false`           | Stream the response as SSE with `text_completion.chunk` events. |
| `stop`                                   | array of strings  | none              | Stop sequences.                                                 |
| `seed`                                   | integer           | none              | Sampling seed.                                                  |
| `keep_alive`                             | string            | none              | See [keep_alive](#keep_alive).                                  |
| `user`                                   | string            | none              | Caller identifier.                                              |

```bash
curl http://localhost:8080/v1/infill \
  -H "Content-Type: application/json" \
  -d '{"model": "codellama-7b", "prefix": "def add(a, b):\n    return ", "suffix": "\n", "max_tokens": 16, "temperature": 0}'
```

```json
{
  "id": "fim-7d8e9f0a-0000-4000-8000-000000000006",
  "object": "text_completion",
  "created": 1767225600,
  "model": "codellama-7b",
  "text": "a + b",
  "usage": {
    "prompt_tokens": 14,
    "completion_tokens": 4,
    "total_tokens": 18,
    "total_duration_ms": 36,
    "prompt_eval_duration_ms": 10,
    "load_duration_ms": 0,
    "tokens_per_second": 111.1
  },
  "finish_reason": "stop"
}
```

The server builds the prompt in prefix, suffix, middle order. The response `text` holds the generated middle.

## Tokenize, detokenize, and apply-template

### POST /tokenize

| Field             | Type             | Default  | Meaning                                                                  |
| ----------------- | ---------------- | -------- | ------------------------------------------------------------------------ |
| `model`           | string           | required | Model name.                                                              |
| `content`         | string           | required | Text to encode.                                                          |
| `allowed_special` | array of strings | none     | Control tokens that `content` encodes as real tokens. Absent means none. |

```bash
curl http://localhost:8080/tokenize \
  -H "Content-Type: application/json" \
  -d '{"model": "llama-3.2-1b", "content": "Hello world"}'
```

```json
{ "tokens": [9906, 1917] }
```

### POST /detokenize

| Field    | Type              | Meaning              |
| -------- | ----------------- | -------------------- |
| `model`  | string            | Model name.          |
| `tokens` | array of integers | Token IDs to decode. |

```bash
curl http://localhost:8080/detokenize \
  -H "Content-Type: application/json" \
  -d '{"model": "llama-3.2-1b", "tokens": [9906, 1917]}'
```

```json
{ "content": "Hello world" }
```

### POST /apply-template

Renders a chat template without running inference.

| Field                   | Type    | Default        | Meaning                             |
| ----------------------- | ------- | -------------- | ----------------------------------- |
| `model`                 | string  | required       | Model name.                         |
| `messages`              | array   | required       | Messages, as in chat completions.   |
| `template`              | string  | model template | Built-in template name or `raw`.    |
| `tools`                 | array   | none           | Tool definitions.                   |
| `add_generation_prompt` | boolean | `true`         | Open the assistant turn at the end. |
| `chat_template_kwargs`  | object  | none           | Extra template variables.           |

```bash
curl http://localhost:8080/apply-template \
  -H "Content-Type: application/json" \
  -d '{"model": "llama-3.2-1b", "messages": [{"role": "user", "content": "Hi"}]}'
```

```json
{
  "prompt": "<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
}
```

## System One decisions

### POST /v1/systemone

Answers typed questions about one state with a System One decision model: Jebadiah, the Mapika decider, Kev, or Clef. Jebadiah and the decider read one label token per option. Kev reads a pointer head: the decide token's query against each option's closing-token key. Clef reads a joint-schema head over every hidden row of the record and scores all questions together. No model generates. Its other routes keep working on the same weights. For setup, families, limits and the tested matrix, see [decision-models.md](decision-models.md).

```json
{
  "model": "decider-4b",
  "state": {"ticket": {"subject": "Invoice does not match"}},
  "questions": {
    "route": {"type": "choice", "instructions": "Which team takes this?",
              "criteria": {"billing": "a charge or refund", "support": "a product question"}},
    "blocked": {"type": "noul", "instructions": "The customer is blocked."},
    "urgency": {"type": "score", "instructions": "How urgent is it?",
                "criteria": ["not urgent", "low", "medium", "high"]}
  }
}
```

- `model`: unset takes the start model (`--model`). A LoRA variant `<model>:<name>` answers on the variant's model.
- `lora_adapter`: a registered adapter of `model`. The request runs on that variant, as in [LoRA adapters](#lora-adapters). An unknown adapter is a `404`. A variant detects its family on its base's files, with a sidecar in the adapter directory taking precedence over the base's own.
- `questions`: answered in request order. Unknown fields are ignored. Each family's own fields apply: decider `independent`, `isolated`, `neutralize_none`, `max_state_tokens`, `layout`; Jebadiah `max_tokens`, `order`.
- `calibration: "raw"`: temperature 1 instead of the model's fitted temperatures.

Each answer has the shape the family's own server returns.

| Type     | Decider (4 digits, `score` 2)                                                             | Jebadiah (6 digits)                                     |
| -------- | ----------------------------------------------------------------------------------------- | ------------------------------------------------------- |
| `choice` | `choice`, `confidence`, `x_p_max`, `certainty`, `probabilities`                           | `choice`, `confidence`, `probabilities`                 |
| `noul`   | `noul`: P(true)                                                                           | `noul`: P(true)                                         |
| `score`  | `score`, `confidence` (level distance), `x_p_max`, `certainty`, `legend`, `probabilities` | `score`, `confidence` (chance-corrected), `legend`, `probabilities` |

An isolated decider Score answer adds `level_fit` and `fit_mass`. The response also carries `model`, `usage` (`input_tokens` with the shared prefix counted once, `output_tokens` 0, and `cached_tokens` and `cached_input_tokens`, the prompt tokens a kept prefix state saved), `latency_ms`, `calibration` (`applied`, `temperatures`, `source`), and `warnings`.

| Status | `code`                 | When                                                             |
| ------ | ---------------------- | ---------------------------------------------------------------- |
| `400`  | `not_a_decision_model` | The model is not a decision model, or takes no LoRA adapter      |
| `404`  | `model_not_found`      | No model or LoRA adapter has that name                           |
| `413`  | `request_too_large`    | Over `inference.decision.max_rows`, `max_row_tokens` or `max_request_tokens` |
| `422`  | `invalid_request`      | Bad JSON, a question the family refuses, a state over the family's cap, `model` and `lora_adapter` naming different adapters, a LoRA adapter that does not load |
| `503`  | `queue_full`           | Over `inference.decision.max_queue_rows`. Retry after `retry-after` |
| `503`  | `model_unavailable`    | The model unloaded or its worker stopped. Send the request again |
| `500`  | `internal_error`       | The model did not load, its sidecars did not read, or the run failed |

The family comes from `--decision-family`, then a sidecar (`decider_config.json`: decider; `prompt_contract.json` or `jebadiah.json`: Jebadiah) in the model directory or beside the `.gguf`, then a GGUF `general.basename` of `decider` or `jebadiah` tagged `system-one` or `decision-model`. A `.gguf` with no sidecar takes one from `--decision-config`. Without it, answers are uncalibrated and `warnings` says so. A Kev directory is always Kev: see [Kev models](#kev-models). A checkpoint with `joint_head_config.json` and `joint_head.safetensors` beside its weights is Clef: see [Clef models](#clef-models).

#### Prefix-state cache

Requests about one state often differ only in their questions. Each decision model's worker keeps, on the device, the model's state after a request's state prefix. A later request about the same state reads it back and runs only its questions.

- Key: the loaded weights, the family, and the prefix token ids. A LoRA or Kev variant runs its own weights, so variants never share a state. A hit needs the same ids up to the state's end: the same state, and the same request fields that shape the state block, such as decider `max_state_tokens`.
- Prefix: with the cache on, a request whose state takes at least `shared_min_tokens` tokens plans its prefix at the family's state boundary, a one-question request included. Such a request runs alone and never merges. Decider: the chat head and the `Context:` block. Jebadiah: the chat head and the user message up to `QUESTION:`. Kev: the state delimiter and the state.
- Clef keeps no state: its head reads every row of the record.
- Size: `inference.decision.prefix_cache_mb` (`--decision-prefix-cache-mb`), `2048` MiB per model by default. `0` turns the cache off, and requests plan as they did before it.
- Memory: kept states count against `inference.decision.lane_budget_mb`. Before a run, the worker drops the least recently used states until the kept states, the run's own state and its largest pass fit the budget. It never drops the state the run reads. A full cache drops its least recently used state first.
- Unload: when the model unloads (eviction, keep-alive, unload), its worker drops every state within one second.
- Answers: a hit gives the answers of a miss, since both runs read the same state.
- Cancel: a prefix that fails, or whose request is cancelled before it runs, keeps nothing. A prefix that ran is kept even when its request is cancelled later, so a retry finds it.
- Usage: `cached_tokens` and `cached_input_tokens` count the prefix tokens a hit saved. Both are 0 on a miss and with the cache off. Kev responses carry Kev's own `usage` fields only.
- Reports: `GET /v1/models` adds `decision.prefix_cache` while the worker runs (see [GET /v1/models](#get-v1models)). Metrics, by `model`: `blazr_decision_prefix_cache_hits_total`, `blazr_decision_prefix_cache_misses_total`, `blazr_decision_prefix_cache_evictions_total`, and the gauge `blazr_decision_prefix_cache_bytes`.

#### Kev models

A Kev directory holds a PEFT LoRA adapter (`adapter_config.json`, `adapter_model.safetensors`) and a pointer head (`head.pt`), and no base weights. Put it in the model directory and request it by its directory name, such as `kev-4b`.

- Base: `--decision-base <path|name>` (`inference.decision.base`), else the adapter's `base_model_name_or_path`. That name is looked up in the model directory by its last path part, in any case (`Qwen/Qwen3.5-4B-Base` finds `qwen3.5-4b-base`), then in Hugging Face hub layout (`models--Qwen--Qwen3.5-4B-Base/snapshots/<rev>`) in the model directory and in `$HF_HUB_CACHE` and `$HF_HOME/hub`, the snapshot of Kev's recorded `base_revision` first. Nothing downloads. No base found is a `404` that names `--decision-base`.
- Loading: the base loads once under its own name, and the Kev model is the LoRA variant of it under the Kev name, the adapter attached unmerged. Requests for the base by name keep the plain weights. `GET /v1/lora` lists the Kev model.
- Prompt: the base's `tokenizer.json` encodes it, as Kev does. Each question runs as its own row: the state, then the question's branch. Caller text never forms a delimiter token.
- Limits: at most 255 Choice options or Score levels. A state over 65,536 tokens (its delimiter included) is a `422`, unless `--decision-truncate-states` (`inference.decision.truncate_states`) reads its first 65,536 tokens. A row over 73,728 tokens is a `422`.
- Temperature: `head.pt`'s one fitted temperature for every type. `blazr_calibration.json` replaces it per type.
- `/v1/chat/completions` on the Kev name runs the base with the adapter attached. The output is base-model text: Kev never trained a generation head.

Answers follow the Kev reference server, every value rounded to 4 digits:

| Type     | Fields                                                                                                   |
| -------- | -------------------------------------------------------------------------------------------------------- |
| `noul`   | `noul`: P(yes)                                                                                            |
| `choice` | `choice` (first most likely key), `confidence` (chance-corrected), `probabilities`                       |
| `score`  | `score` (expected level index), `legend`, `probabilities` by level index, `confidence` (level distance) |

A Score question with one level answers `score` 0 and `confidence` 1.

```json
{
  "model": "kev-4b",
  "answers": {
    "route": {"type": "choice", "choice": "billing", "confidence": 0.8649,
              "probabilities": {"billing": 0.8987, "support": 0.0376, "sales": 0.0624, "security": 0.0013}},
    "blocked": {"type": "noul", "noul": 0.9684},
    "urgency": {"type": "score", "score": 3.2632,
                "legend": {"0": "not urgent at all", "1": "low", "2": "medium", "3": "high", "4": "critical, act now"},
                "probabilities": {"0": 0.014, "1": 0.018, "2": 0.1519, "3": 0.3229, "4": 0.4932},
                "confidence": 0.386}
  },
  "usage": {"input_tokens": 177, "output_tokens": 223},
  "latency_ms": "<milliseconds>",
  "calibration": {"applied": true, "source": "head.pt",
                  "temperatures": {"choice": 2.406050072164233, "noul": 2.406050072164233, "score": 2.406050072164233}},
  "warnings": []
}
```

- `usage.input_tokens`: the state once, then every question's branch. `usage.output_tokens`: the tokens of the answers serialized as Python's `json.dumps` writes them.
- With `--decision-truncate-states`, `usage` adds `state_tokens` and `state_tokens_used`, and the response adds `truncated`.
- `latency_ms` is a number: milliseconds from the request's arrival to its answers. `calibration` and `warnings` are blazr's fields. Kev's clients ignore them.

#### Clef models

A Clef directory (Cloudflare's Clef and Clef-Flash) is an ordinary Hugging Face Qwen3.5 checkpoint (`Qwen3_5ForConditionalGeneration`, untied `lm_head`) with a joint-schema head beside it: `joint_head_config.json` and `joint_head.safetensors`. Put it in the model directory and request it by its directory name, such as `clef-flash`. `--decision-family clef` names a directory as Clef; `--decision-config <dir>/joint_head_config.json` points at a head in another directory.

- Backbone: the full fine-tuned weights load through blazr's SafeTensors loader, in the dtype blazr picks for any model: `--dtype`, else the checkpoint's `bfloat16`. Only the shards `model.safetensors.index.json` names load, and the vision tower stays on disk. Clef-Flash's text backbone is 9.0B parameters: 16.7 GiB in BF16, 34 GiB in F32. It must fit one device: blazr has no layer offloading for a server model, so a 12 GB GPU does not hold it. On the CPU it runs in BF16 or F32 with that much free RAM. A quantized GGUF of the backbone is unconfirmed: no Clef GGUF is published, and none has been tested.
- Head: boostr's `JointSchemaHead` in F32, every head weight cast once at load. The reference runs the head in BF16. On the same hidden rows the two differ by about 0.002 in a probability.
- Prompt: the reference layout. A ChatML system and user turn hold the state and a `SCHEMA FIELDS` block that lists every question with its `ID`, `TYPE`, `INSTRUCTION` and `OPTION n` lines. The assistant turn holds an empty `<think>` block and `JOINT SCHEMA DECISIONS:`. The chat template is not used. A state, instruction or option that is not a string is written as compact JSON with sorted keys. Each piece is encoded on its own, as the reference encodes it.
- Options in the head: `noul` is `true` then `false`; `choice` is the criteria keys in code-point order; `score` is the levels in list order. A one-option `choice` or `score` is accepted. A `noul` field's `criteria` may describe `true` and `false`; other keys are ignored.
- Limits: one record of at most 16,384 tokens. The state is cut at the token level to fit, and `warnings` says so. A schema that leaves no room is a `422`: `schema requires N tokens before state; maximum is 16384`. With `--decision-max-row-tokens` below 16,384, a longer record is a `413`.
- Each request runs alone: the head reads every row of the record, so records never merge.
- Control-token text in a request (`<|im_end|>`, `<think>`) stays text. The reference turns it into control tokens, which lets a state close its turn. blazr does not, so such a request gets other ids than the reference gives it. Any other request gets the reference's ids.
- No temperature: the probabilities are a plain softmax of the head's logits. `blazr decision calibrate` refuses a Clef model, and `blazr_calibration.json` is not read for it.

Errors use the reference's words: `model and state are required`, `at least one question is required`, `<id>: type must be noul, choice, or score`, `<id>: criteria must not be empty`. blazr also refuses criteria of a shape the release cannot read: a `choice` list, a `score` object, a `noul` list.

Answers follow the Clef reference answer shape, every value rounded to 4 digits:

| Type     | Fields                                                                                                                       |
| -------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `noul`   | `noul`: P(true)                                                                                                              |
| `choice` | `choice` (first most likely key in the order the request wrote them), `confidence` (its probability), `probabilities` in request order |
| `score`  | `score` (expected level index), `confidence` (largest level probability), `legend` (criteria items as sent), `probabilities` by level index |

```json
{
  "model": "clef-flash",
  "answers": {
    "route": {"type": "choice", "choice": "billing", "confidence": 0.9183,
              "probabilities": {"sales": 0.0708, "billing": 0.9183, "support": 0.0066, "security": 0.0043}},
    "blocked": {"type": "noul", "noul": 0.9247},
    "urgency": {"type": "score", "score": 3.055, "confidence": 0.7762,
                "legend": {"0": "not urgent at all", "1": "low", "2": "medium", "3": "high", "4": "critical, act now"},
                "probabilities": {"0": 0.0134, "1": 0.0123, "2": 0.0392, "3": 0.7762, "4": 0.1589}}
  },
  "usage": {"input_tokens": 495, "output_tokens": 0, "cached_tokens": 0, "cached_input_tokens": 0},
  "latency_ms": "<milliseconds>",
  "calibration": {"applied": false, "temperatures": null, "source": null},
  "warnings": []
}
```

`usage.input_tokens` is the record's length. `latency_ms`, `calibration`, `warnings`, `usage.cached_tokens` and `usage.cached_input_tokens` are blazr's fields. The last two are always 0 for Clef. blazr reads Clef requests as text only: a non-empty `images` or `videos` field is a `422`.

#### Fitted temperatures

`blazr decision calibrate` fits one temperature per answer type on the user's labelled data and writes `blazr_calibration.json` to the sidecar directory: the model directory, beside a bare `.gguf`, or beside `--decision-config`. Each type that file sets replaces the vendor's temperature (`decider_config.json` `temperature_by_type`, Jebadiah `temperatures.json`). A type it lacks keeps the vendor's. The response's `calibration.source` is then `blazr_calibration.json`. A file with the wrong `schema` or `family`, a bad `fitted_at`, an unknown type, or a temperature outside `[0.05, 100]` fails the model's load with the file and field named. A running model reads the file again only when it reloads.

```bash
blazr decision calibrate --model decider-4b --labels labels.jsonl [--min-rows 50] [--out FILE] [--dry-run]
```

Each line of the label file is one of:

- a labelled request: `{"state": ..., "questions": {...}, "labels": {"route": "billing", "blocked": true, "urgency": 2}}`. Any request field of the family applies (`isolated`, `independent`, ...). The request runs at temperature 1. A choice gold is the option key, a noul gold `true` or `false`, and a score gold the level index or the level as the request spells it (decider: the key of a `{level number: description}` map, else the level text; Jebadiah: the level name). Questions without a label are skipped.
- a precomputed record, in the Mapika decider's reference calibration format: `{"type": "choice" | "noul" | "score", "logits": [...], "gold": 0}` or `{"type": "score", "level_logits": [[no, yes], ...], "gold": 0}`. `probs` and `level_probs` stand in as their logarithms, so a 0 is refused.

A type with fewer than `--min-rows` answers is not fitted. Score pools listed and isolated answers into one fit.

```json
{
  "schema": "blazr.decision.calibration.v1",
  "family": "decider",
  "fitted_at": "2026-10-13",
  "model": "decider-4b",
  "temperatures": {"choice": 1.2873, "score": 1.4410},
  "fits": {
    "choice": {"n": 412, "nll_before": 0.4123, "nll_after": 0.3874, "t": 1.2873, "outcome": "converged"},
    "score": {"n": 180, "nll_before": 0.9911, "nll_after": 0.9532, "t": 1.4410, "outcome": "converged"}
  },
  "source": "blazr decision calibrate"
}
```

## Models

### GET /v1/models

Lists text models, registered LoRA variants, and resident vision, ASR, and TTS models. A text model wins a name collision. A Kev model is listed once, with its `lora` object once it loaded. A decision model's entry adds a `decision` object, read from its sidecars and GGUF header without loading weights: `family` (`jebadiah`, `decider`, `kev` or `clef`), `readout` (`label_token`, `pointer` or `joint_schema`), `detected_by`, `layout`, `max_options`, `max_state_tokens` (decider, Kev) and `max_prompt_tokens` (Jebadiah; Kev's row limit; Clef's record limit, `16384`), `context_length`, `prompt_contract`, `calibration`, `license`, and `base_model`. Kev adds `base_path`, `adapter_rank` and `temperature`. Clef adds `head_width`, `head_hidden_size` and `head_dtype` (`f32`). While the model's decision worker runs, `prefix_cache` reports its [prefix-state cache](#prefix-state-cache): `enabled`, `capacity_mb`, `bytes`, `entries`, `hits`, `misses` and `evictions`. When `blazr_calibration.json` sets a type, `calibration` adds `fitted_at` and `sources`, the file of each type's temperature. A LoRA variant's entry has the id `<model>:<name>` and adds a `lora` object, the entry shape of [GET /v1/lora](#get-v1lora). A resident vision, ASR, or TTS entry adds `kind` (`vision`, `asr` or `tts`).

An id can hold a slash: `<directory>/<file>`.

The list leaves out each file a load refuses: a speech or vision checkpoint, a flat `mmproj*` file, a refused architecture, a GGUF file with no vocabulary, and a checkpoint with no tokenizer. A file with tensor or tokenizer bytes that do not read stays listed, and its request returns `500` with no eviction. A start model outside the model directory is listed under its file name, or under the `--model` value when an entry of the directory holds that file name.

A request's `model` resolves inside the model directory: `<name>`, `<name>.safetensors`, `<name>.gguf`, then `<name>/model.safetensors`. A name with `..`, a root, or a leading `.` returns `404`, whether or not the target exists. Only the exact `--model` value can be a path. A name for the file of a loaded model reaches that model and its batching scheduler. A name for a speech or vision checkpoint, or for a flat `mmproj*` file, returns `400` with code `model_not_loadable`. None of these refusals evict a loaded model.

```bash
curl http://localhost:8080/v1/models
```

```json
{
  "object": "list",
  "data": [
    {
      "id": "llama-3.2-1b",
      "object": "model",
      "created": 0,
      "owned_by": "local"
    }
  ]
}
```

### GET /v1/models/{model_id}

Returns one model in the same entry shape. Returns `404` when the model is not listed. An id can hold a slash: `<directory>/<file>`. It resolves by the rule in [GET /v1/models](#get-v1models).

## Inference slots

Slots reserve an inference context for a model.

### POST /api/slots

| Field   | Type   | Meaning     |
| ------- | ------ | ----------- |
| `model` | string | Model name. |

Returns `201` with the slot. Returns `503` with type `slot_allocation_failed` when allocation fails.

```bash
curl http://localhost:8080/api/slots \
  -H "Content-Type: application/json" \
  -d '{"model": "llama-3.2-1b"}'
```

```json
{ "id": "slot-1", "model": "llama-3.2-1b", "status": "active" }
```

### GET /api/slots

Returns an array of slots. Each entry has `id`, `model`, `total_tokens`, and `idle_seconds`.

### DELETE /api/slots/{slot_id}

Frees the slot. Returns `204` with no body. Returns `404` with type `slot_not_found` when the slot does not exist.

## LoRA adapters

Adapters use the Hugging Face PEFT format. An adapter applies at load time as a variant of a loaded base model, named `<model>:<name>`:

- The variant shares the base weights. The adapter attaches unmerged, and the base stays unchanged and keeps serving as `<model>`.
- Each variant has its own executor, so its own KV cache. Every variant costs KV memory.
- Per-request switching means choosing the variant: `model: "<model>:<name>"`, or `lora_adapter: "<name>"` with `model: "<model>"`. When both name an adapter, they must name the same one (`400` otherwise). An unknown adapter is a `404` with type `lora_not_found`, never the base model. A request without `lora_adapter` takes `generation.lora_adapter`, unless `model` names a variant.
- Adapters do not stack: a variant takes no second adapter.
- Only `qwen35` models take an adapter. Another base model is a `400` with the reason.
- `serve --lora <dir>[=<name>]` (repeatable) or `inference.lora` builds variants of the start model at start. With `inference.data_parallel` above `1`, the start model takes no adapter.
- A variant runs one sequence at a time, with no batching engine, as any model other than the start model does.
- Eviction and `keep_alive` drop a variant like any model, and its registration stays: its next request builds it again from the base. Dropping a base drops its variants first. `DELETE /api/delete` of a base model also unregisters its variants.
- `/v1/chat/completions`, `/v1/completions`, `/v1/responses` and `/v1/systemone` take `lora_adapter`. Every route that takes `model` takes a variant id.
- A VoxCPM2 TTS bundle's `adapters/<one>.safetensors` is a separate path, folded into that bundle at load. These routes do not apply to it.

### POST /v1/lora

Registers the adapter as the variant `<model>:<name>` and builds it. `model` loads first when it is not loaded. A variant of the same name is replaced.

| Field   | Type   | Meaning                                                                          |
| ------- | ------ | -------------------------------------------------------------------------------- |
| `model` | string | Base model name.                                                                 |
| `name`  | string | Adapter name: 1 to 64 letters, digits, `-`, `_` or `.`. Use it as `lora_adapter`. |
| `path`  | string | Adapter directory, or an `adapter_model.safetensors` file, inside the model directory: relative to it, or absolute under it. Any other path returns `400`. `--lora` at startup takes any path. |

The adapter needs `adapter_config.json` beside its weights, with `r` and `lora_alpha` set. `use_rslora`, `rank_pattern` and `alpha_pattern` apply per module. The load fails on any of these:

- Weights only in `adapter_model.bin`.
- `use_dora`, `fan_in_fan_out`, `lora_bias` or `use_qalora` set to `true`.
- A non-empty `modules_to_save` or `target_parameters`.
- `alora_invocation_tokens`, `trainable_token_indices` or `layer_replication` set.
- A `lora_A` without its `lora_B`, or the reverse.
- A factor rank that differs from `r` or its `rank_pattern` entry.
- A tensor that is not a `lora_A` or `lora_B` weight under `model.layers.N` or `model.language_model.layers.N`.
- A module that matches no projection of the base, or a factor shape that does not fit its projection.

```bash
curl http://localhost:8080/v1/lora \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen3.5-4b", "name": "sql", "path": "/adapters/sql"}'
```

```json
{ "status": "ok", "model": "qwen3.5-4b", "adapter": "sql", "id": "qwen3.5-4b:sql", "rank": 16, "adapted_modules": 248 }
```

| Status | Type                    | When                                                                                   |
| ------ | ----------------------- | -------------------------------------------------------------------------------------- |
| `400`  | `invalid_request_error` | Bad adapter name, a base that is not `qwen35`, a base that is a variant, data-parallel |
| `404`  | `invalid_request_error` | No model has that name                                                                 |
| `422`  | `lora_load_error`       | The adapter does not load or does not fit the base. The message names the cause.      |
| `500`  | `server_error`          | The base model does not load                                                           |

### GET /v1/lora

Lists the registered variants. The query parameter `model` filters to one base model. Loads nothing. `loaded` is false for a variant evicted since: its next request builds it again.

```bash
curl "http://localhost:8080/v1/lora?model=qwen3.5-4b"
```

```json
{
  "model": "qwen3.5-4b",
  "adapters": [
    { "id": "qwen3.5-4b:sql", "name": "sql", "base": "qwen3.5-4b", "path": "/adapters/sql",
      "rank": 16, "adapted_modules": 248, "loaded": true }
  ]
}
```

### DELETE /v1/lora/{name}

Requires the query parameter `model`. Unregisters the variant `<model>:<name>` and drops its executor. Returns `204` on success. Returns `404` with type `lora_not_found` when no such variant is registered.

```bash
curl -X DELETE "http://localhost:8080/v1/lora/sql?model=qwen3.5-4b"
```

## Ollama API

`/api/chat`, `/api/generate`, `/api/embed` and `/api/embeddings` follow the Ollama API. They run on the same pipeline as `/v1/chat/completions`, so its checks, templates, tools, constraints and media apply.

- `stream` defaults to `true`. A stream is `application/x-ndjson`: one JSON object per line, no `data:` prefix, no `[DONE]`.
- Every duration is in nanoseconds.
- `model` echoes the name the request sent. A trailing `:latest` is cut when only the cut name is a known model. `<model>:<adapter>` still selects a LoRA variant. `/api/show`, `/api/delete` and `/api/copy` resolve names the same way, and `/api/show` and `/api/delete` take `model` or `name`.
- An error is `{"error": "..."}` under the HTTP status. An unknown model is `404` with `model '<name>' not found`. A `503` keeps its `retry-after`.
- An error mid-stream ends the stream with one `{"error": "..."}` line. No done object follows, and a tool call that has not closed is dropped.

### POST /api/chat

| Field        | Type                 | Meaning                                                                       |
| ------------ | -------------------- | ----------------------------------------------------------------------------- |
| `model`      | string               | Model name.                                                                   |
| `messages`   | array                | `role`, `content`, `images` (base64), `tool_calls`, `tool_name`, `thinking`.   |
| `tools`      | array                | Tool definitions in the OpenAI shape.                                         |
| `format`     | `"json"` or object   | JSON mode, or a JSON schema the output follows.                               |
| `options`    | object               | Sampling options. See [Options](#options).                                    |
| `stream`     | bool                 | Default `true`.                                                               |
| `think`      | bool or string       | `true`/`false`, or an effort `low`, `medium`, `high` that also turns it on.    |
| `keep_alive` | string or number     | See [keep_alive](#keep_alive).                                                |

- An image's type is read from its first bytes: PNG, JPEG, WebP or GIF. Another type is a `400`.
- An assistant `tool_calls` entry takes `function.name` and `function.arguments` as a JSON object. A `tool` message answers the earliest open call to its `tool_name`.
- Reasoning always goes in `message.thinking`, never in `content`.
- An empty `messages` loads the model and returns `done_reason` `load`. With `keep_alive` zero it unloads the model and returns `done_reason` `unload`.

```json
{"model":"llama3:latest","created_at":"2026-01-01T00:00:00.000000000Z","message":{"role":"assistant","content":"Hel"},"done":false}
{"model":"llama3:latest","created_at":"2026-01-01T00:00:00.100000000Z","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop","total_duration":0,"load_duration":0,"prompt_eval_count":0,"prompt_eval_duration":0,"eval_count":0,"eval_duration":0}
```

- A chunk carries `message.content`, and `message.thinking` when the piece holds reasoning.
- A tool call goes out whole, once it closes, as `message.tool_calls: [{"function": {"name": "...", "arguments": {...}}}]`. Arguments that are not valid JSON stay a string.
- The done object has empty output, `done_reason` `stop` or `length`, and the counts and durations. A reply with a tool call is `stop`.
- `prompt_eval_duration` is the time to the first token. `eval_duration` is the rest of the generation.
- With `stream` false, the reply is the done object with the full `message`.

```bash
curl http://localhost:8080/api/chat \
  -H "Content-Type: application/json" \
  -d '{"model": "llama3", "messages": [{"role": "user", "content": "Hi"}], "stream": false}'
```

### POST /api/generate

| Field      | Type            | Meaning                                                                           |
| ---------- | --------------- | --------------------------------------------------------------------------------- |
| `prompt`   | string          | The user turn. Empty or absent loads or unloads the model, as `/api/chat` does.   |
| `suffix`   | string          | The code after the gap: a fill-in-the-middle prompt, as `/v1/infill` builds.       |
| `system`   | string          | System turn.                                                                      |
| `template` | string          | A built-in chat template name. Go templates are a `400`.                          |
| `context`  | array of ints   | The `context` of an earlier reply.                                                |
| `raw`      | bool            | Send the prompt without a template.                                               |
| `images`   | array           | Base64 images, on the user turn.                                                  |

`model`, `format`, `options`, `think`, `keep_alive` and `stream` act as on `/api/chat`.

- A chunk carries `response`, and `thinking` when the piece holds reasoning.
- `suffix` needs a tokenizer with `<|fim_prefix|>`, `<|fim_suffix|>` and `<|fim_middle|>`, else `400`. It cannot combine with `raw`.
- The done object of a request without `raw` or `suffix` carries `context`: the prompt ids, then the generated text encoded again as ordinary text. It approximates the model's own ids, because a second encode can split the text differently. `context` is deprecated in Ollama.

### POST /api/embed

| Field        | Type               | Meaning                                                                         |
| ------------ | ------------------ | ------------------------------------------------------------------------------- |
| `input`      | string or array    | The texts to embed. An empty array returns `{"model": "...", "embeddings": []}`. |
| `truncate`   | bool               | Default `true`: cut a text to the model's context length.                       |
| `dimensions` | int                | Keep the first values only. Quality holds only for Matryoshka-trained models.    |

`model`, `options` and `keep_alive` act as on `/api/chat`. Embeddings take no options: each key is ignored.

- Each vector is the mean of the token states, L2-normalized.
- With `truncate` false, a text over the context length is a `400`. A model that reports no context length embeds the whole text.
- The reply is `{"model", "embeddings", "total_duration", "load_duration", "prompt_eval_count"}`.

### POST /api/embeddings

The legacy form: `{"model", "prompt", "options", "keep_alive"}` returns `{"embedding": [...]}`. An empty prompt returns an empty vector. The vector is L2-normalized, where Ollama returns it unnormalized.

### Options

| Option                                                             | Maps to                                                          |
| ------------------------------------------------------------------ | ---------------------------------------------------------------- |
| `temperature`, `top_p`, `top_k`, `min_p`, `typical_p`               | The sampling field of the same name.                             |
| `repeat_penalty`, `presence_penalty`, `frequency_penalty`           | The sampling field of the same name.                             |
| `mirostat`, `mirostat_tau`, `mirostat_eta`                         | The sampling field of the same name.                             |
| `stop`                                                             | `stop`: a string or up to four.                                  |
| `seed`                                                             | `seed`. A negative seed draws a random one.                      |
| `num_predict`                                                      | `max_tokens`. `-1` and `-2` take the config default. `0` is a `400`. |
| `repeat_last_n`                                                    | `repeat_last_n`. `-1` covers the whole history. `0` turns the repeat, presence and frequency penalties off. |
| `num_ctx`                                                          | A `400` above the model's context length. Otherwise ignored: the context size is set at load. |

Every other option is ignored, such as `num_keep`, `tfs_z`, `penalize_newline`, `num_batch`, `num_gpu`, `main_gpu`, `num_thread` and `use_mmap`.

## Model management

These routes follow the Ollama API shape. They act on local model directories. Example values are illustrative.

### GET /api/tags

Lists local text models with their metadata.

```json
{
  "models": [
    {
      "name": "llama-3.2-1b",
      "model": "llama-3.2-1b",
      "modified_at": "2026-10-01T12:00:00Z",
      "size": 2471645184,
      "details": {
        "format": "safetensors",
        "family": "llama",
        "parameter_size": "",
        "quantization_level": ""
      }
    }
  ]
}
```

```bash
curl http://localhost:8080/api/tags
```

### POST /api/show

| Field  | Type   | Meaning     |
| ------ | ------ | ----------- |
| `name` | string | Model name. |

Returns the model template, parameters, and details. `modelfile` is always an empty string. `parameters` lists `num_ctx` from the model config. Returns `404` when the model is not found.

```bash
curl http://localhost:8080/api/show \
  -H "Content-Type: application/json" \
  -d '{"name": "llama-3.2-1b"}'
```

```json
{
  "modelfile": "",
  "parameters": "num_ctx 4096\ntemperature 1.0\ntop_p 1.0",
  "template": "...",
  "details": {
    "format": "",
    "family": "llama",
    "parameter_size": "",
    "quantization_level": ""
  },
  "model_info": {
    "model_type": "llama",
    "vocab_size": 128256,
    "hidden_size": 2048,
    "num_layers": 16,
    "max_seq_len": 131072
  }
}
```

The `template` value is a description of the chat template.

### GET /api/ps

Lists models loaded now.

```json
{
  "models": [
    {
      "name": "llama-3.2-1b",
      "model": "llama-3.2-1b",
      "size": 2471645184,
      "expires_at": "...",
      "size_vram": 0,
      "details": {
        "format": "",
        "family": "llama",
        "parameter_size": "",
        "quantization_level": ""
      }
    }
  ]
}
```

```bash
curl http://localhost:8080/api/ps
```

### DELETE /api/delete

| Field  | Type   | Meaning     |
| ------ | ------ | ----------- |
| `name` | string | Model name. |

Unloads the model and its LoRA variants, then removes its file or directory and unregisters the variants. Returns `200` with no body. Returns `404` with `{"error": "model '<name>' not found"}` when the model is not found.

```bash
curl -X DELETE http://localhost:8080/api/delete \
  -H "Content-Type: application/json" \
  -d '{"name": "old-model"}'
```

### POST /api/copy

| Field         | Type   | Meaning                                       |
| ------------- | ------ | --------------------------------------------- |
| `source`      | string | Model name to copy.                           |
| `destination` | string | One plain name for the copy, with no directory. Created beside the source. A copy of a file keeps the source extension. |

Returns `200` with no body. Returns `400` when the destination is anything but one plain name. Returns `409` when the destination exists. Returns `404` when the source is not found.

```bash
curl http://localhost:8080/api/copy \
  -H "Content-Type: application/json" \
  -d '{"source": "llama-3.2-1b", "destination": "llama-copy"}'
```

### POST /api/pull

| Field  | Type   | Meaning                                       |
| ------ | ------ | --------------------------------------------- |
| `name` | string | Hugging Face repository, such as `org/model`. |

Downloads the model into `<model_dir>/<model-name>`. The server resolves `model_dir` from `BLAZR_MODEL_DIR`, then the `model_dir` config key, then `./models`. The response is `application/x-ndjson`, one JSON object per line.

```json
{"status":"pulling config.json"}
{"status":"downloaded config.json"}
{"status":"success"}
```

- Files: the server reads the repo's file list. It fetches the configs and tokenizer files the repo holds, then `model.safetensors`, the shards of `model.safetensors.index.json`, or the repo's one `.gguf` file.
- Errors: the first error emits one `{"error": "..."}` line and ends the stream with no `success` line. A failed download, a repo with no weights, a repo with several GGUF files, and offline mode (`HF_HUB_OFFLINE`) are errors.
- Several GGUF files: pull one with `blazr pull <repo> --file <name>`.

```bash
curl http://localhost:8080/api/pull \
  -H "Content-Type: application/json" \
  -d '{"name": "org/model"}'
```

## Audio

These routes exist only in a build with the `audio` feature.

### POST /v1/audio/speech

Synthesizes speech from text. Returns audio bytes.

| Field             | Type    | Default       | Meaning                                               |
| ----------------- | ------- | ------------- | ----------------------------------------------------- |
| `model`           | string  | required      | Loaded TTS model name.                                |
| `input`           | string  | required      | Text to speak. Must not be empty.                     |
| `voice`           | string  | model default | Voice ID. Unknown IDs return `400`.                   |
| `response_format` | string  | `wav`         | `wav`, `pcm`, `f32`, `mp3`, `opus`, `aac`, or `flac`. |
| `speed`           | number  | `1.0`         | Range `0.25` to `4.0`.                                |
| `stream`          | boolean | `false`       | Stream the audio as it renders.                       |

Only `wav`, `pcm`, and `f32` encode natively. Other formats return `501`.

The model default voice is `zero-shot` on VoxCPM2 and `alloy` on Kokoro.

With `stream` set, the body begins with a WAV header that has unknown-length size fields. For `pcm` it has no header. Sample chunks follow. Errors before the first chunk return the same status as the buffered path. An engine error after the first chunk ends the connection early.

```bash
curl http://localhost:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model": "kokoro", "input": "Hello from blazr.", "voice": "alloy", "response_format": "wav"}' \
  --output speech.wav
```

### POST /v1/audio/transcriptions

Transcribes speech. The request is `multipart/form-data`.

| Field                       | Type   | Default   | Meaning                                          |
| --------------------------- | ------ | --------- | ------------------------------------------------ |
| `file`                      | file   | required  | Audio file. Must not be empty. Limit 25 MB.      |
| `model`                     | string | required  | Loaded ASR model name.                           |
| `language`                  | string | detected  | Language code. Detected when omitted.            |
| `response_format`           | string | `json`    | `json`, `text`, `verbose_json`, `vtt`, or `srt`. |
| `temperature`               | number | none      | Range `0.0` to `1.0`.                            |
| `timestamp_granularities[]` | string | `segment` | `segment` or `word`. One field per value.        |
| `task`                      | string | none      | `translate` switches to translation.             |

The whole request body counts against `server.max_body_size`, 10 MB by default. A file near 10 MB needs a higher limit, because the form adds its own bytes. A 25 MB file needs `max_body_size` of at least `26214400` plus about 1 KB.

A body over `max_body_size` returns `413` with code `request_too_large`. The message names the limit. A form that fails to read returns the read error, never a missing-field error.

The server reads audio of any length the way `blazr transcribe` does:
- It cuts the audio in silences into pieces of at most 20 s, and reads each piece alone.
- It drops words heard in silence, collapses repeated phrases, and fits word times to the sound.
- Each segment is one piece that holds words. Its `start` and `end` are the piece's bounds.
- `text` joins the words with spaces. For `zh`, `ja`, `th`, `lo`, `my` and `yue` it joins them with none.

Reading needs word times. A checkpoint with no `alignment_heads` returns each piece's text, untimed.

```bash
curl http://localhost:8080/v1/audio/transcriptions \
  -F "file=@meeting.wav" \
  -F "model=whisper-small" \
  -F "response_format=verbose_json" \
  -F "timestamp_granularities[]=segment"
```

```json
{
  "text": "Welcome to the meeting.",
  "language": "en",
  "duration": 2.4,
  "segments": [
    { "id": 0, "start": 0.0, "end": 2.4, "text": "Welcome to the meeting." }
  ]
}
```

`json` returns only `{"text": "..."}`. `text`, `vtt`, and `srt` return plain text bodies. `words` appears in `verbose_json` when `timestamp_granularities[]` includes `word`.

### POST /v1/audio/translations

Same fields as transcriptions. This route translates the speech to English. The fields `task` and `timestamp_granularities[]` do not apply.

### GET /v1/audio/voices

| Query parameter | Required | Meaning                |
| --------------- | -------- | ---------------------- |
| `model`         | yes      | Loaded TTS model name. |

```bash
curl "http://localhost:8080/v1/audio/voices?model=kokoro"
```

```json
{
  "object": "list",
  "model": "kokoro",
  "data": [{ "id": "af_alloy", "name": "alloy", "language": "en-us" }]
}
```

## Health

`GET /health` returns server status. It needs no auth. The example values are illustrative.

```bash
curl http://localhost:8080/health
```

```json
{
  "status": "ok",
  "version": "0.1.0",
  "loaded_models": ["llama-3.2-1b"],
  "data_parallel_replicas": 1
}
```

`data_parallel_replicas` is the number of copies of the start model that serve requests. It is `1` without `inference.data_parallel` or `--data-parallel`.

`gpu_memory` appears only in a CUDA build when the device reports memory. Its fields are `used_bytes`, `free_bytes`, `total_bytes`, `used_gb`, and `total_gb`.

A server that can no longer serve answers `503` with `"status": "unavailable"` and the reason in `error`. A swarm leader does this once it loses a worker stage. Restart every swarm node to recover. A `disagg` router does this once it loses a prefill or decode worker. Restart every `disagg` node to recover. A `blazr serve` whose `blazr-batch` or `blazr-lanes` engine thread panics does this too. Every request in that engine ends with one error item, or one SSE error event and `[DONE]`, and frees its `max_concurrent_requests` slot. A later request to that model returns `500` with `the engine stopped` and the reason. Restart the server to recover.

```json
{
  "status": "unavailable",
  "error": "nexar reports swarm rank 2 dead",
  "version": "0.1.0",
  "loaded_models": ["llama-3.2-1b"],
  "data_parallel_replicas": 1
}
```

## Metrics

`GET /metrics` returns Prometheus text format with `Content-Type: text/plain; version=0.0.4; charset=utf-8`. It needs no auth.

```bash
curl http://localhost:8080/metrics
```

## Usage

Completions, chat, and infill return this `usage` object. Responses and Anthropic return their own token fields. The `usage` object has these fields.

| Field                     | Meaning                                                    |
| ------------------------- | ---------------------------------------------------------- |
| `prompt_tokens`           | Prompt tokens.                                             |
| `completion_tokens`       | Generated tokens.                                          |
| `total_tokens`            | Sum of prompt and completion tokens.                       |
| `total_duration_ms`       | Request time in milliseconds. Omitted when zero.           |
| `prompt_eval_duration_ms` | Prompt processing time in milliseconds. Omitted when zero. |
| `load_duration_ms`        | Model lookup time in milliseconds. Omitted when zero.      |
| `tokens_per_second`       | Completion tokens per second. Omitted when zero.           |

## Concurrency and limits

| Config key                | Default | Behavior                                                               |
| ------------------------- | ------- | ---------------------------------------------------------------------- |
| `max_concurrent_requests` | `16`    | Extra requests wait for a free slot. The server does not return `429`. |
| `request_timeout_secs`    | `300`   | Requests running longer return `408`.                                  |
| `max_body_size`           | 10 MB   | Larger request bodies return `413`.                                    |
| `max_inflight_tokens`     | `0`     | In-flight token budget. `0` disables the budget.                       |

`max_inflight_tokens` counts each request as its prompt tokens plus `max_tokens`. A request that exceeds the budget returns `503` with a `Retry-After: 5` header.

A request holds its `max_concurrent_requests` slot until its work ends: a streamed body until it closes, and a generation until its decode stops. A client that leaves mid-decode frees its slot once the decode stops at its next token, or once the batching engine drops the sequence. Embedding, speech and transcription work holds the slot until its forward pass ends.

`GET /health` and `GET /metrics` skip the `max_concurrent_requests` limit. Probes and scrapes answer while the server is saturated.

## Status codes

| Status | Error type                                                                     | Returned when                                                                                                                  |
| ------ | ------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------ |
| `200`  |                                                                                | Success.                                                                                                                       |
| `201`  |                                                                                | Slot created.                                                                                                                  |
| `204`  |                                                                                | Slot freed, LoRA adapter unloaded.                                                                                             |
| `400`  | `invalid_request_error`                                                        | Invalid field value, empty input, unknown template, unknown voice, control token in text, image input the model cannot handle, `model` and `lora_adapter` naming different adapters, a LoRA base that takes no adapter. |
| `401`  | `invalid_api_key`                                                              | Missing or unknown bearer key.                                                                                                 |
| `404`  | `invalid_request_error`, `not_found_error`, `slot_not_found`, `lora_not_found` | Model, slot, adapter, or source not found.                                                                                     |
| `408`  |                                                                                | Request exceeded `request_timeout_secs`.                                                                                       |
| `409`  |                                                                                | `POST /api/copy` destination exists.                                                                                           |
| `413`  | `invalid_request_error`                                                        | Body exceeds `max_body_size` (code `request_too_large`), or an audio file exceeds 25 MB.                                       |
| `422`  | `lora_load_error`                                                              | LoRA adapter failed to load or does not fit the base model.                                                                    |
| `500`  | `server_error`                                                                 | Generation, embedding, detokenization, or synthesis failed. The base model of a LoRA variant did not load.                     |
| `501`  | `not_implemented`                                                              | Speech `response_format` is not native.                                                                                        |
| `503`  | `server_overloaded`                                                            | In-flight token budget exceeded. Includes `Retry-After: 5`.                                                                    |
| `503`  | `slot_allocation_failed`                                                       | Slot allocation failed.                                                                                                        |
| `503`  | `not_implemented`                                                              | TTS model has no synthesis engine.                                                                                             |

## Source of truth

Routes come from `src/server/routes.rs`. Field names, defaults, and status codes come from the handler and type files under `src/server/`. Example values are illustrative.
