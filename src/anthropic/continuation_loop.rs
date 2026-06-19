//! Output continuation loop
//!
//! Streams upstream responses to the client in real-time while detecting the
//! `<<<DONE>>>` completion marker. When the marker is absent at the end of a
//! round, the assistant output is appended to history and a new upstream
//! request is issued. All rounds share one SSE stream — the client sees one
//! uninterrupted, real-time response.
//!
//! Real-time streaming is achieved with a TailBuffer: only the last
//! TAIL_KEEP bytes are held back per chunk; everything else is forwarded
//! immediately. The marker check happens when the round ends and the tail is
//! flushed.

use std::convert::Infallible;
use std::sync::Arc;

use axum::{
    body::Body,
    http::{StatusCode, header},
    response::{IntoResponse, Json, Response},
};
use bytes::Bytes;
use futures::{StreamExt, stream};
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};

use crate::kiro::model::events::Event;
use crate::kiro::model::requests::kiro::KiroRequest;
use crate::kiro::parser::decoder::EventStreamDecoder;
use crate::kiro::provider::KiroProvider;
use crate::model::config::ToolCompatibilityMode;
use crate::token;

use super::cache_metering::CacheUsagePlan;
use super::converter::{CONTINUATION_DONE_MARKER, get_context_window_size};
use super::handlers::{
    RequestTracer, UsageRecordHook, convert_request_with_mode_blocking, last_attempt_outcome,
    map_provider_error,
};
use super::stream::{SseEvent, THINKING_SIGNATURE_PLACEHOLDER, ToolJsonAccumulator};
use super::types::{ErrorResponse, Message, MessagesRequest};

const MAX_CONTINUATION_ROUNDS: usize = 10;
/// How many bytes to keep in the tail buffer for DONE-marker detection.
/// Must be >= len("<<<DONE>>>") + a couple of newline chars.
const TAIL_KEEP: usize = 20;

type SseBytes = Result<Bytes, Infallible>;

// ---------------------------------------------------------------------------
// Startup handshake
// ---------------------------------------------------------------------------

enum StreamStartup {
    Started,
    Failed(Response),
}

struct FirstByteMarker {
    tx: mpsc::Sender<SseBytes>,
    startup_tx: Option<oneshot::Sender<StreamStartup>>,
    started: bool,
}

impl FirstByteMarker {
    fn new(tx: mpsc::Sender<SseBytes>, startup_tx: oneshot::Sender<StreamStartup>) -> Self {
        Self { tx, startup_tx: Some(startup_tx), started: false }
    }

    async fn mark(&mut self) {
        if self.started { return; }
        self.started = true;
        // Send a ping so CCH can record TTFB.
        let _ = self.tx.send(Ok(Bytes::from("event: ping\ndata: {\"type\": \"ping\"}\n\n"))).await;
        if let Some(tx) = self.startup_tx.take() {
            let _ = tx.send(StreamStartup::Started);
        }
    }

    fn fail(&mut self, response: Response) -> bool {
        if self.started { return false; }
        self.started = true;
        if let Some(tx) = self.startup_tx.take() {
            let _ = tx.send(StreamStartup::Failed(response));
        }
        true
    }
}

// ---------------------------------------------------------------------------
// Tail buffer — holds last TAIL_KEEP bytes to detect <<<DONE>>>
// ---------------------------------------------------------------------------

struct TailBuffer {
    buf: String,
}

impl TailBuffer {
    fn new() -> Self { Self { buf: String::new() } }

    /// Push new content; returns the portion safe to emit immediately.
    fn push(&mut self, s: &str) -> String {
        self.buf.push_str(s);
        if self.buf.len() > TAIL_KEEP {
            let split_at = self.buf.len() - TAIL_KEEP;
            // Walk back to a valid UTF-8 char boundary.
            let split_at = (0..=split_at).rev()
                .find(|&i| self.buf.is_char_boundary(i))
                .unwrap_or(0);
            let emit = self.buf[..split_at].to_string();
            self.buf = self.buf[split_at..].to_string();
            emit
        } else {
            String::new()
        }
    }

    /// Flush the tail; returns (remaining_text_without_marker, had_marker).
    fn finish(self) -> (String, bool) {
        strip_done_marker(&self.buf)
    }
}

// ---------------------------------------------------------------------------
// Language detection + localized continue prompt
// ---------------------------------------------------------------------------

/// Detected primary language of the user message, for localizing the continue prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UserLang {
    Chinese,
    Japanese,
    Korean,
    English,
}

/// Heuristic language detection on a sample of user text.
/// Counts CJK character ratios; falls back to English for anything else.
fn detect_lang(text: &str) -> UserLang {
    if text.is_empty() {
        return UserLang::English;
    }
    let mut zh = 0usize;
    let mut ja = 0usize;
    let mut ko = 0usize;
    let mut total = 0usize;
    for ch in text.chars().take(2000) {
        total += 1;
        let c = ch as u32;
        // Hangul syllables / Jamo
        if (0xAC00..=0xD7AF).contains(&c) || (0x1100..=0x11FF).contains(&c) || (0x3130..=0x318F).contains(&c) {
            ko += 1;
        }
        // Hiragana / Katakana
        else if (0x3040..=0x309F).contains(&c) || (0x30A0..=0x30FF).contains(&c) {
            ja += 1;
        }
        // CJK Unified Ideographs (used by both Chinese and Japanese kanji)
        else if (0x4E00..=0x9FFF).contains(&c) || (0x3400..=0x4DBF).contains(&c) {
            zh += 1;
        }
    }
    if total == 0 {
        return UserLang::English;
    }
    // Korean takes priority (Hangul is unique)
    if ko * 10 >= total {
        return UserLang::Korean;
    }
    // Japanese hiragana/katakana presence disambiguates from Chinese
    if ja > 0 && ja * 4 >= zh {
        return UserLang::Japanese;
    }
    if zh * 5 >= total {
        return UserLang::Chinese;
    }
    UserLang::English
}

/// Extract text content from the most recent user message for language detection.
fn extract_last_user_text(messages: &[Message]) -> String {
    for msg in messages.iter().rev() {
        if msg.role != "user" { continue; }
        match &msg.content {
            Value::String(s) => return s.clone(),
            Value::Array(arr) => {
                let mut buf = String::new();
                for block in arr {
                    if let Some(t) = block.get("type").and_then(|v| v.as_str())
                        && t == "text"
                        && let Some(s) = block.get("text").and_then(|v| v.as_str())
                    {
                        buf.push_str(s);
                        buf.push(' ');
                    }
                }
                return buf;
            }
            _ => {}
        }
    }
    String::new()
}

/// Localized continuation prompt for each language.
fn continue_prompt(lang: UserLang) -> &'static str {
    match lang {
        UserLang::Chinese => "请从你刚才被截断的地方继续，不要重复已经写过的任何内容，也不要加任何开场白或重新开始。如果回复已经完整结束，请在最末尾另起一行输出 <<<DONE>>>。",
        UserLang::Japanese => "先ほど中断されたところから続けてください。すでに書いた内容を繰り返したり、前置きや再開を加えたりしないでください。応答が完全に終了している場合は、最後の行に <<<DONE>>> を出力してください。",
        UserLang::Korean => "방금 중단된 지점부터 이어서 작성하세요. 이미 작성한 내용을 반복하거나 서두 또는 재시작을 추가하지 마세요. 응답이 완전히 끝났다면 마지막 줄에 <<<DONE>>>를 출력하세요.",
        UserLang::English => "Continue exactly from where you were cut off. Do not repeat any text you already wrote, do not add any preamble or restart. If the response is now complete, append <<<DONE>>> on a new line at the very end.",
    }
}

// ---------------------------------------------------------------------------
// DONE marker helpers
// ---------------------------------------------------------------------------

fn strip_done_marker(text: &str) -> (String, bool) {
    if let Some(pos) = text.rfind(CONTINUATION_DONE_MARKER) {
        let cleaned = text[..pos].trim_end_matches('\n').to_string();
        (cleaned, true)
    } else {
        (text.to_string(), false)
    }
}

/// Strip `<thinking>...</thinking>` blocks leaked into the assistant text stream.
fn strip_thinking_tags(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<thinking>") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + "<thinking>".len()..];
        if let Some(end) = after_open.find("</thinking>") {
            rest = after_open[end + "</thinking>".len()..].trim_start_matches('\n');
        } else {
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out
}

// ---------------------------------------------------------------------------
// Per-round result
// ---------------------------------------------------------------------------

struct RoundOutput {
    /// Accumulated text this round (without DONE marker, for building history).
    text: String,
    had_done_marker: bool,
    reasoning: String,
    redacted_reasoning: String,
    stream_error: bool,
    credits: f64,
}

// ---------------------------------------------------------------------------
// One upstream HTTP call (convert + call_api_stream, returns raw response)
// ---------------------------------------------------------------------------

struct CallResult {
    response: reqwest::Response,
    credential_id: u64,
}

async fn call_round(
    provider: &Arc<KiroProvider>,
    payload: &MessagesRequest,
    hook: &UsageRecordHook,
    fallback_input_tokens: i32,
    tool_compatibility_mode: ToolCompatibilityMode,
    tracer: &RequestTracer,
) -> Result<CallResult, Response> {
    let conversion =
        match convert_request_with_mode_blocking(payload.clone(), tool_compatibility_mode).await {
            Ok(c) => c,
            Err(e) => {
                let (et, msg) = match &e {
                    super::converter::ConversionError::UnsupportedModel(m) =>
                        ("invalid_request_error", format!("unsupported model: {}", m)),
                    super::converter::ConversionError::EmptyMessages =>
                        ("invalid_request_error", "message list is empty".to_string()),
                    super::converter::ConversionError::UnsupportedToolMapping(m) =>
                        ("unsupported_tool_mapping", m.clone()),
                    super::converter::ConversionError::InvalidImage(m) =>
                        ("invalid_request_error", m.clone()),
                };
                hook.record(0, 0, 0, 0, 0, 0.0, "error");
                tracer.finalize(
                    "error",
                    Some(crate::admin::trace_db::outcome::BAD_REQUEST),
                    Some(&msg),
                    None,
                );
                return Err(
                    (StatusCode::BAD_REQUEST, Json(ErrorResponse::new(et, msg))).into_response(),
                );
            }
        };

    let kiro_request = KiroRequest {
        conversation_state: conversion.conversation_state,
        profile_arn: None,
        additional_model_request_fields: conversion.additional_model_request_fields,
    };
    let request_body = match serde_json::to_string(&kiro_request) {
        Ok(b) => b,
        Err(e) => {
            hook.record(0, 0, 0, 0, 0, 0.0, "error");
            tracer.finalize(
                "error",
                Some(crate::admin::trace_db::outcome::UNKNOWN),
                Some(&e.to_string()),
                None,
            );
            return Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse::new("internal_error", e.to_string())),
            )
                .into_response());
        }
    };

    let call = match provider.call_api_stream(&request_body, Some(tracer)).await {
        Ok(r) => r,
        Err(e) => {
            hook.record(0, fallback_input_tokens, 0, 0, 0, 0.0, "error");
            tracer.finalize(
                "error",
                last_attempt_outcome(tracer),
                Some(&e.to_string()),
                None,
            );
            return Err(map_provider_error(e));
        }
    };

    Ok(CallResult { response: call.response, credential_id: call.credential_id })
}

// ---------------------------------------------------------------------------
// Stream one upstream round to the client in real-time
// ---------------------------------------------------------------------------

async fn stream_round(
    response: reqwest::Response,
    tx: &mpsc::Sender<SseBytes>,
    block_index: i32,
    mut first_byte_marker: Option<&mut FirstByteMarker>,
) -> RoundOutput {
    let mut body_stream = response.bytes_stream();
    let mut decoder = EventStreamDecoder::new();
    let mut tool_accumulator = ToolJsonAccumulator::new();
    let mut tail = TailBuffer::new();

    let mut full_text = String::new();
    let mut reasoning = String::new();
    let mut redacted_reasoning = String::new();
    let mut stream_error = false;
    let mut credits = 0.0f64;

    while let Some(chunk) = body_stream.next().await {
        let chunk = match chunk {
            Ok(c) => c,
            Err(e) => {
                tracing::error!("continuation loop: stream read error: {}", e);
                stream_error = true;
                break;
            }
        };
        // Signal startup on the very first body byte.
        if let Some(m) = first_byte_marker.as_deref_mut() {
            m.mark().await;
        }
        if let Err(e) = decoder.feed(&chunk) {
            tracing::warn!("continuation loop: buffer overflow: {}", e);
        }
        for result in decoder.decode_iter() {
            let frame = match result { Ok(f) => f, Err(_) => continue };
            let event = match Event::from_frame(frame) { Ok(ev) => ev, Err(_) => continue };
            match event {
                Event::AssistantResponse(r) | Event::Code(r) => {
                    // r.content already has tool_use XML leaks stripped (done in from_frame).
                    let safe = tail.push(&r.content);
                    if !safe.is_empty() {
                        full_text.push_str(&safe);
                        let _ = tx.send(Ok(Bytes::from(
                            SseEvent::new("content_block_delta", json!({
                                "type": "content_block_delta",
                                "index": block_index,
                                "delta": { "type": "text_delta", "text": safe }
                            }))
                            .to_sse_string(),
                        )))
                        .await;
                    }
                }
                Event::ReasoningContent(rc) => {
                    if !rc.text.is_empty() {
                        reasoning.push_str(&rc.text);
                    } else if let Some(red) = rc.redacted_content.as_ref() {
                        redacted_reasoning.push_str(red);
                    }
                }
                Event::ToolUse(tu) => {
                    let _ = tool_accumulator.push(&tu, &Default::default());
                }
                Event::ContextUsage(_) => {}
                Event::Metering(m) => { credits += m.usage; }
                Event::Exception { exception_type, .. } => {
                    if exception_type == "ContentLengthExceededException" {
                        tracing::warn!("continuation loop: ContentLengthExceededException");
                    }
                }
                _ => {}
            }
        }
    }

    // Flush tail, check for DONE marker.
    let (tail_text, had_done) = tail.finish();
    // Strip thinking tags that may have leaked into the text stream.
    let tail_text = strip_thinking_tags(&tail_text);

    if !tail_text.is_empty() {
        full_text.push_str(&tail_text);
        let _ = tx.send(Ok(Bytes::from(
            SseEvent::new("content_block_delta", json!({
                "type": "content_block_delta",
                "index": block_index,
                "delta": { "type": "text_delta", "text": tail_text }
            }))
            .to_sse_string(),
        )))
        .await;
    }

    RoundOutput {
        text: full_text,
        had_done_marker: had_done,
        reasoning,
        redacted_reasoning,
        stream_error,
        credits,
    }
}

// ---------------------------------------------------------------------------
// SSE event helpers
// ---------------------------------------------------------------------------

fn sse_message_start(model: &str, input_tokens: i32) -> Bytes {
    Bytes::from(
        SseEvent::new("message_start", json!({
            "type": "message_start",
            "message": {
                "id": format!("msg_{}", uuid::Uuid::new_v4().simple()),
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": model,
                "stop_reason": null,
                "stop_sequence": null,
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": 1,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0
                }
            }
        }))
        .to_sse_string(),
    )
}

fn sse_content_block_start(index: i32) -> Bytes {
    Bytes::from(
        SseEvent::new("content_block_start", json!({
            "type": "content_block_start",
            "index": index,
            "content_block": { "type": "text", "text": "" }
        }))
        .to_sse_string(),
    )
}

// ---------------------------------------------------------------------------
// Main entry point
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub async fn run_continuation_loop(
    provider: Arc<KiroProvider>,
    mut payload: MessagesRequest,
    hook: UsageRecordHook,
    tool_compatibility_mode: ToolCompatibilityMode,
    cache_plan: CacheUsagePlan,
    tracer: Arc<RequestTracer>,
) -> Response {
    let (tx, rx) = mpsc::channel::<SseBytes>(512);
    let (startup_tx, startup_rx) = oneshot::channel::<StreamStartup>();

    let model = payload.model.clone();
    let thinking_enabled = payload.thinking.as_ref().map(|t| t.is_enabled()).unwrap_or(false);
    let total_input_tokens = token::count_all_tokens(
        model.clone(),
        payload.system.clone(),
        payload.messages.clone(),
        payload.tools.clone(),
    ) as i32;

    // Detect user language once (from the most recent user message) so the
    // continuation prompt doesn't force the model to switch language mid-response.
    let user_lang = detect_lang(&extract_last_user_text(&payload.messages));
    tracing::debug!("continuation loop: detected user lang = {:?}", user_lang);

    tokio::spawn(async move {
        let mut marker = FirstByteMarker::new(tx.clone(), startup_tx);
        let block_index = 0i32;

        // ── Round 0 ─────────────────────────────────────────────────────────
        let call = match call_round(
            &provider, &payload, &hook, total_input_tokens,
            tool_compatibility_mode, &tracer,
        )
        .await
        {
            Ok(c) => c,
            Err(resp) => { marker.fail(resp); return; }
        };

        // HTTP headers arrived — emit message_start + content_block_start, then
        // signal startup so the HTTP handler can flush the response to the client.
        let _ = tx.send(Ok(sse_message_start(&model, total_input_tokens))).await;
        let _ = tx.send(Ok(sse_content_block_start(block_index))).await;
        // Startup signal fires on the first body byte (inside stream_round → marker.mark()).
        // Pass the marker so stream_round fires it when the first chunk arrives.
        let output = stream_round(call.response, &tx, block_index, Some(&mut marker)).await;
        let credential_id = call.credential_id;

        let mut total_output_tokens =
            token::count_tokens(&output.text) as i32;
        let mut total_credits = output.credits;
        let mut accumulated_reasoning = output.reasoning.clone();
        let mut accumulated_redacted = output.redacted_reasoning.clone();
        // Full text across all rounds (for history).
        let mut accumulated_text = output.text.clone();

        if output.stream_error {
            tracing::error!("continuation loop: stream error on round 0");
            finish_stream(
                &tx, block_index, total_input_tokens, total_output_tokens,
                &hook, credential_id, &tracer, &cache_plan, total_credits,
            )
            .await;
            return;
        }

        if output.had_done_marker {
            finish_stream(
                &tx, block_index, total_input_tokens, total_output_tokens,
                &hook, credential_id, &tracer, &cache_plan, total_credits,
            )
            .await;
            return;
        }

        // ── Continuation rounds ──────────────────────────────────────────────
        for round_idx in 1..=MAX_CONTINUATION_ROUNDS {
            tracing::info!(
                "continuation loop: starting round {}/{}",
                round_idx, MAX_CONTINUATION_ROUNDS
            );

            // Append assistant message (text + optional reasoning) to history.
            let mut assistant_content: Vec<Value> = Vec::new();
            if thinking_enabled && !accumulated_reasoning.is_empty() {
                assistant_content.push(json!({
                    "type": "thinking",
                    "thinking": accumulated_reasoning,
                    "signature": THINKING_SIGNATURE_PLACEHOLDER
                }));
            }
            if thinking_enabled && !accumulated_redacted.is_empty() {
                assistant_content.push(json!({
                    "type": "redacted_thinking",
                    "data": accumulated_redacted
                }));
            }
            if !accumulated_text.is_empty() {
                assistant_content.push(json!({ "type": "text", "text": accumulated_text.clone() }));
            }
            payload.messages.push(Message {
                role: "assistant".to_string(),
                content: Value::Array(assistant_content),
            });

            // Ask the model to continue from the exact cutoff point, in the user's language.
            payload.messages.push(Message {
                role: "user".to_string(),
                content: Value::String(continue_prompt(user_lang).to_string()),
            });

            let call = match call_round(
                &provider, &payload, &hook, total_input_tokens,
                tool_compatibility_mode, &tracer,
            )
            .await
            {
                Ok(c) => c,
                Err(_) => {
                    tracing::warn!(
                        "continuation loop: upstream error on round {}, stopping",
                        round_idx
                    );
                    break;
                }
            };

            // No marker needed for continuation rounds — startup already fired.
            let output = stream_round(call.response, &tx, block_index, None).await;

            total_credits += output.credits;
            let round_tokens = token::count_tokens(&output.text) as i32;
            total_output_tokens += round_tokens;
            accumulated_text.push_str(&output.text);
            accumulated_reasoning.push_str(&output.reasoning);
            accumulated_redacted.push_str(&output.redacted_reasoning);

            if output.stream_error {
                tracing::warn!(
                    "continuation loop: stream error on round {}, stopping",
                    round_idx
                );
                break;
            }

            if output.had_done_marker {
                finish_stream(
                    &tx, block_index, total_input_tokens, total_output_tokens,
                    &hook, credential_id, &tracer, &cache_plan, total_credits,
                )
                .await;
                return;
            }
        }

        tracing::warn!(
            "continuation loop: finished without <<<DONE>>> after {} rounds",
            MAX_CONTINUATION_ROUNDS
        );
        finish_stream(
            &tx, block_index, total_input_tokens, total_output_tokens,
            &hook, credential_id, &tracer, &cache_plan, total_credits,
        )
        .await;
    });

    // Wait for the first upstream byte before handing the HTTP response back.
    match startup_rx.await {
        Ok(StreamStartup::Started) => {}
        Ok(StreamStartup::Failed(resp)) => return resp,
        Err(_) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse::new("internal_error", "continuation loop task dropped")),
            )
                .into_response();
        }
    }

    let stream = stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    });
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .header(header::CONNECTION, "keep-alive")
        .body(Body::from_stream(stream))
        .unwrap()
}

// ---------------------------------------------------------------------------
// Finish stream: close content block + send message_delta + message_stop
// ---------------------------------------------------------------------------

async fn finish_stream(
    tx: &mpsc::Sender<SseBytes>,
    block_index: i32,
    input_tokens: i32,
    output_tokens: i32,
    hook: &UsageRecordHook,
    credential_id: u64,
    tracer: &RequestTracer,
    cache_plan: &CacheUsagePlan,
    _credits: f64,
) {
    let _ = tx.send(Ok(Bytes::from(
        SseEvent::new("content_block_stop", json!({
            "type": "content_block_stop",
            "index": block_index
        }))
        .to_sse_string(),
    )))
    .await;

    let _ = tx.send(Ok(Bytes::from(
        SseEvent::new("message_delta", json!({
            "type": "message_delta",
            "delta": { "stop_reason": "end_turn", "stop_sequence": null },
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0
            }
        }))
        .to_sse_string(),
    )))
    .await;

    let _ = tx.send(Ok(Bytes::from(
        SseEvent::new("message_stop", json!({ "type": "message_stop" })).to_sse_string(),
    )))
    .await;

    hook.record(credential_id, input_tokens, output_tokens, 0, 0, 0.0, "success");
    cache_plan.commit_success();
    tracer.finalize("success", None, None, None);
}
