use crate::agent::{format_chatml, ChatMessage};
use crate::llm::LlmHandle;
use axum::{
    extract::State,
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;

#[derive(Clone)]
struct AppState {
    llm: LlmHandle,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    messages: Vec<IncomingMessage>,
    #[serde(default)]
    stream: bool,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
}

#[derive(Debug, Deserialize)]
struct IncomingMessage {
    role: String,
    content: String,
}

#[derive(Debug, Serialize)]
struct HealthResponse<'a> {
    status: &'a str,
    model: &'a str,
}

fn default_max_tokens() -> usize {
    512
}

pub async fn serve(llm: LlmHandle, bind: SocketAddr) -> anyhow::Result<()> {
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(AppState { llm });

    let listener = tokio::net::TcpListener::bind(bind).await?;
    println!("Listening on http://{bind} (OpenAI-compatible /v1/chat/completions)");
    axum::serve(listener, app).await?;
    Ok(())
}

async fn health(State(state): State<AppState>) -> Json<HealthResponse<'static>> {
    let _ = &state.llm;
    Json(HealthResponse {
        status: "ok",
        model: "local",
    })
}

async fn list_models(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "object": "list",
        "data": [{ "id": state.llm.model_name(), "object": "model", "owned_by": "mini-llm" }]
    }))
}

async fn chat_completions(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let mapped: Vec<ChatMessage> = req
        .messages
        .into_iter()
        .map(|m| ChatMessage {
            role: match m.role.as_str() {
                "system" => "system",
                "assistant" => "assistant",
                _ => "user",
            },
            content: m.content,
        })
        .collect();
    let prompt = format_chatml(&mapped);

    let (mut stream_rx, done_rx) = match state.llm.generate(prompt, req.max_tokens, None).await {
        Ok(pair) => pair,
        Err(e) => {
            return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response();
        }
    };

    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let model = state.llm.model_name().to_string();

    if req.stream {
        let stream = ReceiverStream::new(stream_rx).map(move |token| {
            let chunk = serde_json::json!({
                "id": "chatcmpl-local",
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": { "content": token },
                    "finish_reason": serde_json::Value::Null
                }]
            });
            Ok::<_, Infallible>(Event::default().data(chunk.to_string()))
        });
        let done_event = tokio_stream::once(Ok::<_, Infallible>(Event::default().data("[DONE]")));
        return Sse::new(stream.chain(done_event))
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let mut content = String::new();
    while let Some(chunk) = stream_rx.recv().await {
        content.push_str(&chunk);
    }
    let stats = done_rx.await.ok().and_then(Result::ok);

    Json(serde_json::json!({
        "id": "chatcmpl-local",
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": content },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": stats.as_ref().map(|s| s.prompt_tokens).unwrap_or(0),
            "completion_tokens": stats.as_ref().map(|s| s.generated_tokens).unwrap_or(0),
        }
    }))
    .into_response()
}
