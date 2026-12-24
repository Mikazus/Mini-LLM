use crate::agent::{ChatMessage, format_chatml};
use crate::gguf_meta::{ModelEntry, scan_model_dirs};
use crate::llm::{EngineConfig, LlmHandle};
use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, post},
};
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio_stream::StreamExt;
use tokio_stream::wrappers::ReceiverStream;

#[derive(Clone)]
struct AppState {
    llm: LlmHandle,
    model_dirs: Vec<PathBuf>,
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
struct HealthResponse {
    status: &'static str,
    loaded: bool,
    model: String,
}

#[derive(Debug, Serialize)]
struct ModelsResponse {
    loaded: Option<String>,
    models: Vec<ModelEntry>,
}

#[derive(Debug, Deserialize)]
struct LoadModelRequest {
    path: PathBuf,
    n_ctx: Option<u32>,
    n_batch: Option<u32>,
    use_q8_kv: Option<bool>,
    temperature: Option<f32>,
}

fn default_max_tokens() -> usize {
    512
}

/// Backward-compatible entrypoint when no extra model directories are configured.
pub async fn serve(llm: LlmHandle, bind: SocketAddr) -> anyhow::Result<()> {
    serve_with_dirs(llm, bind, Vec::new()).await
}

pub async fn serve_with_dirs(
    llm: LlmHandle,
    bind: SocketAddr,
    model_dirs: Vec<PathBuf>,
) -> anyhow::Result<()> {
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/api/models", get(api_list_models))
        .route("/api/models/load", post(api_load_model))
        .route("/api/models/unload", post(api_unload_model))
        .route("/api/cache/clear", post(api_clear_cache))
        .with_state(AppState { llm, model_dirs });

    let listener = tokio::net::TcpListener::bind(bind).await?;
    println!("Listening on http://{bind} (OpenAI-compatible /v1/chat/completions + /api/models)");
    axum::serve(listener, app).await?;
    Ok(())
}

async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    let info = state.llm.model_info();
    Json(HealthResponse {
        status: "ok",
        loaded: info.is_some(),
        model: info
            .map(|i| i.model_name)
            .unwrap_or_else(|| "unloaded".to_string()),
    })
}

async fn list_models(State(state): State<AppState>) -> Json<serde_json::Value> {
    let scanned = scan_model_dirs(&state.model_dirs);
    let data: Vec<serde_json::Value> = if scanned.is_empty() {
        vec![serde_json::json!({
            "id": state.llm.model_name(),
            "object": "model",
            "owned_by": "mini-llm"
        })]
    } else {
        scanned
            .into_iter()
            .map(|m| {
                serde_json::json!({
                    "id": m.id,
                    "object": "model",
                    "owned_by": "mini-llm"
                })
            })
            .collect()
    };

    Json(serde_json::json!({
        "object": "list",
        "data": data
    }))
}

async fn api_list_models(State(state): State<AppState>) -> Json<ModelsResponse> {
    let models = scan_model_dirs(&state.model_dirs);
    let loaded = state.llm.model_info().map(|i| i.model_name);
    Json(ModelsResponse { loaded, models })
}

async fn api_load_model(
    State(state): State<AppState>,
    Json(req): Json<LoadModelRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let cfg = EngineConfig {
        model_path: req.path,
        n_ctx: req.n_ctx.unwrap_or(16384),
        n_batch: req.n_batch.unwrap_or(512),
        use_q8_kv: req.use_q8_kv.unwrap_or(true),
        temperature: req.temperature.unwrap_or(0.1),
    };

    match state.llm.load_model(cfg).await {
        Ok(info) => Ok(Json(serde_json::json!({
            "ok": true,
            "model_name": info.model_name,
            "model_path": info.model_path,
            "n_ctx": info.n_ctx,
            "n_batch": info.n_batch,
            "use_q8_kv": info.use_q8_kv,
        }))),
        Err(e) => Err((StatusCode::BAD_REQUEST, e.to_string())),
    }
}

async fn api_unload_model(State(state): State<AppState>) -> Json<serde_json::Value> {
    let _ = state.llm.unload_model().await;
    Json(serde_json::json!({
        "ok": true,
        "loaded": serde_json::Value::Null
    }))
}

async fn api_clear_cache(State(state): State<AppState>) -> Json<serde_json::Value> {
    let _ = state.llm.clear_cache().await;
    Json(serde_json::json!({ "ok": true }))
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
    let model = state.llm.model_name();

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
    let prompt_tokens = stats.as_ref().map(|s| s.prompt_tokens).unwrap_or(0);
    let completion_tokens = stats.as_ref().map(|s| s.generated_tokens).unwrap_or(0);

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
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
    }))
    .into_response()
}
