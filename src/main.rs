use std::fmt;
use std::io;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, Request, Response, StatusCode};
use axum::routing::{get, post};
use axum::serve::ListenerExt;
use axum::Router;
use futures_util::StreamExt;
use serde::de::{self, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use sha1::{Digest, Sha1};
use time::format_description::FormatItem;
use time::macros::format_description;
use time::OffsetDateTime;
use tokio::io::{AsyncWriteExt, BufWriter};
use tokio::sync::mpsc;

mod anthropic;

#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const MAX_LOG_BYTES: u64 = 512 * 1024;
const LOG_FLUSH_BYTES: usize = 16 * 1024;
const LOG_FLUSH_INTERVAL: Duration = Duration::from_millis(250);
const UPSTREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(600);
const DEFAULT_MAX_REQUEST_BYTES: usize = 64 * 1024 * 1024;
const DEFAULT_UA: &str = "opencode-go-relay/1.0";
/// Models whose upstream rejects structured tool history (function_call items).
/// Their past tool calls/results are flattened to plain text before forwarding.
const FLATTEN_TOOL_MODELS: &[&str] = &["subq-savant-1.4-free"];
/// Flattened tool calls are rendered as `[tool call <id>] <name>(<json>)`.
/// Models drift between bracket styles (`<tool call`, `{tool call`, full-width
/// `【tool call`), so every opener is recognized on both the request and the
/// response side.
const TOOL_CALL_MARKERS: &[&str] = &[
    // `tool call` / `tool_call` with an explicit word boundary.
    "[tool call ",
    "<tool call ",
    "{tool call ",
    "【tool call ",
    "［tool call ",
    "[tool_call ",
    "<tool_call ",
    "{tool_call ",
    // Bare `tool` opener: the id token itself follows (`<tool call_1f...>`),
    // so the `call` keyword may be glued to the id. Longest match wins.
    "[tool ",
    "<tool ",
    "{tool ",
    "【tool ",
    "［tool ",
    "[tool_",
    "<tool_",
    "{tool_",
];
/// Thinking models can spend the whole budget on reasoning; keep a usable floor.
const MIN_FLATTEN_MAX_TOKENS: u64 = 8192;
const WORKER_THREADS: usize = 4;
const TS_FORMAT: &[FormatItem<'static>] =
    format_description!("[year]-[month]-[day]T[hour]:[minute]:[second].[subsecond digits:3]Z");

#[derive(Deserialize)]
struct Config {
    port: u16,
    upstream: String,
    #[serde(rename = "apiKey")]
    api_key: String,
    #[serde(rename = "userAgent", default)]
    user_agent: Option<String>,
    #[serde(rename = "fallbackSession", default)]
    fallback_session: Option<String>,
    #[serde(rename = "maxRequestBytes", default = "default_max_request_bytes")]
    max_request_bytes: usize,
}

fn default_max_request_bytes() -> usize {
    DEFAULT_MAX_REQUEST_BYTES
}

struct AppState {
    upstream_url: reqwest::Url,
    upstream_display: String,
    base_path: String,
    auth_header: HeaderValue,
    user_agent: HeaderValue,
    fallback_session: HeaderValue,
    max_request_bytes: usize,
    logger: Logger,
    client: reqwest::Client,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(WORKER_THREADS)
        .enable_all()
        .build()?;
    runtime.block_on(run())
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let config_path = resolve_config_path();
    let config: Config = serde_json::from_str(&std::fs::read_to_string(&config_path)?)?;
    let upstream_url = reqwest::Url::parse(&config.upstream)?;
    let log_path = config_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("relay.log");

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .tcp_nodelay(true)
        .pool_max_idle_per_host(8)
        .no_proxy()
        .build()?;

    let user_agent = config.user_agent.unwrap_or_else(|| DEFAULT_UA.to_string());
    let fallback_session = fallback_session_value(&config.fallback_session);
    let auth_header = HeaderValue::from_str(&format!("Bearer {}", config.api_key))
        .map_err(|e| format!("invalid apiKey header value: {e}"))?;

    let logger = Logger::spawn(log_path);

    let state = Arc::new(AppState {
        base_path: upstream_url.path().trim_end_matches('/').to_string(),
        upstream_url,
        upstream_display: config.upstream.clone(),
        auth_header,
        user_agent: HeaderValue::from_str(&user_agent)
            .map_err(|e| format!("invalid userAgent header value: {e}"))?,
        fallback_session,
        max_request_bytes: config.max_request_bytes,
        logger,
        client,
    });

    let app = Router::new()
        .route("/", get(health))
        .route("/health", get(health))
        .route("/v1/messages", post(messages))
        .route("/v1/messages/count_tokens", post(count_tokens))
        .route("/anthropic/v1/messages", post(messages))
        .route("/anthropic/v1/messages/count_tokens", post(count_tokens))
        .fallback(proxy)
        .with_state(state.clone());

    let addr = SocketAddr::from(([127, 0, 0, 1], config.port));
    let listener = tokio::net::TcpListener::bind(addr)
        .await?
        .tap_io(|stream: &mut tokio::net::TcpStream| {
            let _ = stream.set_nodelay(true);
        });
    state
        .logger
        .log(format!("listening on 127.0.0.1:{}", config.port));

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    state.logger.log("shutting down".to_string());
    tokio::time::sleep(Duration::from_millis(350)).await;
    Ok(())
}

fn resolve_config_path() -> PathBuf {
    if let Some(p) = std::env::var_os("RELAY_CONFIG") {
        return PathBuf::from(p);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join("config.json");
            if candidate.exists() {
                return candidate;
            }
        }
    }
    std::env::current_dir()
        .unwrap_or_default()
        .join("config.json")
}

fn fallback_session_value(configured: &Option<String>) -> HeaderValue {
    let session = match configured {
        Some(s) if HeaderValue::from_str(s).is_ok() => s.clone(),
        _ => {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let seed = format!("{nanos}:{}", std::process::id());
            hex_sha1(seed.as_bytes())[..32].to_string()
        }
    };
    HeaderValue::from_str(&session).expect("fallback session is ascii hex")
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

async fn health(State(state): State<Arc<AppState>>) -> Response<Body> {
    let body = serde_json::json!({ "ok": true, "upstream": state.upstream_display });
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

async fn proxy(State(state): State<Arc<AppState>>, req: Request<Body>) -> Response<Body> {
    let (parts, body) = req.into_parts();
    let method = parts.method;
    let uri = parts.uri;
    let target = build_target(&state.base_path, uri.path());

    let client_session = parts
        .headers
        .get("x-opencode-session")
        .filter(|v| !v.is_empty())
        .cloned();

    let mut bridge = BridgeCtx::default();
    let mut retry_body: Option<Bytes> = None;
    let (upstream_body, session_header) = match client_session {
        Some(header) => (
            reqwest::Body::wrap_stream(body.into_data_stream()),
            header,
        ),
        None => {
            let bytes = match axum::body::to_bytes(body, state.max_request_bytes).await {
                Ok(b) => b,
                Err(_) => {
                    return error_response(StatusCode::PAYLOAD_TOO_LARGE, "request body too large")
                }
            };
            let header = match session_for(&bytes) {
                Some(hash) => HeaderValue::from_maybe_shared(hash)
                    .unwrap_or_else(|_| state.fallback_session.clone()),
                None => state.fallback_session.clone(),
            };
            let rewrite_chat = method == Method::POST && uri.path().ends_with("/chat/completions");
            if rewrite_chat {
                let prepared = prepare_request(bytes);
                bridge.model = prepared.model;
                bridge.has_tools = prepared.has_tools;
                bridge.tool_names = prepared.tool_names;
                retry_body = prepared.retry_body;
                (reqwest::Body::from(prepared.body), header)
            } else {
                (reqwest::Body::from(bytes), header)
            }
        }
    };

    let mut url = state.upstream_url.clone();
    url.set_path(&target);
    url.set_query(uri.query());

    let req_content_type = header_or(&parts.headers, "content-type", "application/json");
    let req_accept = header_or(&parts.headers, "accept", "application/json");
    let retry_session = session_header.clone();

    let request = state
        .client
        .request(method.clone(), url.clone())
        .header("content-type", req_content_type.clone())
        .header("accept", req_accept.clone())
        .header("accept-encoding", "identity")
        .header("authorization", state.auth_header.clone())
        .header("user-agent", state.user_agent.clone())
        .header("x-opencode-session", session_header)
        .body(upstream_body);

    let mut upstream = match request.send().await {
        Ok(r) => r,
        Err(e) => {
            state.logger.log(format!("ERR {target} {e}"));
            return error_response(StatusCode::BAD_GATEWAY, &e.to_string());
        }
    };

    let mut status = upstream.status();
    if status == StatusCode::BAD_REQUEST {
        if let Some(retry) = retry_body.take() {
            state.logger.log(format!(
                "{target} retrying with flattened tool history for {}",
                bridge.model.as_deref().unwrap_or("?")
            ));
            let retry_request = state
                .client
                .request(method.clone(), url.clone())
                .header("content-type", req_content_type)
                .header("accept", req_accept)
                .header("accept-encoding", "identity")
                .header("authorization", state.auth_header.clone())
                .header("user-agent", state.user_agent.clone())
                .header("x-opencode-session", retry_session)
                .body(reqwest::Body::from(retry));
            match retry_request.send().await {
                Ok(r) => {
                    status = r.status();
                    upstream = r;
                }
                Err(e) => state.logger.log(format!("ERR {target} retry {e}")),
            }
        }
    }

    state
        .logger
        .log(format!("{method} {target} -> {}", status.as_u16()));

    let content_type = upstream
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bridgeable = status.is_success()
        && uri.path().ends_with("/chat/completions")
        && bridge.has_tools;

    let mut kept_headers: Vec<(
        axum::http::header::HeaderName,
        axum::http::header::HeaderValue,
    )> = Vec::new();
    for (name, value) in upstream.headers() {
        if !is_hop_by_hop(name) {
            kept_headers.push((name.clone(), value.clone()));
        }
    }

    if bridgeable && content_type.contains("application/json") {
        let bytes = match upstream.bytes().await {
            Ok(b) => b,
            Err(e) => {
                state.logger.log(format!("ERR {target} {e}"));
                return error_response(StatusCode::BAD_GATEWAY, &e.to_string());
            }
        };
        let mut builder = Response::builder().status(status);
        for (name, value) in kept_headers.iter() {
            // The rewritten body has a different size; let the server recompute it.
            if name.as_str().eq_ignore_ascii_case("content-length") {
                continue;
            }
            builder = builder.header(name.clone(), value.clone());
        }
        let body = match serde_json::from_slice::<Value>(&bytes) {
            Ok(mut value) => {
                if bridge_completion_value(&mut value, &bridge) {
                    state
                        .logger
                        .log(format!("{target} lifted text tool call from {}", bridge.model.as_deref().unwrap_or("?")));
                    Bytes::from(value.to_string())
                } else {
                    bytes
                }
            }
            Err(_) => bytes,
        };
        return builder
            .body(Body::from(body))
            .unwrap_or_else(|_| error_response(StatusCode::INTERNAL_SERVER_ERROR, "invalid response"));
    }

    let mut builder = Response::builder().status(status);
    for (name, value) in kept_headers.iter() {
        builder = builder.header(name.clone(), value.clone());
    }

    let passthrough = !(bridgeable && content_type.contains("text/event-stream"));
    let sse_init = if passthrough {
        None
    } else {
        Some(SseBridge::new(bridge.clone()))
    };
    let mut source = upstream.bytes_stream();
    let logger = state.logger.clone();
    let stream = async_stream::stream! {
        let mut sse: Option<SseBridge> = sse_init;
        loop {
            match tokio::time::timeout(UPSTREAM_IDLE_TIMEOUT, source.next()).await {
                Err(_) => {
                    yield Err::<Bytes, io::Error>(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "upstream idle timeout",
                    ));
                    break;
                }
                Ok(None) => break,
                Ok(Some(Ok(chunk))) => match sse.as_mut() {
                    Some(bridge) => {
                        let mut out = Vec::with_capacity(chunk.len());
                        bridge.feed(&chunk, &mut out);
                        if !out.is_empty() {
                            yield Ok::<Bytes, io::Error>(Bytes::from(out));
                        }
                    }
                    None => yield Ok::<Bytes, io::Error>(chunk),
                },
                Ok(Some(Err(e))) => {
                    yield Err::<Bytes, io::Error>(io::Error::new(io::ErrorKind::Other, e));
                    break;
                }
            }
        }
        if let Some(bridge) = sse.as_mut() {
            let mut out = Vec::new();
            bridge.flush_tail(&mut out);
            if !out.is_empty() {
                yield Ok::<Bytes, io::Error>(Bytes::from(out));
            }
            if bridge.converted > 0 {
                logger.log(format!(
                    "{target} lifted {} text tool call(s) from {}",
                    bridge.converted,
                    bridge.model
                ));
            } else if bridge.saw_marker {
                logger.log(format!(
                    "{target} WARN text tool call seen but not lifted ({})",
                    bridge.model
                ));
            } else if probe_looks_like_tool_call(&bridge.probe) {
                logger.log(format!(
                    "{target} WARN unrecognized text tool call syntax ({})",
                    bridge.model
                ));
            }
        }
    };

    builder
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| error_response(StatusCode::INTERNAL_SERVER_ERROR, "invalid response"))
}

/// Outcome of rewriting one `/chat/completions` request body.
struct Prepared {
    body: Bytes,
    model: Option<String>,
    /// Tool names declared by the request, used to validate text-form calls.
    tool_names: Vec<String>,
    has_tools: bool,
    /// Flattened variant to retry with when the upstream rejects structured history.
    retry_body: Option<Bytes>,
}

/// Reads the top-level `"model"` string without building a JSON tree.
fn request_model(bytes: &[u8]) -> Option<String> {
    json_string_value(bytes, "model", 8192).or_else(|| {
        serde_json::from_slice::<Value>(bytes)
            .ok()
            .and_then(|v| v.get("model").and_then(Value::as_str).map(str::to_string))
    })
}

/// Finds `"field" : "value"` inside `hay` (first `limit` bytes) and returns the value.
fn json_string_value(hay: &[u8], field: &str, limit: usize) -> Option<String> {
    let pattern = format!("\"{field}\"");
    let needle = pattern.as_bytes();
    let end = hay.len().min(limit);
    let hay = &hay[..end];
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    let mut i = 0;
    while i + needle.len() <= hay.len() {
        if &hay[i..i + needle.len()] == needle {
            let mut j = i + needle.len();
            while j < hay.len() && (hay[j] == b' ' || hay[j] == b'\t' || hay[j] == b':' || hay[j] == b'\r' || hay[j] == b'\n') {
                j += 1;
            }
            if j < hay.len() && hay[j] == b'"' {
                let start = j + 1;
                let mut k = start;
                while k < hay.len() {
                    match hay[k] {
                        b'\\' => k += 2,
                        b'"' => break,
                        _ => k += 1,
                    }
                }
                if k < hay.len() {
                    if let Ok(text) = std::str::from_utf8(&hay[start..k]) {
                        return Some(text.to_string());
                    }
                }
            }
        }
        i += 1;
    }
    None
}

/// Tool names declared in the request's `tools` array. Falls back to scanning
/// every `"name"` value when the body is not valid JSON.
fn declared_tool_names(bytes: &[u8]) -> Vec<String> {
    if let Ok(value) = serde_json::from_slice::<Value>(bytes) {
        if let Some(tools) = value.get("tools").and_then(Value::as_array) {
            let mut names = Vec::new();
            for tool in tools {
                if let Some(name) = tool.pointer("/function/name").and_then(Value::as_str) {
                    if !name.is_empty() && !names.iter().any(|n: &String| n == name) {
                        names.push(name.to_string());
                    }
                }
            }
            if !names.is_empty() {
                return names;
            }
        }
    }
    collect_name_values(bytes)
}

/// Collects every `"name"` string value in the body (superset of declared tool names).
fn collect_name_values(bytes: &[u8]) -> Vec<String> {
    let needle = b"\"name\"";
    let mut names = Vec::new();
    let mut i = 0;
    while i + needle.len() <= bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            let mut j = i + needle.len();
            while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t' || bytes[j] == b':' || bytes[j] == b'\r' || bytes[j] == b'\n') {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'"' {
                let start = j + 1;
                let mut k = start;
                while k < bytes.len() {
                    match bytes[k] {
                        b'\\' => k += 2,
                        b'"' => break,
                        _ => k += 1,
                    }
                }
                if k < bytes.len() {
                    if let Ok(text) = std::str::from_utf8(&bytes[start..k]) {
                        let text = text.to_string();
                        if !names.iter().any(|n: &String| n == &text) {
                            names.push(text);
                        }
                    }
                }
                i = k;
                continue;
            }
        }
        i += 1;
    }
    names
}

/// Prepares a request body: de-poisons text-form tool calls, and flattens tool
/// history only for the models that actually require it.
fn prepare_request(bytes: Bytes) -> Prepared {
    let has_tools = contains_bytes(&bytes, b"\"tools\"");
    let model = request_model(&bytes);
    let flatten_model = model
        .as_deref()
        .map(|m| FLATTEN_TOOL_MODELS.contains(&m))
        .unwrap_or(false);
    let has_marker = has_marker_bytes(&bytes);
    let tool_names = if has_tools {
        declared_tool_names(&bytes)
    } else {
        Vec::new()
    };

    let unchanged = |bytes: Bytes, model: Option<String>, tool_names: Vec<String>| Prepared {
        body: bytes,
        model,
        tool_names,
        has_tools,
        retry_body: None,
    };

    if !flatten_model && !has_marker {
        return unchanged(bytes, model, tool_names);
    }
    let Ok(mut value) = serde_json::from_slice::<Value>(&bytes) else {
        return unchanged(bytes, model, tool_names);
    };

    let mut changed = false;
    if has_marker && sanitize_text_tool_calls(&mut value, &tool_names) {
        changed = true;
    }
    let mut retry_body = None;
    if flatten_model {
        // Keep native tool history as the default path; the flattened variant is
        // only used as a fallback when the upstream actually rejects the request.
        if raise_max_tokens(&mut value, MIN_FLATTEN_MAX_TOKENS) {
            changed = true;
        }
        let mut flattened = value.clone();
        if flatten_tool_history(&mut flattened) {
            retry_body = serde_json::to_vec(&flattened).ok().map(Bytes::from);
        }
    }
    if !changed && retry_body.is_none() {
        return unchanged(bytes, model, tool_names);
    }
    let body = if changed {
        match serde_json::to_vec(&value) {
            Ok(rewritten) => Bytes::from(rewritten),
            Err(_) => bytes,
        }
    } else {
        bytes
    };
    Prepared {
        body,
        model,
        tool_names,
        has_tools,
        retry_body,
    }
}

/// Keeps thinking models from burning the whole output budget on reasoning and
/// returning `finish_reason=length` with neither text nor a tool call.
fn raise_max_tokens(root: &mut Value, floor: u64) -> bool {
    let Some(object) = root.as_object_mut() else {
        return false;
    };
    match object.get("max_tokens").and_then(Value::as_u64) {
        Some(current) if current < floor => {
            object.insert("max_tokens".to_string(), Value::from(floor));
            true
        }
        Some(_) => false,
        None => match object.get("max_completion_tokens").and_then(Value::as_u64) {
            Some(current) if current < floor => {
                object.insert("max_completion_tokens".to_string(), Value::from(floor));
                true
            }
            Some(_) => false,
            None => {
                object.insert("max_tokens".to_string(), Value::from(floor));
                true
            }
        },
    }
}


fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty()
        && haystack.len() >= needle.len()
        && haystack.windows(needle.len()).any(|w| w == needle)
}

/// Earliest tool-call marker in `text`; at the same offset the longest marker
/// wins, so `<tool call ` beats `<tool `.
fn next_marker(text: &str) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for marker in TOOL_CALL_MARKERS {
        let Some(pos) = text.find(marker) else {
            continue;
        };
        best = match best {
            None => Some((pos, marker.len())),
            Some((best_pos, best_len)) => {
                if pos < best_pos || (pos == best_pos && marker.len() > best_len) {
                    Some((pos, marker.len()))
                } else {
                    Some((best_pos, best_len))
                }
            }
        };
    }
    best
}

fn has_marker_text(text: &str) -> bool {
    next_marker(text).is_some()
}

fn has_marker_bytes(bytes: &[u8]) -> bool {
    TOOL_CALL_MARKERS
        .iter()
        .any(|marker| contains_bytes(bytes, marker.as_bytes()))
}

/// Heuristic for diagnostics: the text looks like a call but no known marker
/// matched (e.g. a new bracket style from the model).
fn probe_looks_like_tool_call(text: &str) -> bool {
    (text.contains("tool call") || text.contains("tool_call")) && text.contains("({")
}

fn flatten_tool_history(root: &mut Value) -> bool {
    let Some(messages) = root.get_mut("messages").and_then(Value::as_array_mut) else {
        return false;
    };
    let mut changed = false;
    for message in messages.iter_mut() {
        let Some(object) = message.as_object_mut() else {
            continue;
        };
        let role = object.get("role").and_then(Value::as_str).unwrap_or("");
        match role {
            "assistant" => {
                let Some(calls_value) = object.remove("tool_calls") else {
                    continue;
                };
                let calls = match &calls_value {
                    Value::Array(list) => list,
                    _ => {
                        object.insert("tool_calls".to_string(), calls_value);
                        continue;
                    }
                };
                let mut text = content_text(object.get("content"));
                for call in calls {
                    let id = call.get("id").and_then(Value::as_str).unwrap_or("");
                    let name = call
                        .pointer("/function/name")
                        .and_then(Value::as_str)
                        .unwrap_or("tool");
                    let arguments = call
                        .pointer("/function/arguments")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if !text.is_empty() {
                        text.push('\n');
                    }
                    text.push_str(&format!("[tool call {id}] {name}({arguments})"));
                }
                object.insert("content".to_string(), Value::String(text));
                changed = true;
            }
            "tool" => {
                let id = object
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let text = format!("[tool result {id}]\n{}", content_text(object.get("content")));
                object.clear();
                object.insert("role".to_string(), Value::String("user".to_string()));
                object.insert("content".to_string(), Value::String(text));
                changed = true;
            }
            _ => {}
        }
    }
    changed
}

fn content_text(content: Option<&Value>) -> String {
    match content {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                let piece = match part.get("type").and_then(Value::as_str) {
                    Some("text") => part
                        .get("text")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    Some("image_url") | Some("image") => "[image]".to_string(),
                    _ => part.as_str().map(str::to_string).unwrap_or_default(),
                };
                if piece.is_empty() {
                    continue;
                }
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(&piece);
            }
            out
        }
        Some(other) => other.to_string(),
    }
}

/// One `[tool call <id>] <name>(<json>)` occurrence found inside assistant text.
#[derive(Debug, Clone)]
struct TextCall {
    id: String,
    name: String,
    arguments: String,
    start: usize,
    end: usize,
}

/// Scans assistant text for the flattened call syntax and validates each hit.
fn parse_text_tool_calls(text: &str) -> Vec<TextCall> {
    let mut found = Vec::new();
    let bytes = text.as_bytes();
    let mut search = 0usize;
    while search < text.len() {
        let Some((start, marker_len)) = next_marker(&text[search..]).map(|(p, l)| (search + p, l)) else {
            break;
        };
        let after = start + marker_len;
        let rest = &text[after..];
        // `[tool call <id>] Name(...)` closes the id with `]`; the drifted
        // `<tool call <id> Name(...)` form separates it with whitespace only.
        let id_end = rest
            .find(|c: char| c == ']' || c == '>' || c == '(' || c.is_whitespace())
            .unwrap_or(rest.len());
        let id = rest[..id_end]
            .trim()
            .trim_end_matches([']', '>', ':'])
            .to_string();
        let mut p = after + id_end;
        while p < bytes.len() && (bytes[p] == b']' || bytes[p] == b'>') {
            p += 1;
        }
        while p < bytes.len() && bytes[p].is_ascii_whitespace() {
            p += 1;
        }
        let name_start = p;
        while p < bytes.len() && bytes[p] != b'(' && bytes[p] != b'\n' {
            p += 1;
        }
        if p >= bytes.len() || bytes[p] != b'(' {
            search = after;
            continue;
        }
        let name = text[name_start..p].trim().to_string();
        let json_start = p + 1;
        let mut depth = 0i32;
        let mut q = json_start;
        let mut in_str = false;
        let mut escaped = false;
        let mut complete = None;
        while q < bytes.len() {
            let b = bytes[q];
            if in_str {
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    in_str = false;
                }
            } else {
                match b {
                    b'"' => in_str = true,
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => {
                        depth -= 1;
                        if depth == 0 {
                            complete = Some(q);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            q += 1;
        }
        let Some(json_end) = complete else {
            search = after;
            continue;
        };
        let mut r = json_end + 1;
        while r < bytes.len() && bytes[r].is_ascii_whitespace() {
            r += 1;
        }
        if r >= bytes.len() || bytes[r] != b')' {
            search = after;
            continue;
        }
        let arguments = text[json_start..=json_end].to_string();
        let valid = !id.is_empty()
            && !name.is_empty()
            && serde_json::from_str::<Value>(&arguments)
                .map(|v| v.is_object())
                .unwrap_or(false);
        if valid {
            found.push(TextCall {
                id,
                name,
                arguments,
                start,
                end: r + 1,
            });
        }
        search = r + 1;
    }
    found
}

/// Removes markers from `text` and returns the remaining prose.
fn strip_markers(text: &str, calls: &[&TextCall]) -> String {
    let mut residual = String::new();
    let mut cursor = 0usize;
    for call in calls {
        residual.push_str(&text[cursor..call.start]);
        cursor = call.end;
    }
    residual.push_str(&text[cursor..]);
    let trimmed = residual.trim();
    // Drop leftovers like a stray `[` / `<` when the model double-wrote the opener.
    if !trimmed.is_empty()
        && trimmed
            .chars()
            .all(|c| matches!(c, '[' | ']' | '<' | '>' | '{' | '}' | '【' | '】' | '［' | '］'))
    {
        return String::new();
    }
    trimmed.to_string()
}

/// Rewrites assistant messages that contain text-form tool calls into real
/// `tool_calls` plus a matching tool result, so the convention stops spreading.
fn sanitize_text_tool_calls(root: &mut Value, tool_names: &[String]) -> bool {
    let Some(messages) = root.get_mut("messages").and_then(Value::as_array_mut) else {
        return false;
    };
    let mut changed = false;
    let mut i = 0usize;
    while i < messages.len() {
        let is_assistant = messages[i].get("role").and_then(Value::as_str) == Some("assistant");
        let has_calls = messages[i]
            .get("tool_calls")
            .map(|v| v.as_array().map(|a| !a.is_empty()).unwrap_or(false))
            .unwrap_or(false);
        if !is_assistant || has_calls {
            i += 1;
            continue;
        }
        let text = content_text(messages[i].get("content"));
        if !has_marker_text(&text) {
            i += 1;
            continue;
        }
        let calls = parse_text_tool_calls(&text);
        let accepted: Vec<TextCall> = calls
            .into_iter()
            .filter(|c| tool_names.is_empty() || tool_names.iter().any(|n| n == &c.name))
            .collect();
        if accepted.is_empty() {
            i += 1;
            continue;
        }
        let residual = strip_markers(&text, &accepted.iter().collect::<Vec<_>>());
        let call_json: Vec<Value> = accepted
            .iter()
            .map(|c| {
                serde_json::json!({
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments}
                })
            })
            .collect();
        if let Some(object) = messages[i].as_object_mut() {
            object.insert("tool_calls".to_string(), Value::Array(call_json));
            object.insert("content".to_string(), Value::String(residual));
        }
        let mut insert_at = i + 1;
        for call in &accepted {
            messages.insert(
                insert_at,
                serde_json::json!({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": "[not executed] 该工具调用此前以纯文本形式发出，宿主未真正执行。"
                }),
            );
            insert_at += 1;
        }
        i = insert_at;
        changed = true;
    }
    changed
}

/// What the response side needs to know about the request it is answering.
#[derive(Clone, Default)]
struct BridgeCtx {
    model: Option<String>,
    has_tools: bool,
    tool_names: Vec<String>,
}

impl BridgeCtx {
    fn allows(&self, name: &str) -> bool {
        if !self.has_tools {
            return false;
        }
        self.tool_names.is_empty() || self.tool_names.iter().any(|n| n == name)
    }
}

/// Rewrites a non-streaming completion whose message carries text-form calls.
fn bridge_completion_value(root: &mut Value, ctx: &BridgeCtx) -> bool {
    if !ctx.has_tools {
        return false;
    }
    let Some(choices) = root.get_mut("choices").and_then(Value::as_array_mut) else {
        return false;
    };
    let mut changed = false;
    for choice in choices {
        let Some(message) = choice.get_mut("message") else {
            continue;
        };
        let has_calls = message
            .get("tool_calls")
            .map(|v| v.as_array().map(|a| !a.is_empty()).unwrap_or(false))
            .unwrap_or(false);
        if has_calls {
            continue;
        }
        let text = content_text(message.get("content"));
        if !has_marker_text(&text) {
            continue;
        }
        let calls = parse_text_tool_calls(&text);
        let accepted: Vec<TextCall> = calls.into_iter().filter(|c| ctx.allows(&c.name)).collect();
        if accepted.is_empty() {
            continue;
        }
        let residual = strip_markers(&text, &accepted.iter().collect::<Vec<_>>());
        let call_json: Vec<Value> = accepted
            .iter()
            .map(|c| {
                serde_json::json!({
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments}
                })
            })
            .collect();
        if let Some(object) = message.as_object_mut() {
            object.insert(
                "content".to_string(),
                if residual.is_empty() {
                    Value::Null
                } else {
                    Value::String(residual)
                },
            );
            object.insert("tool_calls".to_string(), Value::Array(call_json));
        }
        if let Some(object) = choice.as_object_mut() {
            object.insert("finish_reason".to_string(), Value::String("tool_calls".to_string()));
        }
        changed = true;
    }
    changed
}

/// Streaming bridge: passes bytes through untouched until a possible text-form
/// tool call appears, then holds the tail and rewrites it as real tool deltas.
struct SseBridge {
    ctx: BridgeCtx,
    buf: Vec<u8>,
    holding: bool,
    held: String,
    /// Text that has not been forwarded yet because its tail may be the start
    /// of a marker split across SSE events (the upstream streams token by token).
    pending: String,
    /// True once a marker-looking fragment was consumed (for diagnostics).
    saw_marker: bool,
    /// Tail of the streamed text, used to spot unrecognized call syntax.
    probe: String,
    converted: usize,
    id: String,
    created: u64,
    model: String,
    have_meta: bool,
}

impl SseBridge {
    fn new(ctx: BridgeCtx) -> Self {
        Self {
            ctx,
            buf: Vec::new(),
            holding: false,
            held: String::new(),
            pending: String::new(),
            saw_marker: false,
            probe: String::new(),
            converted: 0,
            id: "chatcmpl-relay".to_string(),
            created: 0,
            model: String::new(),
            have_meta: false,
        }
    }

    fn feed(&mut self, chunk: &[u8], out: &mut Vec<u8>) {
        self.buf.extend_from_slice(chunk);
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = self.buf.drain(..=pos).collect();
            self.handle_line(&line, out);
        }
    }

    fn flush_tail(&mut self, out: &mut Vec<u8>) {
        if !self.buf.is_empty() {
            let line = std::mem::take(&mut self.buf);
            self.handle_line(&line, out);
        }
        self.drain_pending(out, true);
        if self.holding {
            self.finalize(out);
        }
    }

    fn write_json_line(&self, value: &Value, out: &mut Vec<u8>) {
        out.extend_from_slice(b"data: ");
        out.extend_from_slice(value.to_string().as_bytes());
        out.extend_from_slice(b"\n");
    }

    fn write_json_event(&self, value: &Value, out: &mut Vec<u8>) {
        out.extend_from_slice(b"data: ");
        out.extend_from_slice(value.to_string().as_bytes());
        out.extend_from_slice(b"\n\n");
    }

    /// Keeps the tail of the streamed text so unknown call syntax can be
    /// reported after the stream ends.
    fn push_probe(&mut self, text: &str) {
        self.probe.push_str(text);
        if self.probe.len() > 480 {
            let mut cut = self.probe.len() - 240;
            while !self.probe.is_char_boundary(cut) {
                cut += 1;
            }
            self.probe = self.probe[cut..].to_string();
        }
    }

    fn emit_text(&self, text: &str, out: &mut Vec<u8>) {
        if text.is_empty() {
            return;
        }
        let line = serde_json::json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": null}]
        });
        self.write_json_event(&line, out);
    }

    fn emit_finish(&self, out: &mut Vec<u8>) {
        let line = serde_json::json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]
        });
        self.write_json_event(&line, out);
    }

    /// Forwards everything in `pending` that cannot be the start of a marker.
    /// With `force`, the whole buffer is flushed (end of stream).
    fn drain_pending(&mut self, out: &mut Vec<u8>, force: bool) {
        if self.pending.is_empty() {
            return;
        }
        if next_marker(&self.pending).is_some() {
            // Keep the prose before the marker inside `held` so `finalize` can
            // emit it as the residual text, in order, exactly once.
            let all = std::mem::take(&mut self.pending);
            self.holding = true;
            self.held = all;
            self.saw_marker = true;
            return;
        }
        let keep = if force {
            0
        } else {
            marker_prefix_suffix_len(&self.pending)
        };
        if keep == 0 {
            let text = std::mem::take(&mut self.pending);
            self.emit_text(&text, out);
        } else if self.pending.len() > keep {
            let cut = self.pending.len() - keep;
            let text = self.pending[..cut].to_string();
            self.pending = self.pending[cut..].to_string();
            self.emit_text(&text, out);
        }
    }

    fn handle_line(&mut self, line: &[u8], out: &mut Vec<u8>) {
        let text = String::from_utf8_lossy(line);
        let trimmed = text.trim_end_matches(['\r', '\n']);
        let Some(payload) = trimmed.strip_prefix("data:") else {
            out.extend_from_slice(line);
            return;
        };
        let payload = payload.trim();
        if payload == "[DONE]" {
            self.drain_pending(out, true);
            if self.holding {
                self.finalize(out);
            }
            out.extend_from_slice(line);
            return;
        }
        let Ok(mut value) = serde_json::from_str::<Value>(payload) else {
            out.extend_from_slice(line);
            return;
        };
        if !self.have_meta {
            if let Some(id) = value.get("id").and_then(Value::as_str) {
                self.id = id.to_string();
            }
            if let Some(created) = value.get("created").and_then(Value::as_u64) {
                self.created = created;
            }
            if let Some(model) = value.get("model").and_then(Value::as_str) {
                self.model = model.to_string();
            }
            self.have_meta = true;
        }

        let mut content: Option<String> = None;
        let mut native_calls = false;
        let mut finish: Option<String> = None;
        if let Some(choice) = value
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
        {
            finish = choice
                .get("finish_reason")
                .and_then(Value::as_str)
                .map(str::to_string);
            if let Some(delta) = choice.get("delta") {
                if let Some(c) = delta.get("content").and_then(Value::as_str) {
                    content = Some(c.to_string());
                }
                native_calls = delta
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .map(|a| !a.is_empty())
                    .unwrap_or(false);
            }
        }

        if native_calls {
            // A real call arrived: flush buffered prose first, then pass through.
            self.drain_pending(out, true);
            if self.holding {
                self.finalize(out);
                return;
            }
            out.extend_from_slice(line);
            return;
        }

        let mut rewrite: Option<String> = None;
        let mut suppress = false;
        if let Some(c) = content {
            self.push_probe(&c);
            if c.is_empty() {
                // role-only or keep-alive chunk
            } else if self.holding {
                self.held.push_str(&c);
                suppress = true;
            } else {
                let had_pending = !self.pending.is_empty();
                self.pending.push_str(&c);
                if next_marker(&self.pending).is_some() {
                    // Hold the whole pending buffer (prose + call) so the prose
                    // is emitted as finalize()'s residual, once and in order.
                    let all = std::mem::take(&mut self.pending);
                    self.holding = true;
                    self.held = all;
                    self.saw_marker = true;
                    suppress = true;
                } else {
                    let keep = marker_prefix_suffix_len(&self.pending);
                    let cut = self.pending.len() - keep;
                    if had_pending {
                        let emitted = self.pending[..cut].to_string();
                        self.pending = self.pending[cut..].to_string();
                        rewrite = Some(emitted);
                    } else if keep > 0 {
                        let emitted = self.pending[..cut].to_string();
                        self.pending = self.pending[cut..].to_string();
                        rewrite = Some(emitted);
                    } else {
                        // Nothing held back, so the original line already carries
                        // the full content; do not emit it twice.
                        self.pending.clear();
                    }
                }
            }
        }

        if let Some(reason) = finish {
            self.drain_pending(out, true);
            let converted_now = if self.holding { self.finalize(out) } else { false };
            if converted_now {
                // finalize() already emitted the closing `tool_calls` chunk.
                return;
            }
            if self.converted > 0 && reason != "tool_calls" {
                if let Some(choices) = value.get_mut("choices").and_then(Value::as_array_mut) {
                    if let Some(choice) = choices.first_mut() {
                        choice["finish_reason"] = Value::String("tool_calls".to_string());
                    }
                }
                self.write_json_line(&value, out);
                return;
            }
            if let Some(r) = rewrite {
                if r.is_empty() {
                    return;
                }
                if let Some(choices) = value.get_mut("choices").and_then(Value::as_array_mut) {
                    if let Some(choice) = choices.first_mut() {
                        choice["delta"]["content"] = Value::String(r);
                    }
                }
            }
            self.write_json_line(&value, out);
            return;
        }

        if suppress {
            return;
        }
        if let Some(r) = rewrite {
            if r.is_empty() {
                return;
            }
            if let Some(choices) = value.get_mut("choices").and_then(Value::as_array_mut) {
                if let Some(choice) = choices.first_mut() {
                    choice["delta"]["content"] = Value::String(r);
                }
            }
            self.write_json_line(&value, out);
            return;
        }
        out.extend_from_slice(line);
    }

    fn finalize(&mut self, out: &mut Vec<u8>) -> bool {
        self.holding = false;
        let held = std::mem::take(&mut self.held);
        let calls = parse_text_tool_calls(&held);
        let accepted: Vec<TextCall> = calls
            .into_iter()
            .filter(|c| self.ctx.allows(&c.name))
            .collect();
        if accepted.is_empty() {
            self.emit_text(&held, out);
            return false;
        }
        let residual = strip_markers(&held, &accepted.iter().collect::<Vec<_>>());
        self.emit_text(&residual, out);
        for (index, call) in accepted.iter().enumerate() {
            self.converted += 1;
            let line = serde_json::json!({
                "id": self.id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
                "choices": [{
                    "index": 0,
                    "delta": {"tool_calls": [{
                        "index": index,
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.arguments}
                    }]},
                    "finish_reason": null
                }]
            });
            self.write_json_event(&line, out);
        }
        self.emit_finish(out);
        true
    }
}

/// Longest suffix of `text` that is a proper prefix of the tool-call marker.
/// The upstream streams one token per SSE event, so the marker usually arrives
/// split across events (e.g. `[t` + `ool` + ` call`).
fn marker_prefix_suffix_len(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut best = 0usize;
    for marker in TOOL_CALL_MARKERS {
        let marker = marker.as_bytes();
        let max = bytes.len().min(marker.len() - 1);
        for k in (1..=max).rev() {
            if k > best && bytes[bytes.len() - k..] == marker[..k] {
                best = k;
                break;
            }
        }
    }
    best
}


async fn count_tokens(
    State(state): State<Arc<AppState>>,
    req: Request<Body>,
) -> Response<Body> {
    let body = match axum::body::to_bytes(req.into_body(), state.max_request_bytes).await {
        Ok(bytes) => bytes,
        Err(_) => return anthropic_error(StatusCode::PAYLOAD_TOO_LARGE, "request body too large"),
    };
    let value: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let tokens = anthropic::estimate_tokens(&value);
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::json!({ "input_tokens": tokens }).to_string(),
        ))
        .unwrap()
}

async fn messages(
    State(state): State<Arc<AppState>>,
    req: Request<Body>,
) -> Response<Body> {
    let (_, body) = req.into_parts();
    let bytes = match axum::body::to_bytes(body, state.max_request_bytes).await {
        Ok(bytes) => bytes,
        Err(_) => return anthropic_error(StatusCode::PAYLOAD_TOO_LARGE, "request body too large"),
    };
    let original: Value = match serde_json::from_slice(&bytes) {
        Ok(value) => value,
        Err(_) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid json"),
    };
    let stream = original
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let model = original
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let openai = match anthropic::to_openai_request(&original, stream) {
        Ok(value) => value,
        Err(message) => return anthropic_error(StatusCode::BAD_REQUEST, &message),
    };
    let payload = match serde_json::to_vec(&openai) {
        Ok(bytes) => bytes,
        Err(_) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid request"),
    };
    let session = match session_for(&payload) {
        Some(hash) => HeaderValue::from_maybe_shared(hash)
            .unwrap_or_else(|_| state.fallback_session.clone()),
        None => state.fallback_session.clone(),
    };

    let target = format!("{}/chat/completions", state.base_path);
    let mut url = state.upstream_url.clone();
    url.set_path(&target);
    url.set_query(None);
    let request = state
        .client
        .request(reqwest::Method::POST, url)
        .header("content-type", "application/json")
        .header("accept", if stream { "text/event-stream" } else { "application/json" })
        .header("accept-encoding", "identity")
        .header("authorization", state.auth_header.clone())
        .header("user-agent", state.user_agent.clone())
        .header("x-opencode-session", session)
        .body(reqwest::Body::from(payload));

    let upstream = match request.send().await {
        Ok(response) => response,
        Err(e) => {
            state.logger.log(format!("ERR messages {e}"));
            return anthropic_error(StatusCode::BAD_GATEWAY, &e.to_string());
        }
    };
    let status = upstream.status();
    state
        .logger
        .log(format!("POST /v1/messages -> {}", status.as_u16()));

    if !stream {
        let success = status.is_success();
        let bytes = match upstream.bytes().await {
            Ok(bytes) => bytes,
            Err(_) => return anthropic_error(StatusCode::BAD_GATEWAY, "upstream read failed"),
        };
        if !success {
            return upstream_error(status, bytes);
        }
        let value: Value = match serde_json::from_slice(&bytes) {
            Ok(value) => value,
            Err(_) => return anthropic_error(StatusCode::BAD_GATEWAY, "invalid upstream json"),
        };
        return Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "application/json")
            .body(Body::from(anthropic::to_anthropic_response(&value).to_string()))
            .unwrap();
    }

    if !status.is_success() {
        let bytes = upstream.bytes().await.unwrap_or_default();
        return upstream_error(status, bytes);
    }

    let mut source = upstream.bytes_stream();
    let mut translator = anthropic::StreamTranslator::new(&model);
    let logger = state.logger.clone();
    let stream_body = async_stream::stream! {
        let mut buffer: Vec<u8> = Vec::new();
        let mut done = false;
        while !done {
            match source.next().await {
                None => break,
                Some(Err(e)) => {
                    logger.log(format!("ERR messages stream {e}"));
                    break;
                }
                Some(Ok(chunk)) => {
                    buffer.extend_from_slice(&chunk);
                    while let Some(position) = sse_boundary(&buffer) {
                        let event: Vec<u8> = buffer.drain(..position + 2).collect();
                        let Some(data) = sse_data(&event) else { continue };
                        if data == "[DONE]" {
                            done = true;
                            break;
                        }
                        let Ok(value) = serde_json::from_str::<Value>(&data) else { continue };
                        let out = translator.feed(&value);
                        if !out.is_empty() {
                            yield Ok::<Bytes, io::Error>(Bytes::from(out));
                        }
                    }
                }
            }
        }
        let tail = translator.finish();
        if !tail.is_empty() {
            yield Ok::<Bytes, io::Error>(Bytes::from(tail));
        }
    };

    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(Body::from_stream(stream_body))
        .unwrap()
}

fn sse_boundary(buffer: &[u8]) -> Option<usize> {
    buffer.windows(2).position(|w| w == b"\n\n")
}

fn sse_data(event: &[u8]) -> Option<String> {
    for line in event.split(|&b| b == b'\n') {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if let Some(rest) = line.strip_prefix(b"data:") {
            return Some(String::from_utf8_lossy(rest).trim().to_string());
        }
    }
    None
}

fn anthropic_error(status: StatusCode, message: &str) -> Response<Body> {
    let body = serde_json::json!({
        "type": "error",
        "error": { "type": "invalid_request_error", "message": message }
    });
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

fn upstream_error(status: StatusCode, bytes: Bytes) -> Response<Body> {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(Body::from(bytes))
        .unwrap()
}

fn header_or(headers: &HeaderMap, name: &str, default: &'static str) -> HeaderValue {
    headers
        .get(name)
        .cloned()
        .unwrap_or_else(|| HeaderValue::from_static(default))
}

fn is_hop_by_hop(name: &HeaderName) -> bool {
    matches!(
        name.as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
    )
}

fn error_response(status: StatusCode, message: &str) -> Response<Body> {
    let body = serde_json::json!({
        "error": { "type": "relay_error", "message": message }
    });
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

fn build_target(base_path: &str, path: &str) -> String {
    let rest = path.strip_prefix("/v1").unwrap_or(path);
    format!("{base_path}{rest}")
}

fn session_for(body: &[u8]) -> Option<String> {
    let mut de = serde_json::Deserializer::from_slice(body);
    let probe = SessionProbe::deserialize(&mut de).ok()?;
    de.end().ok()?;

    let model = probe.model.as_deref().unwrap_or("");
    let text = match probe.content {
        None => String::new(),
        Some(ProbeContent::Text(s)) => s,
        Some(ProbeContent::Empty) => "\"\"".to_string(),
        Some(ProbeContent::Json(value)) => serde_json::to_string(&value).ok()?,
    };
    let seed = format!("{model}|{}", truncate_utf16(&text, 600));
    Some(hex_sha1(seed.as_bytes()))
}

fn truncate_utf16(text: &str, max_units: usize) -> String {
    let units: Vec<u16> = text.encode_utf16().take(max_units).collect();
    String::from_utf16_lossy(&units)
}

fn hex_sha1(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = Sha1::digest(bytes);
    let mut out = String::with_capacity(40);
    for byte in digest {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

/// Session identity probe: walks only the fields needed for the session seed.
/// The first user message (or first message when no user role exists) is kept;
/// every later message is skipped without building a JSON tree.
#[derive(Default)]
struct SessionProbe {
    model: Option<String>,
    content: Option<ProbeContent>,
}

enum ProbeContent {
    Text(String),
    Empty,
    Json(Box<Value>),
}

impl<'de> Deserialize<'de> for SessionProbe {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(ProbeVisitor)
    }
}

struct ProbeVisitor;

impl<'de> Visitor<'de> for ProbeVisitor {
    type Value = SessionProbe;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("a JSON object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut probe = SessionProbe::default();
        while let Some(key) = map.next_key::<String>()? {
            match key.as_str() {
                "model" => {
                    let value: Value = map.next_value()?;
                    probe.model = value.as_str().map(str::to_owned);
                }
                "messages" => {
                    probe.content = map.next_value::<MessagesField>()?.0;
                }
                _ => {
                    let _: IgnoredAny = map.next_value()?;
                }
            }
        }
        Ok(probe)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(SessionProbe::default())
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(SessionProbe::default())
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(SessionProbe::default())
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(SessionProbe::default())
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(SessionProbe::default())
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(SessionProbe::default())
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(SessionProbe::default())
    }

    fn visit_string<E: de::Error>(self, _: String) -> Result<Self::Value, E> {
        Ok(SessionProbe::default())
    }

    fn visit_bytes<E: de::Error>(self, _: &[u8]) -> Result<Self::Value, E> {
        Ok(SessionProbe::default())
    }
}

struct MessagesField(Option<ProbeContent>);

impl<'de> Deserialize<'de> for MessagesField {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(MessagesVisitor)
    }
}

struct MessagesVisitor;

impl<'de> Visitor<'de> for MessagesVisitor {
    type Value = MessagesField;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("an array of messages")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut first: Option<ProbeContent> = None;
        let mut user: Option<ProbeContent> = None;
        loop {
            if user.is_some() {
                if seq.next_element::<IgnoredAny>()?.is_none() {
                    break;
                }
                continue;
            }
            let Some(value) = seq.next_element::<Value>()? else {
                break;
            };
            let (role, content, truthy) = message_parts(value);
            if role.as_deref() == Some("user") {
                user = Some(content);
            } else if truthy && first.is_none() {
                first = Some(content);
            }
        }
        Ok(MessagesField(user.or(first)))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(MessagesField(None))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(MessagesField(None))
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(MessagesField(None))
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(MessagesField(None))
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(MessagesField(None))
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(MessagesField(None))
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(MessagesField(None))
    }

    fn visit_string<E: de::Error>(self, _: String) -> Result<Self::Value, E> {
        Ok(MessagesField(None))
    }
}

/// Mirrors the Node relay: `typeof c === 'string' ? c : JSON.stringify(c || '')`.
/// Missing or null content becomes the two-character string `""`.
fn message_parts(value: Value) -> (Option<String>, ProbeContent, bool) {
    match value {
        Value::Object(mut map) => {
            let role = map
                .remove("role")
                .and_then(|r| r.as_str().map(str::to_owned));
            let content = match map.remove("content") {
                None | Some(Value::Null) => ProbeContent::Empty,
                Some(Value::String(text)) => ProbeContent::Text(text),
                // Node: JSON.stringify(c || ''), so falsy scalars collapse to `""`.
                Some(Value::Bool(false)) => ProbeContent::Empty,
                Some(Value::Number(number)) if number.as_f64() == Some(0.0) => {
                    ProbeContent::Empty
                }
                Some(other) => ProbeContent::Json(Box::new(other)),
            };
            (role, content, true)
        }
        Value::Null => (None, ProbeContent::Empty, false),
        Value::Bool(flag) => (None, ProbeContent::Empty, flag),
        Value::Number(number) => (
            None,
            ProbeContent::Empty,
            number.as_f64().map(|n| n != 0.0).unwrap_or(false),
        ),
        Value::String(text) => (None, ProbeContent::Empty, !text.is_empty()),
        Value::Array(_) => (None, ProbeContent::Empty, true),
    }
}

#[derive(Clone)]
struct Logger {
    tx: mpsc::Sender<String>,
}

impl Logger {
    fn spawn(path: PathBuf) -> Self {
        let (tx, rx) = mpsc::channel(2048);
        tokio::spawn(log_writer(path, rx));
        Self { tx }
    }

    fn log(&self, message: String) {
        let _ = self.tx.try_send(message);
    }
}

async fn open_log(path: &Path) -> Option<BufWriter<tokio::fs::File>> {
    let file = tokio::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .await
        .ok()?;
    Some(BufWriter::with_capacity(LOG_FLUSH_BYTES, file))
}

async fn flush_log(
    writer: &mut Option<BufWriter<tokio::fs::File>>,
    buffer: &mut String,
    written: &mut u64,
) {
    if buffer.is_empty() {
        return;
    }
    if let Some(w) = writer.as_mut() {
        if w.write_all(buffer.as_bytes()).await.is_ok() && w.flush().await.is_ok() {
            *written += buffer.len() as u64;
        } else {
            *writer = None;
        }
    }
    buffer.clear();
}

async fn log_writer(path: PathBuf, mut rx: mpsc::Receiver<String>) {
    let mut written = tokio::fs::metadata(&path).await.map(|m| m.len()).unwrap_or(0);
    let mut writer = open_log(&path).await;
    let mut buffer = String::with_capacity(LOG_FLUSH_BYTES);
    let mut ticker = tokio::time::interval(LOG_FLUSH_INTERVAL);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    loop {
        tokio::select! {
            maybe = rx.recv() => {
                let Some(message) = maybe else { break };
                let timestamp = OffsetDateTime::now_utc()
                    .format(TS_FORMAT)
                    .unwrap_or_else(|_| "0000-00-00T00:00:00.000Z".to_string());
                let line_bytes = timestamp.len() + message.len() + 2;
                if written + buffer.len() as u64 + line_bytes as u64 > MAX_LOG_BYTES {
                    flush_log(&mut writer, &mut buffer, &mut written).await;
                    let _ = tokio::fs::File::create(&path).await;
                    writer = open_log(&path).await;
                    written = 0;
                }
                buffer.push_str(&timestamp);
                buffer.push(' ');
                buffer.push_str(&message);
                buffer.push('\n');
                if buffer.len() >= LOG_FLUSH_BYTES {
                    flush_log(&mut writer, &mut buffer, &mut written).await;
                }
            }
            _ = ticker.tick() => {
                flush_log(&mut writer, &mut buffer, &mut written).await;
            }
        }
    }
    flush_log(&mut writer, &mut buffer, &mut written).await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn session_for_value(value: serde_json::Value) -> Option<String> {
        session_for(&serde_json::to_vec(&value).unwrap())
    }

    fn session_text(text: &str) -> String {
        hex_sha1(text.as_bytes())
    }

    #[test]
    fn known_sha1_vector() {
        assert_eq!(
            hex_sha1(b"abc"),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
    }

    #[test]
    fn target_maps_v1_prefix_like_original() {
        assert_eq!(
            build_target("/inference/go/openai/v1", "/v1/chat/completions"),
            "/inference/go/openai/v1/chat/completions"
        );
        assert_eq!(build_target("/base", "/v1"), "/base");
        assert_eq!(build_target("", "/v1/models"), "/models");
        assert_eq!(build_target("/base", "/other"), "/base/other");
    }

    #[test]
    fn session_uses_first_user_message() {
        let a = json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "ignored"},
                {"role": "user", "content": "later"}
            ]
        });
        let b = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hello"}]
        });
        let expected = session_text("m|hello");
        assert_eq!(session_for_value(a), Some(expected.clone()));
        assert_eq!(session_for_value(b), Some(expected));
    }

    #[test]
    fn session_falls_back_to_first_message_without_user_role() {
        let value = json!({
            "model": "m",
            "messages": [
                {"role": "assistant", "content": "a"},
                {"role": "tool", "content": "t"}
            ]
        });
        assert_eq!(session_for_value(value), Some(session_text("m|a")));
    }

    #[test]
    fn session_matches_node_key_order_for_structured_content() {
        // Node's JSON.stringify keeps insertion order, so the relay must too.
        let value = json!({
            "model": "m",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
        });
        assert_eq!(
            session_for_value(value),
            Some(session_text("m|[{\"type\":\"text\",\"text\":\"hi\"}]"))
        );
    }

    #[test]
    fn session_quotes_empty_json_content_like_node() {
        let null_content = json!({
            "model": "m",
            "messages": [{"role": "user", "content": null}]
        });
        let missing_content = json!({
            "model": "m",
            "messages": [{"role": "user"}]
        });
        let zero_content = json!({
            "model": "m",
            "messages": [{"role": "user", "content": 0}]
        });
        let false_content = json!({
            "model": "m",
            "messages": [{"role": "user", "content": false}]
        });
        let expected = session_text("m|\"\"");
        assert_eq!(session_for_value(null_content), Some(expected.clone()));
        assert_eq!(session_for_value(missing_content), Some(expected.clone()));
        assert_eq!(session_for_value(zero_content), Some(expected.clone()));
        assert_eq!(session_for_value(false_content), Some(expected));
    }

    #[test]
    fn session_truncates_at_600_utf16_units() {
        let make = |len: usize| {
            json!({
                "model": "m",
                "messages": [{"role": "user", "content": "a".repeat(len)}]
            })
        };
        assert_eq!(session_for_value(make(600)), session_for_value(make(601)));
        assert_ne!(session_for_value(make(599)), session_for_value(make(600)));
    }

    #[test]
    fn session_is_none_on_invalid_json() {
        assert_eq!(session_for(b"not-json"), None);
        assert_eq!(session_for(b"{\"model\":\"m\"} trailing"), None);
    }

    #[test]
    fn session_handles_empty_and_non_array_messages() {
        let empty = json!({"model": "m", "messages": []});
        let missing = json!({"model": "m"});
        let object = json!({"model": "m", "messages": {"role": "user", "content": "x"}});
        let array_top = json!([1, 2, 3]);
        assert_eq!(session_for_value(empty), Some(session_text("m|")));
        assert_eq!(session_for_value(missing), Some(session_text("m|")));
        assert_eq!(session_for_value(object), Some(session_text("m|")));
        assert_eq!(session_for_value(array_top), Some(session_text("|")));
    }

    #[test]
    fn session_skips_large_history_tail() {
        let mut messages = vec![json!({"role": "system", "content": "s"})];
        messages.push(json!({"role": "user", "content": "first"}));
        for i in 0..2000 {
            messages.push(json!({"role": "assistant", "content": format!("turn {i}")}));
        }
        let value = json!({"model": "m", "messages": messages});
        assert_eq!(session_for_value(value), Some(session_text("m|first")));
    }

    #[test]
    fn flattens_assistant_tool_calls_and_tool_results() {
        let mut value = json!({
            "model": "subq-savant-1.4-free",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "WebSearch", "arguments": "{\"query\":\"subq\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": "results"}]},
                {"role": "assistant", "content": "done"}
            ]
        });
        assert!(flatten_tool_history(&mut value));
        let messages = value.get("messages").unwrap().as_array().unwrap();
        assert!(messages[1].get("tool_calls").is_none());
        assert_eq!(
            messages[1]["content"],
            "[tool call call_1] WebSearch({\"query\":\"subq\"})"
        );
        assert_eq!(messages[2]["role"], "user");
        assert_eq!(messages[2]["content"], "[tool result call_1]\nresults");
        assert_eq!(messages[3]["content"], "done");
    }

    #[test]
    fn flatten_request_skips_non_subq_models() {
        let body = Bytes::from(
            r#"{"model":"deepseek-v4.1-flash","messages":[{"role":"assistant","tool_calls":[{"id":"c1"}]}]}"#
                .to_string(),
        );
        let prepared = prepare_request(body.clone());
        assert!(prepared.retry_body.is_none());
        assert_eq!(prepared.body, body);
    }

    #[test]
    fn flatten_request_ignores_subq_mentions_in_history() {
        // Regression: a conversation that merely mentions the model name must not
        // drag structured tool history of another model into text form.
        let body = Bytes::from(
            r#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"subq-savant-1.4-free 怎么样"},{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"Bash","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c1","content":"ok"}]}"#
                .to_string(),
        );
        let prepared = prepare_request(body.clone());
        assert!(prepared.retry_body.is_none());
        assert_eq!(prepared.body, body);
    }

    #[test]
    fn subq_keeps_native_history_and_only_prepares_a_retry() {
        let body = Bytes::from(
            r#"{"model":"subq-savant-1.4-free","messages":[{"role":"assistant","content":"x","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c1","content":"ok"}]}"#
                .to_string(),
        );
        let prepared = prepare_request(body);
        // Default path stays native; flattening is only a fallback.
        let body_value: Value = serde_json::from_slice(&prepared.body).unwrap();
        assert!(body_value["messages"][0].get("tool_calls").is_some());

        let retry = prepared.retry_body.expect("subq should carry a retry body");
        let value: Value = serde_json::from_slice(&retry).unwrap();
        assert!(value["messages"][0].get("tool_calls").is_none());
        assert_eq!(value["messages"][1]["role"], "user");
        assert_eq!(value["messages"][1]["content"], "[tool result c1]\nok");
    }

    #[test]
    fn parses_text_tool_calls_only_when_complete() {
        let text = "先看目录\n[tool call call_1] Bash({\"command\":\"pwd\"})";
        let calls = parse_text_tool_calls(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "Bash");
        assert_eq!(calls[0].arguments, "{\"command\":\"pwd\"}");

        assert!(parse_text_tool_calls("[tool call call_1] Bash({\"command\":").is_empty());
        assert!(parse_text_tool_calls("[tool call call_1] Bash(not json)").is_empty());
    }

    #[test]
    fn sanitizes_text_tool_calls_into_real_ones() {
        let mut value = json!({
            "model": "deepseek-v4.1-flash",
            "messages": [
                {"role": "user", "content": "看下目录"},
                {"role": "assistant", "content": "我先查一下\n[tool call call_9] Bash({\"command\":\"pwd\"})"},
                {"role": "user", "content": "继续"}
            ]
        });
        let names = vec!["Bash".to_string()];
        assert!(sanitize_text_tool_calls(&mut value, &names));
        let messages = value["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[1]["content"], "我先查一下");
        assert_eq!(messages[1]["tool_calls"][0]["function"]["name"], "Bash");
        assert_eq!(messages[2]["role"], "tool");
        assert_eq!(messages[2]["tool_call_id"], "call_9");
        assert_eq!(messages[3]["role"], "user");
    }

    #[test]
    fn bridges_text_call_in_non_streaming_completion() {
        let ctx = BridgeCtx {
            model: Some("subq-savant-1.4-free".to_string()),
            has_tools: true,
            tool_names: vec!["Bash".to_string()],
        };
        let mut value = json!({
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "[tool call call_3] Bash({\"command\":\"pwd\"})"},
                "finish_reason": "stop"
            }]
        });
        assert!(bridge_completion_value(&mut value, &ctx));
        assert_eq!(value["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(value["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "Bash");
        assert!(value["choices"][0]["message"]["content"].is_null());
    }

    #[test]
    fn leaves_unknown_tool_names_alone() {
        let ctx = BridgeCtx {
            model: None,
            has_tools: true,
            tool_names: vec!["Bash".to_string()],
        };
        let mut value = json!({
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "[tool call call_3] Nope({})"},
                "finish_reason": "stop"
            }]
        });
        assert!(!bridge_completion_value(&mut value, &ctx));
        assert_eq!(value["choices"][0]["finish_reason"], "stop");
    }

    #[test]
    fn sse_bridge_rewrites_text_call() {
        let ctx = BridgeCtx {
            model: Some("subq-savant-1.4-free".to_string()),
            has_tools: true,
            tool_names: vec!["Bash".to_string()],
        };
        let mut bridge = SseBridge::new(ctx);
        let stream = concat!(
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"[tool call call_7] Bash({}\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\")\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        let mut out = Vec::new();
        for chunk in stream.as_bytes().chunks(17) {
            bridge.feed(chunk, &mut out);
        }
        bridge.flush_tail(&mut out);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("\"tool_calls\""));
        assert!(text.contains("\"finish_reason\":\"tool_calls\""));
        assert!(text.contains("[DONE]"));
        assert!(!text.contains("[tool call call_7]"));
    }

    #[test]
    fn raises_max_tokens_only_upwards() {
        let mut value = json!({"max_tokens": 512});
        assert!(raise_max_tokens(&mut value, 8192));
        assert_eq!(value["max_tokens"], 8192);

        let mut value = json!({"max_tokens": 16384});
        assert!(!raise_max_tokens(&mut value, 8192));
        assert_eq!(value["max_tokens"], 16384);

        let mut value = json!({"messages": []});
        assert!(raise_max_tokens(&mut value, 8192));
        assert_eq!(value["max_tokens"], 8192);
    }

    #[test]
    fn leaves_user_messages_alone() {
        let mut value = json!({
            "messages": [
                {"role": "user", "content": "为什么日志里会出现 [tool call call_1] Bash({\"command\":\"pwd\"}) 这种文本？"}
            ]
        });
        let names = vec!["Bash".to_string()];
        assert!(!sanitize_text_tool_calls(&mut value, &names));
        assert_eq!(value["messages"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn sse_bridge_passes_plain_text_untouched() {
        let ctx = BridgeCtx {
            model: None,
            has_tools: true,
            tool_names: vec!["Bash".to_string()],
        };
        let mut bridge = SseBridge::new(ctx);
        let stream = concat!(
            "data: {\"id\":\"c2\",\"object\":\"chat.completion.chunk\",\"created\":2,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"c2\",\"object\":\"chat.completion.chunk\",\"created\":2,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        let mut out = Vec::new();
        for chunk in stream.as_bytes().chunks(9) {
            bridge.feed(chunk, &mut out);
        }
        bridge.flush_tail(&mut out);
        assert_eq!(String::from_utf8(out).unwrap(), stream);
    }

    fn sse_event(content: Option<&str>, finish: Option<&str>) -> String {
        let delta = match content {
            Some(c) => serde_json::json!({ "content": c }),
            None => serde_json::json!({}),
        };
        let value = serde_json::json!({
            "id": "c1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]
        });
        format!("data: {}\n\n", value)
    }

    fn streamed_text(out: &[u8]) -> String {
        let raw = String::from_utf8_lossy(out);
        let mut acc = String::new();
        for line in raw.lines() {
            let Some(payload) = line.strip_prefix("data: ") else {
                continue;
            };
            if payload.trim() == "[DONE]" {
                continue;
            }
            if let Ok(value) = serde_json::from_str::<Value>(payload) {
                if let Some(text) = value
                    .pointer("/choices/0/delta/content")
                    .and_then(Value::as_str)
                {
                    acc.push_str(text);
                }
            }
        }
        acc
    }

    fn streamed_tool_calls(out: &[u8]) -> Vec<(String, String)> {
        let raw = String::from_utf8_lossy(out);
        let mut calls = Vec::new();
        for line in raw.lines() {
            let Some(payload) = line.strip_prefix("data: ") else {
                continue;
            };
            if payload.trim() == "[DONE]" {
                continue;
            }
            if let Ok(value) = serde_json::from_str::<Value>(payload) {
                if let Some(list) = value
                    .pointer("/choices/0/delta/tool_calls")
                    .and_then(Value::as_array)
                {
                    for call in list {
                        let name = call
                            .pointer("/function/name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let arguments = call
                            .pointer("/function/arguments")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        calls.push((name, arguments));
                    }
                }
            }
        }
        calls
    }

    /// The upstream streams one token per SSE event, so the marker itself is
    /// split (`[t` + `ool` + ` call`). This was the real-world failure mode.
    #[test]
    fn sse_bridge_rewrites_marker_split_across_events() {
        let ctx = BridgeCtx {
            model: Some("subq-savant-1.4-free".to_string()),
            has_tools: true,
            tool_names: vec!["Bash".to_string()],
        };
        let mut bridge = SseBridge::new(ctx);
        let mut stream = String::new();
        stream.push_str(&sse_event(Some(""), None));
        for piece in [
            "已有痕迹\n\n", "[t", "ool", " call", " call", "_7", "]", " Bash", "({",
            "\"command\"", ":", "\"pwd\"", "})",
        ] {
            stream.push_str(&sse_event(Some(piece), None));
        }
        stream.push_str(&sse_event(None, Some("stop")));
        stream.push_str("data: [DONE]\n\n");

        let mut out = Vec::new();
        for chunk in stream.as_bytes().chunks(7) {
            bridge.feed(chunk, &mut out);
        }
        bridge.flush_tail(&mut out);
        let text = String::from_utf8(out.clone()).unwrap();
        assert_eq!(bridge.converted, 1);
        assert!(!text.contains("[tool call"));
        assert_eq!(streamed_text(&out).trim_end(), "已有痕迹");
        assert_eq!(
            streamed_tool_calls(&out),
            vec![("Bash".to_string(), "{\"command\":\"pwd\"}".to_string())]
        );
        assert!(text.contains("\"finish_reason\":\"tool_calls\""));
        assert!(text.contains("[DONE]"));
    }

    #[test]
    fn sse_bridge_rewrites_two_calls_split_across_events() {
        let ctx = BridgeCtx {
            model: Some("subq-savant-1.4-free".to_string()),
            has_tools: true,
            tool_names: vec!["Read".to_string(), "Grep".to_string()],
        };
        let mut bridge = SseBridge::new(ctx);
        let mut stream = String::new();
        stream.push_str(&sse_event(Some(""), None));
        for piece in [
            "先读一下。\n\n", "[t", "ool", " call", " call", "_a", "]", " Read", "({\"file_path\"",
            ":", "\"C:\\\\x.h\"", "})", "\n", "[t", "ool", " call", " call", "_b", "]", " Grep",
            "({\"pattern\"", ":", "\"quit\"", "})",
        ] {
            stream.push_str(&sse_event(Some(piece), None));
        }
        stream.push_str(&sse_event(None, Some("stop")));
        stream.push_str("data: [DONE]\n\n");

        let mut out = Vec::new();
        for chunk in stream.as_bytes().chunks(11) {
            bridge.feed(chunk, &mut out);
        }
        bridge.flush_tail(&mut out);
        let text = String::from_utf8(out.clone()).unwrap();
        assert_eq!(bridge.converted, 2);
        assert!(!text.contains("[tool call"));
        assert_eq!(streamed_text(&out).trim_end(), "先读一下。");
        let calls = streamed_tool_calls(&out);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "Read");
        assert_eq!(calls[1].0, "Grep");
        assert!(text.contains("\"finish_reason\":\"tool_calls\""));
    }

    #[test]
    fn sse_bridge_handles_content_and_finish_in_one_event() {
        let ctx = BridgeCtx {
            has_tools: true,
            tool_names: vec!["Bash".to_string()],
            ..Default::default()
        };
        let mut bridge = SseBridge::new(ctx);
        let mut stream = String::new();
        stream.push_str(&sse_event(Some("好了\n[tool call call_9] Bash({})"), Some("stop")));
        stream.push_str("data: [DONE]\n\n");
        let mut out = Vec::new();
        bridge.feed(stream.as_bytes(), &mut out);
        bridge.flush_tail(&mut out);
        let text = String::from_utf8(out.clone()).unwrap();
        assert_eq!(bridge.converted, 1);
        assert!(!text.contains("[tool call"));
        assert_eq!(streamed_text(&out), "好了");
        assert!(text.contains("\"finish_reason\":\"tool_calls\""));
    }

    #[test]
    fn sse_bridge_keeps_truncated_call_as_text() {
        let ctx = BridgeCtx {
            has_tools: true,
            tool_names: vec!["Bash".to_string()],
            ..Default::default()
        };
        let mut bridge = SseBridge::new(ctx);
        let mut stream = String::new();
        for piece in ["[t", "ool", " call", " call", "_1", "]", " Bash", "({", "\"command\"", ":", "\"pw"] {
            stream.push_str(&sse_event(Some(piece), None));
        }
        stream.push_str(&sse_event(None, Some("length")));
        stream.push_str("data: [DONE]\n\n");
        let mut out = Vec::new();
        bridge.feed(stream.as_bytes(), &mut out);
        bridge.flush_tail(&mut out);
        let text = String::from_utf8(out.clone()).unwrap();
        assert_eq!(bridge.converted, 0);
        assert_eq!(
            streamed_text(&out),
            "[tool call call_1] Bash({\"command\":\"pw"
        );
        assert!(!text.contains("\"tool_calls\""));
    }

    #[test]
    fn marker_prefix_suffix_len_matches_proper_prefixes() {
        assert_eq!(marker_prefix_suffix_len("abc"), 0);
        assert_eq!(marker_prefix_suffix_len("abc["), 1);
        assert_eq!(marker_prefix_suffix_len("abc[t"), 2);
        assert_eq!(marker_prefix_suffix_len("abc[tool call"), 10);
        assert_eq!(marker_prefix_suffix_len("abc[tool call "), 0);
        assert_eq!(marker_prefix_suffix_len("[tool"), 5);
        assert_eq!(marker_prefix_suffix_len("<"), 1);
        assert_eq!(marker_prefix_suffix_len("<tool"), 5);
        assert_eq!(marker_prefix_suffix_len("<tool call"), 10);
    }

    #[test]
    fn parses_angle_bracket_call_without_closing_bracket() {
        let calls = parse_text_tool_calls(
            "先跑一下\n<tool call call_9 Bash({\"command\":\"pwd\"})",
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_9");
        assert_eq!(calls[0].name, "Bash");
        assert_eq!(calls[0].arguments, "{\"command\":\"pwd\"}");
    }

    /// The 05:02 failure: the model drifted to `<tool call <id> Name(json)`
    /// (no `]`) and the response carried it as plain text.
    #[test]
    fn sse_bridge_rewrites_angle_bracket_call_split_across_events() {
        let ctx = BridgeCtx {
            model: Some("subq-savant-1.4-free".to_string()),
            has_tools: true,
            tool_names: vec!["Bash".to_string()],
        };
        let mut bridge = SseBridge::new(ctx);
        let mut stream = String::new();
        stream.push_str(&sse_event(Some(""), None));
        for piece in [
            "先探测一下。\n\n<", "tool", " call", " call", "_4e5f", " Bash", "({",
            "\"command\"", ":", "\"pwd\"", "})",
        ] {
            stream.push_str(&sse_event(Some(piece), None));
        }
        stream.push_str(&sse_event(None, Some("stop")));
        stream.push_str("data: [DONE]\n\n");

        let mut out = Vec::new();
        for chunk in stream.as_bytes().chunks(5) {
            bridge.feed(chunk, &mut out);
        }
        bridge.flush_tail(&mut out);
        let text = String::from_utf8(out.clone()).unwrap();
        assert_eq!(bridge.converted, 1);
        assert!(!text.contains("<tool call"));
        assert_eq!(streamed_text(&out).trim_end(), "先探测一下。");
        assert_eq!(
            streamed_tool_calls(&out),
            vec![("Bash".to_string(), "{\"command\":\"pwd\"}".to_string())]
        );
        assert!(text.contains("\"finish_reason\":\"tool_calls\""));
    }

    #[test]
    fn parses_glued_call_id_with_angle_brackets() {
        let calls = parse_text_tool_calls(
            "<tool call_1f2a3b4c5d6e7f8a9b0c1d2e> Edit({\"file_path\":\"x\",\"old_string\":\"a\",\"new_string\":\"b\"})",
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_1f2a3b4c5d6e7f8a9b0c1d2e");
        assert_eq!(calls[0].name, "Edit");
        assert!(calls[0].arguments.contains("\"file_path\":\"x\""));
    }

    /// 05:0x failure #4: `<tool call_<id>> Name(json)` — the `call` keyword is
    /// glued to the id, so `<tool call ` never matches.
    #[test]
    fn sse_bridge_rewrites_glued_id_call_split_across_events() {
        let ctx = BridgeCtx {
            model: Some("subq-savant-1.4-free".to_string()),
            has_tools: true,
            tool_names: vec!["Edit".to_string()],
        };
        let mut bridge = SseBridge::new(ctx);
        let mut stream = String::new();
        stream.push_str(&sse_event(Some(""), None));
        for piece in [
            "我加诊断。\n\n<", "tool", " call", "_1f2a", ">", " Edit", "({",
            "\"file_path\"", ":", "\"x\"", "})",
        ] {
            stream.push_str(&sse_event(Some(piece), None));
        }
        stream.push_str(&sse_event(None, Some("stop")));
        stream.push_str("data: [DONE]\n\n");

        let mut out = Vec::new();
        for chunk in stream.as_bytes().chunks(4) {
            bridge.feed(chunk, &mut out);
        }
        bridge.flush_tail(&mut out);
        let text = String::from_utf8(out.clone()).unwrap();
        assert_eq!(bridge.converted, 1);
        assert!(!text.contains("<tool call_1f2a"));
        assert_eq!(streamed_text(&out).trim_end(), "我加诊断。");
        let calls = streamed_tool_calls(&out);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "Edit");
        assert!(text.contains("\"finish_reason\":\"tool_calls\""));
    }

    /// 05:0x failure #4 with realistic escaped arguments: braces and quoted
    /// words inside `old_string`/`new_string` must not end the JSON early.
    #[test]
    fn parses_glued_id_call_with_braces_and_quotes_inside_arguments() {
        let text = r#"<tool call_1f2a3b4c5d6e7f8a9b0c1d2e> Edit({"file_path":"C:\\Users\\Administrator\\Desktop\\DSH Future\\l4\\shell\\src\\helpers\\mainwindow_tail.inc","old_string":"    refreshBackgroundUi();\n    m_bgTray->show();\n}","new_string":"    refreshBackgroundUi();\n    m_bgTray->show();\n    startupTrace(m_bgTray->isVisible() ? \"tray-shown\" : \"tray-show-failed\");\n}"})"#;
        let calls = parse_text_tool_calls(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_1f2a3b4c5d6e7f8a9b0c1d2e");
        assert_eq!(calls[0].name, "Edit");
        assert!(serde_json::from_str::<Value>(&calls[0].arguments).is_ok());
    }

    #[test]
    fn parses_mixed_bracket_styles() {
        let calls = parse_text_tool_calls(
            "a\n[tool call call_1] Read({\"file_path\":\"x\"})\nb\n<tool call call_2 Grep({\"pattern\":\"y\"})",
        );
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "Read");
        assert_eq!(calls[1].name, "Grep");
    }
}
