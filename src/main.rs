use std::fmt;
use std::io;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Request, Response, StatusCode};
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
            (reqwest::Body::from(bytes), header)
        }
    };

    let mut url = state.upstream_url.clone();
    url.set_path(&target);
    url.set_query(uri.query());

    let request = state
        .client
        .request(method.clone(), url)
        .header("content-type", header_or(&parts.headers, "content-type", "application/json"))
        .header("accept", header_or(&parts.headers, "accept", "application/json"))
        .header("accept-encoding", "identity")
        .header("authorization", state.auth_header.clone())
        .header("user-agent", state.user_agent.clone())
        .header("x-opencode-session", session_header)
        .body(upstream_body);

    let upstream = match request.send().await {
        Ok(r) => r,
        Err(e) => {
            state.logger.log(format!("ERR {target} {e}"));
            return error_response(StatusCode::BAD_GATEWAY, &e.to_string());
        }
    };

    let status = upstream.status();
    state
        .logger
        .log(format!("{method} {target} -> {}", status.as_u16()));

    let mut builder = Response::builder().status(status);
    for (name, value) in upstream.headers() {
        if !is_hop_by_hop(name) {
            builder = builder.header(name.clone(), value.clone());
        }
    }

    let mut source = upstream.bytes_stream();
    let stream = async_stream::stream! {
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
                Ok(Some(Ok(chunk))) => yield Ok::<Bytes, io::Error>(chunk),
                Ok(Some(Err(e))) => {
                    yield Err::<Bytes, io::Error>(io::Error::new(io::ErrorKind::Other, e));
                    break;
                }
            }
        }
    };

    builder
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| error_response(StatusCode::INTERNAL_SERVER_ERROR, "invalid response"))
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
}
