//! OpenAI- and Anthropic-compatible HTTP server around one engine worker.
pub mod anthropic;
pub mod openai;

use crate::{
    engine::{Finish, Session},
    parser::{Event, Parser, end_ids},
    sampler::{Params, Sampler},
    template::{ChatTemplate, InklingChat},
    tokenizer::{Tokenizer, Utf8Stream},
};
use anyhow::Result;
use axum::{
    Json, Router,
    body::to_bytes,
    extract::Request,
    http::{StatusCode, header},
    response::{IntoResponse, Response, Sse, sse},
    routing::{get, post},
};
use serde_json::{Value, json};
use std::{
    cell::Cell,
    cmp::Reverse,
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{Semaphore, mpsc};
use tokio_stream::wrappers::ReceiverStream;

/// A chat request after mapping from either API.
#[derive(Debug, Default)]
pub struct Chat {
    /// Messages in the template's input form (OpenAI-like, parsed tool arguments).
    pub messages: Vec<Value>,
    pub tools: Vec<Value>,
    pub effort: Option<Value>,
    /// Image sources in prompt order, for the vision encoder.
    pub images: Vec<Value>,
    pub tool_choice: ToolChoice,
    pub generation: Gen,
}

#[derive(Debug, Default, PartialEq)]
pub enum ToolChoice {
    #[default]
    Auto,
    None,
    Required,
    Named(String),
}

#[derive(Debug, Default)]
pub struct Gen {
    pub max_tokens: usize,
    pub params: Params,
    pub stop: Vec<String>,
    pub stream: bool,
}

#[derive(Debug)]
pub enum Msg {
    Event(Event),
    Done(Done),
    Error(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Done {
    pub finish: Finish,
    pub stop_sequence: Option<String>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
}

#[derive(Debug)]
pub struct ApiError {
    pub status: StatusCode,
    pub message: String,
}

pub fn bad_request(message: impl Into<String>) -> ApiError {
    ApiError {
        status: StatusCode::BAD_REQUEST,
        message: message.into(),
    }
}

#[cfg(feature = "vision")]
type RgbImage = inkling_vision::RgbImage;
#[cfg(not(feature = "vision"))]
type RgbImage = ();

struct Job {
    prompt: Vec<u32>,
    /// Image pixels to encode and insert before `prompt[offset]`.
    images: Vec<(usize, RgbImage)>,
    input_rows: usize,
    generation: Gen,
    tool_choice: ToolChoice,
    raw: bool,
}

type QueuedJob = (Job, mpsc::Sender<Msg>);

const MAX_BODY: usize = 8 << 20;
const MAX_PROMPT_BYTES: usize = 1 << 20;
const MAX_IMAGE_BYTES: usize = 1 << 20;
const MAX_IMAGES: usize = 4;
const IO_TIMEOUT: Duration = Duration::from_secs(10);
const INTERNAL_ERROR: &str = "the engine could not complete the request";
const OUTPUT_QUEUE: usize = 64 + inkling_engine::fast::TILE;
const STREAM_OVERLOAD: &str = "request output exceeded the server backlog limit";

pub struct AppState {
    pub tokenizer: Arc<Tokenizer>,
    pub model: String,
    pub defaults: Params,
    pub max_tokens: usize,
    /// The worker's session can encode images.
    pub vision: bool,
    context: usize,
    prep: Arc<Semaphore>,
    jobs: mpsc::Sender<QueuedJob>,
}

pub type State = Arc<AppState>;

fn busy() -> ApiError {
    ApiError {
        status: StatusCode::SERVICE_UNAVAILABLE,
        message: "the request queue is full".into(),
    }
}

async fn prepare<T: Send + 'static>(
    state: &State,
    request: Request,
    f: impl FnOnce(&AppState, Value) -> Result<T, ApiError> + Send + 'static,
) -> Result<(mpsc::OwnedPermit<QueuedJob>, T), ApiError> {
    let reserved = state.jobs.clone().try_reserve_owned().map_err(|_| busy())?;
    let prep = state.prep.clone().try_acquire_owned().map_err(|_| busy())?;
    let content_type = request
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.split(';').next())
        .map(str::trim);
    if !content_type.is_some_and(|s| {
        s.eq_ignore_ascii_case("application/json")
            || (s.starts_with("application/") && s.ends_with("+json"))
    }) {
        return Err(ApiError {
            status: StatusCode::UNSUPPORTED_MEDIA_TYPE,
            message: "Content-Type must be application/json".into(),
        });
    }
    let bytes = tokio::time::timeout(IO_TIMEOUT, to_bytes(request.into_body(), MAX_BODY))
        .await
        .map_err(|_| ApiError {
            status: StatusCode::REQUEST_TIMEOUT,
            message: "request body timed out".into(),
        })?
        .map_err(|e| {
            use std::error::Error as _;
            let too_large = e
                .source()
                .is_some_and(|source| source.is::<http_body_util::LengthLimitError>());
            if too_large {
                ApiError {
                    status: StatusCode::PAYLOAD_TOO_LARGE,
                    message: "request body exceeds 8 MiB".into(),
                }
            } else {
                bad_request("could not read request body")
            }
        })?;
    let state = state.clone();
    tokio::task::spawn_blocking(move || {
        let _prep = prep;
        let Json(body) =
            Json::<Value>::from_bytes(&bytes).map_err(|e| bad_request(e.body_text()))?;
        validate_body(&body)?;
        Ok((reserved, f(&state, body)?))
    })
    .await
    .map_err(|e| {
        eprintln!("request preparation: {e:#}");
        ApiError {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: INTERNAL_ERROR.into(),
        }
    })?
}

fn submit(reserved: mpsc::OwnedPermit<QueuedJob>, job: Job) -> mpsc::Receiver<Msg> {
    let (events, rx) = mpsc::channel(OUTPUT_QUEUE);
    reserved.send((job, events));
    rx
}

impl Chat {
    /// Renders and encodes a chat; control tokens come only from template markup.
    pub fn encode_prompt(&self, tokenizer: &Tokenizer) -> Result<Vec<u32>, ApiError> {
        let tools = if self.tool_choice == ToolChoice::None {
            &[][..]
        } else {
            &self.tools
        };
        let mut rendered = InklingChat
            .render_segments(&self.messages, tools, self.effort.as_ref())
            .map_err(|e| bad_request(e.to_string()))?;
        if let ToolChoice::Named(name) = &self.tool_choice {
            let known = tools
                .iter()
                .any(|t| t.get("function").unwrap_or(t)["name"] == name.as_str());
            if !known {
                return Err(bad_request(format!(
                    "tool_choice names unknown tool {name}"
                )));
            }
            // Prefill the call header; the parser starts in its tool JSON state.
            rendered.0.push(("<|message_model|>".into(), true));
            rendered.0.push((name.clone(), false));
            rendered
                .0
                .push(("<|content_invoke_tool_json|>".into(), true));
        }
        if rendered
            .segments()
            .map(|(text, _)| text.len())
            .sum::<usize>()
            > 2 * MAX_PROMPT_BYTES
        {
            return Err(bad_request("rendered prompt exceeds 2 MiB"));
        }
        tokenizer
            .encode_segments(rendered.segments())
            .map_err(|e| bad_request(e.to_string()))
    }
}

impl AppState {
    fn prepare_chat(&self, mut chat: Chat) -> Result<Job, ApiError> {
        if !chat.images.is_empty() && !self.vision {
            return Err(bad_request(
                "image input needs a vision projector (mmproj); none is loaded",
            ));
        }
        if chat.images.len() > MAX_IMAGES {
            return Err(bad_request("at most four images are supported"));
        }
        validate_chat(&chat)?;
        let mut prompt = chat.encode_prompt(&self.tokenizer)?;
        let offsets = self.tokenizer.take_image_slots(&mut prompt);
        if offsets.len() != chat.images.len() {
            return Err(bad_request("image parts and image sources do not match"));
        }
        let input_rows = prompt.len();
        #[cfg(feature = "vision")]
        let mut input_rows = input_rows;
        #[cfg(feature = "vision")]
        let mut images = Vec::with_capacity(offsets.len());
        #[cfg(not(feature = "vision"))]
        let images = Vec::new();
        #[cfg(feature = "vision")]
        {
            let mut remaining =
                inkling_vision::HTTP_IMAGE_ROWS.min(self.context.saturating_sub(input_rows));
            for (offset, source) in offsets.into_iter().zip(chat.images) {
                let (mime, bytes) = image_bytes(&source)?;
                let (rgb, rows) = inkling_vision::decode_http(&bytes, mime, remaining)
                    .map_err(|e| bad_request(format!("invalid image: {e}")))?;
                images.push((offset, rgb));
                remaining -= rows;
                input_rows += rows;
            }
        }
        self.limit_generation(&mut chat.generation, input_rows)?;
        Ok(Job {
            prompt,
            images,
            input_rows,
            generation: chat.generation,
            tool_choice: chat.tool_choice,
            raw: false,
        })
    }

    fn prepare_raw(&self, prompt: &str, mut generation: Gen) -> Result<Job, ApiError> {
        // A raw prompt is caller-written markup, so control tokens are allowed here.
        if prompt.len() > MAX_PROMPT_BYTES {
            return Err(bad_request("prompt exceeds 1 MiB"));
        }
        let prompt = self
            .tokenizer
            .encode(prompt)
            .map_err(|e| bad_request(e.to_string()))?;
        let input_rows = prompt.len();
        self.limit_generation(&mut generation, input_rows)?;
        Ok(Job {
            prompt,
            images: Vec::new(),
            input_rows,
            generation,
            tool_choice: ToolChoice::Auto,
            raw: true,
        })
    }

    fn limit_generation(&self, generation: &mut Gen, rows: usize) -> Result<(), ApiError> {
        if rows == 0 || rows > self.context {
            return Err(bad_request(format!(
                "prompt must encode to 1..={} rows",
                self.context
            )));
        }
        generation.max_tokens = generation
            .max_tokens
            .min(self.max_tokens)
            .min(self.context - rows);
        Ok(())
    }
}

/// Bounds the aggregate non-image input before template expansion, including schemas.
fn validate_body(body: &Value) -> Result<(), ApiError> {
    if !body.is_object() {
        return Err(bad_request("body must be a JSON object"));
    }
    let mut fields = 0;
    let mut text = 0;
    let mut stack = vec![(body, false)];
    while let Some((value, image_data)) = stack.pop() {
        fields += 1;
        if fields + stack.len() > 16384 {
            return Err(bad_request("request has too many JSON fields"));
        }
        match value {
            Value::Object(map) => {
                if fields + stack.len() + map.len() > 16384 {
                    return Err(bad_request("request has too many JSON fields"));
                }
                for (key, value) in map {
                    text += key.len();
                    let image_data = (key == "data"
                        && map.get("type").is_some_and(|v| v == "base64"))
                        || (matches!(key.as_str(), "url" | "image_url")
                            && value.as_str().is_some_and(|s| s.starts_with("data:image/")));
                    stack.push((value, image_data));
                }
            }
            Value::Array(values) => {
                if fields + stack.len() + values.len() > 16384 {
                    return Err(bad_request("request has too many JSON fields"));
                }
                stack.extend(values.iter().map(|v| (v, false)));
            }
            Value::String(value) => {
                if !image_data {
                    text += value.len();
                } else if value.len() > MAX_IMAGE_BYTES.div_ceil(3) * 4 + 32 {
                    return Err(bad_request("request string exceeds the image data limit"));
                }
            }
            _ => {}
        }
        if text > MAX_PROMPT_BYTES {
            return Err(bad_request("request text and tool schemas exceed 1 MiB"));
        }
    }
    Ok(())
}

fn valid_name(value: Option<&str>, max: usize) -> bool {
    value.is_some_and(|s| {
        !s.is_empty()
            && s.len() <= max
            && s.bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
    })
}

fn validate_chat(chat: &Chat) -> Result<(), ApiError> {
    if chat.messages.len() > 512 || chat.tools.len() > 64 {
        return Err(bad_request("too many messages or tools"));
    }
    if let ToolChoice::Named(name) = &chat.tool_choice
        && !valid_name(Some(name), 64)
    {
        return Err(bad_request("invalid tool choice name"));
    }
    for tool in &chat.tools {
        let f = tool.get("function").unwrap_or(tool);
        if !valid_name(f["name"].as_str(), 64)
            || f.get("parameters")
                .is_some_and(|v| !v.is_null() && !v.is_object())
        {
            return Err(bad_request("invalid tool name or schema"));
        }
    }
    for message in &chat.messages {
        if message
            .get("name")
            .is_some_and(|v| !valid_name(v.as_str(), 64))
            || message
                .get("tool_call_id")
                .is_some_and(|v| !valid_name(v.as_str(), 128))
            || message["content"].as_array().is_some_and(|v| v.len() > 64)
        {
            return Err(bad_request(
                "invalid message name, tool result id, or part count",
            ));
        }
        let calls = message["tool_calls"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_default();
        if calls.len() > 64
            || calls.iter().any(|call| {
                !valid_name(call["id"].as_str(), 128)
                    || !valid_name(call["function"]["name"].as_str(), 64)
                    || !call["function"]["arguments"].is_object()
            })
        {
            return Err(bad_request("invalid tool call id, name, or arguments"));
        }
    }
    Ok(())
}

/// Image file bytes from an OpenAI `image_url` data URI or an Anthropic
/// base64 source. Remote URLs are not fetched.
#[cfg(any(feature = "vision", test))]
fn image_bytes(source: &Value) -> Result<(&str, Vec<u8>), ApiError> {
    let (mime, data) = if let Some(url) = source.get("url").unwrap_or(source).as_str() {
        let (header, data) = url
            .strip_prefix("data:")
            .and_then(|url| url.split_once(','))
            .ok_or_else(|| bad_request("only data: image URLs are supported"))?;
        let mime = header
            .strip_suffix(";base64")
            .ok_or_else(|| bad_request("image data URLs must be base64"))?;
        (mime, data)
    } else if source["type"] == "base64" {
        let mime = source["media_type"]
            .as_str()
            .ok_or_else(|| bad_request("a base64 image source needs media_type"))?;
        let data = source["data"]
            .as_str()
            .ok_or_else(|| bad_request("a base64 image source needs data"))?;
        (mime, data)
    } else {
        return Err(bad_request("only base64 image sources are supported"));
    };
    if !matches!(mime, "image/jpeg" | "image/png" | "image/webp") {
        return Err(bad_request("image type must be JPEG, PNG or WebP"));
    }
    if data.len() > MAX_IMAGE_BYTES.div_ceil(3) * 4 {
        return Err(bad_request("image file exceeds 1 MiB"));
    }
    let bytes = base64(data).ok_or_else(|| bad_request("invalid base64 image data"))?;
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err(bad_request("image file exceeds 1 MiB"));
    }
    Ok((mime, bytes))
}

/// Standard or URL-safe base64, padding optional.
#[cfg(any(feature = "vision", test))]
fn base64(text: &str) -> Option<Vec<u8>> {
    let data = text.trim_end_matches('=');
    let padding = text.len() - data.len();
    let rem = data.len() % 4;
    if rem == 1 || (padding != 0 && (padding > 2 || padding + rem != 4)) || data.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(data.len() / 4 * 3 + 2);
    let (mut bits, mut count) = (0_u32, 0);
    for c in data.bytes() {
        let value = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return None,
        };
        bits = (bits << 6 | u32::from(value)) & 0xffff;
        count += 6;
        if count >= 8 {
            count -= 8;
            out.push((bits >> count) as u8);
        }
    }
    (bits & ((1 << count) - 1) == 0).then_some(out)
}

#[derive(clap::Args)]
pub struct Args {
    #[command(flatten)]
    pub model: crate::cli::ModelArgs,
    #[command(flatten)]
    pub sampling: crate::cli::SamplingArgs,
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    #[arg(long, default_value_t = 8080)]
    pub port: u16,
    /// Requests that may wait behind the running one before the server answers 503.
    #[arg(long, default_value_t = 8)]
    pub queue: usize,
    /// Interleaved inference slots sharing one model.
    #[arg(long = "parallel", alias = "np", default_value_t = 1)]
    pub parallel: usize,
    /// Maximum generated tokens per HTTP request and the default for OpenAI chat.
    #[arg(long, default_value_t = 4096)]
    pub max_tokens: usize,
    /// Inkling2V BF16 projector GGUF; enables image content parts.
    #[cfg(feature = "vision")]
    #[arg(long)]
    pub mmproj: Option<std::path::PathBuf>,
}

pub fn run(args: Args) -> Result<()> {
    anyhow::ensure!(
        (1..=8).contains(&args.parallel),
        "--parallel must be in 1..=8"
    );
    #[cfg(feature = "vision")]
    let mmproj = args.mmproj;
    #[cfg(not(feature = "vision"))]
    let mmproj: Option<std::path::PathBuf> = None;
    if args.parallel > 1 {
        crate::cli::check_slots(&args.model, mmproj.as_deref())?;
    }
    let (gguf, tokenizer) = crate::cli::open(&args.model)?;
    let tokenizer = Arc::new(tokenizer);
    let defaults = args.sampling.apply(Params::from_gguf(gguf));
    let model = gguf
        .get("general.name")
        .and_then(inkling_gguf::Value::as_str)
        .unwrap_or("inkling-2-mini")
        .to_owned();
    let worker_tokenizer = tokenizer.clone();
    let model_args = args.model;
    let state = if args.parallel == 1 {
        start(
            move || crate::cli::session(gguf, &worker_tokenizer, &model_args, mmproj.as_deref()),
            tokenizer,
            model,
            defaults,
            args.max_tokens,
            args.queue,
        )?
    } else {
        let factory = crate::cli::slots(
            gguf,
            &worker_tokenizer,
            &model_args,
            mmproj.as_deref(),
            args.parallel,
        )?;
        let state = start_parallel(
            factory,
            args.parallel,
            tokenizer,
            model,
            defaults,
            args.max_tokens,
            args.queue,
        )?;
        eprintln!("parallel: {} slots, KV on disk per slot", args.parallel);
        state
    };
    tokio::runtime::Runtime::new()?.block_on(async {
        let listener = tokio::net::TcpListener::bind((args.host.as_str(), args.port)).await?;
        eprintln!("Listening on http://{}", listener.local_addr()?);
        axum::serve(listener, router(state)).await?;
        Ok(())
    })
}

pub fn router(state: State) -> Router {
    Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route("/v1/models", get(openai::models))
        .route("/v1/chat/completions", post(openai::chat_completions))
        .route("/v1/completions", post(openai::completions))
        .route("/v1/messages", post(anthropic::messages))
        .route("/v1/messages/count_tokens", post(anthropic::count_tokens))
        .with_state(state)
}

/// Starts the worker on its own thread and returns the shared state.
pub fn start(
    session: impl FnOnce() -> Result<Session<'static>> + Send + 'static,
    tokenizer: Arc<Tokenizer>,
    model: String,
    defaults: Params,
    max_tokens: usize,
    queue: usize,
) -> Result<State> {
    anyhow::ensure!(
        (1..=256).contains(&queue) && max_tokens > 0,
        "invalid server queue or token limit"
    );
    let (jobs, rx) = mpsc::channel(queue);
    let (ready_tx, ready) = std::sync::mpsc::channel();
    let worker_tokenizer = tokenizer.clone();
    std::thread::spawn(move || match session() {
        Ok(session) => {
            let _ = ready_tx.send(Ok((session.has_vision(), session.context_limit())));
            worker(session, &worker_tokenizer, rx);
        }
        Err(error) => {
            let _ = ready_tx.send(Err(error));
        }
    });
    let (vision, context) = ready.recv()??;
    Ok(Arc::new(AppState {
        tokenizer,
        model,
        defaults,
        max_tokens,
        vision,
        context,
        prep: Arc::new(Semaphore::new(2)),
        jobs,
    }))
}

/// Starts the dispatcher and builds one session inside each slot's worker thread.
pub fn start_parallel(
    factory: impl Fn(usize) -> Result<Session<'static>> + Send + Sync + 'static,
    n: usize,
    tokenizer: Arc<Tokenizer>,
    model: String,
    defaults: Params,
    max_tokens: usize,
    queue: usize,
) -> Result<State> {
    anyhow::ensure!((2..=8).contains(&n), "parallel slot count must be in 2..=8");
    anyhow::ensure!(
        (1..=256).contains(&queue) && max_tokens > 0,
        "invalid server queue or token limit"
    );
    let (jobs, mut rx) = mpsc::channel::<QueuedJob>(queue);
    let (done, finished) = std::sync::mpsc::channel();
    let factory = Arc::new(factory);
    let mut workers = Vec::with_capacity(n);
    let mut context = usize::MAX;
    for slot in 0..n {
        let (tx, rx) = std::sync::mpsc::channel::<QueuedJob>();
        let (ready_tx, ready) = std::sync::mpsc::channel();
        let factory = factory.clone();
        let tokenizer = tokenizer.clone();
        let done = done.clone();
        std::thread::Builder::new().spawn(move || {
            let mut session = match factory(slot) {
                Ok(session) => session,
                Err(error) => {
                    let _ = ready_tx.send(Err(error));
                    return;
                }
            };
            let _ = ready_tx.send(Ok(session.context_limit()));
            while let Ok((job, events)) = rx.recv() {
                let msg = (!events.is_closed()).then(|| {
                    run_job(&mut session, &tokenizer, job, &events).unwrap_or_else(|e| {
                        if !events.is_closed() {
                            eprintln!("request failed: {e:#}");
                        }
                        Msg::Error(INTERNAL_ERROR.into())
                    })
                });
                // Make the slot available before the client can send its next turn.
                let finished = done.send((slot, session.fed().to_vec()));
                if let Some(msg) = msg {
                    let _ = events.try_send(msg);
                }
                if finished.is_err() {
                    break;
                }
            }
        })?;
        context = context.min(ready.recv()??);
        workers.push(tx);
    }
    drop(done);
    std::thread::Builder::new().spawn(move || {
        let mut idle: Vec<_> = (0..n).map(|slot| (slot, Vec::new(), 0)).collect();
        let mut last_used = 0;
        let mut mark_idle = |(slot, fed)| {
            last_used += 1;
            (slot, fed, last_used)
        };
        loop {
            // Leave requests in the bounded queue until a slot can take one.
            if idle.is_empty() {
                let Ok(slot) = finished.recv() else { break };
                idle.push(mark_idle(slot));
            }
            let Some((job, events)) = rx.blocking_recv() else {
                break;
            };
            if events.is_closed() {
                continue;
            }
            idle.extend(finished.try_iter().map(&mut mark_idle));
            let slot = pick(&idle, &job.prompt);
            idle.retain(|(id, ..)| *id != slot);
            if workers[slot].send((job, events)).is_err() {
                break;
            }
        }
    })?;
    Ok(Arc::new(AppState {
        tokenizer,
        model,
        defaults,
        max_tokens,
        vision: false,
        context,
        prep: Arc::new(Semaphore::new(2)),
        jobs,
    }))
}

fn pick(idle: &[(usize, impl AsRef<[u32]>, u64)], prompt: &[u32]) -> usize {
    idle.iter()
        .min_by_key(|(slot, fed, last_used)| {
            let common = fed
                .as_ref()
                .iter()
                .zip(prompt)
                .take_while(|(a, b)| a == b)
                .count();
            (Reverse(common), *last_used, *slot)
        })
        .expect("dispatch requires an idle slot")
        .0
}

fn worker(mut session: Session<'_>, tokenizer: &Tokenizer, mut rx: mpsc::Receiver<QueuedJob>) {
    while let Some((job, events)) = rx.blocking_recv() {
        if events.is_closed() {
            continue;
        }
        let msg = run_job(&mut session, tokenizer, job, &events).unwrap_or_else(|e| {
            if !events.is_closed() {
                eprintln!("request failed: {e:#}");
            }
            Msg::Error(INTERNAL_ERROR.into())
        });
        // A stalled client forfeits the response when the bounded backlog fills.
        let _ = events.try_send(msg);
    }
}

fn run_job(
    session: &mut Session<'_>,
    tokenizer: &Tokenizer,
    job: Job,
    events: &mpsc::Sender<Msg>,
) -> Result<Msg> {
    let mut sampler = Sampler::new(job.generation.params.clone());
    if job.tool_choice == ToolChoice::Required {
        // Forbid plain text and ending the turn until a tool call is complete.
        let text = tokenizer.special_id("<|content_text|>");
        sampler.banned = text.into_iter().chain(end_ids(tokenizer)).collect();
    }
    let mut parser = match &job.tool_choice {
        ToolChoice::Named(name) => Parser::forced_tool(name.clone()),
        _ => Parser::default(),
    };
    let mut utf8 = Utf8Stream::default();
    let mut stop = StopFilter::new(&job.generation.stop);
    let (mut completion, mut ended) = (0, false);
    let overrun = Cell::new(false);
    let cancelled = || overrun.get() || events.is_closed();
    let send = |event: Event| {
        if !cancelled() && events.try_send(Msg::Event(event)).is_err() {
            overrun.set(true);
        }
    };
    #[cfg(feature = "vision")]
    let images = {
        let mut images = Vec::new();
        for (offset, rgb) in job.images {
            if events.is_closed() {
                return Ok(Msg::Error(STREAM_OVERLOAD.into()));
            }
            let encoder = session
                .vision
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("no vision projector is loaded"))?;
            let rows =
                encoder.encode_rgb(rgb, inkling_vision::Arithmetic::Bf16, || events.is_closed())?;
            images.push((offset, rows.into_vec()));
        }
        images
    };
    #[cfg(not(feature = "vision"))]
    let images = {
        debug_assert!(job.images.is_empty());
        Vec::new()
    };
    let (finish, reused) = session.generate_cancellable(
        &job.prompt,
        &images,
        job.generation.max_tokens,
        &mut sampler,
        Some(&cancelled),
        |id, sampler| {
            completion += 1;
            let piece = tokenizer.piece(id).unwrap_or_default();
            let events = if !job.raw {
                parser.push_token(tokenizer, id)
            } else if tokenizer.is_end(id) {
                vec![]
            } else {
                vec![Event::Text(utf8.push(piece))]
            };
            for event in events {
                match event {
                    Event::Text(text) => {
                        let (ready, matched) = stop.push(&text);
                        if !ready.is_empty() {
                            send(Event::Text(ready));
                        }
                        if matched.is_some() {
                            stop.matched = matched;
                            return Ok(false);
                        }
                    }
                    Event::End => ended = true,
                    Event::Error(error) => eprintln!("model output: {error}"),
                    event @ Event::ToolCall { .. } => {
                        sampler.banned.clear();
                        send(event);
                        // A forced call skips the model's own planning; end the turn here.
                        ended |= matches!(job.tool_choice, ToolChoice::Named(_));
                    }
                    event => send(event),
                }
            }
            Ok(!cancelled() && !ended)
        },
    )?;
    if cancelled() {
        return Ok(Msg::Error(STREAM_OVERLOAD.into()));
    }
    let mut tail = parser.finish();
    tail.push(Event::Text(utf8.finish()));
    for event in tail {
        match event {
            // Text after a matched stop sequence is dropped.
            Event::Text(_) if stop.matched.is_some() => {}
            Event::Text(text) => {
                let (ready, matched) = stop.push(&text);
                if !ready.is_empty() {
                    send(Event::Text(ready));
                }
                stop.matched = matched;
            }
            Event::Error(error) => eprintln!("model output: {error}"),
            event => send(event),
        }
    }
    if stop.matched.is_none() && !stop.held.is_empty() {
        send(Event::Text(std::mem::take(&mut stop.held)));
    }
    let finish = if ended || stop.matched.is_some() {
        Finish::Stop
    } else {
        finish
    };
    eprintln!(
        "request: {} prompt tokens ({reused} reused), {completion} generated, {finish:?}",
        job.input_rows
    );
    Ok(Msg::Done(Done {
        finish,
        stop_sequence: stop.matched,
        prompt_tokens: job.input_rows,
        completion_tokens: completion,
    }))
}

/// Cuts text at the first stop sequence, holding back a possible partial match.
pub struct StopFilter<'s> {
    stops: &'s [String],
    held: String,
    matched: Option<String>,
}

impl<'s> StopFilter<'s> {
    pub fn new(stops: &'s [String]) -> Self {
        Self {
            stops,
            held: String::new(),
            matched: None,
        }
    }

    /// Returns text safe to emit and the stop sequence that matched, if any.
    pub fn push(&mut self, text: &str) -> (String, Option<String>) {
        self.held.push_str(text);
        let first = self
            .stops
            .iter()
            .filter(|s| !s.is_empty())
            .filter_map(|s| self.held.find(s.as_str()).map(|at| (at, s)))
            .min();
        if let Some((at, stop)) = first {
            let ready = self.held[..at].to_owned();
            self.held.clear();
            return (ready, Some(stop.clone()));
        }
        let max_partial = self
            .stops
            .iter()
            .map(String::len)
            .max()
            .unwrap_or(0)
            .saturating_sub(1);
        let keep = (1..=self.held.len().min(max_partial))
            .rev()
            .filter(|&n| self.held.is_char_boundary(self.held.len() - n))
            .find(|&n| {
                self.stops
                    .iter()
                    .any(|s| s.starts_with(&self.held[self.held.len() - n..]))
            })
            .unwrap_or(0);
        let ready = self.held.drain(..self.held.len() - keep).collect();
        (ready, None)
    }
}

/// The non-streaming result: events with adjacent deltas joined.
#[derive(Debug, Default)]
pub struct Reply {
    pub items: Vec<Event>,
    pub done: Option<Done>,
}

impl Reply {
    pub fn add(&mut self, event: Event) {
        match (self.items.last_mut(), event) {
            (Some(Event::Text(a)), Event::Text(b))
            | (Some(Event::Reasoning(a)), Event::Reasoning(b)) => a.push_str(&b),
            (_, event) => self.items.push(event),
        }
    }

    pub fn has_tool_calls(&self) -> bool {
        self.items
            .iter()
            .any(|e| matches!(e, Event::ToolCall { .. }))
    }
}

pub async fn collect(mut rx: mpsc::Receiver<Msg>) -> Result<Reply, ApiError> {
    let mut reply = Reply::default();
    while let Some(msg) = rx.recv().await {
        match msg {
            Msg::Event(event) => reply.add(event),
            Msg::Done(done) => reply.done = Some(done),
            Msg::Error(message) => {
                return Err(ApiError {
                    status: if message == STREAM_OVERLOAD {
                        StatusCode::SERVICE_UNAVAILABLE
                    } else {
                        StatusCode::INTERNAL_SERVER_ERROR
                    },
                    message,
                });
            }
        }
    }
    if reply.done.is_none() {
        return Err(ApiError {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message: STREAM_OVERLOAD.into(),
        });
    }
    Ok(reply)
}

/// One SSE frame: optional `event:` name and the `data:` payload.
pub type Frame = (Option<&'static str>, String);

/// Streams the frames `on` produces for every message, then `on(None)`.
/// A client disconnect closes the channels, which cancels the job.
pub fn sse(
    mut rx: mpsc::Receiver<Msg>,
    mut on: impl FnMut(Option<Msg>) -> Vec<Frame> + Send + 'static,
) -> Response {
    let (tx, out) = mpsc::channel::<Result<sse::Event, Infallible>>(64);
    tokio::spawn(async move {
        let mut finished = false;
        loop {
            let msg = tokio::select! {
                biased;
                _ = tx.closed() => return,
                msg = rx.recv() => msg,
            };
            let last = msg.is_none();
            let mut frames = if last && !finished {
                on(Some(Msg::Error(STREAM_OVERLOAD.into())))
            } else {
                Vec::new()
            };
            finished |= matches!(msg, Some(Msg::Done(_) | Msg::Error(_)));
            frames.extend(on(msg));
            for (name, data) in frames {
                let event = sse::Event::default().data(data);
                let event = if let Some(name) = name {
                    event.event(name)
                } else {
                    event
                };
                if !matches!(
                    tokio::time::timeout(IO_TIMEOUT, tx.send(Ok(event))).await,
                    Ok(Ok(()))
                ) {
                    return;
                }
            }
            if last {
                return;
            }
        }
    });
    Sse::new(ReceiverStream::new(out)).into_response()
}

pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub fn new_id(prefix: &str) -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    format!(
        "{prefix}{:x}{:04x}",
        nanos,
        NEXT.fetch_add(1, Ordering::Relaxed) & 0xffff
    )
}

/// Reads sampling fields shared by both APIs; `max_tokens` is set by the caller.
pub fn gen_params(body: &Value, defaults: &Params) -> Result<Gen, ApiError> {
    let mut params = defaults.clone();
    let set =
        |slot: &mut f32, key: &str, range: std::ops::RangeInclusive<f64>| -> Result<(), ApiError> {
            if !body[key].is_null() {
                let x = body[key]
                    .as_f64()
                    .filter(|v| range.contains(v))
                    .ok_or_else(|| bad_request(format!("{key} must be a number in {range:?}")))?;
                *slot = x as f32;
            }
            Ok(())
        };
    set(&mut params.temperature, "temperature", 0. ..=2.)?;
    set(&mut params.top_p, "top_p", 0. ..=1.)?;
    set(&mut params.min_p, "min_p", 0. ..=1.)?;
    set(&mut params.presence_penalty, "presence_penalty", -2. ..=2.)?;
    set(
        &mut params.frequency_penalty,
        "frequency_penalty",
        -2. ..=2.,
    )?;
    set(
        &mut params.repeat_penalty,
        "repetition_penalty",
        0.01..=100.,
    )?;
    set(&mut params.repeat_penalty, "repeat_penalty", 0.01..=100.)?;
    if !body["top_k"].is_null() {
        params.top_k = body["top_k"]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| bad_request("top_k must be a nonnegative integer"))?;
    }
    if !body["seed"].is_null() {
        params.seed = Some(
            body["seed"]
                .as_i64()
                .ok_or_else(|| bad_request("seed must be an integer"))? as u64,
        );
    }
    let stop = match body
        .get("stop")
        .or(body.get("stop_sequences"))
        .unwrap_or(&Value::Null)
    {
        Value::Null => vec![],
        Value::String(s) => vec![s.clone()],
        Value::Array(items) if items.len() <= 4 => items
            .iter()
            .map(|s| {
                s.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| bad_request("stop must be strings"))
            })
            .collect::<Result<_, _>>()?,
        _ => return Err(bad_request("stop must contain at most four strings")),
    };
    if stop.iter().any(|s| s.is_empty() || s.len() > 256) {
        return Err(bad_request("stop sequences must be 1..=256 bytes"));
    }
    Ok(Gen {
        max_tokens: 0,
        params,
        stop,
        stream: boolean(body, "stream")?,
    })
}

fn boolean(body: &Value, key: &str) -> Result<bool, ApiError> {
    match &body[key] {
        Value::Null => Ok(false),
        value => value
            .as_bool()
            .ok_or_else(|| bad_request(format!("{key} must be a boolean"))),
    }
}

/// Reads a positive integer field, if present.
pub fn count(body: &Value, key: &str) -> Result<Option<usize>, ApiError> {
    match &body[key] {
        Value::Null => Ok(None),
        v => v
            .as_u64()
            .filter(|&n| n > 0)
            .and_then(|n| usize::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| bad_request(format!("{key} must be a positive integer"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_prefers_longest_prefix_then_least_recently_used() {
        let idle = [
            (2, &[1, 2][..], 7),
            (0, &[1, 3][..], 1),
            (1, &[1, 2][..], 5),
        ];
        assert_eq!(pick(&idle, &[1, 2, 3]), 1);
        assert_eq!(pick(&idle, &[1, 3, 2]), 0);
        assert_eq!(pick(&idle, &[9]), 0);
    }

    struct TestEngine {
        logits: [f32; 256],
    }

    impl crate::engine::Engine for TestEngine {
        fn reset(&mut self, _: usize) -> Result<()> {
            self.logits[b'!' as usize] = 1.;
            Ok(())
        }

        fn feed(&mut self, tokens: &[u32]) -> Result<&[f32]> {
            anyhow::ensure!(
                tokens != b"fail".iter().copied().map(u32::from).collect::<Vec<_>>(),
                "private engine error with a local path"
            );
            Ok(&self.logits)
        }
    }

    fn test_state(ctx: usize, max: usize) -> State {
        start(
            move || {
                Ok(Session::new(
                    Box::new(TestEngine { logits: [0.; 256] }),
                    ctx,
                    vec![],
                ))
            },
            Arc::new(Tokenizer::for_test()),
            "test".into(),
            Params::greedy(),
            max,
            2,
        )
        .unwrap()
    }

    fn request(value: Value) -> Request {
        Request::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .body(axum::body::Body::from(value.to_string()))
            .unwrap()
    }

    #[tokio::test]
    async fn count_tokens_rejects_every_non_object_and_releases_reservations() {
        let state = test_state(2048, 128);
        for body in [json!([]), json!(1), json!(true), json!("x"), Value::Null] {
            let response =
                anthropic::count_tokens(axum::extract::State(state.clone()), request(body)).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        }
        let response = anthropic::count_tokens(
            axum::extract::State(state.clone()),
            request(json!({"messages": [{"role": "user", "content": "hi"}]})),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(state.jobs.capacity(), 2);
    }

    #[tokio::test]
    async fn admission_checks_queue_before_reading_and_enforces_body_limit() {
        let state = test_state(2048, 128);
        let a = state.jobs.clone().try_reserve_owned().unwrap();
        let b = state.jobs.clone().try_reserve_owned().unwrap();
        let rejected = prepare(&state, request(json!({})), |_, _| -> Result<(), ApiError> {
            unreachable!()
        })
        .await;
        assert_eq!(
            rejected.err().unwrap().status,
            StatusCode::SERVICE_UNAVAILABLE
        );
        drop((a, b));
        let oversized = Request::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .body(axum::body::Body::from(vec![0; MAX_BODY + 1]))
            .unwrap();
        let rejected = prepare(&state, oversized, |_, _| -> Result<(), ApiError> {
            unreachable!()
        })
        .await;
        assert_eq!(
            rejected.err().unwrap().status,
            StatusCode::PAYLOAD_TOO_LARGE
        );
        assert!(validate_body(&json!({"messages": ["a".repeat(MAX_PROMPT_BYTES)]})).is_err());
        assert!(validate_body(&json!({"n": vec![0; 16384]})).is_err());
    }

    #[tokio::test]
    async fn huge_budget_finishes_at_context_and_engine_errors_are_generic() {
        let state = test_state(9, 8);
        let response = openai::completions(
            axum::extract::State(state.clone()),
            request(json!({"prompt": "1234567", "max_tokens": u64::MAX})),
        )
        .await
        .unwrap();
        let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["choices"][0]["text"], "!!");
        assert_eq!(body["choices"][0]["finish_reason"], "length");
        assert_eq!(body["usage"]["completion_tokens"], 2);
        let err = openai::completions(
            axum::extract::State(state),
            request(json!({"prompt": "fail", "max_tokens": 1})),
        )
        .await
        .err()
        .unwrap();
        assert_eq!(err.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(err.message, INTERNAL_ERROR);
    }

    #[tokio::test]
    async fn saturated_output_leaves_the_worker_available() {
        let state = test_state(256, 200);
        let job = state
            .prepare_raw(
                "a",
                Gen {
                    max_tokens: 200,
                    params: Params::greedy(),
                    ..Gen::default()
                },
            )
            .unwrap();
        let stalled = submit(state.jobs.clone().try_reserve_owned().unwrap(), job);
        let response = tokio::time::timeout(
            Duration::from_secs(2),
            openai::completions(
                axum::extract::State(state),
                request(json!({"prompt": "b", "max_tokens": 1})),
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(stalled.len(), OUTPUT_QUEUE);
    }

    #[tokio::test]
    async fn dropping_sse_cancels_while_waiting_for_the_first_event() {
        let (tx, rx) = mpsc::channel(1);
        let reply = sse(rx, |_| unreachable!());
        drop(reply);
        tokio::time::timeout(Duration::from_secs(1), tx.closed())
            .await
            .unwrap();
    }

    #[test]
    fn validates_sampling_stop_and_tool_controls() {
        for body in [
            json!({"temperature": 1e100}),
            json!({"repeat_penalty": 0}),
            json!({"top_k": 0.5}),
            json!({"stream": "yes"}),
            json!({"stop": ["1", "2", "3", "4", "5"]}),
            json!({"stop_sequences": ["x".repeat(257)]}),
        ] {
            assert!(gen_params(&body, &Params::default()).is_err());
        }
        let chat = Chat {
            tool_choice: ToolChoice::Named("<|message_user|>".into()),
            ..Chat::default()
        };
        assert!(validate_chat(&chat).is_err());
    }

    #[cfg(feature = "vision")]
    #[tokio::test]
    async fn count_and_prepared_usage_include_image_rows() {
        let mut state = test_state(2048, 128);
        Arc::get_mut(&mut state).unwrap().vision = true;
        let body = json!({"max_tokens": 1, "messages": [{"role": "user", "content": [{
            "type": "image", "source": {"type": "base64", "media_type": "image/png",
            "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC"}
        }]}]});
        let job = state
            .prepare_chat(anthropic::messages_request(&body, &state.defaults).unwrap())
            .unwrap();
        assert_eq!(job.input_rows, job.prompt.len() + 1);
        let response =
            anthropic::count_tokens(axum::extract::State(state.clone()), request(body.clone()))
                .await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&bytes).unwrap()["input_tokens"],
            job.input_rows
        );
        let mut bad = body;
        bad["messages"][0]["content"][0]["source"]["media_type"] = "image/jpeg".into();
        let response = anthropic::count_tokens(axum::extract::State(state), request(bad)).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[test]
    fn decodes_base64_image_sources() {
        assert_eq!(base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64("_-8").unwrap(), [0xff, 0xef]);
        for invalid in ["a b", "a", "====", "aA=", "aA===", "aB==", "aA=A", "aGVs="] {
            assert!(base64(invalid).is_none(), "{invalid}");
        }
        let url = json!({"url": "data:image/png;base64,aGk="});
        assert_eq!(image_bytes(&url).unwrap(), ("image/png", b"hi".to_vec()));
        let source = json!({"type": "base64", "media_type": "image/png", "data": "aGk"});
        assert_eq!(image_bytes(&source).unwrap(), ("image/png", b"hi".to_vec()));
        assert!(image_bytes(&json!({"url": "https://example.com/a.png"})).is_err());
    }

    #[test]
    fn stop_filter_keeps_the_entire_partial_prefix_at_every_split() {
        let stops = ["éEND".to_owned()];
        for split in "éEND".char_indices().map(|(i, _)| i).skip(1) {
            let mut f = StopFilter::new(&stops);
            assert_eq!(f.push(&stops[0][..split]), (String::new(), None));
            assert_eq!(
                f.push(&stops[0][split..]),
                (String::new(), Some(stops[0].clone()))
            );
        }
    }

    #[test]
    fn stop_filter_holds_partial_matches() {
        let stops = vec!["END".to_owned(), "é!".to_owned()];
        let mut f = StopFilter::new(&stops);
        assert_eq!(f.push("abE"), ("ab".into(), None));
        assert_eq!(f.push("Nx"), ("ENx".into(), None));
        assert_eq!(f.push("yé"), ("y".into(), None));
        assert_eq!(f.push("!z"), ("".into(), Some("é!".into())));
    }
}
