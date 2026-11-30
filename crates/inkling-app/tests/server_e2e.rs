use inkling_app::{cli, sampler::Params, server};
use serde_json::{Value, json};
use std::{path::PathBuf, sync::Arc};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

async fn post(addr: std::net::SocketAddr, path: &str, body: &Value) -> String {
    let body = body.to_string();
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).await.unwrap();
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    response
}

fn json_body(response: &str) -> Value {
    serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap()
}

#[test]
#[ignore = "runs the real model"]
fn twelve_tokens_through_each_api() {
    let args = cli::ModelArgs {
        spec: Default::default(),
        model: std::env::var_os("INKLING_MODEL")
            .map(PathBuf::from)
            .unwrap_or_else(cli::default_model),
        threads: 4,
        ctx: 4096,
        reference: false,
        cache: cli::CacheArgs {
            cache_type_k: None,
            cache_type_v: None,
            ..Default::default()
        },
        experts: cli::ExpertArgs::default(),
        state_dir: None,
        state_gib: 1.,
        state_ttl_hours: 168,
        no_reuse: false,
    };
    let (gguf, tokenizer) = cli::open(&args).unwrap();
    let tokenizer = Arc::new(tokenizer);
    let worker_tokenizer = tokenizer.clone();
    let state = server::start(
        move || cli::session(gguf, &worker_tokenizer, &args, None),
        tokenizer,
        "inkling".into(),
        Params::greedy(),
        12,
        2,
    )
    .unwrap();
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, server::router(state)).await.unwrap() });

        let messages = json!([{"role": "user", "content": "Say hello in one word."}]);
        let r = json_body(&post(addr, "/v1/chat/completions", &json!({"messages": messages, "max_tokens": 12, "reasoning_effort": "none"})).await);
        eprintln!("openai: {r}");
        assert!(r["usage"]["completion_tokens"].as_u64().unwrap() <= 12);
        assert!(matches!(r["choices"][0]["finish_reason"].as_str(), Some("stop" | "length")));
        let message = &r["choices"][0]["message"];
        assert!(message["content"].as_str().is_some_and(|s| !s.is_empty()) || message["reasoning_content"].is_string());

        let body = json!({"model": "inkling", "max_tokens": 12, "stream": true, "thinking": {"type": "disabled"}, "messages": messages});
        let r = post(addr, "/v1/messages", &body).await;
        eprintln!("anthropic: {r}");
        for event in ["message_start", "content_block_start", "content_block_delta", "message_delta", "message_stop"] {
            assert!(r.contains(&format!("event: {event}")), "{event}");
        }

        let r = json_body(&post(addr, "/v1/completions", &json!({"prompt": "The capital of France is", "max_tokens": 12})).await);
        eprintln!("completions: {r}");
        assert!(r["choices"][0]["text"].as_str().is_some_and(|s| !s.is_empty()));
        assert_eq!(r["usage"]["completion_tokens"], 12);
    });
}
