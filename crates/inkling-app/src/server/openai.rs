//! OpenAI `/v1/chat/completions`, `/v1/completions` and `/v1/models`.
use super::{
    ApiError, Chat, Done, Frame, Msg, Reply, State, ToolChoice, bad_request, collect, count,
    gen_params, new_id, now, prepare, sse, submit,
};
use crate::{engine::Finish, parser::Event, sampler::Params};
use axum::{
    Json,
    extract::{Request, State as Shared},
    response::{IntoResponse, Response},
};
use serde_json::{Value, json};

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = json!({"error": {"message": self.message, "type": "invalid_request_error", "code": null}});
        (self.status, Json(body)).into_response()
    }
}

pub async fn models(Shared(state): Shared<State>) -> Json<Value> {
    Json(
        json!({"object": "list", "data": [{"id": state.model, "object": "model", "created": 0, "owned_by": "inkling"}]}),
    )
}

/// Maps a chat completion request body onto the template's message form.
pub fn chat_request(body: &Value, defaults: &Params, max_tokens: usize) -> Result<Chat, ApiError> {
    if count(body, "n")?.is_some_and(|n| n != 1) {
        return Err(bad_request("only n = 1 is supported"));
    }
    let mut chat = Chat {
        generation: gen_params(body, defaults)?,
        ..Chat::default()
    };
    chat.generation.max_tokens = count(body, "max_completion_tokens")?
        .or(count(body, "max_tokens")?)
        .unwrap_or(max_tokens);
    let messages = body["messages"]
        .as_array()
        .filter(|m| !m.is_empty())
        .ok_or_else(|| bad_request("messages must be a non-empty array"))?;
    for message in messages {
        let role = match message["role"].as_str() {
            Some("developer") => "system",
            Some(role @ ("system" | "user" | "assistant" | "tool")) => role,
            _ => return Err(bad_request(format!("unsupported role {}", message["role"]))),
        };
        let mut out = json!({"role": role});
        for key in ["name", "tool_call_id", "reasoning_content"] {
            if let Some(value) = message.get(key).filter(|v| !v.is_null()) {
                if !value.is_string() {
                    return Err(bad_request(format!("{key} must be a string")));
                }
                out[key] = value.clone();
            }
        }
        out["content"] = match &message["content"] {
            Value::Array(parts) => Value::Array(
                parts
                    .iter()
                    .map(|p| content_part(p, &mut chat.images))
                    .collect::<Result<_, _>>()?,
            ),
            content @ (Value::String(_) | Value::Null) => content.clone(),
            _ => return Err(bad_request("content must be a string or an array of parts")),
        };
        if let Some(calls) = message.get("tool_calls").filter(|v| !v.is_null()) {
            let calls = calls
                .as_array()
                .ok_or_else(|| bad_request("tool_calls must be an array"))?;
            let calls: Result<Vec<_>, _> = calls.iter().map(tool_call).collect();
            out["tool_calls"] = Value::Array(calls?);
        }
        chat.messages.push(out);
    }
    if let Some(tools) = body.get("tools").filter(|v| !v.is_null()) {
        chat.tools = tools
            .as_array()
            .ok_or_else(|| bad_request("tools must be an array"))?
            .clone();
    }
    chat.tool_choice = match &body["tool_choice"] {
        Value::Null => ToolChoice::Auto,
        Value::String(s) if s == "auto" => ToolChoice::Auto,
        Value::String(s) if s == "none" => ToolChoice::None,
        Value::String(s) if s == "required" => ToolChoice::Required,
        v => match v["function"]["name"]
            .as_str()
            .filter(|_| v["type"] == "function")
        {
            Some(name) => ToolChoice::Named(name.to_owned()),
            None => {
                return Err(bad_request(
                    "tool_choice must be auto, none, required or a named function",
                ));
            }
        },
    };
    chat.effort = body
        .get("reasoning_effort")
        .filter(|v| !v.is_null())
        .cloned();
    Ok(chat)
}

fn content_part(part: &Value, images: &mut Vec<Value>) -> Result<Value, ApiError> {
    match part["type"].as_str() {
        Some("text") => Ok(
            json!({"type": "text", "text": part["text"].as_str().ok_or_else(|| bad_request("text part needs text"))?}),
        ),
        Some("image_url") => {
            images.push(part["image_url"].clone());
            Ok(json!({"type": "image"}))
        }
        other => Err(bad_request(format!(
            "unsupported content part type {other:?}"
        ))),
    }
}

/// OpenAI sends arguments as a JSON string; the template wants the object.
fn tool_call(call: &Value) -> Result<Value, ApiError> {
    let f = &call["function"];
    let arguments = match &f["arguments"] {
        Value::String(s) if s.trim().is_empty() => json!({}),
        Value::String(s) => serde_json::from_str(s)
            .map_err(|e| bad_request(format!("tool call arguments are not JSON: {e}")))?,
        Value::Null => json!({}),
        v => v.clone(),
    };
    if !arguments.is_object() {
        return Err(bad_request("tool call arguments must be a JSON object"));
    }
    Ok(
        json!({"id": call["id"], "type": "function", "function": {"name": f["name"], "arguments": arguments}}),
    )
}

fn finish_reason(done: &Done, tool_calls: bool) -> &'static str {
    match done.finish {
        Finish::Length => "length",
        _ if tool_calls => "tool_calls",
        _ => "stop",
    }
}

fn usage(done: &Done) -> Value {
    json!({"prompt_tokens": done.prompt_tokens, "completion_tokens": done.completion_tokens, "total_tokens": done.prompt_tokens + done.completion_tokens})
}

fn call_json(index: usize, name: &str, arguments: &Value) -> Value {
    json!({"index": index, "id": new_id("call_"), "type": "function", "function": {"name": name, "arguments": arguments.to_string()}})
}

pub fn chat_response(reply: &Reply, model: &str) -> Value {
    let done = reply.done.as_ref().expect("collect checks done");
    let (mut text, mut reasoning, mut calls) = (String::new(), String::new(), Vec::new());
    for item in &reply.items {
        match item {
            Event::Text(t) => text.push_str(t),
            Event::Reasoning(t) => reasoning.push_str(t),
            Event::ToolCall { name, arguments } => {
                calls.push(call_json(calls.len(), name, arguments))
            }
            _ => {}
        }
    }
    let mut message = json!({"role": "assistant", "content": if text.is_empty() && !calls.is_empty() { Value::Null } else { text.into() }});
    if !reasoning.is_empty() {
        message["reasoning_content"] = reasoning.into();
    }
    if !calls.is_empty() {
        message["tool_calls"] = calls.into();
    }
    json!({
        "id": new_id("chatcmpl-"), "object": "chat.completion", "created": now(), "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason(done, reply.has_tool_calls())}],
        "usage": usage(done),
    })
}

/// Turns worker messages into chat.completion.chunk SSE events.
pub fn chat_chunks(
    model: String,
    include_usage: bool,
) -> impl FnMut(Option<Msg>) -> Vec<Frame> + Send {
    let (id, created) = (new_id("chatcmpl-"), now());
    let mut calls = 0;
    let mut started = false;
    move |msg| {
        let chunk = |delta: Value, finish: Value| {
            data(
                &json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}),
            )
        };
        let mut out = Vec::new();
        if !started {
            started = true;
            out.push(chunk(
                json!({"role": "assistant", "content": ""}),
                Value::Null,
            ));
        }
        match msg {
            Some(Msg::Event(Event::Text(t))) => out.push(chunk(json!({"content": t}), Value::Null)),
            Some(Msg::Event(Event::Reasoning(t))) => {
                out.push(chunk(json!({"reasoning_content": t}), Value::Null))
            }
            Some(Msg::Event(Event::ToolCall { name, arguments })) => {
                out.push(chunk(
                    json!({"tool_calls": [call_json(calls, &name, &arguments)]}),
                    Value::Null,
                ));
                calls += 1;
            }
            Some(Msg::Event(_)) => {}
            Some(Msg::Done(done)) => {
                out.push(chunk(json!({}), finish_reason(&done, calls > 0).into()));
                if include_usage {
                    out.push(data(&json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [], "usage": usage(&done)})));
                }
            }
            Some(Msg::Error(message)) => out.push(data(
                &json!({"error": {"message": message, "type": "server_error"}}),
            )),
            None => out.push((None, "[DONE]".into())),
        }
        out
    }
}

fn data(value: &Value) -> Frame {
    (None, value.to_string())
}

pub async fn chat_completions(
    Shared(state): Shared<State>,
    request: Request,
) -> Result<Response, ApiError> {
    let (reserved, (job, include_usage)) = prepare(&state, request, |state, body| {
        let chat = chat_request(&body, &state.defaults, state.max_tokens)?;
        let include_usage = match &body["stream_options"] {
            Value::Null => false,
            options @ Value::Object(_) => super::boolean(options, "include_usage")?,
            _ => return Err(bad_request("stream_options must be an object")),
        };
        Ok((state.prepare_chat(chat)?, include_usage))
    })
    .await?;
    let stream = job.generation.stream;
    let rx = submit(reserved, job);
    if stream {
        return Ok(sse(rx, chat_chunks(state.model.clone(), include_usage)));
    }
    Ok(Json(chat_response(&collect(rx).await?, &state.model)).into_response())
}

pub async fn completions(
    Shared(state): Shared<State>,
    request: Request,
) -> Result<Response, ApiError> {
    let (reserved, job) = prepare(&state, request, |state, body| {
        let prompt = body["prompt"]
            .as_str()
            .ok_or_else(|| bad_request("prompt must be a string"))?;
        let mut generation = gen_params(&body, &state.defaults)?;
        // Default for the legacy endpoint.
        generation.max_tokens = count(&body, "max_tokens")?.unwrap_or(16);
        state.prepare_raw(prompt, generation)
    })
    .await?;
    let stream = job.generation.stream;
    let rx = submit(reserved, job);
    let (id, created, model) = (new_id("cmpl-"), now(), state.model.clone());
    let choice = move |text: &str, finish: Value| {
        json!({"id": id, "object": "text_completion", "created": created, "model": model,
        "choices": [{"text": text, "index": 0, "logprobs": null, "finish_reason": finish}]})
    };
    if stream {
        return Ok(sse(rx, move |msg| match msg {
            Some(Msg::Event(Event::Text(t))) => vec![data(&choice(&t, Value::Null))],
            Some(Msg::Done(done)) => vec![data(&choice("", finish_reason(&done, false).into()))],
            Some(Msg::Error(message)) => vec![data(
                &json!({"error": {"message": message, "type": "server_error"}}),
            )],
            Some(Msg::Event(_)) => vec![],
            None => vec![(None, "[DONE]".into())],
        }));
    }
    let reply = collect(rx).await?;
    let done = reply.done.as_ref().unwrap();
    let text: String = reply
        .items
        .iter()
        .filter_map(|e| {
            if let Event::Text(t) = e {
                Some(t.as_str())
            } else {
                None
            }
        })
        .collect();
    let mut response = choice(&text, finish_reason(done, false).into());
    response["usage"] = usage(done);
    Ok(Json(response).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_chat_request() {
        let body = json!({
            "model": "x", "max_completion_tokens": 12, "temperature": 0, "seed": 3, "stop": "END",
            "reasoning_effort": "low", "tool_choice": {"type": "function", "function": {"name": "f"}},
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
            "messages": [
                {"role": "developer", "content": "be brief"},
                {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]},
                {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"a\":1}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "42"},
            ],
        });
        let chat = chat_request(&body, &Params::default(), 99).unwrap();
        assert_eq!(chat.generation.max_tokens, 12);
        assert_eq!(chat.generation.params.temperature, 0.);
        assert_eq!(chat.generation.params.seed, Some(3));
        assert_eq!(chat.generation.stop, ["END"]);
        assert_eq!(chat.effort, Some(json!("low")));
        assert_eq!(chat.tool_choice, ToolChoice::Named("f".into()));
        assert_eq!(chat.images.len(), 1);
        assert_eq!(chat.messages[0]["role"], "system");
        assert_eq!(chat.messages[1]["content"][1], json!({"type": "image"}));
        assert_eq!(
            chat.messages[2]["tool_calls"][0]["function"]["arguments"],
            json!({"a": 1})
        );
        assert_eq!(chat.messages[3]["tool_call_id"], "c1");
        assert!(chat_request(&json!({"messages": []}), &Params::default(), 1).is_err());
        assert!(
            chat_request(
                &json!({"messages": [{"role": "robot", "content": ""}]}),
                &Params::default(),
                1
            )
            .is_err()
        );
    }

    fn done(finish: Finish) -> Done {
        Done {
            finish,
            stop_sequence: None,
            prompt_tokens: 5,
            completion_tokens: 3,
        }
    }

    #[test]
    fn builds_chat_response() {
        let mut reply = Reply::default();
        reply.add(Event::Reasoning("think".into()));
        reply.add(Event::ToolCall {
            name: "f".into(),
            arguments: json!({"a": 1}),
        });
        reply.done = Some(done(Finish::Stop));
        let r = chat_response(&reply, "m");
        assert_eq!(r["choices"][0]["finish_reason"], "tool_calls");
        let message = &r["choices"][0]["message"];
        assert_eq!(message["content"], Value::Null);
        assert_eq!(message["reasoning_content"], "think");
        assert_eq!(
            message["tool_calls"][0]["function"]["arguments"],
            "{\"a\":1}"
        );
        assert_eq!(r["usage"]["total_tokens"], 8);
        reply.items = vec![Event::Text("hi".into())];
        reply.done = Some(done(Finish::Length));
        let r = chat_response(&reply, "m");
        assert_eq!(r["choices"][0]["finish_reason"], "length");
        assert_eq!(r["choices"][0]["message"]["content"], "hi");
    }

    #[test]
    fn streams_chunks() {
        let mut on = chat_chunks("m".into(), true);
        let mut frames = on(Some(Msg::Event(Event::Text("a".into()))));
        frames.extend(on(Some(Msg::Event(Event::ToolCall {
            name: "f".into(),
            arguments: json!({}),
        }))));
        frames.extend(on(Some(Msg::Done(done(Finish::Stop)))));
        frames.extend(on(None));
        assert_eq!(frames.last().unwrap().1, "[DONE]");
        let chunks: Vec<Value> = frames[..5]
            .iter()
            .map(|f| serde_json::from_str(&f.1).unwrap())
            .collect();
        assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(chunks[1]["choices"][0]["delta"]["content"], "a");
        assert_eq!(
            chunks[2]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
            "f"
        );
        assert_eq!(chunks[3]["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(chunks[4]["usage"]["prompt_tokens"], 5);
    }
}
