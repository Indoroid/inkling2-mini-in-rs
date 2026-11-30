//! Anthropic `/v1/messages` and `/v1/messages/count_tokens`.
use super::{
    ApiError, Chat, Done, Frame, Msg, Reply, State, ToolChoice, bad_request, collect, count,
    gen_params, new_id, prepare, sse, submit,
};
use crate::{engine::Finish, parser::Event, sampler::Params};
use axum::{
    Json,
    extract::{Request, State as Shared},
    response::{IntoResponse, Response},
};
use serde_json::{Value, json};

fn error(e: ApiError) -> Response {
    let body =
        json!({"type": "error", "error": {"type": "invalid_request_error", "message": e.message}});
    (e.status, Json(body)).into_response()
}

/// Maps a Messages API body onto the template's message form.
pub fn messages_request(body: &Value, defaults: &Params) -> Result<Chat, ApiError> {
    map_messages(body, defaults, false)
}

fn map_messages(body: &Value, defaults: &Params, count_only: bool) -> Result<Chat, ApiError> {
    let mut chat = Chat {
        generation: gen_params(body, defaults)?,
        ..Chat::default()
    };
    if !count_only {
        chat.generation.max_tokens =
            count(body, "max_tokens")?.ok_or_else(|| bad_request("max_tokens is required"))?;
    }
    match &body["system"] {
        Value::Null => {}
        Value::String(s) => chat.messages.push(json!({"role": "system", "content": s})),
        Value::Array(blocks) => {
            let parts: Vec<Value> = blocks
                .iter()
                .map(|b| {
                    let text = b["text"]
                        .as_str()
                        .filter(|_| b["type"] == "text")
                        .ok_or_else(|| bad_request("system blocks must contain text"))?;
                    Ok(json!({"type": "text", "text": text}))
                })
                .collect::<Result<_, ApiError>>()?;
            chat.messages
                .push(json!({"role": "system", "content": parts}));
        }
        _ => return Err(bad_request("system must be a string or text blocks")),
    }
    let messages = body["messages"]
        .as_array()
        .filter(|m| !m.is_empty())
        .ok_or_else(|| bad_request("messages must be a non-empty array"))?;
    for message in messages {
        let role = message["role"]
            .as_str()
            .filter(|r| matches!(*r, "user" | "assistant"));
        let role =
            role.ok_or_else(|| bad_request(format!("unsupported role {}", message["role"])))?;
        let blocks = match &message["content"] {
            Value::String(s) => vec![json!({"type": "text", "text": s})],
            Value::Array(blocks) => blocks.clone(),
            _ => {
                return Err(bad_request(
                    "content must be a string or an array of blocks",
                ));
            }
        };
        if role == "assistant" {
            chat.messages.push(assistant(&blocks)?);
        } else {
            user(&blocks, &mut chat)?;
        }
    }
    let tools = match &body["tools"] {
        Value::Null => &[][..],
        Value::Array(tools) => tools.as_slice(),
        _ => return Err(bad_request("tools must be an array")),
    };
    for tool in tools {
        if !tool["type"].is_null() && tool["type"] != "custom" {
            return Err(bad_request(format!(
                "unsupported tool type {}",
                tool["type"]
            )));
        }
        chat.tools.push(json!({"type": "function", "function": {
            "name": tool["name"], "description": tool["description"], "parameters": tool["input_schema"]}}));
    }
    chat.tool_choice = match body["tool_choice"]["type"].as_str() {
        None if body["tool_choice"].is_null() => ToolChoice::Auto,
        None => return Err(bad_request("tool_choice needs a type")),
        Some("auto") => ToolChoice::Auto,
        Some("none") => ToolChoice::None,
        Some("any") => ToolChoice::Required,
        Some("tool") => ToolChoice::Named(
            body["tool_choice"]["name"]
                .as_str()
                .ok_or_else(|| bad_request("tool_choice needs a name"))?
                .into(),
        ),
        Some(other) => return Err(bad_request(format!("unsupported tool_choice {other}"))),
    };
    for key in ["thinking", "output_config"] {
        if !body[key].is_null() && !body[key].is_object() {
            return Err(bad_request(format!("{key} must be an object")));
        }
    }
    if !body["thinking"]["type"].is_null() && !body["thinking"]["type"].is_string() {
        return Err(bad_request("thinking.type must be a string"));
    }
    // Effort names are the template's own; a disabled thinking block means no reasoning.
    chat.effort = match (
        body["thinking"]["type"].as_str(),
        &body["output_config"]["effort"],
    ) {
        (Some("disabled"), _) => Some(json!("none")),
        (_, effort @ (Value::String(_) | Value::Number(_))) => Some(effort.clone()),
        (_, Value::Null) => None,
        _ => {
            return Err(bad_request(
                "output_config.effort must be a string or a number",
            ));
        }
    };
    Ok(chat)
}

fn assistant(blocks: &[Value]) -> Result<Value, ApiError> {
    let (mut text, mut reasoning, mut calls) = (Vec::new(), String::new(), Vec::new());
    for block in blocks {
        match block["type"].as_str() {
            Some("text") => text.push(json!({"type": "text", "text": block["text"].as_str()
                .ok_or_else(|| bad_request("text block needs text"))?})),
            Some("thinking") => reasoning.push_str(
                block["thinking"]
                    .as_str()
                    .ok_or_else(|| bad_request("thinking block needs text"))?,
            ),
            Some("redacted_thinking") => {}
            Some("tool_use") => calls.push(json!({"id": block["id"], "type": "function",
                "function": {"name": block["name"], "arguments": block["input"]}})),
            other => {
                return Err(bad_request(format!(
                    "unsupported assistant block {other:?}"
                )));
            }
        }
    }
    let mut message = json!({"role": "assistant", "content": text});
    if !reasoning.is_empty() {
        message["reasoning_content"] = reasoning.into();
    }
    if !calls.is_empty() {
        message["tool_calls"] = calls.into();
    }
    Ok(message)
}

/// Tool results become `tool` messages; other blocks stay in user messages, in order.
fn user(blocks: &[Value], chat: &mut Chat) -> Result<(), ApiError> {
    let mut parts = Vec::new();
    for block in blocks {
        match block["type"].as_str() {
            Some("tool_result") => {
                if !parts.is_empty() {
                    chat.messages
                        .push(json!({"role": "user", "content": std::mem::take(&mut parts)}));
                }
                let content = match &block["content"] {
                    Value::Array(inner) => inner
                        .iter()
                        .map(|b| part(b, &mut chat.images))
                        .collect::<Result<Vec<_>, _>>()?
                        .into(),
                    Value::Null => json!(""),
                    other @ Value::String(_) => other.clone(),
                    _ => {
                        return Err(bad_request(
                            "tool result content must be a string or blocks",
                        ));
                    }
                };
                chat.messages.push(json!({"role": "tool", "tool_call_id": block["tool_use_id"], "content": content}));
            }
            _ => parts.push(part(block, &mut chat.images)?),
        }
    }
    if !parts.is_empty() {
        chat.messages
            .push(json!({"role": "user", "content": parts}));
    }
    Ok(())
}

fn part(block: &Value, images: &mut Vec<Value>) -> Result<Value, ApiError> {
    match block["type"].as_str() {
        Some("text") => Ok(
            json!({"type": "text", "text": block["text"].as_str().ok_or_else(|| bad_request("text block needs text"))?}),
        ),
        Some("image") => {
            images.push(block["source"].clone());
            Ok(json!({"type": "image"}))
        }
        other => Err(bad_request(format!("unsupported content block {other:?}"))),
    }
}

fn stop_reason(done: &Done, tool_calls: bool) -> &'static str {
    match done.finish {
        Finish::Length => "max_tokens",
        _ if done.stop_sequence.is_some() => "stop_sequence",
        _ if tool_calls => "tool_use",
        _ => "end_turn",
    }
}

fn tool_use(name: &str, arguments: &Value) -> Value {
    json!({"type": "tool_use", "id": new_id("toolu_"), "name": name, "input": arguments})
}

pub fn message_response(reply: &Reply, model: &str) -> Value {
    let done = reply.done.as_ref().expect("collect checks done");
    let content: Vec<Value> = reply
        .items
        .iter()
        .filter_map(|item| match item {
            Event::Reasoning(t) => {
                Some(json!({"type": "thinking", "thinking": t, "signature": ""}))
            }
            Event::Text(t) => Some(json!({"type": "text", "text": t})),
            Event::ToolCall { name, arguments } => Some(tool_use(name, arguments)),
            _ => None,
        })
        .collect();
    json!({
        "id": new_id("msg_"), "type": "message", "role": "assistant", "model": model, "content": content,
        "stop_reason": stop_reason(done, reply.has_tool_calls()), "stop_sequence": done.stop_sequence,
        "usage": {"input_tokens": done.prompt_tokens, "output_tokens": done.completion_tokens},
    })
}

#[derive(Clone, Copy, PartialEq)]
enum Block {
    Thinking,
    Text,
}

/// Turns worker messages into the Messages streaming event sequence.
pub fn message_events(
    model: String,
    input_tokens: usize,
) -> impl FnMut(Option<Msg>) -> Vec<Frame> + Send {
    let mut started = false;
    let mut open: Option<Block> = None;
    let mut index = 0;
    let mut tools = false;
    move |msg| {
        let mut out: Vec<Frame> = Vec::new();
        let mut emit = |name: &'static str, mut value: Value| {
            value["type"] = name.into();
            out.push((Some(name), value.to_string()));
        };
        if !started {
            started = true;
            emit(
                "message_start",
                json!({"message": {"id": new_id("msg_"), "type": "message", "role": "assistant",
                "model": model, "content": [], "stop_reason": null, "stop_sequence": null,
                "usage": {"input_tokens": input_tokens, "output_tokens": 0}}}),
            );
        }
        let close = |open: &mut Option<Block>,
                     index: &mut usize,
                     emit: &mut dyn FnMut(&'static str, Value)| {
            if open.take().is_some() {
                emit("content_block_stop", json!({"index": *index}));
                *index += 1;
            }
        };
        match msg {
            Some(Msg::Event(Event::Reasoning(t) | Event::Text(t))) if t.is_empty() => {}
            Some(Msg::Event(event @ (Event::Reasoning(_) | Event::Text(_)))) => {
                let (kind, delta) = match &event {
                    Event::Reasoning(t) => (
                        Block::Thinking,
                        json!({"type": "thinking_delta", "thinking": t}),
                    ),
                    Event::Text(t) => (Block::Text, json!({"type": "text_delta", "text": t})),
                    _ => unreachable!(),
                };
                if open != Some(kind) {
                    close(&mut open, &mut index, &mut emit);
                    let block = if kind == Block::Thinking {
                        json!({"type": "thinking", "thinking": "", "signature": ""})
                    } else {
                        json!({"type": "text", "text": ""})
                    };
                    emit(
                        "content_block_start",
                        json!({"index": index, "content_block": block}),
                    );
                    open = Some(kind);
                }
                emit(
                    "content_block_delta",
                    json!({"index": index, "delta": delta}),
                );
            }
            Some(Msg::Event(Event::ToolCall { name, arguments })) => {
                close(&mut open, &mut index, &mut emit);
                emit(
                    "content_block_start",
                    json!({"index": index, "content_block": tool_use(&name, &json!({}))}),
                );
                emit(
                    "content_block_delta",
                    json!({"index": index, "delta": {"type": "input_json_delta", "partial_json": arguments.to_string()}}),
                );
                emit("content_block_stop", json!({"index": index}));
                index += 1;
                tools = true;
            }
            Some(Msg::Event(_)) | None => {}
            Some(Msg::Done(done)) => {
                close(&mut open, &mut index, &mut emit);
                emit(
                    "message_delta",
                    json!({"delta": {"stop_reason": stop_reason(&done, tools), "stop_sequence": done.stop_sequence},
                    "usage": {"output_tokens": done.completion_tokens}}),
                );
                emit("message_stop", json!({}));
            }
            Some(Msg::Error(message)) => emit(
                "error",
                json!({"error": {"type": "api_error", "message": message}}),
            ),
        }
        out
    }
}

pub async fn messages(Shared(state): Shared<State>, request: Request) -> Response {
    async fn inner(state: State, request: Request) -> Result<Response, ApiError> {
        let (reserved, job) = prepare(&state, request, |state, body| {
            state.prepare_chat(messages_request(&body, &state.defaults)?)
        })
        .await?;
        let (stream, input_rows) = (job.generation.stream, job.input_rows);
        let rx = submit(reserved, job);
        if stream {
            return Ok(sse(rx, message_events(state.model.clone(), input_rows)));
        }
        Ok(Json(message_response(&collect(rx).await?, &state.model)).into_response())
    }
    inner(state, request).await.unwrap_or_else(error)
}

pub async fn count_tokens(Shared(state): Shared<State>, request: Request) -> Response {
    prepare(&state, request, |state, body| {
        let chat = map_messages(&body, &state.defaults, true)?;
        Ok(state.prepare_chat(chat)?.input_rows)
    })
    .await
    .map(|(_, rows)| Json(json!({"input_tokens": rows})).into_response())
    .unwrap_or_else(error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_messages_request() {
        let body = json!({
            "model": "x", "max_tokens": 12, "stop_sequences": ["END"], "top_k": 5,
            "system": [{"type": "text", "text": "be brief"}],
            "thinking": {"type": "enabled", "budget_tokens": 1024}, "output_config": {"effort": "low"},
            "tools": [{"name": "f", "description": "d", "input_schema": {"type": "object"}}],
            "tool_choice": {"type": "any"},
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hi"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}]},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "hm", "signature": "s"},
                    {"type": "tool_use", "id": "t1", "name": "f", "input": {"a": 1}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "42"},
                    {"type": "text", "text": "thanks"}]},
            ],
        });
        let chat = messages_request(&body, &Params::default()).unwrap();
        assert_eq!(chat.generation.max_tokens, 12);
        assert_eq!(chat.generation.params.top_k, 5);
        assert_eq!(chat.generation.stop, ["END"]);
        assert_eq!(chat.effort, Some(json!("low")));
        assert_eq!(chat.tool_choice, ToolChoice::Required);
        assert_eq!(chat.images.len(), 1);
        assert_eq!(
            chat.tools[0]["function"]["parameters"],
            json!({"type": "object"})
        );
        let roles: Vec<_> = chat
            .messages
            .iter()
            .map(|m| m["role"].as_str().unwrap())
            .collect();
        assert_eq!(roles, ["system", "user", "assistant", "tool", "user"]);
        assert_eq!(chat.messages[2]["reasoning_content"], "hm");
        assert_eq!(
            chat.messages[2]["tool_calls"][0]["function"]["arguments"],
            json!({"a": 1})
        );
        assert_eq!(chat.messages[3]["tool_call_id"], "t1");
        let disabled = json!({"max_tokens": 1, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "x"}]});
        assert_eq!(
            messages_request(&disabled, &Params::default())
                .unwrap()
                .effort,
            Some(json!("none"))
        );
        assert!(
            messages_request(
                &json!({"messages": [{"role": "user", "content": "x"}]}),
                &Params::default()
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
    fn builds_message_response() {
        let mut reply = Reply::default();
        reply.add(Event::Reasoning("a".into()));
        reply.add(Event::Reasoning("b".into()));
        reply.add(Event::Text("hi".into()));
        reply.done = Some(done(Finish::Length));
        let r = message_response(&reply, "m");
        assert_eq!(
            r["content"],
            json!([{"type": "thinking", "thinking": "ab", "signature": ""}, {"type": "text", "text": "hi"}])
        );
        assert_eq!(r["stop_reason"], "max_tokens");
        assert_eq!(r["usage"], json!({"input_tokens": 5, "output_tokens": 3}));
    }

    #[test]
    fn streams_event_sequence() {
        let mut on = message_events("m".into(), 5);
        let mut frames = Vec::new();
        for msg in [
            Msg::Event(Event::Reasoning("r".into())),
            Msg::Event(Event::Text("t".into())),
            Msg::Event(Event::Text("u".into())),
            Msg::Event(Event::ToolCall {
                name: "f".into(),
                arguments: json!({"a": 1}),
            }),
            Msg::Done(done(Finish::Stop)),
        ] {
            frames.extend(on(Some(msg)));
        }
        let names: Vec<_> = frames.iter().map(|f| f.0.unwrap()).collect();
        assert_eq!(
            names,
            [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );
        let values: Vec<Value> = frames
            .iter()
            .map(|f| serde_json::from_str(&f.1).unwrap())
            .collect();
        assert_eq!(values[8]["index"], 2);
        assert_eq!(values[8]["content_block"]["name"], "f");
        assert_eq!(values[9]["delta"]["partial_json"], "{\"a\":1}");
        assert_eq!(values[11]["delta"]["stop_reason"], "tool_use");
    }
}
