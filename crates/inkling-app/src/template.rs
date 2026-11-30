use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};

const END: &str = "<|end_message|>";
const TEXT: &str = "<|content_text|>";
const MODEL: &str = "<|message_model|>";
pub const IMAGE_PLACEHOLDER: &str = "<|unused_200054|>";

/// A rendered prompt as `(text, is_markup)` segments. Only markup may spell
/// control tokens; content comes from messages, tool results and schemas.
#[derive(Debug, Default)]
pub struct Rendered(pub Vec<(String, bool)>);

impl Rendered {
    fn markup(&mut self, text: &str) {
        self.push(text, true);
    }

    fn content(&mut self, text: &str) {
        self.push(text, false);
    }

    fn push(&mut self, text: &str, markup: bool) {
        match self.0.last_mut() {
            _ if text.is_empty() => {}
            Some((last, kind)) if *kind == markup => last.push_str(text),
            _ => self.0.push((text.to_owned(), markup)),
        }
    }

    pub fn text(&self) -> String {
        self.0.iter().map(|(text, _)| text.as_str()).collect()
    }

    /// Segments in the form `Tokenizer::encode_segments` takes.
    pub fn segments(&self) -> impl Iterator<Item = (&str, bool)> {
        self.0.iter().map(|(text, markup)| (text.as_str(), *markup))
    }
}

pub trait ChatTemplate {
    fn render_segments(
        &self,
        messages: &[Value],
        tools: &[Value],
        reasoning_effort: Option<&Value>,
    ) -> Result<Rendered>;

    fn render(
        &self,
        messages: &[Value],
        tools: &[Value],
        reasoning_effort: Option<&Value>,
    ) -> Result<String> {
        Ok(self
            .render_segments(messages, tools, reasoning_effort)?
            .text())
    }

    /// A new assistant turn samples its own header with the Inkling template.
    fn generation_prompt(&self) -> &str;
}

pub struct InklingChat;

impl ChatTemplate for InklingChat {
    fn render_segments(
        &self,
        messages: &[Value],
        tools: &[Value],
        reasoning_effort: Option<&Value>,
    ) -> Result<Rendered> {
        let mut output = Rendered::default();
        if !tools.is_empty() {
            let specs: Vec<_> = tools.iter().map(|tool| {
                let f = tool.get("function").unwrap_or(tool);
                json!({
                    "description": f.get("description").filter(|v| truthy(v)).unwrap_or(&json!("")),
                    "name": f["name"],
                    "parameters": f.get("parameters").filter(|v| truthy(v)).unwrap_or(&json!({})),
                    "type": tool.get("type").filter(|v| truthy(v)).unwrap_or(&json!("function")),
                })
            }).collect();
            emit(
                &mut output,
                ("<|message_system|>tool_declare", None),
                "<|content_xml|>",
                &compact_json(&Value::Array(specs), true)?,
            );
        }

        let mut effort_emitted = false;
        let mut prior_calls = std::collections::HashMap::new();
        for message in messages {
            let role = message["role"]
                .as_str()
                .context("message role must be a string")?;
            let role_token = match role {
                "user" => "<|message_user|>",
                "system" => "<|message_system|>",
                "assistant" => MODEL,
                "tool" => "<|message_tool|>",
                _ => bail!("Unknown message role: {role}"),
            };
            if !effort_emitted && role != "system" {
                emit_effort(&mut output, reasoning_effort)?;
                effort_emitted = true;
            }

            let name = message["name"].as_str().filter(|s| !s.is_empty());
            let header_name = if role == "tool" {
                let id = message["tool_call_id"].as_str().filter(|s| !s.is_empty());
                name.or_else(|| id.and_then(|id| prior_calls.get(id).copied()))
            } else {
                name.filter(|_| role == "assistant")
            };
            let header = (role_token, header_name);

            let reasoning = message["reasoning_content"]
                .as_str()
                .filter(|s| !s.is_empty());
            let calls = &message["tool_calls"];
            if let Some(reasoning) = reasoning.filter(|_| role == "assistant") {
                emit(&mut output, header, "<|content_thinking|>", reasoning);
            }
            let content = &message["content"];
            if let Some(text) = content.as_str() {
                if !text.is_empty()
                    || !(role == "assistant" && (truthy(calls) || reasoning.is_some()))
                {
                    emit(&mut output, header, TEXT, text);
                }
            } else if truthy(content) {
                let parts = content
                    .as_array()
                    .context("message content must be a string or an array")?;
                for part in parts {
                    if let Some(text) = part.as_str() {
                        emit(&mut output, header, TEXT, text);
                        continue;
                    }
                    let ty = part.get("type").map(|v| v.as_str().unwrap_or("None"));
                    match ty {
                        None | Some("text" | "input_text") => emit(
                            &mut output,
                            header,
                            TEXT,
                            part["text"].as_str().unwrap_or(""),
                        ),
                        Some("image" | "input_image" | "image_url") => {
                            ensure!(
                                matches!(role, "user" | "tool"),
                                "Image content is only supported for user and tool messages"
                            );
                            emit_markup(
                                &mut output,
                                header,
                                &format!("<|content_image|>{IMAGE_PLACEHOLDER}"),
                            );
                        }
                        Some("audio" | "input_audio" | "audio_url") => {
                            bail!("Inkling 2 does not accept audio input")
                        }
                        Some(ty) => bail!("Unsupported content part type: {ty}"),
                    }
                }
            }

            if role == "assistant" {
                if truthy(calls) {
                    for call in calls.as_array().context("tool_calls must be an array")? {
                        if let Some(id) = call["id"].as_str().filter(|s| !s.is_empty()) {
                            let called = call["function"]["name"]
                                .as_str()
                                .or(call["name"].as_str())
                                .or(name)
                                .unwrap_or("");
                            ensure!(
                                prior_calls.insert(id, called).is_none(),
                                "duplicate tool call id"
                            );
                        }
                        emit_call(&mut output, call, name)?;
                    }
                }
                output.markup("<|content_model_end_sampling|>");
            }
        }
        if !effort_emitted {
            emit_effort(&mut output, reasoning_effort)?;
        }
        Ok(output)
    }

    fn generation_prompt(&self) -> &str {
        ""
    }
}

type Header<'a> = (&'a str, Option<&'a str>);

fn emit(output: &mut Rendered, header: Header, kind: &str, text: &str) {
    output.markup(header.0);
    output.content(header.1.unwrap_or(""));
    output.markup(kind);
    output.content(text);
    output.markup(END);
}

fn emit_markup(output: &mut Rendered, header: Header, body: &str) {
    output.markup(header.0);
    output.content(header.1.unwrap_or(""));
    output.markup(body);
    output.markup(END);
}

fn emit_effort(output: &mut Rendered, effort: Option<&Value>) -> Result<()> {
    let value = match effort {
        None | Some(Value::Null) => 0.9,
        Some(Value::String(value)) => match value.trim() {
            "none" => 0.0,
            "minimal" => 0.1,
            "low" => 0.2,
            "medium" => 0.7,
            "high" => 0.9,
            "xhigh" | "max" => 0.99,
            _ => bail!("Unknown reasoning_effort: {value}"),
        },
        Some(value) => value
            .as_f64()
            .context("reasoning_effort must be a name or a number")?,
    };
    ensure!(
        (0. ..=0.99).contains(&value),
        "reasoning_effort must be in [0.0, 0.99]"
    );
    let number = if value == 0. {
        "0".to_owned()
    } else {
        format_float(value)
    };
    output.markup(&format!(
        "<|message_system|>{TEXT}Thinking effort level: {number}{END}"
    ));
    Ok(())
}

fn emit_call(output: &mut Rendered, call: &Value, assistant_name: Option<&str>) -> Result<()> {
    let f = &call["function"];
    let name = f["name"]
        .as_str()
        .context("tool call function name must be a string")?;
    if let Some(assistant_name) = assistant_name {
        ensure!(
            assistant_name == name,
            "assistant name {assistant_name} does not match its tool call {name}"
        );
    }
    let value = &f["arguments"];
    let empty = serde_json::Map::new();
    let args = if truthy(value) {
        ensure!(
            !value.is_string(),
            "tool call arguments must be a parsed object, not a JSON string; canonicalize upstream"
        );
        value
            .as_object()
            .context("tool call arguments must be an object")?
    } else {
        &empty
    };
    let mut args: Vec<_> = args.iter().collect();
    args.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
    let mut body = format!("{{\"name\":{},\"args\":{{", serde_json::to_string(name)?);
    for (i, (key, value)) in args.into_iter().enumerate() {
        if i != 0 {
            body.push(',');
        }
        body.push_str(&serde_json::to_string(key)?);
        body.push(':');
        body.push_str(&compact_json(value, false)?);
    }
    body.push_str("}}");
    emit(
        output,
        (MODEL, Some(name)),
        "<|content_invoke_tool_json|>",
        &body,
    );
    Ok(())
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(value) => value.as_f64().is_some_and(|x| x != 0.),
        Value::String(value) => !value.is_empty(),
        Value::Array(value) => !value.is_empty(),
        Value::Object(value) => !value.is_empty(),
    }
}

fn compact_json(value: &Value, sort_keys: bool) -> Result<String> {
    fn render(output: &mut String, value: &Value, sort_keys: bool) -> Result<()> {
        match value {
            Value::Array(items) => {
                output.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        output.push(',');
                    }
                    render(output, item, sort_keys)?;
                }
                output.push(']');
            }
            Value::Object(map) => {
                output.push('{');
                let mut items: Vec<_> = map.iter().collect();
                if sort_keys {
                    items.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
                }
                for (i, (key, item)) in items.into_iter().enumerate() {
                    if i > 0 {
                        output.push(',');
                    }
                    output.push_str(&serde_json::to_string(key)?);
                    output.push(':');
                    render(output, item, sort_keys)?;
                }
                output.push('}');
            }
            Value::Number(n) if n.is_f64() => output.push_str(&format_float(n.as_f64().unwrap())),
            _ => output.push_str(&serde_json::to_string(value)?),
        }
        Ok(())
    }
    let mut output = String::new();
    render(&mut output, value, sort_keys)?;
    Ok(output)
}

fn format_float(value: f64) -> String {
    if value == 0. || (1e-4..1e16).contains(&value.abs()) {
        return format!("{value:?}");
    }
    let scientific = format!("{value:e}");
    let (significand, exponent) = scientific.split_once('e').unwrap();
    let exponent: i32 = exponent.parse().unwrap();
    format!(
        "{significand}e{}{:02}",
        if exponent < 0 { '-' } else { '+' },
        exponent.abs()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_results_bind_only_to_a_unique_prior_call() {
        let call = json!({"role":"assistant", "tool_calls":[{"id":"a","function":{"name":"f","arguments":{}}}]});
        let result = json!({"role":"tool", "tool_call_id":"a", "content":"finished"});
        let rendered = InklingChat
            .render(&[result.clone(), call.clone()], &[], None)
            .unwrap();
        assert!(rendered.contains("<|message_tool|><|content_text|>finished"));
        assert!(
            InklingChat
                .render(&[call.clone(), call.clone(), result.clone()], &[], None)
                .is_err()
        );
        let rendered = InklingChat.render(&[call, result], &[], None).unwrap();
        assert!(rendered.contains("<|message_tool|>f<|content_text|>finished"));
    }
}
