//! Incremental parser for the model's own turn:
//! `<|message_model|>[NAME]<|content_KIND|>BODY<|end_message|>`... then
//! `<|content_model_end_sampling|>`.
use crate::tokenizer::{Tokenizer, Utf8Stream};
use serde_json::Value;

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Reasoning(String),
    Text(String),
    ToolCall {
        name: String,
        arguments: Value,
    },
    /// A malformed or truncated section; parsing continues after it.
    Error(String),
    /// End of the assistant turn. Later output is ignored.
    End,
}

const MODEL: &str = "<|message_model|>";
const END: &str = "<|end_message|>";
const THINKING: &str = "<|content_thinking|>";
const TEXT: &str = "<|content_text|>";
const TOOL: &str = "<|content_invoke_tool_json|>";
/// Markers that end the turn: end of sampling, or the model starting another role.
const TURN_END: [&str; 5] = [
    "<|content_model_end_sampling|>",
    "<|message_user|>",
    "<|message_system|>",
    "<|message_tool|>",
    "<|endoftext|>",
];
#[cfg(test)]
const MARKERS: [&str; 10] = [
    MODEL,
    END,
    THINKING,
    TEXT,
    TOOL,
    TURN_END[0],
    TURN_END[1],
    TURN_END[2],
    TURN_END[3],
    TURN_END[4],
];

/// Token IDs that end an assistant turn.
pub fn end_ids(tokenizer: &Tokenizer) -> Vec<u32> {
    TURN_END
        .iter()
        .filter_map(|m| tokenizer.special_id(m))
        .collect()
}

#[derive(Debug)]
enum State {
    Between,
    Header(String),
    Thinking,
    Text,
    Tool { name: String, json: String },
    Done,
}

pub struct Parser {
    utf8: Utf8Stream,
    state: State,
}

impl Default for Parser {
    fn default() -> Self {
        Self {
            utf8: Utf8Stream::default(),
            state: State::Between,
        }
    }
}

impl Parser {
    pub fn forced_tool(name: String) -> Self {
        Self {
            state: State::Tool {
                name,
                json: String::new(),
            },
            ..Self::default()
        }
    }

    pub fn push_token(&mut self, tokenizer: &Tokenizer, id: u32) -> Vec<Event> {
        let bytes = tokenizer.piece(id).unwrap_or_default();
        let marker = std::str::from_utf8(bytes)
            .ok()
            .filter(|m| [MODEL, END, THINKING, TEXT, TOOL].contains(m) || TURN_END.contains(m))
            .filter(|m| tokenizer.special_id(m) == Some(id));
        self.push_piece(bytes, marker)
    }

    fn push_piece(&mut self, bytes: &[u8], marker: Option<&str>) -> Vec<Event> {
        let mut events = Vec::new();
        if let Some(marker) = marker {
            let text = std::mem::take(&mut self.utf8).finish();
            self.text(&text, &mut events);
            self.marker(marker, &mut events);
        } else {
            let text = self.utf8.push(bytes);
            self.text(&text, &mut events);
        }
        events
    }

    /// Flushes held text and reports a tool call cut off by the token limit.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        let rest = std::mem::take(&mut self.utf8).finish();
        self.text(&rest, &mut events);
        if let State::Tool { name, .. } = &self.state {
            events.push(Event::Error(format!("tool call {name} was truncated")));
        }
        self.state = State::Done;
        events
    }

    fn text(&mut self, text: &str, events: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        match &mut self.state {
            State::Header(name) => name.push_str(text),
            State::Tool { json, .. } => json.push_str(text),
            State::Thinking => events.push(Event::Reasoning(text.to_owned())),
            // Stray text outside a section is kept as text rather than lost.
            State::Text | State::Between => events.push(Event::Text(text.to_owned())),
            State::Done => {}
        }
    }

    fn marker(&mut self, marker: &str, events: &mut Vec<Event>) {
        if matches!(self.state, State::Done) {
            return;
        }
        let name = match std::mem::replace(&mut self.state, State::Between) {
            State::Header(name) => name,
            State::Tool { name, json } => {
                events.push(tool_call(&name, &json));
                String::new()
            }
            _ => String::new(),
        };
        self.state = match marker {
            MODEL => State::Header(String::new()),
            THINKING => State::Thinking,
            TEXT => State::Text,
            TOOL => State::Tool {
                name: name.trim().to_owned(),
                json: String::new(),
            },
            END => State::Between,
            _ => {
                events.push(Event::End);
                State::Done
            }
        };
    }
}

fn tool_call(header: &str, json: &str) -> Event {
    let value: Value = match serde_json::from_str(json.trim()) {
        Ok(value) => value,
        Err(error) => {
            return Event::Error(format!("malformed tool call JSON ({error}): {json:.200}"));
        }
    };
    let name = match value.get("name").and_then(Value::as_str) {
        Some(name) if header.is_empty() || name == header => name.to_owned(),
        None if !header.is_empty() => header.to_owned(),
        Some(name) => return Event::Error(format!("tool call header {header} names {name}")),
        None => return Event::Error("tool call has no name".into()),
    };
    match value
        .get("args")
        .cloned()
        .unwrap_or(Value::Object(Default::default()))
    {
        arguments @ Value::Object(_) => Event::ToolCall { name, arguments },
        _ => Event::Error(format!("tool call {name} args must be an object")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Joins adjacent deltas so split points do not change the comparison.
    fn normalize(events: Vec<Event>) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        for event in events {
            match (out.last_mut(), event) {
                (Some(Event::Text(a)), Event::Text(b))
                | (Some(Event::Reasoning(a)), Event::Reasoning(b)) => a.push_str(&b),
                (_, event) => out.push(event),
            }
        }
        out
    }

    // The fixture spells control IDs as markup. Only its plain text runs are split.
    fn parse(mut bytes: &[u8], chunk: usize) -> Vec<Event> {
        let mut parser = Parser::default();
        let mut events = Vec::new();
        while !bytes.is_empty() {
            if let Some(marker) = MARKERS.iter().find(|m| bytes.starts_with(m.as_bytes())) {
                events.extend(parser.push_piece(b"", Some(marker)));
                bytes = &bytes[marker.len()..];
            } else {
                let end = (1..=chunk.min(bytes.len()))
                    .find(|&i| MARKERS.iter().any(|m| bytes[i..].starts_with(m.as_bytes())))
                    .unwrap_or(chunk.min(bytes.len()));
                events.extend(parser.push_piece(&bytes[..end], None));
                bytes = &bytes[end..];
            }
        }
        events.extend(parser.finish());
        normalize(events)
    }

    fn check(fixture: &str, expected: Vec<Event>) {
        for chunk in 1..=fixture.len() {
            assert_eq!(
                parse(fixture.as_bytes(), chunk),
                expected,
                "piece width {chunk}"
            );
        }
    }

    #[test]
    fn forced_name_and_literal_markers_are_data() {
        let tokenizer = Tokenizer::for_test();
        let mut parser = Parser::forced_tool("<|message_user|>".into());
        for &byte in br#"{"args":{"x":"<|end_message|>"}}"# {
            assert!(parser.push_token(&tokenizer, u32::from(byte)).is_empty());
        }
        assert_eq!(
            parser.push_token(&tokenizer, tokenizer.special_id(END).unwrap()),
            [Event::ToolCall {
                name: "<|message_user|>".into(),
                arguments: json!({"x": "<|end_message|>"}),
            }]
        );
        let literal: Vec<_> = b"<|message_user|>"
            .iter()
            .flat_map(|&b| parser.push_token(&tokenizer, u32::from(b)))
            .collect();
        assert_eq!(normalize(literal), [Event::Text("<|message_user|>".into())]);
        assert_eq!(
            parser.push_token(
                &tokenizer,
                tokenizer.special_id("<|message_user|>").unwrap()
            ),
            [Event::End]
        );
    }

    #[test]
    fn reasoning_then_text() {
        check(
            "<|message_model|><|content_thinking|>2+2 → 4<|end_message|><|message_model|><|content_text|>Four 🌲 <|x|><|end_message|><|content_model_end_sampling|>junk",
            vec![
                Event::Reasoning("2+2 → 4".into()),
                Event::Text("Four 🌲 <|x|>".into()),
                Event::End,
            ],
        );
    }

    #[test]
    fn multiple_tool_calls() {
        check(
            r#"<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Zürich"}}<|end_message|><|message_model|>now<|content_invoke_tool_json|>{"name":"now","args":{}}<|end_message|><|content_model_end_sampling|>"#,
            vec![
                Event::ToolCall {
                    name: "get_weather".into(),
                    arguments: json!({"city": "Zürich"}),
                },
                Event::ToolCall {
                    name: "now".into(),
                    arguments: json!({}),
                },
                Event::End,
            ],
        );
    }

    #[test]
    fn malformed_and_truncated() {
        check(
            r#"<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{<|end_message|><|message_model|><|content_text|>ok<|end_message|><|message_model|>g<|content_invoke_tool_json|>{"name":"g""#,
            vec![
                Event::Error(
                    "malformed tool call JSON (EOF while parsing an object at line 1 column 20): {\"name\":\"f\",\"args\":{"
                        .into(),
                ),
                Event::Text("ok".into()),
                Event::Error("tool call g was truncated".into()),
            ],
        );
        assert!(matches!(
            &parse(
                b"<|message_model|>a<|content_invoke_tool_json|>{\"name\":\"b\"}<|end_message|>",
                1
            )[..],
            [Event::Error(_)]
        ));
        // A partial marker at the end is plain text.
        assert_eq!(
            parse(b"<|message_model|><|content_text|>a <|end_mess", 1),
            vec![Event::Text("a <|end_mess".into())]
        );
        // Broken UTF-8 never panics.
        assert_eq!(
            parse(b"\xff<|message_user|>", 1),
            vec![Event::Text("\u{fffd}".into()), Event::End]
        );
    }
}
