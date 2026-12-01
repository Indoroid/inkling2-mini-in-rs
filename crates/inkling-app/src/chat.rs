//! Interactive `inkling chat`.
use crate::{
    cli::{self, ModelArgs, SamplingArgs},
    engine::{Finish, Session},
    parser::{Event, Parser},
    sampler::{Params, Sampler},
    template::{ChatTemplate, InklingChat},
    tokenizer::Tokenizer,
};
use anyhow::{Context, Result, bail};
use rustyline::{DefaultEditor, error::ReadlineError};
use serde_json::{Value, json};
use std::io::{IsTerminal, Write};

#[derive(clap::Args)]
pub struct Args {
    #[command(flatten)]
    pub model: ModelArgs,
    #[command(flatten)]
    pub sampling: SamplingArgs,
    #[arg(long)]
    pub system: Option<String>,
    /// none, minimal, low, medium, high, xhigh, max, or a number in [0, 0.99].
    #[arg(long)]
    pub effort: Option<String>,
    /// OpenAI-style tool definitions (a JSON array).
    #[arg(long)]
    pub tools: Option<std::path::PathBuf>,
    #[arg(short = 'n', long, default_value_t = 1024)]
    pub max_tokens: usize,
    /// Inkling2V BF16 projector GGUF; enables /image.
    #[cfg(feature = "vision")]
    #[arg(long)]
    pub mmproj: Option<std::path::PathBuf>,
}

const HELP: &str = "/system <text>  /effort <name|number>  /tools <file.json>  /think on|off
/image <path> (attach to the next message, needs --mmproj)  /reset  /exit
End a line with \\ to continue it.";

struct Chat {
    system: Option<String>,
    effort: Option<Value>,
    tools: Vec<Value>,
    think: bool,
    messages: Vec<Value>,
    /// Embedding rows of every image in the conversation, in prompt order.
    images: Vec<Vec<f32>>,
    /// Images for the next user message.
    pending: Vec<Vec<f32>>,
}

impl Chat {
    fn messages(&self) -> Vec<Value> {
        let system = self
            .system
            .iter()
            .map(|s| json!({"role": "system", "content": s}));
        system.chain(self.messages.iter().cloned()).collect()
    }
}

pub fn run(args: Args) -> Result<()> {
    let (gguf, tokenizer) = cli::open(&args.model)?;
    let params = args.sampling.apply(Params::from_gguf(gguf));
    let mut chat = Chat {
        system: args.system,
        effort: args.effort.as_deref().map(parse_effort).transpose()?,
        tools: args
            .tools
            .as_deref()
            .map(load_tools)
            .transpose()?
            .unwrap_or_default(),
        think: true,
        messages: Vec::new(),
        images: Vec::new(),
        pending: Vec::new(),
    };
    eprintln!("Binding the model...");
    #[cfg(feature = "vision")]
    let mmproj = args.mmproj.as_deref();
    #[cfg(not(feature = "vision"))]
    let mmproj = None;
    let mut session = cli::session(gguf, &tokenizer, &args.model, mmproj)?;
    let mut editor = DefaultEditor::new()?;
    let history = if std::io::stdin().is_terminal() {
        std::env::home_dir().map(|h| h.join(".inkling_history"))
    } else {
        None
    };
    if let Some(path) = &history {
        let _ = editor.load_history(path);
    }
    eprintln!("{HELP}");
    while let Some(line) = read(&mut editor, "> ")? {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(command) = line.strip_prefix('/') {
            match command_line(&mut chat, &session, command) {
                Ok(true) => continue,
                Ok(false) => break,
                Err(error) => {
                    eprintln!("error: {error:#}");
                    continue;
                }
            }
        }
        if chat.pending.is_empty() {
            chat.messages.push(json!({"role": "user", "content": line}));
        } else {
            let mut content: Vec<Value> = chat
                .pending
                .iter()
                .map(|_| json!({"type": "image"}))
                .collect();
            content.push(json!({"type": "text", "text": line}));
            chat.messages
                .push(json!({"role": "user", "content": content}));
            chat.images.append(&mut chat.pending);
        }
        if let Err(error) = turn(
            &mut chat,
            &mut session,
            &tokenizer,
            &params,
            args.max_tokens,
            &mut editor,
        ) {
            eprintln!("error: {error:#}");
        }
    }
    if let Some(path) = &history {
        let _ = editor.save_history(path);
    }
    Ok(())
}

/// Reads one logical line; a trailing backslash continues it.
fn read(editor: &mut DefaultEditor, prompt: &str) -> Result<Option<String>> {
    let mut text = String::new();
    let mut prompt = prompt;
    loop {
        match editor.readline(prompt) {
            Ok(line) => {
                if let Some(head) = line.strip_suffix('\\') {
                    text.push_str(head);
                    text.push('\n');
                    prompt = ". ";
                    continue;
                }
                text.push_str(&line);
                let _ = editor.add_history_entry(text.as_str());
                return Ok(Some(text));
            }
            Err(ReadlineError::Interrupted) => {
                text.clear();
                prompt = "> ";
            }
            Err(ReadlineError::Eof) => return Ok(None),
            Err(error) => return Err(error.into()),
        }
    }
}

/// Handles a slash command; returns false on /exit.
fn command_line(chat: &mut Chat, _session: &Session<'_>, command: &str) -> Result<bool> {
    let (name, rest) = command.split_once(' ').unwrap_or((command, ""));
    let rest = rest.trim();
    match name {
        "exit" | "quit" => return Ok(false),
        "reset" => {
            chat.messages.clear();
            chat.images.clear();
            chat.pending.clear();
        }
        #[cfg(feature = "vision")]
        "image" => {
            let encode = _session.vision.as_ref().context("/image needs --mmproj")?;
            let rows = encode
                .encode(rest, inkling_vision::Arithmetic::Bf16)?
                .into_vec();
            eprintln!(
                "[image attached to the next message: {} embedding rows]",
                rows.len() / 2304
            );
            chat.pending.push(rows);
        }
        "system" => chat.system = Some(rest.to_owned()).filter(|s| !s.is_empty()),
        "effort" => chat.effort = Some(parse_effort(rest)?),
        "tools" => chat.tools = load_tools(rest.as_ref())?,
        "think" => match rest {
            "on" => chat.think = true,
            "off" => chat.think = false,
            _ => bail!("use /think on or /think off"),
        },
        _ => eprintln!("{HELP}"),
    }
    Ok(true)
}

fn parse_effort(text: &str) -> Result<Value> {
    let value = text
        .parse::<f64>()
        .map_or_else(|_| json!(text), |x| json!(x));
    // Rendering validates the name or range exactly like the template does.
    InklingChat.render(&[], &[], Some(&value))?;
    Ok(value)
}

fn load_tools(path: &std::path::Path) -> Result<Vec<Value>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let value: Value = serde_json::from_str(&text)?;
    let tools = value.get("tools").unwrap_or(&value);
    tools
        .as_array()
        .cloned()
        .context("expected a JSON array of tool definitions")
}

fn boundary(open: bool, event: &Event, think: bool) -> (bool, &'static str) {
    match (open, event) {
        (false, Event::Reasoning(_)) if think => (true, "\x1b[2mthinking:\x1b[0m\n"),
        (true, Event::Text(_)) => (false, "\n\nanswer:\n"),
        (true, Event::ToolCall { .. }) => (false, "\n"),
        _ => (open, ""),
    }
}

/// Generates assistant output until the turn ends without tool calls.
fn turn(
    chat: &mut Chat,
    session: &mut Session<'_>,
    tokenizer: &Tokenizer,
    params: &Params,
    max_tokens: usize,
    editor: &mut DefaultEditor,
) -> Result<()> {
    loop {
        let rendered =
            InklingChat.render_segments(&chat.messages(), &chat.tools, chat.effort.as_ref())?;
        let mut prompt = tokenizer.encode_segments(rendered.segments())?;
        let offsets = tokenizer.take_image_slots(&mut prompt);
        anyhow::ensure!(
            offsets.len() == chat.images.len(),
            "image placeholders and images do not match"
        );
        let images: Vec<_> = offsets
            .into_iter()
            .zip(chat.images.iter().cloned())
            .collect();
        let mut sampler = Sampler::new(params.clone());
        let mut parser = Parser::default();
        let (mut text, mut reasoning, mut calls) =
            (String::new(), String::new(), Vec::<Value>::new());
        let mut stdout = std::io::stdout();
        let mut open = false;
        // Returns true at the end of the turn.
        let mut show = |event: Event, calls: &mut Vec<Value>| -> Result<bool> {
            let (next_open, prefix) = boundary(open, &event, chat.think);
            open = next_open;
            if !prefix.is_empty() {
                write!(stdout, "{prefix}")?;
            }
            match event {
                Event::Reasoning(t) => {
                    if chat.think {
                        write!(stdout, "\x1b[2m{t}\x1b[0m")?;
                    }
                    reasoning.push_str(&t);
                }
                Event::Text(t) => {
                    write!(stdout, "{t}")?;
                    text.push_str(&t);
                }
                Event::ToolCall { name, arguments } => {
                    let id = format!("call_{}", calls.len());
                    let call = json!({"id": id, "type": "function", "function": {"name": name, "arguments": arguments}});
                    writeln!(stdout, "\n[tool call] {call}")?;
                    calls.push(call);
                }
                Event::Error(error) => writeln!(stdout, "\n[parse error] {error}")?,
                Event::End => return Ok(true),
            }
            stdout.flush()?;
            Ok(false)
        };
        let (finish, reused) =
            session.generate(&prompt, &images, max_tokens, &mut sampler, |id, _| {
                let mut ended = false;
                for event in parser.push_token(tokenizer, id) {
                    ended |= show(event, &mut calls)?;
                }
                Ok(!ended)
            })?;
        for event in parser.finish() {
            show(event, &mut calls)?;
        }
        println!();
        if finish == Finish::Length {
            eprintln!("[stopped at {max_tokens} tokens]");
        }
        eprintln!("[{} prompt tokens, {reused} reused]", prompt.len());

        let mut message = json!({"role": "assistant", "content": text});
        if !reasoning.is_empty() {
            message["reasoning_content"] = reasoning.into();
        }
        if !calls.is_empty() {
            message["tool_calls"] = calls.clone().into();
        }
        chat.messages.push(message);
        if calls.is_empty() {
            return Ok(());
        }
        for call in &calls {
            let name = call["function"]["name"].as_str().unwrap_or("");
            let Some(result) = read(editor, &format!("result of {name}> "))? else {
                bail!("no tool result");
            };
            chat.messages
                .push(json!({"role": "tool", "tool_call_id": call["id"], "content": result}));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_boundary() {
        let reasoning = Event::Reasoning("reasoning".into());
        let text = Event::Text("answer".into());
        let call = Event::ToolCall {
            name: "tool".into(),
            arguments: json!({}),
        };

        let (open, prefix) = boundary(false, &reasoning, true);
        assert_eq!((open, prefix), (true, "\x1b[2mthinking:\x1b[0m\n"));
        assert_eq!(boundary(open, &reasoning, true), (true, ""));
        let (closed, prefix) = boundary(open, &text, true);
        assert_eq!((closed, prefix), (false, "\n\nanswer:\n"));
        assert_eq!(boundary(closed, &text, true), (false, ""));
        let (closed, prefix) = boundary(open, &call, true);
        assert_eq!((closed, prefix), (false, "\n"));
        assert_eq!(boundary(closed, &call, true), (false, ""));
        assert_eq!(boundary(false, &text, true), (false, ""));
        let (open, prefix) = boundary(false, &reasoning, false);
        assert_eq!((open, prefix), (false, ""));
        assert_eq!(boundary(open, &text, false), (false, ""));
    }
}
