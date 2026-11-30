//! Run the reference model greedily over a fixed prompt set and write one routing trace per prompt.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use inkling_app::{
    template::{ChatTemplate, InklingChat},
    tokenizer::Tokenizer,
};
use inkling_engine::reference::{Math, Model};
use inkling_gguf::Gguf;
use serde_json::{Value, json};
use std::{fs::File, io::BufWriter, io::Write, path::PathBuf, time::Instant};

#[derive(Parser)]
struct Args {
    #[arg(short, long, default_value_os_t = std::env::home_dir().unwrap_or_default().join("Downloads/Inkling-2-Mini-UD-Q4_K_XL.gguf"))]
    model: PathBuf,
    #[arg(short, long)]
    out: PathBuf,
    #[arg(short, long, default_value_t = 6)]
    threads: usize,
    /// Run only the prompts with these names.
    #[arg(long)]
    only: Vec<String>,
}

struct Prompt {
    name: &'static str,
    /// None = raw text continuation.
    messages: Option<Value>,
    raw: &'static str,
    tools: Value,
    effort: Option<&'static str>,
    predict: usize,
}

fn prompts() -> Vec<Prompt> {
    let chat = |name, text: &str, effort, predict| Prompt {
        name,
        messages: Some(json!([{"role": "user", "content": text}])),
        raw: "",
        tools: json!([]),
        effort,
        predict,
    };
    vec![
        chat(
            "chat",
            "I keep losing focus when I work from home. Give me a short, practical plan for a typical weekday.",
            Some("low"),
            260,
        ),
        chat(
            "code",
            "Write a Rust function `fn split_csv_line(line: &str) -> Vec<String>` that handles double-quoted fields with escaped quotes, plus three unit tests.",
            Some("low"),
            320,
        ),
        Prompt {
            name: "prose",
            messages: None,
            raw: "The lighthouse on Carrow Point had been dark for eleven years when Mara Ellison climbed its spiral stairs with a borrowed key and a paraffin lamp. The wind off the strait",
            tools: json!([]),
            effort: None,
            predict: 220,
        },
        chat(
            "math",
            "A tank holds 1200 litres. Pipe A fills it in 6 hours and pipe B drains it in 10 hours. Starting empty with both open, when is it full? Then compute the integral of x^2 e^x dx. Show the steps.",
            None,
            320,
        ),
        chat(
            "multilingual",
            "Translate into French, German, Spanish, Japanese and Hindi: \"The train to the coast leaves at seven, so pack light and bring an umbrella.\" Then explain one idiom from each language in a sentence.",
            Some("minimal"),
            260,
        ),
        Prompt {
            name: "tools",
            messages: Some(json!([
                {"role": "system", "content": "You are a travel assistant. Call tools when they help."},
                {"role": "user", "content": "What's the weather in Lisbon on 2026-12-12, and find me the two cheapest flights from Berlin to Lisbon that day?"}
            ])),
            raw: "",
            tools: json!([
                {"type": "function", "function": {"name": "get_weather", "description": "Daily forecast for a city.",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "date": {"type": "string", "description": "ISO date"}}, "required": ["city", "date"]}}},
                {"type": "function", "function": {"name": "search_flights", "description": "Search one-way flights, sorted by price.",
                    "parameters": {"type": "object", "properties": {"from": {"type": "string"}, "to": {"type": "string"}, "date": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["from", "to", "date"]}}}
            ]),
            effort: Some("low"),
            predict: 200,
        },
        chat(
            "summary",
            "Summarise the following in four bullet points for a busy manager.\n\nOur Q3 migration moved the billing service from the legacy monolith to three smaller services: invoicing, payments and ledger. Invoicing went live first in July and cut median invoice generation time from 40 seconds to 3. Payments followed in August but suffered two incidents: a retry storm that double-charged 212 customers (all refunded within a day) and a certificate expiry that blocked card payments for 47 minutes. Ledger is still in shadow mode because reconciliation against the monolith shows a 0.02% mismatch, mostly from currency rounding. The team estimates two more sprints to close the gap. Infrastructure cost is up 18% during the dual-running period and should fall 25% below the old baseline once the monolith is retired. Hiring for the on-call rotation is behind: two of four planned engineers have joined.",
            Some("minimal"),
            160,
        ),
    ]
}

fn main() -> Result<()> {
    let args = Args::parse();
    std::fs::create_dir_all(&args.out)?;
    // SAFETY: the model file is treated as immutable.
    let gguf = unsafe { Gguf::open(&args.model)? };
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let model = Model::bind(&gguf, args.threads, Math::Ggml)?;
    for prompt in prompts() {
        if !args.only.is_empty() && !args.only.iter().any(|n| n == prompt.name) {
            continue;
        }
        let text = match &prompt.messages {
            Some(messages) => InklingChat.render(
                messages.as_array().unwrap(),
                prompt.tools.as_array().unwrap(),
                prompt.effort.map(|e| json!(e)).as_ref(),
            )?,
            None => prompt.raw.to_owned(),
        };
        let ids = tokenizer.encode(&text)?;
        ensure!(
            !ids.is_empty(),
            "prompt {} encodes to zero tokens",
            prompt.name
        );
        let path = args.out.join(format!("{}.trc", prompt.name));
        let mut out = BufWriter::new(File::create(&path)?);
        inkling_trace::write_header(&mut out, prompt.name, ids.len())?;
        let mut sequence = model.sequence(ids.len());
        let start = Instant::now();
        let mut next = ids[0];
        let mut text_out = Vec::new();
        let mut steps = 0;
        for i in 0..ids.len() + prompt.predict {
            steps += 1;
            let prefill = i + 1 < ids.len();
            let mut routes = Vec::with_capacity(inkling_trace::VISITS);
            let mut record = |name: &str, slot: Option<usize>, values: &[f32]| {
                if name == "ffn_moe_route" {
                    routes.push((slot.unwrap(), values.to_vec()));
                }
            };
            let logits = sequence.step(next, !prefill, Some(&mut record))?;
            inkling_trace::write_token(&mut out, next, &routes)?;
            if prefill {
                next = ids[i + 1];
                continue;
            }
            let logits = logits.context("missing logits")?;
            let (best, _) = logits
                .iter()
                .enumerate()
                .reduce(|(b, x), (n, y)| if y > x { (n, y) } else { (b, x) })
                .context("empty logits")?;
            next = best as u32;
            if tokenizer.is_end(next) {
                break;
            }
            text_out.extend_from_slice(tokenizer.piece(next).unwrap_or_default());
        }
        out.flush()?;
        eprintln!(
            "{}: {} prompt + {} generated tokens in {:.1} s -> {}\n---\n{}\n---",
            prompt.name,
            ids.len(),
            steps - ids.len(),
            start.elapsed().as_secs_f64(),
            path.display(),
            String::from_utf8_lossy(&text_out)
        );
    }
    Ok(())
}
