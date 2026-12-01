mod bench;
mod kv_bench;

use anyhow::{Result, bail, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use inkling_app::{
    cli::{CacheArgs, ExpertArgs, SamplingArgs, stream_experts},
    engine::{Engine as AppEngine, Finish},
    sampler::{Params, Sampler},
    spec::{self, Decode, Speculator},
    template::{ChatTemplate, InklingChat},
    tokenizer::{Tokenizer, Utf8Stream},
};
use inkling_engine::{
    fast::{self, Input},
    reference::{self, CacheType, Math, Trace},
};
use inkling_gguf::Gguf;
use std::{
    fs::{self, File},
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Parser)]
#[command(about = "Inkling-2-Mini CPU runtime")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Show GGUF metadata and tensor offsets.
    Inspect { gguf: PathBuf },
    /// Generate from a raw prompt or a templated user message with optional image.
    Run(Run),
    /// Chat interactively with the model.
    Chat(inkling_app::chat::Args),
    /// Serve OpenAI- and Anthropic-compatible HTTP APIs.
    Serve(inkling_app::server::Args),
    /// Score the second half of each independent token chunk as llama-perplexity does.
    Perplexity(Perplexity),
    /// Measure prompt processing and token generation on separate sequences.
    Bench(bench::Args),
    /// Measure long-context decode with real or replayed KV state.
    KvBench(kv_bench::Args),
    /// Encode input text as GGUF token IDs.
    Tokenize {
        #[arg(short, long, env = "INKLING_MODEL", default_value_os_t = default_model())]
        model: PathBuf,
        text: String,
    },
    /// Build speculative n-gram caches.
    SpecCache {
        #[command(subcommand)]
        command: SpecCacheCommand,
    },
}

#[derive(Subcommand)]
enum SpecCacheCommand {
    /// Build a model-fingerprinted cache from source text files.
    Build(SpecCacheBuild),
}

#[derive(clap::Args)]
struct SpecCacheBuild {
    #[arg(short, long, env = "INKLING_MODEL", default_value_os_t = default_model())]
    model: PathBuf,
    /// Output cache file.
    #[arg(short, long)]
    output: PathBuf,
    /// UTF-8 source files to tokenize into the static cache.
    #[arg(required = true)]
    files: Vec<PathBuf>,
}

#[derive(clap::Args)]
struct Run {
    #[arg(short, long, env = "INKLING_MODEL", default_value_os_t = default_model())]
    model: PathBuf,
    #[arg(long, allow_hyphen_values = true)]
    prompt: String,
    /// Inkling2V BF16 multimodal projector GGUF.
    #[cfg(feature = "vision")]
    #[arg(long, requires = "image")]
    mmproj: Option<PathBuf>,
    /// Image to place before the prompt text in the user message.
    #[cfg(feature = "vision")]
    #[arg(long, requires = "mmproj", conflicts_with = "raw")]
    image: Option<PathBuf>,
    #[arg(short = 'n', long = "predict", default_value_t = 32)]
    tokens: usize,
    #[arg(long)]
    raw: bool,
    #[arg(short = 't', long, default_value_t = 8)]
    threads: usize,
    /// Use the scalar oracle.
    #[arg(long)]
    reference: bool,
    #[arg(long, hide = true, conflicts_with = "reference")]
    token_prefill: bool,
    #[arg(long, value_enum, default_value_t = Arithmetic::Ggml)]
    math: Arithmetic,
    #[command(flatten)]
    cache: CacheArgs,
    #[command(flatten)]
    experts: ExpertArgs,
    #[command(flatten)]
    spec: spec::Args,
    #[command(flatten)]
    sampling: SamplingArgs,
    #[arg(long, hide = true)]
    capture: Option<PathBuf>,
    #[arg(long, hide = true, requires = "capture")]
    trace: bool,
}

#[derive(clap::Args)]
struct Perplexity {
    #[arg(short, long, env = "INKLING_MODEL", default_value_os_t = default_model())]
    model: PathBuf,
    #[arg(short, long)]
    file: PathBuf,
    #[arg(short = 'c', long, default_value_t = 512)]
    context: usize,
    #[arg(long)]
    chunks: Option<usize>,
    #[arg(short = 't', long, default_value_t = 4)]
    threads: usize,
    /// Use the scalar oracle.
    #[arg(long)]
    reference: bool,
    #[command(flatten)]
    cache: CacheArgs,
    #[command(flatten)]
    experts: ExpertArgs,
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Arithmetic {
    /// Use full-width projection activations and default to F32 for unspecified cache sides.
    F32,
    /// Use llama.cpp CPU operand rounding, with AVX-512 BF16 for vision.
    Ggml,
}

fn default_model() -> PathBuf {
    std::env::home_dir()
        .unwrap_or_default()
        .join("Downloads/Inkling-2-Mini-UD-Q4_K_XL.gguf")
}

fn main() -> Result<()> {
    let mut serve = false;
    let argv = std::env::args_os().enumerate().map(|(i, arg)| {
        if i == 1 {
            serve = arg == "serve";
        }
        if serve && arg == "-np" {
            "--parallel".into()
        } else {
            arg
        }
    });
    match Cli::parse_from(argv).command {
        Command::Inspect { gguf } => inspect(&gguf),
        Command::Run(args) => run(args),
        Command::Chat(args) => inkling_app::chat::run(args),
        Command::Serve(args) => inkling_app::server::run(args),
        Command::Perplexity(args) => perplexity(args),
        Command::Bench(args) => bench::run(args),
        Command::KvBench(args) => kv_bench::run(args),
        Command::Tokenize { model, text } => {
            // SAFETY: the command treats the supplied GGUF file as immutable.
            let gguf = unsafe { Gguf::open(&model)? };
            let tokenizer = Tokenizer::from_gguf(&gguf)?;
            println!("{}", serde_json::to_string(&tokenizer.encode(&text)?)?);
            Ok(())
        }
        Command::SpecCache {
            command: SpecCacheCommand::Build(args),
        } => spec_cache_build(args),
    }
}

fn spec_cache_build(args: SpecCacheBuild) -> Result<()> {
    // SAFETY: the command treats the supplied GGUF file as immutable.
    let gguf = unsafe { Gguf::open(&args.model)? };
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let mut builder = spec::StaticCacheBuilder::default();
    for path in args.files {
        builder.add(&tokenizer.encode(&fs::read_to_string(path)?)?);
    }
    builder.write(&args.output, inkling_app::cli::spec_fingerprint(&gguf)?)
}

fn inspect(path: &Path) -> Result<()> {
    // SAFETY: the command treats the supplied GGUF file as immutable.
    let gguf = unsafe { Gguf::open(path)? };
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    writeln!(
        out,
        "version 3 tensors {} kvs {}",
        gguf.tensors().len(),
        gguf.metadata().len()
    )?;
    for (key, value) in gguf.metadata() {
        writeln!(out, "{key} = {value}")?;
    }
    writeln!(
        out,
        "data_start {} align {}",
        gguf.data_start(),
        gguf.alignment()
    )?;
    writeln!(out, "name\ttype\tshape\toffset")?;
    for tensor in gguf.tensors() {
        writeln!(
            out,
            "{}\t{:?}\t{:?}\t{}",
            tensor.name, tensor.kind, tensor.shape, tensor.offset
        )?;
    }
    out.flush()?;
    Ok(())
}

fn run(args: Run) -> Result<()> {
    args.spec
        .check(args.reference || args.math == Arithmetic::F32)?;
    if let Some(dir) = &args.capture {
        fs::create_dir_all(dir)?;
    }
    // SAFETY: the command treats the supplied GGUF file as immutable.
    let gguf = unsafe { Gguf::open(&args.model)? };
    let drafts =
        spec::DraftSession::load(&args.spec, || inkling_app::cli::spec_fingerprint(&gguf))?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    #[cfg_attr(not(feature = "vision"), allow(unused_mut))]
    let mut prompt_ids = if args.raw {
        tokenizer.encode(&args.prompt)?
    } else {
        let content = serde_json::json!(args.prompt);
        #[cfg(feature = "vision")]
        let content = if args.image.is_some() {
            serde_json::json!([{"type": "image"}, {"type": "text", "text": content}])
        } else {
            content
        };
        let template = InklingChat;
        let mut rendered = template.render_segments(
            &[serde_json::json!({"role": "user", "content": content})],
            &[],
            None,
        )?;
        rendered
            .0
            .push((template.generation_prompt().to_owned(), true));
        // Control tokens come only from template markup (A1-1).
        tokenizer.encode_segments(rendered.segments())?
    };
    #[cfg(feature = "vision")]
    let image = if let (Some(path), Some(mmproj)) = (&args.image, &args.mmproj) {
        // SAFETY: the command treats the supplied projector as immutable.
        let projector = unsafe { Gguf::open(mmproj)? };
        let encoder = inkling_vision::Encoder::bind(&projector, args.threads)?;
        let math = match args.math {
            Arithmetic::Ggml => inkling_vision::Arithmetic::Bf16,
            Arithmetic::F32 => inkling_vision::Arithmetic::F32,
        };
        let start = Instant::now();
        let rows = encoder.encode(path, math)?;
        eprintln!(
            "Vision: {} rows in {:.3} s",
            rows.len(),
            start.elapsed().as_secs_f64()
        );
        let offsets = tokenizer.take_image_slots(&mut prompt_ids);
        ensure!(offsets.len() == 1, "rendered image placeholder is missing");
        if let Some(dir) = &args.capture {
            write_floats(&dir.join("image.f32"), rows.as_slice())?;
            write_ids(&dir.join("image-offset"), &[offsets[0].try_into()?])?;
        }
        Some((offsets[0], rows))
    } else {
        None
    };
    ensure!(!prompt_ids.is_empty(), "the prompt encodes to zero tokens");
    #[cfg(feature = "vision")]
    let input = match &image {
        Some((offset, rows)) => vec![
            Input::Tokens(&prompt_ids[..*offset]),
            Input::Embeddings(rows.as_slice()),
            Input::Tokens(&prompt_ids[*offset..]),
        ],
        None => vec![Input::Tokens(&prompt_ids)],
    };
    #[cfg(not(feature = "vision"))]
    let input = vec![Input::Tokens(&prompt_ids)];
    let math = match args.math {
        Arithmetic::F32 => Math::F32,
        Arithmetic::Ggml => Math::Ggml,
    };
    let [k, v] = args.cache.types(if math == Math::F32 {
        CacheType::F32
    } else {
        CacheType::F16
    });
    let mut model = if args.reference || math == Math::F32 {
        args.cache.check_reference()?;
        ensure!(
            !args.token_prefill,
            "--token-prefill requires the fast path"
        );
        Engine::Reference(reference::Model::bind_with_cache(
            &gguf,
            args.threads,
            math,
            k,
            v,
        )?)
    } else {
        Engine::Fast(fast::Model::bind_with_cache(&gguf, args.threads, k, v)?)
    };
    let n_inputs = input.iter().map(Input::len).sum::<usize>();
    let mut tokens = args.tokens;
    if let Engine::Fast(m) = &mut model {
        ensure!(n_inputs <= m.context(), "prompt exceeds the model context");
        // The final sample can stop the response at a full context without
        // trying to append a row beyond the context limit.
        tokens = tokens.min(m.context().saturating_sub(n_inputs).saturating_add(1));
        args.cache.configure(m)?;
        m.set_speculation_tile(args.spec.max_tile());
        let kv = m.kv_bytes(n_inputs.saturating_add(tokens.saturating_sub(1)));
        stream_experts(m, &gguf, &args.experts, kv)?;
    }
    let mut sequence = model.sequence(n_inputs, tokens)?;
    if let Some(dir) = &args.capture {
        write_ids(&dir.join("prompt.ids"), &prompt_ids)?;
    }

    let mut trace_error = None;
    let mut trace = |name: &str, slot: Option<usize>, values: &[f32]| {
        if trace_error.is_none() {
            let name = slot.map_or_else(|| name.to_owned(), |slot| format!("{name}-{slot}"));
            let path = args.capture.as_ref().unwrap().join(format!("{name}.f32"));
            trace_error = write_floats(&path, values).err();
        }
    };
    let prefill = Instant::now();
    let mut logits = sequence
        .prefill(&input, args.token_prefill, args.trace.then_some(&mut trace))?
        .to_vec();
    if let Some(error) = trace_error {
        return Err(error);
    }
    eprintln!(
        "Prefill: {} tokens in {:.3} s",
        n_inputs,
        prefill.elapsed().as_secs_f64()
    );
    if let Some(dir) = &args.capture {
        write_floats(&dir.join("logits.f32"), &logits)?;
    }

    let max_piece = tokenizer.max_piece_len();
    let mut stream = Utf8Stream::with_token_capacity(max_piece);
    let mut decoded = String::with_capacity(3 * (max_piece + 3));
    let mut generated = args
        .capture
        .as_ref()
        .map(|_| Vec::with_capacity(tokens.min(1024)));
    let mut sampled = 0_usize;
    // Every decode step's logits, for engine parity checks.
    let mut steps_out = match &args.capture {
        Some(dir) => Some(BufWriter::new(File::create_new(dir.join("decode.f32"))?)),
        None => None,
    };
    let mut stdout = io::stdout().lock();
    let mut sampler = Sampler::new(args.sampling.apply(Params::greedy()));
    let mut speculator = Speculator::new(&args.spec, &drafts);
    let decode = Instant::now();
    while sampled < tokens {
        let (count, finish) = speculator.step(
            Decode {
                engine: &mut sequence,
                sampler: &mut sampler,
                history: &mut prompt_ids,
                logits: &mut logits,
                cancel: None,
            },
            tokens - sampled,
            fast::TILE,
            |id, _| {
                if let Some(ids) = &mut generated {
                    ids.push(id);
                }
                if tokenizer.is_end(id) {
                    return Ok(Some(Finish::Stop));
                }
                stream.push_into(tokenizer.piece(id).unwrap(), &mut decoded);
                stdout.write_all(decoded.as_bytes())?;
                stdout.flush()?;
                Ok(None)
            },
            |next| {
                if let Some(out) = &mut steps_out {
                    for value in next {
                        out.write_all(&value.to_le_bytes())?;
                    }
                }
                Ok(())
            },
        )?;
        sampled += count;
        if finish.is_some() {
            break;
        }
    }
    stdout.write_all(stream.finish().as_bytes())?;
    writeln!(stdout)?;
    stdout.flush()?;
    let elapsed = decode.elapsed().as_secs_f64();
    if let (Some(dir), Some(generated)) = (&args.capture, generated) {
        write_ids(&dir.join("greedy.ids"), &generated)?;
    }
    if let Some(out) = steps_out {
        out.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    }
    let steps = sampled.saturating_sub(1);
    eprintln!(
        "Decode: {steps} steps in {elapsed:.3} s ({:.3} tok/s), {} tokens sampled",
        steps as f64 / elapsed,
        sampled
    );
    if args.spec.spec != spec::Mode::Off {
        eprintln!("Spec {:?}: {}", args.spec.spec, speculator.stats());
    }
    Ok(())
}

fn perplexity(args: Perplexity) -> Result<()> {
    ensure!(
        args.context >= 4,
        "context must contain at least four tokens"
    );
    ensure!(args.chunks != Some(0), "chunk limit must be positive");
    let text = fs::read_to_string(args.file)?;
    // SAFETY: the command treats the supplied GGUF file as immutable.
    let gguf = unsafe { Gguf::open(&args.model)? };
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let tokens = tokenizer.encode(&text)?;
    let available = tokens.len() / args.context;
    ensure!(available > 0, "the input does not fill one context");
    let chunks = args.chunks.unwrap_or(available).min(available);
    let [k, v] = args.cache.types(CacheType::F16);
    let model = if args.reference {
        args.cache.check_reference()?;
        Engine::Reference(reference::Model::bind_with_cache(
            &gguf,
            args.threads,
            Math::Ggml,
            k,
            v,
        )?)
    } else {
        let mut m = fast::Model::bind_with_cache(&gguf, args.threads, k, v)?;
        args.cache.configure(&mut m)?;
        let kv = m.kv_bytes(args.context);
        stream_experts(&mut m, &gguf, &args.experts, kv)?;
        Engine::Fast(m)
    };
    let first = args.context / 2;
    let start = Instant::now();
    let (mut nll, mut nll2, mut count) = (0.0, 0.0, 0);
    eprintln!(
        "{} input tokens, {chunks} chunks of {}, K {}, V {}",
        tokens.len(),
        args.context,
        k,
        v,
    );
    for (i, chunk) in tokens.chunks_exact(args.context).take(chunks).enumerate() {
        let mut losses = Vec::with_capacity(args.context - first);
        let mut score =
            |logits: &[f32], target: u32| losses.push(next_token_loss(logits, target as usize));
        match &model {
            // Like llama-perplexity, every row is part of one batch.
            Engine::Fast(m) => {
                let mut sequence = m.sequence(args.context)?;
                score(
                    sequence.prefill(&chunk[..=first], fast::TILE, None)?,
                    chunk[first + 1],
                );
                for pair in chunk[first + 1..].windows(2) {
                    score(sequence.step_batched(pair[0])?, pair[1]);
                }
            }
            Engine::Reference(m) => {
                let mut sequence = m.sequence(args.context);
                for (pos, pair) in chunk.windows(2).enumerate() {
                    if let Some(logits) = sequence.step(pair[0], pos >= first, None)? {
                        score(&logits, pair[1]);
                    }
                }
            }
        }
        for (pos, loss) in (first..).zip(losses) {
            ensure!(
                loss.is_finite(),
                "nonfinite loss at chunk {} position {pos}",
                i + 1
            );
            nll += loss;
            nll2 += loss * loss;
            count += 1;
        }
        eprintln!(
            "[{}] PPL {:.6} after {:.2} s",
            i + 1,
            (nll / count as f64).exp(),
            start.elapsed().as_secs_f64(),
        );
    }
    let mean = nll / count as f64;
    let ppl = mean.exp();
    let stderr =
        ((nll2 / count as f64 - mean * mean).max(0.0) / (count - 1).max(1) as f64).sqrt() * ppl;
    println!("Final estimate: PPL = {ppl:.6} +/- {stderr:.6} ({count} tokens, mean NLL {mean:.8})");
    Ok(())
}

fn next_token_loss(logits: &[f32], target: usize) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum = logits
        .iter()
        .map(|x| (f64::from(*x) - f64::from(max)).exp())
        .sum::<f64>();
    f64::from(max) - f64::from(logits[target]) + sum.ln()
}

enum Engine<'a> {
    Fast(fast::Model<'a>),
    Reference(reference::Model<'a>),
}

impl<'a> Engine<'a> {
    fn sequence(&self, prompt: usize, predict: usize) -> Result<Sequence<'_, 'a>> {
        Ok(match self {
            Self::Fast(m) => Sequence::Fast(Box::new(
                m.sequence(prompt.saturating_add(predict.saturating_sub(1)))?,
            )),
            Self::Reference(m) => Sequence::Reference {
                inner: m.sequence(prompt),
                logits: Vec::new(),
            },
        })
    }
}

enum Sequence<'m, 'a> {
    Fast(Box<fast::Sequence<'m, 'a>>),
    Reference {
        inner: reference::Sequence<'m, 'a>,
        logits: Vec<f32>,
    },
}

impl Sequence<'_, '_> {
    fn prefill<'t>(
        &mut self,
        input: &[Input<'_>],
        token_prefill: bool,
        trace: Option<&'t mut Trace<'t>>,
    ) -> Result<&[f32]> {
        match self {
            Self::Fast(s) => {
                s.prefill_inputs(input, if token_prefill { 1 } else { fast::TILE }, trace)
            }
            Self::Reference { inner, logits } => {
                *logits = inner.prefill_inputs(input, trace)?;
                Ok(logits)
            }
        }
    }
}

impl AppEngine for Sequence<'_, '_> {
    fn reset(&mut self, _capacity: usize) -> Result<()> {
        bail!("run sequences are single-use")
    }

    fn feed(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.prefill(&[Input::Tokens(tokens)], false, None)
    }

    fn decode(&mut self, id: u32) -> Result<&[f32]> {
        match self {
            Self::Fast(s) => s.step(id),
            Self::Reference { inner, logits } => {
                *logits = inner.step(id, true, None)?.unwrap();
                Ok(logits)
            }
        }
    }

    fn remaining_rows(&self) -> usize {
        match self {
            Self::Fast(s) => s.remaining_rows(),
            Self::Reference { .. } => usize::MAX,
        }
    }

    fn verify(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        match self {
            Self::Fast(s) => s.verify(tokens, false),
            Self::Reference { .. } => bail!("verification requires the fast engine"),
        }
    }

    fn commit(&mut self, accepted: usize) -> Result<&[f32]> {
        match self {
            Self::Fast(s) => s.commit(accepted),
            Self::Reference { .. } => bail!("verification requires the fast engine"),
        }
    }
}

fn write_ids(path: &Path, ids: &[u32]) -> Result<()> {
    let mut out = BufWriter::new(File::create_new(path)?);
    for id in ids {
        writeln!(out, "{id}")?;
    }
    out.flush()?;
    Ok(())
}

fn write_floats(path: &Path, values: &[f32]) -> Result<()> {
    let mut out = BufWriter::new(File::create_new(path)?);
    for value in values {
        out.write_all(&value.to_le_bytes())?;
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod capture_tests {
    use super::*;

    #[test]
    fn capture_outputs_are_exclusive() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("inkling-capture-test-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let source = dir.join("source");
        fs::write(&source, b"unchanged")?;
        fs::hard_link(&source, dir.join("greedy.ids"))?;
        std::os::unix::fs::symlink(&source, dir.join("logits.f32"))?;
        assert!(write_ids(&dir.join("greedy.ids"), &[1]).is_err());
        assert!(write_floats(&dir.join("logits.f32"), &[0.]).is_err());
        assert_eq!(fs::read(&source)?, b"unchanged");
        fs::remove_dir_all(dir)?;
        Ok(())
    }
}
