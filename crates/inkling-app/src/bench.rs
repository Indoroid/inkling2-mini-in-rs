use anyhow::{Context, Result, ensure};
use inkling_app::{
    engine::{Engine, FastEngine},
    sampler::{Params, Sampler},
    server::openai,
    spec::{self, Decode, Mode, Speculator, Stats},
    tokenizer::Tokenizer,
};
use inkling_engine::{fast, reference::VOCAB};
use inkling_gguf::{Gguf, Value};
use std::{fs, path::PathBuf, time::Instant};

#[derive(clap::Args)]
pub struct Args {
    #[arg(short, long, env = "INKLING_MODEL", default_value_os_t = super::default_model())]
    model: PathBuf,
    #[arg(short = 'p', long, default_value_t = 64)]
    prompt: usize,
    /// Take the first -p tokens from this UTF-8 text instead of sampling random token IDs.
    #[arg(long)]
    text: Option<PathBuf>,
    #[arg(short = 'n', long, default_value_t = 32)]
    generate: usize,
    #[arg(short = 't', long, default_value_t = 8)]
    threads: usize,
    #[arg(short = 'r', long, default_value_t = 3)]
    repetitions: usize,
    #[command(flatten)]
    experts: inkling_app::cli::ExpertArgs,
    #[command(flatten)]
    cache: inkling_app::cli::CacheArgs,
    #[command(flatten)]
    spec: spec::Args,
    /// Benchmark greedy continuation from this entire UTF-8 prompt.
    #[arg(long, conflicts_with = "text")]
    workload: Option<PathBuf>,
    /// Read --workload as a recorded OpenAI chat request and apply the chat template.
    #[arg(long, requires = "workload")]
    workload_chat: bool,
    /// Save every generated ID from the workload, including end tokens.
    #[arg(long, requires = "workload")]
    generation_ids: Option<PathBuf>,
}

unsafe extern "C" {
    fn rand() -> std::ffi::c_int;
    fn srand(seed: std::ffi::c_uint);
}

fn random_token() -> u32 {
    // SAFETY: rand has no pointers. Only this benchmark thread calls it.
    unsafe { rand() as u32 % VOCAB as u32 }
}

pub fn run(args: Args) -> Result<()> {
    args.spec.check(false, args.cache.kv_sparse)?;
    ensure!(args.repetitions > 0, "repetitions must be positive");
    ensure!(
        args.prompt > 0 || args.generate > 0,
        "at least one test must have tokens"
    );
    // SAFETY: the supplied GGUF is treated as immutable.
    let gguf = unsafe { Gguf::open(&args.model)? };
    let drafts =
        spec::DraftSession::load(&args.spec, || inkling_app::cli::spec_fingerprint(&gguf))?;
    let [k, v] = args.cache.types(fast::CacheType::F16);
    let mut model = fast::Model::bind_with_cache(&gguf, args.threads, k, v)?;
    args.cache.configure(&mut model)?;
    model.set_speculation_tile(args.spec.max_tile());
    let workload = load_workload(&args, &gguf)?;
    let capacity = match &workload {
        Some(ids) => ids
            .len()
            .checked_add(args.generate - 1)
            .context("workload size overflow")?,
        None => args.prompt.max(args.generate),
    };
    model.check_capacity(capacity)?;
    let kv = model.kv_bytes(capacity);
    inkling_app::cli::stream_experts(&mut model, &gguf, &args.experts, kv)?;
    if let Some(ids) = workload {
        return benchmark_workload(&model, &args, capacity, &ids, &drafts);
    }
    let bos = if matches!(
        gguf.get("tokenizer.ggml.add_bos_token"),
        Some(Value::Bool(true))
    ) {
        let id = gguf
            .get("tokenizer.ggml.bos_token_id")
            .and_then(Value::as_usize)
            .context("model requests BOS without a valid token ID")?;
        ensure!(id < VOCAB, "invalid BOS token ID");
        Some(id as u32)
    } else {
        None
    };
    let text = args
        .text
        .as_ref()
        .map(|path| -> Result<Vec<u32>> {
            ensure!(args.prompt > 0, "--text needs a nonzero prompt length");
            let tokenizer = inkling_app::tokenizer::Tokenizer::from_gguf(&gguf)?;
            let mut ids = tokenizer.encode(&fs::read_to_string(path)?)?;
            ensure!(
                ids.len() >= args.prompt,
                "--text encodes to {} tokens, need {}",
                ids.len(),
                args.prompt
            );
            ids.truncate(args.prompt);
            Ok(ids)
        })
        .transpose()?;
    // SAFETY: the benchmark owns the C RNG. This is libc's default seed.
    unsafe { srand(1) };

    println!("Threads: {} (CPUs {:?})", args.threads, model.worker_cpus());
    println!(
        "| test | tok/s (mean ± sd) | major faults/token | disk MB/token | expert hit rate | expert wait ms/token |"
    );
    println!("| ---: | ---: | ---: | ---: | ---: | ---: |");
    for (is_prompt, count) in [(true, args.prompt), (false, args.generate)] {
        if count == 0 {
            continue;
        }
        let mut ids = if is_prompt {
            text.clone().unwrap_or_else(|| vec![0; count])
        } else {
            Vec::new()
        };
        let mut eval = |seq: &mut fast::Sequence<'_, '_>, count: usize| -> Result<()> {
            if is_prompt {
                if text.is_none() {
                    ids[0] = bos.unwrap_or_else(random_token);
                    for id in &mut ids[1..count] {
                        *id = random_token();
                    }
                }
                std::hint::black_box(seq.prefill(&ids[..count], fast::TILE, None)?);
            } else {
                let mut token = bos.unwrap_or_else(random_token);
                for _ in 0..count {
                    std::hint::black_box(seq.step(token)?);
                    token = random_token();
                }
            }
            Ok(())
        };
        let mut seq = model.sequence(count)?;
        let warmup = match (is_prompt, text.is_some()) {
            (true, true) => count.min(fast::TILE),
            (true, false) => count,
            (false, _) => 1,
        };
        eval(&mut seq, warmup)?;
        drop(seq);
        let mut rates = Vec::with_capacity(args.repetitions);
        let mut faults = 0;
        let mut bytes = 0;

        let les_before = model.expert_stats();
        for repetition in 1..=args.repetitions {
            let mut seq = model.sequence(count)?;
            let before = Counters::read()?;
            let start = Instant::now();
            eval(&mut seq, count)?;
            let rate = count as f64 / start.elapsed().as_secs_f64();
            let after = Counters::read()?;
            let major = after.major - before.major;
            let read_bytes = after.read_bytes - before.read_bytes;
            rates.push(rate);
            faults += major;
            bytes += read_bytes;
            let test = if is_prompt { "pp" } else { "tg" };
            eprintln!(
                "{test}{count} repetition {repetition}: {rate:.2} tok/s, {major} major faults, {read_bytes} bytes read"
            );
        }
        let mean = rates.iter().sum::<f64>() / rates.len() as f64;
        let sd = (rates.iter().map(|x| (x - mean).powi(2)).sum::<f64>()
            / rates.len().saturating_sub(1).max(1) as f64)
            .sqrt();
        let tokens = count as f64 * rates.len() as f64;
        let test = if is_prompt { "pp" } else { "tg" };
        let (hit_rate, wait) = match (les_before, model.expert_stats()) {
            (Some(a), Some(b)) => {
                let (hits, misses) = (b.hits - a.hits, b.misses - a.misses);
                (
                    format!("{:.1}%", 100. * hits as f64 / (hits + misses).max(1) as f64),
                    format!("{:.2}", (b.stall - a.stall).as_secs_f64() * 1e3 / tokens),
                )
            }
            _ => ("n/a".into(), "n/a".into()),
        };
        println!(
            "| {test}{count} | {mean:.2} ± {sd:.2} | {:.2} | {:.2} | {hit_rate} | {wait} |",
            faults as f64 / tokens,
            bytes as f64 / tokens / 1e6
        );
        eprintln!(
            "{test}{count}: rates {rates:.2?}, {faults} major faults, {bytes} bytes read over {tokens:.0} tokens"
        );
    }
    Ok(())
}

fn load_workload(args: &Args, gguf: &Gguf) -> Result<Option<Vec<u32>>> {
    if args.workload.is_none() {
        ensure!(
            args.spec.spec == Mode::Off,
            "bench with speculation requires --workload for comparable generated tokens"
        );
        return Ok(None);
    }
    ensure!(args.generate > 0, "a generation workload requires -n > 0");
    let tokenizer = Tokenizer::from_gguf(gguf)?;
    let prompt = fs::read_to_string(args.workload.as_ref().unwrap())?;
    let ids = if args.workload_chat {
        let body = serde_json::from_str(&prompt)?;
        let chat = openai::chat_request(&body, &Params::greedy(), args.generate)
            .map_err(|err| anyhow::anyhow!(err.message))?;
        ensure!(
            chat.images.is_empty(),
            "benchmark chat workloads must be text only"
        );
        chat.encode_prompt(&tokenizer)
            .map_err(|err| anyhow::anyhow!(err.message))?
    } else {
        tokenizer.encode(&prompt)?
    };
    ensure!(!ids.is_empty(), "the workload encodes to zero tokens");
    Ok(Some(ids))
}

fn benchmark_workload(
    model: &fast::Model<'_>,
    args: &Args,
    capacity: usize,
    prompt: &[u32],
    drafts: &spec::DraftSession,
) -> Result<()> {
    let mut engine = FastEngine::new(model);
    if args.workload_chat {
        engine = engine.with_canonical_prefill();
    }
    let mut stats = Stats::default();
    let mut rates = Vec::with_capacity(args.repetitions);
    let mut expected = None;
    println!("Threads: {} (CPUs {:?})", args.threads, model.worker_cpus());
    for repetition in 1..=args.repetitions {
        engine.reset(capacity)?;
        let mut history = prompt.to_vec();
        let prefill = Instant::now();
        let mut logits = engine.feed(prompt)?.to_vec();
        let prefill_seconds = prefill.elapsed().as_secs_f64();
        let mut sampler = Sampler::new(Params::greedy());
        let mut speculator = Speculator::new(&args.spec, drafts);
        let mut ids = Vec::with_capacity(args.generate);
        let les_before = model.expert_stats();
        let decode = Instant::now();
        while ids.len() < args.generate {
            let remaining = args.generate - ids.len();
            speculator.step(
                Decode {
                    engine: &mut engine,
                    sampler: &mut sampler,
                    history: &mut history,
                    logits: &mut logits,
                    cancel: None,
                },
                remaining,
                fast::TILE,
                |id, _| {
                    ids.push(id);
                    Ok(None)
                },
                |_| Ok(()),
            )?;
        }
        let seconds = decode.elapsed().as_secs_f64();
        let rate = args.generate as f64 / seconds;
        println!(
            "workload pp{} tg{} repetition {repetition}: {rate:.3} tok/s, {seconds:.3} s decode, {prefill_seconds:.3} s prefill",
            prompt.len(),
            args.generate
        );
        println!("Spec {:?}: {}", args.spec.spec, speculator.stats());
        let verify = engine.verify_stats();
        println!(
            "Verification: {} tiles, {} visits, mean expert union {:.2}, max {}",
            verify.tiles,
            verify.visits,
            verify.experts as f64 / verify.visits.max(1) as f64,
            verify.max_experts,
        );
        if let (Some(before), Some(after)) = (les_before, model.expert_stats()) {
            println!(
                "Decode LES: {} bytes, {} demand bytes, {} prefetch bytes, {:.3} s stall",
                after.bytes_read - before.bytes_read,
                after.demand_bytes - before.demand_bytes,
                after.spec_bytes - before.spec_bytes,
                (after.stall - before.stall).as_secs_f64(),
            );
        }
        if let Some(previous) = &expected {
            ensure!(*previous == ids, "greedy IDs differ between repetitions");
        } else {
            expected = Some(ids);
        }
        stats.merge(speculator.stats());
        rates.push(rate);
    }
    let mean = rates.iter().sum::<f64>() / rates.len() as f64;
    println!("Decode mean: {mean:.3} tok/s. Spec totals: {stats}");
    if let Some(path) = &args.generation_ids {
        super::write_ids(path, &expected.unwrap())?;
    }
    Ok(())
}

struct Counters {
    major: u64,
    read_bytes: u64,
}

impl Counters {
    fn read() -> Result<Self> {
        let stat = fs::read_to_string("/proc/self/stat")?;
        let io = fs::read_to_string("/proc/self/io")?;
        let major = stat
            .rsplit_once(')')
            .context("missing process name in /proc/self/stat")?
            .1
            .split_whitespace()
            .nth(9)
            .context("missing majflt in /proc/self/stat")?
            .parse()?;
        let read_bytes = io
            .lines()
            .find_map(|line| line.strip_prefix("read_bytes: "))
            .context("missing read_bytes in /proc/self/io")?
            .parse()?;
        Ok(Self { major, read_bytes })
    }
}
