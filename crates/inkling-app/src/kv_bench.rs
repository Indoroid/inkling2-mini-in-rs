//! One process per long-context matrix cell, with real or replayed state.
use anyhow::{Context, Result, ensure};
use inkling_app::{
    cli::{CacheArgs, ExpertArgs, prefix_fingerprint, stream_experts},
    sampler::{Params, Sampler},
    tokenizer::Tokenizer,
};
use inkling_engine::fast::{self, Sequence};
use inkling_gguf::Gguf;
use inkling_les::Layout;
use serde_json::json;
use std::{
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::Instant,
};

const MIB: f64 = (1 << 20) as f64;
const GIB: f64 = (1u64 << 30) as f64;
const ROWS: usize = 4096;
const SLOTS: usize = 8;

#[derive(clap::Args)]
pub struct Args {
    #[arg(short, long, env = "INKLING_MODEL")]
    model: PathBuf,
    #[arg(short = 't', long, default_value_t = 8)]
    threads: usize,
    #[arg(short = 'c', long)]
    context: usize,
    #[arg(short = 'n', long, default_value_t = 32)]
    decode: usize,
    /// Real UTF-8 input used for prefill or to make the three replay seeds.
    #[arg(long)]
    text: PathBuf,
    /// Scratch SSD directory for benchmark snapshots.
    #[arg(long)]
    data: PathBuf,
    /// Reuse already-prepared exact histories across fresh benchmark processes.
    #[arg(long)]
    prepared_dir: Option<PathBuf>,
    /// Fill global history from three real seed prefixes.
    #[arg(long)]
    replay: bool,
    #[command(flatten)]
    cache: CacheArgs,
    #[command(flatten)]
    experts: ExpertArgs,
}

pub fn run(args: Args) -> Result<()> {
    ensure!(
        args.context > 1 && args.decode > 0,
        "context must exceed one row and decode must be positive"
    );
    // SAFETY: the benchmark treats the supplied GGUF as immutable.
    let gguf = unsafe { Gguf::open(&args.model)? };
    ensure!(
        gguf.get("les.moe.version").is_some(),
        "this benchmark requires the packed LES model"
    );
    let [k, v] = args.cache.types(fast::CacheType::F16);
    let mut model = fast::Model::bind_with_cache(&gguf, args.threads, k, v)?;
    args.cache.configure(&mut model)?;
    let start_rows = args
        .context
        .min(model.context().saturating_sub(args.decode));
    ensure!(
        args.context <= model.context() && start_rows > 1,
        "invalid context for model and decode length"
    );
    let capacity = start_rows + args.decode;
    let budget = args.experts.expert_cache_gib.as_deref().unwrap_or("4");
    let expert_gib: f64 = budget
        .parse()
        .context("kv-bench needs a numeric expert cache budget")?;
    ensure!(
        expert_gib.is_finite() && expert_gib > 0.0,
        "expert cache budget must be positive"
    );
    let tier = if args.cache.kv_sparse {
        "T2"
    } else if args.cache.kv_stream_dir.is_some() {
        "T1"
    } else {
        "T0"
    };
    let mode = if args.replay { "replay" } else { "real" };
    let mut result = json!({
        "context": args.context, "initial_rows": start_rows, "tier": tier, "mode": mode,
        "key_codec": k.name(), "value_codec": v.name(), "expert_gib": expert_gib,
    });
    let check = model
        .check_capacity(capacity)
        .and_then(|()| check_memory(&gguf, model.kv_bytes(capacity), expert_gib));
    if let Err(reason) = check {
        result["status"] = json!("skipped");
        result["reason"] = json!(reason.to_string());
        println!("{result}");
        return Ok(());
    }
    let swap_base = Counters::read()?.swap_out;
    let expert = ExpertArgs {
        expert_cache_gib: Some(expert_gib.to_string()),
        prefetch: args.experts.prefetch,
    };
    let kv_bytes = model.kv_bytes(capacity);
    stream_experts(&mut model, &gguf, &expert, kv_bytes)?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let prompt = tokenizer.encode(&fs::read_to_string(args.text)?)?;
    let need = if args.replay {
        3 * ROWS + 1
    } else {
        start_rows
    };
    ensure!(
        prompt.len() >= need,
        "need {need} text tokens, got {}",
        prompt.len()
    );

    let scratch = Scratch::new(&args.data)?;
    let reusable = args
        .prepared_dir
        .as_ref()
        .map(|root| -> Result<PathBuf> {
            let input: Vec<_> = prompt[..need]
                .iter()
                .flat_map(|id| id.to_le_bytes())
                .collect();
            let fingerprint = prefix_fingerprint(&gguf, inkling_state::fnv1a(&input))?;
            let dir = root.join(format!(
                "v2-{fingerprint:016x}-{}-{}-{mode}-{need}",
                k.name(),
                v.name()
            ));
            fs::create_dir_all(&dir)?;
            Ok(dir)
        })
        .transpose()?;
    let prepared_files = PreparedFiles {
        scratch: &scratch,
        reusable: reusable.as_deref(),
    };
    let width = k.row_bytes() + v.row_bytes();
    let mut prepared = if args.replay {
        ensure!(start_rows > ROWS, "replay needs at least one full seed");
        Prepared::Replay(capture_seeds(&model, &prompt, width, &prepared_files)?)
    } else {
        let file = prepared_files.get("snapshot", |writer| {
            eprintln!("preparing exact history with {} rows", start_rows - 1);
            let mut seq = model.sequence(capacity)?;
            let start = Instant::now();
            seq.prefill_canonical(&[fast::Input::Tokens(&prompt[..start_rows - 1])])?;
            result["prefill_tok_s"] =
                json!((start_rows - 1) as f64 / start.elapsed().as_secs_f64());
            seq.save(writer)
        })?;
        Prepared::Snapshot(file)
    };
    let restore_start = Instant::now();
    let restore_before = Counters::read()?;
    let kv_restore_start = model.expert_stats().context("LES counters missing")?;
    let mut seq = model.sequence(capacity)?;
    let last = match &mut prepared {
        Prepared::Snapshot(file) => {
            file.rewind()?;
            seq.load(&mut BufReader::with_capacity(1 << 20, file))?;
            prompt[start_rows - 1]
        }
        Prepared::Replay(seeds) => replay(&mut seq, seeds, start_rows - 1, width)?,
    };
    ensure!(
        seq.position() == start_rows - 1,
        "restored position mismatch"
    );
    let mut greedy = Sampler::new(Params::greedy());
    let mut token = greedy.sample(seq.prefill_canonical(&[fast::Input::Tokens(&[last])])?, &[])?;
    let ttft = restore_start.elapsed().as_secs_f64();
    let before = Counters::read()?;
    let kv_before = seq.kv_io_stats().unwrap_or_default();
    let experts_before = model.expert_stats().unwrap();
    let mut latency = Vec::with_capacity(args.decode);
    for _ in 0..args.decode {
        let start = Instant::now();
        token = greedy.sample(seq.step(token)?, &[])?;
        latency.push(start.elapsed().as_secs_f64());
    }
    let after = Counters::read()?;
    let kv_after = seq.kv_io_stats().unwrap_or_default();
    let experts_after = model.expert_stats().unwrap();
    let decode_count = args.decode as f64;
    let mib_per_token = |end: u64, start: u64| (end - start) as f64 / MIB / decode_count;
    let swap_out = after.swap_out - swap_base;
    result["status"] = json!(if swap_out == 0 && after.swap_kib == 0 {
        "ok"
    } else {
        "swap"
    });
    result["ttft_s"] = json!(ttft);
    result["restore_read_mib"] =
        json!((before.read_bytes - restore_before.read_bytes) as f64 / MIB);
    result["restore_kv_write_mib"] = json!(kv_before.write_bytes as f64 / MIB);
    result["restore_expert_read_mib"] =
        json!((experts_before.bytes_read - kv_restore_start.bytes_read) as f64 / MIB);
    result["decode_mean_tok_s"] = json!(decode_count / latency.iter().sum::<f64>());
    let mut rates: Vec<_> = latency.iter().map(|x| 1. / x).collect();
    rates.sort_unstable_by(f64::total_cmp);
    latency.sort_unstable_by(f64::total_cmp);
    result["decode_p50_tok_s"] = json!(percentile(&rates, 50));
    result["decode_p95_tok_s"] = json!(percentile(&rates, 95));
    result["decode_p95_ms"] = json!(percentile(&latency, 95) * 1000.);
    result["rss_high_water_mib"] = json!(after.peak_kib as f64 / 1024.);
    result["vm_swap_kib"] = json!(after.swap_kib);
    result["host_swap_out_pages"] = json!(swap_out);
    result["disk_read_mib_per_token"] = json!(mib_per_token(after.read_bytes, before.read_bytes));
    result["disk_write_mib_per_token"] =
        json!(mib_per_token(after.write_bytes, before.write_bytes));
    result["kv_read_mib_per_token"] =
        json!(mib_per_token(kv_after.read_bytes, kv_before.read_bytes));
    result["kv_write_mib_per_token"] =
        json!(mib_per_token(kv_after.write_bytes, kv_before.write_bytes));
    result["expert_demand_mib_per_token"] = json!(mib_per_token(
        experts_after.demand_bytes,
        experts_before.demand_bytes
    ));
    result["expert_spec_mib_per_token"] = json!(mib_per_token(
        experts_after.spec_bytes,
        experts_before.spec_bytes
    ));
    result["expert_warm_mib_per_token"] = json!(mib_per_token(
        experts_after.warm_bytes,
        experts_before.warm_bytes
    ));
    result["kv_wait_ms_per_token"] =
        json!((kv_after.wait - kv_before.wait).as_secs_f64() * 1000. / decode_count);
    result["kv_stalls_per_token"] =
        json!((kv_after.stalls - kv_before.stalls) as f64 / decode_count);
    result["expert_wait_ms_per_token"] =
        json!((experts_after.stall - experts_before.stall).as_secs_f64() * 1000. / decode_count);
    if let Some(sparse) = seq.sparse_stats() {
        result["sparse_selected_groups"] = json!(sparse.selected_groups);
        result["sparse_full_groups"] = json!(sparse.full_groups);
        result["sparse_reuse_hits"] = json!(sparse.reuse_hits);
        result["sparse_read_misses"] = json!(sparse.missed_groups);
        result["sparse_recall_hits"] = json!(sparse.recall_hits);
        result["sparse_recall_total"] = json!(sparse.recall_total);
    }
    println!("{result}");
    ensure!(swap_out == 0 && after.swap_kib == 0, "benchmark swapped");
    Ok(())
}

fn check_memory(gguf: &Gguf, kv_bytes: usize, expert_gib: f64) -> Result<()> {
    let layout = Layout::from_gguf(gguf)?;
    let experts: usize = layout
        .layers
        .iter()
        .map(|layer| layer.n_expert * layer.stride)
        .sum();
    let trunk = (gguf.file().metadata()?.len() as usize).saturating_sub(experts);
    let available =
        field(&fs::read_to_string("/proc/meminfo")?, "MemAvailable:")? as f64 / 1024. / 1024.;
    let needed = (trunk + kv_bytes) as f64 / GIB + expert_gib + 2.5;
    ensure!(
        needed <= available,
        "need {needed:.2} GiB with reserve, MemAvailable {available:.2} GiB"
    );
    Ok(())
}

enum Prepared {
    Snapshot(File),
    Replay(Vec<Seed>),
}

struct Seed {
    file: File,
    last: u32,
}

fn capture_seeds(
    model: &fast::Model<'_>,
    tokens: &[u32],
    row_bytes: usize,
    files: &PreparedFiles<'_>,
) -> Result<Vec<Seed>> {
    let mut out = Vec::with_capacity(3);
    for i in 0..3 {
        let start = i * ROWS;
        let file = files.get(&format!("seed-{i}"), |writer| {
            eprintln!("preparing real replay seed {} of 3", i + 1);
            let mut sequence = model.sequence(ROWS)?;
            sequence.prefill_canonical(&[fast::Input::Tokens(&tokens[start..start + ROWS])])?;
            for slot in 0..SLOTS {
                sequence.save_extent(slot, 0, ROWS, writer)?;
            }
            sequence.save_hybrid(ROWS, writer)
        })?;
        ensure!(
            file.metadata()?.len() > (SLOTS * ROWS * row_bytes) as u64,
            "missing replay hybrid data"
        );
        out.push(Seed {
            file,
            last: tokens[start + ROWS],
        });
    }
    Ok(out)
}

/// Put the short fragment first so the last whole seed supplies the cloned SWA window.
fn replay_segments(context: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    let short = context % ROWS;
    let first = (short > 0).then_some((0, ROWS - short, short));
    first
        .into_iter()
        .chain((0..context / ROWS).map(move |i| (short + i * ROWS, 0, ROWS)))
}

fn replay(
    seq: &mut Sequence<'_, '_>,
    seeds: &mut [Seed],
    context: usize,
    row_bytes: usize,
) -> Result<u32> {
    let mut last = 0;
    for (i, (logical, source, rows)) in replay_segments(context).enumerate() {
        last = i % seeds.len();
        let file = &mut seeds[last].file;
        for slot in 0..SLOTS {
            let offset = (slot * ROWS + source) * row_bytes;
            file.seek(SeekFrom::Start(offset as u64))?;
            seq.load_extent(slot, logical, rows, file)?;
        }
    }
    let seed = &mut seeds[last];
    seed.file
        .seek(SeekFrom::Start((SLOTS * ROWS * row_bytes) as u64))?;
    seq.load_replayed_hybrid(context, &mut BufReader::new(&mut seed.file))?;
    Ok(seed.last)
}

struct PreparedFiles<'a> {
    scratch: &'a Scratch,
    reusable: Option<&'a Path>,
}

impl PreparedFiles<'_> {
    fn get(&self, name: &str, write: impl FnOnce(&mut dyn Write) -> Result<()>) -> Result<File> {
        let build = |mut file: File| -> Result<File> {
            let mut writer = BufWriter::with_capacity(1 << 20, &mut file);
            write(&mut writer)?;
            writer.flush()?;
            drop(writer);
            file.sync_data()?;
            Ok(file)
        };
        let Some(dir) = self.reusable else {
            return build(self.scratch.file(name)?);
        };
        let path = dir.join(name);
        let mut identity = dir
            .file_name()
            .context("prepared directory has no name")?
            .as_encoded_bytes()
            .to_vec();
        identity.push(0);
        identity.extend_from_slice(name.as_bytes());
        let identity = inkling_state::fnv1a(&identity);
        match File::open(&path) {
            Ok(mut file) => {
                if valid_prepared(&mut file, identity)? {
                    eprintln!("using prepared {name}");
                    return Ok(file);
                }
                eprintln!("rebuilding invalid prepared {name}");
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let pending = dir.join(format!("{name}.building-{}-{nonce}", std::process::id()));
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&pending)?;
        let result = build(file).and_then(|mut file| {
            let len = file.stream_position()?;
            let checksum = prepared_checksum(&mut file, len)?;
            file.write_all(b"INKPREP2")?;
            file.write_all(&identity.to_le_bytes())?;
            file.write_all(&len.to_le_bytes())?;
            file.write_all(&checksum.to_le_bytes())?;
            file.sync_all()?;
            fs::rename(&pending, &path)?;
            File::open(dir)?.sync_all()?;
            file.rewind()?;
            Ok(file)
        });
        if result.is_err() {
            let _ = fs::remove_file(&pending);
        }
        result
    }
}

fn prepared_checksum(file: &mut File, size: u64) -> std::io::Result<u64> {
    file.rewind()?;
    let mut remaining = size;
    let mut buf = [0; 64 << 10];
    let mut hash = 0xcbf2_9ce4_8422_2325;
    while remaining > 0 {
        let len = remaining.min(buf.len() as u64) as usize;
        file.read_exact(&mut buf[..len])?;
        hash = inkling_state::hash_bytes(hash, &buf[..len]);
        remaining -= len as u64;
    }
    Ok(hash)
}

fn valid_prepared(file: &mut File, identity: u64) -> std::io::Result<bool> {
    let Some(len) = file.metadata()?.len().checked_sub(32) else {
        return Ok(false);
    };
    file.seek(SeekFrom::Start(len))?;
    let mut footer = [0; 32];
    let checked = (|| -> std::io::Result<bool> {
        file.read_exact(&mut footer)?;
        let [magic, stamp, size, checksum] = footer.as_chunks::<8>().0 else {
            unreachable!()
        };
        if magic != b"INKPREP2"
            || u64::from_le_bytes(*stamp) != identity
            || u64::from_le_bytes(*size) != len
            || len == 0
        {
            return Ok(false);
        }
        let valid = prepared_checksum(file, len)? == u64::from_le_bytes(*checksum);
        file.rewind()?;
        Ok(valid)
    })();
    match checked {
        Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => Ok(false),
        other => other,
    }
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(parent: &Path) -> Result<Self> {
        fs::create_dir_all(parent)?;
        let path = parent.join(format!("matrix-{}", std::process::id()));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }

    fn file(&self, name: &str) -> Result<File> {
        let path = self.0.join(name);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        fs::remove_file(path)?;
        Ok(file)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir(&self.0);
    }
}

fn field(text: &str, key: &str) -> Result<u64> {
    Ok(text
        .lines()
        .find_map(|line| line.strip_prefix(key))
        .and_then(|line| line.split_whitespace().next())
        .with_context(|| format!("missing {key} counter"))?
        .parse()?)
}

struct Counters {
    peak_kib: u64,
    swap_kib: u64,
    swap_out: u64,
    read_bytes: u64,
    write_bytes: u64,
}

impl Counters {
    fn read() -> Result<Self> {
        let status = fs::read_to_string("/proc/self/status")?;
        let vm = fs::read_to_string("/proc/vmstat")?;
        let io = fs::read_to_string("/proc/self/io")?;
        Ok(Self {
            peak_kib: field(&status, "VmHWM:")?,
            swap_kib: field(&status, "VmSwap:")?,
            swap_out: field(&vm, "pswpout ")?,
            read_bytes: field(&io, "read_bytes:")?,
            write_bytes: field(&io, "write_bytes:")?,
        })
    }
}

fn percentile(sorted: &[f64], percent: usize) -> f64 {
    sorted[(sorted.len() * percent).div_ceil(100) - 1]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepared_history_is_published_once_and_reusable() -> Result<()> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/kv-tests");
        let scratch = Scratch::new(&root)?;
        let path = scratch.0.join("ready");
        fs::create_dir(&path)?;
        let prepared = PreparedFiles {
            scratch: &scratch,
            reusable: Some(&path),
        };
        let failed = prepared.get("history", |out| {
            out.write_all(b"partial")?;
            anyhow::bail!("interrupted prep")
        });
        assert!(failed.is_err());
        assert!(fs::read_dir(&path)?.next().is_none());
        prepared.get("history", |out| Ok(out.write_all(b"complete")?))?;
        let mut file = prepared.get("history", |_| anyhow::bail!("unexpected rebuild"))?;
        let mut bytes = [0; 8];
        file.read_exact(&mut bytes)?;
        assert_eq!(&bytes, b"complete");
        let output = path.join("history");
        let mut patch = OpenOptions::new().write(true).open(&output)?;
        patch.write_all(b"broken__")?;
        prepared
            .get("history", |out| Ok(out.write_all(b"repaired")?))?
            .read_exact(&mut bytes)?;
        assert_eq!(&bytes, b"repaired");
        // Truncate the currently published inode so its footer can no longer be read.
        OpenOptions::new().write(true).open(&output)?.set_len(2)?;
        prepared
            .get("history", |out| Ok(out.write_all(b"complete")?))?
            .read_exact(&mut bytes)?;
        assert_eq!(&bytes, b"complete");
        fs::copy(&output, path.join("other"))?;
        prepared.get("other", |out| Ok(out.write_all(b"new")?))?;
        assert_eq!(fs::metadata(path.join("other"))?.len(), 3 + 32);
        fs::remove_file(path.join("other"))?;
        fs::remove_file(output)?;
        fs::remove_dir(path)?;
        Ok(())
    }

    #[test]
    fn replay_has_contiguous_distinct_logical_extents_and_ends_on_a_full_seed() {
        let target = 1_048_543;
        let mut end = 0;
        for (logical, source, rows) in replay_segments(target) {
            assert_eq!(logical, end);
            assert_eq!(source + rows, ROWS);
            if logical > 0 {
                assert_eq!(rows, ROWS);
            }
            end += rows;
        }
        assert_eq!(end, target);
        assert_eq!(percentile(&[1., 2., 3., 4.], 50), 2.);
        assert_eq!(percentile(&[1., 2., 3., 4.], 95), 4.);
    }
}
