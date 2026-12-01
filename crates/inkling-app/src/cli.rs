//! Arguments and model loading shared by `chat` and `serve`.
use crate::{
    engine::{Engine, FastEngine, LockedEngine, ReferenceEngine, Session, TicketLock},
    parser::end_ids,
    sampler::Params,
    tokenizer::Tokenizer,
};
use anyhow::{Context, Result, ensure};
use inkling_engine::{fast, fast::CacheType, reference};
use inkling_gguf::Gguf;
use inkling_les::{Cache, CacheConfig, Key, Layout, Priority, Status};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(clap::Args)]
pub struct ModelArgs {
    #[arg(short, long, env = "INKLING_MODEL", default_value_os_t = default_model())]
    pub model: PathBuf,
    #[arg(short = 't', long, default_value_t = 8)]
    pub threads: usize,
    /// Maximum text tokens and image rows per conversation, including generation.
    #[arg(long, default_value_t = 8192)]
    pub ctx: usize,
    /// Use the scalar oracle instead of the fast path.
    #[arg(long)]
    pub reference: bool,
    #[command(flatten)]
    pub cache: CacheArgs,
    #[command(flatten)]
    pub experts: ExpertArgs,
    #[command(flatten)]
    pub spec: crate::spec::Args,
    /// SSD directory for reusable KV blocks and engine checkpoints.
    #[arg(long)]
    pub state_dir: Option<PathBuf>,
    /// Disk budget for --state-dir; least recently used snapshots go first.
    #[arg(long, default_value_t = 8.)]
    pub state_gib: f64,
    /// Expire unused prefix data after this many hours. Zero disables expiration.
    #[arg(long, default_value_t = 168)]
    pub state_ttl_hours: u64,
    /// Feed every prompt from scratch (no prefix, checkpoint or snapshot reuse).
    #[arg(long, hide = true)]
    pub no_reuse: bool,
}

#[derive(clap::Args)]
pub struct CacheArgs {
    /// Key cache format, defaults to f16 (f32, f16, bf16, f8_e4m3, f8_e5m2, q8_0, q5_0, q5_1, q4_0, q4_1, iq4_nl, int4).
    #[arg(long)]
    pub cache_type_k: Option<CacheType>,
    /// Value cache format, defaults to f16. Accepts the same formats as --cache-type-k.
    #[arg(long)]
    pub cache_type_v: Option<CacheType>,
    /// Stream exact global KV extents from this disk directory.
    #[arg(long, value_name = "PATH")]
    pub kv_stream_dir: Option<PathBuf>,
    /// Global KV rows to pin per slot when streaming, rounded down to 256 rows.
    #[arg(long, default_value_t = 2048, requires = "kv_stream_dir")]
    pub kv_resident_rows: usize,
    /// Process this many prompt tokens per layer visit, in multiples of 64 up to 8192.
    #[arg(long)]
    pub prefill_chunk: Option<usize>,
    /// Use Quest to select old global KV groups during decode.
    #[arg(long, requires = "kv_stream_dir")]
    pub kv_sparse: bool,
    /// Optional old-group I/O budget in MiB per global visit.
    #[arg(long, requires = "kv_sparse", default_value_t = 4)]
    pub kv_sparse_mib: usize,
    /// Shared cache for recently recalled KV groups, in MiB.
    #[arg(long, requires = "kv_sparse", default_value_t = 128)]
    pub kv_reuse_mib: usize,
    /// Scan exact KV as well to count top-group recall.
    #[arg(long, requires = "kv_sparse", hide = true)]
    pub kv_sparse_audit: bool,
}

impl Default for CacheArgs {
    fn default() -> Self {
        Self {
            cache_type_k: None,
            cache_type_v: None,
            kv_stream_dir: None,
            kv_resident_rows: 2048,
            prefill_chunk: None,
            kv_sparse: false,
            kv_sparse_mib: 4,
            kv_reuse_mib: 128,
            kv_sparse_audit: false,
        }
    }
}

impl CacheArgs {
    pub fn configure(&self, model: &mut fast::Model<'_>) -> Result<()> {
        if let Some(directory) = &self.kv_stream_dir {
            model.stream_kv(fast::StreamConfig {
                directory: directory.clone(),
                resident_rows: self.kv_resident_rows,
            });
        }
        if self.kv_sparse {
            let mib = |n: usize| n.checked_mul(1 << 20).context("KV MiB budget is too large");
            model.enable_sparse(fast::SparseConfig {
                bytes_per_visit: mib(self.kv_sparse_mib)?,
                reuse_bytes: mib(self.kv_reuse_mib)?,
                audit_recall: self.kv_sparse_audit,
            })?;
        }
        if let Some(rows) = self.prefill_chunk {
            model.set_prefill_chunk(rows)?;
        }
        Ok(())
    }

    pub fn check_reference(&self) -> Result<()> {
        ensure!(
            self.kv_stream_dir.is_none(),
            "--kv-stream-dir needs the fast engine"
        );
        ensure!(
            self.prefill_chunk.is_none(),
            "--prefill-chunk needs the fast engine"
        );
        Ok(())
    }

    pub fn types(&self, default: CacheType) -> [CacheType; 2] {
        [
            self.cache_type_k.unwrap_or(default),
            self.cache_type_v.unwrap_or(default),
        ]
    }
}

/// Overrides for the GGUF's `general.sampling.*` defaults.
#[derive(clap::Args)]
pub struct SamplingArgs {
    #[arg(long)]
    pub temp: Option<f32>,
    #[arg(long)]
    pub top_k: Option<usize>,
    #[arg(long)]
    pub top_p: Option<f32>,
    #[arg(long)]
    pub min_p: Option<f32>,
    #[arg(long)]
    pub repeat_penalty: Option<f32>,
    #[arg(long)]
    pub presence_penalty: Option<f32>,
    #[arg(long)]
    pub frequency_penalty: Option<f32>,
    #[arg(long)]
    pub seed: Option<u64>,
}

impl SamplingArgs {
    pub fn apply(&self, mut p: Params) -> Params {
        p.temperature = self.temp.unwrap_or(p.temperature);
        p.top_k = self.top_k.unwrap_or(p.top_k);
        p.top_p = self.top_p.unwrap_or(p.top_p);
        p.min_p = self.min_p.unwrap_or(p.min_p);
        p.repeat_penalty = self.repeat_penalty.unwrap_or(p.repeat_penalty);
        p.presence_penalty = self.presence_penalty.unwrap_or(p.presence_penalty);
        p.frequency_penalty = self.frequency_penalty.unwrap_or(p.frequency_penalty);
        p.seed = self.seed.or(p.seed);
        p
    }
}

/// Expert streaming (LES) options.
#[derive(clap::Args, Clone, Default)]
pub struct ExpertArgs {
    /// Expert cache in GiB, or `auto`: MemAvailable minus the trunk, the KV cache and a 2.5 GiB reserve.
    /// Defaults to `auto` for an LES-packed model; an unpacked model reads experts through mmap
    /// unless this is given.
    #[arg(long, value_name = "GIB|auto")]
    pub expert_cache_gib: Option<String>,
    /// Read the next visit's predicted experts during decode (at most 2 reads per visit).
    #[arg(long)]
    pub prefetch: bool,
}

const GIB: f64 = (1u64 << 30) as f64;
/// Left free by `auto`. With 1.5 GiB the kernel still swapped out ~470 MB of other processes while an
/// 8.1 GiB cache filled (swappiness 10, page cache full of the model); 2.5 GiB measured no swap-out.
const RESERVE: usize = 5 << 29;

/// Streams experts through an LES cache when the model is packed or a budget is given, and prints
/// the admission line. `kv` is the KV cache bytes the caller will allocate.
pub fn stream_experts(
    model: &mut fast::Model<'_>,
    gguf: &Gguf,
    args: &ExpertArgs,
    kv: usize,
) -> Result<()> {
    let packed = gguf.get("les.moe.version").is_some();
    if !packed && args.expert_cache_gib.is_none() {
        ensure!(
            !args.prefetch,
            "--prefetch needs the expert cache (--expert-cache-gib)"
        );
        return Ok(());
    }
    let layout = Layout::from_gguf(gguf)?;
    let experts: usize = layout
        .layers
        .iter()
        .map(|l| l.n_expert * if packed { l.stride } else { l.payload() })
        .sum();
    let trunk = (gguf.file().metadata()?.len() as usize).saturating_sub(experts);
    let available = mem_available()?;
    let budget = match args.expert_cache_gib.as_deref() {
        None | Some("auto") => available
            .saturating_sub(trunk.saturating_add(kv).saturating_add(RESERVE))
            .min(experts),
        Some(gib) => {
            let gib: f64 = gib
                .parse()
                .context("--expert-cache-gib takes a number or `auto`")?;
            ensure!(
                gib.is_finite() && gib > 0.,
                "--expert-cache-gib must be positive"
            );
            (gib * GIB) as usize
        }
    };
    ensure!(
        budget >= 1 << 30,
        "expert cache would be {:.2} GiB (MemAvailable {:.2} GiB, trunk {:.2} GiB, KV {:.2} GiB, 2.5 GiB \
         reserve); at least 1 GiB is needed: free memory or lower --ctx",
        budget as f64 / GIB,
        available as f64 / GIB,
        trunk as f64 / GIB,
        kv as f64 / GIB
    );
    for t in gguf.tensors() {
        if !t.name.ends_with("_exps.weight") && !t.name.ends_with("moe_exps_packed.weight") {
            gguf.will_need(t)?;
        }
    }
    let cfg = CacheConfig::split(&layout, budget);
    let layout = Arc::new(layout);
    let cache = Cache::from_file(gguf.file().try_clone()?, layout.clone(), &cfg)?;
    let warm = warm_fill(gguf, &layout, &cache)?;
    let backend = cache.backend();
    eprintln!(
        "expert cache: {:.2} GiB, slots {:?}{} (MemAvailable {:.2} GiB, trunk {:.2} GiB, KV {:.2} GiB); \
         {}{}, prefetch {}, warm fill {warm} experts",
        cfg.class_bytes.iter().sum::<usize>() as f64 / GIB,
        cache.slots_per_class(),
        if budget < 2 << 30 {
            " (below 2 GiB: expect slow decode)"
        } else {
            ""
        },
        available as f64 / GIB,
        trunk as f64 / GIB,
        kv as f64 / GIB,
        if backend.ring {
            "io_uring"
        } else {
            "pread workers"
        },
        match backend.direct_align {
            Some(_) if packed => ", O_DIRECT",
            _ => ", buffered",
        },
        if args.prefetch { "on" } else { "off" },
    );
    model.stream_experts(cache, &layout, args.prefetch)
}

/// Queues low-priority reads of the most used experts (`les.hints.expert_usage`) into free slots.
fn warm_fill(gguf: &Gguf, layout: &Layout, cache: &Cache) -> Result<usize> {
    let Some(hints) = gguf.tensor("les.hints.expert_usage") else {
        return Ok(0);
    };
    let counts = hints.f32()?;
    let n = layout.layers[0].n_expert;
    ensure!(
        counts.len() == n * layout.layers.len(),
        "les.hints.expert_usage: bad shape"
    );
    let mut ranked: Vec<usize> = (0..counts.len()).filter(|&i| counts[i] > 0.).collect();
    ranked.sort_by(|&a, &b| counts[b].total_cmp(&counts[a]));
    let mut issued = 0;
    for i in ranked {
        if cache.request(Key::new(i / n, i % n), Priority::Warm)? == Status::InFlight {
            issued += 1;
        }
    }
    Ok(issued)
}

fn mem_available() -> Result<usize> {
    let info = std::fs::read_to_string("/proc/meminfo")?;
    let kib: usize = info
        .lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))
        .context("no MemAvailable in /proc/meminfo")?
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse()?;
    Ok(kib << 10)
}

pub fn default_model() -> PathBuf {
    std::env::home_dir()
        .unwrap_or_default()
        .join("Downloads/Inkling-2-Mini-UD-Q4_K_XL.gguf")
}

/// Opens the model for the life of the process; the engine borrows it.
pub fn open(args: &ModelArgs) -> Result<(&'static Gguf, Tokenizer)> {
    // SAFETY: the process treats the supplied GGUF file as immutable.
    let gguf: &'static Gguf = Box::leak(Box::new(unsafe { Gguf::open(&args.model)? }));
    let tokenizer = Tokenizer::from_gguf(gguf)?;
    Ok((gguf, tokenizer))
}

/// Binds the fast engine, or the scalar oracle with `--reference`.
pub fn session(
    gguf: &'static Gguf,
    tokenizer: &Tokenizer,
    args: &ModelArgs,
    mmproj: Option<&Path>,
) -> Result<Session<'static>> {
    args.spec.check(args.reference)?;
    let drafts = crate::spec::DraftSession::load(&args.spec, || spec_fingerprint(gguf))?;
    let [k, v] = args.cache.types(CacheType::F16);
    let reuse = !args.no_reuse && !args.cache.kv_sparse;
    let engine: Box<dyn Engine> = if args.reference {
        args.cache.check_reference()?;
        let model =
            reference::Model::bind_with_cache(gguf, args.threads, reference::Math::Ggml, k, v)?;
        Box::new(ReferenceEngine::new(Box::leak(Box::new(model))))
    } else {
        let mut model = fast::Model::bind_with_cache(gguf, args.threads, k, v)?;
        args.cache.configure(&mut model)?;
        model.set_speculation_tile(args.spec.max_tile());
        model.check_capacity(args.ctx.min(model.context()))?;
        let mut kv = model.kv_bytes(args.ctx);
        if reuse {
            kv = kv.saturating_add(model.checkpoint_bytes(args.ctx));
        }
        if let Some(path) = mmproj {
            // Projector pages plus encoder workspace at the HTTP patch limit.
            kv = kv
                .saturating_add(std::fs::metadata(path)?.len() as usize)
                .saturating_add(128 << 20);
        }
        stream_experts(&mut model, gguf, &args.experts, kv)?;
        let engine = FastEngine::new(Box::leak(Box::new(model)));
        Box::new(if reuse {
            engine.with_canonical_prefill()
        } else {
            engine
        })
    };
    let mut session = Session::new(engine, args.ctx, end_ids(tokenizer));
    session.spec = args.spec.clone();
    session.drafts = drafts;
    #[cfg(feature = "vision")]
    if let Some(path) = mmproj {
        session.vision = Some(vision(path, args.threads)?);
    }
    session.reuse = reuse;
    if let Some(dir) = &args.state_dir {
        ensure!(!args.reference, "--state-dir needs the fast engine");
        ensure!(
            args.state_gib.is_finite() && args.state_gib >= 0.,
            "--state-gib must be nonnegative"
        );
        let budget = (args.state_gib * GIB) as u64;
        let ttl = std::time::Duration::from_secs(args.state_ttl_hours.saturating_mul(3600));
        if args.cache.kv_sparse {
            eprintln!("state: prefix reuse is disabled with sparse KV");
        }
        if !session.reuse {
            return Ok(session);
        }
        session.prefix_store = Some(inkling_state::PrefixStore::open(
            dir,
            prefix_fingerprint(gguf, fingerprint(gguf))?,
            [k.name(), v.name()],
            "exact-v1",
            k.row_bytes() + v.row_bytes(),
            budget,
            ttl,
        )?);
    }
    Ok(session)
}

pub(crate) fn check_slots(args: &ModelArgs, mmproj: Option<&Path>) -> Result<()> {
    ensure!(
        args.cache.kv_stream_dir.is_some(),
        "-np > 1 requires --kv-stream-dir"
    );
    ensure!(!args.reference, "-np > 1 requires the fast engine");
    // shortcut: vision is single-slot until the projector can be shared across slots.
    ensure!(mmproj.is_none(), "-np > 1 does not support --mmproj yet");
    Ok(())
}

pub fn slots(
    gguf: &'static Gguf,
    tokenizer: &Tokenizer,
    args: &ModelArgs,
    mmproj: Option<&Path>,
    n: usize,
) -> Result<impl Fn(usize) -> Result<Session<'static>> + Send + Sync + 'static> {
    check_slots(args, mmproj)?;
    args.spec.check(args.reference)?;
    let drafts = crate::spec::DraftSession::load(&args.spec, || spec_fingerprint(gguf))?;
    let [k, v] = args.cache.types(CacheType::F16);
    let reuse = !args.no_reuse && !args.cache.kv_sparse;
    let ctx = args.ctx;
    let mut model = fast::Model::bind_with_cache(gguf, args.threads, k, v)?;
    args.cache.configure(&mut model)?;
    model.set_speculation_tile(args.spec.max_tile());
    model.check_capacity(ctx.min(model.context()))?;
    let mut kv = model.kv_bytes(ctx);
    if reuse {
        kv = kv.saturating_add(model.checkpoint_bytes(ctx));
    }
    stream_experts(&mut model, gguf, &args.experts, kv.saturating_mul(n))?;

    let mut state = None;
    if let Some(dir) = &args.state_dir {
        ensure!(
            args.state_gib.is_finite() && args.state_gib >= 0.,
            "--state-gib must be nonnegative"
        );
        if args.cache.kv_sparse {
            eprintln!("state: prefix reuse is disabled with sparse KV");
        }
        if reuse {
            let stamp = prefix_fingerprint(gguf, fingerprint(gguf))?;
            let budget = (args.state_gib * GIB) as u64;
            let ttl = std::time::Duration::from_secs(args.state_ttl_hours.saturating_mul(3600));
            state = Some((dir.clone(), stamp, budget, ttl));
        }
    }

    let model: &'static fast::Model<'static> = Box::leak(Box::new(model));
    let lock = Arc::new(TicketLock::default());
    let end_ids = end_ids(tokenizer);
    let spec = args.spec.clone();
    Ok(move |_| {
        let engine = FastEngine::new(model);
        let engine = if reuse {
            engine.with_canonical_prefill()
        } else {
            engine
        };
        let engine = LockedEngine::new(engine, lock.clone());
        let mut session = Session::new(Box::new(engine), ctx, end_ids.clone());
        session.spec = spec.clone();
        session.drafts = drafts.clone();
        session.reuse = reuse;
        if let Some((dir, stamp, budget, ttl)) = &state {
            session.prefix_store = Some(inkling_state::PrefixStore::open(
                dir,
                *stamp,
                [k.name(), v.name()],
                "exact-v1",
                k.row_bytes() + v.row_bytes(),
                *budget,
                *ttl,
            )?);
        }
        Ok(session)
    })
}

/// Hashes model metadata as part of the model stamp.
fn fingerprint(gguf: &Gguf) -> u64 {
    let meta: String = gguf
        .metadata()
        .iter()
        .filter(|(k, _)| !k.starts_with("les.") && k != "general.alignment")
        .map(|kv| format!("{kv:?}\n"))
        .collect();
    inkling_state::fnv1a(meta.as_bytes())
}

/// Static token caches also require the same model file and tokenizer metadata.
pub fn spec_fingerprint(gguf: &Gguf) -> Result<u64> {
    prefix_fingerprint(gguf, fingerprint(gguf))
}

// Avoid reading all expert tensors at startup while distinguishing changes to an immutable GGUF
// that leave its metadata identical. A replaced/copied file gets a new namespace.
pub fn prefix_fingerprint(gguf: &Gguf, metadata: u64) -> Result<u64> {
    use std::os::unix::fs::MetadataExt;
    let f = gguf.file().metadata()?;
    let stamp = [
        metadata,
        f.dev(),
        f.ino(),
        f.len(),
        f.mtime() as u64,
        f.mtime_nsec() as u64,
        f.ctime() as u64,
        f.ctime_nsec() as u64,
    ];
    let bytes = stamp.map(u64::to_le_bytes);
    Ok(inkling_state::fnv1a(bytes.as_flattened()))
}

/// Binds an Inkling2V projector for the life of the process and returns an
/// image encoder for `Session::vision`.
#[cfg(feature = "vision")]
fn vision(mmproj: &std::path::Path, threads: usize) -> Result<inkling_vision::Encoder<'static>> {
    // SAFETY: the process treats the supplied projector as immutable.
    let projector: &'static Gguf = Box::leak(Box::new(unsafe { Gguf::open(mmproj)? }));
    inkling_vision::Encoder::bind(projector, threads)
}
