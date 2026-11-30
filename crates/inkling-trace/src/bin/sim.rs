//! Evaluate expert predictors and replay cache policies over routing traces; prints Markdown tables.
use anyhow::{Result, ensure};
use clap::Parser;
use inkling_gguf::Gguf;
use inkling_trace::cache::{self, Config, Policy, Stats};
use inkling_trace::predict::{CLASSES, Kind, Routers, Stream, evaluate};
use inkling_trace::{EXPERTS, LAYERS, VISITS, layer_of_visit};
use std::ops::Range;
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    #[arg(short, long, default_value_os_t = std::env::home_dir().unwrap_or_default().join("Downloads/Inkling-2-Mini-UD-Q4_K_XL.gguf"))]
    model: PathBuf,
    /// Directory of `.trc` files.
    traces: PathBuf,
    #[arg(short, long, default_value_t = 6)]
    threads: usize,
    /// Write expert use counts, f32 [24][128], to this file.
    #[arg(long)]
    usage: Option<PathBuf>,
    /// Tokens measured from the start of each trace in the warm-start comparison.
    #[arg(long, default_value_t = 100)]
    head: usize,
    /// Warm compute per visit (split 1/3 attention + router, 2/3 experts).
    #[arg(long, default_value_t = 1.2)]
    visit_ms: f64,
    /// SSD per-read latency, per-read bandwidth and aggregate bandwidth.
    #[arg(long, default_value_t = 0.8)]
    lat_ms: f64,
    #[arg(long, default_value_t = 3.2)]
    qd1_gbs: f64,
    #[arg(long, default_value_t = 6.5)]
    agg_gbs: f64,
}

fn cfg(args: &Args, budget_gib: f64, policy: Policy) -> Config {
    let moe = args.visit_ms * 2. / 3.;
    Config {
        timing: cache::Timing {
            attn_ms: args.visit_ms / 3.,
            moe_ms: moe,
            expert_ms: moe / 8.,
            lat_ms: args.lat_ms,
            qd1_bpms: args.qd1_gbs * 1e6,
            agg_bpms: args.agg_gbs * 1e6,
        },
        ..Config::new(budget_gib, policy)
    }
}

const BUDGETS: [f64; 5] = [2., 3., 4., 5., 6.];

fn main() -> Result<()> {
    let args = Args::parse();
    // SAFETY: the model file is treated as immutable.
    let gguf = unsafe { Gguf::open(&args.model)? };
    let routers = Routers::load(&gguf)?;
    let mut paths: Vec<_> = std::fs::read_dir(&args.traces)?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<_, _>>()?;
    paths.retain(|p| p.extension().is_some_and(|x| x == "trc"));
    paths.sort();
    ensure!(
        !paths.is_empty(),
        "no .trc files in {}",
        args.traces.display()
    );

    let mut stream = Stream::empty();
    let mut spans = vec![];
    println!("| trace | prompt tokens | generated | total |\n|---|---:|---:|---:|");
    for path in &paths {
        let trace = inkling_trace::read(path)?;
        let start = stream.tokens();
        stream.push(&trace, &routers, args.threads);
        let n = trace.tokens.len();
        println!(
            "| {} | {} | {} | {} |",
            trace.name,
            trace.prompt_tokens.min(n),
            n.saturating_sub(trace.prompt_tokens),
            n
        );
        spans.push(start..stream.tokens());
    }
    let decode = stream.decode.iter().filter(|&&d| d).count();
    let dead: Vec<_> = (0..LAYERS).filter(|&l| stream.dead[l]).collect();
    println!("\nDead MoE layers (ffn_norm all zero, experts add exactly 0, no reads): {dead:?}.");
    println!(
        "\n{} tokens ({} decode). Recomputed top-8 from the f16 router input differs from the recorded set at {:.3}% of visits.\n",
        stream.tokens(),
        decode,
        100. * stream.self_mismatch as f64 / (stream.tokens() * VISITS) as f64
    );

    let usage = usage_of(&stream, 0..stream.tokens());
    if let Some(path) = &args.usage {
        let bytes: Vec<u8> = usage.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(path, bytes)?;
        println!("Expert use counts written to {}.\n", path.display());
    }

    predictor_tables(&stream);
    cache_tables(&stream, &args);
    warm_tables(&stream, &spans, &usage, &args);
    Ok(())
}

/// Selections per (layer, expert) over `range`, every loop pass counted; dead-MoE layers stay 0.
fn usage_of(s: &Stream, range: Range<usize>) -> Vec<f32> {
    let mut u = vec![0f32; LAYERS * EXPERTS];
    for n in range {
        for t in (0..VISITS).filter(|&t| s.live(t)) {
            for &e in &s.actual[n * VISITS + t] {
                u[layer_of_visit(t) * EXPERTS + e as usize] += 1.;
            }
        }
    }
    u
}

fn predictor_tables(s: &Stream) {
    use Kind::*;
    let rows: Vec<(&str, Vec<(Kind, usize)>, usize)> = vec![
        ("next@8", vec![(Next, 8)], 8),
        ("next@12", vec![(Next, 12)], 12),
        ("next@16", vec![(Next, 16)], 16),
        ("next2@8", vec![(Next2, 8)], 8),
        ("next2@12", vec![(Next2, 12)], 12),
        ("next2@16", vec![(Next2, 16)], 16),
        ("xpass@8", vec![(Xpass, 8)], 8),
        ("xpass@12", vec![(Xpass, 12)], 12),
        ("xpass@16", vec![(Xpass, 16)], 16),
        ("p2@8", vec![(P2, 8)], 8),
        ("p2@16", vec![(P2, 16)], 16),
        ("prev@8", vec![(Prev, 8)], 8),
        ("prev@16", vec![(Prev, 16)], 16),
        ("xpass8 u next8", vec![(Xpass, 8), (Next, 8)], 16),
        ("xpass8 u p2_8", vec![(Xpass, 8), (P2, 8)], 16),
        ("next8 u next2_8", vec![(Next, 8), (Next2, 8)], 16),
        ("next8 u prev8", vec![(Next, 8), (Prev, 8)], 16),
        ("N=12: xpass, next", vec![(Xpass, 8), (Next, 16)], 12),
        ("N=12: next, next2", vec![(Next, 8), (Next2, 16)], 12),
        ("N=12: next, prev", vec![(Next, 8), (Prev, 16)], 12),
        (
            "N=16: xpass, next, next2",
            vec![(Xpass, 8), (Next, 8), (Next2, 16)],
            16,
        ),
        (
            "N=16: next, next2, prev",
            vec![(Next, 8), (Next2, 8), (Prev, 16)],
            16,
        ),
    ];
    println!("## Predictor recall by visit class (decode tokens)\n");
    println!(
        "Recall = share of the true top-8 in the candidate list; precision = hits / candidates; \
         novel = true experts not used in the previous 48 visits. `N=` rows take components in order up to N ids.\n"
    );
    print!("| predictor | lead (visits) |");
    for c in CLASSES {
        print!(" {c} |");
    }
    println!(" precision | size | novel recall |");
    println!("|---|---:|{}---:|---:|---:|", "---:|".repeat(CLASSES.len()));
    for (name, parts, budget) in rows {
        let scores = evaluate(s, |n, t| s.union(&parts, budget, n, t));
        let lead: Vec<_> = parts.iter().map(|p| p.0.lead().to_string()).collect();
        print!("| {name} | {} |", lead.join("/"));
        for sc in &scores {
            if sc.targets == 0 {
                print!(" - |")
            } else {
                print!(" {:.3} |", sc.recall())
            }
        }
        let all = scores[7];
        println!(
            " {:.3} | {:.1} | {:.3} |",
            all.precision(),
            all.size(),
            all.novel_recall()
        );
    }
    println!();
}

fn parallel<T: Sync>(items: &[T], threads: usize, f: impl Fn(&T) -> Stats + Sync) -> Vec<Stats> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out = std::sync::Mutex::new(vec![Stats::default(); items.len()]);
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(item) = items.get(i) else { break };
                    let st = f(item);
                    out.lock().unwrap()[i] = st;
                }
            });
        }
    });
    out.into_inner().unwrap()
}

const HEADER: &str = "| config | GiB | hit % | late % | stall ms/tok | SSD MB/tok | spec MB/tok | wasted MB/tok | est tok/s |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|";

fn row(label: &str, budget: f64, st: &Stats) {
    println!(
        "| {label} | {budget} | {:.1} | {:.1} | {:.2} | {:.0} | {:.0} | {:.0} | {:.2} |",
        100. * st.hit_rate(),
        100. * st.late as f64 / st.accesses.max(1) as f64,
        st.per_token(st.stall_ms),
        st.per_token(st.demand_bytes + st.spec_bytes) / 1e6,
        st.per_token(st.spec_bytes) / 1e6,
        st.per_token(st.wasted_bytes) / 1e6,
        st.tok_s()
    );
}

fn cache_tables(s: &Stream, args: &Args) {
    let all = 0..s.tokens();
    let measure = |n: usize| s.decode[n];
    let warm_ms = VISITS as f64 * args.visit_ms;
    println!(
        "Timing: {} ms/visit warm, SSD {} ms + bytes/{} GB/s per read, {} GB/s aggregate.\n",
        args.visit_ms, args.lat_ms, args.qd1_gbs, args.agg_gbs
    );
    println!(
        "## Cache policies without prefetch (traces replayed in order, cache warm across prompts, decode tokens measured)\n"
    );
    println!(
        "All-hit time {warm_ms:.1} ms/token = {:.2} tok/s.\n",
        1000. / warm_ms
    );
    let policies = [
        ("LRU", Policy::Lru),
        ("CRF", Policy::Crf),
        ("core-LRU", Policy::Core),
        ("Belady (bound)", Policy::Belady),
    ];
    let configs: Vec<_> = policies
        .iter()
        .flat_map(|&(_, p)| BUDGETS.map(|b| cfg(args, b, p)))
        .collect();
    let stats = parallel(&configs, args.threads, |c| {
        cache::run(s, c, all.clone(), measure)
    });
    println!("{HEADER}");
    for (i, st) in stats.iter().enumerate() {
        row(
            policies[i / BUDGETS.len()].0,
            BUDGETS[i % BUDGETS.len()],
            st,
        );
    }
    println!();

    use Kind::*;
    // (label, components, cold-only components, speculative reads per visit, spec reads may overlap demand)
    let pre: Vec<(&str, Vec<(Kind, usize)>, Vec<Kind>, usize, bool)> = vec![
        ("none", vec![], vec![], 8, false),
        ("next@8", vec![(Next, 8)], vec![], 8, false),
        ("next@8 max2", vec![(Next, 8)], vec![], 2, false),
        ("next@8 max4", vec![(Next, 8)], vec![], 4, false),
        ("next@8 overlap", vec![(Next, 8)], vec![], 8, true),
        ("next@12", vec![(Next, 12)], vec![], 8, false),
        ("next@16", vec![(Next, 16)], vec![], 8, false),
        ("next2@8", vec![(Next2, 8)], vec![], 8, false),
        ("next2@8 max2", vec![(Next2, 8)], vec![], 2, false),
        ("next2@8 overlap", vec![(Next2, 8)], vec![], 8, true),
        ("next2@12", vec![(Next2, 12)], vec![], 8, false),
        (
            "next@8 + next2@8",
            vec![(Next, 8), (Next2, 8)],
            vec![],
            8,
            false,
        ),
        ("xpass@8", vec![(Xpass, 8)], vec![], 8, false),
        ("xpass@16", vec![(Xpass, 16)], vec![], 8, false),
        ("p2@8", vec![(P2, 8)], vec![], 8, false),
        ("p2@8 cold-only", vec![(P2, 8)], vec![P2], 8, false),
        ("p2@16 cold-only", vec![(P2, 16)], vec![P2], 8, false),
        ("prev@16", vec![(Prev, 16)], vec![], 8, false),
        (
            "next@8 + xpass@8",
            vec![(Next, 8), (Xpass, 8)],
            vec![],
            8,
            false,
        ),
        (
            "next@8 + xpass@8 + p2@8 cold",
            vec![(Next, 8), (Xpass, 8), (P2, 8)],
            vec![P2],
            8,
            false,
        ),
        (
            "next@8 + next2@8 + xpass@16",
            vec![(Next, 8), (Next2, 8), (Xpass, 16)],
            vec![],
            8,
            false,
        ),
    ];
    for (pname, policy) in [("CRF", Policy::Crf), ("LRU", Policy::Lru)] {
        println!(
            "## Prefetch with {pname} (speculative reads per visit as labelled, default 8; 4 in flight; \
             they start only while no demand read is outstanding unless `overlap`)\n"
        );
        let configs: Vec<_> = pre
            .iter()
            .flat_map(|(_, p, cold, per_visit, overlap)| {
                BUDGETS.map(|b| Config {
                    prefetch: p.clone(),
                    cold_only: cold.clone(),
                    spec_per_visit: *per_visit,
                    spec_with_demand: *overlap,
                    ..cfg(args, b, policy)
                })
            })
            .collect();
        let stats = parallel(&configs, args.threads, |c| {
            cache::run(s, c, all.clone(), measure)
        });
        println!("{HEADER}");
        for (i, st) in stats.iter().enumerate() {
            row(pre[i / BUDGETS.len()].0, BUDGETS[i % BUDGETS.len()], st);
        }
        println!();
    }
}

fn warm_tables(s: &Stream, spans: &[Range<usize>], usage: &[f32], args: &Args) {
    println!(
        "## Warm start: fresh cache per prompt, first {} tokens of each prompt (prompt tokens replayed one by one), CRF, no prefetch\n",
        args.head
    );
    println!(
        "warm-LOO pre-fills from the use counts of the other prompts only; warm-all also counts the prompt itself.\n"
    );
    let modes = ["cold", "warm-LOO", "warm-all"];
    let jobs: Vec<_> = modes
        .iter()
        .flat_map(|&m| BUDGETS.map(|b| (m, b)))
        .collect();
    let stats = parallel(&jobs, args.threads, |&(mode, budget)| {
        let mut total = Stats::default();
        for range in spans {
            let mut c = cfg(args, budget, Policy::Crf);
            c.warm = match mode {
                "cold" => None,
                "warm-all" => Some(usage.to_vec()),
                _ => {
                    let own = usage_of(s, range.clone());
                    Some(usage.iter().zip(own).map(|(a, b)| a - b).collect())
                }
            };
            let end = range.start + args.head;
            total.add(&cache::run(s, &c, range.clone(), |n| n < end));
        }
        total
    });
    println!("{HEADER}");
    for (i, st) in stats.iter().enumerate() {
        row(jobs[i].0, jobs[i].1, st);
    }
    println!();
}
