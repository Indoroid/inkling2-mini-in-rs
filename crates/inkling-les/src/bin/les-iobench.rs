//! `les-iobench`: replays (layer, expert) demand streams against a GGUF through the LES cache.
//!
//! Each token visits every layer once, except loop-core layers which are visited `loop.count` times;
//! each visit requests its top-k experts as demand reads and waits for all of them (no compute).
//! Routing is uniform random (the worst case) or a trace file: one visit per line
//! `layer e0 e1 ...`, with a line `T` ending each token.
use anyhow::{Context, Result, bail};
use inkling_gguf::{Gguf, Value};
use inkling_les::{Cache, CacheConfig, Key, Layout, Priority, Stats};
use std::{path::Path, sync::Arc, time::Instant};

type Visit = (usize, Vec<usize>);

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first().filter(|a| !a.starts_with("--")) else {
        bail!("usage: les-iobench <model.gguf> [--budget-gib 2] [--qd 8] [--tokens 32] [--warmup 8] [--trace file] [--prefetch] [--backing-mib 384] [--no-direct] [--no-ring] [--no-fixed] [--seed 1]");
    };
    let flag = |name: &str| args.iter().any(|a| a == name);
    let opt = |name: &str, default: &str| -> String {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned().unwrap_or(default.into())
    };
    let budget = (opt("--budget-gib", "2").parse::<f64>()? * (1u64 << 30) as f64) as usize;
    let qd: usize = opt("--qd", "8").parse()?;
    let tokens: usize = opt("--tokens", "32").parse()?;
    let warmup: usize = opt("--warmup", "8").parse()?;
    let backing = opt("--backing-mib", "384").parse::<usize>()? << 20;
    let mut rng = opt("--seed", "1").parse::<u64>()?.max(1);

    // SAFETY: the model file is a read-only input.
    let g = unsafe { Gguf::open(path) }?;
    let layout = Arc::new(Layout::from_gguf(&g)?);
    let meta = |k: &str| g.get(&format!("inkling2_loop.loop.{k}")).and_then(Value::as_usize);
    let (start, end, passes) = (meta("start").unwrap_or(0), meta("end").unwrap_or(0), meta("count").unwrap_or(1));
    let order: Vec<usize> = (0..start).chain((0..passes).flat_map(|_| start..end)).chain(end..layout.layers.len()).collect();
    let trace = args.iter().position(|a| a == "--trace").and_then(|i| args.get(i + 1));
    let stream: Vec<Vec<Visit>> = match trace {
        Some(t) => read_trace(Path::new(t))?,
        None => (0..warmup + tokens)
            .map(|_| {
                order
                    .iter()
                    .map(|&l| {
                        let ly = layout.layer(l);
                        let mut e: Vec<usize> = Vec::new();
                        while e.len() < ly.n_used {
                            let x = (xorshift(&mut rng) % ly.n_expert as u64) as usize;
                            if !e.contains(&x) {
                                e.push(x);
                            }
                        }
                        (l, e)
                    })
                    .collect()
            })
            .collect(),
    };
    let file = g.file().try_clone()?;
    drop(g);

    let mut cfg = CacheConfig::split(&layout, budget);
    cfg.reader.queue_depth = qd;
    cfg.reader.direct = !flag("--no-direct");
    cfg.reader.ring = !flag("--no-ring");
    cfg.reader.fixed_buffers = !flag("--no-fixed");
    cfg.backing_bytes = Some(backing);
    let cache = Cache::from_file(file, layout.clone(), &cfg)?;
    let prefetch = flag("--prefetch");

    let warmup = warmup.min(stream.len());
    let mut waits = Vec::new();
    let (mut base, mut t0) = (Stats::default(), Instant::now());
    let flat: Vec<&Visit> = stream.iter().flatten().collect();
    let mut vi = 0;
    for (t, token) in stream.iter().enumerate() {
        if t == warmup {
            (base, t0) = (cache.stats(), Instant::now());
            waits.clear();
        }
        for (l, experts) in token {
            let keys: Vec<Key> = experts.iter().map(|&e| Key::new(*l, e)).collect();
            let w0 = Instant::now();
            let tickets: Vec<_> = keys.iter().map(|&key| cache.demand(key)).collect::<Result<_>>()?;
            if prefetch && let Some((nl, ne)) = flat.get(vi + 1) {
                for &e in ne {
                    cache.request(Key::new(*nl, e), Priority::Speculative)?;
                }
            }
            let mut leases = Vec::new();
            let mut pending: Vec<_> = tickets.iter().filter(|t| cache.try_collect(t).map(|l| leases.push(l)).is_none()).collect();
            while !pending.is_empty() {
                let (k, lease) = cache.wait_any(&pending)?;
                pending.retain(|p| p.key() != k);
                leases.push(lease);
            }
            waits.push(w0.elapsed().as_secs_f64() * 1e3);
            vi += 1;
        }
        cache.tick_token();
    }
    let secs = t0.elapsed().as_secs_f64();
    let s = cache.stats();
    let measured = (stream.len() - warmup).max(1);
    let bytes = (s.bytes_read - base.bytes_read) as f64;
    let (hits, misses) = (s.hits - base.hits, s.misses - base.misses);
    waits.sort_by(f64::total_cmp);
    let pct = |p: f64| waits.get(((waits.len() as f64 * p) as usize).min(waits.len().saturating_sub(1))).copied().unwrap_or(0.0);
    println!(
        "budget {:.1} GiB slots {:?} qd {qd} {:?} prefetch={prefetch}: {measured} tok in {secs:.2} s = {:.2} tok/s, {:.2} GB/s, {:.3} GB/tok, visit wait p50 {:.2} ms p95 {:.2} ms, hit {:.1}%, spec used {}/{} rejected {} wasted {:.0} MB, stall {:.2} s",
        budget as f64 / (1u64 << 30) as f64,
        cache.slots_per_class(),
        cache.backend(),
        measured as f64 / secs,
        bytes / secs / 1e9,
        bytes / measured as f64 / 1e9,
        pct(0.5),
        pct(0.95),
        100.0 * hits as f64 / (hits + misses).max(1) as f64,
        s.spec_used - base.spec_used,
        s.spec_issued - base.spec_issued,
        s.spec_rejected - base.spec_rejected,
        (s.wasted_spec_bytes - base.wasted_spec_bytes) as f64 / 1e6,
        (s.stall - base.stall).as_secs_f64(),
    );
    Ok(())
}

fn xorshift(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

fn read_trace(path: &Path) -> Result<Vec<Vec<Visit>>> {
    let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
    let mut tokens = vec![Vec::new()];
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        if line == "T" {
            tokens.push(Vec::new());
            continue;
        }
        let mut n = line.split_whitespace().map(str::parse::<usize>);
        let layer = n.next().context("empty visit")??;
        tokens.last_mut().unwrap().push((layer, n.collect::<Result<_, _>>()?));
    }
    tokens.retain(|t| !t.is_empty());
    Ok(tokens)
}
