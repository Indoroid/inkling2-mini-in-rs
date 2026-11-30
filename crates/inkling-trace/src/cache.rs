//! Trace replay of a byte-bounded expert cache with demand-first SSD reads and optional prefetch.
//!
//! Timing model per visit: attention + router `ATTN_MS`, then the eight experts take `MOE_MS` when all are
//! resident; a visit waiting on reads ends `EXPERT_MS` after its last read lands (ready-first compute).
//! SSD: each read waits `LAT_MS`, then transfers at up to `QD1_BPMS`, sharing `AGG_BPMS` fairly with the
//! other transferring reads. Queued speculative reads start only while no demand read is outstanding,
//! at most `spec_qd` at a time, and reserve cache space when they start.
use crate::predict::{Kind, Stream};
use crate::{EXPERTS, LAYERS, VISITS, expert_bytes, layer_of_visit};
use std::collections::{BTreeSet, VecDeque};

pub const ATTN_MS: f64 = 0.4;
pub const MOE_MS: f64 = 0.8;
pub const EXPERT_MS: f64 = 0.1;
pub const LAT_MS: f64 = 0.8;
pub const QD1_BPMS: f64 = 3.2e6;
pub const AGG_BPMS: f64 = 6.5e6;
const KEYS: usize = LAYERS * EXPERTS;
const CLASSES: usize = 8;
const CRF_HALF_LIFE: f64 = 128. * VISITS as f64;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Policy {
    Lru,
    /// llama.cpp ClassLRU: classes floor(log2(decayed use count)), victim = max age / 2^class.
    Crf,
    /// LRU where core-loop (6-17) experts look one token younger.
    Core,
    /// Belady MIN (evict the farthest next use); an upper bound, not implementable.
    Belady,
}

/// Timing constants; the defaults are the module constants.
#[derive(Clone, Copy, Debug)]
pub struct Timing {
    pub attn_ms: f64,
    pub moe_ms: f64,
    pub expert_ms: f64,
    pub lat_ms: f64,
    pub qd1_bpms: f64,
    pub agg_bpms: f64,
}

impl Default for Timing {
    fn default() -> Self {
        Timing {
            attn_ms: ATTN_MS,
            moe_ms: MOE_MS,
            expert_ms: EXPERT_MS,
            lat_ms: LAT_MS,
            qd1_bpms: QD1_BPMS,
            agg_bpms: AGG_BPMS,
        }
    }
}

#[derive(Clone)]
pub struct Config {
    pub timing: Timing,
    pub budget: u64,
    pub policy: Policy,
    /// Predictors in priority order with the candidates taken from each.
    pub prefetch: Vec<(Kind, usize)>,
    /// Predictors that may only fill free space, unused speculative entries or entries idle for a token.
    pub cold_only: Vec<Kind>,
    /// Speculative reads queued per source visit.
    pub spec_per_visit: usize,
    pub spec_qd: usize,
    /// Let speculative reads start while demand reads are outstanding (they then share bandwidth).
    pub spec_with_demand: bool,
    /// Expert use counts [layer][expert] to pre-fill the cache with, most used first.
    pub warm: Option<Vec<f32>>,
}

impl Config {
    pub fn new(budget_gib: f64, policy: Policy) -> Self {
        Config {
            timing: Timing::default(),
            budget: (budget_gib * (1u64 << 30) as f64) as u64,
            policy,
            prefetch: vec![],
            cold_only: vec![],
            spec_per_visit: 8,
            spec_qd: 4,
            spec_with_demand: false,
            warm: None,
        }
    }
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Stats {
    pub tokens: u64,
    pub accesses: u64,
    pub hits: u64,
    /// Demanded while a speculative read was in flight.
    pub late: u64,
    pub misses: u64,
    pub demand_bytes: f64,
    pub spec_bytes: f64,
    pub wasted_bytes: f64,
    pub spec_useful: u64,
    pub cancelled: u64,
    pub stall_ms: f64,
    pub time_ms: f64,
}

impl Stats {
    pub fn hit_rate(&self) -> f64 {
        self.hits as f64 / self.accesses.max(1) as f64
    }
    pub fn per_token(&self, x: f64) -> f64 {
        x / self.tokens.max(1) as f64
    }
    pub fn tok_s(&self) -> f64 {
        1000. * self.tokens as f64 / self.time_ms.max(1e-9)
    }
    pub fn add(&mut self, b: &Stats) {
        self.tokens += b.tokens;
        self.accesses += b.accesses;
        self.hits += b.hits;
        self.late += b.late;
        self.misses += b.misses;
        self.demand_bytes += b.demand_bytes;
        self.spec_bytes += b.spec_bytes;
        self.wasted_bytes += b.wasted_bytes;
        self.spec_useful += b.spec_useful;
        self.cancelled += b.cancelled;
        self.stall_ms += b.stall_ms;
        self.time_ms += b.time_ms;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Absent,
    Queued,
    Inflight,
    Ready,
}

struct Req {
    key: usize,
    left: f64,
    lat_end: f64,
    demand: bool,
}

struct Sim<'s> {
    s: &'s Stream,
    c: Config,
    g: u64,
    now: f64,
    used: u64,
    state: Vec<State>,
    spec: Vec<bool>,
    bypass: Vec<bool>,
    waiting: Vec<bool>,
    last_use: Vec<u64>,
    crf: Vec<f64>,
    issued: Vec<u64>,
    /// Current ordering key in `main` or class in `classes`, for removal.
    rank: Vec<u64>,
    class: Vec<usize>,
    spec_set: BTreeSet<(u64, usize)>,
    main: BTreeSet<(u64, usize)>,
    classes: [BTreeSet<(u64, usize)>; CLASSES],
    /// Belady: access times per key.
    uses: Vec<Vec<u64>>,
    active: Vec<Req>,
    queue: VecDeque<(usize, u64, bool)>,
    pending: usize,
    stats: Stats,
    measuring: bool,
}

fn bytes_of(key: usize) -> u64 {
    expert_bytes(key / EXPERTS)
}

impl Sim<'_> {
    fn policy_insert(&mut self, key: usize) {
        let lu = self.last_use[key];
        match self.c.policy {
            Policy::Lru => self.rank[key] = lu,
            Policy::Core => {
                let core = (6..18).contains(&(key / EXPERTS));
                self.rank[key] = lu + if core { VISITS as u64 } else { 0 };
            }
            Policy::Belady => {
                let u = &self.uses[key];
                let next = u
                    .get(u.partition_point(|&x| x <= lu))
                    .copied()
                    .unwrap_or(u64::MAX - 1);
                self.rank[key] = u64::MAX - next;
            }
            Policy::Crf => {
                let c = (self.crf[key].log2().floor().max(0.) as usize).min(CLASSES - 1);
                self.class[key] = c;
                self.classes[c].insert((lu, key));
                return;
            }
        }
        self.main.insert((self.rank[key], key));
    }

    fn policy_remove(&mut self, key: usize) {
        if self.c.policy == Policy::Crf {
            self.classes[self.class[key]].remove(&(self.last_use[key], key));
        } else {
            self.main.remove(&(self.rank[key], key));
        }
    }

    fn victim(&self, pinned: &[usize]) -> Option<usize> {
        if let Some(&(_, k)) = self.spec_set.first() {
            return Some(k);
        }
        if self.c.policy != Policy::Crf {
            return self
                .main
                .iter()
                .map(|&(_, k)| k)
                .find(|k| !pinned.contains(k));
        }
        let mut best = None;
        let mut score = -1.;
        for (c, set) in self.classes.iter().enumerate() {
            if let Some(&(lu, k)) = set.iter().find(|(_, k)| !pinned.contains(k)) {
                let s = (self.g - lu.min(self.g)) as f64 / (1u64 << c) as f64;
                if s > score {
                    score = s;
                    best = Some(k);
                }
            }
        }
        best
    }

    fn evict(&mut self, key: usize) {
        if self.spec[key] {
            self.spec[key] = false;
            self.spec_set.remove(&(self.issued[key], key));
            if self.measuring {
                self.stats.wasted_bytes += bytes_of(key) as f64;
            }
        } else {
            self.policy_remove(key);
        }
        self.state[key] = State::Absent;
        self.used -= bytes_of(key);
    }

    fn make_room(&mut self, bytes: u64, pinned: &[usize], cold: bool) -> bool {
        while self.used + bytes > self.c.budget {
            let Some(v) = self.victim(pinned) else {
                return false;
            };
            if cold && !self.spec[v] && self.g - self.last_use[v].min(self.g) <= VISITS as u64 {
                return false;
            }
            self.evict(v);
        }
        self.used += bytes;
        true
    }

    fn use_key(&mut self, key: usize) {
        let age = (self.g - self.last_use[key].min(self.g)) as f64;
        self.crf[key] = self.crf[key] * (-age / CRF_HALF_LIFE).exp2() + 1.;
        self.last_use[key] = self.g;
    }

    fn start_spec(&mut self) {
        while (self.c.spec_with_demand || !self.active.iter().any(|r| r.demand))
            && self.active.len() < self.c.spec_qd
            && let Some((key, _, cold)) = self.queue.pop_front()
        {
            if !self.make_room(bytes_of(key), &[], cold) {
                self.state[key] = State::Absent;
                self.stats.cancelled += self.measuring as u64;
                continue;
            }
            self.state[key] = State::Inflight;
            self.spec[key] = true;
            self.issued[key] = self.g;
            if self.measuring {
                self.stats.spec_bytes += bytes_of(key) as f64;
            }
            self.active.push(Req {
                key,
                left: bytes_of(key) as f64,
                lat_end: self.now + self.c.timing.lat_ms,
                demand: false,
            });
        }
    }

    /// Advance the SSD to `until` or its first completion, which it returns.
    fn ssd_step(&mut self, until: f64) -> Option<usize> {
        loop {
            self.start_spec();
            let n = self.active.iter().filter(|r| r.lat_end <= self.now).count();
            let rate = if n > 0 {
                self.c
                    .timing
                    .qd1_bpms
                    .min(self.c.timing.agg_bpms / n as f64)
            } else {
                0.
            };
            let mut next = until;
            for r in &self.active {
                next = next.min(if r.lat_end > self.now {
                    r.lat_end
                } else {
                    self.now + r.left / rate
                });
            }
            let next = next.max(self.now);
            for r in self.active.iter_mut().filter(|r| r.lat_end <= self.now) {
                r.left -= rate * (next - self.now);
            }
            self.now = next;
            if let Some(i) = self
                .active
                .iter()
                .position(|r| r.lat_end <= self.now && r.left <= 1e-3)
            {
                return Some(self.active.swap_remove(i).key);
            }
            if self.now >= until {
                return None;
            }
        }
    }

    fn complete(&mut self, key: usize) {
        if self.waiting[key] {
            self.waiting[key] = false;
            self.pending -= 1;
        }
        if self.bypass[key] {
            self.bypass[key] = false;
            self.state[key] = State::Absent;
            return;
        }
        self.state[key] = State::Ready;
        if self.spec[key] {
            self.spec_set.insert((self.issued[key], key));
        } else {
            self.policy_insert(key);
        }
    }

    fn advance(&mut self, until: f64) {
        while let Some(k) = self.ssd_step(until) {
            self.complete(k);
        }
    }

    fn demand_read(&mut self, key: usize, pinned: &[usize]) {
        if !self.make_room(bytes_of(key), pinned, false) {
            self.bypass[key] = true;
        }
        self.state[key] = State::Inflight;
        self.waiting[key] = true;
        self.pending += 1;
        self.stats.misses += self.measuring as u64;
        if self.measuring {
            self.stats.demand_bytes += bytes_of(key) as f64;
        }
        self.active.push(Req {
            key,
            left: bytes_of(key) as f64,
            lat_end: self.now + self.c.timing.lat_ms,
            demand: true,
        });
    }

    fn prefetch(&mut self, n: usize, t: usize) {
        let mut issued = 0;
        for i in 0..self.c.prefetch.len() {
            let (kind, k) = self.c.prefetch[i];
            let (tn, tt) = (n + (t + kind.lead()) / VISITS, (t + kind.lead()) % VISITS);
            if tn >= self.s.tokens() || (tn != n && self.s.first[tn]) {
                continue;
            }
            if !self.s.live(tt) {
                continue;
            }
            let Some(list) = self.s.predict(kind, tn, tt) else {
                continue;
            };
            let layer = layer_of_visit(tt);
            let cold = self.c.cold_only.contains(&kind);
            for &e in &list[..k] {
                let key = layer * EXPERTS + e as usize;
                if issued < self.c.spec_per_visit && self.state[key] == State::Absent {
                    self.state[key] = State::Queued;
                    self.queue.push_back((key, (tn * VISITS + tt) as u64, cold));
                    issued += 1;
                }
            }
        }
    }

    fn visit(&mut self, n: usize, t: usize) {
        self.g = (n * VISITS + t) as u64;
        let start = self.now;
        let router = start + self.c.timing.attn_ms;
        self.advance(router);
        let layer = layer_of_visit(t);
        let live = self.s.live(t);
        let pinned: Vec<usize> = self.s.actual[n * VISITS + t]
            .iter()
            .filter(|_| live)
            .map(|&e| layer * EXPERTS + e as usize)
            .collect();
        let m = self.measuring as u64;
        for &key in &pinned {
            self.stats.accesses += m;
            match self.state[key] {
                State::Ready => {
                    self.stats.hits += m;
                    if self.spec[key] {
                        self.spec[key] = false;
                        self.spec_set.remove(&(self.issued[key], key));
                        self.stats.spec_useful += m;
                    } else {
                        self.policy_remove(key);
                    }
                }
                State::Inflight => {
                    self.stats.late += m;
                    self.stats.spec_useful += m * self.spec[key] as u64;
                    self.spec[key] = false;
                    if let Some(r) = self.active.iter_mut().find(|r| r.key == key) {
                        r.demand = true;
                    }
                    self.waiting[key] = true;
                    self.pending += 1;
                }
                State::Queued => {
                    self.queue.retain(|q| q.0 != key);
                    self.demand_read(key, &pinned);
                }
                State::Absent => self.demand_read(key, &pinned),
            }
        }
        for &key in &pinned {
            self.use_key(key);
            if self.state[key] == State::Ready {
                self.policy_insert(key);
            }
        }
        self.prefetch(n, t);
        let waited = self.pending > 0;
        while self.pending > 0 {
            let k = self
                .ssd_step(f64::INFINITY)
                .expect("demand read outstanding");
            self.complete(k);
        }
        let end = (router + self.c.timing.moe_ms).max(if waited {
            self.now + self.c.timing.expert_ms
        } else {
            0.
        });
        self.advance(end);
        let g = self.g;
        let before = self.queue.len();
        let state = &mut self.state;
        self.queue.retain(|&(key, target, _)| {
            let keep = target > g;
            if !keep {
                state[key] = State::Absent;
            }
            keep
        });
        self.stats.cancelled += m * (before - self.queue.len()) as u64;
        if self.measuring {
            self.stats.stall_ms += end - (router + self.c.timing.moe_ms);
            self.stats.time_ms += end - start;
        }
    }
}

/// Replay tokens `range` of the stream from an empty (or warm-filled) cache; count tokens where `measure` holds.
pub fn run(
    s: &Stream,
    c: &Config,
    range: std::ops::Range<usize>,
    measure: impl Fn(usize) -> bool,
) -> Stats {
    let belady = c.policy == Policy::Belady;
    let mut uses = vec![vec![]; if belady { KEYS } else { 0 }];
    for n in range.clone().filter(|_| belady) {
        for t in 0..VISITS {
            for &e in s.actual[n * VISITS + t].iter().filter(|_| s.live(t)) {
                uses[layer_of_visit(t) * EXPERTS + e as usize].push((n * VISITS + t) as u64);
            }
        }
    }
    let g0 = (range.start * VISITS) as u64;
    let mut sim = Sim {
        s,
        c: c.clone(),
        g: g0,
        now: 0.,
        used: 0,
        state: vec![State::Absent; KEYS],
        spec: vec![false; KEYS],
        bypass: vec![false; KEYS],
        waiting: vec![false; KEYS],
        last_use: vec![g0; KEYS],
        crf: vec![0.; KEYS],
        issued: vec![0; KEYS],
        rank: vec![0; KEYS],
        class: vec![0; KEYS],
        spec_set: BTreeSet::new(),
        main: BTreeSet::new(),
        classes: Default::default(),
        uses,
        active: vec![],
        queue: VecDeque::new(),
        pending: 0,
        stats: Stats::default(),
        measuring: false,
    };
    if let Some(warm) = &c.warm {
        // Belady's next use is "after last use"; warm entries are first used at or after g0.
        if c.policy == Policy::Belady {
            sim.last_use.fill(g0.saturating_sub(1));
        }
        let mut keys: Vec<usize> = (0..KEYS).filter(|&k| warm[k] > 0.).collect();
        keys.sort_by(|&a, &b| warm[b].total_cmp(&warm[a]).then(a.cmp(&b)));
        for key in keys {
            if sim.used + bytes_of(key) <= c.budget {
                sim.used += bytes_of(key);
                sim.state[key] = State::Ready;
                sim.crf[key] = 1.;
                sim.policy_insert(key);
            }
        }
    }
    for n in range {
        sim.measuring = measure(n);
        sim.stats.tokens += sim.measuring as u64;
        for t in 0..VISITS {
            sim.visit(n, t);
        }
    }
    let leftover: u64 = sim.spec_set.iter().map(|&(_, k)| bytes_of(k)).sum();
    sim.stats.wasted_bytes += leftover as f64;
    sim.stats
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::predict::Routers;
    use crate::{Token, Trace, Visit};

    fn stream(tokens: usize) -> Stream {
        let visit = Visit {
            ids: [0, 1, 2, 3, 4, 5, 6, 7],
            weights: [1.; 8],
            input: vec![half::f16::ZERO; crate::HIDDEN],
        };
        let trace = Trace {
            name: "t".into(),
            prompt_tokens: 0,
            tokens: (0..tokens)
                .map(|_| Token {
                    id: 0,
                    visits: vec![visit.clone(); VISITS],
                })
                .collect(),
        };
        let mut s = Stream::empty();
        s.push(&trace, &Routers::zeros(), 2);
        s
    }

    #[test]
    fn replay_counts_and_timing() {
        let s = stream(2);
        let c = Config::new(6., Policy::Lru);
        let first = run(&s, &c, 0..2, |n| n == 0);
        // Each physical layer misses once; core layers hit on passes 1 and 2.
        assert_eq!((first.misses, first.hits), (8 * 24, 8 * 24));
        // Eight concurrent 4,481,024 B reads: latency, then 6.5 GB/s shared; ready-first tail of one expert.
        let visit0 = LAT_MS + 8. * 4_481_024. / AGG_BPMS + EXPERT_MS - MOE_MS;
        assert!(first.stall_ms > visit0);
        let second = run(&s, &c, 0..2, |n| n == 1);
        assert_eq!((second.hits, second.misses), (8 * 48, 0));
        assert!(
            (second.time_ms - 48. * (ATTN_MS + MOE_MS)).abs() < 1e-9
                && second.stall_ms.abs() < 1e-9
        );
        // A budget of one NVFP4 top-8 wave still completes, through bypass reads.
        let tiny = run(
            &s,
            &Config {
                budget: 8 * 4_481_024,
                ..Config::new(0., Policy::Crf)
            },
            0..2,
            |_| true,
        );
        assert_eq!(tiny.accesses, 2 * 8 * 48);
    }
}
