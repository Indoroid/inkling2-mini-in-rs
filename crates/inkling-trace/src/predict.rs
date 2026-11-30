//! Offline expert predictors. Every predictor yields a ranked candidate list for one target visit,
//! available at the router of an earlier source visit (lead = target - source, in visits).
use crate::{EXPERTS, HIDDEN, LAYERS, TOPK, Trace, VISITS, layer_of_visit};
use anyhow::{Context, Result, ensure};
use inkling_gguf::Gguf;

/// Longest candidate list kept per predictor.
pub const RANKED: usize = 16;

/// F32 routers and selection biases of all physical layers.
pub struct Routers {
    weights: Vec<f32>,
    bias: Vec<f32>,
    /// Layers whose `ffn_norm` is all zero: the MoE input is zero, so the experts add exactly 0 and need no reads.
    pub dead: [bool; LAYERS],
}

impl Routers {
    pub fn load(gguf: &Gguf) -> Result<Self> {
        let mut weights = Vec::with_capacity(LAYERS * EXPERTS * HIDDEN);
        let mut bias = Vec::with_capacity(LAYERS * EXPERTS);
        let mut dead = [false; LAYERS];
        for l in 0..LAYERS {
            let norm = gguf
                .tensor(&format!("blk.{l}.ffn_norm.weight"))
                .context("ffn_norm")?
                .f32()?;
            dead[l] = norm.iter().all(|&w| w == 0.);
            let w = gguf
                .tensor(&format!("blk.{l}.ffn_gate_inp.weight"))
                .context("router")?
                .f32()?;
            ensure!(
                w.len() == EXPERTS * HIDDEN,
                "router {l} has {} values",
                w.len()
            );
            weights.extend_from_slice(w);
            match gguf.tensor(&format!("blk.{l}.exp_probs_b.bias")) {
                Some(b) => bias.extend_from_slice(b.f32()?),
                None => bias.extend(std::iter::repeat_n(0., EXPERTS)),
            }
        }
        Ok(Self {
            weights,
            bias,
            dead,
        })
    }

    #[cfg(test)]
    pub fn zeros() -> Self {
        Self {
            weights: vec![0.; LAYERS * EXPERTS * HIDDEN],
            bias: vec![0.; LAYERS * EXPERTS],
            dead: [false; LAYERS],
        }
    }

    /// Selection scores sigmoid(W x) + bias of physical layer `layer`.
    pub fn scores(&self, layer: usize, x: &[f32]) -> [f32; EXPERTS] {
        let rows = &self.weights[layer * EXPERTS * HIDDEN..][..EXPERTS * HIDDEN];
        std::array::from_fn(|e| {
            let dot: f32 = rows[e * HIDDEN..][..HIDDEN]
                .iter()
                .zip(x)
                .map(|(w, x)| w * x)
                .sum();
            1. / (1. + (-dot).exp()) + self.bias[layer * EXPERTS + e]
        })
    }
}

/// Top-`RANKED` ids by descending score, ties by lower id; ids in `first` lead in their given order.
fn rank(scores: &[f32; EXPERTS], first: &[u8]) -> [u8; RANKED] {
    let mut ids: Vec<u8> = (0..EXPERTS as u8).filter(|e| !first.contains(e)).collect();
    ids.sort_by(|&a, &b| {
        scores[b as usize]
            .total_cmp(&scores[a as usize])
            .then(a.cmp(&b))
    });
    let mut out = [0; RANKED];
    for (o, &e) in out.iter_mut().zip(first.iter().chain(&ids)) {
        *o = e;
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Next visit's router applied to this visit's router input.
    Next,
    /// Router two visits ahead applied to this visit's router input.
    Next2,
    /// Pass p's selection at layer L predicts pass p+1 at L (ranks beyond 8 from the same router).
    Xpass,
    /// Pass 0's selection at layer L predicts pass 2 at L.
    P2,
    /// Previous token's selection at the same visit.
    Prev,
}

impl Kind {
    pub fn lead(self) -> usize {
        match self {
            Kind::Next => 1,
            Kind::Next2 => 2,
            Kind::Xpass => 12,
            Kind::P2 => 24,
            Kind::Prev => VISITS,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Kind::Next => "next",
            Kind::Next2 => "next2",
            Kind::Xpass => "xpass",
            Kind::P2 => "p2",
            Kind::Prev => "prev",
        }
    }
}

/// All traces flattened into one token stream, with the candidate lists precomputed.
pub struct Stream {
    pub actual: Vec<[u8; TOPK]>,
    /// Per (token, visit): [own router (actual top-8 first), next visit's router, router two ahead].
    lists: Vec<[[u8; RANKED]; 3]>,
    /// First token of a trace (no previous-token history).
    pub first: Vec<bool>,
    /// Decode step (after the prompt); metrics count only these.
    pub decode: Vec<bool>,
    /// Physical layers with a dead MoE (see `Routers::dead`).
    pub dead: [bool; LAYERS],
    /// Visits whose recomputed top-8 (from the f16 input) differs from the recorded selection.
    pub self_mismatch: usize,
}

impl Stream {
    pub fn tokens(&self) -> usize {
        self.first.len()
    }

    /// Append one trace; the router inputs are only needed here.
    pub fn push(&mut self, trace: &Trace, routers: &Routers, threads: usize) {
        self.dead = routers.dead;
        for (i, token) in trace.tokens.iter().enumerate() {
            self.first.push(i == 0);
            self.decode.push(i >= trace.prompt_tokens);
            self.actual.extend(token.visits.iter().map(|v| v.ids));
        }
        let visits: Vec<_> = trace.tokens.iter().flat_map(|t| &t.visits).collect();
        let chunk = visits.len().div_ceil(threads.max(1)).max(1);
        let lists: Vec<Vec<_>> = std::thread::scope(|scope| {
            let jobs: Vec<_> = visits
                .chunks(chunk)
                .enumerate()
                .map(|(c, part)| {
                    scope.spawn(move || {
                        part.iter()
                            .enumerate()
                            .map(|(i, visit)| {
                                let v = (c * chunk + i) % VISITS;
                                let x: Vec<f32> = visit.input.iter().map(|h| h.to_f32()).collect();
                                let own = routers.scores(layer_of_visit(v), &x);
                                let ahead = |d: usize| {
                                    if v + d < VISITS {
                                        rank(&routers.scores(layer_of_visit(v + d), &x), &[])
                                    } else {
                                        [0; RANKED]
                                    }
                                };
                                let mut a = rank(&own, &[])[..TOPK].to_vec();
                                let mut b = visit.ids.to_vec();
                                a.sort();
                                b.sort();
                                ([rank(&own, &visit.ids), ahead(1), ahead(2)], a != b)
                            })
                            .collect()
                    })
                })
                .collect();
            jobs.into_iter().map(|j| j.join().unwrap()).collect()
        });
        for (l, mismatch) in lists.into_iter().flatten() {
            self.lists.push(l);
            self.self_mismatch += mismatch as usize;
        }
    }

    pub fn empty() -> Self {
        Stream {
            actual: vec![],
            lists: vec![],
            first: vec![],
            decode: vec![],
            dead: [false; LAYERS],
            self_mismatch: 0,
        }
    }

    /// Visit `t` needs expert reads.
    pub fn live(&self, t: usize) -> bool {
        !self.dead[layer_of_visit(t)]
    }

    /// Ranked candidates of `kind` for visit `t` of token `n`, if the predictor applies there.
    /// `Next` after a dead visit (zero router input) uses the input two visits back, i.e. lead 2.
    pub fn predict(&self, kind: Kind, n: usize, t: usize) -> Option<&[u8; RANKED]> {
        let at = |n: usize, v: usize, which: usize| &self.lists[n * VISITS + v][which];
        match kind {
            Kind::Next if t >= 2 && !self.live(t - 1) => Some(at(n, t - 2, 2)),
            Kind::Next => (t >= 1).then(|| at(n, t - 1, 1)),
            Kind::Next2 => (t >= 2).then(|| at(n, t - 2, 2)),
            Kind::Xpass => (18..42).contains(&t).then(|| at(n, t - 12, 0)),
            Kind::P2 => (30..42).contains(&t).then(|| at(n, t - 24, 0)),
            Kind::Prev => (!self.first[n]).then(|| at(n - 1, t, 0)),
        }
    }

    /// Union of the top `k` of each component in priority order, truncated to `budget` ids.
    pub fn union(
        &self,
        parts: &[(Kind, usize)],
        budget: usize,
        n: usize,
        t: usize,
    ) -> Option<Vec<u8>> {
        let mut out = Vec::with_capacity(budget);
        let mut any = false;
        for &(kind, k) in parts {
            if let Some(list) = self.predict(kind, n, t) {
                any = true;
                for &e in &list[..k] {
                    if out.len() < budget && !out.contains(&e) {
                        out.push(e);
                    }
                }
            }
        }
        any.then_some(out)
    }
}

/// Visit classes for reporting.
pub const CLASSES: [&str; 8] = [
    "prelude", "pass0", "pass1", "pass2", "17->6", "17->18", "coda", "all",
];

pub fn class_of(t: usize) -> usize {
    match t {
        0..6 => 0,
        6..18 => 1,
        18 | 30 => 4,
        19..30 => 2,
        31..42 => 3,
        42 => 5,
        _ => 6,
    }
}

#[derive(Default, Clone, Copy)]
pub struct Score {
    pub targets: usize,
    pub predicted: usize,
    pub hits: usize,
    /// True experts not used in the previous `VISITS` visits, and how many of them were predicted.
    pub novel: usize,
    pub novel_hits: usize,
}

impl Score {
    pub fn recall(&self) -> f64 {
        self.hits as f64 / (self.targets * TOPK).max(1) as f64
    }
    pub fn precision(&self) -> f64 {
        self.hits as f64 / self.predicted.max(1) as f64
    }
    pub fn size(&self) -> f64 {
        self.predicted as f64 / self.targets.max(1) as f64
    }
    pub fn novel_recall(&self) -> f64 {
        self.novel_hits as f64 / self.novel.max(1) as f64
    }
}

/// Score a candidate source over decode tokens, per visit class (last entry = all).
pub fn evaluate(
    s: &Stream,
    mut candidates: impl FnMut(usize, usize) -> Option<Vec<u8>>,
) -> [Score; 8] {
    let mut out = [Score::default(); 8];
    let mut last_use = vec![u64::MAX; LAYERS * EXPERTS];
    for n in 0..s.tokens() {
        if s.first[n] {
            last_use.fill(u64::MAX);
        }
        for t in 0..VISITS {
            let g = (n * VISITS + t) as u64;
            let layer = layer_of_visit(t);
            let truth = &s.actual[n * VISITS + t];
            if s.decode[n]
                && s.live(t)
                && let Some(c) = candidates(n, t)
            {
                for class in [class_of(t), 7] {
                    let o = &mut out[class];
                    o.targets += 1;
                    o.predicted += c.len();
                    for e in truth {
                        let hit = c.contains(e);
                        let lu = last_use[layer * EXPERTS + *e as usize];
                        let novel = lu == u64::MAX || g - lu > VISITS as u64;
                        o.hits += hit as usize;
                        o.novel += novel as usize;
                        o.novel_hits += (novel && hit) as usize;
                    }
                }
            }
            for e in truth {
                last_use[layer * EXPERTS + *e as usize] = g;
            }
        }
    }
    out
}
