use super::{
    Activations, Pool, Rows, TILE, emit,
    project::{Aligned, Projection, project},
};
use crate::{
    reference::Trace,
    weights::{ACTIVE, EXPERTS, FF, HIDDEN, Layer, PHYSICAL, Weights},
};
use anyhow::Result;
use inkling_kernels::{
    Matrix,
    fast::{self as simd, Input, PANEL, Q8},
};
use inkling_les::{Cache, Key, Lease, Priority, Status, Ticket};
use std::sync::Mutex;

/// Expert weights streamed through an LES slot cache instead of the mapped file.
pub struct Experts {
    pub(super) cache: Cache,
    /// Next-visit prefetch: at most `PREFETCH` speculative reads per decode visit.
    pub(super) prefetch: bool,
    /// Most demand requests one wave may pin, per physical layer (its class's slots minus headroom).
    pub(super) wave: [usize; PHYSICAL],
    pub(super) class: [usize; PHYSICAL],
    pub(super) wave_lock: Vec<Mutex<()>>,
}

const PREFETCH: usize = 2;

/// Demand work of one wave: leased experts not yet computed, and reads still pending.
struct Work {
    ready: Vec<(usize, Lease)>,
    pending: Vec<(usize, Ticket)>,
    error: Option<anyhow::Error>,
}

pub(super) struct Scratch {
    gate_up: Vec<Aligned<[f32; 2 * FF]>>,
    activations: Vec<Q8>,
    intermediate: Aligned<[f32; FF]>,
}

impl Scratch {
    pub fn new() -> Self {
        Self {
            gate_up: vec![Aligned([0.; 2 * FF]); TILE],
            activations: (0..TILE).map(|_| Q8::ZERO).collect(),
            intermediate: Aligned([0.; FF]),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Route {
    expert: usize,
    weight: f32,
}

struct Bucket {
    slots: [usize; TILE],
    len: usize,
}

pub(super) struct Moe {
    router: Vec<[f32; EXPERTS]>,
    next_router: Vec<[f32; EXPERTS]>,
    routes: Vec<[Route; ACTIVE]>,
    experts: Vec<[f32; HIDDEN]>,
    buckets: Vec<Bucket>,
}

impl Moe {
    pub fn new() -> Self {
        Self {
            router: vec![[0.; EXPERTS]; TILE],
            next_router: vec![[0.; EXPERTS]; TILE],
            routes: vec![[Route::default(); ACTIVE]; TILE],
            experts: vec![[0.; HIDDEN]; ACTIVE * TILE],
            buckets: (0..EXPERTS)
                .map(|_| Bucket {
                    slots: [0; TILE],
                    len: 0,
                })
                .collect(),
        }
    }

    pub fn run(
        &mut self,
        pool: &Pool<Scratch>,
        weights: &Weights<'_>,
        layer: &Layer<'_>,
        physical: usize,
        next: Option<(usize, &Layer<'_>)>,
        experts: Option<&Experts>,
        input: &mut Activations<HIDDEN>,
        output: &mut [[f32; HIDDEN]],
        batched: bool,
        tracked: bool,
        verify: bool,
        slot: usize,
        trace: &mut Option<&mut Trace<'_>>,
    ) -> Result<usize> {
        let len = output.len();
        let lookahead =
            next.filter(|_| experts.is_some_and(|e| e.prefetch) && (len == 1 || verify));
        match lookahead {
            Some((_, next_layer)) => {
                input.prepare(len, &[layer.router, layer.expert_up, next_layer.router])
            }
            _ => input.prepare(len, &[layer.router, layer.expert_up]),
        }
        project(
            pool,
            &[Projection::new(layer.router, input, &mut self.router, len)],
            len,
            batched,
        );
        emit(trace, "ffn_moe_logits", Some(slot), &self.router[len - 1]);
        let captured = (slot == 0 && trace.is_some()).then(|| {
            std::array::from_fn::<_, ACTIVE, _>(|_| Mutex::new(None::<(Vec<f32>, Vec<f32>)>))
        });
        for bucket in &mut self.buckets {
            bucket.len = 0;
        }
        for (token, (logits, routes)) in self.router[..len]
            .iter_mut()
            .zip(&mut self.routes)
            .enumerate()
        {
            *routes = route(logits, layer.router_bias, weights.route_scale);
            for (rank, route) in routes.iter().enumerate() {
                let bucket = &mut self.buckets[route.expert];
                bucket.slots[bucket.len] = token * ACTIVE + rank;
                bucket.len += 1;
            }
        }

        // Assign complete experts before submission. Longest buckets first
        // keep worker loads close when many tokens choose the same expert.
        let mut order: [usize; EXPERTS] = std::array::from_fn(|i| i);
        order.sort_unstable_by_key(|&i| std::cmp::Reverse(self.buckets[i].len));
        let (assigned, active) = assign_experts(&order, &self.buckets, pool.cpus().len());

        let dest = Rows::new(&mut self.experts);
        let indices: [usize; TILE] = std::array::from_fn(|i| i);
        // `first_*` index the expert's rows inside `up`/`down`: the whole 3D tensor when mapped,
        // or one cache slot. The kernels see the same bytes either way, so results are identical.
        let compute = |scratch: &mut Scratch,
                       expert: usize,
                       up: Matrix<'_>,
                       first_up: usize,
                       down: Matrix<'_>,
                       first_down: usize| {
            let bucket = &self.buckets[expert];
            let tokens = &bucket.slots[..bucket.len];
            let gu = Rows::aligned(&mut scratch.gate_up);
            let source: [Input<'_>; TILE] = std::array::from_fn(|i| {
                tokens.get(i).map_or(Input::F32(&[]), |&slot| {
                    input.input(layer.expert_up.kind(), slot / ACTIVE)
                })
            });
            let block = if tokens.len() <= PANEL { 2 * FF } else { 128 };
            for start in (0..2 * FF).step_by(block) {
                let range = start..(start + block).min(2 * FF);
                // SAFETY: this matrix is private to the worker.
                unsafe {
                    gu.apply(
                        up,
                        first_up,
                        range,
                        &indices[..tokens.len()],
                        &source[..tokens.len()],
                        batched,
                    )
                };
            }
            let up_scale = layer.up_scale.map_or(1., |scales| scales[expert]);
            for (i, &route_slot) in tokens.iter().enumerate() {
                simd::situ(
                    &scratch.gate_up[i].0,
                    &mut scratch.intermediate.0,
                    up_scale,
                    weights.situ_beta,
                    weights.situ_linear,
                );
                scratch.activations[i].quantize(&scratch.intermediate.0);
                if let Some(captured) = &captured
                    && route_slot / ACTIVE == len - 1
                {
                    let gate_up = scratch.gate_up[i].0.iter().map(|&v| v * up_scale).collect();
                    *captured[route_slot % ACTIVE].lock().unwrap() =
                        Some((gate_up, scratch.intermediate.0.to_vec()));
                }
            }
            let activations: [Input<'_>; TILE] =
                std::array::from_fn(|i| Input::Q8(&scratch.activations[i]));
            let block = if tokens.len() <= PANEL { HIDDEN } else { 128 };
            for start in (0..HIDDEN).step_by(block) {
                let range = start..(start + block).min(HIDDEN);
                // SAFETY: (token, rank) belongs to exactly one expert
                // bucket, and each bucket runs on exactly one worker.
                unsafe {
                    dest.apply(
                        down,
                        first_down,
                        range,
                        tokens,
                        &activations[..tokens.len()],
                        batched,
                    )
                };
            }
        };
        match experts {
            None => pool.run(|worker, _, scratch| {
                for &expert in &order[..active] {
                    if assigned[expert] == worker {
                        let (up, down) = (layer.expert_up, layer.expert_down);
                        compute(scratch, expert, up, expert * 2 * FF, down, expert * HIDDEN);
                    }
                }
            }),
            Some(experts) => {
                let mut predicted = match lookahead {
                    Some((next_physical, next_layer)) => {
                        project(
                            pool,
                            &[Projection::new(
                                next_layer.router,
                                input,
                                &mut self.next_router,
                                len,
                            )],
                            len,
                            batched,
                        );
                        let mut votes = [0u8; EXPERTS];
                        let mut first = [usize::MAX; EXPERTS];
                        for (token, logits) in self.next_router[..len].iter_mut().enumerate() {
                            for (rank, r) in
                                route(logits, next_layer.router_bias, weights.route_scale)
                                    .into_iter()
                                    .enumerate()
                            {
                                votes[r.expert] += 1;
                                first[r.expert] = first[r.expert].min(token * ACTIVE + rank);
                            }
                        }
                        let mut union: Vec<_> = (0..EXPERTS).filter(|&i| votes[i] != 0).collect();
                        union.sort_unstable_by_key(|&i| (std::cmp::Reverse(votes[i]), first[i]));
                        Some(
                            union
                                .into_iter()
                                .map(|i| Key::new(next_physical, i))
                                .collect(),
                        )
                    }
                    _ => None,
                };
                // Tickets are acquired before entering the worker pool. Bound
                // all concurrent waves in this class through lease release.
                let _guard = experts.wave_lock[experts.class[physical]].lock().unwrap();
                for wave in order[..active].chunks(experts.wave[physical]) {
                    stream(
                        pool,
                        &experts.cache,
                        physical,
                        wave,
                        &mut predicted,
                        tracked,
                        |scratch, expert, lease| {
                            let [up, down] = lease.parts();
                            compute(
                                scratch,
                                expert,
                                layer.expert_up.with_bytes(up),
                                0,
                                layer.expert_down.with_bytes(down),
                                0,
                            );
                        },
                    )?;
                }
            }
        }

        if let Some(captured) = captured {
            let mut gate_up = Vec::with_capacity(ACTIVE * 2 * FF);
            let mut activations = Vec::with_capacity(ACTIVE * FF);
            let mut down = Vec::with_capacity(ACTIVE * HIDDEN);
            let routes = self.routes[len - 1];
            for (rank, capture) in captured.into_iter().enumerate() {
                let (gu, a) = capture.into_inner().unwrap().unwrap();
                gate_up.extend(gu);
                activations.extend(a);
                let scale = layer
                    .down_scale
                    .map_or(1., |scales| scales[routes[rank].expert]);
                down.extend(
                    self.experts[(len - 1) * ACTIVE + rank]
                        .iter()
                        .map(|&v| v * scale),
                );
            }
            emit(trace, "ffn_moe_gate_up", Some(slot), &gate_up);
            emit(trace, "ffn_moe_situ", Some(slot), &activations);
            emit(trace, "ffn_moe_down", Some(slot), &down);
            emit(
                trace,
                "ffn_moe_weights_scaled",
                Some(slot),
                &routes.map(|r| r.weight),
            );
        }

        for (token, out) in output.iter_mut().enumerate() {
            out.fill(0.);
            for (rank, route) in self.routes[token].iter().enumerate() {
                let scale = layer.down_scale.map_or(1., |scales| scales[route.expert]);
                let values = &self.experts[token * ACTIVE + rank];
                for (out, &x) in out.iter_mut().zip(values) {
                    *out += (x * scale) * route.weight;
                }
            }
        }
        Ok(active)
    }

    pub fn routed(&self, token: usize) -> [u8; ACTIVE] {
        self.routes[token].map(|route| route.expert as u8)
    }
}

/// Computes one wave of experts as their reads land: request all on demand, compute the ready ones
/// first, then whichever pending read completes next. One worker at a time waits on the cache while the
/// others compute. Demand tickets release their pins when their wave ends. When no
/// demand read is outstanding, issues up to `PREFETCH` reads of the predicted next visit (once).
fn stream(
    pool: &Pool<Scratch>,
    cache: &Cache,
    physical: usize,
    wave: &[usize],
    predicted: &mut Option<Vec<Key>>,
    tracked: bool,
    compute: impl Fn(&mut Scratch, usize, &Lease) + Sync,
) -> Result<()> {
    let mut requested = Vec::with_capacity(wave.len());
    for &expert in wave {
        let key = Key::new(physical, expert);
        let ticket = if tracked {
            cache.demand(key)?
        } else {
            cache.demand_untracked(key)?
        };
        requested.push((expert, ticket));
    }
    let mut ready = Vec::with_capacity(requested.len());
    let mut pending = Vec::new();
    for (expert, ticket) in requested {
        match cache.try_collect(&ticket) {
            Some(lease) => ready.push((expert, lease)),
            None => pending.push((expert, ticket)),
        }
    }
    // `pop` takes the longest buckets first.
    ready.reverse();
    let prefetch = Mutex::new(predicted.take());
    let issue = || {
        let Some(keys) = prefetch.lock().unwrap().take() else {
            return;
        };
        let mut issued = 0;
        for key in keys {
            match cache.request(key, Priority::Speculative) {
                Ok(Status::Ready) => {}
                Ok(Status::InFlight) => issued += 1,
                Ok(Status::Rejected) | Err(_) => break,
            }
            if issued == PREFETCH {
                break;
            }
        }
    };
    if pending.is_empty() {
        issue();
    }
    let work = Mutex::new(Work {
        ready,
        pending,
        error: None,
    });
    pool.run(|_, _, scratch| {
        loop {
            let (expert, lease) = {
                let mut w = work.lock().unwrap();
                if let Some(item) = w.ready.pop() {
                    item
                } else if w.pending.is_empty() {
                    break;
                } else {
                    let tickets: Vec<_> = w.pending.iter().map(|p| &p.1).collect();
                    match cache.wait_any(&tickets) {
                        Ok((key, lease)) => {
                            let i = w.pending.iter().position(|p| p.1.key() == key).unwrap();
                            let (expert, _) = w.pending.swap_remove(i);
                            if w.pending.is_empty() {
                                issue();
                            }
                            (expert, lease)
                        }
                        Err(error) => {
                            w.pending.clear();
                            w.error.get_or_insert(error);
                            break;
                        }
                    }
                }
            };
            compute(scratch, expert, &lease);
        }
    });
    // A failed wave never reaches `issue`; keep the prediction for the next wave.
    *predicted = prefetch.into_inner().unwrap();
    work.into_inner().unwrap().error.map_or(Ok(()), Err)
}

fn assign_experts(
    order: &[usize; EXPERTS],
    buckets: &[Bucket],
    workers: usize,
) -> ([usize; EXPERTS], usize) {
    let worker_count = workers.min(EXPERTS);
    let mut load = [0; EXPERTS];
    let mut assigned = [0; EXPERTS];
    let mut active = 0;
    for &expert in order {
        let count = buckets[expert].len;
        if count == 0 {
            break;
        }
        let worker = (0..worker_count).min_by_key(|&i| load[i]).unwrap();
        load[worker] += count + 2;
        assigned[expert] = worker;
        active += 1;
    }
    (assigned, active)
}

fn route(logits: &mut [f32; EXPERTS], bias: Option<&[f32]>, scale: f32) -> [Route; ACTIVE] {
    simd::sigmoid(logits);
    let mut best = [(usize::MAX, f32::NEG_INFINITY); ACTIVE];
    for (expert, &prob) in logits.iter().enumerate() {
        let score = prob + bias.map_or(0., |b| b[expert]);
        if let Some(rank) = best
            .iter()
            .position(|&(id, s)| id == usize::MAX || score.total_cmp(&s).is_gt())
        {
            best[rank..].rotate_right(1);
            best[rank] = (expert, score);
        }
    }
    let sum = best
        .iter()
        .map(|&(expert, _)| f64::from(logits[expert]))
        .sum::<f64>() as f32
        + 1e-20;
    best.map(|(expert, _)| Route {
        expert,
        weight: (logits[expert] / sum) * scale,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_expert_wave_can_use_a_pool_larger_than_the_expert_count() {
        let moe = Moe::new();
        let mut buckets = moe.buckets;
        for bucket in &mut buckets {
            bucket.len = 1;
        }
        let order = std::array::from_fn(|i| i);
        assert_eq!(
            assign_experts(&order, &buckets, EXPERTS + 1),
            (order, EXPERTS)
        );
    }
}
