//! Single-sequence scalar inference for the modern Inkling-2-Mini graph.
use crate::weights;

use anyhow::{Result, ensure};
use inkling_gguf::Gguf;
use inkling_kernels::dot_f32;
use inkling_kv::{KeyQuery, QUERIES_PER_HEAD, SlotCache, ValueHead, page_bytes};
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::collections::VecDeque;
use weights::*;

pub use inkling_kernels::Math;
pub use inkling_kv::CacheType;
pub use weights::VOCAB;

const KV_BUDGET: usize = 5 * 1024 * 1024 * 1024;

pub struct Model<'a> {
    weights: Weights<'a>,
    workers: ThreadPool,
    math: Math,
    cache_types: [CacheType; 2],
    context: usize,
}

impl<'a> Model<'a> {
    pub fn bind(gguf: &'a Gguf, threads: usize, math: Math) -> Result<Self> {
        let ty = if math == Math::F32 {
            CacheType::F32
        } else {
            CacheType::F16
        };
        Self::bind_with_cache(gguf, threads, math, ty, ty)
    }

    pub fn bind_with_cache(
        gguf: &'a Gguf,
        threads: usize,
        math: Math,
        k: CacheType,
        v: CacheType,
    ) -> Result<Self> {
        ensure!(threads > 0, "thread count must be positive");
        let weights = Weights::bind(gguf)?;
        ensure!(
            !weights.packed,
            "the reference engine needs the unpacked GGUF, not an LES-packed file"
        );
        let mut context = inkling_kv::max_context(KV_BUDGET, k, v).min(weights.context);
        if !page_bytes(context, k, v).is_some_and(|bytes| bytes <= KV_BUDGET) {
            context -= context % inkling_kv::PAGE_ROWS;
        }
        ensure!(context > 0, "reference context must be positive");
        Ok(Self {
            weights,
            workers: ThreadPoolBuilder::new().num_threads(threads).build()?,
            math,
            cache_types: [k, v],
            context,
        })
    }

    pub fn context(&self) -> usize {
        self.context
    }

    pub fn sequence(&self, prefill_tokens: usize) -> Sequence<'_, 'a> {
        Sequence {
            model: self,
            position: 0,
            prefill_tokens,
            state: (0..SLOTS)
                .map(|slot| {
                    let physical = if slot < PHYSICAL {
                        slot
                    } else {
                        CORE_START + (slot - PHYSICAL) % (CORE_END - CORE_START)
                    };
                    let sliding = self.weights.layers[physical].dynamic_taps.is_none();
                    let [k, v] = self.cache_types;
                    Slot::new(SlotCache::new(k, v, sliding))
                })
                .collect(),
        }
    }
}

pub type Trace<'a> = dyn FnMut(&str, Option<usize>, &[f32]) + Send + 'a;

pub struct Sequence<'m, 'a> {
    model: &'m Model<'a>,
    position: usize,
    prefill_tokens: usize,
    state: Vec<Slot>,
}

enum Input<'a> {
    Token(u32),
    Embedding(&'a [f32]),
}

impl Sequence<'_, '_> {
    /// Update every visit's state for one token. Compute the vocabulary
    /// projection only when the caller needs logits, including on the last
    /// prompt token.
    pub fn step<'t>(
        &mut self,
        id: u32,
        logits: bool,
        trace: Option<&'t mut Trace<'t>>,
    ) -> Result<Option<Vec<f32>>> {
        ensure!(
            (id as usize) < VOCAB,
            "token ID {id} is outside the vocabulary"
        );
        self.step_input(Input::Token(id), logits, trace)
    }

    /// Advance the same causal sequence by one projected image row. Raw
    /// embeddings bypass the token lookup and its RMS normalization.
    pub fn step_embedding<'t>(
        &mut self,
        row: &[f32],
        logits: bool,
        trace: Option<&'t mut Trace<'t>>,
    ) -> Result<Option<Vec<f32>>> {
        ensure!(
            row.len() == HIDDEN,
            "expected an embedding row of width {HIDDEN}"
        );
        self.step_input(Input::Embedding(row), logits, trace)
    }

    /// Steps every prompt row in order and returns the last row's logits.
    pub fn prefill_inputs<'t>(
        &mut self,
        inputs: &[crate::Input<'_>],
        trace: Option<&'t mut Trace<'t>>,
    ) -> Result<Vec<f32>> {
        let total = inputs.iter().map(crate::Input::len).sum::<usize>();
        ensure!(total > 0, "prefill requires at least one token");
        let mut trace = trace;
        let mut logits = None;
        for (i, row) in inputs.iter().flat_map(|input| input.rows()).enumerate() {
            let last = i + 1 == total;
            let trace = if last { trace.take() } else { None };
            logits = match row {
                crate::Row::Token(id) => self.step(id, last, trace)?,
                crate::Row::Embedding(row) => self.step_embedding(row, last, trace)?,
            };
        }
        Ok(logits.unwrap())
    }

    fn step_input<'t>(
        &mut self,
        input: Input<'_>,
        logits: bool,
        trace: Option<&'t mut Trace<'t>>,
    ) -> Result<Option<Vec<f32>>> {
        let model = self.model;
        ensure!(
            self.position < model.weights.context,
            "model context is full"
        );
        let [k, v] = model.cache_types;
        ensure!(
            self.position < model.context
                && page_bytes(self.position + 1, k, v).is_some_and(|bytes| bytes <= KV_BUDGET),
            "reference KV cache would exceed 5 GiB"
        );
        Ok(model.workers.install(|| self.forward(input, logits, trace)))
    }

    fn forward<'t>(
        &mut self,
        input: Input<'_>,
        logits: bool,
        trace: Option<&'t mut Trace<'t>>,
    ) -> Option<Vec<f32>> {
        let weights = &self.model.weights;
        let mut graph = TokenGraph {
            weights,
            math: if self.model.math == Math::Ggml
                && self.prefill_tokens > 1
                && self.position < self.prefill_tokens
            {
                Math::GgmlBatch
            } else {
                self.model.math
            },
            position: self.position,
            trace,
        };
        let mut cur = match input {
            Input::Token(id) => {
                let mut row = weights.embedding.row(id as usize);
                norm(&mut row, Some(weights.embedding_norm), weights.epsilon);
                row
            }
            Input::Embedding(row) => row.to_vec(),
        };
        let mut blocks = Vec::new();

        for p in 0..CORE_START {
            cur = graph.layer(p, p, cur, &mut blocks, None, &mut self.state[p]);
        }
        let prelude = cur.clone();
        let prelude_blocks = blocks.clone();
        for pass in 0..PASSES {
            let previous = (pass != 0).then(|| {
                let previous_blocks = std::mem::replace(&mut blocks, prelude_blocks.clone());
                let previous_out = std::mem::replace(&mut cur, prelude.clone());
                (previous_blocks, previous_out)
            });
            for p in CORE_START..CORE_END {
                let slot = if pass == 0 {
                    p
                } else {
                    PHYSICAL + (pass - 1) * (CORE_END - CORE_START) + p - CORE_START
                };
                let messages = previous.as_ref().map(|(old_blocks, old_out)| {
                    let loop_weights = weights.layers[p].loop_weights.as_ref().unwrap();
                    let bank = &old_blocks[prelude_blocks.len() + 1..];
                    mix(bank, old_out, loop_weights.queries, graph.math)
                });
                cur = graph.layer(
                    p,
                    slot,
                    cur,
                    &mut blocks,
                    messages.as_deref(),
                    &mut self.state[slot],
                );
            }
        }
        for p in CORE_END..PHYSICAL {
            cur = graph.layer(p, p, cur, &mut blocks, None, &mut self.state[p]);
        }
        self.position += 1;
        logits.then(|| {
            let mut output = mix_one(&blocks, &cur, weights.output_query, graph.math);
            norm(&mut output, Some(weights.output_norm), weights.epsilon);
            graph.emit("result_norm", None, &output);
            let mut output = weights.output.mul_rows(&output, 0, VOCAB, graph.math);
            for x in &mut output {
                *x = softcap(*x, weights.softcap);
            }
            output
        })
    }
}

struct TokenGraph<'w, 'a, 't> {
    weights: &'w Weights<'a>,
    math: Math,
    position: usize,
    trace: Option<&'t mut Trace<'t>>,
}

impl TokenGraph<'_, '_, '_> {
    fn emit(&mut self, name: &str, slot: Option<usize>, values: &[f32]) {
        if let Some(trace) = &mut self.trace {
            trace(name, slot, values);
        }
    }

    fn layer(
        &mut self,
        physical: usize,
        slot: usize,
        cur: Vec<f32>,
        blocks: &mut Vec<Vec<f32>>,
        messages: Option<&[Vec<f32>]>,
        state: &mut Slot,
    ) -> Vec<f32> {
        let layer = &self.weights.layers[physical];
        let mut attention = self.attention(layer, slot, &cur, blocks, messages, state);
        self.emit("attn_out", Some(slot), &attention);
        if physical.is_multiple_of(BLOCK) {
            blocks.push(cur);
        } else {
            add(&mut attention, &cur);
        }
        let mut input = mix_one(blocks, &attention, layer.ffn_query, self.math);
        if let Some(messages) = messages {
            let ctrl = &layer.loop_weights.as_ref().unwrap().controllers[3];
            self.control(&mut input, &messages[3], ctrl);
        }
        norm(&mut input, Some(layer.ffn_norm), self.weights.epsilon);
        let ffn = self.moe(layer, slot, &input);
        let ffn = state.ffn_conv.apply(ffn, layer.ffn_conv, None);
        self.emit("ffn_out", Some(slot), &ffn);
        add(&mut attention, &ffn);
        self.emit("l_out", Some(slot), &attention);
        attention
    }

    fn attention(
        &mut self,
        layer: &Layer<'_>,
        slot: usize,
        cur: &[f32],
        blocks: &[Vec<f32>],
        messages: Option<&[Vec<f32>]>,
        state: &mut Slot,
    ) -> Vec<f32> {
        let mixed = match layer.attn_query {
            Some(query) => mix(blocks, cur, query, self.math),
            None => vec![cur.to_vec()],
        };
        let inputs: [Vec<_>; 3] = std::array::from_fn(|i| {
            let mut input = mixed[i % mixed.len()].clone();
            if let Some(messages) = messages {
                let ctrl = &layer.loop_weights.as_ref().unwrap().controllers[i];
                self.control(&mut input, &messages[i], ctrl);
            }
            norm(&mut input, Some(layer.attn_norm[i]), self.weights.epsilon);
            input
        });
        let [qin, kin, vin] = &inputs;
        let mut q = layer.q.mul(qin, self.math);
        let mut relative = layer.relative.mul(qin, self.math);
        let dynamic = layer
            .dynamic_taps
            .map(|[k, v]| [k.mul(kin, self.math), v.mul(vin, self.math)]);
        let mut k = state.k_conv.apply(
            layer.k.mul(kin, self.math),
            layer.k_conv,
            dynamic.as_ref().map(|x| x[0].as_slice()),
        );
        let mut v = state.v_conv.apply(
            layer.v.mul(vin, self.math),
            layer.v_conv,
            dynamic.as_ref().map(|x| x[1].as_slice()),
        );
        clip(&mut q, Some(layer.q_clip), HEAD_DIM, self.weights.qk_clip);
        clip(&mut k, None, HEAD_DIM, self.weights.qk_clip);
        clip(
            &mut relative,
            Some(layer.rel_clip),
            REL,
            self.weights.rel_clip,
        );
        for head in v.chunks_exact_mut(HEAD_DIM) {
            norm(head, None, self.weights.epsilon);
        }
        if dynamic.is_some() {
            let tau = 1.
                + self.weights.log_alpha
                    * (((self.position + 1) as f32 / self.weights.log_floor).max(1.)).ln();
            for x in q.iter_mut().chain(&mut relative) {
                *x *= tau;
            }
        }

        self.emit("Qcur", Some(slot), &q);
        self.emit("Kcur", Some(slot), &k);
        self.emit("Vcur", Some(slot), &v);
        self.emit("Rcur", Some(slot), &relative);
        state.kv.push(
            k.as_slice().try_into().unwrap(),
            v.as_slice().try_into().unwrap(),
        );
        let sinks = layer.sink.mul(qin, self.math);
        let gate = layer.gate.mul(qin, self.math);
        let mut attn = vec![0.; HEADS * HEAD_DIM];
        let (out_heads, _) = attn.as_chunks_mut::<HEAD_DIM>();
        let (out_groups, _) = out_heads.as_chunks_mut::<QUERIES_PER_HEAD>();
        let (q_heads, _) = q.as_chunks::<HEAD_DIM>();
        let (q_groups, _) = q_heads.as_chunks::<QUERIES_PER_HEAD>();
        for (head, (out, q)) in out_groups.iter_mut().zip(q_groups).enumerate() {
            let first = head * QUERIES_PER_HEAD;
            let relative = &relative[first * REL..][..QUERIES_PER_HEAD * REL];
            let k_type = state.kv.key_type();
            let keys = KeyQuery::new(k_type, head, q);
            let values = ValueHead::new(state.kv.value_type(), head);

            // Online softmax with a zero-logit sink whose value is zero.
            let mut maximum = [f32::NEG_INFINITY; QUERIES_PER_HEAD];
            let mut sum = [0.0_f32; QUERIES_PER_HEAD];
            for (distance, (key, value)) in state.kv.rows().enumerate() {
                let distance = state.kv.len() - 1 - distance;
                let products = if self.math == Math::F32 && k_type == CacheType::F32 {
                    let mut decoded = [0.0; HEAD_DIM];
                    k_type.decode_head(key, head, &mut decoded);
                    q.each_ref().map(|q| dot_f32(q, &decoded, Math::F32))
                } else {
                    keys.dot(key)
                };
                let mut rescales = [0.0; QUERIES_PER_HEAD];
                let mut weights = [0.0; QUERIES_PER_HEAD];
                for i in 0..QUERIES_PER_HEAD {
                    let bias = if distance < WINDOW {
                        dot_f32(
                            &relative[i * REL..][..REL],
                            &layer.rel_bias[distance * REL..][..REL],
                            Math::F32,
                        )
                    } else {
                        0.0
                    };
                    let score =
                        products[i] * (1. / (HEAD_DIM as f32).sqrt()) + (bias - sinks[first + i]);
                    let new_maximum = maximum[i].max(score);
                    let rescale = (maximum[i] - new_maximum).exp();
                    let weight = (score - new_maximum).exp();
                    rescales[i] = rescale;
                    weights[i] = weight;
                    sum[i] = sum[i].mul_add(rescale, weight);
                    maximum[i] = new_maximum;
                }
                values.accumulate(value, rescales, weights, out);
            }
            for (i, output) in out.iter_mut().enumerate() {
                let sink_max = maximum[i].max(0.0);
                let rescale = (maximum[i] - sink_max).exp();
                let divisor = sum[i] * rescale + (-sink_max).exp();
                let inverse = 1. / divisor;
                for o in output {
                    *o = (*o * rescale) * inverse;
                }
            }
        }
        self.emit("kqv_out", Some(slot), &attn);
        for (o, g) in attn.iter_mut().zip(gate) {
            *o *= sigmoid(g);
        }
        state
            .attn_conv
            .apply(layer.output.mul(&attn, self.math), layer.attn_conv, None)
    }

    fn control(&self, input: &mut [f32], message: &[f32], ctrl: &Controller<'_>) {
        let mut joined = [input as &[f32], message].concat();
        for state in joined.chunks_exact_mut(HIDDEN) {
            norm(state, None, 1e-6);
        }
        let down = ctrl.down.mul(&joined, self.math);
        let gain = ctrl.gain.mul(&down, self.math);
        let forget = ctrl.forget.mul(&down, self.math);
        for (((x, &m), g), f) in input.iter_mut().zip(message).zip(gain).zip(forget) {
            *x = (*x - f.tanh() * *x) + g.tanh() * m;
        }
    }

    fn moe(&mut self, layer: &Layer<'_>, slot: usize, input: &[f32]) -> Vec<f32> {
        let logits = layer.router.mul(input, self.math);
        self.emit("ffn_moe_logits", Some(slot), &logits);
        let prob: Vec<_> = logits.into_iter().map(sigmoid).collect();
        let mut ranked: Vec<_> = prob
            .iter()
            .enumerate()
            .map(|(id, &p)| {
                let bias = layer.router_bias.map_or(0., |b| b[id]);
                (id, p + bias)
            })
            .collect();
        ranked.sort_unstable_by(|&(id_a, a), &(id_b, b)| b.total_cmp(&a).then(id_a.cmp(&id_b)));
        let selected = &ranked[..ACTIVE];
        let total = selected
            .iter()
            .map(|&(id, _)| f64::from(prob[id]))
            .sum::<f64>() as f32
            + 1e-20;
        if self.trace.is_some() {
            // Routing record: router input, then top-8 ids (as f32) and weights in rank order.
            let ids = selected.iter().map(|&(id, _)| id as f32);
            let w = selected
                .iter()
                .map(|&(id, _)| prob[id] / total * self.weights.route_scale);
            let route: Vec<_> = input.iter().copied().chain(ids).chain(w).collect();
            self.emit("ffn_moe_route", Some(slot), &route);
        }
        let mut out = vec![0.; HIDDEN];
        let trace_experts = slot == 0 && self.trace.is_some();
        let mut trace_gu = Vec::new();
        let mut trace_situ = Vec::new();
        let mut trace_down = Vec::new();
        let mut trace_weights = Vec::new();
        for &(id, _) in selected {
            let scale = layer.up_scale.map_or(1., |s| s[id]);
            let gu = layer
                .expert_up
                .mul_rows(input, id * 2 * FF, 2 * FF, self.math);
            let activations: Vec<_> = gu[..FF]
                .iter()
                .zip(&gu[FF..])
                .map(|(&g, &u)| {
                    let gate = scale * g;
                    let up = scale * u;
                    (softcap(gate, self.weights.situ_beta) * sigmoid(gate))
                        * softcap(up, self.weights.situ_linear)
                })
                .collect();
            let scale = layer.down_scale.map_or(1., |s| s[id]);
            let weight = (prob[id] / total) * self.weights.route_scale;
            let values = layer
                .expert_down
                .mul_rows(&activations, id * HIDDEN, HIDDEN, self.math);
            if trace_experts {
                trace_gu.extend(
                    gu.into_iter()
                        .map(|x| x * layer.up_scale.map_or(1., |s| s[id])),
                );
                trace_situ.extend(activations);
                trace_down.extend(values.iter().map(|x| x * scale));
                trace_weights.push(weight);
            }
            for (o, x) in out.iter_mut().zip(values) {
                *o += (x * scale) * weight;
            }
        }
        if trace_experts {
            self.emit("ffn_moe_gate_up", Some(slot), &trace_gu);
            self.emit("ffn_moe_situ", Some(slot), &trace_situ);
            self.emit("ffn_moe_down", Some(slot), &trace_down);
            self.emit("ffn_moe_weights_scaled", Some(slot), &trace_weights);
        }
        out
    }
}

struct Slot {
    kv: SlotCache,
    k_conv: Conv,
    v_conv: Conv,
    attn_conv: Conv,
    ffn_conv: Conv,
}

impl Slot {
    fn new(kv: SlotCache) -> Self {
        Self {
            kv,
            k_conv: Conv::default(),
            v_conv: Conv::default(),
            attn_conv: Conv::default(),
            ffn_conv: Conv::default(),
        }
    }
}

#[derive(Default)]
struct Conv {
    history: VecDeque<Vec<f32>>,
}

impl Conv {
    fn apply(&mut self, raw: Vec<f32>, weights: &[f32], dynamic: Option<&[f32]>) -> Vec<f32> {
        let divisor = (1. + (if dynamic.is_some() { 2. } else { 1. }) * TAPS as f32).sqrt();
        let output = raw
            .iter()
            .enumerate()
            .map(|(channel, &current)| {
                let past = |lag: usize| {
                    if lag == 0 {
                        current
                    } else {
                        self.history
                            .len()
                            .checked_sub(lag)
                            .map_or(0., |i| self.history[i][channel])
                    }
                };
                let taps = &weights[channel * TAPS..][..TAPS];
                let mut sum = taps
                    .iter()
                    .enumerate()
                    .map(|(i, &tap)| tap * past(TAPS - 1 - i))
                    .sum::<f32>();
                if let Some(dyn_taps) = dynamic {
                    let head = channel / HEAD_DIM;
                    for (lag, &tap) in dyn_taps[head * TAPS..][..TAPS].iter().enumerate() {
                        sum += tap * past(lag);
                    }
                }
                (current + sum) * (1. / divisor)
            })
            .collect();
        if self.history.len() == TAPS - 1 {
            self.history.pop_front();
        }
        self.history.push_back(raw);
        output
    }
}

fn mix(blocks: &[Vec<f32>], cur: &[f32], queries: &[f32], math: Math) -> Vec<Vec<f32>> {
    let normalized: Vec<_> = blocks
        .iter()
        .rev()
        .map(Vec::as_slice)
        .chain([cur])
        .map(|slice| {
            let mut state = slice.to_vec();
            norm(&mut state, None, 1e-6);
            state
        })
        .collect();
    let query_math = match math {
        Math::F32 => Math::F32,
        _ if normalized.len().is_multiple_of(4) && queries.len() > HIDDEN => Math::GgmlBatch,
        _ => Math::Ggml,
    };
    // The message mix has four output rows and two states, so its
    // second matmul takes the CPU's packed F32 path. Products occupy
    // separate lanes and are added after multiplication.
    let packed_output = queries.len() == 4 * HIDDEN;
    queries
        .chunks_exact(HIDDEN)
        .map(|query| {
            let mut scores: Vec<_> = normalized
                .iter()
                .map(|state| dot_f32(query, state, query_math) * (1. / (HIDDEN as f32).sqrt()))
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for x in &mut scores {
                *x = (*x - max).exp();
            }
            let sum = scores.iter().map(|&x| f64::from(x)).sum::<f64>();
            let inverse = (1. / sum) as f32;
            let mut out = vec![0.; HIDDEN];
            for (i, (state, score)) in normalized.iter().zip(scores).enumerate() {
                let p = score * inverse;
                if math != Math::F32 && !packed_output && i >= normalized.len() / 4 * 4 {
                    // The CPU's F32 dot contracts the last 1–3 terms.
                    for (o, &x) in out.iter_mut().zip(state) {
                        *o = p.mul_add(x, *o);
                    }
                } else {
                    for (o, &x) in out.iter_mut().zip(state) {
                        *o += p * x;
                    }
                }
            }
            out
        })
        .collect()
}

fn mix_one(blocks: &[Vec<f32>], cur: &[f32], query: &[f32], math: Math) -> Vec<f32> {
    mix(blocks, cur, query, math).pop().unwrap()
}

fn add(a: &mut [f32], b: &[f32]) {
    for (a, b) in a.iter_mut().zip(b) {
        *a += b;
    }
}

fn norm(x: &mut [f32], weights: Option<&[f32]>, epsilon: f32) {
    // The reference's norm accumulators are ggml_float (double), with F32 products.
    let mean = (squared_sum(x) / x.len() as f64) as f32;
    let scale = 1. / (mean + epsilon).sqrt();
    for v in x.iter_mut() {
        *v *= scale;
    }
    if let Some(w) = weights {
        for (v, w) in x.iter_mut().zip(w) {
            *v *= w;
        }
    }
}

fn clip(x: &mut [f32], weights: Option<&[f32]>, width: usize, threshold: f32) {
    if let Some(w) = weights {
        for (v, w) in x.iter_mut().zip(w) {
            *v *= w;
        }
    }
    for head in x.chunks_exact_mut(width) {
        let scale = 1. / (squared_sum(head) as f32).sqrt().max(threshold);
        for v in head {
            *v = (*v * scale) * threshold;
        }
    }
}

fn squared_sum(x: &[f32]) -> f64 {
    x.iter().map(|&v| f64::from(v * v)).sum()
}

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

fn softcap(x: f32, cap: f32) -> f32 {
    (x * (1. / cap)).tanh() * cap
}
