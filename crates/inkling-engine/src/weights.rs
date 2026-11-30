use anyhow::{Context, Result, ensure};
use inkling_gguf::{Array, Gguf, Tensor, TensorInfo, Value};
use inkling_kernels::Matrix;

pub(crate) const HIDDEN: usize = 2304;
pub(crate) use inkling_kv::{HEAD_DIM, KV_HEADS, ROW_DIM as KV_DIM, WINDOW};
pub(crate) const HEADS: usize = KV_HEADS * inkling_kv::QUERIES_PER_HEAD;
pub(crate) const REL: usize = 16;
pub(crate) const EXPERTS: usize = 128;
pub(crate) const ACTIVE: usize = 8;
pub(crate) const FF: usize = 1152;
pub(crate) const TAPS: usize = 4;
pub(crate) const PHYSICAL: usize = 24;
pub(crate) const CORE_START: usize = 6;
pub(crate) const CORE_END: usize = 18;
pub(crate) const PASSES: usize = 3;
pub(crate) const SLOTS: usize = PHYSICAL + (PASSES - 1) * (CORE_END - CORE_START);
const _: () = assert!(SLOTS == inkling_kv::SWA_SLOTS + inkling_kv::GLOBAL_SLOTS);
pub(crate) const BLOCK: usize = 6;
pub(crate) const VOCAB_PADDED: usize = 201_024;
pub const VOCAB: usize = 200_058;

pub(crate) struct Weights<'a> {
    pub embedding: Matrix<'a>,
    pub embedding_norm: &'a [f32],
    pub output: Matrix<'a>,
    pub output_norm: &'a [f32],
    pub output_query: &'a [f32],
    pub layers: Vec<Layer<'a>>,
    pub epsilon: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_floor: f32,
    pub log_alpha: f32,
    pub route_scale: f32,
    pub situ_beta: f32,
    pub situ_linear: f32,
    pub softcap: f32,
    pub context: usize,
    /// LES-packed file: expert matrices are metadata only and need an expert cache.
    pub packed: bool,
}

pub(crate) struct Layer<'a> {
    pub q: Matrix<'a>,
    pub k: Matrix<'a>,
    pub v: Matrix<'a>,
    pub relative: Matrix<'a>,
    pub gate: Matrix<'a>,
    pub sink: Matrix<'a>,
    pub output: Matrix<'a>,
    pub q_clip: &'a [f32],
    pub rel_clip: &'a [f32],
    pub rel_bias: &'a [f32],
    pub k_conv: &'a [f32],
    pub v_conv: &'a [f32],
    pub attn_conv: &'a [f32],
    pub ffn_conv: &'a [f32],
    pub attn_query: Option<&'a [f32]>,
    pub attn_norm: [&'a [f32]; 3],
    pub dynamic_taps: Option<[Matrix<'a>; 2]>,
    pub ffn_query: &'a [f32],
    pub ffn_norm: &'a [f32],
    pub router: Matrix<'a>,
    pub router_bias: Option<&'a [f32]>,
    pub expert_up: Matrix<'a>,
    pub expert_down: Matrix<'a>,
    pub up_scale: Option<&'a [f32]>,
    pub down_scale: Option<&'a [f32]>,
    pub loop_weights: Option<Loop<'a>>,
}

pub(crate) struct Loop<'a> {
    pub queries: &'a [f32],
    pub controllers: [Controller<'a>; 4],
}

pub(crate) struct Controller<'a> {
    pub down: Matrix<'a>,
    pub gain: Matrix<'a>,
    pub forget: Matrix<'a>,
}

impl<'a> Weights<'a> {
    pub fn bind(gguf: &'a Gguf) -> Result<Self> {
        let arch = gguf.get("general.architecture").and_then(Value::as_str);
        ensure!(
            arch == Some("inkling2_loop"),
            "expected modern inkling2_loop GGUF, found {arch:?}"
        );
        let key = |name| format!("inkling2_loop.{name}");
        let uint = |name| {
            gguf.get(&key(name))
                .and_then(Value::as_usize)
                .with_context(|| format!("missing or invalid {}", key(name)))
        };
        let float = |name| match gguf.get(&key(name)) {
            Some(Value::F32(v)) if v.is_finite() => Ok(*v),
            _ => anyhow::bail!("missing or invalid {}", key(name)),
        };
        for (name, expected) in [
            ("block_count", PHYSICAL),
            ("embedding_length", HIDDEN),
            ("expert_count", EXPERTS),
            ("expert_used_count", ACTIVE),
            ("expert_feed_forward_length", FF),
            ("vocab_size", VOCAB_PADDED),
            ("vocab_size_unpadded", VOCAB),
            ("loop.start", CORE_START),
            ("loop.end", CORE_END),
            ("loop.count", PASSES),
            ("loop.gate_rank", 64),
            ("attn_res.block_size", BLOCK),
            ("attention.sliding_window", WINDOW),
            ("attention.relative_extent", WINDOW),
            ("attention.relative_length", REL),
            ("shortconv.l_cache", TAPS),
            ("attention.key_length", HEAD_DIM),
            ("attention.value_length", HEAD_DIM),
        ] {
            let value = uint(name)?;
            ensure!(
                value == expected,
                "{} = {value}, expected {expected}",
                key(name)
            );
        }
        ensure!(
            matches!(
                gguf.get(&key("loop.varying")),
                None | Some(Value::Bool(false))
            ),
            "variable loop passes are unsupported"
        );
        for (name, count) in [
            ("attention.head_count", HEADS),
            ("attention.head_count_kv", KV_HEADS),
        ] {
            let valid = match gguf.get(&key(name)) {
                Some(Value::Array(Array::I32(values))) => {
                    values.len() == PHYSICAL && values.iter().all(|&v| v == count as i32)
                }
                Some(Value::Array(Array::U32(values))) => {
                    values.len() == PHYSICAL && values.iter().all(|&v| v == count as u32)
                }
                Some(v) => v.as_usize() == Some(count),
                None => false,
            };
            ensure!(valid, "invalid {} for Inkling-2-Mini", key(name));
        }
        let Some(Value::Array(Array::Bool(swa))) =
            gguf.get(&key("attention.sliding_window_pattern"))
        else {
            anyhow::bail!("missing SWA pattern");
        };
        ensure!(swa.len() == PHYSICAL, "invalid SWA pattern length");
        let global = swa.iter().filter(|&&sliding| !sliding).count()
            + (PASSES - 1)
                * swa[CORE_START..CORE_END]
                    .iter()
                    .filter(|&&sliding| !sliding)
                    .count();
        ensure!(
            global == inkling_kv::GLOBAL_SLOTS,
            "invalid number of global KV slots"
        );

        let binder = Binder {
            gguf,
            prefix: String::new(),
        };
        let weights = Self {
            embedding: binder.matrix("token_embd", &[HIDDEN, VOCAB_PADDED])?,
            embedding_norm: binder.floats("token_embd_norm", &[HIDDEN])?,
            output: binder.matrix("output", &[HIDDEN, VOCAB_PADDED])?,
            output_norm: binder.floats("output_norm", &[HIDDEN])?,
            output_query: binder.floats("output_res_query", &[HIDDEN])?,
            layers: swa
                .iter()
                .enumerate()
                .map(|(i, &swa)| Layer::bind(gguf, i, swa))
                .collect::<Result<_>>()?,
            epsilon: float("attention.layer_norm_rms_epsilon")?,
            qk_clip: float("attention.qk_clip")?,
            rel_clip: float("attention.relative_clip")?,
            log_floor: uint("attention.log_scale_floor")? as f32,
            log_alpha: float("attention.log_scale_alpha")?,
            route_scale: float("expert_weights_scale")?,
            situ_beta: float("activation.situ_beta")?,
            situ_linear: float("activation.situ_linear_beta")?,
            softcap: float("final_logit_softcapping")?,
            context: uint("context_length")?,
            packed: gguf.get("les.moe.version").is_some(),
        };
        ensure!(
            weights.epsilon > 0.
                && weights.qk_clip > 0.
                && weights.rel_clip > 0.
                && weights.log_floor > 0.
                && weights.log_alpha >= 0.
                && weights.route_scale > 0.
                && weights.situ_beta > 0.
                && weights.situ_linear > 0.
                && weights.softcap > 0.
                && weights.context > 0,
            "invalid Inkling normalization, clipping or scaling metadata"
        );
        Ok(weights)
    }
}

impl<'a> Layer<'a> {
    fn bind(gguf: &'a Gguf, i: usize, swa: bool) -> Result<Self> {
        let b = Binder {
            gguf,
            prefix: format!("blk.{i}."),
        };
        let (attn_norm, dynamic_taps) = if swa {
            ([b.floats("attn_norm", &[HIDDEN])?; 3], None)
        } else {
            (
                [
                    b.floats("attn_q_inp_norm", &[HIDDEN])?,
                    b.floats("attn_k_inp_norm", &[HIDDEN])?,
                    b.floats("attn_v_inp_norm", &[HIDDEN])?,
                ],
                Some([
                    b.matrix("attn_k_conv_proj", &[HIDDEN, TAPS * KV_HEADS])?,
                    b.matrix("attn_v_conv_proj", &[HIDDEN, TAPS * KV_HEADS])?,
                ]),
            )
        };
        let attn_query = if i == 0 {
            None
        } else {
            let shape: &[usize] = if swa { &[HIDDEN, 1] } else { &[HIDDEN, 3] };
            Some(b.floats("attn_res_query", shape)?)
        };
        let loop_weights = if (CORE_START..CORE_END).contains(&i) {
            let ctrl = |name| -> Result<_> {
                let p = format!("loop_{name}_ctrl");
                Ok(Controller {
                    down: b.matrix(&format!("{p}_down"), &[2 * HIDDEN, 64])?,
                    gain: b.matrix(&format!("{p}_gain"), &[64, HIDDEN])?,
                    forget: b.matrix(&format!("{p}_forget"), &[64, HIDDEN])?,
                })
            };
            Some(Loop {
                queries: b.floats("loop_msg_query", &[HIDDEN, 4])?,
                controllers: [ctrl("q")?, ctrl("k")?, ctrl("v")?, ctrl("ffn")?],
            })
        } else {
            None
        };
        Ok(Self {
            q: b.matrix("attn_q", &[HIDDEN, HEADS * HEAD_DIM])?,
            k: b.matrix("attn_k", &[HIDDEN, KV_DIM])?,
            v: b.matrix("attn_v", &[HIDDEN, KV_DIM])?,
            relative: b.matrix("attn_rel", &[HIDDEN, HEADS * REL])?,
            gate: b.matrix("attn_gate", &[HIDDEN, HEADS * HEAD_DIM])?,
            sink: b.matrix("attn_sink_proj", &[HIDDEN, HEADS])?,
            output: b.matrix("attn_output", &[HEADS * HEAD_DIM, HIDDEN])?,
            q_clip: b.floats("attn_q_clip", &[HEAD_DIM, HEADS])?,
            rel_clip: b.floats("attn_rel_clip", &[REL, HEADS])?,
            rel_bias: b.floats("attn_rel_bias", &[REL, WINDOW])?,
            k_conv: b.floats("attn_k_conv", &[TAPS, KV_DIM])?,
            v_conv: b.floats("attn_v_conv", &[TAPS, KV_DIM])?,
            attn_conv: b.floats("attn_post_conv", &[TAPS, HIDDEN])?,
            ffn_conv: b.floats("ffn_post_conv", &[TAPS, HIDDEN])?,
            attn_query,
            attn_norm,
            dynamic_taps,
            ffn_query: b.floats("ffn_res_query", &[HIDDEN])?,
            ffn_norm: b.floats("ffn_norm", &[HIDDEN])?,
            router: b.matrix("ffn_gate_inp", &[HIDDEN, EXPERTS])?,
            router_bias: b.optional("exp_probs_b.bias", &[EXPERTS])?,
            expert_up: b.experts("ffn_gate_up_exps", &[HIDDEN, 2 * FF, EXPERTS], 0)?,
            expert_down: b.experts("ffn_down_exps", &[FF, HIDDEN, EXPERTS], 1)?,
            up_scale: b.optional("ffn_gate_up_exps.scale", &[EXPERTS])?,
            down_scale: b.optional("ffn_down_exps.scale", &[EXPERTS])?,
            loop_weights,
        })
    }
}

struct Binder<'a> {
    gguf: &'a Gguf,
    prefix: String,
}

impl<'a> Binder<'a> {
    fn tensor(&self, name: &str, shape: &[usize]) -> Result<inkling_gguf::Tensor<'a>> {
        let tensor = self
            .gguf
            .tensor(name)
            .with_context(|| format!("missing {name}"))?;
        // ggml accepts trailing singleton dimensions whether serialized or implicit.
        let without_ones = |dims: &[usize]| dims.iter().rposition(|&d| d != 1).map_or(0, |i| i + 1);
        ensure!(
            tensor.info().shape[..without_ones(&tensor.info().shape)]
                == shape[..without_ones(shape)],
            "{name}: shape {:?}, expected {shape:?}",
            tensor.info().shape
        );
        Ok(tensor)
    }

    fn matrix(&self, stem: &str, shape: &[usize]) -> Result<Matrix<'a>> {
        let name = format!("{}{stem}.weight", self.prefix);
        let tensor = self.tensor(&name, shape)?;
        Matrix::new(tensor)
            .with_context(|| format!("{name}: unsupported type {:?}", tensor.info().kind))
    }

    /// Expert weights from the GGUF, or detached metadata for an LES-packed file whose expert bytes
    /// only an expert cache reads. `part` is 0 for gate/up and 1 for down.
    fn experts(&self, stem: &str, shape: &[usize], part: usize) -> Result<Matrix<'a>> {
        let name = format!("{}{stem}.weight", self.prefix);
        if self.gguf.tensor(&name).is_some() || self.gguf.get("les.moe.version").is_none() {
            return self.matrix(stem, shape);
        }
        let layout = inkling_les::Layout::packed(self.gguf)?;
        let layer: usize = self.prefix[4..self.prefix.len() - 1].parse()?;
        let p = &layout
            .layers
            .get(layer)
            .with_context(|| format!("LES layout lacks layer {layer}"))?
            .parts[part];
        ensure!(
            p.ne == [shape[0], shape[1]],
            "{name}: LES part shape {:?}, expected {shape:?}",
            p.ne
        );
        let info = TensorInfo::detached(name.clone(), shape.to_vec(), p.kind)?;
        ensure!(
            info.byte_len / EXPERTS == p.len,
            "{name}: LES part is {} bytes",
            p.len
        );
        // shortcut: one leaked TensorInfo per packed expert matrix per bind (48 per model load);
        // move these into Weights if models are ever bound in a loop.
        let info: &'static TensorInfo = Box::leak(Box::new(info));
        Matrix::new(Tensor::detached(info))
            .with_context(|| format!("{name}: unsupported type {:?}", p.kind))
    }

    fn floats(&self, stem: &str, shape: &[usize]) -> Result<&'a [f32]> {
        self.tensor(&format!("{}{stem}.weight", self.prefix), shape)?
            .f32()
    }

    fn optional(&self, suffix: &str, shape: &[usize]) -> Result<Option<&'a [f32]>> {
        let name = format!("{}{suffix}", self.prefix);
        self.gguf
            .tensor(&name)
            .map(|_| self.tensor(&name, shape)?.f32())
            .transpose()
    }
}
