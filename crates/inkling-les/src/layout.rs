//! Where each routed expert lives on disk, for the LES-packed file or the original 3D tensors.
use anyhow::{Context, Result, bail, ensure};
use inkling_gguf::{Array, Gguf, Kind, Value};
use serde::Deserialize;

pub const ALIGN: usize = 4096;
pub const CAPABILITY: &str = "moe.inkling2_fused_gu_padded_v1";
pub const FAMILIES: [&str; 2] = ["ffn_gate_up_exps", "ffn_down_exps"];

/// One weight family inside an expert extent (fused gate/up, then down).
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    /// Byte offset inside the expert extent (and inside the cache slot).
    pub offset: usize,
    pub len: usize,
    pub kind: Kind,
    /// 2D shape `[k, m]` of one expert's matrix.
    pub ne: [usize; 2],
    /// Resident per-expert scale tensor, when the GGUF carries one.
    pub scale: Option<String>,
}

#[derive(Clone, Debug)]
pub struct LayerLayout {
    pub layer: usize,
    pub n_expert: usize,
    pub n_used: usize,
    /// Slot bytes per expert: the packed stride (payload + padding, 4 KiB multiple).
    pub stride: usize,
    pub parts: [Part; 2],
    /// Absolute file offset of expert 0 per part; packed files have one carrier, so part 1 is
    /// `base[0] + parts[1].offset` and the whole stride is read at once.
    base: [u64; 2],
    packed: bool,
}

/// One positional read: `len` bytes from file offset `file_offset` into slot byte `slot_offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub file_offset: u64,
    pub len: usize,
    pub slot_offset: usize,
}

impl LayerLayout {
    pub fn payload(&self) -> usize {
        self.parts[1].offset + self.parts[1].len
    }

    pub fn is_packed(&self) -> bool {
        self.packed
    }

    /// Absolute file offset of the expert's extent (its gate/up part when unpacked).
    pub fn expert_offset(&self, expert: usize) -> u64 {
        self.segments(expert)[0].file_offset
    }

    /// The reads that fill one slot: one aligned stride when packed, two unaligned parts otherwise.
    pub fn segments(&self, expert: usize) -> Vec<Segment> {
        assert!(expert < self.n_expert, "expert {expert} out of range");
        let e = expert as u64;
        if self.packed {
            return vec![Segment { file_offset: self.base[0] + e * self.stride as u64, len: self.stride, slot_offset: 0 }];
        }
        self.parts
            .iter()
            .zip(self.base)
            .map(|(p, base)| Segment { file_offset: base + e * p.len as u64, len: p.len, slot_offset: p.offset })
            .collect()
    }
}

#[derive(Clone, Debug)]
pub struct Layout {
    pub layers: Vec<LayerLayout>,
}

impl Layout {
    /// LES-packed file when `les.moe.version` is present, else the original 3D expert tensors.
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        if g.get("les.moe.version").is_some() { Self::packed(g) } else { Self::unpacked(g) }
    }

    // Recheck at the cache boundary because callers can edit the public metadata.
    pub(crate) fn validate(&self, file_len: u64) -> Result<()> {
        ensure!(!self.layers.is_empty() && self.layers.len() <= usize::from(u16::MAX) + 1, "invalid layer count");
        for (i, l) in self.layers.iter().enumerate() {
            ensure!(l.layer == i && (1..=usize::from(u16::MAX) + 1).contains(&l.n_expert)
                && (1..=l.n_expert).contains(&l.n_used), "layer {i}: invalid expert geometry");
            ensure!(l.stride != 0 && l.stride.is_multiple_of(ALIGN) && l.stride <= i32::MAX as usize,
                "layer {i}: invalid expert stride");
            let [a, b] = &l.parts;
            ensure!(a.offset == 0 && a.len > 0 && b.offset == a.len && b.len > 0
                && b.offset.checked_add(b.len).is_some_and(|end| end <= l.stride),
                "layer {i}: invalid expert part ranges");
            if l.packed {
                ensure!(l.base[0].is_multiple_of(ALIGN as u64), "layer {i}: unaligned carrier");
                ensure!(file_range(l.base[0], l.stride, l.n_expert, file_len), "layer {i}: carrier outside file");
            } else {
                for (part, base) in l.parts.iter().zip(l.base) {
                    ensure!(file_range(base, part.len, l.n_expert, file_len), "layer {i}: expert part outside file");
                }
            }
        }
        Ok(())
    }

    pub fn layer(&self, layer: usize) -> &LayerLayout {
        &self.layers[layer]
    }

    /// Distinct slot sizes in ascending order (NVFP4 then Q8_0 for Inkling-2-Mini).
    pub fn classes(&self) -> Vec<usize> {
        let mut c: Vec<usize> = self.layers.iter().map(|l| l.stride).collect();
        c.sort_unstable();
        c.dedup();
        c
    }

    pub fn class_of(&self, layer: usize) -> usize {
        self.classes().binary_search(&self.layers[layer].stride).unwrap()
    }

    pub fn packed(g: &Gguf) -> Result<Self> {
        ensure!(g.get("les.moe.version").and_then(Value::as_usize) == Some(1), "les.moe.version must be 1");
        let Some(Value::Array(Array::String(requires))) = g.get("les.moe.requires") else {
            bail!("missing les.moe.requires string array");
        };
        ensure!(requires == &[CAPABILITY], "unsupported les.moe.requires {requires:?}");
        ensure!(g.alignment() == ALIGN, "general.alignment {} != {ALIGN}", g.alignment());
        let json = g.get("les.moe.layout").and_then(Value::as_str).context("missing les.moe.layout")?;
        let doc: Doc = serde_json::from_str(json).context("les.moe.layout JSON")?;
        ensure!(doc.alignment == ALIGN, "layout alignment {} != {ALIGN}", doc.alignment);
        ensure!(doc.capability == CAPABILITY, "layout capability {}", doc.capability);

        let carriers: Vec<&str> = doc.layers.iter().flat_map(|l| l.groups.iter().map(|g| g.tensor_name.as_str())).collect();
        let first_carrier = carriers.iter().map(|n| g.tensor(n).map_or(usize::MAX, |t| t.info().offset)).min().unwrap_or(0);
        for t in g.tensors().iter().filter(|t| !carriers.contains(&t.name.as_str())) {
            ensure!(t.offset + t.byte_len <= first_carrier, "{}: resident tensor after the packed region", t.name);
        }

        let mut layers = Vec::new();
        for (i, l) in doc.layers.iter().enumerate() {
            let ctx = || format!("les layer {}", l.layer);
            ensure!(l.layer == i, "layers out of order: {} at {i}", l.layer);
            let [grp] = l.groups.as_slice() else { bail!("layer {i}: expected one expert group") };
            ensure!(grp.expert_begin == 0 && grp.expert_count == l.n_expert, "layer {i}: partial expert group");
            let [a, b] = grp.tensors.as_slice() else { bail!("layer {i}: expected gate_up and down") };
            let parts = [part(g, a, 0, FAMILIES[0]).with_context(ctx)?, part(g, b, a.bytes_per_expert, FAMILIES[1]).with_context(ctx)?];
            ensure!(a.offset_in_expert == 0 && b.offset_in_expert == a.bytes_per_expert, "layer {i}: parts not contiguous");
            ensure!(
                a.bytes_per_expert.checked_add(b.bytes_per_expert)
                    .and_then(|payload| payload.checked_add(grp.padding_bytes)) == Some(grp.expert_stride),
                "layer {i}: stride != payload + padding"
            );
            let c = g.tensor(&grp.tensor_name).with_context(|| format!("missing carrier {}", grp.tensor_name))?.info();
            ensure!(c.kind == Kind::I8, "{}: carrier must be I8", c.name);
            ensure!(c.shape == [grp.expert_stride, 1, 1, l.n_expert], "{}: carrier shape {:?}", c.name, c.shape);
            ensure!(grp.expert_stride.checked_mul(l.n_expert) == Some(c.byte_len), "{}: carrier size", c.name);
            let base = (g.data_start() + c.offset) as u64;
            ensure!(base.is_multiple_of(ALIGN as u64), "{}: carrier not {ALIGN}-aligned", c.name);
            layers.push(LayerLayout {
                layer: i,
                n_expert: l.n_expert,
                n_used: l.n_expert_used,
                stride: grp.expert_stride,
                parts,
                base: [base, base + a.bytes_per_expert as u64],
                packed: true,
            });
        }
        ensure!(!layers.is_empty(), "les.moe.layout has no layers");
        let layout = Self { layers };
        layout.validate(g.file().metadata()?.len())?;
        Ok(layout)
    }

    /// Experts sliced out of `blk.L.ffn_{gate_up,down}_exps.weight` `[k, m, n_expert]`.
    pub fn unpacked(g: &Gguf) -> Result<Self> {
        let n_used = g.get("inkling2_loop.expert_used_count").and_then(Value::as_usize).context("missing expert_used_count")?;
        let mut layers = Vec::new();
        while let Some(gu) = g.tensor(&format!("blk.{}.{}.weight", layers.len(), FAMILIES[0])) {
            let i = layers.len();
            let down = g.tensor(&format!("blk.{i}.{}.weight", FAMILIES[1])).with_context(|| format!("layer {i}: missing down"))?;
            let n_expert = *gu.info().shape.get(2).context("gate/up tensor must have three dimensions")?;
            let mut parts = Vec::new();
            let mut base = [0; 2];
            for (f, t) in [gu, down].into_iter().enumerate() {
                let t = t.info();
                ensure!(t.shape.len() == 3 && t.shape[2] == n_expert, "{}: expected [k, m, {n_expert}]", t.name);
                let scale = format!("blk.{i}.{}.scale", FAMILIES[f]);
                let offset = parts.first().map_or(0, |p: &Part| p.len);
                parts.push(Part {
                    offset,
                    len: t.byte_len / n_expert,
                    kind: t.kind,
                    ne: [t.shape[0], t.shape[1]],
                    scale: g.tensor(&scale).is_some().then_some(scale),
                });
                base[f] = (g.data_start() + t.offset) as u64;
            }
            let parts: [Part; 2] = parts.try_into().unwrap();
            let stride = parts[0].len.checked_add(parts[1].len)
                .and_then(|n| n.checked_next_multiple_of(ALIGN)).context("expert stride overflow")?;
            layers.push(LayerLayout { layer: i, n_expert, n_used, stride, parts, base, packed: false });
        }
        ensure!(!layers.is_empty(), "no routed expert tensors");
        let layout = Self { layers };
        layout.validate(g.file().metadata()?.len())?;
        Ok(layout)
    }
}

fn file_range(base: u64, stride: usize, count: usize, file_len: u64) -> bool {
    stride.checked_mul(count)
        .and_then(|size| base.checked_add(size as u64))
        .is_some_and(|end| end <= file_len)
}

fn part(g: &Gguf, t: &DocTensor, offset: usize, family: &str) -> Result<Part> {
    ensure!(t.tensor_family == family, "expected {family}, got {}", t.tensor_family);
    let kind = (0..64).filter_map(|id| Kind::from_id(id).ok()).find(|k| format!("{k:?}") == t.r#type).with_context(|| format!("unknown type {}", t.r#type))?;
    let [k, m] = t.ne;
    ensure!(kind.row_bytes(k)?.checked_mul(m) == Some(t.bytes_per_expert), "{family}: {kind:?} {:?} is not {} bytes", t.ne, t.bytes_per_expert);
    if let Some(s) = &t.scale {
        ensure!(g.tensor(s).is_some(), "missing scale tensor {s}");
    }
    Ok(Part { offset, len: t.bytes_per_expert, kind, ne: t.ne, scale: t.scale.clone() })
}

#[derive(Deserialize)]
struct Doc {
    capability: String,
    alignment: usize,
    layers: Vec<DocLayer>,
}

#[derive(Deserialize)]
struct DocLayer {
    layer: usize,
    n_expert: usize,
    n_expert_used: usize,
    groups: Vec<DocGroup>,
}

#[derive(Deserialize)]
struct DocGroup {
    expert_begin: usize,
    expert_count: usize,
    expert_stride: usize,
    padding_bytes: usize,
    tensor_name: String,
    tensors: Vec<DocTensor>,
}

#[derive(Deserialize)]
struct DocTensor {
    tensor_family: String,
    offset_in_expert: usize,
    bytes_per_expert: usize,
    r#type: String,
    ne: [usize; 2],
    scale: Option<String>,
}

#[cfg(test)]
impl Layout {
    /// Small packed-style layout for unit tests: `strides[i]` per layer, payload = stride.
    pub(crate) fn synthetic(strides: &[usize], n_expert: usize, n_used: usize) -> Self {
        let mut base = 0u64;
        let layers = strides
            .iter()
            .enumerate()
            .map(|(layer, &stride)| {
                let half = stride / 2;
                let p = |offset, len| Part { offset, len, kind: Kind::I8, ne: [len, 1], scale: None };
                let l = LayerLayout { layer, n_expert, n_used, stride, parts: [p(0, half), p(half, half)], base: [base, base + half as u64], packed: true };
                base += (stride * n_expert) as u64;
                l
            })
            .collect();
        Self { layers }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Real-model tests read `$INKLING_MODEL_DIR` (default `~/Downloads`) and skip when absent.
    pub(crate) fn model(name: &str) -> String {
        let dir = std::env::var_os("INKLING_MODEL_DIR").map(std::path::PathBuf::from);
        let dir = dir.unwrap_or_else(|| std::env::home_dir().unwrap_or_default().join("Downloads"));
        dir.join(name).to_string_lossy().into_owned()
    }
    pub(crate) fn packed() -> String {
        model("Inkling-2-Mini-UD-Q4_K_XL.les.gguf")
    }
    pub(crate) fn source() -> String {
        model("Inkling-2-Mini-UD-Q4_K_XL.gguf")
    }

    fn open(path: &str) -> Option<Gguf> {
        if !std::path::Path::new(path).exists() {
            eprintln!("skip: {path} absent");
            return None;
        }
        // SAFETY: the model files are read-only inputs nobody modifies during tests.
        Some(unsafe { Gguf::open(path) }.unwrap())
    }

    #[test]
    fn rejects_packed_padding_that_would_wrap_to_a_small_stride() {
        let layout = serde_json::json!({
            "capability": CAPABILITY, "alignment": ALIGN,
            "layers": [{"layer": 0, "n_expert": 1, "n_expert_used": 1, "groups": [{
                "tensor_name": "carrier", "expert_begin": 0, "expert_count": 1,
                "expert_stride": ALIGN, "padding_bytes": usize::MAX - ALIGN + 1,
                "tensors": FAMILIES.iter().enumerate().map(|(i, family)| serde_json::json!({
                    "tensor_family": family, "type": "I8", "ne": [ALIGN, 1],
                    "offset_in_expert": i * ALIGN, "bytes_per_expert": ALIGN
                })).collect::<Vec<_>>()
            }]}]
        });
        fn string(out: &mut Vec<u8>, s: &str) {
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes());
        }
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(4u64.to_le_bytes());
        for (key, value) in [("general.alignment", ALIGN as u32), ("les.moe.version", 1)] {
            string(&mut bytes, key);
            bytes.extend(4u32.to_le_bytes()); // UINT32
            bytes.extend(value.to_le_bytes());
        }
        string(&mut bytes, "les.moe.requires");
        bytes.extend(9u32.to_le_bytes()); // ARRAY
        bytes.extend(8u32.to_le_bytes()); // STRING
        bytes.extend(1u64.to_le_bytes());
        string(&mut bytes, CAPABILITY);
        string(&mut bytes, "les.moe.layout");
        bytes.extend(8u32.to_le_bytes());
        string(&mut bytes, &layout.to_string());
        string(&mut bytes, "carrier");
        bytes.extend(4u32.to_le_bytes());
        for dim in [ALIGN as u64, 1, 1, 1] {
            bytes.extend(dim.to_le_bytes());
        }
        bytes.extend((Kind::I8 as u32).to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(ALIGN) + ALIGN, 0);
        let path = std::env::temp_dir().join(format!("inkling-les-layout-{}", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        // SAFETY: this test does not modify the input file after mapping.
        let gguf = unsafe { Gguf::open(&path) }.unwrap();
        let error = Layout::packed(&gguf).unwrap_err();
        assert!(error.to_string().contains("stride != payload + padding"));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn real_packed_layout() {
        let Some(g) = open(&packed()) else { return };
        let l = Layout::from_gguf(&g).unwrap();
        assert_eq!(l.layers.len(), 24);
        assert_eq!(l.classes(), [4_481_024, 8_462_336]);
        for x in &l.layers {
            assert!(x.is_packed() && x.n_expert == 128 && x.n_used == 8);
            let (kind, stride) = if x.layer < 20 { (Kind::NVFP4, 4_481_024) } else { (Kind::Q8_0, 8_462_336) };
            assert_eq!((x.parts[0].kind, x.parts[1].kind, x.stride), (kind, kind, stride));
            assert_eq!(x.stride - x.payload(), 2048);
            assert!(x.parts[0].len.is_multiple_of(ALIGN));
            assert_eq!(x.expert_offset(5) - x.expert_offset(4), stride as u64);
            assert!(x.expert_offset(0).is_multiple_of(ALIGN as u64));
        }
        assert_eq!(l.class_of(0), 0);
        assert_eq!(l.class_of(23), 1);
    }

    #[test]
    fn real_unpacked_matches_packed_geometry() {
        let (Some(p), Some(s)) = (open(&packed()), open(&source())) else { return };
        let (p, s) = (Layout::from_gguf(&p).unwrap(), Layout::from_gguf(&s).unwrap());
        for (a, b) in p.layers.iter().zip(&s.layers) {
            assert!(!b.is_packed());
            assert_eq!((a.stride, &a.parts, a.n_used), (b.stride, &b.parts, b.n_used));
            assert_eq!(b.segments(3).len(), 2);
        }
    }
}
