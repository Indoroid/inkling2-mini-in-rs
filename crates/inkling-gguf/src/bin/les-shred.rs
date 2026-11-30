//! `les-shred`: repack an Inkling-2-Mini GGUF into the LES expert-major layout and verify it.
//!
//! The repack only moves bytes. Every expert of a layer becomes one 4 KiB-aligned extent
//! (`ffn_gate_up_exps[e]` then `ffn_down_exps[e]`, zero padded to the stride), carried by one I8
//! tensor `blk.L.moe_exps_packed.weight` per layer, after all resident tensors. The envelope keys
//! follow OpenBMB llama.cpp-omni (`les.moe.version`, `les.moe.layout`, `les.moe.requires`); the
//! fused gate/up family needs its own capability, so engines that only know OpenBMB's three
//! families reject the file instead of misreading it.
use anyhow::{Context, Result, bail, ensure};
use inkling_gguf::{Array, Gguf, Kind, TensorInfo, Value};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};

const ALIGN: usize = 4096;
const CAPABILITY: &str = "moe.inkling2_fused_gu_padded_v1";
/// Resident F32 [n_expert, n_layer] tensor of routing counts, used to warm-fill the expert cache.
const HINTS: &str = "les.hints.expert_usage";
const FAMILIES: [&str; 2] = ["ffn_gate_up_exps", "ffn_down_exps"];

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["pack", src, out] => pack(Path::new(src), Path::new(out), None),
        ["pack", src, out, "--hints", hints] => pack(Path::new(src), Path::new(out), Some(Path::new(hints))),
        ["verify", src, packed] => verify(Path::new(src), Path::new(packed)),
        ["inspect", packed] => inspect(Path::new(packed)),
        _ => bail!("usage: les-shred pack <src.gguf> <out.gguf> [--hints <expert-usage.f32>] | verify <src.gguf> <packed.gguf> | inspect <packed.gguf>"),
    }
}

/// One routed layer: the two expert tensors and the packed geometry.
struct Layer<'a> {
    index: usize,
    parts: [&'a TensorInfo; 2],
    per_expert: [usize; 2],
    n_expert: usize,
    stride: usize,
}

impl Layer<'_> {
    fn payload(&self) -> usize {
        self.per_expert[0] + self.per_expert[1]
    }
    fn carrier(&self) -> String {
        format!("blk.{}.moe_exps_packed.weight", self.index)
    }
}

fn open(path: &Path) -> Result<Gguf> {
    // SAFETY: les-shred never writes its inputs; the user must not modify them while it runs.
    unsafe { Gguf::open(path) }
}

fn expert_layer_of(name: &str) -> Option<(usize, usize)> {
    let rest = name.strip_prefix("blk.")?;
    let (layer, tail) = rest.split_once('.')?;
    let family = FAMILIES
        .iter()
        .position(|f| tail == format!("{f}.weight"))?;
    Some((layer.parse().ok()?, family))
}

fn layers(src: &Gguf) -> Result<Vec<Layer<'_>>> {
    let mut found: Vec<[Option<&TensorInfo>; 2]> = Vec::new();
    for t in src.tensors() {
        if let Some((layer, family)) = expert_layer_of(&t.name) {
            if found.len() <= layer {
                found.resize(layer + 1, [None, None]);
            }
            ensure!(found[layer][family].is_none(), "duplicate {}", t.name);
            found[layer][family] = Some(t);
        }
    }
    ensure!(!found.is_empty(), "no routed expert tensors found");
    found
        .into_iter()
        .enumerate()
        .map(|(index, pair)| {
            let [Some(gu), Some(down)] = pair else {
                bail!("layer {index}: missing ffn_gate_up_exps or ffn_down_exps");
            };
            let parts = [gu, down];
            let n_expert = gu.shape[2];
            let mut per_expert = [0; 2];
            for (i, t) in parts.iter().enumerate() {
                ensure!(
                    t.shape.len() == 3 && t.shape[2] == n_expert,
                    "{}: expected [k, m, n_expert={n_expert}]",
                    t.name
                );
                ensure!(t.byte_len % n_expert == 0, "{}: uneven expert size", t.name);
                per_expert[i] = t.byte_len / n_expert;
                ensure!(per_expert[i] % 32 == 0, "{}: expert size not a multiple of 32", t.name);
            }
            let stride = (per_expert[0] + per_expert[1]).next_multiple_of(ALIGN);
            Ok(Layer { index, parts, per_expert, n_expert, stride })
        })
        .collect()
}

fn layout_json(src: &Gguf, layers: &[Layer], hints: bool) -> String {
    let top_k = src
        .get("inkling2_loop.expert_used_count")
        .and_then(Value::as_usize)
        .unwrap_or(8);
    let hints = if hints { format!(r#""hints":{{"expert_usage":"{HINTS}"}},"#) } else { String::new() };
    let mut out = format!(
        r#"{{"les_version":1,"layout":"expert_major_packed","capability":"{CAPABILITY}","alignment":{ALIGN},{hints}"defaults":{{"n_expert_used":{top_k},"router":{{"kind":"linear"}}}},"layers":["#
    );
    for (i, l) in layers.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let n_ff = l.parts[1].shape[0];
        out += &format!(
            r#"{{"layer":{},"n_expert":{},"n_expert_used":{top_k},"n_ff_exp":{n_ff},"groups":[{{"expert_begin":0,"expert_count":{},"expert_stride":{},"padding_bytes":{},"tensor_name":"{}","tensors":["#,
            l.index,
            l.n_expert,
            l.n_expert,
            l.stride,
            l.stride - l.payload(),
            l.carrier()
        );
        let mut offset = 0;
        for (f, t) in l.parts.iter().enumerate() {
            if f > 0 {
                out.push(',');
            }
            let scale = format!("blk.{}.{}.scale", l.index, FAMILIES[f]);
            let scale = if src.tensor(&scale).is_some() {
                format!(r#","scale":"{scale}""#)
            } else {
                String::new()
            };
            out += &format!(
                r#"{{"tensor_family":"{}","offset_in_expert":{offset},"bytes_per_expert":{},"type":"{:?}","ne":[{},{}]{scale}}}"#,
                FAMILIES[f], l.per_expert[f], t.kind, t.shape[0], t.shape[1]
            );
            offset += l.per_expert[f];
        }
        let bias = format!("blk.{}.exp_probs_b.bias", l.index);
        let bias = if src.tensor(&bias).is_some() {
            format!(r#","bias":"{bias}""#)
        } else {
            String::new()
        };
        out += &format!(
            r#"]}}],"router":{{"kind":"linear","tensor":"blk.{}.ffn_gate_inp.weight","ne":[{},{}]{bias}}},"predictor":{{"kind":"none"}}}}"#,
            l.index, l.parts[0].shape[0], l.n_expert
        );
    }
    out + "]}"
}

// ---------------------------------------------------------------- GGUF writing

fn w_u32(w: &mut impl Write, v: u32) -> Result<()> {
    Ok(w.write_all(&v.to_le_bytes())?)
}
fn w_u64(w: &mut impl Write, v: u64) -> Result<()> {
    Ok(w.write_all(&v.to_le_bytes())?)
}
fn w_str(w: &mut impl Write, s: &str) -> Result<()> {
    w_u64(w, s.len() as u64)?;
    Ok(w.write_all(s.as_bytes())?)
}

fn value_type(v: &Value) -> u32 {
    match v {
        Value::U8(_) => 0,
        Value::I8(_) => 1,
        Value::U16(_) => 2,
        Value::I16(_) => 3,
        Value::U32(_) => 4,
        Value::I32(_) => 5,
        Value::F32(_) => 6,
        Value::Bool(_) => 7,
        Value::String(_) => 8,
        Value::Array(_) => 9,
        Value::U64(_) => 10,
        Value::I64(_) => 11,
        Value::F64(_) => 12,
    }
}

fn w_value(w: &mut impl Write, v: &Value) -> Result<()> {
    macro_rules! arr {
        ($ty:literal, $vals:expr, $f:expr) => {{
            w_u32(w, $ty)?;
            w_u64(w, $vals.len() as u64)?;
            for x in $vals {
                $f(w, x)?;
            }
        }};
    }
    match v {
        Value::U8(x) => w.write_all(&x.to_le_bytes())?,
        Value::I8(x) => w.write_all(&x.to_le_bytes())?,
        Value::U16(x) => w.write_all(&x.to_le_bytes())?,
        Value::I16(x) => w.write_all(&x.to_le_bytes())?,
        Value::U32(x) => w.write_all(&x.to_le_bytes())?,
        Value::I32(x) => w.write_all(&x.to_le_bytes())?,
        Value::F32(x) => w.write_all(&x.to_le_bytes())?,
        Value::Bool(x) => w.write_all(&[*x as u8])?,
        Value::String(s) => w_str(w, s)?,
        Value::U64(x) => w.write_all(&x.to_le_bytes())?,
        Value::I64(x) => w.write_all(&x.to_le_bytes())?,
        Value::F64(x) => w.write_all(&x.to_le_bytes())?,
        Value::Array(a) => match a {
            Array::U8(v) => arr!(0, v, |w: &mut _, x: &u8| w_bytes(w, &x.to_le_bytes())),
            Array::I8(v) => arr!(1, v, |w: &mut _, x: &i8| w_bytes(w, &x.to_le_bytes())),
            Array::U16(v) => arr!(2, v, |w: &mut _, x: &u16| w_bytes(w, &x.to_le_bytes())),
            Array::I16(v) => arr!(3, v, |w: &mut _, x: &i16| w_bytes(w, &x.to_le_bytes())),
            Array::U32(v) => arr!(4, v, |w: &mut _, x: &u32| w_bytes(w, &x.to_le_bytes())),
            Array::I32(v) => arr!(5, v, |w: &mut _, x: &i32| w_bytes(w, &x.to_le_bytes())),
            Array::F32(v) => arr!(6, v, |w: &mut _, x: &f32| w_bytes(w, &x.to_le_bytes())),
            Array::Bool(v) => arr!(7, v, |w: &mut _, x: &bool| w_bytes(w, &[*x as u8])),
            Array::String(v) => arr!(8, v, |w: &mut _, x: &String| w_str(w, x)),
            Array::U64(v) => arr!(10, v, |w: &mut _, x: &u64| w_bytes(w, &x.to_le_bytes())),
            Array::I64(v) => arr!(11, v, |w: &mut _, x: &i64| w_bytes(w, &x.to_le_bytes())),
            Array::F64(v) => arr!(12, v, |w: &mut _, x: &f64| w_bytes(w, &x.to_le_bytes())),
        },
    }
    Ok(())
}

fn w_bytes(w: &mut impl Write, b: &[u8]) -> Result<()> {
    Ok(w.write_all(b)?)
}

/// Writes zeros until `pos` reaches `target`.
fn pad_to(w: &mut impl Write, pos: &mut usize, target: usize) -> Result<()> {
    const ZEROS: [u8; ALIGN] = [0; ALIGN];
    while *pos < target {
        let n = (target - *pos).min(ALIGN);
        w.write_all(&ZEROS[..n])?;
        *pos += n;
    }
    Ok(())
}

struct Counting<W> {
    inner: W,
    pos: usize,
}
impl<W: Write> Write for Counting<W> {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(b)?;
        self.pos += n;
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

fn pack(src_path: &Path, out_path: &Path, hints_path: Option<&Path>) -> Result<()> {
    match fs::symlink_metadata(out_path) {
        Ok(_) => bail!("output already exists: {}", out_path.display()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    let src = open(src_path)?;
    ensure!(
        src.get("les.moe.version").is_none(),
        "input is already LES-packed"
    );
    let layers = layers(&src)?;
    let resident: Vec<&TensorInfo> = src
        .tensors()
        .iter()
        .filter(|t| expert_layer_of(&t.name).is_none())
        .collect();
    let hints = hints_path.map(|p| read_hints(p, &layers)).transpose()?;

    // metadata: source KVs (alignment forced to 4096) plus the LES envelope
    let mut kvs: Vec<(String, Value)> = Vec::new();
    for (k, v) in src.metadata() {
        if k == "general.alignment" || k.starts_with("les.") {
            continue;
        }
        kvs.push((k.clone(), clone_value(v)));
    }
    kvs.push(("general.alignment".into(), Value::U32(ALIGN as u32)));
    kvs.push(("les.moe.version".into(), Value::U32(1)));
    kvs.push(("les.moe.layout".into(), Value::String(layout_json(&src, &layers, hints.is_some()))));
    kvs.push((
        "les.moe.requires".into(),
        Value::Array(Array::String(vec![CAPABILITY.into()])),
    ));

    // tensor table: resident tensors first, then one carrier per layer
    let mut table: Vec<(String, Vec<usize>, u32, usize, usize)> = Vec::new(); // name, shape, type, offset, len
    let mut offset = 0usize;
    for t in &resident {
        offset = offset.next_multiple_of(ALIGN);
        table.push((t.name.clone(), t.shape.clone(), t.kind as u32, offset, t.byte_len));
        offset += t.byte_len;
    }
    if let Some(h) = &hints {
        offset = offset.next_multiple_of(ALIGN);
        table.push((HINTS.into(), vec![layers[0].n_expert, layers.len()], Kind::F32 as u32, offset, h.len()));
        offset += h.len();
    }
    let carrier0 = table.len();
    for l in &layers {
        offset = offset.next_multiple_of(ALIGN);
        let len = l.stride * l.n_expert;
        table.push((l.carrier(), vec![l.stride, 1, 1, l.n_expert], Kind::I8 as u32, offset, len));
        offset += len;
    }

    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
    let tmp = out_path.with_extension(format!("les-{}-{nonce}.tmp", std::process::id()));
    let file = File::create_new(&tmp).with_context(|| tmp.display().to_string())?;
    let published = (|| -> Result<usize> {
        let mut w = Counting { inner: BufWriter::with_capacity(16 << 20, file), pos: 0 };
        w.write_all(b"GGUF")?;
        w_u32(&mut w, 3)?;
        w_u64(&mut w, table.len() as u64)?;
        w_u64(&mut w, kvs.len() as u64)?;
        for (k, v) in &kvs {
            w_str(&mut w, k)?;
            w_u32(&mut w, value_type(v))?;
            w_value(&mut w, v)?;
        }
        for (name, shape, ty, off, _) in &table {
            w_str(&mut w, name)?;
            w_u32(&mut w, shape.len() as u32)?;
            for &d in shape {
                w_u64(&mut w, d as u64)?;
            }
            w_u32(&mut w, *ty)?;
            w_u64(&mut w, *off as u64)?;
        }
        let data_start = w.pos.next_multiple_of(ALIGN);
        let mut pos = w.pos;
        pad_to(&mut w, &mut pos, data_start)?;

        let mut rel = 0usize; // position relative to data_start
        for (t, (_, _, _, off, _)) in resident.iter().zip(&table) {
            pad_to(&mut w, &mut rel, *off)?;
            w.write_all(src.tensor(&t.name).unwrap().bytes())?;
            rel += t.byte_len;
        }
        if let Some(h) = &hints {
            pad_to(&mut w, &mut rel, table[carrier0 - 1].3)?;
            w.write_all(h)?;
            rel += h.len();
        }
        for (li, l) in layers.iter().enumerate() {
            let (_, _, _, off, _) = &table[carrier0 + li];
            pad_to(&mut w, &mut rel, *off)?;
            let gu = src.tensor(&l.parts[0].name).unwrap().bytes();
            let down = src.tensor(&l.parts[1].name).unwrap().bytes();
            for e in 0..l.n_expert {
                let start = rel;
                w.write_all(&gu[e * l.per_expert[0]..(e + 1) * l.per_expert[0]])?;
                w.write_all(&down[e * l.per_expert[1]..(e + 1) * l.per_expert[1]])?;
                rel += l.payload();
                pad_to(&mut w, &mut rel, start + l.stride)?;
            }
            eprintln!("packed layer {} ({} experts, stride {})", l.index, l.n_expert, l.stride);
        }
        let file = w.inner.into_inner().map_err(|e| e.into_error())?;
        file.sync_all()?;
        fs::hard_link(&tmp, out_path).with_context(|| out_path.display().to_string())?;
        Ok(data_start)
    })();
    let cleanup = fs::remove_file(&tmp);
    let data_start = published?;
    cleanup?;
    eprintln!("wrote {} ({} tensors, data at {data_start})", out_path.display(), table.len());
    Ok(())
}

/// Reads raw little-endian f32 [n_layer][n_expert] selection counts.
fn read_hints(path: &Path, layers: &[Layer]) -> Result<Vec<u8>> {
    let bytes = fs::read(path).with_context(|| path.display().to_string())?;
    let n = layers.len() * layers[0].n_expert;
    ensure!(layers.iter().all(|l| l.n_expert == layers[0].n_expert), "uneven expert counts");
    ensure!(bytes.len() == n * 4, "hints: expected {n} f32 values, got {} bytes", bytes.len());
    for c in bytes.chunks_exact(4) {
        let v = f32::from_le_bytes(c.try_into().unwrap());
        ensure!(v.is_finite() && v >= 0.0, "hints: invalid count {v}");
    }
    Ok(bytes)
}

fn clone_value(v: &Value) -> Value {
    match v {
        Value::U8(x) => Value::U8(*x),
        Value::I8(x) => Value::I8(*x),
        Value::U16(x) => Value::U16(*x),
        Value::I16(x) => Value::I16(*x),
        Value::U32(x) => Value::U32(*x),
        Value::I32(x) => Value::I32(*x),
        Value::F32(x) => Value::F32(*x),
        Value::Bool(x) => Value::Bool(*x),
        Value::String(x) => Value::String(x.clone()),
        Value::U64(x) => Value::U64(*x),
        Value::I64(x) => Value::I64(*x),
        Value::F64(x) => Value::F64(*x),
        Value::Array(a) => Value::Array(match a {
            Array::U8(v) => Array::U8(v.clone()),
            Array::I8(v) => Array::I8(v.clone()),
            Array::U16(v) => Array::U16(v.clone()),
            Array::I16(v) => Array::I16(v.clone()),
            Array::U32(v) => Array::U32(v.clone()),
            Array::I32(v) => Array::I32(v.clone()),
            Array::F32(v) => Array::F32(v.clone()),
            Array::Bool(v) => Array::Bool(v.clone()),
            Array::String(v) => Array::String(v.clone()),
            Array::U64(v) => Array::U64(v.clone()),
            Array::I64(v) => Array::I64(v.clone()),
            Array::F64(v) => Array::F64(v.clone()),
        }),
    }
}

/// Byte-for-byte check of every resident tensor and every expert extent, plus the layout invariants.
fn verify(src_path: &Path, packed_path: &Path) -> Result<()> {
    let src = open(src_path)?;
    let packed = open(packed_path)?;
    let requires = match packed.get("les.moe.requires") {
        Some(Value::Array(Array::String(v))) => v.clone(),
        _ => bail!("missing les.moe.requires"),
    };
    ensure!(requires == [CAPABILITY], "unexpected capabilities {requires:?}");
    ensure!(packed.alignment() == ALIGN, "alignment {} != {ALIGN}", packed.alignment());
    let layers = layers(&src)?;
    let mut first_carrier = usize::MAX;
    let mut resident_end = 0;
    for t in src.tensors().iter().filter(|t| expert_layer_of(&t.name).is_none()) {
        let p = packed.tensor(&t.name).with_context(|| format!("missing {}", t.name))?;
        ensure!(p.info().kind == t.kind && p.info().shape == t.shape, "{}: type/shape changed", t.name);
        ensure!(p.bytes() == src.tensor(&t.name).unwrap().bytes(), "{}: bytes differ", t.name);
        resident_end = resident_end.max(p.info().offset + p.info().byte_len);
    }
    for l in &layers {
        let c = packed.tensor(&l.carrier()).with_context(|| format!("missing {}", l.carrier()))?;
        ensure!(c.info().kind == Kind::I8, "{}: carrier must be I8", l.carrier());
        ensure!(c.info().byte_len == l.stride * l.n_expert, "{}: carrier size", l.carrier());
        ensure!(c.info().offset % ALIGN == 0, "{}: carrier unaligned", l.carrier());
        first_carrier = first_carrier.min(c.info().offset);
        let bytes = c.bytes();
        let gu = src.tensor(&l.parts[0].name).unwrap().bytes();
        let down = src.tensor(&l.parts[1].name).unwrap().bytes();
        for e in 0..l.n_expert {
            let x = &bytes[e * l.stride..(e + 1) * l.stride];
            let (a, rest) = x.split_at(l.per_expert[0]);
            let (b, pad) = rest.split_at(l.per_expert[1]);
            ensure!(a == &gu[e * l.per_expert[0]..(e + 1) * l.per_expert[0]], "layer {} expert {e}: gate_up differs", l.index);
            ensure!(b == &down[e * l.per_expert[1]..(e + 1) * l.per_expert[1]], "layer {} expert {e}: down differs", l.index);
            ensure!(pad.iter().all(|&z| z == 0), "layer {} expert {e}: padding not zero", l.index);
        }
        eprintln!("verified layer {}", l.index);
    }
    if let Some(h) = packed.tensor(HINTS) {
        ensure!(h.info().kind == Kind::F32 && h.info().shape == [layers[0].n_expert, layers.len()], "{HINTS}: bad shape");
        ensure!(h.f32()?.iter().all(|v| v.is_finite() && *v >= 0.0), "{HINTS}: invalid counts");
        resident_end = resident_end.max(h.info().offset + h.info().byte_len);
    }
    ensure!(first_carrier >= resident_end, "a resident tensor sits after the packed region");
    for (k, v) in src.metadata() {
        if k == "general.alignment" {
            continue;
        }
        let p = packed.get(k).with_context(|| format!("missing KV {k}"))?;
        ensure!(format!("{v:?}") == format!("{p:?}") && value_type(v) == value_type(p), "KV {k} differs");
    }
    println!("OK: {} resident tensors and {} layers x experts match byte for byte", src.tensors().len() - 2 * layers.len(), layers.len());
    Ok(())
}

fn inspect(path: &Path) -> Result<()> {
    let g = open(path)?;
    for key in ["les.moe.version", "les.moe.requires"] {
        println!("{key} = {}", g.get(key).map(|v| v.to_string()).unwrap_or("-".into()));
    }
    let layout = g.get("les.moe.layout").and_then(Value::as_str).context("not LES-packed")?;
    println!("les.moe.layout = {} bytes of JSON", layout.len());
    for t in g.tensors().iter().filter(|t| t.name.ends_with("moe_exps_packed.weight")) {
        println!("{:40} stride {:>9} x {:>3} at data+{}", t.name, t.shape[0], t.shape[3], t.offset);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_refuses_source_and_link_destinations() {
        let dir = std::env::temp_dir().join(format!("les-shred-test-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let src = dir.join("source");
        let dst = dir.join("output");
        fs::write(&src, b"unchanged").unwrap();
        assert!(pack(&src, &src, None).unwrap_err().to_string().contains("already exists"));
        fs::hard_link(&src, &dst).unwrap();
        assert!(pack(&src, &dst, None).unwrap_err().to_string().contains("already exists"));
        fs::remove_file(&dst).unwrap();
        std::os::unix::fs::symlink(&src, &dst).unwrap();
        assert!(pack(&src, &dst, None).unwrap_err().to_string().contains("already exists"));
        assert_eq!(fs::read(&src).unwrap(), b"unchanged");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn expert_names() {
        assert_eq!(expert_layer_of("blk.7.ffn_gate_up_exps.weight"), Some((7, 0)));
        assert_eq!(expert_layer_of("blk.23.ffn_down_exps.weight"), Some((23, 1)));
        assert_eq!(expert_layer_of("blk.7.ffn_gate_up_exps.scale"), None);
        assert_eq!(expert_layer_of("blk.7.ffn_gate_inp.weight"), None);
    }
}
