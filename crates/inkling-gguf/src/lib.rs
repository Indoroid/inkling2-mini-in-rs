//! Checked, little-endian GGUF v3 metadata and borrowed tensor views.
use anyhow::{Context, Result, anyhow, bail, ensure};
use half::{bf16, f16};
use memmap2::Mmap;
use std::{
    collections::{HashMap, HashSet},
    fmt,
    fs::File,
    path::Path,
};

#[derive(Debug)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Array),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        if let Self::String(value) = self {
            Some(value)
        } else {
            None
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Self::U8(v) => Some((*v).into()),
            Self::U16(v) => Some((*v).into()),
            Self::U32(v) => usize::try_from(*v).ok(),
            Self::U64(v) => usize::try_from(*v).ok(),
            Self::I8(v) => usize::try_from(*v).ok(),
            Self::I16(v) => usize::try_from(*v).ok(),
            Self::I32(v) => usize::try_from(*v).ok(),
            Self::I64(v) => usize::try_from(*v).ok(),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub enum Array {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    F32(Vec<f32>),
    Bool(Vec<bool>),
    String(Vec<String>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F64(Vec<f64>),
}

impl fmt::Display for Array {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fn preview<T: fmt::Debug>(
            f: &mut fmt::Formatter<'_>,
            kind: &str,
            values: &[T],
        ) -> fmt::Result {
            let count = values.len();
            write!(f, "arr[{kind}; {count}] {:?}", &values[..count.min(24)])?;
            if count > 24 {
                f.write_str(" ...")?;
            }
            Ok(())
        }
        match self {
            Self::U8(v) => preview(f, "u8", v),
            Self::I8(v) => preview(f, "i8", v),
            Self::U16(v) => preview(f, "u16", v),
            Self::I16(v) => preview(f, "i16", v),
            Self::U32(v) => preview(f, "u32", v),
            Self::I32(v) => preview(f, "i32", v),
            Self::F32(v) => preview(f, "f32", v),
            Self::Bool(v) => preview(f, "bool", v),
            Self::String(v) => preview(f, "str", v),
            Self::U64(v) => preview(f, "u64", v),
            Self::I64(v) => preview(f, "i64", v),
            Self::F64(v) => preview(f, "f64", v),
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Array(values) => write!(f, "{values}"),
            Self::U8(v) => write!(f, "{v}"),
            Self::I8(v) => write!(f, "{v}"),
            Self::U16(v) => write!(f, "{v}"),
            Self::I16(v) => write!(f, "{v}"),
            Self::U32(v) => write!(f, "{v}"),
            Self::I32(v) => write!(f, "{v}"),
            Self::F32(v) => write!(f, "{v:?}"),
            Self::F64(v) => write!(f, "{v:?}"),
            Self::U64(v) => write!(f, "{v}"),
            Self::I64(v) => write!(f, "{v}"),
            Self::Bool(v) => write!(f, "{v}"),
            Self::String(v) => write!(f, "{v:?}"),
        }
    }
}

macro_rules! ggml_types {
    ($($id:literal => $kind:ident ($n:literal, $size:literal)),+ $(,)?) => {
        #[allow(non_camel_case_types)]
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        #[repr(u32)]
        pub enum Kind { $($kind = $id),+ }

        impl Kind {
            pub fn from_id(id: u32) -> Result<Self> {
                match id {
                    $($id => Ok(Self::$kind),)+
                    4 | 5 | 31..=33 | 36..=38 => bail!("removed ggml tensor layout {id}"),
                    _ => bail!("unknown ggml tensor type {id}"),
                }
            }

            /// (Elements per block, bytes per block) from ggml type traits.
            pub fn layout(self) -> (usize, usize) {
                match self { $(Self::$kind => ($n, $size)),+ }
            }

            pub fn row_bytes(self, width: usize) -> Result<usize> {
                let (elements, bytes) = self.layout();
                ensure!(width.is_multiple_of(elements), "{self:?} row width {width} is not a multiple of {elements}");
                (width / elements).checked_mul(bytes).context("tensor row size overflow")
            }
        }
    };
}

ggml_types! {
    0 => F32(1, 4), 1 => F16(1, 2), 2 => Q4_0(32, 18), 3 => Q4_1(32, 20),
    6 => Q5_0(32, 22), 7 => Q5_1(32, 24), 8 => Q8_0(32, 34), 9 => Q8_1(32, 36),
    10 => Q2_K(256, 84), 11 => Q3_K(256, 110), 12 => Q4_K(256, 144),
    13 => Q5_K(256, 176), 14 => Q6_K(256, 210), 15 => Q8_K(256, 292),
    16 => IQ2_XXS(256, 66), 17 => IQ2_XS(256, 74), 18 => IQ3_XXS(256, 98),
    19 => IQ1_S(256, 50), 20 => IQ4_NL(32, 18), 21 => IQ3_S(256, 110),
    22 => IQ2_S(256, 82), 23 => IQ4_XS(256, 136), 24 => I8(1, 1), 25 => I16(1, 2),
    26 => I32(1, 4), 27 => I64(1, 8), 28 => F64(1, 8), 29 => IQ1_M(256, 56),
    30 => BF16(1, 2), 34 => TQ1_0(256, 54), 35 => TQ2_0(256, 66), 39 => MXFP4(32, 17),
    40 => NVFP4(64, 36), 41 => Q1_0(128, 18), 42 => Q2_0(64, 18), 43 => F8_E4M3(1, 1),
}

#[derive(Debug)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<usize>,
    pub kind: Kind,
    /// Offset relative to the aligned tensor data section.
    pub offset: usize,
    pub byte_len: usize,
    row_bytes: usize,
}

#[derive(Clone, Copy)]
pub struct Tensor<'a> {
    info: &'a TensorInfo,
    bytes: &'a [u8],
}

pub enum TypedTensor<'a> {
    F32(&'a [f32]),
    F16(&'a [f16]),
    Bf16(&'a [bf16]),
    Q8_0(&'a [[u8; 34]]),
    Nvfp4(&'a [[u8; 36]]),
}

impl TensorInfo {
    /// Metadata for a tensor whose bytes live outside the mapped file (offset 0).
    pub fn detached(name: String, shape: Vec<usize>, kind: Kind) -> Result<Self> {
        ensure!(
            !shape.is_empty() && !shape.contains(&0),
            "{name}: bad shape {shape:?}"
        );
        let row_bytes = kind.row_bytes(shape[0]).with_context(|| name.clone())?;
        let byte_len = shape[1..]
            .iter()
            .try_fold(row_bytes, |n, &dim| n.checked_mul(dim))
            .with_context(|| format!("{name}: tensor size overflow"))?;
        Ok(Self {
            name,
            shape,
            kind,
            offset: 0,
            byte_len,
            row_bytes,
        })
    }
}

impl<'a> Tensor<'a> {
    /// A view of `info` over caller-supplied bytes, e.g. one expert in a cache slot.
    pub fn with_bytes<'b>(self, bytes: &'b [u8]) -> Tensor<'b>
    where
        'a: 'b,
    {
        Tensor {
            info: self.info,
            bytes,
        }
    }

    /// A tensor with no bytes behind it; only its metadata may be used.
    pub fn detached(info: &'a TensorInfo) -> Self {
        Tensor { info, bytes: &[] }
    }

    pub fn info(self) -> &'a TensorInfo {
        self.info
    }

    pub fn bytes(self) -> &'a [u8] {
        self.bytes
    }

    pub fn row_bytes(self) -> usize {
        self.info.row_bytes
    }

    pub fn row(self, i: usize) -> Option<&'a [u8]> {
        let start = i.checked_mul(self.row_bytes())?;
        self.bytes.get(start..start.checked_add(self.row_bytes())?)
    }

    pub fn typed(self) -> Result<TypedTensor<'a>> {
        use TypedTensor::*;
        let error = || anyhow!("{}: unaligned typed tensor view", self.info.name);
        Ok(match self.info.kind {
            Kind::F32 => F32(bytemuck::try_cast_slice(self.bytes).map_err(|_| error())?),
            Kind::F16 => F16(bytemuck::try_cast_slice(self.bytes).map_err(|_| error())?),
            Kind::BF16 => Bf16(bytemuck::try_cast_slice(self.bytes).map_err(|_| error())?),
            Kind::Q8_0 => Q8_0(self.bytes.as_chunks::<34>().0),
            Kind::NVFP4 => Nvfp4(self.bytes.as_chunks::<36>().0),
            kind => bail!("{}: no typed view for {kind:?}", self.info.name),
        })
    }

    pub fn f32(self) -> Result<&'a [f32]> {
        match self.typed()? {
            TypedTensor::F32(values) => Ok(values),
            _ => bail!("{}: expected F32", self.info.name),
        }
    }
}

pub struct Gguf {
    map: Mmap,
    file: Option<File>,
    metadata: Vec<(String, Value)>,
    tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
    data_start: usize,
    alignment: usize,
}

impl Gguf {
    /// Open a read-only map. The caller must keep the underlying file immutable
    /// and untruncated for the lifetime of this mapping.
    ///
    /// # Safety
    /// No process may modify or truncate the mapped file while it is in use.
    pub unsafe fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).with_context(|| path.display().to_string())?;
        // SAFETY: the caller promises the mapped file will remain immutable.
        let map = unsafe { Mmap::map(&file) }.with_context(|| path.display().to_string())?;
        Self::parse(map, Some(file)).with_context(|| format!("GGUF {}", path.display()))
    }

    fn parse(map: Mmap, file: Option<File>) -> Result<Self> {
        let mut r = Reader {
            bytes: &map,
            pos: 0,
        };
        ensure!(r.take(4)? == b"GGUF", "expected little-endian GGUF magic");
        let version = r.u32()?;
        ensure!(
            version == 3,
            "unsupported GGUF version {version}, expected 3"
        );
        let tensors_count = r.len()?;
        let kv_count = r.len()?;
        ensure!(
            kv_count <= r.remaining() / 13,
            "invalid KV count {kv_count}"
        );
        let mut metadata = Vec::new();
        let mut keys = HashSet::new();
        let mut alignment = 32;
        for _ in 0..kv_count {
            let key = r.string()?;
            ensure!(keys.insert(key.clone()), "duplicate KV key {key}");
            let kind = r.u32()?;
            let value = r
                .value(kind)
                .with_context(|| format!("metadata key {key}"))?;
            if key == "general.alignment" {
                let Value::U32(value) = value else {
                    bail!("general.alignment must be U32");
                };
                alignment = value as usize;
                ensure!(
                    alignment.is_power_of_two(),
                    "invalid tensor alignment {alignment}"
                );
            }
            if key == "general.architecture" && value.as_str() == Some("inkling2") {
                bail!("legacy inkling2 GGUF layout, expected inkling2_loop");
            }
            metadata.push((key, value));
        }

        ensure!(
            tensors_count <= r.remaining() / 32,
            "invalid tensor count {tensors_count}"
        );
        let mut tensors = Vec::new();
        let mut tensor_index = HashMap::new();
        for i in 0..tensors_count {
            let name = r.string()?;
            ensure!(
                tensor_index.insert(name.clone(), i).is_none(),
                "duplicate tensor {name}"
            );
            let rank = r.u32()?;
            ensure!(
                (1..=4).contains(&rank),
                "{name}: invalid tensor rank {rank}"
            );
            let shape = (0..rank).map(|_| r.len()).collect::<Result<Vec<_>>>()?;
            ensure!(!shape.contains(&0), "{name}: zero tensor dimension");
            let kind = Kind::from_id(r.u32()?).with_context(|| name.clone())?;
            let offset = r.len()?;
            ensure!(
                offset.is_multiple_of(alignment),
                "{name}: unaligned tensor offset {offset}"
            );
            let row_bytes = kind.row_bytes(shape[0]).with_context(|| name.clone())?;
            let byte_len = shape[1..]
                .iter()
                .try_fold(row_bytes, |n, &dim| n.checked_mul(dim))
                .with_context(|| format!("{name}: tensor size overflow"))?;
            tensors.push(TensorInfo {
                name,
                shape,
                kind,
                offset,
                byte_len,
                row_bytes,
            });
        }
        let data_start = r
            .pos
            .checked_next_multiple_of(alignment)
            .context("data offset overflow")?;
        let data_len = map
            .len()
            .checked_sub(data_start)
            .context("missing tensor data section")?;
        let mut sorted: Vec<_> = tensors.iter().collect();
        sorted.sort_unstable_by_key(|t| t.offset);
        let mut previous_end = 0;
        for t in sorted {
            ensure!(
                t.offset >= previous_end,
                "{}: overlapping tensor ranges",
                t.name
            );
            previous_end = t
                .offset
                .checked_add(t.byte_len)
                .context("tensor range overflow")?;
            ensure!(
                previous_end <= data_len,
                "{}: tensor exceeds mapped file",
                t.name
            );
        }
        Ok(Self {
            map,
            file,
            metadata,
            tensors,
            tensor_index,
            data_start,
            alignment,
        })
    }

    /// The same file descriptor used to create the mapping.
    pub fn file(&self) -> &File {
        self.file.as_ref().expect("file-backed GGUF")
    }

    pub fn metadata(&self) -> &[(String, Value)] {
        &self.metadata
    }
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    pub fn data_start(&self) -> usize {
        self.data_start
    }
    pub fn alignment(&self) -> usize {
        self.alignment
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    }

    /// Asks the kernel to read `info`'s bytes ahead (`MADV_WILLNEED`).
    pub fn will_need(&self, info: &TensorInfo) -> Result<()> {
        let start = self.data_start + info.offset;
        Ok(self
            .map
            .advise_range(memmap2::Advice::WillNeed, start, info.byte_len)?)
    }

    pub fn tensor(&self, name: &str) -> Option<Tensor<'_>> {
        let info = &self.tensors[*self.tensor_index.get(name)?];
        let start = self.data_start + info.offset;
        Some(Tensor {
            info,
            bytes: &self.map[start..start + info.byte_len],
        })
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

macro_rules! read_number {
    ($($name:ident),+) => {
        $(fn $name(&mut self) -> Result<$name> {
            Ok(<$name>::from_le_bytes(self.take(std::mem::size_of::<$name>())?.try_into().unwrap()))
        })+
    };
}

impl<'a> Reader<'a> {
    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(
            n <= self.remaining(),
            "truncated GGUF header at byte {}",
            self.pos
        );
        let start = self.pos;
        self.pos += n;
        Ok(&self.bytes[start..self.pos])
    }

    read_number!(u8, i8, u16, i16, u32, i32, f32, u64, i64, f64);

    fn len(&mut self) -> Result<usize> {
        usize::try_from(self.u64()?).context("length does not fit usize")
    }

    fn bool(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            b => bail!("invalid GGUF bool {b}"),
        }
    }

    fn string(&mut self) -> Result<String> {
        let len = self.len()?;
        Ok(std::str::from_utf8(self.take(len)?)?.to_owned())
    }

    fn value(&mut self, kind: u32) -> Result<Value> {
        Ok(match kind {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.i8()?),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.i16()?),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.i32()?),
            6 => Value::F32(self.f32()?),
            7 => Value::Bool(self.bool()?),
            8 => Value::String(self.string()?),
            9 => Value::Array(self.array()?),
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.i64()?),
            12 => Value::F64(self.f64()?),
            _ => bail!("unknown GGUF KV type {kind}"),
        })
    }

    fn array(&mut self) -> Result<Array> {
        let kind = self.u32()?;
        let len = self.len()?;
        macro_rules! elements {
            ($bytes:literal, $variant:ident, $method:ident) => {{
                ensure!(
                    len <= self.remaining() / $bytes,
                    "invalid GGUF array length {len}"
                );
                Array::$variant((0..len).map(|_| self.$method()).collect::<Result<_>>()?)
            }};
        }
        Ok(match kind {
            0 => elements!(1, U8, u8),
            1 => elements!(1, I8, i8),
            2 => elements!(2, U16, u16),
            3 => elements!(2, I16, i16),
            4 => elements!(4, U32, u32),
            5 => elements!(4, I32, i32),
            6 => elements!(4, F32, f32),
            7 => elements!(1, Bool, bool),
            8 => elements!(8, String, string),
            10 => elements!(8, U64, u64),
            11 => elements!(8, I64, i64),
            12 => elements!(8, F64, f64),
            _ => bail!("unsupported GGUF array element type {kind}"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use memmap2::MmapMut;

    fn string(out: &mut Vec<u8>, text: &str) {
        out.extend_from_slice(&(text.len() as u64).to_le_bytes());
        out.extend_from_slice(text.as_bytes());
    }

    fn file(kind: u32, offset: u64) -> Vec<u8> {
        let mut data = b"GGUF".to_vec();
        data.extend(3u32.to_le_bytes());
        data.extend(1u64.to_le_bytes());
        data.extend(1u64.to_le_bytes());
        string(&mut data, "sample.flags");
        data.extend(9u32.to_le_bytes());
        data.extend(7u32.to_le_bytes());
        data.extend(2u64.to_le_bytes());
        data.extend([1, 0]);
        string(&mut data, "sample.weight");
        data.extend(1u32.to_le_bytes());
        data.extend(1u64.to_le_bytes());
        data.extend(kind.to_le_bytes());
        data.extend(offset.to_le_bytes());
        data.resize(data.len().next_multiple_of(32), 0);
        data.extend(1.25f32.to_le_bytes());
        data
    }

    fn parse(data: &[u8]) -> Result<Gguf> {
        let mut map = MmapMut::map_anon(data.len())?;
        map.copy_from_slice(data);
        Gguf::parse(map.make_read_only()?, None)
    }

    #[test]
    fn checked_view() {
        let gguf = parse(&file(0, 0)).unwrap();
        assert!(
            matches!(gguf.get("sample.flags"), Some(Value::Array(Array::Bool(v))) if v == &[true, false])
        );
        let tensor = gguf.tensor("sample.weight").unwrap();
        assert_eq!(tensor.f32().unwrap(), &[1.25]);
        assert!(tensor.row(1).is_none());
    }

    #[test]
    fn rejects_bad_tensor_directory() {
        for (kind, offset, expected) in [
            (4, 0, "removed ggml tensor layout 4"),
            (99, 0, "unknown ggml tensor type 99"),
            (0, 1, "unaligned tensor offset"),
            (0, 32, "tensor exceeds mapped file"),
            (8, 0, "is not a multiple of 32"),
        ] {
            let error = parse(&file(kind, offset)).err().unwrap();
            assert!(format!("{error:#}").contains(expected), "{error:#}");
        }
        let truncated = file(0, 0);
        assert!(parse(&truncated[..truncated.len() - 1]).is_err());
    }
}
