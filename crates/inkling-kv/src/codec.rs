use crate::{HEAD_DIM, Head, KV_HEADS, Row, simd};
use half::f16;
use std::{fmt, str::FromStr};

/// Storage format for one side of the cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CacheType {
    F32,
    #[default]
    F16,
    Bf16,
    F8E4M3,
    /// Unit-scale E5M2, round to nearest even, preserve signed zero and
    /// subnormals, saturate infinities and overflow to +/-57344, canonical NaN.
    F8E5M2,
    Q8_0,
    Q5_0,
    Q5_1,
    Q4_0,
    Q4_1,
    Iq4Nl,
    /// Signed two's complement nibbles with one little-endian F16 scale per
    /// head. In each run of 32 channels the first 16 use the low nibbles.
    /// Codes use [-7, 7] with nearest-even rounding against the F32 scale
    /// max(abs(x))/7. A scale rounded to zero stores zero codes.
    Int4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParseCacheTypeError;

impl fmt::Display for ParseCacheTypeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "expected one of: ")?;
        for (i, ty) in CacheType::ALL.iter().enumerate() {
            if i != 0 {
                write!(f, ", ")?;
            }
            write!(f, "{ty}")?;
        }
        Ok(())
    }
}

impl std::error::Error for ParseCacheTypeError {}

impl FromStr for CacheType {
    type Err = ParseCacheTypeError;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|ty| ty.name() == name)
            .ok_or(ParseCacheTypeError)
    }
}

impl fmt::Display for CacheType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl CacheType {
    pub const ALL: [Self; 12] = [
        Self::F32,
        Self::F16,
        Self::Bf16,
        Self::F8E4M3,
        Self::F8E5M2,
        Self::Q8_0,
        Self::Q5_0,
        Self::Q5_1,
        Self::Q4_0,
        Self::Q4_1,
        Self::Iq4Nl,
        Self::Int4,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::F8E4M3 => "f8_e4m3",
            Self::F8E5M2 => "f8_e5m2",
            Self::Q8_0 => "q8_0",
            Self::Q5_0 => "q5_0",
            Self::Q5_1 => "q5_1",
            Self::Q4_0 => "q4_0",
            Self::Q4_1 => "q4_1",
            Self::Iq4Nl => "iq4_nl",
            Self::Int4 => "int4",
        }
    }

    pub const fn head_bytes(self) -> usize {
        match self {
            Self::F32 => 512,
            Self::F16 | Self::Bf16 => 256,
            Self::F8E4M3 | Self::F8E5M2 => 128,
            Self::Int4 => 66,
            _ => 4 * self.block_bytes(),
        }
    }

    pub const fn row_bytes(self) -> usize {
        KV_HEADS * self.head_bytes()
    }

    pub(crate) const fn block_bytes(self) -> usize {
        match self {
            Self::Q8_0 => 34,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q4_0 | Self::Iq4Nl => 18,
            Self::Q4_1 => 20,
            _ => unreachable!(),
        }
    }

    pub const fn supports_quest(self) -> bool {
        !self.affine()
    }

    pub(crate) const fn affine(self) -> bool {
        matches!(self, Self::Q4_1 | Self::Q5_1)
    }

    pub(crate) const fn integer(self) -> bool {
        !matches!(
            self,
            Self::F32 | Self::F16 | Self::Bf16 | Self::F8E4M3 | Self::F8E5M2
        )
    }

    /// Encode one row with the ggml reference rounding. Integer codecs expect
    /// finite model activations.
    pub fn store(self, src: &Row, dst: &mut [u8]) {
        self.store_row(src, dst, false);
    }

    /// Encode with the ggml x86 cache-store rounding for F16 and Q8_0.
    pub fn store_cpu(self, src: &Row, dst: &mut [u8]) {
        self.store_row(src, dst, true);
    }

    pub fn store_cpu_fast(self, src: &Row, dst: &mut [u8]) {
        assert_eq!(dst.len(), self.row_bytes());
        if let Some(encode) = self.asm_encode_float() {
            // SAFETY: one full packed row of the selected format.
            unsafe { encode(src, dst.as_mut_ptr()) };
            return;
        }
        let Some(encode) = self.asm_encode_int() else {
            self.store_cpu(src, dst);
            return;
        };
        let (channels, bytes) = if self == Self::Int4 {
            (HEAD_DIM, self.head_bytes())
        } else {
            (32, self.block_bytes())
        };
        for (x, packed) in src.chunks_exact(channels).zip(dst.chunks_exact_mut(bytes)) {
            let (d, id) = match self {
                Self::Q8_0 => {
                    let max = simd::abs_max(x);
                    (max / 127.0, if max == 0.0 { 0.0 } else { 127.0 / max })
                }
                Self::Q4_0 => {
                    let d = signed_abs_max(x) / -8.0;
                    (d, reciprocal(d))
                }
                Self::Int4 => {
                    let d = simd::abs_max(x) / 7.0;
                    (
                        d,
                        if f16::from_f32(d).to_f32() == 0.0 {
                            0.0
                        } else {
                            reciprocal(d)
                        },
                    )
                }
                _ => unreachable!(),
            };
            put_scale(packed, d);
            for (x, output) in x
                .as_chunks::<32>()
                .0
                .iter()
                .zip(packed[2..].chunks_exact_mut((bytes - 2) / (channels / 32)))
            {
                // SAFETY: each block is exactly 32 input values with the codec's code width.
                unsafe { encode(x.as_ptr(), output.as_mut_ptr(), id) };
            }
        }
    }

    fn store_row(self, src: &Row, dst: &mut [u8], cpu: bool) {
        assert_eq!(dst.len(), self.row_bytes());
        if self.integer() {
            let (channels, bytes) = if self == Self::Int4 {
                (HEAD_DIM, self.head_bytes())
            } else {
                (32, self.block_bytes())
            };
            for (src, dst) in src.chunks_exact(channels).zip(dst.chunks_exact_mut(bytes)) {
                store_block(self, src, dst, cpu);
            }
        } else {
            simd::store_float(self, src, dst, cpu);
        }
    }

    pub fn decode(self, src: &[u8], dst: &mut Row) {
        assert_eq!(src.len(), self.row_bytes());
        for (i, head) in dst.as_chunks_mut::<HEAD_DIM>().0.iter_mut().enumerate() {
            self.decode_head(src, i, head);
        }
    }

    pub fn decode_head(self, row: &[u8], head: usize, dst: &mut Head) {
        simd::decode(self, self.head(row, head), dst);
    }

    pub(crate) fn head(self, row: &[u8], head: usize) -> &[u8] {
        assert_eq!(row.len(), self.row_bytes());
        assert!(head < KV_HEADS);
        let bytes = self.head_bytes();
        &row[head * bytes..][..bytes]
    }
}

pub(crate) fn scale(bytes: &[u8]) -> f32 {
    f16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
}

fn put_scale(bytes: &mut [u8], scale: f32) {
    bytes[..2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
}

fn reciprocal(d: f32) -> f32 {
    if d == 0.0 { 0.0 } else { 1.0 / d }
}

pub(crate) const IQ4_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn store_block(ty: CacheType, x: &[f32], dst: &mut [u8], cpu: bool) {
    match ty {
        CacheType::Int4 => {
            let d = simd::abs_max(x) / 7.0;
            put_scale(dst, d);
            let id = if scale(dst) == 0.0 {
                0.0
            } else {
                reciprocal(d)
            };
            for (src, packed) in x
                .as_chunks::<32>()
                .0
                .iter()
                .zip(dst[2..].as_chunks_mut::<16>().0)
            {
                let codes = simd::quantize_32(src, id, 0.0, 0.0, 7, simd::Rounding::Even);
                simd::pack_nibbles(&codes, packed);
            }
        }
        CacheType::Q8_0 => {
            let x = x.try_into().unwrap();
            let (d, codes) = if cpu {
                q8_cpu(x)
            } else {
                let d = simd::abs_max(x) / 127.0;
                let codes =
                    simd::quantize_32(x, reciprocal(d), 0.0, 0.0, 127, simd::Rounding::Away);
                (d, codes)
            };
            put_scale(dst, d);
            dst[2..].copy_from_slice(&codes);
        }
        CacheType::Iq4Nl => store_iq4(x, dst),
        _ => {
            let five = matches!(ty, CacheType::Q5_0 | CacheType::Q5_1);
            let limit = if five { 31 } else { 15 };
            let mid = (limit + 1) / 2;
            let (d, min, offset, header) = if ty.affine() {
                let (min, max) = strict_min_max(x);
                put_scale(&mut dst[2..], min);
                ((max - min) / limit as f32, min, 0.5, 4)
            } else {
                (signed_abs_max(x) / -(mid as f32), 0.0, mid as f32 + 0.5, 2)
            };
            put_scale(dst, d);
            let codes = simd::quantize_32(
                x.try_into().unwrap(),
                reciprocal(d),
                min,
                offset,
                limit,
                simd::Rounding::Truncate,
            );
            let low_offset = header + if five { 4 } else { 0 };
            pack_nibbles(&codes, &mut dst[low_offset..]);
            if five {
                let high_bits = simd::fifth_bits(&codes);
                dst[header..low_offset].copy_from_slice(&high_bits.to_le_bytes());
            }
        }
    }
}

/// Return the unrounded Q8 scale for computing the Q8_1 block sum.
pub(crate) fn q8_cpu(src: &[f32; 32]) -> (f32, [u8; 32]) {
    let max = simd::abs_max(src);
    let d = max / 127.0;
    let id = if max == 0.0 { 0.0 } else { 127.0 / max };
    (
        d,
        simd::quantize_32(src, id, 0.0, 0.0, 127, simd::Rounding::Even),
    )
}

fn pack_nibbles(codes: &[u8; 32], dst: &mut [u8]) {
    simd::pack_nibbles(codes, dst.try_into().unwrap());
}

fn strict_min_max(x: &[f32]) -> (f32, f32) {
    let (mut min, mut max) = (f32::MAX, -f32::MAX);
    for &v in x {
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
    }
    (min, max)
}

fn signed_abs_max(x: &[f32]) -> f32 {
    let mut max = 0.0_f32;
    for &value in x {
        if value.abs() > max.abs() {
            max = value;
        }
    }
    max
}

fn store_iq4(x: &[f32], dst: &mut [u8]) {
    let max = signed_abs_max(x);
    // ggml skips fitting in this case and leaves its code scratch
    // uninitialized. With a zero scale, select the canonical all-zero codes.
    if max.abs() < 1e-15 {
        dst.fill(0);
        return;
    }

    // This is the ntry=-1 path of quantize_row_iq4_nl_ref. The integer
    // codes come from the initial fit, then the scale is refined.
    let id = 1.0 / (max / f32::from(IQ4_VALUES[0]));
    let mut codes = [0; 32];
    let (mut sum_qx, mut sum_q2) = (0.0, 0.0);
    for (code, &value) in codes.iter_mut().zip(x) {
        let scaled = id * value;
        let index = IQ4_VALUES
            .windows(2)
            .filter(|v| scaled >= 0.5 * (f32::from(v[0]) + f32::from(v[1])))
            .count();
        *code = index as u8;
        let q = f32::from(IQ4_VALUES[index]);
        let weight = value * value;
        sum_qx += weight * q * value;
        sum_q2 += weight * q * q;
    }
    let d = if sum_q2 > 0.0 { sum_qx / sum_q2 } else { 0.0 };
    put_scale(dst, d);
    pack_nibbles(&codes, &mut dst[2..]);
}
