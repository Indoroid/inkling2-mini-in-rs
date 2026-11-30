//! Scalar row operations and the independent NASM linkage test.
pub mod fast;

#[cfg(test)]
mod fast_tests;

use half::{bf16, f16};
use inkling_gguf::{Kind, Tensor};
use rayon::prelude::*;

const FP4: [f32; 16] = [
    0., 1., 2., 3., 4., 6., 8., 12., 0., -1., -2., -3., -4., -6., -8., -12.,
];

const UE4M3: [f32; 256] = {
    let mut values = [0.; 256];
    let mut i = 1;
    while i < 256 {
        let exponent = (i >> 3) & 15;
        let mantissa = (i & 7) as f32;
        // ggml decodes a half-scale to pair with the doubled E2M1 table.
        values[i] = if i == 127 {
            0.
        } else if exponent == 0 {
            mantissa / 1024.
        } else {
            (8. + mantissa) * (1 << (exponent - 1)) as f32 / 1024.
        };
        i += 1;
    }
    values
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Math {
    F32,
    /// Reproduce the CPU backend's activation operand conversions, using scalar F32 dots.
    Ggml,
    /// Batched ggml projection reduction, evaluated one input row at a time.
    GgmlBatch,
}

#[derive(Clone, Copy)]
pub struct Matrix<'a>(Tensor<'a>);

impl<'a> Matrix<'a> {
    pub fn new(tensor: Tensor<'a>) -> Option<Self> {
        matches!(
            tensor.info().kind,
            Kind::Q8_0 | Kind::NVFP4 | Kind::BF16 | Kind::F32
        )
        .then_some(Self(tensor))
    }

    /// The same matrix metadata over other bytes, such as one cached expert.
    pub fn with_bytes<'b>(self, bytes: &'b [u8]) -> Matrix<'b>
    where
        'a: 'b,
    {
        Matrix(self.0.with_bytes(bytes))
    }

    pub fn row(self, index: usize) -> Vec<f32> {
        let mut values = vec![0.; self.0.info().shape[0]];
        self.row_into(index, &mut values);
        values
    }

    pub fn row_into(self, index: usize, output: &mut [f32]) {
        let row = self.0.row(index).expect("bound tensor row");
        assert_eq!(output.len(), self.0.info().shape[0]);
        match self.0.info().kind {
            Kind::F32 => {
                for (y, &b) in output.iter_mut().zip(row.as_chunks::<4>().0) {
                    *y = f32::from_le_bytes(b);
                }
            }
            Kind::BF16 => {
                for (y, &b) in output.iter_mut().zip(row.as_chunks::<2>().0) {
                    *y = bf16::from_le_bytes(b).to_f32();
                }
            }
            Kind::Q8_0 => {
                for (block, values) in row
                    .as_chunks::<34>()
                    .0
                    .iter()
                    .zip(output.chunks_exact_mut(32))
                {
                    let scale = q8_scale(block);
                    for (&q, y) in block[2..].iter().zip(values) {
                        *y = f32::from(q as i8) * scale;
                    }
                }
            }
            Kind::NVFP4 => {
                for ((scale, quants), values) in row
                    .as_chunks::<36>()
                    .0
                    .iter()
                    .flat_map(nvfp4_groups)
                    .zip(output.chunks_exact_mut(16))
                {
                    for (i, &q) in quants.iter().enumerate() {
                        values[i] = FP4[(q & 15) as usize] * scale;
                        values[i + 8] = FP4[(q >> 4) as usize] * scale;
                    }
                }
            }
            _ => unreachable!("validated matrix kind"),
        }
    }

    pub fn mul(self, x: &[f32], math: Math) -> Vec<f32> {
        self.mul_rows(x, 0, self.0.info().shape.get(1).copied().unwrap_or(1), math)
    }

    pub fn mul_rows(self, x: &[f32], first: usize, rows: usize, math: Math) -> Vec<f32> {
        assert_eq!(x.len(), self.0.info().shape[0]);
        let row_len = self.0.row_bytes();
        let bytes = &self.0.bytes()[first * row_len..(first + rows) * row_len];
        let kind = self.0.info().kind;
        let q8 = (math != Math::F32 && matches!(kind, Kind::Q8_0 | Kind::NVFP4))
            .then(|| q8_activation(x));
        let bf16_x = (math != Math::F32 && kind == Kind::BF16).then(|| {
            x.iter()
                .map(|&v| bf16::from_f32(v).to_f32())
                .collect::<Vec<_>>()
        });
        let row_dot = |row: &[u8]| {
            if let Some(input) = &q8 {
                dot_quantized(kind, row, input)
            } else if math != Math::F32 && kind == Kind::F32 {
                let weights = row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&w| f32::from_le_bytes(w));
                dot(weights.zip(x.iter().copied()), x.len(), math)
            } else if let Some(input) = &bf16_x {
                dot_bf16(row, input, math == Math::GgmlBatch)
            } else {
                dot_row(kind, row, x)
            }
        };
        if rows * x.len() >= 512 * 1024 {
            bytes
                .par_chunks_exact(row_len)
                .with_min_len(32)
                .map(row_dot)
                .collect()
        } else {
            bytes.chunks_exact(row_len).map(row_dot).collect()
        }
    }
}

pub fn dot_f32(a: &[f32], b: &[f32], math: Math) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    dot(a.iter().copied().zip(b.iter().copied()), a.len(), math)
}

fn dot(pairs: impl Iterator<Item = (f32, f32)>, width: usize, math: Math) -> f32 {
    match math {
        Math::F32 => pairs.map(|(a, b)| a * b).sum(),
        Math::Ggml => dot_cpu_f32(pairs, width, false),
        Math::GgmlBatch => {
            let mut accumulators = [0.0_f32; 16];
            for (i, (a, b)) in pairs.enumerate() {
                let acc = &mut accumulators[i % 16];
                *acc = a.mul_add(b, *acc);
            }
            reduce16(accumulators)
        }
    }
}

/// The CPU widens its F16 keys before the F32 dot, then reduces the four
/// accumulators in adjacent pairs.
pub fn dot_f16_key(query: &[f32], widened_key: &[f32]) -> f32 {
    debug_assert_eq!(query.len(), widened_key.len());
    dot_cpu_f32(
        query.iter().copied().zip(widened_key.iter().copied()),
        query.len(),
        true,
    )
}

/// Match the native CPU's F32 dot reduction using scalar fused operations.
fn dot_cpu_f32(mut pairs: impl Iterator<Item = (f32, f32)>, width: usize, adjacent: bool) -> f32 {
    let mut partials = [0.0_f32; 64];
    for _ in 0..width / 64 {
        for (sum, (a, b)) in partials.iter_mut().zip(pairs.by_ref()) {
            *sum = a.mul_add(b, *sum);
        }
    }
    let lanes = std::array::from_fn(|i| {
        let a = partials[i];
        let b = partials[i + 16];
        let c = partials[i + 32];
        let d = partials[i + 48];
        if adjacent {
            (a + b) + (c + d)
        } else {
            (a + c) + (b + d)
        }
    });
    let mut sum = reduce16(lanes);
    let separate = width % 64 / 4 * 4;
    for (i, (a, b)) in pairs.enumerate() {
        if i < separate {
            sum += a * b;
        } else {
            sum = a.mul_add(b, sum);
        }
    }
    sum
}

fn dot_bf16(row: &[u8], input: &[f32], batched: bool) -> f32 {
    let weights = row.as_chunks::<2>().0;
    let mut accumulators = [0.0_f32; 32];
    let lanes = if batched { 16 } else { 32 };
    for (i, (w, x)) in weights
        .as_chunks::<2>()
        .0
        .iter()
        .zip(input.as_chunks::<2>().0)
        .enumerate()
    {
        let sum = &mut accumulators[i % lanes];
        let high = bf16::from_le_bytes(w[1]).to_f32().mul_add(x[1], *sum);
        *sum = bf16::from_le_bytes(w[0]).to_f32().mul_add(x[0], high);
    }
    let ([a, b], _) = accumulators.as_chunks::<16>() else {
        unreachable!()
    };
    let mut sum = f64::from(reduce16(*a)) + f64::from(reduce16(*b));
    if !input.len().is_multiple_of(2) {
        sum += f64::from(
            bf16::from_le_bytes(*weights.last().unwrap()).to_f32() * input[input.len() - 1],
        );
    }
    sum as f32
}

fn reduce16(lanes: [f32; 16]) -> f32 {
    reduce8(std::array::from_fn(|i| lanes[i] + lanes[i + 8]))
}

fn reduce8([a, b, c, d, e, f, g, h]: [f32; 8]) -> f32 {
    ((a + e) + (c + g)) + ((b + f) + (d + h))
}

struct ActivationBlock {
    scale: f32,
    quants: [f32; 32],
}

fn q8_activation(input: &[f32]) -> Vec<ActivationBlock> {
    input
        .as_chunks::<32>()
        .0
        .iter()
        .map(|block| {
            let max = block.iter().fold(0.0_f32, |max, &x| max.max(x.abs()));
            let scale = f16::from_f32(max / 127.0).to_f32();
            let inv = if max == 0.0 { 0.0 } else { 127.0 / max };
            ActivationBlock {
                scale,
                quants: block.map(|x| (x * inv).round_ties_even()),
            }
        })
        .collect()
}

// Match CPU vec-dot/llamafile block scaling and addition order. Products and
// sums of four small integer-coded operands are exact in F32.
fn dot_quantized(kind: Kind, row: &[u8], input: &[ActivationBlock]) -> f32 {
    let mut lanes = [0.0_f32; 8];
    match kind {
        Kind::Q8_0 => {
            for (block, x) in row.as_chunks::<34>().0.iter().zip(input) {
                let scale = q8_scale(block) * x.scale;
                let weights = block[2..].as_chunks::<4>().0;
                for ((lane, w), x) in lanes
                    .iter_mut()
                    .zip(weights)
                    .zip(x.quants.as_chunks::<4>().0)
                {
                    let p = w
                        .iter()
                        .zip(x)
                        .map(|(&w, &x)| f32::from(w as i8) * x)
                        .sum::<f32>();
                    *lane = scale.mul_add(p, *lane);
                }
            }
        }
        Kind::NVFP4 => {
            for (block, x) in row.as_chunks::<36>().0.iter().zip(input.as_chunks::<2>().0) {
                for (group, (scale, w)) in nvfp4_groups(block).enumerate() {
                    let operand = &x[group / 2];
                    let scale = scale * operand.scale;
                    let start = (group % 2) * 4;
                    for (i, lane) in lanes[start..start + 4].iter_mut().enumerate() {
                        let sum = (0..4)
                            .map(|j| {
                                let value = w[i % 2 * 4 + j];
                                let v = if i < 2 { value & 15 } else { value >> 4 };
                                FP4[v as usize] * operand.quants[start * 4 + i * 4 + j]
                            })
                            .sum::<f32>();
                        *lane = scale.mul_add(sum, *lane);
                    }
                }
            }
        }
        _ => unreachable!("validated quantized matrix kind"),
    }
    reduce8(lanes)
}

fn q8_scale(block: &[u8; 34]) -> f32 {
    f16::from_le_bytes([block[0], block[1]]).to_f32()
}

fn nvfp4_groups(block: &[u8; 36]) -> impl Iterator<Item = (f32, &[u8; 8])> {
    block[..4]
        .iter()
        .zip(block[4..].as_chunks::<8>().0)
        .map(|(&scale, quants)| (UE4M3[scale as usize], quants))
}

fn dot_row(kind: Kind, row: &[u8], x: &[f32]) -> f32 {
    match kind {
        Kind::F32 => row
            .as_chunks::<4>()
            .0
            .iter()
            .zip(x)
            .map(|(&w, &v)| f32::from_le_bytes(w) * v)
            .sum(),
        Kind::BF16 => row
            .as_chunks::<2>()
            .0
            .iter()
            .zip(x)
            .map(|(&w, &v)| bf16::from_le_bytes(w).to_f32() * v)
            .sum(),
        Kind::Q8_0 => row
            .as_chunks::<34>()
            .0
            .iter()
            .zip(x.as_chunks::<32>().0)
            .map(|(block, input)| {
                let sum: f32 = block[2..]
                    .iter()
                    .zip(input)
                    .map(|(&q, &v)| f32::from(q as i8) * v)
                    .sum();
                q8_scale(block) * sum
            })
            .sum(),
        Kind::NVFP4 => row
            .as_chunks::<36>()
            .0
            .iter()
            .flat_map(nvfp4_groups)
            .zip(x.as_chunks::<16>().0)
            .map(|((scale, quants), input)| {
                let lo: f32 = quants
                    .iter()
                    .zip(&input[..8])
                    .map(|(&q, &v)| FP4[(q & 15) as usize] * v)
                    .sum();
                let hi: f32 = quants
                    .iter()
                    .zip(&input[8..])
                    .map(|(&q, &v)| FP4[(q >> 4) as usize] * v)
                    .sum();
                scale * (lo + hi)
            })
            .sum(),
        _ => unreachable!("validated matrix kind"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" {
        fn inkling_dot16(a: *const f32, b: *const f32) -> f32;
    }

    #[test]
    fn nasm_matches_scalar() {
        let a: [f32; 16] = std::array::from_fn(|i| (i as f32 - 7.5) * 0.25);
        let b: [f32; 16] = std::array::from_fn(|i| (i % 5) as f32 - 2.);
        let expected: f32 = a.iter().zip(&b).map(|(a, b)| a * b).sum();
        // SAFETY: the two arrays have the 16 elements the SysV callee reads.
        let actual = unsafe { inkling_dot16(a.as_ptr(), b.as_ptr()) };
        assert_eq!(actual, expected);
    }

    #[test]
    fn nvfp4_group_order_and_scale() {
        let mut block = [0u8; 36];
        block[..4].copy_from_slice(&[56, 64, 0, 127]);
        block[4..].fill(0xf1);
        let mut x = [0.; 64];
        x[0] = 1.;
        x[8] = 1.;
        x[16] = 3.;
        x[24] = 1.;
        x[32..].fill(123.);
        assert_eq!(dot_row(Kind::NVFP4, &block, &x), -14.5);
    }
}
