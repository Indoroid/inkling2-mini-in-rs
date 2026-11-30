use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use inkling_gguf::{Gguf, Tensor, TypedTensor};
use rayon::prelude::*;
use std::arch::x86_64::*;

#[derive(Clone, Copy)]
enum Weights<'a> {
    Bf16(&'a [bf16]),
    F32(&'a [f32]),
}

pub(crate) struct Linear<'a> {
    weights: Weights<'a>,
    bias: Option<&'a [f32]>,
    inputs: usize,
    outputs: usize,
}

pub(crate) fn tensor<'a>(gguf: &'a Gguf, name: &str, shape: &[usize]) -> Result<Tensor<'a>> {
    let tensor = gguf
        .tensor(name)
        .with_context(|| format!("missing {name}"))?;
    ensure!(
        tensor.info().shape == shape,
        "{name}: expected shape {shape:?}, got {:?}",
        tensor.info().shape
    );
    Ok(tensor)
}

impl<'a> Linear<'a> {
    pub fn bind(
        gguf: &'a Gguf,
        name: &str,
        shape: &[usize],
        bias: Option<&'a [f32]>,
    ) -> Result<Self> {
        let (&outputs, input_dims) = shape.split_last().unwrap();
        let inputs: usize = input_dims.iter().product();
        let weights = match tensor(gguf, name, shape)?.typed()? {
            TypedTensor::Bf16(slice) => {
                ensure!(
                    inputs.is_multiple_of(32),
                    "{name}: BF16 input width must be a multiple of 32"
                );
                Weights::Bf16(slice)
            }
            TypedTensor::F32(slice) => Weights::F32(slice),
            _ => bail!("{name}: expected BF16 or F32 weights"),
        };
        Ok(Self {
            weights,
            bias,
            inputs,
            outputs,
        })
    }

    pub fn apply(&self, input: &[f32], fast: bool) -> Vec<f32> {
        let mut output = vec![0.0; input.len() / self.inputs * self.outputs];
        let cols = self.inputs;
        let rows = self.outputs;
        match self.weights {
            Weights::Bf16(weights) if fast => {
                // Round the right operand once, as in ggml's BF16 matmul.
                let rounded: Vec<_> = input.par_iter().map(|&x| bf16::from_f32(x)).collect();
                const TILE: usize = 4;
                output
                    .par_chunks_mut(TILE * rows)
                    .enumerate()
                    .for_each(|(i, out)| {
                        let start = TILE * i * cols;
                        let inputs = &rounded[start..start + out.len() / rows * cols];
                        // SAFETY: the encoder checked AVX-512 BF16 support; input and
                        // weights are complete rows of equal widths divisible by 32.
                        unsafe {
                            match out.len() / rows {
                                4 => bf16_tile::<4>(weights, inputs, out, cols, rows, self.bias),
                                3 => bf16_tile::<3>(weights, inputs, out, cols, rows, self.bias),
                                2 => bf16_tile::<2>(weights, inputs, out, cols, rows, self.bias),
                                1 => bf16_tile::<1>(weights, inputs, out, cols, rows, self.bias),
                                _ => unreachable!(),
                            }
                        }
                    });
            }
            Weights::Bf16(weights) => {
                output
                    .par_chunks_exact_mut(rows)
                    .zip(input.par_chunks_exact(cols))
                    .for_each(|(out, x)| {
                        for (target, weight) in out.iter_mut().zip(weights.chunks_exact(cols)) {
                            *target = weight.iter().zip(x).map(|(w, x)| w.to_f32() * x).sum();
                        }
                        self.add_bias(out);
                    });
            }
            Weights::F32(weights) => {
                output
                    .par_chunks_exact_mut(rows)
                    .zip(input.par_chunks_exact(cols))
                    .for_each(|(out, x)| {
                        for (target, weight) in out.iter_mut().zip(weights.chunks_exact(cols)) {
                            *target = if fast {
                                // SAFETY: widths match, and AVX-512 BF16 implies AVX-512F.
                                unsafe { f32_dot(weight, x) }
                            } else {
                                weight.iter().zip(x).map(|(a, b)| a * b).sum()
                            };
                        }
                        self.add_bias(out);
                    });
            }
        }
        output
    }

    fn add_bias(&self, out: &mut [f32]) {
        if let Some(bias) = self.bias {
            for (output, bias) in out.iter_mut().zip(bias) {
                *output += bias;
            }
        }
    }
}

// Reuse each weight vector across neighboring input rows.
#[target_feature(enable = "avx512bf16")]
unsafe fn bf16_tile<const N: usize>(
    weights: &[bf16],
    input: &[bf16],
    out: &mut [f32],
    cols: usize,
    rows: usize,
    bias: Option<&[f32]>,
) {
    assert!(cols.is_multiple_of(32));
    for (j, row) in weights.chunks_exact(cols).enumerate() {
        let mut sum = [_mm512_setzero_ps(); N];
        for k in (0..cols).step_by(32) {
            // SAFETY: each load reads one complete 32-element block.
            let w = unsafe { row.as_ptr().add(k).cast::<__m512bh>().read_unaligned() };
            for (i, acc) in sum.iter_mut().enumerate() {
                let x = unsafe {
                    input
                        .as_ptr()
                        .add(i * cols + k)
                        .cast::<__m512bh>()
                        .read_unaligned()
                };
                *acc = _mm512_dpbf16_ps(*acc, w, x);
            }
        }
        let add = bias.map_or(0.0, |b| b[j]);
        for i in 0..N {
            out[i * rows + j] = _mm512_reduce_add_ps(sum[i]) + add;
        }
    }
}

#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn f32_dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let (a, a_tail) = a.as_chunks::<16>();
    let (b, b_tail) = b.as_chunks::<16>();
    let mut acc = _mm512_setzero_ps();
    for (a, b) in a.iter().zip(b) {
        // SAFETY: each load reads a 16-element array.
        let (a, b) = unsafe { (_mm512_loadu_ps(a.as_ptr()), _mm512_loadu_ps(b.as_ptr())) };
        acc = _mm512_fmadd_ps(a, b, acc);
    }
    _mm512_reduce_add_ps(acc) + a_tail.iter().zip(b_tail).map(|(a, b)| a * b).sum::<f32>()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_tiles_match_scalar_for_exact_operands() {
        if !is_x86_feature_detected!("avx512bf16") {
            return;
        }
        let weights: Vec<_> = (0..6 * 64)
            .map(|i| bf16::from_f32((i % 13) as f32 - 8.0))
            .collect();
        let bias = [0.5; 6];
        let linear = Linear {
            weights: Weights::Bf16(&weights),
            bias: Some(&bias),
            inputs: 64,
            outputs: 6,
        };
        for n in 1..=8 {
            let input: Vec<_> = (0..n * 64).map(|i| (i % 11) as f32 - 4.0).collect();
            assert_eq!(linear.apply(&input, true), linear.apply(&input, false));
        }
    }
}
