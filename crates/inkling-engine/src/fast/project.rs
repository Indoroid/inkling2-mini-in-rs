use super::{Pool, Scratch, TILE};
use inkling_gguf::Kind;
use inkling_kernels::{
    Matrix,
    fast::{self as simd, Input, PANEL, Q8},
};

pub(super) struct Activations<const N: usize> {
    pub values: Vec<[f32; N]>,
    q8: Vec<Q8>,
    bf16: Vec<[u16; N]>,
}

impl<const N: usize> Activations<N> {
    pub fn new() -> Self {
        Self {
            values: vec![[0.; N]; TILE],
            q8: (0..TILE).map(|_| Q8::ZERO).collect(),
            bf16: vec![[0; N]; TILE],
        }
    }

    pub fn prepare(&mut self, len: usize, matrices: &[Matrix<'_>]) {
        let quantized = matrices
            .iter()
            .any(|m| matches!(m.kind(), Kind::Q8_0 | Kind::NVFP4));
        let bfloat = matrices.iter().any(|m| m.kind() == Kind::BF16);
        for i in 0..len {
            if quantized {
                self.q8[i].quantize(&self.values[i]);
            }
            if bfloat {
                simd::to_bf16(&self.values[i], &mut self.bf16[i]);
            }
        }
    }

    pub fn input(&self, kind: Kind, token: usize) -> Input<'_> {
        match kind {
            Kind::F32 => Input::F32(&self.values[token]),
            Kind::BF16 => Input::BF16(&self.bf16[token]),
            Kind::Q8_0 | Kind::NVFP4 => Input::Q8(&self.q8[token]),
            _ => unreachable!(),
        }
    }

    pub fn inputs(&self, kind: Kind, len: usize) -> [Input<'_>; TILE] {
        std::array::from_fn(|i| {
            if i < len {
                self.input(kind, i)
            } else {
                Input::F32(&[])
            }
        })
    }
}

#[derive(Clone)]
#[repr(C, align(64))]
pub(super) struct Aligned<T>(pub T);

pub(super) struct Rows<'a> {
    base: *mut f32,
    stride: usize,
    tokens: usize,
    _borrow: std::marker::PhantomData<&'a mut [f32]>,
}

// SAFETY: sharing the pointer does not access memory. The two callers of
// apply() enforce nonoverlapping writes by worker row range or by expert.
unsafe impl Sync for Rows<'_> {}

impl<'a> Rows<'a> {
    pub fn new<const N: usize>(rows: &'a mut [[f32; N]]) -> Self {
        Self {
            base: rows.as_mut_ptr().cast(),
            stride: N,
            tokens: rows.len(),
            _borrow: std::marker::PhantomData,
        }
    }

    pub fn aligned<const N: usize>(rows: &'a mut [Aligned<[f32; N]>]) -> Self {
        assert!(N.is_multiple_of(16));
        Self {
            base: rows.as_mut_ptr().cast(),
            stride: N,
            tokens: rows.len(),
            _borrow: std::marker::PhantomData,
        }
    }

    pub fn flat(rows: &'a mut [f32], stride: usize) -> Self {
        assert!(rows.len().is_multiple_of(stride));
        Self {
            base: rows.as_mut_ptr(),
            stride,
            tokens: rows.len() / stride,
            _borrow: std::marker::PhantomData,
        }
    }

    /// The token indices must be distinct, and the calling worker must
    /// exclusively own the requested row range within every token.
    pub unsafe fn apply(
        &self,
        matrix: Matrix<'_>,
        first: usize,
        rows: std::ops::Range<usize>,
        tokens: &[usize],
        input: &[Input<'_>],
        batched: bool,
    ) {
        assert!(rows.start <= rows.end && rows.end <= self.stride);
        let destination = |token| {
            assert!(token < self.tokens);
            // SAFETY: bounds are checked and the caller owns each range.
            unsafe {
                std::slice::from_raw_parts_mut(
                    self.base.add(token * self.stride + rows.start),
                    rows.len(),
                )
            }
        };
        if let [token] = tokens {
            matrix.batch_rows(
                first + rows.start,
                input,
                &mut [destination(*token)],
                batched,
            );
        } else {
            assert!(tokens.len() <= TILE);
            let mut output: [&mut [f32]; TILE] = std::array::from_fn(|i| {
                tokens
                    .get(i)
                    .map_or_else(|| &mut [] as &mut [f32], |&token| destination(token))
            });
            matrix.batch_rows(
                first + rows.start,
                input,
                &mut output[..tokens.len()],
                batched,
            );
        }
    }
}

pub(super) struct Projection<'a, 'w> {
    pub matrix: Matrix<'w>,
    pub input: [Input<'a>; TILE],
    pub output: Rows<'a>,
}

impl<'a, 'w> Projection<'a, 'w> {
    pub fn new<const I: usize, const O: usize>(
        matrix: Matrix<'w>,
        src: &'a Activations<I>,
        dst: &'a mut [[f32; O]],
        len: usize,
    ) -> Self {
        Self {
            matrix,
            input: src.inputs(matrix.kind(), len),
            output: Rows::new(dst),
        }
    }
}

/// Submit multiple independent projections in a single job. Partition the
/// concatenated row ranges in multiples of four for the decode microkernel.
pub(super) fn project(pool: &Pool<Scratch>, job: &[Projection<'_, '_>], len: usize, batched: bool) {
    project_many(pool, job.iter(), len, batched);
}

pub(super) fn project_many<'j, 'a: 'j, 'w: 'j>(
    pool: &Pool<Scratch>,
    job: impl Iterator<Item = &'j Projection<'a, 'w>> + Clone + Sync,
    len: usize,
    batched: bool,
) {
    let total: usize = job.clone().map(|p| p.output.stride.div_ceil(4)).sum();
    let token_ids: [usize; TILE] = std::array::from_fn(|i| i);
    pool.run(|rank, workers, _| {
        let begin = total * rank / workers;
        let end = total * (rank + 1) / workers;
        let mut base = 0;
        for p in job.clone() {
            let rows = p.output.stride;
            let blocks = rows.div_ceil(4);
            let start = (begin.saturating_sub(base).min(blocks) * 4).min(rows);
            let stop = (end.saturating_sub(base).min(blocks) * 4).min(rows);
            base += blocks;
            let block_size = if len > PANEL {
                64
            } else {
                (stop - start).max(1)
            };
            for first in (start..stop).step_by(block_size) {
                let range = first..(first + block_size).min(stop);
                // SAFETY: this partition owns these rows of every token.
                unsafe {
                    p.output.apply(
                        p.matrix,
                        0,
                        range,
                        &token_ids[..len],
                        &p.input[..len],
                        batched,
                    )
                };
            }
        }
    });
}
