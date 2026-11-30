//! SIMD operations for the Zen 4 fast path.
use crate::{Kind, Matrix};
use core::arch::x86_64::*;

pub const MAX_WIDTH: usize = 3072;

#[repr(C, align(64))]
pub struct Q8 {
    pub(crate) quants: [i8; MAX_WIDTH],
    pub(crate) scales: [f32; MAX_WIDTH / 32],
}

impl Q8 {
    pub const ZERO: Self = Self {
        quants: [0; MAX_WIDTH],
        scales: [0.0; MAX_WIDTH / 32],
    };

    pub fn quantize(&mut self, input: &[f32]) {
        assert!(input.len() <= MAX_WIDTH && input.len().is_multiple_of(32));
        for (i, block) in input.chunks_exact(32).enumerate() {
            // SAFETY: both loads and stores fit the chunks and their backing arrays.
            unsafe {
                let a = _mm512_loadu_ps(block.as_ptr());
                let b = _mm512_loadu_ps(block.as_ptr().add(16));
                let max = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(a), _mm512_abs_ps(b)));
                self.scales[i] = half::f16::from_f32(max / 127.0).to_f32();
                let inv = _mm512_set1_ps(if max == 0.0 { 0.0 } else { 127.0 / max });
                let quant = |v| {
                    _mm512_cvtsepi32_epi8(_mm512_cvt_roundps_epi32::<
                        { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
                    >(_mm512_mul_ps(v, inv)))
                };
                let out = self.quants.as_mut_ptr().add(i * 32).cast();
                _mm_storeu_si128(out, quant(a));
                _mm_storeu_si128(out.add(1), quant(b));
            }
        }
    }
}

pub(crate) type Gemv = unsafe extern "C" fn(*const u8, *const Q8, *mut f32, usize, usize);
pub(crate) type BatchRows =
    unsafe extern "C" fn(*const u8, *const *const Q8, *const *mut f32, usize, usize, usize);
#[cfg(test)]
pub(crate) type Group =
    unsafe extern "C" fn(*const u8, *const *const Q8, *const *mut f32, usize, usize);

unsafe extern "C" {
    fn ink_expf(x: *mut f32, n: usize);
    fn ink_tanhf(x: *mut f32, n: usize);
    fn ink_f32_rows(w: *const u8, x: *const f32, y: *mut f32, rows: usize, width: usize);
    #[cfg(test)]
    fn ink_q8_y(w: *const u8, x: *const Q8, y: *mut f32, rows: usize, width: usize);
    fn ink_q8_yp(w: *const u8, x: *const Q8, y: *mut f32, rows: usize, width: usize);
    #[cfg(test)]
    fn ink_q8_yp512(w: *const u8, x: *const Q8, y: *mut f32, rows: usize, width: usize);
    #[cfg(test)]
    fn ink_nv_yd(w: *const u8, x: *const Q8, y: *mut f32, rows: usize, width: usize);
    #[cfg(test)]
    fn ink_nv_y2(w: *const u8, x: *const Q8, y: *mut f32, rows: usize, width: usize);
    #[cfg(test)]
    fn ink_nv_y4(w: *const u8, x: *const Q8, y: *mut f32, rows: usize, width: usize);
    #[cfg(test)]
    fn ink_nv_y4p(w: *const u8, x: *const Q8, y: *mut f32, rows: usize, width: usize);
    #[cfg(test)]
    fn ink_nv_y4p512(w: *const u8, x: *const Q8, y: *mut f32, rows: usize, width: usize);
    #[cfg(test)]
    fn ink_q8_group_y2(
        w: *const u8,
        x: *const *const Q8,
        y: *const *mut f32,
        rows: usize,
        n: usize,
    );
    #[cfg(test)]
    fn ink_q8_group_y3(
        w: *const u8,
        x: *const *const Q8,
        y: *const *mut f32,
        rows: usize,
        n: usize,
    );
    #[cfg(test)]
    fn ink_nv_group_yd(
        w: *const u8,
        x: *const *const Q8,
        y: *const *mut f32,
        rows: usize,
        n: usize,
    );
    #[cfg(test)]
    fn ink_nv_group_ydp(
        w: *const u8,
        x: *const *const Q8,
        y: *const *mut f32,
        rows: usize,
        n: usize,
    );
    #[cfg(test)]
    fn ink_nv_group_y2(
        w: *const u8,
        x: *const *const Q8,
        y: *const *mut f32,
        rows: usize,
        n: usize,
    );
    #[cfg(test)]
    fn ink_nv_group_y3(
        w: *const u8,
        x: *const *const Q8,
        y: *const *mut f32,
        rows: usize,
        n: usize,
    );
    pub(crate) fn ink_q8_batch_rows(
        w: *const u8,
        x: *const *const Q8,
        y: *const *mut f32,
        rows: usize,
        width: usize,
        tokens: usize,
    );
    pub(crate) fn ink_nv_batch_rows(
        w: *const u8,
        x: *const *const Q8,
        y: *const *mut f32,
        rows: usize,
        width: usize,
        tokens: usize,
    );
    #[cfg(test)]
    fn ink_q8_z(w: *const u8, x: *const Q8, y: *mut f32, rows: usize, width: usize);
    #[cfg(test)]
    fn ink_q8_zp(w: *const u8, x: *const Q8, y: *mut f32, rows: usize, width: usize);
    #[cfg(test)]
    fn ink_q8_single(w: *const u8, x: *const Q8, y: *mut f32, rows: usize, width: usize);
    fn ink_nv_y(w: *const u8, x: *const Q8, y: *mut f32, rows: usize, width: usize);
    #[cfg(test)]
    fn ink_nv_group_shift(
        w: *const u8,
        x: *const *const Q8,
        y: *const *mut f32,
        rows: usize,
        n: usize,
    );
    #[cfg(test)]
    fn ink_nv_yp(w: *const u8, x: *const Q8, y: *mut f32, rows: usize, width: usize);
    #[cfg(test)]
    fn ink_nv_z(w: *const u8, x: *const Q8, y: *mut f32, rows: usize, width: usize);
    #[cfg(test)]
    fn ink_nv_zp(w: *const u8, x: *const Q8, y: *mut f32, rows: usize, width: usize);
    #[cfg(test)]
    fn ink_q8_group_y(w: *const u8, x: *const *const Q8, y: *const *mut f32, rows: usize, n: usize);
    #[cfg(test)]
    fn ink_q8_group_yp(
        w: *const u8,
        x: *const *const Q8,
        y: *const *mut f32,
        rows: usize,
        n: usize,
    );
    #[cfg(test)]
    fn ink_q8_group_z(w: *const u8, x: *const *const Q8, y: *const *mut f32, rows: usize, n: usize);
    #[cfg(test)]
    fn ink_q8_group_zp(
        w: *const u8,
        x: *const *const Q8,
        y: *const *mut f32,
        rows: usize,
        n: usize,
    );
    #[cfg(test)]
    fn ink_nv_group_y(w: *const u8, x: *const *const Q8, y: *const *mut f32, rows: usize, n: usize);
    #[cfg(test)]
    fn ink_nv_group_yp(
        w: *const u8,
        x: *const *const Q8,
        y: *const *mut f32,
        rows: usize,
        n: usize,
    );
    #[cfg(test)]
    fn ink_nv_group_z(w: *const u8, x: *const *const Q8, y: *const *mut f32, rows: usize, n: usize);
    #[cfg(test)]
    fn ink_nv_group_zp(
        w: *const u8,
        x: *const *const Q8,
        y: *const *mut f32,
        rows: usize,
        n: usize,
    );
}

pub const MAX_BATCH: usize = 64;
pub const PANEL: usize = 4;

#[derive(Clone, Copy)]
pub enum Input<'a> {
    F32(&'a [f32]),
    BF16(&'a [u16]),
    Q8(&'a Q8),
}

impl<'a> Matrix<'a> {
    pub fn kind(self) -> Kind {
        self.0.info().kind
    }

    pub fn rows(self) -> usize {
        self.0.info().shape.get(1).copied().unwrap_or(1)
    }

    pub fn width(self) -> usize {
        self.0.info().shape[0]
    }

    /// A static row range for up to 64 inputs, with disjoint output slices.
    pub fn batch_rows(
        self,
        first: usize,
        inputs: &[Input<'_>],
        outputs: &mut [&mut [f32]],
        batched: bool,
    ) {
        assert!(!inputs.is_empty() && inputs.len() <= MAX_BATCH);
        assert_eq!(inputs.len(), outputs.len());
        let rows = outputs[0].len();
        let width = self.width();
        assert!(outputs[1..].iter().all(|y| y.len() == rows));
        let stride = self.0.row_bytes();
        let bytes = self.0.bytes();
        let start = first.checked_mul(stride).expect("row offset");
        let len = rows.checked_mul(stride).expect("row range");
        let weights = &bytes[start..start.checked_add(len).expect("row end")];
        match self.kind() {
            Kind::Q8_0 | Kind::NVFP4 => {
                assert!(
                    width <= MAX_WIDTH
                        && width.is_multiple_of(if self.kind() == Kind::Q8_0 { 32 } else { 64 })
                );
                let (gemv, batch) = match self.kind() {
                    Kind::Q8_0 => (ink_q8_yp as Gemv, ink_q8_batch_rows as BatchRows),
                    Kind::NVFP4 => (ink_nv_y as Gemv, ink_nv_batch_rows as BatchRows),
                    _ => unreachable!(),
                };
                let quantized = |input| {
                    let Input::Q8(input) = input else {
                        panic!("expected Q8 activation")
                    };
                    input as *const Q8
                };
                if inputs.len() == 1 {
                    let x = quantized(inputs[0]);
                    // SAFETY: the checked row bounds and width fit both operands.
                    unsafe { gemv(weights.as_ptr(), x, outputs[0].as_mut_ptr(), rows, width) };
                } else {
                    let mut x = [core::ptr::null(); MAX_BATCH];
                    let mut y = [core::ptr::null_mut(); MAX_BATCH];
                    for i in 0..inputs.len() {
                        x[i] = quantized(inputs[i]);
                        y[i] = outputs[i].as_mut_ptr();
                    }
                    // SAFETY: the entry point reads only the specified number of pointers.
                    unsafe {
                        batch(
                            weights.as_ptr(),
                            x.as_ptr(),
                            y.as_ptr(),
                            rows,
                            width,
                            inputs.len(),
                        );
                    }
                }
            }
            Kind::F32 => {
                if !batched
                    && width.is_multiple_of(64)
                    && let [Input::F32(x)] = inputs
                {
                    assert_eq!(width, x.len());
                    // SAFETY: the checked weights contain rows complete 64-lane groups.
                    unsafe {
                        ink_f32_rows(
                            weights.as_ptr(),
                            x.as_ptr(),
                            outputs[0].as_mut_ptr(),
                            rows,
                            width,
                        );
                    }
                    return;
                }
                for (inputs, outputs) in inputs.chunks(PANEL).zip(outputs.chunks_mut(PANEL)) {
                    let x: [&[f32]; PANEL] = std::array::from_fn(|i| {
                        let Input::F32(input) = inputs[i.min(inputs.len() - 1)] else {
                            panic!("expected F32 activation")
                        };
                        assert_eq!(width, input.len());
                        input
                    });
                    for (r, row) in weights.chunks_exact(stride).enumerate() {
                        // SAFETY: the checked row contains width F32 values.
                        // GGUF permits unaligned tensor data, so the dot uses unaligned loads.
                        unsafe {
                            let w = row.as_ptr().cast::<f32>();
                            match inputs.len() {
                                1 => outputs[0][r] = f32_dots(w, width, [x[0]], batched)[0],
                                n => {
                                    let dots = f32_dots(w, width, x, batched);
                                    for i in 0..n {
                                        outputs[i][r] = dots[i];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Kind::BF16 => {
                for (x, y) in inputs.iter().zip(outputs) {
                    let Input::BF16(x) = x else {
                        panic!("expected BF16 activation")
                    };
                    assert_eq!(width, x.len());
                    for (row, value) in weights.chunks_exact(stride).zip(y.iter_mut()) {
                        *value = bf16_dot(row, x, batched);
                    }
                }
            }
            _ => unreachable!(),
        }
    }
}

pub fn to_bf16(input: &[f32], output: &mut [u16]) {
    assert_eq!(input.len(), output.len());
    for (x, y) in input.chunks(16).zip(output.chunks_mut(16)) {
        if x.len() == 16 {
            // SAFETY: chunks have 16 elements, and neither operation requires alignment.
            unsafe {
                let values = _mm512_cvtneps_pbh(_mm512_loadu_ps(x.as_ptr()));
                _mm256_storeu_si256(y.as_mut_ptr().cast(), core::mem::transmute(values));
            }
        } else {
            for (y, &x) in y.iter_mut().zip(x) {
                *y = half::bf16::from_f32(x).to_bits();
            }
        }
    }
}

fn reduce_dot(x: __m512) -> f32 {
    // LLVM's horizontal sum is permitted a different association. Spell out
    // the CPU reference's butterfly reduction.
    unsafe {
        let a = _mm256_add_ps(_mm512_castps512_ps256(x), _mm512_extractf32x8_ps::<1>(x));
        let b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
        let c = _mm_add_ps(b, _mm_movehl_ps(b, b));
        _mm_cvtss_f32(_mm_add_ss(c, _mm_shuffle_ps::<0x55>(c, c)))
    }
}

pub fn f32_dot(w: &[f32], x: &[f32], batched: bool) -> f32 {
    assert_eq!(w.len(), x.len());
    // SAFETY: w holds exactly as many values as x.
    unsafe { f32_dots(w.as_ptr(), w.len(), [x], batched)[0] }
}

/// weights holds width values and every input has that length. Weight
/// alignment is irrelevant because all loads, including the tail, are unaligned.
unsafe fn f32_dots<const N: usize>(
    weights: *const f32,
    width: usize,
    input: [&[f32]; N],
    batched: bool,
) -> [f32; N] {
    // SAFETY: vector loops use complete chunks, then mask or scalar-load the tail.
    unsafe {
        if batched {
            let mut acc = [_mm512_setzero_ps(); N];
            let full = width / 16 * 16;
            for i in (0..full).step_by(16) {
                let w = _mm512_loadu_ps(weights.add(i));
                for j in 0..N {
                    let x = _mm512_loadu_ps(input[j].as_ptr().add(i));
                    acc[j] = _mm512_fmadd_ps(w, x, acc[j]);
                }
            }
            if full < width {
                let mask = u16::MAX >> (16 - (width - full));
                let w = _mm512_maskz_loadu_ps(mask, weights.add(full));
                for j in 0..N {
                    let x = _mm512_maskz_loadu_ps(mask, input[j].as_ptr().add(full));
                    acc[j] = _mm512_mask3_fmadd_ps(w, x, acc[j], mask);
                }
            }
            return acc.map(reduce_dot);
        }
        let mut acc = [[_mm512_setzero_ps(); 4]; N];
        let full = width / 64 * 64;
        for start in (0..full).step_by(64) {
            for lane in 0..4 {
                let i = start + 16 * lane;
                let w = _mm512_loadu_ps(weights.add(i));
                for j in 0..N {
                    let x = _mm512_loadu_ps(input[j].as_ptr().add(i));
                    acc[j][lane] = _mm512_fmadd_ps(w, x, acc[j][lane]);
                }
            }
        }
        let separate = (width - full) / 4 * 4;
        std::array::from_fn(|j| {
            let [a, b, c, d] = acc[j];
            let mut total = reduce_dot(_mm512_add_ps(_mm512_add_ps(a, c), _mm512_add_ps(b, d)));
            for (i, &x) in input[j][full..].iter().enumerate() {
                let w = weights.add(full + i).read_unaligned();
                if i < separate {
                    total += w * x;
                } else {
                    total = w.mul_add(x, total);
                }
            }
            total
        })
    }
}

pub(crate) fn bf16_dot(row: &[u8], input: &[u16], batched: bool) -> f32 {
    assert_eq!(row.len(), std::mem::size_of_val(input));
    // SAFETY: full vectors load exactly 32 BF16 values. A partial final
    // vector uses a zero-masked load so it can share the same reduction.
    unsafe {
        let mut acc = [_mm512_setzero_ps(); 2];
        let paired = input.len() / 2 * 2;
        for i in (0..paired).step_by(32) {
            let rem = (paired - i).min(32);
            let mask = u32::MAX >> (32 - rem);
            let w = _mm512_maskz_loadu_epi16(mask, row.as_ptr().add(2 * i).cast());
            let x = _mm512_maskz_loadu_epi16(mask, input.as_ptr().add(i).cast());
            let v = &mut acc[if batched { 0 } else { i / 32 % 2 }];
            *v = _mm512_dpbf16_ps(*v, core::mem::transmute(w), core::mem::transmute(x));
        }
        let mut total = f64::from(reduce_dot(acc[0])) + f64::from(reduce_dot(acc[1]));
        if paired != input.len() {
            let w = u16::from_le_bytes([row[2 * paired], row[2 * paired + 1]]);
            total += f64::from(
                f32::from_bits(u32::from(w) << 16) * f32::from_bits(u32::from(input[paired]) << 16),
            );
        }
        total as f32
    }
}

fn squares(x: &[f32]) -> f64 {
    let mut body = x.chunks_exact(16);
    // SAFETY: only full vectors are loaded.
    unsafe {
        let mut lo = _mm512_setzero_pd();
        let mut hi = _mm512_setzero_pd();
        for x in &mut body {
            let v = _mm512_loadu_ps(x.as_ptr());
            let p = _mm512_mul_ps(v, v);
            lo = _mm512_add_pd(lo, _mm512_cvtps_pd(_mm512_castps512_ps256(p)));
            hi = _mm512_add_pd(hi, _mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(p)));
        }
        _mm512_reduce_add_pd(_mm512_add_pd(lo, hi))
            + body
                .remainder()
                .iter()
                .map(|&v| f64::from(v * v))
                .sum::<f64>()
    }
}

fn scale(x: &mut [f32], factor: f32) {
    let mut body = x.chunks_exact_mut(16);
    // SAFETY: only full vectors are loaded and stored.
    unsafe {
        let factor = _mm512_set1_ps(factor);
        for x in &mut body {
            let p = x.as_mut_ptr();
            _mm512_storeu_ps(p, _mm512_mul_ps(_mm512_loadu_ps(p), factor));
        }
    }
    for x in body.into_remainder() {
        *x *= factor;
    }
}

pub fn weighted_scale(x: &mut [f32], weights: &[f32]) {
    for (x, &w) in x.iter_mut().zip(weights) {
        *x *= w;
    }
}

pub fn norm(x: &mut [f32], weights: Option<&[f32]>, eps: f32) {
    let mean = (squares(x) / x.len() as f64) as f32;
    scale(x, 1. / (mean + eps).sqrt());
    if let Some(w) = weights {
        weighted_scale(x, w);
    }
}

pub fn clip(x: &mut [f32], weights: Option<&[f32]>, width: usize, threshold: f32) {
    if let Some(w) = weights {
        weighted_scale(x, w);
    }
    for head in x.chunks_exact_mut(width) {
        let norm = (squares(head) as f32).sqrt().max(threshold);
        scale(head, 1. / norm);
        scale(head, threshold);
    }
}

pub fn scaled_add(y: &mut [f32], x: &[f32], scale: f32, fused: bool) {
    assert_eq!(x.len(), y.len());
    let mut body = y.chunks_exact_mut(16);
    // SAFETY: full vectors are accessed within equally sized slices.
    unsafe {
        let factor = _mm512_set1_ps(scale);
        for (y, x) in (&mut body).zip(x.chunks_exact(16)) {
            let p = y.as_mut_ptr();
            let a = _mm512_loadu_ps(x.as_ptr());
            let b = _mm512_loadu_ps(p);
            let y = if fused {
                _mm512_fmadd_ps(a, factor, b)
            } else {
                _mm512_add_ps(b, _mm512_mul_ps(a, factor))
            };
            _mm512_storeu_ps(p, y);
        }
    }
    let tail = x.len() / 16 * 16;
    for (y, &x) in body.into_remainder().iter_mut().zip(&x[tail..]) {
        *y = if fused {
            x.mul_add(scale, *y)
        } else {
            *y + x * scale
        };
    }
}

// The model repeatedly requantizes these activations. Polynomial exp and
// tanh approximations changed Q8 rounding and, eventually, router choices.
// Use the reference's lane-wise functions and vectorize the surrounding math.
// `ink_expf`/`ink_tanhf` (asm/vmath.asm) reproduce glibc's scalar results bit for bit on every input.
fn exp_vec(x: __m512) -> __m512 {
    // SAFETY: __m512 and [f32; 16] have the same size and lane representation.
    let mut lanes: [f32; 16] = unsafe { core::mem::transmute(x) };
    exp(&mut lanes);
    // SAFETY: as above.
    unsafe { core::mem::transmute(lanes) }
}

/// In-place `f32::exp`, bit-identical to the scalar libm call.
pub fn exp(x: &mut [f32]) {
    // SAFETY: the kernel reads and writes exactly `x.len()` floats.
    unsafe { ink_expf(x.as_mut_ptr(), x.len()) }
}

/// In-place `f32::tanh`, bit-identical to the scalar libm call.
pub fn tanh(x: &mut [f32]) {
    // SAFETY: the kernel reads and writes exactly `x.len()` floats.
    unsafe { ink_tanhf(x.as_mut_ptr(), x.len()) }
}

unsafe fn sigmoid_vec(x: __m512) -> __m512 {
    unsafe {
        let one = _mm512_set1_ps(1.);
        _mm512_div_ps(
            one,
            _mm512_add_ps(one, exp_vec(_mm512_xor_ps(x, _mm512_set1_ps(-0.0)))),
        )
    }
}

fn tanh_vec(x: __m512) -> __m512 {
    // SAFETY: __m512 and [f32; 16] have the same size and lane representation.
    let mut lanes: [f32; 16] = unsafe { core::mem::transmute(x) };
    tanh(&mut lanes);
    // SAFETY: as above.
    unsafe { core::mem::transmute(lanes) }
}

pub fn sigmoid(x: &mut [f32]) {
    let mut chunks = x.chunks_exact_mut(16);
    for x in &mut chunks {
        // SAFETY: the chunk has 16 elements.
        unsafe {
            let p = x.as_mut_ptr();
            _mm512_storeu_ps(p, sigmoid_vec(_mm512_loadu_ps(p)));
        }
    }
    for x in chunks.into_remainder() {
        *x = 1. / (1. + (-*x).exp());
    }
}

pub fn softcap(x: &mut [f32], cap: f32) {
    let mut chunks = x.chunks_exact_mut(16);
    for x in &mut chunks {
        // SAFETY: the chunk has 16 elements.
        unsafe {
            let p = x.as_mut_ptr();
            let v = _mm512_mul_ps(_mm512_loadu_ps(p), _mm512_set1_ps(1. / cap));
            _mm512_storeu_ps(p, _mm512_mul_ps(tanh_vec(v), _mm512_set1_ps(cap)));
        }
    }
    for x in chunks.into_remainder() {
        *x = (*x * (1. / cap)).tanh() * cap;
    }
}

pub fn situ(gate_up: &[f32], out: &mut [f32], weight: f32, beta: f32, linear: f32) {
    let (gate, up) = gate_up.split_at(out.len());
    assert_eq!(up.len(), gate.len());
    // The scale belongs before SiTU, including the sigmoid's gate operand.
    for ((gate, up), out) in gate.chunks(16).zip(up.chunks(16)).zip(out.chunks_mut(16)) {
        if out.len() == 16 {
            // SAFETY: all chunks here have 16 elements.
            unsafe {
                let scale = _mm512_set1_ps(weight);
                let g = _mm512_mul_ps(_mm512_loadu_ps(gate.as_ptr()), scale);
                let u = _mm512_mul_ps(_mm512_loadu_ps(up.as_ptr()), scale);
                let cap = |x, cap| {
                    _mm512_mul_ps(
                        tanh_vec(_mm512_mul_ps(x, _mm512_set1_ps(1. / cap))),
                        _mm512_set1_ps(cap),
                    )
                };
                let activated =
                    _mm512_mul_ps(_mm512_mul_ps(cap(g, beta), sigmoid_vec(g)), cap(u, linear));
                _mm512_storeu_ps(out.as_mut_ptr(), activated);
            }
        } else {
            for ((&g, &u), out) in gate.iter().zip(up).zip(out) {
                let g = g * weight;
                let u = u * weight;
                *out = (((g * (1. / beta)).tanh() * beta) * (1. / (1. + (-g).exp())))
                    * ((u * (1. / linear)).tanh() * linear);
            }
        }
    }
}

pub fn control(input: &mut [f32], message: &[f32], gain: &[f32], forget: &[f32]) {
    assert_eq!(input.len(), message.len());
    assert_eq!(input.len(), gain.len());
    assert_eq!(input.len(), forget.len());
    for i in (0..input.len() / 16 * 16).step_by(16) {
        // SAFETY: all slices have equal length and the loop visits full vectors.
        unsafe {
            let p = input.as_mut_ptr().add(i);
            let x = _mm512_loadu_ps(p);
            let g = tanh_vec(_mm512_loadu_ps(gain.as_ptr().add(i)));
            let f = tanh_vec(_mm512_loadu_ps(forget.as_ptr().add(i)));
            let m = _mm512_loadu_ps(message.as_ptr().add(i));
            let y = _mm512_add_ps(_mm512_sub_ps(x, _mm512_mul_ps(f, x)), _mm512_mul_ps(g, m));
            _mm512_storeu_ps(p, y);
        }
    }
    for i in input.len() / 16 * 16..input.len() {
        input[i] = (input[i] - forget[i].tanh() * input[i]) + gain[i].tanh() * message[i];
    }
}

pub fn softmax(x: &mut [f32]) {
    let maximum = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut chunks = x.chunks_exact_mut(16);
    for x in &mut chunks {
        // SAFETY: the chunk has 16 elements.
        unsafe {
            let p = x.as_mut_ptr();
            _mm512_storeu_ps(
                p,
                exp_vec(_mm512_sub_ps(_mm512_loadu_ps(p), _mm512_set1_ps(maximum))),
            );
        }
    }
    for x in chunks.into_remainder() {
        *x = (*x - maximum).exp();
    }
    let inverse = (1. / x.iter().map(|&v| f64::from(v)).sum::<f64>()) as f32;
    scale(x, inverse);
}

/// Attend with three queries sharing the same 128-wide K/V head. The
/// iterator supplies little-endian F16 rows in causal order and the matching
/// relative bias.
pub fn attention3<'a>(
    queries: &[f32],
    relative: &[f32],
    sinks: &[f32],
    rows: impl Iterator<Item = (&'a [u8], &'a [u8], Option<&'a [f32]>)>,
    output: &mut [f32],
) {
    const HEAD: usize = 128;
    const REL: usize = 16;
    assert_eq!(queries.len(), 3 * HEAD);
    assert_eq!(relative.len(), 3 * REL);
    assert_eq!(sinks.len(), 3);
    assert_eq!(output.len(), 3 * HEAD);
    // SAFETY: the three queries and output are 128-wide. Every K/V row
    // is checked before any load, and relative bias uses checked slices.
    unsafe {
        let q: [[__m512; 8]; 3] = std::array::from_fn(|h| {
            std::array::from_fn(|j| _mm512_loadu_ps(queries.as_ptr().add(h * HEAD + j * 16)))
        });
        let mut acc = [[_mm512_setzero_ps(); 8]; 3];
        let mut maximum = [f32::NEG_INFINITY; 3];
        let mut sum = [0.0_f32; 3];
        for (k, v, bias) in rows {
            assert_eq!(k.len(), 2 * HEAD);
            assert_eq!(v.len(), 2 * HEAD);
            let mut dots = [[_mm512_setzero_ps(); 4]; 3];
            for j in 0..8 {
                let key = _mm512_cvtph_ps(_mm256_loadu_si256(k.as_ptr().add(j * 32).cast()));
                for h in 0..3 {
                    dots[h][j % 4] = _mm512_fmadd_ps(q[h][j], key, dots[h][j % 4]);
                }
            }
            let mut weights = [_mm512_setzero_ps(); 3];
            let mut rescales = [_mm512_setzero_ps(); 3];
            for h in 0..3 {
                let [a, b, c, d] = dots[h];
                let dot = reduce_dot(_mm512_add_ps(_mm512_add_ps(a, b), _mm512_add_ps(c, d)));
                let bias = bias.map_or(0., |b| {
                    relative[h * REL..][..REL]
                        .iter()
                        .zip(b)
                        .map(|(a, b)| a * b)
                        .sum()
                });
                let score = dot * (1. / (HEAD as f32).sqrt()) + (bias - sinks[h]);
                let max = maximum[h].max(score);
                let rescale = (maximum[h] - max).exp();
                let weight = (score - max).exp();
                maximum[h] = max;
                sum[h] = sum[h].mul_add(rescale, weight);
                weights[h] = _mm512_set1_ps(weight);
                rescales[h] = _mm512_set1_ps(rescale);
            }
            for j in 0..8 {
                let value = _mm512_cvtph_ps(_mm256_loadu_si256(v.as_ptr().add(j * 32).cast()));
                for h in 0..3 {
                    acc[h][j] =
                        _mm512_fmadd_ps(value, weights[h], _mm512_mul_ps(acc[h][j], rescales[h]));
                }
            }
        }
        for h in 0..3 {
            let sink_max = maximum[h].max(0.);
            let rescale = (maximum[h] - sink_max).exp();
            let divisor = sum[h] * rescale + (-sink_max).exp();
            for j in 0..8 {
                let x = _mm512_mul_ps(acc[h][j], _mm512_set1_ps(rescale));
                _mm512_storeu_ps(
                    output.as_mut_ptr().add(h * HEAD + j * 16),
                    _mm512_mul_ps(x, _mm512_set1_ps(1. / divisor)),
                );
            }
        }
    }
}

pub fn convolution(
    raw: &[f32],
    past: [&[f32]; 3],
    taps: [&[f32]; 4],
    dynamic: Option<&[f32]>,
    head: usize,
    out: &mut [f32],
) {
    assert_eq!(raw.len(), out.len());
    assert!(raw.len().is_multiple_of(16) && head.is_multiple_of(16));
    assert!(past.iter().chain(&taps).all(|x| x.len() == raw.len()));
    assert!(dynamic.is_none_or(|x| x.len() == raw.len() / head * 4));
    let divisor: f32 = if dynamic.is_some() { 9. } else { 5. };
    for i in (0..raw.len()).step_by(16) {
        // SAFETY: all accesses load full vectors from equal-length slices.
        unsafe {
            let current = _mm512_loadu_ps(raw.as_ptr().add(i));
            let past = past.map(|row| _mm512_loadu_ps(row.as_ptr().add(i)));
            let values = [past[2], past[1], past[0], current];
            let mut sum = _mm512_setzero_ps();
            for j in 0..4 {
                let tap = _mm512_loadu_ps(taps[j].as_ptr().add(i));
                sum = _mm512_add_ps(sum, _mm512_mul_ps(tap, values[j]));
            }
            if let Some(dynamic) = dynamic {
                for (j, &value) in values.iter().rev().enumerate() {
                    let tap = _mm512_set1_ps(dynamic[i / head * 4 + j]);
                    sum = _mm512_add_ps(sum, _mm512_mul_ps(tap, value));
                }
            }
            let result = _mm512_mul_ps(
                _mm512_add_ps(current, sum),
                _mm512_set1_ps(1. / divisor.sqrt()),
            );
            _mm512_storeu_ps(out.as_mut_ptr().add(i), result);
        }
    }
}

#[cfg(test)]
pub(crate) mod variants {
    use super::*;
    pub const Q8_GEMV: &[(&str, Gemv)] = &[
        ("YMM/1", ink_q8_single),
        ("YMM/4", ink_q8_y),
        ("YMM/4+256", ink_q8_yp),
        ("YMM/4+512", ink_q8_yp512),
        ("ZMM/4", ink_q8_z),
        ("ZMM/4+256", ink_q8_zp),
    ];
    pub const NV_GEMV: &[(&str, Gemv)] = &[
        ("YMM/1", ink_nv_y),
        ("YMM/1+256", ink_nv_yp),
        ("ZMM/1", ink_nv_z),
        ("ZMM/1+256", ink_nv_zp),
        ("YMM/1 bit", ink_nv_yd),
        ("YMM/2 bit", ink_nv_y2),
        ("YMM/4 bit", ink_nv_y4),
        ("YMM/4 bit+256", ink_nv_y4p),
        ("YMM/4 bit+512", ink_nv_y4p512),
    ];
    pub const Q8_GROUP: &[(&str, Group)] = &[
        ("YMM/4", ink_q8_group_y),
        ("YMM/4+256", ink_q8_group_yp),
        ("ZMM/4", ink_q8_group_z),
        ("ZMM/4+256", ink_q8_group_zp),
    ];
    pub const Q8_TAIL: [Group; 2] = [ink_q8_group_y2, ink_q8_group_y3];
    pub const NV_TAIL: [Group; 2] = [ink_nv_group_y2, ink_nv_group_y3];
    pub const NV_GROUP: &[(&str, Group)] = &[
        ("YMM/4", ink_nv_group_y),
        ("YMM/4+256", ink_nv_group_yp),
        ("ZMM/4", ink_nv_group_z),
        ("ZMM/4+256", ink_nv_group_zp),
        ("YMM/4 bit", ink_nv_group_yd),
        ("YMM/4 bit+256", ink_nv_group_ydp),
        ("YMM/4 shift", ink_nv_group_shift),
    ];
}
