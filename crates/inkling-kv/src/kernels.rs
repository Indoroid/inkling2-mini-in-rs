use crate::{
    CacheType, QUERIES_PER_HEAD, QueryGroup, Update,
    asm::{BiasRow, kv_f16_deltas},
    codec::{q8_cpu, scale},
    simd,
};
use half::f16;
use std::arch::x86_64::*;

/// One group of three queries sharing a KV head. Prepare once, then score
/// any number of rows. Integer keys use x86 Q8_0 or Q8_1 query operands.
pub struct KeyQuery<'q> {
    ty: CacheType,
    head: usize,
    q: &'q QueryGroup,
    quantized: Option<[[QueryBlock; 4]; QUERIES_PER_HEAD]>,
}

#[repr(C)]
struct QueryBlock {
    codes: [u8; 32],
    d: f32,
    sum: f32,
}

impl<'q> KeyQuery<'q> {
    pub fn new(ty: CacheType, head: usize, q: &'q QueryGroup) -> Self {
        assert!(head < crate::KV_HEADS);
        let quantized = ty.integer().then(|| {
            q.each_ref().map(|head| {
                std::array::from_fn(|i| {
                    let block = &head.as_chunks::<32>().0[i];
                    let (d, codes) = q8_cpu(block);
                    let sum = if ty.affine() {
                        let sum = codes.iter().map(|&v| i32::from(v as i8)).sum::<i32>();
                        f16::from_f32(d * sum as f32).to_f32()
                    } else {
                        0.0
                    };
                    QueryBlock {
                        codes,
                        d: f16::from_f32(d).to_f32(),
                        sum,
                    }
                })
            })
        });
        Self {
            ty,
            head,
            q,
            quantized,
        }
    }

    /// Effective F32 query for bounds over decoded keys. Affine codecs have a separately
    /// rounded block-sum term and cannot use this form for a bound.
    pub fn effective_query(&self) -> QueryGroup {
        assert!(!self.ty.affine());
        self.quantized.as_ref().map_or(*self.q, |heads| {
            std::array::from_fn(|h| {
                std::array::from_fn(|i| {
                    let block = &heads[h][i / 32];
                    block.d * f32::from(block.codes[i % 32] as i8)
                })
            })
        })
    }

    pub fn dot(&self, row: &[u8]) -> [f32; QUERIES_PER_HEAD] {
        let key = self.ty.head(row, self.head);
        if let Some(q) = &self.quantized {
            self.dot_integer(key, q)
        } else {
            self.dot_float(key)
        }
    }

    /// Score packed K,V rows whose keys start at byte zero in each row.
    pub fn dot_page(&self, page: &[u8], stride: usize, out: &mut [[f32; QUERIES_PER_HEAD]]) {
        assert!(stride >= self.ty.row_bytes());
        assert_eq!(page.len() / stride, out.len());
        if out.is_empty() {
            return;
        }
        if let Some(dot) = self.ty.asm_dot() {
            let q = self
                .quantized
                .as_ref()
                .map_or((self.q as *const QueryGroup).cast(), |q| {
                    (q as *const [[QueryBlock; 4]; QUERIES_PER_HEAD]).cast()
                });
            // SAFETY: the checked page contains every head and the prepared query matches the codec.
            unsafe {
                dot(
                    page.as_ptr().add(self.head * self.ty.head_bytes()),
                    out.len(),
                    stride,
                    q,
                    out.as_mut_ptr(),
                )
            };
        } else {
            for (row, scores) in page.chunks_exact(stride).zip(out) {
                *scores = self.dot(&row[..self.ty.row_bytes()]);
            }
        }
    }

    /// For F16 keys, turn chronological dot products into online softmax
    /// deltas and advance the running maximum. Read the bias suffix in
    /// descending distance order. Return false when using another codec.
    pub fn f16_deltas(
        &self,
        products: &[[f32; QUERIES_PER_HEAD]],
        relative: &[BiasRow; QUERIES_PER_HEAD],
        sinks: &[f32; QUERIES_PER_HEAD],
        bias: &[BiasRow],
        maximum: &mut [f32; QUERIES_PER_HEAD],
        updates: &mut [Update],
    ) -> bool {
        if self.ty != CacheType::F16 {
            return false;
        }
        assert_eq!(products.len(), updates.len());
        assert!(bias.len() <= updates.len());
        if !products.is_empty() {
            // SAFETY: there is one update per product. The kernel traverses
            // exactly bias.len() elements backwards from the last element.
            unsafe {
                kv_f16_deltas(
                    products.as_ptr(),
                    products.len(),
                    relative,
                    sinks,
                    bias.last().map_or(std::ptr::null(), std::ptr::from_ref),
                    bias.len(),
                    maximum,
                    updates.as_mut_ptr(),
                );
            }
        }
        true
    }

    /// Write scores for a chronological run of key rows in row-major order.
    pub fn dot_run<'row>(
        &self,
        rows: impl IntoIterator<Item = &'row [u8], IntoIter: ExactSizeIterator>,
        out: &mut [[f32; QUERIES_PER_HEAD]],
    ) {
        let rows = rows.into_iter();
        assert_eq!(rows.len(), out.len());
        for (row, scores) in rows.zip(out) {
            *scores = self.dot(row);
        }
    }

    fn dot_float(&self, key: &[u8]) -> [f32; QUERIES_PER_HEAD] {
        // SAFETY: each pointer addresses a full 16-lane segment.
        unsafe {
            let mut sums = [[_mm512_setzero_ps(); 4]; QUERIES_PER_HEAD];
            simd::for_each_vector(self.ty, key, |i, k| {
                for (sum, q) in sums.iter_mut().zip(self.q.iter()) {
                    let part = &mut sum[i / 16 % 4];
                    let q = _mm512_loadu_ps(q.as_ptr().add(i));
                    *part = _mm512_fmadd_ps(k, q, *part);
                }
            });
            sums.map(|[a, b, c, d]| {
                let pair = if self.ty == CacheType::F16 {
                    _mm512_add_ps(_mm512_add_ps(a, b), _mm512_add_ps(c, d))
                } else {
                    _mm512_add_ps(_mm512_add_ps(a, c), _mm512_add_ps(b, d))
                };
                if self.ty == CacheType::F16 {
                    let lo = _mm512_castps512_ps256(pair);
                    let hi = _mm512_extractf32x8_ps::<1>(pair);
                    let a = _mm256_add_ps(lo, hi);
                    let b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
                    let c = _mm_add_ps(b, _mm_movehl_ps(b, b));
                    _mm_cvtss_f32(_mm_add_ss(c, _mm_shuffle_ps::<0x55>(c, c)))
                } else {
                    _mm512_reduce_add_ps(pair)
                }
            })
        }
    }

    fn dot_integer(
        &self,
        key: &[u8],
        q: &[[QueryBlock; 4]; QUERIES_PER_HEAD],
    ) -> [f32; QUERIES_PER_HEAD] {
        let mut result = [0.0; QUERIES_PER_HEAD];
        let ty = self.ty;
        // SAFETY: each packed block has the header and payload expected by
        // unpack_codes. Each query block holds 32 signed bytes.
        unsafe {
            for block in 0..4 {
                let (payload, d, m) = if ty == CacheType::Int4 {
                    (&key[2 + block * 16..], scale(key), 0.0)
                } else {
                    let data = &key[block * ty.block_bytes()..];
                    (
                        data,
                        scale(data),
                        if ty.affine() { scale(&data[2..]) } else { 0.0 },
                    )
                };
                let codes = _mm512_cvtepi8_epi16(simd::unpack_codes(ty, payload.as_ptr()));
                for (out, q) in result.iter_mut().zip(q) {
                    let q = &q[block];
                    let qs = _mm512_cvtepi8_epi16(_mm256_loadu_si256(q.codes.as_ptr().cast()));
                    let sum = _mm512_dpwssd_epi32(_mm512_setzero_si512(), codes, qs);
                    let dot = _mm512_reduce_add_epi32(sum) as f32;
                    *out += (d * q.d) * dot + m * q.sum;
                }
            }
        }
        result
    }
}

/// Weighted V accumulation for the three queries sharing one stored V head.
pub struct ValueHead {
    ty: CacheType,
    head: usize,
}

impl ValueHead {
    pub fn new(ty: CacheType, head: usize) -> Self {
        assert!(head < crate::KV_HEADS);
        Self { ty, head }
    }

    /// Apply the online softmax update to each query's output accumulator.
    pub fn accumulate(
        &self,
        row: &[u8],
        rescale: [f32; QUERIES_PER_HEAD],
        weights: [f32; QUERIES_PER_HEAD],
        out: &mut QueryGroup,
    ) {
        let values = self.ty.head(row, self.head);
        // SAFETY: each output slice is a full head, updated in 16-lane segments.
        simd::for_each_vector(self.ty, values, |i, v| unsafe {
            for ((o, factor), weight) in out.iter_mut().zip(rescale).zip(weights) {
                let ptr = o.as_mut_ptr().add(i);
                let prior = _mm512_mul_ps(_mm512_loadu_ps(ptr), _mm512_set1_ps(factor));
                let updated = _mm512_fmadd_ps(v, _mm512_set1_ps(weight), prior);
                _mm512_storeu_ps(ptr, updated);
            }
        });
    }

    pub fn accumulate_page(
        &self,
        page: &[u8],
        stride: usize,
        value_offset: usize,
        updates: &[Update],
        out: &mut QueryGroup,
    ) {
        assert!(stride >= self.ty.row_bytes() && value_offset <= stride - self.ty.row_bytes());
        assert_eq!(page.len() / stride, updates.len());
        if updates.is_empty() {
            return;
        }
        if let Some(accumulate) = self.ty.asm_value() {
            let offset = value_offset + self.head * self.ty.head_bytes();
            // SAFETY: the checked page contains the full V head at this offset in each row.
            unsafe {
                accumulate(
                    page.as_ptr().add(offset),
                    updates.len(),
                    stride,
                    updates.as_ptr(),
                    out,
                )
            };
        } else {
            for (row, update) in page.chunks_exact(stride).zip(updates) {
                self.accumulate(
                    &row[value_offset..][..self.ty.row_bytes()],
                    update.rescale,
                    update.weight,
                    out,
                );
            }
        }
    }

    pub fn accumulate_run<'row>(
        &self,
        rows: impl IntoIterator<Item = &'row [u8], IntoIter: ExactSizeIterator>,
        weights: &[[f32; QUERIES_PER_HEAD]],
        out: &mut QueryGroup,
    ) {
        let rows = rows.into_iter();
        assert_eq!(rows.len(), weights.len());
        for (row, &w) in rows.zip(weights) {
            self.accumulate(row, [1.0; QUERIES_PER_HEAD], w, out);
        }
    }
}
