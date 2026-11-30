use crate::{CacheType, QueryGroup, Row};

pub(crate) type Dot = unsafe extern "C" fn(*const u8, usize, usize, *const (), *mut [f32; 3]);
pub(crate) type Value =
    unsafe extern "C" fn(*const u8, usize, usize, *const Update, *mut QueryGroup);
type EncodeFloat = unsafe extern "C" fn(*const Row, *mut u8);
type EncodeInt = unsafe extern "C" fn(*const f32, *mut u8, f32);

/// Online softmax weights, laid out in the order used by the V kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Update {
    pub rescale: [f32; 3],
    pub weight: [f32; 3],
}

macro_rules! declare {
    ($dot:ident, $value:ident, $encode:ident($($arg:ty),+)) => {
        unsafe extern "C" {
            fn $dot(src: *const u8, count: usize, stride: usize, q: *const (), scores: *mut [f32; 3]);
            fn $value(src: *const u8, count: usize, stride: usize, weights: *const Update, acc: *mut QueryGroup);
            fn $encode($(_: $arg),+);
        }
    };
}

declare!(
    kv_dot_e4m3,
    kv_value_e4m3,
    kv_encode_e4m3(*const Row, *mut u8)
);
declare!(
    kv_dot_q8,
    kv_value_q8,
    kv_encode_q8(*const f32, *mut u8, f32)
);
declare!(
    kv_dot_q4,
    kv_value_q4,
    kv_encode_q4(*const f32, *mut u8, f32)
);
declare!(
    kv_dot_int4,
    kv_value_int4,
    kv_encode_int4(*const f32, *mut u8, f32)
);

pub(crate) const RELATIVE_WIDTH: usize = 16;
pub(crate) type BiasRow = [f32; RELATIVE_WIDTH];

unsafe extern "C" {
    fn kv_encode_f16(src: *const Row, dst: *mut u8);
    #[cfg(test)]
    fn kv_dot_f16(src: *const u8, count: usize, stride: usize, q: *const (), scores: *mut [f32; 3]);
    #[cfg(test)]
    fn kv_value_f16(
        src: *const u8,
        count: usize,
        stride: usize,
        weights: *const Update,
        acc: *mut QueryGroup,
    );
    fn kv_dot_f16_preload(
        src: *const u8,
        count: usize,
        stride: usize,
        q: *const (),
        scores: *mut [f32; 3],
    );
    fn kv_value_f16_zmm(
        src: *const u8,
        count: usize,
        stride: usize,
        weights: *const Update,
        acc: *mut QueryGroup,
    );
    #[cfg(test)]
    fn kv_value_f16_ymm(
        src: *const u8,
        count: usize,
        stride: usize,
        weights: *const Update,
        acc: *mut QueryGroup,
    );
    pub(crate) fn kv_f16_deltas(
        products: *const [f32; 3],
        rows: usize,
        relative: *const [BiasRow; 3],
        sinks: *const [f32; 3],
        farthest_bias: *const BiasRow,
        biased_rows: usize,
        maximum: *mut [f32; 3],
        updates: *mut Update,
    );
}

impl CacheType {
    pub(crate) fn asm_dot(self) -> Option<Dot> {
        match self {
            Self::F16 => Some(kv_dot_f16_preload),
            Self::F8E4M3 => Some(kv_dot_e4m3),
            Self::Q8_0 => Some(kv_dot_q8),
            Self::Q4_0 => Some(kv_dot_q4),
            Self::Int4 => Some(kv_dot_int4),
            _ => None,
        }
    }

    pub(crate) fn asm_value(self) -> Option<Value> {
        match self {
            Self::F16 => Some(kv_value_f16_zmm),
            Self::F8E4M3 => Some(kv_value_e4m3),
            Self::Q8_0 => Some(kv_value_q8),
            Self::Q4_0 => Some(kv_value_q4),
            Self::Int4 => Some(kv_value_int4),
            _ => None,
        }
    }

    pub(crate) fn asm_encode_float(self) -> Option<EncodeFloat> {
        match self {
            Self::F16 => Some(kv_encode_f16),
            Self::F8E4M3 => Some(kv_encode_e4m3),
            _ => None,
        }
    }

    pub(crate) fn asm_encode_int(self) -> Option<EncodeInt> {
        match self {
            Self::Q8_0 => Some(kv_encode_q8),
            Self::Q4_0 => Some(kv_encode_q4),
            Self::Int4 => Some(kv_encode_int4),
            _ => None,
        }
    }
}

// Callers exponentiate `[Update]` in place as a flat f32 slice.
const _: () = assert!(size_of::<Update>() == 6 * size_of::<f32>());

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HEAD_DIM, KeyQuery, PAGE_ROWS, ValueHead};
    use std::{hint::black_box, time::Instant};

    fn fixture(count: usize) -> (Vec<u8>, QueryGroup, Vec<Update>) {
        let mut rng = 0x24ec_38ca_u32;
        let mut random = || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            rng as i32 as f32 / 2147483648.
        };
        let query = std::array::from_fn(|_| std::array::from_fn(|_| random()));
        let width = CacheType::F16.row_bytes();
        let mut page = vec![0; 1 + count * width * 2];
        for (i, bytes) in page[1..].as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let value = match i % 31 {
                0 => 0x8000, // -0
                1 => 0x0001, // minimum positive subnormal
                2 => 0xfbff, // most negative finite F16
                3 => 0x7bff, // largest finite F16
                _ => half::f16::from_f32(random()).to_bits(),
            };
            *bytes = value.to_le_bytes();
        }
        let updates = (0..count)
            .map(|i| Update {
                rescale: [1., if i.is_multiple_of(9) { 0. } else { 0.75 }, 0.9],
                weight: [random(), random() * 0.125, random() * 0.25],
            })
            .collect();
        (page, query, updates)
    }

    const DOT: [(&str, Dot); 2] = [
        ("old ZMM", kv_dot_f16),
        ("preload ZMM", kv_dot_f16_preload),
    ];
    const VALUE: [(&str, Value); 3] = [
        ("old ZMM", kv_value_f16),
        ("resident ZMM", kv_value_f16_zmm),
        ("resident YMM", kv_value_f16_ymm),
    ];

    #[test]
    fn f16_page_kernels_match_rust_for_every_tail() {
        let (storage, query, updates) = fixture(PAGE_ROWS);
        let width = CacheType::F16.row_bytes();
        let stride = 2 * width;
        for head in [0, crate::KV_HEADS - 1] {
            let key = KeyQuery::new(CacheType::F16, head, &query);
            let value = ValueHead::new(CacheType::F16, head);
            let offset = head * HEAD_DIM * 2;
            let initial = [[0.25; HEAD_DIM], [-0.; HEAD_DIM], [-0.5; HEAD_DIM]];
            for count in 1..=PAGE_ROWS {
                let page = &storage[1..][..count * stride];
                let mut expected = initial;
                let dots: Vec<_> = page
                    .chunks_exact(stride)
                    .map(|row| key.dot(&row[..width]))
                    .collect();
                for (row, update) in page.chunks_exact(stride).zip(&updates) {
                    value.accumulate(&row[width..], update.rescale, update.weight, &mut expected);
                }
                for (_, dot) in DOT {
                    let mut scores = vec![[0.; 3]; count];
                    // SAFETY: the unaligned page, query and results cover the requested rows.
                    unsafe {
                        dot(
                            page[offset..].as_ptr(),
                            count,
                            stride,
                            std::ptr::from_ref(&query).cast(),
                            scores.as_mut_ptr(),
                        );
                    }
                    assert!(
                        scores
                            .iter()
                            .zip(&dots)
                            .all(|(x, y)| x.map(f32::to_bits) == y.map(f32::to_bits))
                    );
                }
                for (_, accumulate) in VALUE {
                    let mut actual = initial;
                    // SAFETY: the page includes this V head and there is one update per row.
                    unsafe {
                        accumulate(
                            page[width + offset..].as_ptr(),
                            count,
                            stride,
                            updates.as_ptr(),
                            &mut actual,
                        )
                    };
                    assert_eq!(
                        actual.map(|h| h.map(f32::to_bits)),
                        expected.map(|h| h.map(f32::to_bits))
                    );
                }
            }
        }
    }

    #[test]
    fn f16_online_deltas_preserve_nonfinite_scores() {
        let query = [[0.; HEAD_DIM]; 3];
        let key = KeyQuery::new(CacheType::F16, 0, &query);
        let products = [
            [0., f32::NEG_INFINITY, f32::NAN],
            [-0., f32::NAN, f32::INFINITY],
            [f32::NAN, -1., f32::INFINITY],
            [1., 0., f32::NEG_INFINITY],
        ];
        let mut maximum = [f32::NEG_INFINITY; 3];
        let mut updates = [Update::default(); 4];
        assert!(key.f16_deltas(
            &products,
            &[[0.; RELATIVE_WIDTH]; 3],
            &[0.; 3],
            &[],
            &mut maximum,
            &mut updates
        ));

        let mut expected = [f32::NEG_INFINITY; 3];
        let check = |actual: f32, wanted: f32| {
            if wanted.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual.to_bits(), wanted.to_bits());
            }
        };
        for (row, update) in products.iter().zip(&updates) {
            for h in 0..3 {
                let score = row[h] * (1. / (HEAD_DIM as f32).sqrt()) + 0.;
                let next = expected[h].max(score);
                check(update.rescale[h], expected[h] - next);
                check(update.weight[h], score - next);
                expected[h] = next;
            }
        }
        assert_eq!(maximum.map(f32::to_bits), expected.map(f32::to_bits));
    }

    #[test]
    #[ignore = "run pinned to one core in release mode"]
    fn microbench_f16_pages() {
        let width = CacheType::F16.row_bytes();
        let stride = 2 * width;
        let (storage, query, updates) = fixture(PAGE_ROWS);
        let mut out = [[0.; HEAD_DIM]; 3];
        let mut scores = [[0.; 3]; PAGE_ROWS];
        let measure = |label: &str, operation: &mut dyn FnMut()| {
            operation();
            let mut samples = [0.; 7];
            for sample in &mut samples {
                let start = Instant::now();
                for _ in 0..4000 {
                    operation();
                }
                *sample = start.elapsed().as_secs_f64() * 1e9 / (4000 * PAGE_ROWS) as f64;
            }
            samples.sort_by(f64::total_cmp);
            println!("{label} {:.2} ns/row", samples[3]);
        };
        for (label, dot) in DOT {
            measure(&format!("F16 dot {label}"), &mut || {
                // SAFETY: all operands cover PAGE_ROWS.
                unsafe {
                    dot(
                        black_box(storage[1..].as_ptr()),
                        PAGE_ROWS,
                        stride,
                        std::ptr::from_ref(&query).cast(),
                        scores.as_mut_ptr(),
                    );
                }
            });
        }
        for (label, accumulate) in VALUE {
            measure(&format!("F16 value {label}"), &mut || {
                // SAFETY: all operands cover PAGE_ROWS.
                unsafe {
                    accumulate(
                        black_box(storage[1 + width..].as_ptr()),
                        PAGE_ROWS,
                        stride,
                        updates.as_ptr(),
                        &mut out,
                    );
                }
            });
        }
    }
}
