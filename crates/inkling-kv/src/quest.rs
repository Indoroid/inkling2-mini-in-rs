//! Quest extrema over the decoded keys of a 64-row group.
use crate::{CacheType, HEAD_DIM, PAGE_ROWS, QueryGroup, ROW_DIM, Row};
use half::f16;

pub struct Bounds {
    min: [f16; ROW_DIM],
    max: [f16; ROW_DIM],
}

pub struct BoundsBuilder {
    min: Row,
    max: Row,
    rows: usize,
}

impl Default for BoundsBuilder {
    fn default() -> Self {
        Self {
            min: [f32::INFINITY; ROW_DIM],
            max: [f32::NEG_INFINITY; ROW_DIM],
            rows: 0,
        }
    }
}

impl BoundsBuilder {
    pub fn push(&mut self, ty: CacheType, key: &[u8]) -> Option<Box<Bounds>> {
        let mut decoded = [0.; ROW_DIM];
        ty.decode(key, &mut decoded);
        for ((lo, hi), value) in self.min.iter_mut().zip(&mut self.max).zip(decoded) {
            *lo = lo.min(value);
            *hi = hi.max(value);
        }
        self.rows += 1;
        if self.rows != PAGE_ROWS {
            return None;
        }
        let bounds = Box::new(Bounds {
            min: self.min.map(|f| round_out(f, false)),
            max: self.max.map(|f| round_out(f, true)),
        });
        *self = Self::default();
        Some(bounds)
    }
}

fn round_out(value: f32, up: bool) -> f16 {
    let round = f16::from_f32(value);
    let rounded = round.to_f32();
    if (up && rounded < value) || (!up && rounded > value) {
        let bits = round.to_bits();
        let next = if rounded == 0. {
            if up { 1 } else { 0x8001 }
        } else if up == (rounded > 0.) {
            bits + 1
        } else {
            bits - 1
        };
        f16::from_bits(next)
    } else {
        round
    }
}

unsafe extern "C" {
    fn kv_quest_score(
        min: *const f16,
        max: *const f16,
        query: *const QueryGroup,
        out: *mut [f32; 3],
    );
}

impl Bounds {
    pub fn score(&self, head: usize, query: &QueryGroup) -> [f32; 3] {
        let start = head * HEAD_DIM;
        let min = &self.min[start..][..HEAD_DIM];
        let max = &self.max[start..][..HEAD_DIM];
        let mut scores = [0.; 3];
        // SAFETY: checked slices cover a full head each, and the query holds three full heads.
        unsafe { kv_quest_score(min.as_ptr(), max.as_ptr(), query, &mut scores) };
        scores
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::KV_HEADS;

    #[test]
    fn quest_bounds_round_outward_and_nasm_matches_rust() {
        for raw in [
            -70000., -65500., -1.0001, -5e-8, -1e-10, 0., 1e-10, 5e-8, 1.0001, 65500., 70000.,
        ] {
            assert!(round_out(raw, false).to_f32() <= raw);
            assert!(round_out(raw, true).to_f32() >= raw);
        }
        let lo = std::array::from_fn(|i| round_out((i % 17) as f32 * -0.23, false));
        let hi = std::array::from_fn(|i| round_out((i % 13) as f32 * 0.67, true));
        let bounds = Bounds { min: lo, max: hi };
        let q: QueryGroup =
            std::array::from_fn(|h| std::array::from_fn(|i| ((i + h) % 13) as f32 - 6.));
        for h in 0..KV_HEADS {
            let expected = q.map(|q| {
                let mut lanes = [0.; 16];
                for (i, q) in q.into_iter().enumerate() {
                    let j = h * HEAD_DIM + i;
                    let k = if q < 0. { lo[j] } else { hi[j] }.to_f32();
                    lanes[i % 16] = k.mul_add(q, lanes[i % 16]);
                }
                for width in [8, 4, 2, 1] {
                    for i in 0..width {
                        lanes[i] += lanes[i + width];
                    }
                }
                lanes[0].to_bits()
            });
            assert_eq!(bounds.score(h, &q).map(f32::to_bits), expected);
        }
    }
}
