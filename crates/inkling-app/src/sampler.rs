//! Token sampling in llama.cpp's default order: penalties, top-k, top-p,
//! min-p, then temperature.
use anyhow::{Result, bail, ensure};
use inkling_gguf::{Gguf, Value};
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    /// 0 or below samples greedily.
    pub temperature: f32,
    /// 0 keeps every token.
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    /// Multiplicative (CTRL-style); 1 is off.
    pub repeat_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    /// How many trailing history tokens the penalties look at.
    pub penalty_last_n: usize,
    pub seed: Option<u64>,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            temperature: 1.,
            top_k: 0,
            top_p: 1.,
            min_p: 0.,
            repeat_penalty: 1.,
            presence_penalty: 0.,
            frequency_penalty: 0.,
            penalty_last_n: 64,
            seed: None,
        }
    }
}

impl Params {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.,
            ..Self::default()
        }
    }

    /// The model's recommended defaults from `general.sampling.*`.
    pub fn from_gguf(gguf: &Gguf) -> Self {
        let float = |key: &str| match gguf.get(&format!("general.sampling.{key}")) {
            Some(Value::F32(v)) => Some(*v),
            Some(Value::F64(v)) => Some(*v as f32),
            _ => None,
        };
        let mut params = Self::default();
        params.temperature = float("temp").unwrap_or(params.temperature);
        params.top_p = float("top_p").unwrap_or(params.top_p);
        params.min_p = float("min_p").unwrap_or(params.min_p);
        if let Some(k) = gguf.get("general.sampling.top_k").and_then(Value::as_usize) {
            params.top_k = k;
        }
        params
    }
}

pub struct Sampler {
    pub params: Params,
    /// Token IDs that may not be sampled (for example to force a tool call).
    pub banned: Vec<u32>,
    rng: u64,
}

impl Sampler {
    pub fn new(params: Params) -> Self {
        let rng = params.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos() as u64)
        });
        Self {
            params,
            banned: Vec::new(),
            rng,
        }
    }

    fn uniform(&mut self) -> f64 {
        // splitmix64
        self.rng = self.rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn sample(&mut self, logits: &[f32], history: &[u32]) -> Result<u32> {
        Ok(match self.distribution(logits, history)? {
            Distribution::Point(id) => id,
            Distribution::Weighted(candidates, probs) => draw(&candidates, &probs, self.uniform()),
        })
    }

    fn distribution(&self, logits: &[f32], history: &[u32]) -> Result<Distribution> {
        ensure!(!logits.is_empty(), "empty logits");
        ensure!(
            !logits.iter().any(|x| x.is_nan()),
            "the engine produced NaN logits"
        );
        let p = &self.params;
        ensure!(
            p.temperature.is_finite()
                && p.top_p.is_finite()
                && p.min_p.is_finite()
                && p.repeat_penalty.is_finite()
                && p.repeat_penalty > 0.
                && p.presence_penalty.is_finite()
                && p.frequency_penalty.is_finite(),
            "invalid sampling parameters"
        );
        let mut logits = logits.to_vec();
        let mut counts = HashMap::new();
        for &id in &history[history.len().saturating_sub(p.penalty_last_n)..] {
            *counts.entry(id).or_insert(0u32) += 1;
        }
        for (&id, &count) in &counts {
            let Some(x) = logits.get_mut(id as usize) else {
                continue;
            };
            let was_finite = x.is_finite();
            if p.repeat_penalty != 1. {
                *x = if *x > 0. {
                    *x / p.repeat_penalty
                } else {
                    *x * p.repeat_penalty
                };
            }
            *x -= p.presence_penalty + p.frequency_penalty * count as f32;
            ensure!(!was_finite || x.is_finite(), "invalid adjusted logits");
        }
        ensure!(
            !logits.iter().any(|x| x.is_nan() || *x == f32::INFINITY),
            "invalid adjusted logits"
        );
        for &id in &self.banned {
            if let Some(x) = logits.get_mut(id as usize) {
                *x = f32::NEG_INFINITY;
            }
        }

        let mut candidates: Vec<(u32, f32)> = (0..)
            .zip(logits)
            .filter(|(_, x)| *x > f32::NEG_INFINITY)
            .collect();
        if candidates.is_empty() {
            bail!("every token is banned");
        }
        let descending = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if p.temperature <= 0. {
            return Ok(Distribution::Point(
                candidates.iter().min_by(|a, b| descending(a, b)).unwrap().0,
            ));
        }
        if p.top_k > 0 && p.top_k < candidates.len() {
            candidates.select_nth_unstable_by(p.top_k - 1, descending);
            candidates.truncate(p.top_k);
        }
        if p.top_p < 1. || p.min_p > 0. {
            candidates.sort_unstable_by(descending);
            let probs = softmax(candidates.iter().map(|c| c.1), 1.);
            let mut keep = candidates.len();
            if p.top_p < 1. {
                let mut sum = 0.;
                keep = 1 + probs
                    .iter()
                    .take_while(|&&q| {
                        sum += q;
                        sum < p.top_p as f64
                    })
                    .count();
            }
            if p.min_p > 0. {
                let floor = probs[0] * p.min_p as f64;
                keep = keep.min(probs.iter().take_while(|&&q| q >= floor).count());
            }
            candidates.truncate(keep.max(1));
        }
        let probs = softmax(candidates.iter().map(|c| c.1), p.temperature);
        Ok(Distribution::Weighted(candidates, probs))
    }
}

enum Distribution {
    Point(u32),
    Weighted(Vec<(u32, f32)>, Vec<f64>),
}

fn draw(candidates: &[(u32, f32)], probs: &[f64], mut value: f64) -> u32 {
    for (&(id, _), &probability) in candidates.iter().zip(probs) {
        value -= probability;
        if value < 0. {
            return id;
        }
    }
    candidates.last().unwrap().0
}

fn softmax(logits: impl Iterator<Item = f32> + Clone, temperature: f32) -> Vec<f64> {
    let max = logits.clone().fold(f32::NEG_INFINITY, f32::max) as f64;
    let t = temperature as f64;
    let exps: Vec<f64> = logits.map(|x| ((x as f64 - max) / t).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_nonfinite_adjusted_logits_and_zero_repetition_penalty() {
        let mut invalid = Sampler::new(Params {
            repeat_penalty: 0.,
            ..Params::greedy()
        });
        assert!(invalid.sample(&[1.], &[0]).is_err());
        let mut overflow = Sampler::new(Params {
            repeat_penalty: 0.01,
            ..Params::greedy()
        });
        assert!(overflow.sample(&[f32::MAX], &[0]).is_err());
    }

    fn sampler(params: Params) -> Sampler {
        Sampler::new(Params {
            seed: Some(7),
            ..params
        })
    }

    #[test]
    fn greedy_and_nan() {
        let mut s = sampler(Params::greedy());
        assert_eq!(s.sample(&[0., 3., 1.], &[]).unwrap(), 1);
        assert!(s.sample(&[0., f32::NAN], &[]).is_err());
        s.banned = vec![1];
        assert_eq!(s.sample(&[0., 3., 1.], &[]).unwrap(), 2);
    }

    #[test]
    fn penalties() {
        let mut s = sampler(Params {
            repeat_penalty: 4.,
            ..Params::greedy()
        });
        assert_eq!(s.sample(&[0., 3., 1.], &[1]).unwrap(), 2);
        let mut s = sampler(Params {
            presence_penalty: 1.5,
            frequency_penalty: 0.5,
            ..Params::greedy()
        });
        // 3 - 1.5 - 0.5 * 2 = 0.5 < 1
        assert_eq!(s.sample(&[0., 3., 1.], &[1, 1]).unwrap(), 2);
    }

    #[test]
    fn filters_and_seed() {
        let logits = [2., 1., 0., -1.];
        let mut s = sampler(Params {
            top_k: 1,
            ..Params::default()
        });
        assert!((0..50).all(|_| s.sample(&logits, &[]).unwrap() == 0));
        let mut s = sampler(Params {
            top_p: 0.5,
            ..Params::default()
        });
        assert!((0..50).all(|_| s.sample(&logits, &[]).unwrap() == 0));
        let mut s = sampler(Params {
            min_p: 0.3,
            ..Params::default()
        });
        assert!((0..200).all(|_| s.sample(&logits, &[]).unwrap() <= 1));
        let draw = |seed| {
            let mut s = sampler(Params {
                seed: Some(seed),
                ..Params::default()
            });
            (0..20)
                .map(|_| s.sample(&logits, &[]).unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(draw(1), draw(1));
        assert!(draw(1).iter().any(|&id| id != 0));
    }
}
