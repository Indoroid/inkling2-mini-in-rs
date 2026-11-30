//! Proposal selection and lossless generation shared by the CLI and server.
use crate::{
    engine::{Engine, Finish},
    sampler::Sampler,
};
use anyhow::{Result, ensure};
use inkling_engine::fast::TILE;
use std::{fmt, path::PathBuf};

mod draft;
use draft::Drafts;
pub use draft::{DraftSession, StaticCacheBuilder};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, clap::ValueEnum)]
pub enum Mode {
    /// Disable speculative proposals.
    #[default]
    Off,
    /// Longest suffix match (3 to 1 tokens).
    Ngram,
    /// N-gram with an acceptance-rate pause and re-probe.
    Auto,
    /// Fixed last-three-token continuation map; lossless by construction, not speed-tested.
    NgramMapK,
    /// Up to four frequent continuations per key; lossless by construction, not speed-tested.
    #[value(name = "ngram-map-k4v")]
    NgramMapK4v,
    /// Rolling-hash continuation pool; lossless by construction, not speed-tested.
    NgramMod,
    /// Dynamic context continuation cache; lossless by construction, not speed-tested.
    NgramCache,
    /// Longest suffix continuation; lossless by construction, not speed-tested.
    Suffix,
}

#[derive(Clone, Debug, clap::Args)]
pub struct Args {
    /// Speculative decoding drafter.
    #[arg(long, value_enum, default_value = "off")]
    pub spec: Mode,
    /// Maximum draft tokens plus the sampled seed, capped at a 64-row tile.
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..=TILE as i64))]
    pub spec_k: u32,
    /// Static token cache created by `inkling spec-cache build`.
    #[arg(long, value_name = "FILE")]
    pub spec_cache_static: Option<PathBuf>,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            spec: Mode::Off,
            spec_k: 4,
            spec_cache_static: None,
        }
    }
}

impl Args {
    pub fn max_tile(&self) -> usize {
        if self.spec == Mode::Off {
            0
        } else {
            (self.spec_k as usize + 1).min(TILE)
        }
    }

    pub fn check(&self, reference: bool, sparse: bool) -> Result<()> {
        ensure!(
            self.spec_cache_static.is_none() || self.spec == Mode::NgramCache,
            "--spec-cache-static requires --spec ngram-cache"
        );
        if self.spec != Mode::Off {
            ensure!(!reference, "--spec requires the fast engine");
            ensure!(!sparse, "--spec requires exact KV attention");
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    drafted: usize,
    accepted: usize,
    batches: usize,
}

impl Stats {
    pub fn merge(&mut self, other: Self) {
        self.drafted += other.drafted;
        self.accepted += other.accepted;
        self.batches += other.batches;
    }
}

impl fmt::Display for Stats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}/{} accepted ({:.2}%), mean {:.3} over {} batches",
            self.accepted,
            self.drafted,
            100. * self.accepted as f64 / self.drafted.max(1) as f64,
            self.accepted as f64 / self.batches.max(1) as f64,
            self.batches
        )
    }
}

/// Find an earlier occurrence of the longest suffix with a known continuation.
fn lookup(history: &[u32], limit: usize) -> Option<&[u32]> {
    for n in (1..=3).rev() {
        if n >= history.len() {
            continue;
        }
        let suffix = &history[history.len() - n..];
        if let Some(i) = history
            .windows(n + 1)
            .rposition(|window| &window[..n] == suffix)
        {
            let rest = &history[i + n..];
            return Some(&rest[..rest.len().min(limit)]);
        }
    }
    None
}

pub struct Decode<'a> {
    pub engine: &'a mut dyn Engine,
    pub sampler: &'a mut Sampler,
    pub history: &'a mut Vec<u32>,
    pub logits: &'a mut [f32],
    pub cancel: Option<&'a dyn Fn() -> bool>,
}

const AUTO_ACCEPTANCE_FLOOR: f64 = 0.55;
const AUTO_BACKOFF_TOKENS: usize = 32;

pub struct Speculator {
    mode: Mode,
    max_draft: usize,
    drafts: Drafts,
    stats: Stats,
    k: usize,
    acceptance: f64,
    pending: Option<u32>,
    generated: usize,
    ngram_disabled_until: usize,
}

impl Speculator {
    pub fn new(options: &Args, session: &DraftSession) -> Self {
        Self {
            mode: options.spec,
            max_draft: options.spec_k as usize,
            drafts: Drafts::new(options.spec, session),
            stats: Stats::default(),
            k: 2.min(options.spec_k as usize),
            acceptance: 1.0,
            pending: None,
            generated: 0,
            ngram_disabled_until: 0,
        }
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }

    fn permits_ngram(&self) -> bool {
        match self.mode {
            Mode::Off => false,
            Mode::Ngram => true,
            _ => self.generated >= self.ngram_disabled_until,
        }
    }

    fn observe(&mut self, drafted: usize, accepted: usize) {
        self.stats.drafted += drafted;
        self.stats.accepted += accepted;
        self.stats.batches += 1;
        let rate = accepted as f64 / drafted as f64;
        self.acceptance = 0.75 * self.acceptance + 0.25 * rate;
        if self.acceptance >= 0.75 && drafted == self.k {
            self.k = (self.k + 1).min(self.max_draft);
        } else if self.acceptance < 0.5 {
            self.k = self.k.saturating_sub(1).max(1);
        }
        if self.mode != Mode::Ngram && self.acceptance < AUTO_ACCEPTANCE_FLOOR {
            self.ngram_disabled_until = self.generated + AUTO_BACKOFF_TOKENS;
        }
    }

    /// Emit a sampled seed and evaluate it in the same tile as its proposals.
    /// A rejected proposal leaves its replacement sampled and unfed for the
    /// next round. The last or terminal output token is never fed.
    pub fn step(
        &mut self,
        state: Decode<'_>,
        remaining: usize,
        limit: usize,
        mut emit: impl FnMut(u32, &mut Sampler) -> Result<Option<Finish>>,
        mut capture: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<(usize, Option<Finish>)> {
        ensure!(remaining > 0, "generation budget is exhausted");
        let seed = match self.pending.take() {
            Some(id) => id,
            None => state.sampler.sample(state.logits, state.history)?,
        };
        let finish = emit(seed, state.sampler)?;
        let limit = limit
            .min(remaining - 1)
            .min(state.engine.remaining_rows())
            .min(TILE);
        if finish.is_some() || limit == 0 {
            return Ok((1, finish.or(Some(Finish::Length))));
        }
        self.drafts.learn(state.history);
        state.history.push(seed);
        let draft = if limit > 1 && self.permits_ngram() {
            self.drafts
                .propose(state.history, (limit - 1).min(self.k).min(self.max_draft))
        } else {
            Vec::new()
        };
        if state.cancel.is_some_and(|f| f()) {
            state.history.pop();
            return Ok((1, Some(Finish::Cancelled)));
        }
        if draft.is_empty() {
            state.logits.copy_from_slice(state.engine.decode(seed)?);
            capture(state.logits)?;
            self.drafts.learn(state.history);
            self.generated += 1;
            return Ok((1, None));
        }

        let mut tile = Vec::with_capacity(draft.len() + 1);
        tile.push(seed);
        tile.extend_from_slice(&draft);
        let width = state.logits.len();
        let rows = state.engine.verify(&tile)?;
        let mut committed = 1;
        let mut emitted = 1;
        let mut matched = 0;
        let result: Result<_> = (|| {
            if state.cancel.is_some_and(|f| f()) {
                return Ok(Some(Finish::Cancelled));
            }
            capture(&rows[width..2 * width])?;
            for (i, &proposed) in draft.iter().enumerate() {
                // A single target draw implements rejection sampling for a point
                // proposal, with exactly the same RNG progression as serial.
                let id = state
                    .sampler
                    .sample(&rows[(i + 1) * width..][..width], state.history)?;
                if id != proposed {
                    self.pending = Some(id);
                    break;
                }
                matched += 1;
                emitted += 1;
                if let Some(finish) = emit(id, state.sampler)? {
                    return Ok(Some(finish));
                }
                state.history.push(id);
                committed += 1;
                capture(&rows[(i + 2) * width..][..width])?;
            }
            Ok(None)
        })();
        let published = if result.is_ok() && !state.cancel.is_some_and(|f| f()) {
            committed
        } else {
            0
        };
        state
            .history
            .truncate(state.history.len() - (committed - published));
        state
            .logits
            .copy_from_slice(state.engine.commit(published)?);
        let finish = result?;
        if published > 0 {
            self.drafts.learn(state.history);
        }
        self.generated += committed;
        self.observe(draft.len(), matched);
        Ok((emitted, finish))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_uses_longest_suffix_with_one_token_fallback() {
        assert_eq!(lookup(&[1, 2, 3, 4, 5, 1, 2, 3], 2), Some(&[4, 5][..]));
        assert_eq!(lookup(&[2, 3, 8, 1, 2, 3], 1), Some(&[8][..]));
        assert_eq!(lookup(&[3, 9, 1, 2, 3], 1), Some(&[9][..]));
    }

    #[test]
    fn correction_seeds_the_next_tile_without_standalone_decode() -> Result<()> {
        #[derive(Default)]
        struct Mock {
            tiles: Vec<Vec<u32>>,
            commits: Vec<usize>,
        }
        const ROWS: [f32; 16] = [
            0., 1., 2., 3., 3., 1., 2., 0., 0., 3., 1., 2., 0., 1., 2., 3.,
        ];
        impl Engine for Mock {
            fn reset(&mut self, _: usize) -> Result<()> {
                unreachable!()
            }
            fn feed(&mut self, _: &[u32]) -> Result<&[f32]> {
                panic!("unexpected standalone decode")
            }
            fn verify(&mut self, ids: &[u32]) -> Result<&[f32]> {
                self.tiles.push(ids.to_vec());
                Ok(&ROWS)
            }
            fn commit(&mut self, n: usize) -> Result<&[f32]> {
                self.commits.push(n);
                Ok(&ROWS[n * 4..][..4])
            }
        }
        let mut engine = Mock::default();
        let mut sampler = Sampler::new(crate::sampler::Params::greedy());
        let mut history = vec![3, 2, 1, 0, 2, 3, 0, 1, 2];
        let mut logits = [0., 1., 2., 3.];
        let mut speculator = Speculator::new(
            &Args {
                spec: Mode::Ngram,
                spec_k: 2,
                spec_cache_static: None,
            },
            &DraftSession::default(),
        );
        let mut emitted = Vec::new();
        for _ in 0..2 {
            speculator.step(
                Decode {
                    engine: &mut engine,
                    sampler: &mut sampler,
                    history: &mut history,
                    logits: &mut logits,
                    cancel: None,
                },
                16,
                16,
                |id, sampler| {
                    emitted.push(id);
                    // Change live sampling controls after the seed, as a tool parser can.
                    sampler.banned.push(0);
                    Ok(None)
                },
                |_| Ok(()),
            )?;
        }
        assert_eq!(engine.tiles[0], [3, 0, 1]);
        assert_eq!(engine.tiles[1][0], 2);
        assert_eq!(engine.commits[0], 1);
        assert_eq!(&emitted[..2], &[3, 2]);
        Ok(())
    }

    #[test]
    fn an_end_token_can_be_sampled_with_no_writable_rows() -> Result<()> {
        struct Full;
        impl Engine for Full {
            fn reset(&mut self, _: usize) -> Result<()> {
                unreachable!()
            }
            fn feed(&mut self, _: &[u32]) -> Result<&[f32]> {
                panic!("no writable rows")
            }
            fn remaining_rows(&self) -> usize {
                0
            }
        }
        let mut spec = Speculator::new(
            &Args {
                spec: Mode::Auto,
                spec_k: 4,
                spec_cache_static: None,
            },
            &DraftSession::default(),
        );
        let mut sampler = Sampler::new(crate::sampler::Params::greedy());
        let mut history = vec![1, 2, 1];
        assert_eq!(
            spec.step(
                Decode {
                    engine: &mut Full,
                    sampler: &mut sampler,
                    history: &mut history,
                    logits: &mut [2., 1.],
                    cancel: None
                },
                10,
                TILE,
                |id, _| {
                    assert_eq!(id, 0);
                    Ok(Some(Finish::Stop))
                },
                |_| unreachable!(),
            )?,
            (1, Some(Finish::Stop))
        );
        assert_eq!(history, [1, 2, 1]);
        Ok(())
    }

    #[test]
    fn auto_backs_off_below_the_measured_acceptance_threshold_then_reprobes() {
        let mut spec = Speculator::new(
            &Args {
                spec: Mode::Auto,
                spec_k: 4,
                spec_cache_static: None,
            },
            &DraftSession::default(),
        );
        assert!(spec.permits_ngram());
        spec.generated = 10;
        spec.acceptance = 0.56;
        spec.observe(4, 0);
        assert!(!spec.permits_ngram());
        assert_eq!(spec.ngram_disabled_until, 42);
        spec.generated = 41;
        assert!(!spec.permits_ngram());
        spec.generated = 42;
        assert!(spec.permits_ngram());
    }

    #[test]
    fn every_mode_uses_the_same_target_acceptance_and_rollback() -> Result<()> {
        use clap::ValueEnum;

        #[derive(Default)]
        struct Mock {
            fed: Vec<u32>,
            staged: Vec<u32>,
            rows: Vec<f32>,
            commits: Vec<usize>,
        }
        const WIDTH: usize = 9;
        fn logits(after: u32) -> [f32; WIDTH] {
            let mut row = [0.; WIDTH];
            row[if after == 3 { 4 } else { 0 }] = 1.;
            row
        }
        impl Engine for Mock {
            fn reset(&mut self, _: usize) -> Result<()> {
                unreachable!()
            }
            fn feed(&mut self, tokens: &[u32]) -> Result<&[f32]> {
                self.fed.extend_from_slice(tokens);
                self.rows = logits(*tokens.last().unwrap()).to_vec();
                Ok(&self.rows)
            }
            fn verify(&mut self, ids: &[u32]) -> Result<&[f32]> {
                assert_eq!(ids, [3, 4, 5]);
                self.staged.extend_from_slice(ids);
                self.rows = [0.; WIDTH]
                    .into_iter()
                    .chain(ids.iter().copied().flat_map(logits))
                    .collect();
                Ok(&self.rows)
            }
            fn commit(&mut self, n: usize) -> Result<&[f32]> {
                self.commits.push(n);
                self.fed.extend_from_slice(&self.staged[..n]);
                self.staged.clear();
                Ok(&self.rows[n * WIDTH..][..WIDTH])
            }
        }

        for &mode in Mode::value_variants() {
            let args = Args {
                spec: mode,
                spec_k: 2,
                ..Args::default()
            };
            let mut decoder = Speculator::new(&args, &DraftSession::new(mode));
            let mut engine = Mock::default();
            let mut sampler = Sampler::new(crate::sampler::Params::greedy());
            let mut history = vec![8, 1, 2, 3, 4, 5, 6, 7, 1, 2];
            let mut initial = [0.; WIDTH];
            initial[3] = 1.;
            let mut emitted = Vec::new();
            let mut rows = Vec::new();
            while emitted.len() < 3 {
                decoder.step(
                    Decode {
                        engine: &mut engine,
                        sampler: &mut sampler,
                        history: &mut history,
                        logits: &mut initial,
                        cancel: None,
                    },
                    3 - emitted.len() + 1,
                    if emitted.len() == 2 { 0 } else { TILE },
                    |id, _| {
                        emitted.push(id);
                        Ok(None)
                    },
                    |row| {
                        rows.push(row.to_vec());
                        Ok(())
                    },
                )?;
            }
            assert_eq!(emitted, [3, 4, 0], "{mode:?}");
            assert_eq!(&history[history.len() - 2..], [3, 4], "{mode:?}");
            assert_eq!(engine.fed, [3, 4], "{mode:?}");
            assert!(engine.staged.is_empty());
            assert_eq!(rows, [logits(3), logits(4)]);
            if mode != Mode::Off {
                assert_eq!(engine.commits, [2]);
                assert_eq!(decoder.stats().accepted, 1);
                assert_eq!(decoder.stats().drafted, 2);
            } else {
                assert!(engine.commits.is_empty());
            }
        }
        Ok(())
    }
}
