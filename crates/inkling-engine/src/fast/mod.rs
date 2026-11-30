//! Tiled, causal inference over the same weight layout as the scalar oracle.
mod cache;
mod moe;
mod project;
mod sparse;
mod stream;

pub use crate::Input;
use crate::{pool::Pool, reference::Trace, weights::*};
use anyhow::{Context, Result, ensure};
use cache::{ConvWeights, Slot};
use inkling_gguf::{Gguf, Kind};
use inkling_kernels::fast as simd;
pub use inkling_kv::CacheType;
pub use moe::Experts;
use moe::{Moe, Scratch};
use project::{Activations, Projection, Rows, project, project_many};
pub use sparse::{SparseConfig, SparseStats};
use std::sync::Mutex;
use stream::{Extents, ScratchDir, Stream};
pub use stream::{KvIoStats, StreamConfig};

pub const TILE: usize = simd::MAX_BATCH;
const Q_DIM: usize = HEADS * HEAD_DIM;
const R_DIM: usize = HEADS * REL;
const DYNAMIC: usize = KV_HEADS * TAPS;
const BLOCKS: usize = PHYSICAL / BLOCK;
const RANK: usize = 64;

const KV_BUDGET: usize = 5 << 30;

pub struct Model<'a> {
    weights: Weights<'a>,
    conv: Vec<[ConvWeights; 4]>,
    pool: Pool<Scratch>,
    cache_types: [CacheType; 2],
    experts: Option<Experts>,
    kv_stream: Option<StreamConfig>,
    sparse: Option<SparseConfig>,
    prefill_chunk: usize,
    speculation_tile: usize,
}

impl<'a> Model<'a> {
    pub fn bind(gguf: &'a Gguf, threads: usize) -> Result<Self> {
        Self::bind_with_cache(gguf, threads, CacheType::F16, CacheType::F16)
    }

    pub fn bind_with_cache(
        gguf: &'a Gguf,
        threads: usize,
        k: CacheType,
        v: CacheType,
    ) -> Result<Self> {
        let weights = Weights::bind(gguf)?;
        for (i, layer) in weights.layers.iter().enumerate() {
            for matrix in [layer.expert_up, layer.expert_down] {
                ensure!(
                    matches!(matrix.kind(), Kind::Q8_0 | Kind::NVFP4),
                    "fast layer {i}: unsupported expert type {:?}",
                    matrix.kind()
                );
            }
            if let Some(controller) = &layer.loop_weights {
                ensure!(
                    controller
                        .controllers
                        .iter()
                        .all(|c| c.down.kind() == Kind::F32),
                    "fast layer {i}: controller down projections must be F32"
                );
            }
        }
        let conv = weights
            .layers
            .iter()
            .map(|layer| {
                [layer.k_conv, layer.v_conv, layer.attn_conv, layer.ffn_conv].map(ConvWeights::bind)
            })
            .collect();
        Ok(Self {
            weights,
            conv,
            pool: Pool::new(threads, Scratch::new)?,
            cache_types: [k, v],
            experts: None,
            kv_stream: None,
            sparse: None,
            prefill_chunk: TILE,
            speculation_tile: 0,
        })
    }

    /// Reads expert weights through `cache` (built over `layout`) instead of the mapped file.
    /// `prefetch` turns on next-visit speculative reads during decode.
    pub fn stream_experts(
        &mut self,
        cache: inkling_les::Cache,
        layout: &inkling_les::Layout,
        prefetch: bool,
    ) -> Result<()> {
        ensure!(
            layout.layers.len() == PHYSICAL,
            "LES layout has {} layers",
            layout.layers.len()
        );
        let mut wave = [0; PHYSICAL];
        let class = std::array::from_fn(|p| layout.class_of(p));
        for (p, (l, layer)) in layout.layers.iter().zip(&self.weights.layers).enumerate() {
            ensure!(
                l.layer == p && l.n_expert == EXPERTS && l.n_used == ACTIVE,
                "LES layer {p}: unexpected expert geometry"
            );
            for (part, matrix) in l.parts.iter().zip([layer.expert_up, layer.expert_down]) {
                let bytes = matrix.kind().row_bytes(matrix.width())? * matrix.rows();
                ensure!(
                    part.kind == matrix.kind() && part.len == bytes,
                    "LES layer {p}: expert part {:?} of {} bytes, model has {:?} of {bytes}",
                    part.kind,
                    part.len,
                    matrix.kind()
                );
            }
            // Leave room for speculative reads in flight next to a full wave of pins.
            let slots = cache.slots_per_class()[class[p]];
            wave[p] = slots.saturating_sub(2 * ACTIVE).max(1);
        }
        let wave_lock = cache
            .slots_per_class()
            .iter()
            .map(|_| Mutex::new(()))
            .collect();
        self.experts = Some(Experts {
            cache,
            prefetch,
            wave,
            class,
            wave_lock,
        });
        Ok(())
    }

    /// Expert cache counters, when experts are streamed.
    pub fn expert_stats(&self) -> Option<inkling_les::Stats> {
        self.experts.as_ref().map(|e| e.cache.stats())
    }

    pub fn stream_kv(&mut self, config: StreamConfig) {
        self.kv_stream = Some(config);
    }

    pub fn enable_sparse(&mut self, cfg: SparseConfig) -> Result<()> {
        ensure!(self.kv_stream.is_some(), "sparse KV requires SSD streaming");
        ensure!(
            self.cache_types[0].supports_quest(),
            "Quest does not support affine key quantization"
        );
        self.sparse = Some(cfg);
        Ok(())
    }

    /// Number of tokens that run through a visit before the following visit starts.
    pub fn set_prefill_chunk(&mut self, rows: usize) -> Result<()> {
        ensure!(
            (TILE..=8192).contains(&rows) && rows.is_multiple_of(TILE),
            "prefill chunk must be a multiple of {TILE} in {TILE}..=8192"
        );
        self.prefill_chunk = rows;
        Ok(())
    }

    /// Supply the caller's maximum tile for memory admission. Zero disables the reservation.
    pub fn set_speculation_tile(&mut self, rows: usize) {
        self.speculation_tile = rows.min(TILE);
    }

    /// KV and layer-major prefill storage a sequence of `capacity` tokens allocates at most.
    pub fn kv_bytes(&self, capacity: usize) -> usize {
        let [k, v] = self.cache_types;
        let capacity = capacity.min(self.weights.context);
        let activation_bytes = 3 * capacity.min(self.prefill_chunk) * size_of::<Frame>();
        let kv = if let Some(config) = &self.kv_stream {
            let width = k.row_bytes() + v.row_bytes();
            let page = inkling_kv::PAGE_ROWS;
            let resident = capacity.min(config.resident_limit()).div_ceil(page) * page;
            let sliding = capacity.min(WINDOW).div_ceil(page) * page;
            (inkling_kv::GLOBAL_SLOTS * resident + inkling_kv::SWA_SLOTS * sliding)
                .saturating_mul(width)
                .saturating_add(config.staging_bytes(width))
        } else {
            inkling_kv::page_bytes(capacity, k, v).unwrap_or(usize::MAX)
        };
        let sparse = self.sparse.as_ref().map_or(0, |cfg| {
            (inkling_kv::GLOBAL_SLOTS
                * capacity.div_ceil(inkling_kv::PAGE_ROWS)
                * (size_of::<inkling_kv::Bounds>() + size_of::<usize>()))
            .saturating_add(cfg.reuse_bytes)
            .saturating_add(16 << 20)
        });
        let speculation = if self.speculation_tile == 0 {
            0
        } else {
            let rows = self.speculation_tile.min(capacity);
            let per_slot = k.row_bytes()
                + v.row_bytes()
                + (2 * KV_DIM + 2 * HIDDEN) * size_of::<f32>()
                + ACTIVE;
            (rows + 1).next_power_of_two() * VOCAB * size_of::<f32>()
                + rows.max(4).next_power_of_two() * SLOTS * per_slot
        };
        kv.saturating_add(activation_bytes)
            .saturating_add(sparse)
            .saturating_add(speculation)
    }

    /// Two live prompt checkpoints and the temporary buffer used to serialize a third.
    pub fn checkpoint_bytes(&self, capacity: usize) -> usize {
        self.checkpoint_size(capacity) * (CHECKPOINTS + 1)
    }

    fn checkpoint_size(&self, position: usize) -> usize {
        let row_bytes = self
            .cache_types
            .iter()
            .map(|ty| ty.row_bytes())
            .sum::<usize>();
        let names = self
            .cache_types
            .iter()
            .map(|ty| 1 + ty.name().len())
            .sum::<usize>();
        4 + 8
            + names
            + SLOTS * (24 + (2 * KV_DIM + 2 * HIDDEN) * (TAPS - 1) * size_of::<f32>())
            + inkling_kv::SWA_SLOTS * position.min(WINDOW) * row_bytes
    }

    pub fn worker_cpus(&self) -> &[usize] {
        self.pool.cpus()
    }

    pub fn context(&self) -> usize {
        self.weights.context
    }

    pub fn check_capacity(&self, capacity: usize) -> Result<()> {
        ensure!(
            (1..=self.weights.context).contains(&capacity),
            "context capacity must be within the model's {} rows",
            self.weights.context
        );
        ensure!(
            self.kv_bytes(capacity) <= KV_BUDGET,
            "fast KV cache would exceed 5 GiB"
        );
        Ok(())
    }

    pub fn sequence(&self, capacity: usize) -> Result<Sequence<'_, 'a>> {
        let capacity = capacity.min(self.weights.context);
        ensure!(capacity > 0, "sequence capacity must be positive");
        ensure!(
            !self.weights.packed || self.experts.is_some(),
            "an LES-packed model needs the expert cache"
        );
        let [k, v] = self.cache_types;
        self.check_capacity(capacity)?;
        let scratch = self
            .kv_stream
            .as_ref()
            .map(|cfg| ScratchDir::new(&cfg.directory))
            .transpose()?;
        let mut stream = None;
        if let Some(dir) = &scratch {
            let io = match &self.experts {
                Some(experts) => experts.cache.scheduler(),
                None => inkling_les::IoScheduler::standalone(&dir.path("."))?,
            };
            let mut state = Stream::new(io);
            if let Some(cfg) = &self.sparse {
                state.set_reuse_budget(cfg.reuse_bytes);
            }
            stream = Some(state);
        }
        let mut slots = Vec::with_capacity(SLOTS);
        for i in 0..SLOTS {
            let physical = physical_layer(i);
            let sliding = self.weights.layers[physical].dynamic_taps.is_none();
            let kv = inkling_kv::SlotCache::new(k, v, sliding);
            let disk = match &scratch {
                Some(dir) if !sliding => Some(Extents::new(
                    &dir.path(&format!("slot-{i}")),
                    self.kv_stream.as_ref().unwrap(),
                    kv.row_bytes(),
                )?),
                _ => None,
            };
            let mut slot = Slot::new(kv, disk);
            if !sliding && let Some(cfg) = &self.sparse {
                slot.enable_sparse(cfg.clone());
            }
            slots.push(slot);
        }
        let globals = visit_order().filter(|&i| !slots[i].is_sliding()).collect();
        Ok(Sequence {
            model: self,
            capacity,
            position: 0,
            slots,
            globals,
            stream: Mutex::new(stream),
            work: Workspace::new(),
            frames: Frames::default(),
            logits: vec![0.; VOCAB],
            tile_logits: Vec::new(),
            pending: 0,
            verify_routes: Vec::new(),
            verify_stats: VerifyStats::default(),
            logits_current: false,
            checkpoints: Vec::new(),
            poisoned: false,
            importing: false,
        })
    }
}

/// Visit slots in forward order, including the first pass through the loop core.
fn visit_order() -> impl Iterator<Item = usize> {
    (0..CORE_END)
        .chain(PHYSICAL..SLOTS)
        .chain(CORE_END..PHYSICAL)
}

#[derive(Clone, Copy)]
enum Logits {
    None,
    Last,
    Tile,
}

fn physical_layer(slot: usize) -> usize {
    if slot < PHYSICAL {
        slot
    } else {
        CORE_START + (slot - PHYSICAL) % (CORE_END - CORE_START)
    }
}

/// Borrows the active visit mutably and the following global visit for lookahead.
fn visit_slots(
    slots: &mut [Slot],
    current: usize,
    next_global: Option<usize>,
) -> (&mut Slot, Option<(usize, &Slot)>) {
    let Some(next) = next_global else {
        return (&mut slots[current], None);
    };
    let (before, after) = slots.split_at_mut(current.max(next));
    if current < next {
        (&mut before[current], Some((next, &after[0])))
    } else {
        (&mut after[0], Some((next, &before[next])))
    }
}

pub struct Sequence<'m, 'a> {
    model: &'m Model<'a>,
    capacity: usize,
    position: usize,
    slots: Vec<Slot>,
    globals: Vec<usize>,
    stream: Mutex<Option<Stream>>,
    work: Workspace,
    frames: Frames,
    logits: Vec<f32>,
    tile_logits: Vec<f32>,
    pending: usize,
    verify_routes: Vec<[[u8; ACTIVE]; SLOTS]>,
    verify_stats: VerifyStats,
    logits_current: bool,
    /// `(position, state without global KV rows)`, oldest first.
    checkpoints: Vec<(usize, Vec<u8>)>,
    poisoned: bool,
    importing: bool,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VerifyStats {
    pub tiles: u64,
    pub visits: u64,
    pub experts: u64,
    pub max_experts: usize,
}

const STATE_VERSION: u32 = 1;
/// Each checkpoint copies the sliding windows (up to 40 x 1024 rows), so keep few.
const CHECKPOINTS: usize = 2;

impl Sequence<'_, '_> {
    fn validate(&self, inputs: &[Input<'_>]) -> Result<usize> {
        self.check_ready()?;
        let mut len = 0_usize;
        for input in inputs {
            match input {
                Input::Tokens(ids) => {
                    for &id in *ids {
                        ensure!(
                            (id as usize) < VOCAB,
                            "token ID {id} is outside the vocabulary"
                        );
                    }
                }
                Input::Embeddings(rows) => ensure!(
                    rows.len().is_multiple_of(HIDDEN),
                    "expected embedding rows of width {HIDDEN}"
                ),
            }
            len = len.saturating_add(input.len());
        }
        ensure!(
            len <= self.capacity - self.position,
            "sequence context is full"
        );
        Ok(len)
    }

    fn check_ready(&self) -> Result<()> {
        ensure!(
            !self.poisoned,
            "sequence must be reset after a failed operation"
        );
        ensure!(!self.importing, "sequence has an incomplete prefix import");
        ensure!(
            self.pending == 0,
            "sequence has an unresolved verification tile"
        );
        Ok(())
    }

    pub fn verify_stats(&self) -> VerifyStats {
        self.verify_stats
    }

    pub fn remaining_rows(&self) -> usize {
        self.capacity - self.position
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn kv_io_stats(&self) -> Option<KvIoStats> {
        self.stream.lock().unwrap().as_ref().map(|s| s.stats)
    }

    pub fn sparse_stats(&self) -> Option<SparseStats> {
        self.model.sparse.as_ref()?;
        let mut totals = SparseStats::default();
        for stat in self.slots.iter().filter_map(Slot::sparse_stats) {
            totals.selected_groups += stat.selected_groups;
            totals.full_groups += stat.full_groups;
            totals.reuse_hits += stat.reuse_hits;
            totals.missed_groups += stat.missed_groups;
            totals.recall_hits += stat.recall_hits;
            totals.recall_total += stat.recall_total;
        }
        Some(totals)
    }

    /// Writes the whole state (KV of all visit slots in their codec format, ring heads, convolution
    /// histories, position) for `load`.
    pub fn save(&self, w: &mut dyn std::io::Write) -> Result<()> {
        self.check_ready()?;
        self.write_state(w, true)
    }

    fn write_state(&self, w: &mut dyn std::io::Write, global_rows: bool) -> Result<()> {
        w.write_all(&STATE_VERSION.to_le_bytes())?;
        for t in self.model.cache_types {
            w.write_all(&[t.name().len() as u8])?;
            w.write_all(t.name().as_bytes())?;
        }
        w.write_all(&(self.position as u64).to_le_bytes())?;
        let mut stream = self.stream.lock().unwrap();
        for slot in &self.slots {
            slot.save(w, global_rows, &mut stream)?;
        }
        Ok(())
    }

    /// Replaces the state with one written by `save` (or a checkpoint of this sequence).
    pub fn load(&mut self, r: &mut dyn std::io::Read) -> Result<()> {
        ensure!(
            self.pending == 0,
            "sequence has an unresolved verification tile"
        );
        let result = self.read_state(r, None);
        self.checkpoints.clear();
        self.importing = false;
        self.poisoned = result.is_err();
        result
    }

    fn read_state(&mut self, r: &mut dyn std::io::Read, relocate: Option<usize>) -> Result<()> {
        self.logits_current = false;
        let mut b4 = [0; 4];
        r.read_exact(&mut b4)?;
        ensure!(
            u32::from_le_bytes(b4) == STATE_VERSION,
            "unsupported engine state version"
        );
        for t in self.model.cache_types {
            let mut n = [0; 1];
            r.read_exact(&mut n)?;
            let mut name = vec![0; n[0] as usize];
            r.read_exact(&mut name)?;
            ensure!(
                name == t.name().as_bytes(),
                "state was saved with another KV cache type"
            );
        }
        let mut b8 = [0; 8];
        r.read_exact(&mut b8)?;
        let position = usize::try_from(u64::from_le_bytes(b8))?;
        ensure!(
            position <= self.capacity,
            "state of {position} tokens exceeds the sequence capacity"
        );
        let target = relocate.unwrap_or(position);
        if target != position {
            ensure!(
                position >= WINDOW && target >= position && target <= self.capacity,
                "invalid replay checkpoint position"
            );
        }
        for slot in &mut self.slots {
            slot.load(r, position, target, self.stream.get_mut().unwrap())?;
        }
        self.position = target;
        Ok(())
    }

    fn clear(&mut self) {
        let stream = self.stream.get_mut().unwrap();
        for slot in &mut self.slots {
            slot.clear(stream);
        }
        self.poisoned = false;
        self.importing = false;
        self.position = 0;
        self.logits_current = false;
        self.pending = 0;
        self.checkpoints.clear();
    }

    /// Remembers the current state so `truncate` can return to this position later.
    pub fn checkpoint(&mut self) {
        if self.check_ready().is_err() || self.checkpoints.iter().any(|c| c.0 == self.position) {
            return;
        }
        let mut state = Vec::with_capacity(self.model.checkpoint_size(self.position));
        self.write_state(&mut state, false)
            .expect("writing to a Vec cannot fail");
        if self.checkpoints.len() == CHECKPOINTS {
            self.checkpoints.remove(0);
        }
        self.checkpoints.push((self.position, state));
    }

    /// Writes, like `save`, the state at checkpoint `len` (or the current position) without moving
    /// there: sliding windows and convolutions come from the checkpoint, global rows from the live
    /// caches, whose first `len` rows are still the checkpoint's.
    pub fn save_prefix(&self, len: usize, w: &mut dyn std::io::Write) -> Result<()> {
        self.check_ready()?;
        if len == self.position {
            return self.save(w);
        }
        let state = &self
            .checkpoints
            .iter()
            .find(|c| c.0 == len)
            .with_context(|| format!("no checkpoint at {len} tokens"))?
            .1;
        let header = 4 + self
            .model
            .cache_types
            .iter()
            .map(|t| 1 + t.name().len())
            .sum::<usize>();
        w.write_all(&state[..header + 8])?;
        let mut r = &state[header + 8..];
        let conv = (2 * KV_DIM + 2 * HIDDEN) * (TAPS - 1) * 4;
        let mut stream = self.stream.lock().unwrap();
        for slot in &self.slots {
            let word = |r: &[u8], i: usize| {
                u64::from_le_bytes(r[8 * i..8 * i + 8].try_into().unwrap()) as usize
            };
            let (next, first, rows) = (word(r, 0), word(r, 1), word(r, 2));
            let body = if rows == 1 {
                (next - first) * slot.row_bytes()
            } else {
                0
            };
            if rows == 1 {
                w.write_all(&r[..24 + body])?;
            } else {
                slot.save_rows(next, w, &mut stream)?;
            }
            w.write_all(&r[24 + body..24 + body + conv])?;
            r = &r[24 + body + conv..];
        }
        Ok(())
    }

    /// Writes one global visit's packed extent without moving the sequence.
    pub fn save_extent(
        &self,
        slot: usize,
        first: usize,
        rows: usize,
        out: &mut dyn std::io::Write,
    ) -> Result<()> {
        self.check_ready()?;
        let slot = self
            .slots
            .get(*self.globals.get(slot).context("invalid global slot")?)
            .unwrap();
        let end = first
            .checked_add(rows)
            .context("global extent position overflow")?;
        ensure!(
            end <= slot.next_position(),
            "global extent exceeds sequence position"
        );
        slot.write_rows(first..end, out, &mut self.stream.lock().unwrap())?;
        Ok(())
    }

    /// Writes only live SWA windows, convolution histories and position.
    pub fn save_hybrid(&self, position: usize, out: &mut dyn std::io::Write) -> Result<()> {
        self.check_ready()?;
        if position == self.position {
            return self.write_state(out, false);
        }
        let (_, state) = self
            .checkpoints
            .iter()
            .find(|c| c.0 == position)
            .with_context(|| format!("no checkpoint at {position} tokens"))?;
        out.write_all(state)?;
        Ok(())
    }

    /// Appends a validated prefix record before restoring its hybrid state.
    pub fn load_extent(
        &mut self,
        slot: usize,
        first: usize,
        rows: usize,
        input: &mut dyn std::io::Read,
    ) -> Result<()> {
        ensure!(
            self.pending == 0,
            "sequence has an unresolved verification tile"
        );
        ensure!(
            !self.poisoned,
            "sequence must be reset after a failed operation"
        );
        let slot = *self.globals.get(slot).context("invalid global slot")?;
        let slot = &mut self.slots[slot];
        ensure!(
            first == slot.next_position() && rows <= self.capacity.saturating_sub(first),
            "invalid global extent position"
        );
        self.importing = true;
        let result = slot.read_rows(rows, input, self.stream.get_mut().unwrap());
        self.poisoned = result.is_err();
        result?;
        Ok(())
    }

    pub fn load_hybrid(&mut self, position: usize, input: &mut dyn std::io::Read) -> Result<()> {
        ensure!(
            self.globals
                .iter()
                .all(|&i| self.slots[i].next_position() == position),
            "incomplete global prefix"
        );
        ensure!(
            !self.poisoned,
            "sequence must be reset after a failed operation"
        );
        self.load(input)?;
        self.poisoned = self.position != position;
        ensure!(
            self.position == position,
            "hybrid checkpoint position mismatch"
        );
        Ok(())
    }

    /// Relocates a hybrid checkpoint for a performance replay after distinct global extents
    /// have been imported. The SWA window moves chronologically and conv rings rotate to
    /// the target position. Replay is intended for measuring capacity and throughput.
    pub fn load_replayed_hybrid(&mut self, target: usize, r: &mut dyn std::io::Read) -> Result<()> {
        ensure!(
            self.pending == 0,
            "sequence has an unresolved verification tile"
        );
        ensure!(
            self.globals
                .iter()
                .all(|&i| self.slots[i].next_position() == target),
            "incomplete replayed global prefix"
        );
        ensure!(
            !self.poisoned,
            "sequence must be reset after a failed operation"
        );
        let result = self.read_state(r, Some(target));
        self.checkpoints.clear();
        self.importing = false;
        self.poisoned = result.is_err();
        result
    }

    /// The longest prefix of at most `len` tokens that `truncate` can keep.
    pub fn rollback_point(&self, len: usize) -> usize {
        if self.check_ready().is_err() {
            return 0;
        }
        if len >= self.position {
            return self.position;
        }
        self.checkpoints
            .iter()
            .map(|c| c.0)
            .filter(|&p| p <= len)
            .max()
            .unwrap_or(0)
    }

    /// Keeps the first `len` tokens; `len` must be a `rollback_point`.
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        if len == 0 {
            self.clear();
            return Ok(());
        }
        self.check_ready()?;
        if len == self.position {
            return Ok(());
        }
        let i = self
            .checkpoints
            .iter()
            .position(|c| c.0 == len)
            .with_context(|| format!("no checkpoint at {len} tokens"))?;
        let state = std::mem::take(&mut self.checkpoints[i].1);
        let result = self.read_state(&mut state.as_slice(), None);
        self.checkpoints[i].1 = state;
        // Later checkpoints hold global rows that the next feed overwrites.
        self.checkpoints.retain(|c| c.0 <= len);
        self.poisoned = result.is_err();
        result
    }

    pub fn step(&mut self, id: u32) -> Result<&[f32]> {
        self.validate(&[Input::Tokens(&[id])])?;
        self.advance(Input::Tokens(&[id]), Logits::Last, false, true, None)?;
        Ok(&self.logits)
    }

    /// Scores the full history even on a sparse-enabled sequence, for quality comparison.
    pub fn step_exact(&mut self, id: u32) -> Result<&[f32]> {
        self.validate(&[Input::Tokens(&[id])])?;
        self.advance(Input::Tokens(&[id]), Logits::Last, false, false, None)?;
        Ok(&self.logits)
    }

    /// Like `step`, with the batch reductions llama.cpp uses when a token's
    /// logits come from a multi-token batch, as in perplexity chunks.
    pub fn step_batched(&mut self, id: u32) -> Result<&[f32]> {
        self.validate(&[Input::Tokens(&[id])])?;
        self.advance(Input::Tokens(&[id]), Logits::Last, true, true, None)?;
        Ok(&self.logits)
    }

    pub fn prefill<'t>(
        &mut self,
        ids: &[u32],
        tile_size: usize,
        trace: Option<&'t mut Trace<'t>>,
    ) -> Result<&[f32]> {
        self.prefill_inputs(&[Input::Tokens(ids)], tile_size, trace)
    }

    /// Prefills segments in order at consecutive positions. Tiles do not span
    /// segments; batch rounding applies when the whole prefill has more than
    /// one row.
    pub fn prefill_inputs<'t>(
        &mut self,
        inputs: &[Input<'_>],
        tile_size: usize,
        trace: Option<&'t mut Trace<'t>>,
    ) -> Result<&[f32]> {
        self.prefill_ordered(inputs, tile_size, trace, false)
    }

    pub fn prefill_canonical(&mut self, inputs: &[Input<'_>]) -> Result<&[f32]> {
        self.prefill_ordered(inputs, TILE, None, true)
    }

    fn prefill_ordered<'t>(
        &mut self,
        inputs: &[Input<'_>],
        tile_size: usize,
        trace: Option<&'t mut Trace<'t>>,
        canonical: bool,
    ) -> Result<&[f32]> {
        let len = self.validate(inputs)?;
        ensure!(len > 0, "prefill requires at least one token");
        ensure!((1..=TILE).contains(&tile_size), "invalid prefill tile size");
        let chunk_size = if tile_size == TILE {
            self.model.prefill_chunk
        } else {
            tile_size
        };
        let mut chunks = inputs
            .iter()
            .flat_map(|input| input.tiles(chunk_size))
            .peekable();
        let mut trace = trace;
        while let Some(chunk) = chunks.next() {
            let last = chunks.peek().is_none();
            self.advance(
                chunk,
                if last { Logits::Last } else { Logits::None },
                canonical || len > 1,
                false,
                if last { trace.take() } else { None },
            )?;
        }
        Ok(&self.logits)
    }

    /// Stage a single causal target tile. Row zero is the current next-token
    /// distribution and row i+1 follows proposal i. Resolve with `commit`.
    pub fn verify(&mut self, draft: &[u32], batched: bool) -> Result<&[f32]> {
        let input = Input::Tokens(draft);
        self.validate(&[input])?;
        ensure!(
            (1..=TILE).contains(&draft.len()),
            "invalid verification tile length"
        );
        ensure!(
            self.logits_current,
            "verification requires current target logits"
        );
        ensure!(
            self.model.sparse.is_none(),
            "speculation requires exact KV attention"
        );
        for slot in &mut self.slots {
            slot.stage(self.position);
        }
        self.pending = draft.len();
        self.verify_stats.tiles += 1;
        if self.model.experts.is_some() {
            self.verify_routes.resize(draft.len(), [[0; ACTIVE]; SLOTS]);
        }
        if let Err(error) = self.forward(input, self.position, Logits::Tile, batched, false, None) {
            self.commit(0)?;
            return Err(error);
        }
        Ok(&self.tile_logits)
    }

    /// Publish only the first `accepted` rows and their convolution inputs.
    pub fn commit(&mut self, accepted: usize) -> Result<&[f32]> {
        ensure!(
            self.pending != 0 && accepted <= self.pending,
            "invalid verification commit"
        );
        let stream = self.stream.get_mut().unwrap();
        if let Err(error) = self
            .slots
            .iter_mut()
            .try_for_each(|slot| slot.finish_stage(accepted, stream))
        {
            for slot in &mut self.slots {
                slot.clear_stage();
            }
            self.poisoned = true;
            self.pending = 0;
            return Err(error).context("commit verification KV rows");
        }
        self.position += accepted;
        if accepted > 0 {
            self.logits
                .copy_from_slice(&self.tile_logits[accepted * VOCAB..][..VOCAB]);
            if let Some(experts) = &self.model.experts {
                experts
                    .cache
                    .record_tokens(self.verify_routes[..accepted].iter().map(|row| {
                        visit_order().flat_map(|slot| {
                            row[slot].map(|expert| {
                                inkling_les::Key::new(physical_layer(slot), expert as usize)
                            })
                        })
                    }));
            }
        }
        self.pending = 0;
        Ok(&self.logits)
    }

    fn advance(
        &mut self,
        input: Input<'_>,
        logits: Logits,
        batched: bool,
        decode: bool,
        trace: Option<&mut Trace<'_>>,
    ) -> Result<()> {
        self.forward(input, self.position, logits, batched, decode, trace)?;
        self.position += input.len();
        self.logits_current = matches!(logits, Logits::Last);
        self.tick(input.len());
        Ok(())
    }

    fn tick(&self, len: usize) {
        if let Some(experts) = &self.model.experts {
            for _ in 0..len {
                experts.cache.tick_token();
            }
        }
    }

    fn forward(
        &mut self,
        input: Input<'_>,
        position: usize,
        logits: Logits,
        batched: bool,
        decode: bool,
        mut trace: Option<&mut Trace<'_>>,
    ) -> Result<()> {
        // Any failing visit may leave the slots at different positions.
        self.poisoned = true;
        let model = self.model;
        let work = &mut self.work;
        let weights = &model.weights;
        let len = input.len();
        self.frames.prepare(weights, input);
        let Frames {
            current,
            previous,
            prelude,
        } = &mut self.frames;
        let stream = self.stream.get_mut().unwrap();
        let sparse_decode = decode && model.sparse.is_some();
        let verify = self.pending != 0;
        let mut upcoming = self
            .globals
            .iter()
            .copied()
            .filter(|_| !sparse_decode)
            .peekable();
        if let Some(&slot) = upcoming.peek() {
            self.slots[slot].predict(stream)?;
        }
        let mut visits = visit_order().peekable();
        while let Some(slot) = visits.next() {
            let physical = physical_layer(slot);
            let looped = slot >= PHYSICAL;
            if physical == CORE_START {
                if looped {
                    std::mem::swap(current, previous);
                    current[..len].clone_from_slice(&prelude[..len]);
                } else {
                    prelude[..len].clone_from_slice(&current[..len]);
                }
            }
            let next = visits.peek().copied().map(physical_layer);
            let next_global = upcoming
                .next_if_eq(&slot)
                .and_then(|_| upcoming.peek().copied());
            let (state, prefetch) = visit_slots(&mut self.slots, slot, next_global);
            for start in (0..len).step_by(TILE) {
                let end = (start + TILE).min(len);
                let last = end == len;
                let loop_frames = looped.then(|| (&previous[start..end], &prelude[start..end]));
                let mut tile_trace = if last { trace.as_deref_mut() } else { None };
                let active = work.visit(
                    model,
                    physical,
                    next,
                    state,
                    slot,
                    &mut current[start..end],
                    loop_frames,
                    position + start,
                    batched,
                    &mut tile_trace,
                    stream,
                    sparse_decode,
                    if last { prefetch } else { None },
                    !verify,
                    verify,
                )?;
                if verify {
                    self.verify_stats.visits += 1;
                    self.verify_stats.experts += active as u64;
                    self.verify_stats.max_experts = self.verify_stats.max_experts.max(active);
                    if model.experts.is_some() {
                        for (i, row) in self.verify_routes[start..end].iter_mut().enumerate() {
                            row[slot] = work.moe.routed(i);
                        }
                    }
                }
            }
        }
        if !matches!(logits, Logits::None) {
            let (frames, output) = if matches!(logits, Logits::Tile) {
                self.tile_logits.resize((len + 1) * VOCAB, 0.);
                self.tile_logits[..VOCAB].copy_from_slice(&self.logits);
                (&current[..len], &mut self.tile_logits[VOCAB..])
            } else {
                (&current[len - 1..len], self.logits.as_mut_slice())
            };
            for (frame, input) in frames.iter().zip(&mut work.ffn.values) {
                depth_mix(
                    frame.bank(),
                    &frame.cur,
                    weights.output_query,
                    &mut [input],
                    &mut work.mix,
                );
                simd::norm(input, Some(weights.output_norm), weights.epsilon);
                emit(&mut trace, "result_norm", None, input);
            }
            work.ffn.prepare(frames.len(), &[weights.output]);
            project(
                &model.pool,
                &[Projection {
                    matrix: weights.output,
                    input: work.ffn.inputs(weights.output.kind(), frames.len()),
                    output: Rows::flat(output, VOCAB),
                }],
                frames.len(),
                batched,
            );
            for row in output.chunks_exact_mut(VOCAB) {
                simd::softcap(row, weights.softcap);
            }
        }
        self.poisoned = false;
        Ok(())
    }
}

#[derive(Clone)]
struct Frame {
    cur: [f32; HIDDEN],
    blocks: [[f32; HIDDEN]; BLOCKS],
    count: usize,
}

impl Frame {
    const ZERO: Self = Self {
        cur: [0.; HIDDEN],
        blocks: [[0.; HIDDEN]; BLOCKS],
        count: 0,
    };

    fn bank(&self) -> &[[f32; HIDDEN]] {
        &self.blocks[..self.count]
    }

    fn push(&mut self) {
        let block = &mut self.blocks[self.count];
        *block = self.cur;
        simd::norm(block, None, 1e-6);
        self.count += 1;
    }
}

#[derive(Default)]
struct Frames {
    current: Vec<Frame>,
    previous: Vec<Frame>,
    prelude: Vec<Frame>,
}

impl Frames {
    fn prepare(&mut self, weights: &Weights<'_>, input: Input<'_>) {
        let len = input.len();
        for bank in [&mut self.current, &mut self.previous, &mut self.prelude] {
            if bank.len() < len {
                bank.reserve_exact(len - bank.len());
                bank.resize(len, Frame::ZERO);
            }
        }
        match input {
            Input::Tokens(ids) => {
                for (frame, &id) in self.current.iter_mut().zip(ids) {
                    weights.embedding.row_into(id as usize, &mut frame.cur);
                    simd::norm(
                        &mut frame.cur,
                        Some(weights.embedding_norm),
                        weights.epsilon,
                    );
                    frame.count = 0;
                }
            }
            Input::Embeddings(rows) => {
                for (frame, row) in self.current.iter_mut().zip(rows.as_chunks::<HIDDEN>().0) {
                    frame.cur.copy_from_slice(row);
                    frame.count = 0;
                }
            }
        }
    }
}

struct ControlBuffers {
    joined: Activations<{ 2 * HIDDEN }>,
    down: Activations<RANK>,
    gain: Vec<[f32; HIDDEN]>,
    forget: Vec<[f32; HIDDEN]>,
}

impl ControlBuffers {
    fn new() -> Self {
        Self {
            joined: Activations::new(),
            down: Activations::new(),
            gain: vec![[0.; HIDDEN]; TILE],
            forget: vec![[0.; HIDDEN]; TILE],
        }
    }
}

struct Controllers([ControlBuffers; 3]);

impl Controllers {
    fn run(
        &mut self,
        pool: &Pool<Scratch>,
        input: &mut [&mut [[f32; HIDDEN]]],
        messages: &[[[f32; HIDDEN]; 4]],
        start: usize,
        controllers: &[Controller<'_>],
        batched: bool,
    ) {
        let count = input.len();
        let len = input[0].len();
        let mut down = [None, None, None];
        for (j, scratch) in self.0[..count].iter_mut().enumerate() {
            for (i, x) in input[j].iter().enumerate() {
                let (a, b) = scratch.joined.values[i].split_at_mut(HIDDEN);
                a.copy_from_slice(x);
                b.copy_from_slice(&messages[i][start + j]);
                simd::norm(a, None, 1e-6);
                simd::norm(b, None, 1e-6);
            }
            down[j] = Some(Projection::new(
                controllers[j].down,
                &scratch.joined,
                &mut scratch.down.values,
                len,
            ));
        }
        project_many(pool, down.iter().flatten(), len, batched);

        let mut up = [[None, None], [None, None], [None, None]];
        for (j, scratch) in self.0[..count].iter_mut().enumerate() {
            let ctrl = &controllers[j];
            scratch.down.prepare(len, &[ctrl.gain, ctrl.forget]);
            up[j] = [
                Some(Projection::new(
                    ctrl.gain,
                    &scratch.down,
                    &mut scratch.gain,
                    len,
                )),
                Some(Projection::new(
                    ctrl.forget,
                    &scratch.down,
                    &mut scratch.forget,
                    len,
                )),
            ];
        }
        project_many(pool, up.iter().flatten().flatten(), len, batched);
        for (j, scratch) in self.0[..count].iter().enumerate() {
            for (i, x) in input[j].iter_mut().enumerate() {
                simd::control(
                    x,
                    &messages[i][start + j],
                    &scratch.gain[i],
                    &scratch.forget[i],
                );
            }
        }
    }
}

struct Workspace {
    mix: [f32; HIDDEN],
    messages: Vec<[[f32; HIDDEN]; 4]>,
    controllers: Controllers,
    input: [Activations<HIDDEN>; 3],
    q: Vec<[f32; Q_DIM]>,
    k: Vec<[f32; KV_DIM]>,
    v: Vec<[f32; KV_DIM]>,
    relative: Vec<[f32; R_DIM]>,
    sinks: Vec<[f32; HEADS]>,
    gate: Vec<[f32; Q_DIM]>,
    dyn_k: Vec<[f32; DYNAMIC]>,
    dyn_v: Vec<[f32; DYNAMIC]>,
    attention: Activations<Q_DIM>,
    attended: Vec<[f32; HIDDEN]>,
    ffn: Activations<HIDDEN>,
    experts: Vec<[f32; HIDDEN]>,
    moe: Moe,
}

impl Workspace {
    fn new() -> Self {
        Self {
            mix: [0.; HIDDEN],
            messages: vec![[[0.; HIDDEN]; 4]; TILE],
            controllers: Controllers(std::array::from_fn(|_| ControlBuffers::new())),
            input: std::array::from_fn(|_| Activations::new()),
            q: vec![[0.; Q_DIM]; TILE],
            k: vec![[0.; KV_DIM]; TILE],
            v: vec![[0.; KV_DIM]; TILE],
            relative: vec![[0.; R_DIM]; TILE],
            sinks: vec![[0.; HEADS]; TILE],
            gate: vec![[0.; Q_DIM]; TILE],
            dyn_k: vec![[0.; DYNAMIC]; TILE],
            dyn_v: vec![[0.; DYNAMIC]; TILE],
            attention: Activations::new(),
            attended: vec![[0.; HIDDEN]; TILE],
            ffn: Activations::new(),
            experts: vec![[0.; HIDDEN]; TILE],
            moe: Moe::new(),
        }
    }

    fn visit(
        &mut self,
        model: &Model<'_>,
        physical: usize,
        next: Option<usize>,
        state: &mut Slot,
        slot: usize,
        frames: &mut [Frame],
        loop_frames: Option<(&[Frame], &[Frame])>,
        position: usize,
        batched: bool,
        trace: &mut Option<&mut Trace<'_>>,
        stream: &mut Option<Stream>,
        sparse_decode: bool,
        prefetch: Option<(usize, &Slot)>,
        tracked: bool,
        verify: bool,
    ) -> Result<usize> {
        let len = frames.len();
        let layer = &model.weights.layers[physical];
        let conv = &model.conv[physical];
        let loop_weights = loop_frames.map(|(previous, prelude)| {
            let loop_weights = layer.loop_weights.as_ref().unwrap();
            for (i, old) in previous.iter().enumerate() {
                depth_mix(
                    &old.bank()[prelude[i].count + 1..],
                    &old.cur,
                    loop_weights.queries,
                    &mut self.messages[i].each_mut().map(|x| x.as_mut_slice()),
                    &mut self.mix,
                );
            }
            loop_weights
        });
        self.attention(
            model,
            layer,
            conv,
            state,
            slot,
            frames,
            position,
            loop_weights,
            batched,
            trace,
            stream,
            sparse_decode,
        )?;
        if let Some((_, next)) = prefetch {
            next.predict(stream)?;
        }
        for (i, frame) in frames.iter_mut().enumerate() {
            let mut attn = [0.; HIDDEN];
            state
                .attention
                .apply(position + i, &self.attended[i], &conv[2], None, &mut attn);
            if i + 1 == len {
                emit(trace, "attn_out", Some(slot), &attn);
            }
            if physical.is_multiple_of(BLOCK) {
                frame.push();
            } else {
                simd::scaled_add(&mut attn, &frame.cur, 1., false);
            }
            depth_mix(
                frame.bank(),
                &attn,
                layer.ffn_query,
                &mut [&mut self.ffn.values[i]],
                &mut self.mix,
            );
            frame.cur = attn;
        }
        if let Some(loop_weights) = loop_weights {
            self.controllers.run(
                &model.pool,
                &mut [&mut self.ffn.values[..len]],
                &self.messages,
                3,
                &loop_weights.controllers[3..],
                batched,
            );
        }
        for x in &mut self.ffn.values[..len] {
            simd::norm(x, Some(layer.ffn_norm), model.weights.epsilon);
        }
        let active = self.moe.run(
            &model.pool,
            &model.weights,
            layer,
            physical,
            next.map(|n| (n, &model.weights.layers[n])),
            model.experts.as_ref(),
            &mut self.ffn,
            &mut self.experts[..len],
            batched,
            tracked,
            verify,
            slot,
            trace,
        )?;
        for (i, frame) in frames.iter_mut().enumerate() {
            let mut ffn = [0.; HIDDEN];
            state
                .ffn
                .apply(position + i, &self.experts[i], &conv[3], None, &mut ffn);
            simd::scaled_add(&mut frame.cur, &ffn, 1., false);
            if i + 1 == len {
                emit(trace, "ffn_out", Some(slot), &ffn);
                emit(trace, "l_out", Some(slot), &frame.cur);
            }
        }
        Ok(active)
    }

    fn attention(
        &mut self,
        model: &Model<'_>,
        layer: &Layer<'_>,
        conv: &[ConvWeights; 4],
        state: &mut Slot,
        slot: usize,
        frames: &[Frame],
        position: usize,
        loop_weights: Option<&Loop<'_>>,
        batched: bool,
        trace: &mut Option<&mut Trace<'_>>,
        stream: &mut Option<Stream>,
        sparse_decode: bool,
    ) -> Result<()> {
        let len = frames.len();
        let weights = &model.weights;
        let (pool, dynamic) = (&model.pool, layer.dynamic_taps);
        let [qi, ki, vi] = &mut self.input;
        let shared = dynamic.is_none() && loop_weights.is_none();
        for (i, frame) in frames.iter().enumerate() {
            let [q, k, v] = [&mut qi.values[i], &mut ki.values[i], &mut vi.values[i]];
            if let Some(queries) = layer.attn_query {
                if dynamic.is_some() {
                    depth_mix(
                        frame.bank(),
                        &frame.cur,
                        queries,
                        &mut [q, k, v],
                        &mut self.mix,
                    );
                } else {
                    depth_mix(frame.bank(), &frame.cur, queries, &mut [q], &mut self.mix);
                }
            } else {
                *q = frame.cur;
            }
            if !shared && (dynamic.is_none() || layer.attn_query.is_none()) {
                *k = *q;
                *v = *q;
            }
        }
        if let Some(loop_weights) = loop_weights {
            self.controllers.run(
                pool,
                &mut [
                    &mut qi.values[..len],
                    &mut ki.values[..len],
                    &mut vi.values[..len],
                ],
                &self.messages,
                0,
                &loop_weights.controllers[..3],
                batched,
            );
        }
        for (i, input) in [&mut *qi, &mut *ki, &mut *vi]
            .into_iter()
            .enumerate()
            .take(if shared { 1 } else { 3 })
        {
            for x in &mut input.values[..len] {
                simd::norm(x, Some(layer.attn_norm[i]), weights.epsilon);
            }
        }
        if shared {
            qi.prepare(
                len,
                &[
                    layer.q,
                    layer.k,
                    layer.v,
                    layer.relative,
                    layer.gate,
                    layer.sink,
                ],
            );
        } else {
            qi.prepare(len, &[layer.q, layer.relative, layer.gate, layer.sink]);
            if let Some([k, v]) = dynamic {
                ki.prepare(len, &[layer.k, k]);
                vi.prepare(len, &[layer.v, v]);
            } else {
                ki.prepare(len, &[layer.k]);
                vi.prepare(len, &[layer.v]);
            }
        }
        let (ki, vi) = if shared { (&*qi, &*qi) } else { (&*ki, &*vi) };
        let projections = [
            Projection::new(layer.q, qi, &mut self.q, len),
            Projection::new(layer.k, ki, &mut self.k, len),
            Projection::new(layer.v, vi, &mut self.v, len),
            Projection::new(layer.gate, qi, &mut self.gate, len),
            Projection::new(layer.relative, qi, &mut self.relative, len),
            Projection::new(layer.sink, qi, &mut self.sinks, len),
        ];
        let taps = dynamic.map(|[k, v]| {
            [
                Projection::new(k, ki, &mut self.dyn_k, len),
                Projection::new(v, vi, &mut self.dyn_v, len),
            ]
        });
        project_many(
            pool,
            projections.iter().chain(taps.iter().flatten()),
            len,
            batched,
        );
        for i in 0..len {
            let pos = position + i;
            let q = &mut self.q[i];
            let r = &mut self.relative[i];
            let mut k = [0.; KV_DIM];
            let mut v = [0.; KV_DIM];
            state.k.apply(
                pos,
                &self.k[i],
                &conv[0],
                dynamic.map(|_| self.dyn_k[i].as_slice()),
                &mut k,
            );
            state.v.apply(
                pos,
                &self.v[i],
                &conv[1],
                dynamic.map(|_| self.dyn_v[i].as_slice()),
                &mut v,
            );
            simd::clip(q, Some(layer.q_clip), HEAD_DIM, weights.qk_clip);
            simd::clip(&mut k, None, HEAD_DIM, weights.qk_clip);
            simd::clip(r, Some(layer.rel_clip), REL, weights.rel_clip);
            for h in v.chunks_exact_mut(HEAD_DIM) {
                simd::norm(h, None, weights.epsilon);
            }
            if dynamic.is_some() {
                let tau =
                    1. + weights.log_alpha * (((pos + 1) as f32 / weights.log_floor).max(1.)).ln();
                for x in q.iter_mut().chain(r.iter_mut()) {
                    *x *= tau;
                }
            }
            if i + 1 == len {
                for (name, values) in [
                    ("Qcur", q.as_slice()),
                    ("Kcur", &k),
                    ("Vcur", &v),
                    ("Rcur", r),
                ] {
                    emit(trace, name, Some(slot), values);
                }
            }
            state.append(pos, &k, &v, stream)?;
            if state.is_sliding() {
                state.attend(
                    pos,
                    &self.q[i..=i],
                    &self.relative[i..=i],
                    &self.sinks[i..=i],
                    layer.rel_bias,
                    &mut self.attention.values[i..=i],
                    pool,
                    stream,
                    false,
                )?;
            }
        }
        if !state.is_sliding() {
            state.attend(
                position,
                &self.q[..len],
                &self.relative[..len],
                &self.sinks[..len],
                layer.rel_bias,
                &mut self.attention.values[..len],
                pool,
                stream,
                sparse_decode,
            )?;
        }
        emit(
            trace,
            "kqv_out",
            Some(slot),
            &self.attention.values[len - 1],
        );
        for (attention, gate) in self.attention.values[..len].iter_mut().zip(&mut self.gate) {
            simd::sigmoid(gate);
            simd::weighted_scale(attention, gate);
        }
        self.attention.prepare(len, &[layer.output]);
        project(
            pool,
            &[Projection::new(
                layer.output,
                &self.attention,
                &mut self.attended,
                len,
            )],
            len,
            batched,
        );
        Ok(())
    }
}

fn depth_mix(
    blocks: &[[f32; HIDDEN]],
    cur: &[f32],
    query: &[f32],
    out: &mut [&mut [f32]],
    norm: &mut [f32],
) {
    norm.copy_from_slice(cur);
    simd::norm(norm, None, 1e-6);
    let multi = query.len() > HIDDEN;
    // Four loop messages over two states use packed F32 multiplies
    // followed by a horizontal sum, with each product in its own lane.
    let packed_output = query.len() == 4 * HIDDEN;
    for (query, out) in query.chunks_exact(HIDDEN).zip(out.iter_mut()) {
        let states = || blocks.iter().rev().map(|a| a.as_slice()).chain([&*norm]);
        let mut scores = [0.; BLOCKS + 1];
        let n = blocks.len() + 1;
        for (score, state) in scores[..n].iter_mut().zip(states()) {
            *score = simd::f32_dot(query, state, n.is_multiple_of(4) && multi)
                * (1. / (HIDDEN as f32).sqrt());
        }
        simd::softmax(&mut scores[..n]);
        out.fill(0.);
        for (i, (state, score)) in states().zip(scores).enumerate() {
            simd::scaled_add(out, state, score, !packed_output && i >= n / 4 * 4);
        }
    }
}

fn emit(trace: &mut Option<&mut Trace<'_>>, name: &str, slot: Option<usize>, values: &[f32]) {
    if let Some(trace) = trace {
        trace(name, slot, values);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_major_schedule_preserves_loop_and_global_visits() {
        let slots = visit_order().collect::<Vec<_>>();
        assert_eq!(slots.len(), SLOTS);
        let mut unique = slots.clone();
        unique.sort_unstable();
        assert!(unique.into_iter().eq(0..SLOTS));
        let layers: Vec<_> = slots.iter().copied().map(physical_layer).collect();
        let expected = (0..CORE_START)
            .chain((0..PASSES).flat_map(|_| CORE_START..CORE_END))
            .chain(CORE_END..PHYSICAL);
        assert!(layers.into_iter().eq(expected));
    }

    #[test]
    #[ignore = "requires the Inkling GGUF specified by INKLING_MODEL"]
    fn tiled_prefill_matches_serial_across_tile_boundary() {
        let path = std::env::var_os("INKLING_MODEL").expect("set INKLING_MODEL");
        // SAFETY: the test treats the supplied GGUF as immutable.
        let gguf = unsafe { Gguf::open(std::path::Path::new(&path)).unwrap() };
        let model = Model::bind(&gguf, 8).unwrap();
        let prompt: Vec<_> = (0..TILE + 3)
            .map(|i| ((44401 * i + 414) % VOCAB) as u32)
            .collect();
        let mut tiled = model.sequence(prompt.len() + 2).unwrap();
        let mut serial = model.sequence(prompt.len() + 2).unwrap();
        let compare = |a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), b.len());
            assert!(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()));
        };
        compare(
            tiled.prefill(&prompt, TILE, None).unwrap(),
            serial.prefill(&prompt, 1, None).unwrap(),
        );
        for id in [46, 33409] {
            compare(tiled.step(id).unwrap(), serial.step(id).unwrap());
        }
    }

    /// A checkpoint restored by `truncate`, and a saved state loaded into a new sequence, continue
    /// exactly like a sequence that never left the prefix, past the sliding window's wrap.
    #[test]
    #[ignore = "requires the unpacked Inkling GGUF specified by INKLING_MODEL"]
    fn checkpoint_and_snapshot_continue_bit_identically() {
        let path = std::env::var_os("INKLING_MODEL").expect("set INKLING_MODEL");
        // SAFETY: the test treats the supplied GGUF as immutable.
        let gguf = unsafe { Gguf::open(std::path::Path::new(&path)).unwrap() };
        let model = Model::bind(&gguf, 8).unwrap();
        let ids = |n: usize, seed: usize| -> Vec<u32> {
            (0..n)
                .map(|i| ((44401 * i + seed) % VOCAB) as u32)
                .collect()
        };
        let (prefix, detour, tail) = (ids(WINDOW + 9, 414), ids(21, 7), ids(5, 99));
        let capacity = prefix.len() + detour.len() + tail.len();
        let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();

        let mut straight = model.sequence(capacity).unwrap();
        straight.prefill(&prefix, TILE, None).unwrap();
        let mut saved = Vec::new();
        straight.save(&mut saved).unwrap();
        let expected = bits(straight.prefill(&tail, TILE, None).unwrap());

        let mut rolled = model.sequence(capacity).unwrap();
        rolled.prefill(&prefix, TILE, None).unwrap();
        rolled.checkpoint();
        rolled.prefill(&detour, TILE, None).unwrap();
        assert_eq!(rolled.rollback_point(prefix.len() + 3), prefix.len());
        rolled.truncate(prefix.len()).unwrap();
        assert_eq!(bits(rolled.prefill(&tail, TILE, None).unwrap()), expected);

        let mut loaded = model.sequence(capacity).unwrap();
        loaded.load(&mut saved.as_slice()).unwrap();
        assert_eq!(loaded.position(), prefix.len());
        assert_eq!(bits(loaded.prefill(&tail, TILE, None).unwrap()), expected);

        // The checkpoint written from a sequence that has moved past it.
        let mut ahead = model.sequence(capacity).unwrap();
        ahead.prefill(&prefix, TILE, None).unwrap();
        ahead.checkpoint();
        ahead.prefill(&detour, TILE, None).unwrap();
        let mut prefix_state = Vec::new();
        ahead.save_prefix(prefix.len(), &mut prefix_state).unwrap();
        assert_eq!(prefix_state, saved);
    }
}
