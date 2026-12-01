//! The one seam between the app and an inference engine, plus the shared
//! generation loop with KV prefix reuse.
use crate::sampler::Sampler;
use crate::spec::{self, Decode, Speculator};
use anyhow::{Result, bail, ensure};
use inkling_engine::{Input, fast, reference};
use inkling_state::{CHECKPOINT_ROWS, PrefixPart, PrefixStore};
use std::{
    io::{Read, Write},
    sync::{Arc, Condvar, Mutex},
};

/// A single-sequence engine. `feed` appends tokens to the current sequence.
pub trait Engine {
    /// Drops all state and starts an empty sequence that holds `capacity` tokens.
    fn reset(&mut self, capacity: usize) -> Result<()>;
    /// Appends `tokens` (non-empty) and returns the logits after the last one.
    fn feed(&mut self, tokens: &[u32]) -> Result<&[f32]>;
    fn decode(&mut self, token: u32) -> Result<&[f32]> {
        self.feed(&[token])
    }
    fn remaining_rows(&self) -> usize {
        usize::MAX
    }
    fn verify(&mut self, _tokens: &[u32]) -> Result<&[f32]> {
        bail!("this engine cannot verify a draft tile")
    }
    fn commit(&mut self, _accepted: usize) -> Result<&[f32]> {
        bail!("this engine cannot commit a draft tile")
    }
    /// Keeps only the first `len` tokens, a `rollback_point`. Engines without rollback return false.
    fn truncate(&mut self, _len: usize) -> bool {
        false
    }
    /// The longest prefix of at most `len` fed tokens that `truncate` can keep.
    fn rollback_point(&self, _len: usize) -> usize {
        0
    }
    /// Remembers the current state as a `truncate` target (a turn boundary).
    fn checkpoint(&mut self) {}
    /// The context supported by this engine.
    fn context(&self) -> usize {
        usize::MAX
    }
    fn save_prefix_part(&self, _part: PrefixPart, _out: &mut dyn Write) -> Result<()> {
        bail!("this engine cannot save prefix blocks")
    }
    fn load_prefix_part(&mut self, _part: PrefixPart, _input: &mut dyn Read) -> Result<()> {
        bail!("this engine cannot restore prefix blocks")
    }
    /// Appends token and embedding segments in order; embedding rows such as
    /// projected images bypass the token lookup.
    fn feed_inputs(&mut self, _inputs: &[Input<'_>]) -> Result<&[f32]> {
        bail!("this engine does not take embedding input")
    }
}

#[derive(Default)]
pub(crate) struct TicketLock {
    state: Mutex<(u64, u64)>, // next, serving
    ready: Condvar,
}

impl TicketLock {
    fn lock(&self) -> TicketGuard<'_> {
        let mut state = self.state.lock().unwrap();
        let ticket = state.0;
        state.0 = ticket.wrapping_add(1);
        let state = self
            .ready
            .wait_while(state, |state| state.1 != ticket)
            .unwrap();
        drop(state);
        TicketGuard { lock: self, ticket }
    }
}

struct TicketGuard<'a> {
    lock: &'a TicketLock,
    ticket: u64,
}

impl Drop for TicketGuard<'_> {
    fn drop(&mut self) {
        self.lock.state.lock().unwrap().1 = self.ticket.wrapping_add(1);
        self.lock.ready.notify_all();
    }
}

/// Serializes engine calls that share the model's worker pool and expert cache.
pub(crate) struct LockedEngine<E> {
    inner: E,
    lock: Arc<TicketLock>,
}

impl<E: Engine> LockedEngine<E> {
    pub(crate) fn new(inner: E, lock: Arc<TicketLock>) -> Self {
        Self { inner, lock }
    }
}

impl<E: Engine> Engine for LockedEngine<E> {
    fn reset(&mut self, capacity: usize) -> Result<()> {
        let _guard = self.lock.lock();
        self.inner.reset(capacity)
    }

    fn feed(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        let _guard = self.lock.lock();
        self.inner.feed(tokens)
    }

    fn decode(&mut self, token: u32) -> Result<&[f32]> {
        let _guard = self.lock.lock();
        self.inner.decode(token)
    }

    fn remaining_rows(&self) -> usize {
        let _guard = self.lock.lock();
        self.inner.remaining_rows()
    }

    fn verify(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        let _guard = self.lock.lock();
        self.inner.verify(tokens)
    }

    fn commit(&mut self, accepted: usize) -> Result<&[f32]> {
        let _guard = self.lock.lock();
        self.inner.commit(accepted)
    }

    fn truncate(&mut self, len: usize) -> bool {
        let _guard = self.lock.lock();
        self.inner.truncate(len)
    }

    fn rollback_point(&self, len: usize) -> usize {
        let _guard = self.lock.lock();
        self.inner.rollback_point(len)
    }

    fn checkpoint(&mut self) {
        let _guard = self.lock.lock();
        self.inner.checkpoint();
    }

    fn context(&self) -> usize {
        let _guard = self.lock.lock();
        self.inner.context()
    }

    fn save_prefix_part(&self, part: PrefixPart, out: &mut dyn Write) -> Result<()> {
        let _guard = self.lock.lock();
        self.inner.save_prefix_part(part, out)
    }

    fn load_prefix_part(&mut self, part: PrefixPart, input: &mut dyn Read) -> Result<()> {
        let _guard = self.lock.lock();
        self.inner.load_prefix_part(part, input)
    }

    fn feed_inputs(&mut self, inputs: &[Input<'_>]) -> Result<&[f32]> {
        let _guard = self.lock.lock();
        self.inner.feed_inputs(inputs)
    }
}

/// The tiled fast path, created with `inkling_engine::fast::Model::sequence`.
pub struct FastEngine<'m, 'a> {
    model: &'m fast::Model<'a>,
    sequence: Option<fast::Sequence<'m, 'a>>,
    canonical_prefill: bool,
}

impl<'m, 'a> FastEngine<'m, 'a> {
    pub fn new(model: &'m fast::Model<'a>) -> Self {
        Self {
            model,
            sequence: None,
            canonical_prefill: false,
        }
    }

    pub fn verify_stats(&self) -> fast::VerifyStats {
        self.sequence
            .as_ref()
            .map_or_else(fast::VerifyStats::default, fast::Sequence::verify_stats)
    }

    pub fn with_canonical_prefill(mut self) -> Self {
        self.canonical_prefill = true;
        self
    }
}

impl Engine for FastEngine<'_, '_> {
    fn reset(&mut self, capacity: usize) -> Result<()> {
        // Drop the old caches before allocating the new sequence.
        self.sequence = None;
        self.sequence = Some(self.model.sequence(capacity)?);
        Ok(())
    }

    fn feed(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.feed_inputs(&[Input::Tokens(tokens)])
    }

    fn feed_inputs(&mut self, inputs: &[Input<'_>]) -> Result<&[f32]> {
        let Some(sequence) = &mut self.sequence else {
            bail!("feed before reset");
        };
        if self.canonical_prefill {
            sequence.prefill_canonical(inputs)
        } else {
            sequence.prefill_inputs(inputs, fast::TILE, None)
        }
    }

    fn decode(&mut self, token: u32) -> Result<&[f32]> {
        let Some(sequence) = &mut self.sequence else {
            bail!("decode before reset");
        };
        if self.canonical_prefill {
            sequence.step_batched(token)
        } else {
            sequence.step(token)
        }
    }

    fn remaining_rows(&self) -> usize {
        self.sequence
            .as_ref()
            .map_or(0, fast::Sequence::remaining_rows)
    }

    fn verify(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.sequence
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("verify before reset"))?
            .verify(tokens, self.canonical_prefill)
    }

    fn commit(&mut self, accepted: usize) -> Result<&[f32]> {
        self.sequence
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("commit before reset"))?
            .commit(accepted)
    }

    fn truncate(&mut self, len: usize) -> bool {
        self.sequence
            .as_mut()
            .is_some_and(|s| s.truncate(len).is_ok())
    }

    fn rollback_point(&self, len: usize) -> usize {
        self.sequence.as_ref().map_or(0, |s| s.rollback_point(len))
    }

    fn checkpoint(&mut self) {
        if let Some(sequence) = &mut self.sequence {
            sequence.checkpoint();
        }
    }

    fn context(&self) -> usize {
        self.model.context()
    }

    fn save_prefix_part(&self, part: PrefixPart, out: &mut dyn Write) -> Result<()> {
        let Some(sequence) = &self.sequence else {
            bail!("prefix save before reset")
        };
        match part {
            PrefixPart::Extent { slot, first, rows } => {
                sequence.save_extent(slot, first, rows, out)
            }
            PrefixPart::Hybrid { position } => sequence.save_hybrid(position, out),
        }
    }

    fn load_prefix_part(&mut self, part: PrefixPart, input: &mut dyn Read) -> Result<()> {
        let Some(sequence) = &mut self.sequence else {
            bail!("prefix restore before reset")
        };
        match part {
            PrefixPart::Extent { slot, first, rows } => {
                sequence.load_extent(slot, first, rows, input)
            }
            PrefixPart::Hybrid { position } => sequence.load_hybrid(position, input),
        }
    }
}

pub struct ReferenceEngine<'m, 'a> {
    model: &'m reference::Model<'a>,
    sequence: reference::Sequence<'m, 'a>,
    fresh: bool,
    logits: Vec<f32>,
}

impl<'m, 'a> ReferenceEngine<'m, 'a> {
    pub fn new(model: &'m reference::Model<'a>) -> Self {
        Self {
            model,
            sequence: model.sequence(0),
            fresh: true,
            logits: Vec::new(),
        }
    }
}

impl Engine for ReferenceEngine<'_, '_> {
    fn context(&self) -> usize {
        self.model.context()
    }

    fn reset(&mut self, _capacity: usize) -> Result<()> {
        self.sequence = self.model.sequence(0);
        self.fresh = true;
        Ok(())
    }

    fn feed(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.feed_inputs(&[Input::Tokens(tokens)])
    }

    fn feed_inputs(&mut self, inputs: &[Input<'_>]) -> Result<&[f32]> {
        if self.fresh {
            // The reference engine picks llama.cpp batch rounding for the first prompt.
            let rows = inputs.iter().map(Input::len).sum();
            self.sequence = self.model.sequence(rows);
            self.fresh = false;
        }
        self.logits = self.sequence.prefill_inputs(inputs, None)?;
        Ok(&self.logits)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// End-of-turn token or the caller stopped on content.
    Stop,
    Length,
    /// The caller went away.
    Cancelled,
}

/// Holds the engine and the tokens it has consumed, so a prompt that extends
/// the previous one only feeds the new suffix.
pub struct Session<'e> {
    engine: Box<dyn Engine + 'e>,
    fed: Vec<u32>,
    /// The engine state holds embedding rows that `fed` does not record.
    embedded: bool,
    capacity: usize,
    ctx: usize,
    end_ids: Vec<u32>,
    /// Encodes one image file's bytes into embedding rows, when a projector is loaded.
    #[cfg(feature = "vision")]
    pub vision: Option<inkling_vision::Encoder<'e>>,
    pub prefix_store: Option<PrefixStore>,
    /// Reuse fed prefixes (memory, checkpoints, disk); off feeds every prompt from scratch.
    pub reuse: bool,
    pub(crate) spec: spec::Args,
    pub(crate) drafts: spec::DraftSession,
    /// Tokens of the current turn's prompt, the checkpoint taken after feeding it.
    prompt_len: usize,
}

/// Embedding rows to insert before `prompt[offset]`, e.g. one encoded image.
pub type Embedding = (usize, Vec<f32>);

impl<'e> Session<'e> {
    /// `end_ids` end a turn; `ctx` is the capacity requested on reset.
    pub fn new(engine: Box<dyn Engine + 'e>, ctx: usize, end_ids: Vec<u32>) -> Self {
        Self {
            engine,
            fed: Vec::new(),
            embedded: false,
            capacity: 0,
            ctx,
            end_ids,
            #[cfg(feature = "vision")]
            vision: None,
            prefix_store: None,
            reuse: true,
            spec: spec::Args::default(),
            drafts: spec::DraftSession::default(),
            prompt_len: 0,
        }
    }

    /// Forgets the fed tokens, so the next prompt is fed from scratch.
    pub fn reset(&mut self) {
        self.fed.clear();
    }

    pub fn fed(&self) -> &[u32] {
        &self.fed
    }

    pub fn context_limit(&self) -> usize {
        self.ctx.min(self.engine.context())
    }

    pub fn has_vision(&self) -> bool {
        #[cfg(feature = "vision")]
        return self.vision.is_some();
        #[cfg(not(feature = "vision"))]
        false
    }

    fn prefill(
        &mut self,
        prompt: &[u32],
        embeddings: &[Embedding],
        budget: usize,
        cancel: Option<&dyn Fn() -> bool>,
    ) -> Result<(usize, Vec<f32>)> {
        ensure!(!prompt.is_empty(), "the prompt encodes to zero tokens");
        // shortcut: prompts with embeddings are fed from scratch and never reused;
        // hash the image bytes into `fed` if multi-turn image chats need reuse.
        ensure!(
            embeddings.is_sorted_by_key(|(offset, _)| *offset)
                && embeddings.iter().all(|(offset, _)| *offset <= prompt.len()),
            "embedding offsets must be ordered and within the prompt"
        );
        let common = self
            .fed
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        // The last prompt token must be fed to get fresh logits.
        let common = common.min(prompt.len() - 1);
        let needed = prompt_rows(prompt.len(), embeddings)?
            .checked_add(budget)
            .ok_or_else(|| anyhow::anyhow!("context size overflow"))?;
        let capacity = self.context_limit();
        ensure!(needed <= capacity, "prompt and generation exceed context");
        let text = self.reuse && embeddings.is_empty();
        // In memory: everything fed, or the latest checkpoint within the common prefix.
        let mut memory = if text && !self.embedded && needed <= self.capacity {
            if common == self.fed.len() {
                common
            } else {
                self.engine.rollback_point(common)
            }
        } else {
            0
        };
        let mut common = 0;
        if text && let Some(store) = &mut self.prefix_store {
            let mut limit = prompt.len() - 1;
            while limit > memory {
                ensure!(!cancel.is_some_and(|f| f()), "prefill cancelled");
                let hit = match store.longest_prefix(&prompt[..limit]) {
                    Ok(Some(hit)) if hit.tokens > memory => hit,
                    Ok(_) => break,
                    Err(error) => {
                        eprintln!("state: prefix lookup failed: {error:#}");
                        break;
                    }
                };
                self.engine.reset(capacity)?;
                memory = 0;
                match store.restore(&hit, |part, input| {
                    ensure!(!cancel.is_some_and(|f| f()), "prefix restore cancelled");
                    self.engine.load_prefix_part(part, input)
                }) {
                    Ok(()) => {
                        (common, self.capacity) = (hit.tokens, capacity);
                        break;
                    }
                    Err(error) => {
                        eprintln!("state: ignoring prefix of {} tokens: {error:#}", hit.tokens);
                        limit = hit.tokens - 1;
                    }
                }
            }
        }
        if common == 0 && memory > 0 && (memory == self.fed.len() || self.engine.truncate(memory)) {
            common = memory;
        }
        if common == 0 {
            self.fed.clear();
            self.engine.reset(capacity)?;
            self.capacity = capacity;
        }
        self.fed.clear();
        self.fed.extend_from_slice(prompt);
        self.embedded = !embeddings.is_empty();
        let logits = if embeddings.is_empty() {
            self.feed_text(prompt, common, cancel)
        } else {
            let mut inputs = Vec::with_capacity(2 * embeddings.len() + 1);
            let mut start = 0;
            for (offset, rows) in embeddings {
                inputs.push(Input::Tokens(&prompt[start..*offset]));
                inputs.push(Input::Embeddings(rows));
                start = *offset;
            }
            inputs.push(Input::Tokens(&prompt[start..]));
            inputs.retain(|input| !input.is_empty());
            if let Some(cancel) = cancel {
                let mut logits = Vec::new();
                for input in inputs {
                    for first in (0..input.len()).step_by(fast::TILE) {
                        ensure!(!cancel(), "prefill cancelled");
                        let end = (first + fast::TILE).min(input.len());
                        let chunk = match input {
                            Input::Tokens(ids) => Input::Tokens(&ids[first..end]),
                            Input::Embeddings(rows) => {
                                let width = rows.len() / input.len();
                                Input::Embeddings(&rows[first * width..end * width])
                            }
                        };
                        let next = self.engine.feed_inputs(&[chunk])?;
                        if end == input.len() {
                            logits.clear();
                            logits.extend_from_slice(next);
                        }
                    }
                }
                Ok(logits)
            } else {
                self.engine.feed_inputs(&inputs).map(<[f32]>::to_vec)
            }
        };
        // On error the engine state is unknown, so force a reset next time.
        let logits = logits.inspect_err(|_| self.fed.clear())?;
        if self.reuse && !self.embedded && !cancel.is_some_and(|f| f()) {
            self.engine.checkpoint();
        }
        self.prompt_len = prompt.len();
        Ok((common, logits))
    }

    fn feed_text(
        &mut self,
        prompt: &[u32],
        mut start: usize,
        cancel: Option<&dyn Fn() -> bool>,
    ) -> Result<Vec<f32>> {
        loop {
            ensure!(!cancel.is_some_and(|f| f()), "prefill cancelled");
            let mut end = prompt.len();
            if self.reuse && self.prefix_store.is_some() {
                let boundary = (start / CHECKPOINT_ROWS + 1) * CHECKPOINT_ROWS;
                end = end.min(boundary);
            }
            if cancel.is_some() {
                end = end.min(start + fast::TILE);
            }
            let logits = self.engine.feed(&prompt[start..end])?;
            let last = (end == prompt.len()).then(|| logits.to_vec());
            if self.reuse
                && end.is_multiple_of(CHECKPOINT_ROWS)
                && !cancel.is_some_and(|f| f())
                && let Some(store) = &mut self.prefix_store
            {
                save_prefix(store, &*self.engine, &prompt[..end], cancel);
            }
            if let Some(last) = last {
                return Ok(last);
            }
            start = end;
        }
    }

    /// Samples up to `max_tokens` after `prompt`. `on_token` sees every sampled
    /// token (end tokens included) and returns false to stop. Returns the finish
    /// reason and the number of prompt tokens reused from the previous call.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        embeddings: &[Embedding],
        max_tokens: usize,
        sampler: &mut Sampler,
        on_token: impl FnMut(u32, &mut Sampler) -> Result<bool>,
    ) -> Result<(Finish, usize)> {
        self.generate_cancellable(prompt, embeddings, max_tokens, sampler, None, on_token)
    }

    pub fn generate_cancellable(
        &mut self,
        prompt: &[u32],
        embeddings: &[Embedding],
        max_tokens: usize,
        sampler: &mut Sampler,
        cancel: Option<&dyn Fn() -> bool>,
        mut on_token: impl FnMut(u32, &mut Sampler) -> Result<bool>,
    ) -> Result<(Finish, usize)> {
        let rows = prompt_rows(prompt.len(), embeddings)?;
        let limit = self.context_limit();
        ensure!(rows <= limit, "prompt exceeds the context limit");
        let max_tokens = max_tokens.min(limit - rows);
        let (reused, mut logits) = match self.prefill(prompt, embeddings, max_tokens, cancel) {
            Ok(prefill) => prefill,
            Err(error) => {
                self.reset();
                if cancel.is_some_and(|f| f()) {
                    return Ok((Finish::Cancelled, 0));
                }
                return Err(error);
            }
        };
        let mut finish = Finish::Length;
        let mut speculator = Speculator::new(&self.spec, &self.drafts);
        let mut sampled = 0;
        while sampled < max_tokens {
            if cancel.is_some_and(|f| f()) {
                self.reset();
                return Ok((Finish::Cancelled, reused));
            }
            let save_boundaries = self.reuse && !self.embedded && self.prefix_store.is_some();
            let tile_limit = if save_boundaries {
                CHECKPOINT_ROWS - self.fed.len() % CHECKPOINT_ROWS
            } else {
                fast::TILE
            };
            let (count, done) = speculator
                .step(
                    Decode {
                        engine: &mut *self.engine,
                        sampler,
                        history: &mut self.fed,
                        logits: &mut logits,
                        cancel,
                    },
                    max_tokens - sampled,
                    tile_limit,
                    |id, sampler| {
                        if cancel.is_some_and(|f| f()) || !on_token(id, sampler)? {
                            Ok(Some(Finish::Cancelled))
                        } else if self.end_ids.contains(&id) {
                            Ok(Some(Finish::Stop))
                        } else {
                            Ok(None)
                        }
                    },
                    |_| Ok(()),
                )
                .inspect_err(|_| self.fed.clear())?;
            sampled += count;
            if let Some(done) = done {
                finish = done;
                break;
            }
            if self.reuse
                && !self.embedded
                && !cancel.is_some_and(|f| f())
                && self.fed.len().is_multiple_of(CHECKPOINT_ROWS)
                && let Some(store) = &mut self.prefix_store
            {
                save_prefix(store, &*self.engine, &self.fed, cancel);
            }
        }
        if self.spec.spec != spec::Mode::Off {
            eprintln!("Spec {:?}: {}", self.spec.spec, speculator.stats());
        }
        if cancel.is_some_and(|f| f()) {
            self.reset();
            return Ok((Finish::Cancelled, reused));
        }
        self.save_turn(cancel);
        if cancel.is_some_and(|f| f()) {
            self.reset();
            finish = Finish::Cancelled;
        }
        Ok((finish, reused))
    }

    /// Writes the end-of-turn state, and the state after this turn's prompt (what the next request
    /// reuses when the client drops reasoning), to the disk store. A failure only costs future reuse.
    fn save_turn(&mut self, cancel: Option<&dyn Fn() -> bool>) {
        if self.reuse
            && !self.embedded
            && let Some(store) = &mut self.prefix_store
        {
            save_prefix(store, &*self.engine, &self.fed, cancel);
            if self.prompt_len < self.fed.len() && !cancel.is_some_and(|f| f()) {
                save_prefix(store, &*self.engine, &self.fed[..self.prompt_len], cancel);
            }
        }
    }
}

fn prompt_rows(text: usize, embeddings: &[Embedding]) -> Result<usize> {
    embeddings.iter().try_fold(text, |rows, (_, values)| {
        rows.checked_add(Input::Embeddings(values).len())
            .ok_or_else(|| anyhow::anyhow!("prompt size overflow"))
    })
}

fn save_prefix(
    store: &mut PrefixStore,
    engine: &dyn Engine,
    ids: &[u32],
    cancel: Option<&dyn Fn() -> bool>,
) {
    let saved = store.save(ids, |part, out| {
        ensure!(!cancel.is_some_and(|f| f()), "prefix save cancelled");
        engine.save_prefix_part(part, out)
    });
    if let Err(error) = saved
        && !cancel.is_some_and(|f| f())
    {
        eprintln!(
            "state: could not save prefix of {} tokens: {error:#}",
            ids.len()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::Params;

    #[test]
    fn ticket_lock_is_fifo() {
        let lock = TicketLock::default();
        let start = std::sync::Barrier::new(3);
        let acquired = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| {
                    start.wait();
                    for _ in 0..32 {
                        let guard = lock.lock();
                        acquired.lock().unwrap().push(guard.ticket);
                        std::thread::yield_now();
                    }
                });
            }
        });
        assert_eq!(acquired.into_inner().unwrap(), (0..96).collect::<Vec<_>>());
    }

    /// Logits favor `(last + 1) % 4`; records every fed batch.
    struct Toy {
        fed: Vec<Vec<u32>>,
        resets: usize,
        logits: Vec<f32>,
    }

    impl Engine for &mut Toy {
        fn reset(&mut self, _: usize) -> Result<()> {
            self.resets += 1;
            Ok(())
        }
        fn feed(&mut self, tokens: &[u32]) -> Result<&[f32]> {
            self.fed.push(tokens.to_vec());
            let next = (*tokens.last().unwrap() as usize + 1) % 4;
            self.logits = (0..4).map(|i| if i == next { 1. } else { 0. }).collect();
            Ok(&self.logits)
        }
        /// Records each embedding row as ID 9.
        fn feed_inputs(&mut self, inputs: &[Input<'_>]) -> Result<&[f32]> {
            let ids: Vec<u32> = inputs
                .iter()
                .flat_map(|input| match *input {
                    Input::Tokens(ids) => ids.to_vec(),
                    Input::Embeddings(_) => vec![9; input.len()],
                })
                .collect();
            self.feed(&ids)
        }
    }

    #[test]
    fn cancellation_during_prefill_forgets_the_partial_history() {
        let mut toy = Toy {
            fed: Vec::new(),
            resets: 0,
            logits: Vec::new(),
        };
        let mut session = Session::new(Box::new(&mut toy), fast::TILE * 4, Vec::new());
        let checks = std::cell::Cell::new(0);
        let cancel = || {
            checks.set(checks.get() + 1);
            checks.get() > 2
        };
        let result = session
            .generate_cancellable(
                &vec![1; fast::TILE * 3],
                &[],
                1,
                &mut Sampler::new(Params::greedy()),
                Some(&cancel),
                |_, _| unreachable!(),
            )
            .unwrap();
        assert_eq!(result, (Finish::Cancelled, 0));
        assert!(session.fed.is_empty());
        drop(session);
        assert!(toy.fed.iter().map(Vec::len).sum::<usize>() < fast::TILE * 3);
    }

    #[test]
    fn reuses_prefix_and_stops_on_end() {
        let mut toy = Toy {
            fed: vec![],
            resets: 0,
            logits: vec![],
        };
        {
            let mut session = Session::new(Box::new(&mut toy), 64, vec![3]);
            let mut sampler = Sampler::new(Params::greedy());
            let mut seen = vec![];
            let mut push = |id, _: &mut Sampler| {
                seen.push(id);
                Ok(true)
            };
            assert_eq!(
                session
                    .generate(&[0], &[], 8, &mut sampler, &mut push)
                    .unwrap(),
                (Finish::Stop, 0)
            );
            // Fed: 0, 1, 2 (3 is the end token and is not fed).
            assert_eq!(
                session
                    .generate(&[0, 1, 2, 3, 0], &[], 1, &mut sampler, &mut push)
                    .unwrap(),
                (Finish::Length, 3)
            );
            assert_eq!(seen, [1, 2, 3, 1]);
        }
        assert_eq!(toy.resets, 1);
        assert_eq!(toy.fed, [vec![0], vec![1], vec![2], vec![3, 0]]);
    }

    /// Like `Toy`, with checkpoints and a state that is just the fed IDs.
    #[derive(Default)]
    struct Rollback {
        state: Vec<u32>,
        checkpoints: Vec<usize>,
        fed: Vec<Vec<u32>>,
        logits: Vec<f32>,
    }

    impl Engine for &mut Rollback {
        fn reset(&mut self, _: usize) -> Result<()> {
            (self.state, self.checkpoints) = (vec![], vec![]);
            Ok(())
        }
        fn feed(&mut self, tokens: &[u32]) -> Result<&[f32]> {
            self.fed.push(tokens.to_vec());
            self.state.extend_from_slice(tokens);
            let next = (*tokens.last().unwrap() as usize + 1) % 4;
            self.logits = (0..4).map(|i| if i == next { 1. } else { 0. }).collect();
            Ok(&self.logits)
        }
        fn truncate(&mut self, len: usize) -> bool {
            let ok = self.checkpoints.contains(&len);
            if ok {
                self.state.truncate(len);
            }
            ok
        }
        fn rollback_point(&self, len: usize) -> usize {
            self.checkpoints
                .iter()
                .copied()
                .filter(|&c| c <= len)
                .max()
                .unwrap_or(0)
        }
        fn checkpoint(&mut self) {
            self.checkpoints.push(self.state.len());
        }
        fn save_prefix_part(&self, part: PrefixPart, out: &mut dyn Write) -> Result<()> {
            match part {
                PrefixPart::Extent { first, rows, .. } => {
                    out.write_all(
                        &self.state[first..first + rows]
                            .iter()
                            .map(|&v| v as u8)
                            .collect::<Vec<_>>(),
                    )?;
                }
                PrefixPart::Hybrid { position } => {
                    serde_json::to_writer(out, &self.state[..position])?;
                }
            }
            Ok(())
        }
        fn load_prefix_part(&mut self, part: PrefixPart, input: &mut dyn Read) -> Result<()> {
            match part {
                PrefixPart::Extent { rows, .. } => {
                    let mut bytes = vec![0; rows];
                    input.read_exact(&mut bytes)?;
                }
                PrefixPart::Hybrid { position } => {
                    self.state = serde_json::from_reader(input)?;
                    self.checkpoints.clear();
                    ensure!(self.state.len() == position, "wrong restored position");
                }
            }
            Ok(())
        }
    }

    #[test]
    fn locked_engine_forwards_checkpoint_and_truncate() {
        let mut inner = Rollback::default();
        {
            let mut engine = LockedEngine::new(&mut inner, Arc::new(TicketLock::default()));
            engine.reset(8).unwrap();
            engine.feed(&[1, 2]).unwrap();
            engine.checkpoint();
            engine.feed(&[3]).unwrap();
            assert_eq!(engine.rollback_point(3), 2);
            assert!(engine.truncate(2));
        }
        assert_eq!(inner.state, [1, 2]);
    }

    #[test]
    fn session_reuses_turn_end_and_periodic_checkpoints() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/kv-tests")
            .join(format!("session-prefix-{}", std::process::id()));
        let open = || {
            PrefixStore::open(
                &dir,
                42,
                ["a", "b"],
                "exact",
                1,
                1 << 20,
                std::time::Duration::ZERO,
            )
            .unwrap()
        };
        let mut a = Rollback::default();
        let mut prompt: Vec<u32> = (0..(CHECKPOINT_ROWS + 5))
            .map(|i| (i % 47) as u32)
            .collect();
        {
            let mut session = Session::new(Box::new(&mut a), CHECKPOINT_ROWS + 16, Vec::new());
            session.prefix_store = Some(open());
            session
                .generate(
                    &prompt,
                    &[],
                    1,
                    &mut Sampler::new(Params::greedy()),
                    |_, _| Ok(true),
                )
                .unwrap();
        }
        assert_eq!(
            a.fed.iter().map(Vec::len).collect::<Vec<_>>(),
            [CHECKPOINT_ROWS, 5]
        );

        let mut b = Rollback::default();
        prompt.extend([1, 2]);
        {
            let mut session = Session::new(Box::new(&mut b), CHECKPOINT_ROWS + 16, Vec::new());
            session.prefix_store = Some(open());
            let (reused, logits) = session.prefill(&prompt, &[], 1, None).unwrap();
            assert_eq!(reused, CHECKPOINT_ROWS + 5);
            assert_eq!(logits, [0., 0., 0., 1.]);
        }
        assert_eq!(b.fed, [vec![1, 2]]);
        assert_eq!(b.state, prompt);

        prompt[CHECKPOINT_ROWS + 2] = 99;
        let mut c = Rollback::default();
        {
            let mut session = Session::new(Box::new(&mut c), CHECKPOINT_ROWS + 16, Vec::new());
            session.prefix_store = Some(open());
            let (reused, _) = session.prefill(&prompt, &[], 1, None).unwrap();
            assert_eq!(reused, CHECKPOINT_ROWS);
        }
        assert_eq!(c.fed, [prompt[CHECKPOINT_ROWS..].to_vec()]);
        assert_eq!(c.state, prompt);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn embeddings_go_in_place_and_block_reuse() {
        let mut toy = Toy {
            fed: vec![],
            resets: 0,
            logits: vec![],
        };
        {
            let mut session = Session::new(Box::new(&mut toy), 64, vec![3]);
            let mut sampler = Sampler::new(Params::greedy());
            // Two HIDDEN-wide rows before prompt[1].
            let image = [(1, vec![0.; 2 * 2304])];
            let ok = |_, _: &mut Sampler| Ok(true);
            session
                .generate(&[5, 6, 7], &image, 1, &mut sampler, ok)
                .unwrap();
            // The next prompt extends the text but must not reuse the image state.
            let (_, reused) = session
                .generate(&[5, 6, 7, 1], &[], 1, &mut sampler, ok)
                .unwrap();
            assert_eq!(reused, 0);
            assert!(
                session
                    .generate(&[5], &[(2, vec![])], 1, &mut sampler, ok)
                    .is_err()
            );
        }
        assert_eq!(toy.resets, 2);
        assert_eq!(toy.fed, [vec![5, 9, 9, 6, 7], vec![5, 6, 7, 1]]);
    }
}
