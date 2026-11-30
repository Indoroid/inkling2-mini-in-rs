//! Byte-bounded expert slot cache: single-flight reads, decayed-use (CRF) eviction, refcounted leases.
use crate::{
    layout::Layout,
    reader::{Backend, Done, IoScheduler, Job, Reader, ReaderConfig, Seg},
};
use anyhow::{Context, Result, bail, ensure};
use std::{
    collections::HashMap,
    fs::File,
    io,
    ops::Deref,
    os::fd::{AsRawFd, FromRawFd},
    path::Path,
    sync::{Arc, Condvar, Mutex, MutexGuard},
    time::{Duration, Instant},
};

/// Decay half-life of the use count, in tokens.
const HALF_LIFE: f64 = 128.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub layer: u16,
    pub expert: u16,
}

impl Key {
    pub fn new(layer: usize, expert: usize) -> Self {
        Self { layer: u16::try_from(layer).expect("layer out of range"), expert: u16::try_from(expert).expect("expert out of range") }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Priority {
    Demand,
    Speculative,
    /// Startup fill from usage hints: only takes a free slot, never evicts, has no speculative quota,
    /// and waits in the low-priority queue until a demand request promotes it.
    Warm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ready,
    InFlight,
    /// Speculative request refused: quota of unused speculative slots reached, or no evictable slot.
    Rejected,
}

#[derive(Clone, Debug)]
pub struct CacheConfig {
    /// Slot bytes per size class, in `Layout::classes()` order.
    pub class_bytes: Vec<usize>,
    pub reader: ReaderConfig,
    pub huge_pages: bool,
    /// Benchmarks only: physical bytes per class; further slots alias them (contents are garbage).
    pub backing_bytes: Option<usize>,
}

impl CacheConfig {
    /// Splits `budget` across classes in proportion to each class's total expert bytes, so every layer
    /// keeps about the same fraction of its experts. Measured on Inkling-2-Mini: weighting
    /// by per-token demand bytes starved the four Q8_0 layers (69% hits vs 96%) and read 11% more per
    /// token. CRF already favours the loop-core layers inside a class.
    pub fn split(layout: &Layout, budget: usize) -> Self {
        let classes = layout.classes();
        let mut weight = vec![0f64; classes.len()];
        let mut floor = vec![0usize; classes.len()];
        for l in &layout.layers {
            let c = layout.class_of(l.layer);
            weight[c] += (l.n_expert * l.stride) as f64;
            floor[c] = floor[c].max(2 * l.n_used * l.stride);
        }
        let total: f64 = weight.iter().sum();
        let class_bytes = weight.iter().zip(floor).map(|(w, f)| ((budget as f64 * w / total) as usize).max(f)).collect();
        Self { class_bytes, reader: ReaderConfig::default(), huge_pages: true, backing_bytes: None }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// Demand requests that found the expert ready.
    pub hits: u64,
    /// Demand requests that had to wait (includes `coalesced`).
    pub misses: u64,
    /// Demand misses that joined a read already in flight.
    pub coalesced: u64,
    pub spec_issued: u64,
    pub spec_rejected: u64,
    pub spec_cancelled: u64,
    /// Speculative entries later used by a demand request.
    pub spec_used: u64,
    /// Warm-fill reads issued.
    pub warm_issued: u64,
    pub bytes_read: u64,
    /// Completed bytes by the priority at which the producer issued the read.
    pub demand_bytes: u64,
    pub spec_bytes: u64,
    pub warm_bytes: u64,
    /// Bytes of speculative reads evicted without a demand use.
    pub wasted_spec_bytes: u64,
    /// Time spent blocked in `wait_any` and in demand requests waiting for a slot.
    pub stall: Duration,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum St {
    Free,
    InFlight,
    Ready,
    Failed,
}

struct Slot {
    class: usize,
    addr: usize,
    key: Key,
    st: St,
    refs: usize,
    /// Demand tickets keep the slot from eviction until their owners drop them.
    pins: usize,
    generation: u32,
    /// Loaded speculatively and not yet used by demand.
    spec: bool,
    /// Loaded by warm fill and not yet used by demand.
    warm: bool,
    score: f64,
    last: u64,
    /// Completion order, so `wait_any` hands out reads in arrival order.
    seq: u64,
    read_len: usize,
    origin: Priority,
    err: String,
    /// Physical lane of an aliased (benchmark) arena.
    lane: usize,
}

impl Slot {
    fn decayed(&self, now: u64) -> f64 {
        self.score * 0.5f64.powf((now - self.last) as f64 / HALF_LIFE)
    }

    fn touch(&mut self, now: u64) {
        self.score = self.decayed(now) + 1.0;
        self.last = now;
    }

    fn tag(&self, i: usize) -> u64 {
        (self.generation as u64) << 32 | i as u64
    }
}

struct Inner {
    slots: Vec<Slot>,
    map: HashMap<Key, usize>,
    free: Vec<Vec<usize>>,
    /// Per class, which aliased lanes an in-flight read is writing (empty when not aliased).
    lane_busy: Vec<Vec<bool>>,
    now: u64,
    seq: u64,
    stats: Stats,
}

impl Inner {
    fn free_lane(&mut self, i: usize) {
        let s = &self.slots[i];
        if let Some(b) = self.lane_busy[s.class].get_mut(s.lane) {
            *b = false;
        }
    }

    fn release(&mut self, i: usize) {
        if self.slots[i].st == St::InFlight {
            self.free_lane(i);
        }
        let s = &mut self.slots[i];
        if s.st == St::Ready && s.spec {
            self.stats.wasted_spec_bytes += s.read_len as u64;
        }
        if s.st != St::Free {
            self.map.remove(&s.key);
            assert_eq!(s.pins, 0);
            s.st = St::Free;
            self.free[s.class].push(i);
        }
    }

    /// Free slot first, else the unleased ready entry with the lowest rank (speculative first, then decayed use).
    fn victim(&mut self, class: usize) -> Option<usize> {
        if let Some(i) = self.free[class].pop() {
            return Some(i);
        }
        let now = self.now;
        let i = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.class == class && s.refs == 0 && s.pins == 0 && matches!(s.st, St::Ready | St::Failed))
            .map(|(i, s)| (i, !s.spec, s.decayed(now)))
            // shortcut: linear scan over ~1.4k slots per miss, switch to a heap if it shows in profiles
            .min_by(|a, b| (a.1, a.2).partial_cmp(&(b.1, b.2)).unwrap())
            .map(|b| b.0)?;
        self.release(i);
        self.free[class].pop();
        Some(i)
    }
}

struct Arena {
    ptr: *mut u8,
    len: usize,
    slot: usize,
    /// Benchmark aliasing: memfd holding `lanes` physical slots that virtual slots are remapped onto.
    alias: Option<(File, usize)>,
}

// SAFETY: the arena is plain memory; slot ownership is coordinated by the cache mutex.
unsafe impl Send for Arena {}
// SAFETY: as above.
unsafe impl Sync for Arena {}

impl Arena {
    fn new(len: usize, slot: usize, backing: Option<usize>, huge: bool) -> io::Result<Self> {
        let prot = libc::PROT_READ | libc::PROT_WRITE;
        // SAFETY: fresh anonymous mapping; the result is checked below.
        let ptr = unsafe { libc::mmap(std::ptr::null_mut(), len, prot, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0) };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let mut arena = Self { ptr: ptr.cast(), len, slot, alias: None };
        match backing {
            Some(b) if b < len => {
                // SAFETY: the name is a valid C string; the fd is checked and then owned by `File`.
                let fd = unsafe { libc::memfd_create(c"les-alias".as_ptr(), libc::MFD_CLOEXEC) };
                if fd < 0 {
                    return Err(io::Error::last_os_error());
                }
                // SAFETY: fresh fd from memfd_create.
                let mem = unsafe { File::from_raw_fd(fd) };
                let lanes = (b / slot).max(1);
                mem.set_len((lanes * slot) as u64)?;
                arena.alias = Some((mem, lanes));
                for i in 0..len / slot {
                    arena.map_lane(i, i % lanes)?;
                }
            }
            _ if huge => {
                // SAFETY: advisory only, on our own mapping; failure is harmless.
                unsafe { libc::madvise(arena.ptr.cast(), len, libc::MADV_HUGEPAGE) };
            }
            _ => {}
        }
        Ok(arena)
    }
}

impl Arena {
    /// Points slot `i` at physical lane `lane`. Two in-flight reads must never share a lane: btrfs
    /// verifies O_DIRECT checksums on the user buffer and fails with EIO if another DMA overwrote it.
    fn map_lane(&self, i: usize, lane: usize) -> io::Result<()> {
        let (mem, _) = self.alias.as_ref().unwrap();
        let at = self.ptr.wrapping_add(i * self.slot).cast();
        let prot = libc::PROT_READ | libc::PROT_WRITE;
        // SAFETY: MAP_FIXED replaces pages inside our own reservation, for a slot no lease or read uses.
        let p = unsafe { libc::mmap(at, self.slot, prot, libc::MAP_SHARED | libc::MAP_FIXED, mem.as_raw_fd(), (lane * self.slot) as libc::off_t) };
        if p == libc::MAP_FAILED { Err(io::Error::last_os_error()) } else { Ok(()) }
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        // SAFETY: we own this mapping and no slot pointer outlives the Arc holding it.
        unsafe { libc::munmap(self.ptr.cast(), self.len) };
    }
}

struct Shared {
    m: Mutex<Inner>,
    cv: Condvar,
    arenas: Vec<Arena>,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.m.lock().unwrap()
    }
}

/// The expert cache. Dropping it stops the reader; outstanding leases stay valid.
pub struct Cache {
    // dropped first: joins the I/O thread before the arenas can go away
    reader: Arc<Reader>,
    shared: Arc<Shared>,
    layout: Arc<Layout>,
    class_of: Vec<usize>,
    slots_per_class: Vec<usize>,
    /// Max unused speculative entries per class (2 x top-k), so prediction cannot flush the hot set.
    spec_quota: Vec<usize>,
}

impl Cache {
    /// `path` is the GGUF the layout was built from.
    pub fn new(path: &Path, layout: Arc<Layout>, cfg: &CacheConfig) -> Result<Self> {
        Self::from_file(File::open(path).with_context(|| path.display().to_string())?, layout, cfg)
    }

    pub fn from_file(file: File, layout: Arc<Layout>, cfg: &CacheConfig) -> Result<Self> {
        layout.validate(file.metadata()?.len())?;
        let classes = layout.classes();
        ensure!(cfg.class_bytes.len() == classes.len(), "need bytes for {} size classes", classes.len());
        let class_of: Vec<usize> = (0..layout.layers.len()).map(|l| layout.class_of(l)).collect();
        let (mut arenas, mut slots, mut free, mut slots_per_class, mut spec_quota) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (c, &size) in classes.iter().enumerate() {
            let n = cfg.class_bytes[c] / size;
            let n_used = layout.layers.iter().filter(|l| class_of[l.layer] == c).map(|l| l.n_used).max().unwrap();
            ensure!(n >= 2 * n_used, "class {c}: {n} slots of {size} B, need at least {}", 2 * n_used);
            ensure!(n <= u32::MAX as usize - slots.len() && n * size <= isize::MAX as usize,
                "class {c}: slot arena too large");
            slots.try_reserve(n)?;
            let arena = Arena::new(n * size, size, cfg.backing_bytes, cfg.huge_pages).context("slot arena")?;
            let base = slots.len();
            slots.extend((0..n).map(|i| Slot {
                class: c,
                addr: arena.ptr as usize + i * size,
                key: Key::new(0, 0),
                st: St::Free,
                refs: 0,
                pins: 0,
                generation: 0,
                spec: false,
                warm: false,
                score: 0.0,
                last: 0,
                seq: 0,
                read_len: 0,
                origin: Priority::Demand,
                err: String::new(),
                lane: arena.alias.as_ref().map_or(0, |a| i % a.1),
            }));
            free.push((base..base + n).rev().collect());
            slots_per_class.push(n);
            spec_quota.push(2 * n_used);
            arenas.push(arena);
        }
        let buffers: Vec<(usize, usize)> = arenas.iter().map(|a| (a.ptr as usize, a.len)).collect();
        let lane_busy = arenas.iter().map(|a| vec![false; a.alias.as_ref().map_or(0, |x| x.1)]).collect();
        let mut reader_cfg = cfg.reader.clone();
        // remapped lanes would invalidate pinned pages
        reader_cfg.fixed_buffers &= arenas.iter().all(|a| a.alias.is_none());
        let inner = Inner { slots, map: HashMap::new(), free, lane_busy, now: 0, seq: 0, stats: Stats::default() };
        let shared = Arc::new(Shared { m: Mutex::new(inner), cv: Condvar::new(), arenas });
        let s = shared.clone();
        let done: Done = Arc::new(move |tag, r: io::Result<()>| {
            let (i, generation) = (tag as u32 as usize, (tag >> 32) as u32);
            let mut m = s.lock();
            m.seq += 1;
            let seq = m.seq;
            let slot = &mut m.slots[i];
            if slot.generation != generation || slot.st != St::InFlight {
                return; // stale generation: the slot was reassigned
            }
            slot.seq = seq;
            let class = slot.class;
            let lane = slot.lane;
            if let Some(b) = m.lane_busy[class].get_mut(lane) {
                *b = false;
            }
            let slot = &mut m.slots[i];
            let bytes = slot.read_len as u64;
            match r {
                Ok(()) => {
                    slot.st = St::Ready;
                    let origin = slot.origin;
                    match origin {
                        Priority::Demand => m.stats.demand_bytes += bytes,
                        Priority::Speculative => m.stats.spec_bytes += bytes,
                        Priority::Warm => m.stats.warm_bytes += bytes,
                    }
                    m.stats.bytes_read += bytes;
                }
                Err(e) => (slot.st, slot.err) = (St::Failed, e.to_string()),
            }
            drop(m);
            s.cv.notify_all();
        });
        let reader = Reader::new(file, &reader_cfg, &buffers, done).context("expert reader")?;
        Ok(Self { reader: Arc::new(reader), shared, layout, class_of, slots_per_class, spec_quota })
    }

    pub fn scheduler(&self) -> IoScheduler {
        IoScheduler::shared(&self.reader)
    }

    pub fn backend(&self) -> Backend {
        self.reader.backend
    }

    pub fn slots_per_class(&self) -> &[usize] {
        &self.slots_per_class
    }

    pub fn stats(&self) -> Stats {
        self.shared.lock().stats
    }

    /// Advances the decay clock by one token.
    pub fn tick_token(&self) {
        self.shared.lock().now += 1;
    }

    /// Starts loading `key` unless it is cached or in flight. Each demand request counts as one use
    /// (call it once per visit, loop passes included) and pins the entry until a `try_get` or
    /// `wait_any` collects it, so collect every demand request. A demand request blocks only when every slot
    /// of its class is busy and some read is still in flight; it fails if all are leased.
    pub fn request(&self, key: Key, prio: Priority) -> Result<Status> {
        ensure!(prio != Priority::Demand, "use Cache::demand to request an expert with a pin");
        Ok(self.request_inner(key, prio, false)?.0)
    }

    /// Pins the resulting slot or error for this caller. Dropping the ticket releases the pin.
    pub fn demand(&self, key: Key) -> Result<Ticket> {
        Ok(self.request_inner(key, Priority::Demand, true)?.1.unwrap())
    }

    /// Demand-priority read and pin whose use is conditional on future commitment.
    pub fn demand_untracked(&self, key: Key) -> Result<Ticket> {
        Ok(self.request_inner(key, Priority::Demand, false)?.1.unwrap())
    }

    /// Charge committed visits in token order. An expert evicted before commit
    /// cannot retain a slot score. Rejected routes never reach this method.
    pub fn record_tokens(&self, rows: impl IntoIterator<Item = impl IntoIterator<Item = Key>>) {
        let mut m = self.shared.lock();
        for row in rows {
            let now = m.now;
            for key in row {
                if let Some(&i) = m.map.get(&key) {
                    let slot = &mut m.slots[i];
                    slot.touch(now);
                    let was_spec = std::mem::take(&mut slot.spec);
                    m.stats.spec_used += u64::from(was_spec);
                }
            }
            m.now += 1;
        }
    }

    fn request_inner(&self, key: Key, prio: Priority, count_use: bool) -> Result<(Status, Option<Ticket>)> {
        let l = self.layout.layers.get(key.layer as usize).with_context(|| format!("{key:?}: no such layer"))?;
        ensure!((key.expert as usize) < l.n_expert, "{key:?}: no such expert");
        let demand = prio == Priority::Demand;
        let warm = prio == Priority::Warm;
        let class = self.class_of[key.layer as usize];
        let mut m = self.shared.lock();
        let mut blocked: Option<Instant> = None;
        let status = loop {
            if let Some(&i) = m.map.get(&key) {
                let inner = &mut *m;
                let s = &mut inner.slots[i];
                match (s.st, demand) {
                    (St::Failed, _) if s.pins == 0 => inner.release(i),
                    (St::Failed, false) => break Status::Rejected,
                    (st, false) => break if st == St::Ready { Status::Ready } else { Status::InFlight },
                    (st, true) => {
                        if count_use { s.touch(inner.now); }
                        s.pins = s.pins.checked_add(1).context("too many demand tickets")?;
                        let was_spec = s.spec;
                        if count_use { s.spec = false; }
                        let tag = s.tag(i);
                        inner.stats.spec_used += u64::from(was_spec && count_use);
                        if st == St::Ready {
                            inner.stats.hits += 1;
                            break Status::Ready;
                        }
                        inner.stats.misses += 1;
                        inner.stats.coalesced += 1;
                        // speculative and warm-fill reads wait in the low-priority queue
                        if was_spec || std::mem::take(&mut s.warm) {
                            self.reader.promote(tag);
                        }
                        break Status::InFlight;
                    }
                }
            }
            let lane = match self.shared.arenas[class].alias {
                Some(_) => Some(m.lane_busy[class].iter().position(|b| !b).context("backing_bytes too small for the reads in flight")?),
                None => None,
            };
            let unused_spec = || m.slots.iter().filter(|s| s.class == class && s.spec && matches!(s.st, St::InFlight | St::Ready)).count();
            if warm && m.free[class].is_empty() {
                break Status::Rejected;
            }
            if !demand && !warm && unused_spec() >= self.spec_quota[class] {
                m.stats.spec_rejected += 1;
                break Status::Rejected;
            }
            if let Some(i) = m.victim(class) {
                let now = m.now;
                let segs = l.segments(key.expert as usize);
                let arena = &self.shared.arenas[class];
                if let Some(free_lane) = lane {
                    // keep the slot's own lane when no read is using it: remapping re-faults every page
                    let own = m.slots[i].lane;
                    let lane = if m.lane_busy[class][own] { free_lane } else { own };
                    if lane != own {
                        if let Err(err) = arena.map_lane((m.slots[i].addr - arena.ptr as usize) / arena.slot, lane) {
                            m.free[class].push(i);
                            return Err(err.into());
                        }
                        m.slots[i].lane = lane;
                    }
                    m.lane_busy[class][lane] = true;
                }
                let s = &mut m.slots[i];
                (s.key, s.st, s.refs, s.spec, s.warm, s.score, s.last) = (key, St::InFlight, 0, !demand && !warm, warm, 0.0, now);
                s.generation = s.generation.wrapping_add(1);
                s.origin = prio;
                s.read_len = segs.iter().map(|g| g.len).sum();
                s.pins = usize::from(demand);
                if count_use {
                    s.touch(now);
                }
                let job = Job::expert(s.tag(i), segs.iter().map(|g| Seg { off: g.file_offset, len: g.len, dst: s.addr + g.slot_offset }).collect());
                m.map.insert(key, i);
                match prio {
                    Priority::Demand => m.stats.misses += 1,
                    Priority::Speculative => m.stats.spec_issued += 1,
                    Priority::Warm => m.stats.warm_issued += 1,
                }
                if let Err(e) = self.reader.submit(job, demand) {
                    // a broken reader: fail the slot so the collector gets the error
                    m.free_lane(i);
                    (m.slots[i].st, m.slots[i].err) = (St::Failed, e);
                    self.shared.cv.notify_all();
                }
                break Status::InFlight;
            }
            if !demand {
                m.stats.spec_rejected += 1;
                break Status::Rejected;
            }
            let busy = m.slots.iter().any(|s| s.class == class && s.st == St::InFlight);
            ensure!(busy, "expert cache class {class} too small: every slot is leased");
            blocked.get_or_insert_with(Instant::now);
            m = self.shared.cv.wait(m).unwrap();
        };
        if let Some(t) = blocked {
            m.stats.stall += t.elapsed();
        }
        let ticket = demand.then(|| {
            let i = m.map[&key];
            Ticket { shared: self.shared.clone(), slot: i, generation: m.slots[i].generation, key }
        });
        Ok((status, ticket))
    }

    /// Drops a speculative read that has not reached the device yet.
    pub fn cancel(&self, key: Key) -> bool {
        let mut m = self.shared.lock();
        let Some(&i) = m.map.get(&key) else { return false };
        let s = &m.slots[i];
        if !(s.st == St::InFlight && s.spec && self.reader.cancel(s.tag(i))) {
            return false;
        }
        m.release(i);
        m.stats.spec_cancelled += 1;
        true
    }

    /// Leases `key` if it is ready.
    pub fn try_get(&self, key: Key) -> Option<Lease> {
        let mut m = self.shared.lock();
        let i = *m.map.get(&key)?;
        (m.slots[i].st == St::Ready).then(|| self.lease(&mut m, i))
    }

    /// Leases a ready demand ticket. The caller owns the pin until it drops the ticket.
    pub fn try_collect(&self, ticket: &Ticket) -> Option<Lease> {
        if !Arc::ptr_eq(&self.shared, &ticket.shared) {
            return None;
        }
        let mut m = self.shared.lock();
        let s = &m.slots[ticket.slot];
        (s.generation == ticket.generation && s.st == St::Ready).then(|| self.lease(&mut m, ticket.slot))
    }

    /// Blocks until one of the caller's demands completes. The earliest ready read wins.
    pub fn wait_any(&self, tickets: &[&Ticket]) -> Result<(Key, Lease)> {
        ensure!(!tickets.is_empty() && tickets.iter().all(|t| Arc::ptr_eq(&self.shared, &t.shared)), "invalid expert tickets");
        let mut m = self.shared.lock();
        let mut blocked: Option<Instant> = None;
        loop {
            let mut best: Option<usize> = None;
            for t in tickets {
                let s = &m.slots[t.slot];
                ensure!(s.generation == t.generation, "stale expert ticket");
                match s.st {
                    St::Ready if best.is_none_or(|b| s.seq < m.slots[b].seq) => best = Some(t.slot),
                    St::Failed => bail!("read of {:?} failed: {}", t.key, s.err),
                    _ => {}
                }
            }
            if let Some(i) = best {
                if let Some(t) = blocked {
                    m.stats.stall += t.elapsed();
                }
                let key = m.slots[i].key;
                return Ok((key, self.lease(&mut m, i)));
            }
            blocked.get_or_insert_with(Instant::now);
            m = self.shared.cv.wait(m).unwrap();
        }
    }

    fn lease(&self, m: &mut Inner, i: usize) -> Lease {
        let s = &mut m.slots[i];
        s.refs = s.refs.checked_add(1).expect("too many expert leases");
        let l = &self.layout.layers[s.key.layer as usize];
        Lease { shared: self.shared.clone(), slot: i, key: s.key, ptr: s.addr as *const u8, len: if self.shared.arenas[s.class].alias.is_some() { 0 } else { l.payload() }, split: l.parts[1].offset }
    }
}

/// An independent demand on a specific generation of a cache slot.
pub struct Ticket {
    shared: Arc<Shared>,
    slot: usize,
    generation: u32,
    key: Key,
}

impl Ticket {
    pub fn key(&self) -> Key {
        self.key
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        let mut m = self.shared.lock();
        let slot = &mut m.slots[self.slot];
        debug_assert_eq!(slot.generation, self.generation);
        slot.pins -= 1;
        if slot.pins == 0 {
            drop(m);
            self.shared.cv.notify_all();
        }
    }
}

/// Read-only view of one cached expert extent (gate/up then down, no padding). The slot cannot be
/// evicted or rewritten while any lease on it lives.
pub struct Lease {
    shared: Arc<Shared>,
    slot: usize,
    key: Key,
    ptr: *const u8,
    len: usize,
    split: usize,
}

// SAFETY: the bytes are immutable while leased and the arena is kept alive by `shared`.
unsafe impl Send for Lease {}
// SAFETY: as above; only shared reads happen through a lease.
unsafe impl Sync for Lease {}

impl Lease {
    pub fn key(&self) -> Key {
        self.key
    }

    /// `[gate_up, down]` bytes.
    pub fn parts(&self) -> [&[u8]; 2] {
        let (a, b) = self.split_at(self.split);
        [a, b]
    }
}

impl Deref for Lease {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        assert!(self.len != 0, "benchmark alias slots have no readable payload");
        // SAFETY: `ptr..ptr+len` is a ready slot that nobody writes while refs > 0.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut m = self.shared.lock();
        m.slots[self.slot].refs -= 1;
        if m.slots[self.slot].refs == 0 {
            drop(m);
            self.shared.cv.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Synthetic file where byte `i` is `(i * 7 + i / 4096) as u8`, plus a matching layout.
    fn fixture(name: &str, strides: &[usize], n_expert: usize, n_used: usize) -> (std::path::PathBuf, Arc<Layout>) {
        let layout = Layout::synthetic(strides, n_expert, n_used);
        let total: usize = strides.iter().map(|s| s * n_expert).sum();
        let path = std::env::temp_dir().join(format!("inkling-les-{}-{name}", std::process::id()));
        let bytes: Vec<u8> = (0..total).map(|i| (i * 7 + i / 4096) as u8).collect();
        File::create(&path).unwrap().write_all(&bytes).unwrap();
        (path, Arc::new(layout))
    }

    fn expected(layout: &Layout, k: Key) -> Vec<u8> {
        let l = layout.layer(k.layer as usize);
        let off = l.expert_offset(k.expert as usize) as usize;
        (off..off + l.payload()).map(|i| (i * 7 + i / 4096) as u8).collect()
    }

    fn cache(path: &Path, layout: &Arc<Layout>, slots: usize, ring: bool) -> Cache {
        let class_bytes = layout.classes().iter().map(|s| s * slots).collect();
        let reader = ReaderConfig { queue_depth: 2, ring, ..Default::default() };
        Cache::new(path, layout.clone(), &CacheConfig { class_bytes, reader, huge_pages: false, backing_bytes: None }).unwrap()
    }

    fn load(c: &Cache, k: Key) -> Lease {
        let t = c.demand(k).unwrap();
        c.wait_any(&[&t]).unwrap().1
    }

    fn wait_spec(c: &Cache, k: Key) -> Lease {
        let mut m = c.shared.lock();
        loop {
            let i = m.map[&k];
            match m.slots[i].st {
                St::Ready => return c.lease(&mut m, i),
                St::InFlight => m = c.shared.cv.wait(m).unwrap(),
                _ => panic!("speculative read failed"),
            }
        }
    }

    #[test]
    fn untracked_demands_charge_only_committed_routes() {
        let (path, layout) = fixture("untracked", &[8192], 4, 1);
        let cache = cache(&path, &layout, 4, false);
        let a = Key::new(0, 0);
        let b = Key::new(0, 1);
        for key in [a, b] {
            let ticket = cache.demand_untracked(key).unwrap();
            drop(cache.wait_any(&[&ticket]).unwrap());
        }
        {
            let inner = cache.shared.lock();
            assert_eq!(inner.slots[inner.map[&a]].score, 0.);
            assert_eq!(inner.slots[inner.map[&b]].score, 0.);
            assert_eq!(inner.now, 0);
        }
        cache.record_tokens([[a]]);
        {
            let inner = cache.shared.lock();
            assert_eq!(inner.slots[inner.map[&a]].score, 1.);
            assert_eq!(inner.slots[inner.map[&b]].score, 0.);
            assert_eq!(inner.now, 1);
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn broken_ring_fails_each_ticket_instead_of_hanging() {
        let (path, layout) = fixture("broken", &[8192], 8, 1);
        let c = cache(&path, &layout, 4, true);
        assert!(c.backend().ring);
        load(&c, Key::new(0, 0));
        c.reader.break_ring();
        for e in 1..4 {
            let k = Key::new(0, e);
            let first = c.demand(k).unwrap();
            let second = c.demand(k).unwrap();
            let err = c.wait_any(&[&first]).err().unwrap().to_string();
            drop(first);
            assert_eq!(c.wait_any(&[&second]).err().unwrap().to_string(), err);
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn warm_fill_takes_only_free_slots_and_demand_promotes_it() {
        let (path, layout) = fixture("warm", &[8192], 8, 1);
        let c = cache(&path, &layout, 3, true);
        let hot = load(&c, Key::new(0, 7));
        let warmed: Vec<Status> = (0..4).map(|e| c.request(Key::new(0, e), Priority::Warm).unwrap()).collect();
        assert_eq!(warmed, [Status::InFlight, Status::InFlight, Status::Rejected, Status::Rejected]);
        assert_eq!(c.stats().warm_issued, 2);
        let k = Key::new(0, 1);
        assert_eq!(&*load(&c, k), &expected(&layout, k)[..]);
        drop(hot);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn rejects_out_of_slot_and_out_of_file_layouts() {
        let (path, layout) = fixture("bounds", &[8192], 4, 1);
        let cfg = CacheConfig { class_bytes: vec![2 * 8192], reader: ReaderConfig::default(), huge_pages: false, backing_bytes: None };
        let mut invalid = (*layout).clone();
        invalid.layers[0].parts[1].len = usize::MAX;
        assert!(Cache::new(&path, Arc::new(invalid), &cfg).is_err());
        let mut invalid = (*layout).clone();
        invalid.layers[0].stride /= 2;
        assert!(Cache::new(&path, Arc::new(invalid), &cfg).is_err());
        let mut invalid = (*layout).clone();
        invalid.layers[0].n_expert += 1;
        assert!(Cache::new(&path, Arc::new(invalid), &cfg).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn file_backed_reader_survives_path_replacement() {
        let (path, layout) = fixture("replace", &[8192], 4, 1);
        let file = File::open(&path).unwrap();
        let (other, _) = fixture("replacement", &[8192], 4, 1);
        std::fs::write(&other, vec![0; 8192 * 4]).unwrap();
        std::fs::rename(other, &path).unwrap();
        for direct in [false, true] {
            let cfg = CacheConfig {
                class_bytes: vec![2 * 8192], reader: ReaderConfig { direct, ..Default::default() },
                huge_pages: false, backing_bytes: None,
            };
            let c = Cache::from_file(file.try_clone().unwrap(), layout.clone(), &cfg).unwrap();
            let key = Key::new(0, 1);
            assert_eq!(&*load(&c, key), &expected(&layout, key));
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn bytes_match_for_ring_and_workers() {
        let (path, layout) = fixture("bytes", &[8192, 16384], 4, 1);
        for ring in [true, false] {
            let c = cache(&path, &layout, 2, ring);
            for k in [Key::new(0, 3), Key::new(1, 2), Key::new(0, 0)] {
                let lease = load(&c, k);
                assert_eq!(&*lease, &expected(&layout, k)[..], "{k:?} ring={ring}");
                assert_eq!(lease.parts()[1].len(), layout.layer(k.layer as usize).parts[1].len);
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn aliased_arena_gives_each_in_flight_read_its_own_lane() {
        let (path, layout) = fixture("alias", &[8192], 16, 1);
        let reader = ReaderConfig { queue_depth: 4, ..Default::default() };
        let cfg = CacheConfig { class_bytes: vec![8192 * 12], reader, huge_pages: false, backing_bytes: Some(8192 * 4) };
        let c = Cache::new(&path, layout.clone(), &cfg).unwrap();
        assert!(!c.backend().fixed_buffers);
        for round in 0..3 {
            let keys: Vec<Key> = (0..4).map(|e| Key::new(0, (e + 4 * round) % 16)).collect();
            let tickets: Vec<_> = keys.iter().map(|&k| c.demand(k).unwrap()).collect();
            for (k, t) in keys.into_iter().zip(tickets) {
                let lease = c.wait_any(&[&t]).unwrap().1;
                assert_eq!(lease.key(), k);
                assert!(std::panic::catch_unwind(|| { let _ = &*lease; }).is_err());
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn demand_requested_entries_stay_until_collected() {
        let (path, layout) = fixture("pin", &[4096], 8, 1);
        let c = cache(&path, &layout, 2, true);
        let k = |e| Key::new(0, e);
        drop(load(&c, k(0)));
        let first = c.demand(k(0)).unwrap();
        let second = c.demand(k(1)).unwrap();
        assert!(c.demand(k(2)).is_err());
        // Borrowing by key cannot consume another caller's pin.
        drop(c.try_get(k(0)).unwrap());
        assert!(c.demand(k(2)).is_err());
        drop(first);
        drop(c.wait_any(&[&second]).unwrap());
        drop(second);
        drop(load(&c, k(2))); // collected entries are evictable again
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn single_flight_shares_one_read() {
        let (path, layout) = fixture("single", &[8192], 4, 1);
        let c = cache(&path, &layout, 2, true);
        let k = Key::new(0, 1);
        let first = c.demand(k).unwrap();
        let second = c.demand(k).unwrap();
        let (a, b) = (c.wait_any(&[&first]).unwrap().1, c.try_collect(&second).unwrap());
        assert_eq!(a.as_ptr(), b.as_ptr());
        assert!(c.try_collect(&c.demand(k).unwrap()).is_some());
        let s = c.stats();
        assert_eq!((s.bytes_read, s.misses + s.hits), (8192, 3));
        assert!(s.coalesced <= 1);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn eviction_skips_leased_and_prefers_cold_and_speculative() {
        let (path, layout) = fixture("evict", &[4096], 8, 1);
        let c = cache(&path, &layout, 3, true);
        let k = |e| Key::new(0, e);
        let held = load(&c, k(0)); // leased: never a victim
        drop(load(&c, k(1)));
        drop(load(&c, k(1))); // hot: two uses
        drop(load(&c, k(2))); // one use
        // full; next miss must evict k(2) (coldest unleased), not leased k(0) or hot k(1)
        drop(load(&c, k(3)));
        assert!(c.try_get(k(0)).is_some() && c.try_get(k(1)).is_some() && c.try_get(k(2)).is_none());
        // a speculative entry goes before any demand-used one
        let _pin = c.demand(k(3)).unwrap();
        drop(load(&c, k(1)));
        assert_eq!(c.request(k(4), Priority::Speculative).unwrap(), Status::InFlight);
        drop(wait_spec(&c, k(4)));
        drop(load(&c, k(5)));
        assert!(c.try_get(k(4)).is_none(), "unused speculative entry evicted first");
        assert_eq!(c.stats().wasted_spec_bytes, 4096);
        assert_eq!(&*held, &expected(&layout, k(0))[..]);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn all_leased_fails_demand_and_rejects_speculation() {
        let (path, layout) = fixture("leased", &[4096], 8, 1);
        let c = cache(&path, &layout, 2, true);
        let _a = load(&c, Key::new(0, 0));
        let _b = load(&c, Key::new(0, 1));
        assert_eq!(c.request(Key::new(0, 2), Priority::Speculative).unwrap(), Status::Rejected);
        assert!(c.demand(Key::new(0, 2)).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn speculation_is_bounded_by_its_quota() {
        let (path, layout) = fixture("quota", &[4096], 8, 1);
        let c = cache(&path, &layout, 6, true);
        let k = |e| Key::new(0, e);
        drop(load(&c, k(0)));
        drop(load(&c, k(1)));
        assert_eq!(c.request(k(2), Priority::Speculative).unwrap(), Status::InFlight);
        assert_eq!(c.request(k(3), Priority::Speculative).unwrap(), Status::InFlight);
        assert_eq!(c.request(k(4), Priority::Speculative).unwrap(), Status::Rejected, "quota is 2 x top-k");
        drop(wait_spec(&c, k(2)));
        drop(wait_spec(&c, k(3)));
        for e in 5..8 {
            drop(load(&c, k(e)));
        }
        // the third demand miss evicted an unused speculative entry, not a demand-used one
        assert!(c.try_get(k(0)).is_some() && c.try_get(k(1)).is_some());
        assert_eq!(c.stats().wasted_spec_bytes, 4096);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn demand_promotes_and_cancel_frees_queued_speculation() {
        let (path, layout) = fixture("promote", &[4096], 64, 16); // top-16: quota 32 speculative
        let c = cache(&path, &layout, 40, true);
        let keys: Vec<Key> = (0..32).map(|e| Key::new(0, e)).collect();
        for &k in &keys {
            c.request(k, Priority::Speculative).unwrap();
        }
        let last = *keys.last().unwrap();
        let ticket = c.demand(last).unwrap();
        let cancelled = keys[..31].iter().filter(|&&k| c.cancel(k)).count();
        let (k, _l) = c.wait_any(&[&ticket]).unwrap();
        assert_eq!(k, last);
        let s = c.stats();
        assert_eq!((s.spec_used, s.spec_cancelled), (1, cancelled as u64));
        assert!(!c.cancel(last), "demand entries are not cancellable");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn read_past_eof_fails_and_slot_is_reusable() {
        let (path, layout) = fixture("eof", &[8192], 4, 1);
        for ring in [true, false] {
            let c = cache(&path, &layout, 2, ring);
            File::options().write(true).open(&path).unwrap().set_len(8192 * 3 + 100).unwrap();
            let bad = Key::new(0, 3);
            let ticket = c.demand(bad).unwrap();
            assert!(c.wait_any(&[&ticket]).is_err(), "ring={ring}");
            assert!(c.try_get(bad).is_none());
            drop(ticket);
            let good = load(&c, Key::new(0, 2));
            assert_eq!(&*good, &expected(&layout, Key::new(0, 2))[..]);
            let mut file = File::options().write(true).open(&path).unwrap();
            file.write_all(&(0..8192 * 4).map(|i| (i * 7 + i / 4096) as u8).collect::<Vec<_>>()).unwrap();
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn real_file_reads_equal_mmap() {
        use inkling_gguf::Gguf;
        let (packed_path, source_path) = (crate::layout::tests::packed(), crate::layout::tests::source());
        let (packed_path, source_path) = (packed_path.as_str(), source_path.as_str());
        if !Path::new(packed_path).exists() || !Path::new(source_path).exists() {
            eprintln!("skip: model files absent");
            return;
        }
        // SAFETY: read-only model files nobody modifies during tests.
        let (src, packed) = unsafe { (Gguf::open(source_path).unwrap(), Gguf::open(packed_path).unwrap()) };
        let keys = [Key::new(0, 0), Key::new(3, 127), Key::new(11, 64), Key::new(19, 5), Key::new(20, 1), Key::new(23, 99)];
        let mmap_parts = |k: Key| -> [Vec<u8>; 2] {
            ["ffn_gate_up_exps", "ffn_down_exps"].map(|f| {
                let t = src.tensor(&format!("blk.{}.{f}.weight", k.layer)).unwrap();
                let n = t.info().byte_len / t.info().shape[2];
                t.bytes()[k.expert as usize * n..][..n].to_vec()
            })
        };
        for (path, g, ring) in [(packed_path, &packed, true), (packed_path, &packed, false), (source_path, &src, true)] {
            let layout = Arc::new(Layout::from_gguf(g).unwrap());
            let class_bytes = layout.classes().iter().map(|s| s * 16).collect();
            let reader = ReaderConfig { ring, ..Default::default() };
            let c = Cache::new(Path::new(path), layout.clone(), &CacheConfig { class_bytes, reader, huge_pages: true, backing_bytes: None }).unwrap();
            if layout.layers[0].is_packed() {
                assert!(c.backend().direct_align.is_some(), "O_DIRECT expected on the packed file");
            }
            let mut pending: Vec<_> = keys.iter().map(|&k| c.demand(k).unwrap()).collect();
            while !pending.is_empty() {
                let (k, lease) = c.wait_any(&pending.iter().collect::<Vec<_>>()).unwrap();
                pending.retain(|p| p.key() != k);
                let want = mmap_parts(k);
                assert!(lease.parts()[0] == want[0] && lease.parts()[1] == want[1], "{path} {k:?} ring={ring} {:?}", c.backend());
                if layout.layers[0].is_packed() {
                    let carrier = g.tensor(&format!("blk.{}.moe_exps_packed.weight", k.layer)).unwrap().bytes();
                    let l = layout.layer(k.layer as usize);
                    assert!(*lease == carrier[k.expert as usize * l.stride..][..l.payload()]);
                }
            }
            eprintln!("{path}: {:?} {:?}", c.backend(), c.stats());
        }
    }
}
