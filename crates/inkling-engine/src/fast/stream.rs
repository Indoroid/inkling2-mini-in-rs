//! Bounded, chronological access to immutable global KV extents.
use inkling_kv::{CacheType, GLOBAL_SLOTS, PAGE_ROWS, Row, SlotCache};
use inkling_les::{IoBuffer, IoFile, IoPriority, IoRequest, IoScheduler};
use std::{
    collections::{HashMap, VecDeque},
    fs::{self, OpenOptions},
    io,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

pub const EXTENT_ROWS: usize = 4 * PAGE_ROWS;
const INITIAL_RING: usize = 8 << 20;
const MAX_RING: usize = 32 << 20;
const MAX_TRANSFER: usize = 2 << 20;

#[derive(Clone, Debug)]
pub struct StreamConfig {
    pub directory: PathBuf,
    /// Per global slot, rounded down to whole extents. Zero forces disk reads.
    pub resident_rows: usize,
}

impl StreamConfig {
    pub(super) fn resident_limit(&self) -> usize {
        self.resident_rows / EXTENT_ROWS * EXTENT_ROWS
    }

    pub(super) fn staging_bytes(&self, row_bytes: usize) -> usize {
        MAX_RING + GLOBAL_SLOTS * (EXTENT_ROWS * row_bytes + 8192)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct KvIoStats {
    pub read_bytes: u64,
    pub write_bytes: u64,
    pub wait: Duration,
    pub stalls: u64,
}

pub(super) struct Extents {
    file: Arc<IoFile>,
    id: u64,
    stride: usize,
    /// Physical offsets are independent of logical positions after a branch.
    offsets: Vec<u64>,
    next_offset: u64,
    tail: Option<IoBuffer>,
    tail_rows: usize,
    resident_limit: usize,
    row_bytes: usize,
}

impl Extents {
    pub fn new(path: &Path, cfg: &StreamConfig, row_bytes: usize) -> io::Result<Self> {
        OpenOptions::new().write(true).create_new(true).open(path)?;
        let file = IoFile::open(path);
        // Both scheduler fds now own the inode. A crash cannot leave scratch files behind.
        fs::remove_file(path)?;
        let file = Arc::new(file?);
        let align = file.alignment();
        let stride = (EXTENT_ROWS * row_bytes).next_multiple_of(align);
        let tail = Some(IoBuffer::new(stride, align));
        static NEXT_FILE: AtomicU64 = AtomicU64::new(0);
        Ok(Self {
            file,
            id: NEXT_FILE.fetch_add(1, Ordering::Relaxed),
            stride,
            offsets: Vec::new(),
            next_offset: 0,
            tail,
            tail_rows: 0,
            resident_limit: cfg.resident_limit(),
            row_bytes,
        })
    }

    pub fn end(&self, resident: &SlotCache) -> usize {
        resident.next_position() + self.offsets.len() * EXTENT_ROWS + self.tail_rows
    }

    pub fn append(
        &mut self,
        resident: &mut SlotCache,
        stream: &mut Stream,
        k: CacheType,
        v: CacheType,
        key: &Row,
        value: &Row,
    ) -> io::Result<()> {
        if resident.next_position() < self.resident_limit {
            resident.push(key, value);
            return Ok(());
        }
        let (dst_k, dst_v) = self.tail_row().split_at_mut(k.row_bytes());
        k.store_cpu_fast(key, dst_k);
        v.store_cpu_fast(value, dst_v);
        self.advance(stream)
    }

    pub fn append_packed(
        &mut self,
        resident: &mut SlotCache,
        stream: &mut Stream,
        row: &[u8],
    ) -> io::Result<()> {
        if resident.next_position() < self.resident_limit {
            resident.push_packed(row);
            return Ok(());
        }
        self.tail_row().copy_from_slice(row);
        self.advance(stream)
    }

    fn tail_row(&mut self) -> &mut [u8] {
        &mut self.tail.as_mut().unwrap().bytes_mut()[self.tail_rows * self.row_bytes..]
            [..self.row_bytes]
    }

    fn advance(&mut self, stream: &mut Stream) -> io::Result<()> {
        self.tail_rows += 1;
        if self.tail_rows == EXTENT_ROWS {
            let after = self
                .next_offset
                .checked_add(self.stride as u64)
                .ok_or_else(|| io::Error::other("KV extent offset overflow"))?;
            let mut buffer = self.tail.take().unwrap();
            buffer.bytes_mut()[self.tail_rows * self.row_bytes..].fill(0);
            let result = stream
                .io
                .transfer(
                    self.file.clone(),
                    buffer,
                    self.next_offset,
                    self.stride,
                    IoPriority::WriteKv,
                )
                .and_then(IoRequest::wait);
            match result {
                Ok(buffer) => self.tail = Some(buffer),
                Err(error) => {
                    self.tail_rows = 0;
                    self.tail = Some(IoBuffer::new(self.stride, self.file.alignment()));
                    return Err(error);
                }
            }
            stream.stats.write_bytes += self.stride as u64;
            self.offsets.push(self.next_offset);
            self.next_offset = after;
            self.tail_rows = 0;
        }
        Ok(())
    }

    pub fn clear(&mut self, stream: &mut Stream) {
        stream.discard();
        stream.forget_groups(self.id);
        self.offsets.clear();
        self.tail_rows = 0;
        self.next_offset = 0;
        // Reuse offsets even if the filesystem cannot release the old allocation.
        let _ = self.file.set_len(0);
    }

    pub fn truncate(
        &mut self,
        resident: &mut SlotCache,
        end: usize,
        stream: &mut Stream,
    ) -> io::Result<()> {
        stream.discard();
        let start = resident.next_position().min(end);
        let (sealed, tail) = ((end - start) / EXTENT_ROWS, (end - start) % EXTENT_ROWS);
        if sealed < self.offsets.len() && tail > 0 {
            let buffer = IoBuffer::new(self.stride, self.file.alignment());
            let buffer = stream
                .read(self, sealed, 1, buffer, IoPriority::NextKv)?
                .wait()?;
            stream.stats.read_bytes += self.stride as u64;
            self.tail = Some(buffer);
        }
        if sealed < self.offsets.len() {
            let end_offset = self.offsets[sealed];
            self.file.set_len(end_offset)?;
            stream.forget_groups(self.id);
            self.next_offset = end_offset;
            self.offsets.truncate(sealed);
        }
        resident.truncate(start);
        self.tail_rows = tail;
        Ok(())
    }

    pub fn visit(
        &self,
        resident: &SlotCache,
        range: std::ops::Range<usize>,
        stream: &mut Stream,
        mut apply: impl FnMut(usize, &[u8]),
    ) -> io::Result<()> {
        let first = resident.next_position();
        let end = range.end;
        let sealed = end
            .saturating_sub(first)
            .div_ceil(EXTENT_ROWS)
            .min(self.offsets.len());
        let mut i = (range.start.saturating_sub(first) / EXTENT_ROWS).min(sealed);
        stream.lookahead(self, i, sealed, IoPriority::NextKv)?;
        for (start, page) in resident.spans(range.clone()) {
            apply(start, page);
        }
        while i < sealed {
            let (count, buffer) = stream.take(self, i, sealed)?;
            for j in 0..count {
                let position = first + (i + j) * EXTENT_ROWS;
                let skip = range.start.saturating_sub(position);
                let size = (end - position).min(EXTENT_ROWS) * self.row_bytes;
                let offset = j * self.stride;
                apply(
                    position + skip,
                    &buffer.bytes()[offset + skip * self.row_bytes..offset + size],
                );
            }
            stream.free.push(buffer);
            i += count;
            stream.lookahead(self, i, sealed, IoPriority::NextKv)?;
        }
        let position = first + self.offsets.len() * EXTENT_ROWS;
        let count = end.saturating_sub(position).min(self.tail_rows);
        let skip = range.start.saturating_sub(position);
        if count > skip {
            apply(
                position + skip,
                &self.tail.as_ref().unwrap().bytes()[skip * self.row_bytes..count * self.row_bytes],
            );
        }
        Ok(())
    }

    pub fn last_key(&self, key_bytes: usize) -> &[u8] {
        let row = (self.tail_rows + EXTENT_ROWS - 1) % EXTENT_ROWS;
        &self.tail.as_ref().unwrap().bytes()[row * self.row_bytes..][..key_bytes]
    }

    pub fn group_charge(&self) -> usize {
        let align = self.file.alignment();
        let bytes = PAGE_ROWS * self.row_bytes;
        (0..EXTENT_ROWS / PAGE_ROWS)
            .map(|group| ((group * bytes) % align + bytes).next_multiple_of(align))
            .max()
            .unwrap()
    }

    pub fn selected(
        &self,
        resident: &SlotCache,
        groups: &[usize],
        end: usize,
        stream: &mut Stream,
        mut apply: impl FnMut(usize, &[u8]),
    ) -> io::Result<(u64, u64)> {
        let first = resident.next_position();
        let sealed_end = first + self.offsets.len() * EXTENT_ROWS;
        let align = self.file.alignment();
        let mut hits = 0;
        let mut misses = 0;
        for wave in groups.chunks(8) {
            let mut pending = Vec::with_capacity(wave.len());
            for &group in wave {
                let position = group * PAGE_ROWS;
                if position < first || position >= sealed_end {
                    pending.push(None);
                    continue;
                }
                let index = (position - first) / EXTENT_ROWS;
                let key = GroupKey {
                    file: self.id,
                    extent: self.offsets[index],
                    group: (position - first) % EXTENT_ROWS / PAGE_ROWS,
                };
                let needed = PAGE_ROWS * self.row_bytes;
                let within = key.group * PAGE_ROWS * self.row_bytes;
                let start = within / align * align;
                let skip = within - start;
                let len = (skip + needed).next_multiple_of(align);
                let cached = stream.reuse.remove(key);
                let request = if cached.is_some() {
                    None
                } else {
                    let buffer = IoBuffer::new(len, align);
                    let request = stream.io.transfer(
                        self.file.clone(),
                        buffer,
                        key.extent + start as u64,
                        len,
                        IoPriority::NextKv,
                    )?;
                    Some(request)
                };
                pending.push(Some((key, skip, len, request, cached)));
            }
            for (&group, plan) in wave.iter().zip(pending) {
                let position = group * PAGE_ROWS;
                let stop = (position + PAGE_ROWS).min(end);
                let valid = (stop - position) * self.row_bytes;
                if let Some((key, skip, len, request, cached)) = plan {
                    if let Some(request) = request {
                        let start = Instant::now();
                        let buffer = request.wait()?;
                        stream.account_read(len, start.elapsed());
                        apply(position, &buffer.bytes()[skip..][..valid]);
                        stream.reuse.insert(key, buffer, len + align, skip);
                        misses += 1;
                    } else {
                        let entry = cached.unwrap();
                        apply(position, &entry.buffer.bytes()[entry.skip..][..valid]);
                        stream
                            .reuse
                            .insert(key, entry.buffer, entry.charge, entry.skip);
                        hits += 1;
                    }
                } else if position < first {
                    for (position, bytes) in resident.spans(position..stop) {
                        apply(position, bytes);
                    }
                } else {
                    let start = (position - sealed_end) * self.row_bytes;
                    let bytes = (stop - position) * self.row_bytes;
                    apply(
                        position,
                        &self.tail.as_ref().unwrap().bytes()[start..][..bytes],
                    );
                }
            }
        }
        Ok((hits, misses))
    }

    pub fn predict(&self, stream: &mut Stream) -> io::Result<()> {
        stream.lookahead(self, 0, self.offsets.len(), IoPriority::NextKv)
    }
}

struct Read {
    file: u64,
    offset: u64,
    first: usize,
    count: usize,
    len: usize,
    start: Instant,
    request: IoRequest,
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
struct GroupKey {
    file: u64,
    extent: u64,
    group: usize,
}

struct Recalled {
    last: u64,
    buffer: IoBuffer,
    charge: usize,
    skip: usize,
}

#[derive(Default)]
struct Reuse {
    budget: usize,
    bytes: usize,
    clock: u64,
    entries: HashMap<GroupKey, Recalled>,
}

impl Reuse {
    fn remove(&mut self, key: GroupKey) -> Option<Recalled> {
        let entry = self.entries.remove(&key)?;
        self.bytes -= entry.charge;
        Some(entry)
    }

    fn insert(&mut self, key: GroupKey, buffer: IoBuffer, charge: usize, skip: usize) {
        if charge > self.budget {
            return;
        }
        self.clock += 1;
        while self.bytes + charge > self.budget {
            let oldest = *self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last)
                .unwrap()
                .0;
            self.bytes -= self.entries.remove(&oldest).unwrap().charge;
        }
        self.bytes += charge;
        self.entries.insert(
            key,
            Recalled {
                last: self.clock,
                buffer,
                charge,
                skip,
            },
        );
    }
}

pub(super) struct Stream {
    io: IoScheduler,
    active: VecDeque<Read>,
    free: Vec<IoBuffer>,
    pub stats: KvIoStats,
    ring_bytes: usize,
    bandwidth: f64,
    consecutive_misses: usize,
    reuse: Reuse,
}

impl Stream {
    pub fn new(io: IoScheduler) -> Self {
        Self {
            io,
            active: VecDeque::new(),
            free: Vec::new(),
            stats: KvIoStats::default(),
            ring_bytes: INITIAL_RING,
            bandwidth: 0.,
            consecutive_misses: 0,
            reuse: Reuse::default(),
        }
    }

    pub fn set_reuse_budget(&mut self, budget: usize) {
        self.reuse.budget = budget;
    }

    fn account_read(&mut self, len: usize, wait: Duration) {
        self.stats.read_bytes += len as u64;
        self.stats.wait += wait;
        if wait >= Duration::from_micros(50) {
            self.stats.stalls += 1;
        }
    }

    pub fn discard(&mut self) {
        // Wait before reusing buffer slots or changing logical extent identities.
        for read in self.active.drain(..) {
            if let Ok(buffer) = read.request.wait() {
                self.stats.read_bytes += read.len as u64;
                self.free.push(buffer);
            }
        }
    }

    fn forget_groups(&mut self, file: u64) {
        let mut freed = 0;
        self.reuse.entries.retain(|key, entry| {
            if key.file == file {
                freed += entry.charge;
                false
            } else {
                true
            }
        });
        self.reuse.bytes -= freed;
    }

    fn read(
        &self,
        extents: &Extents,
        index: usize,
        count: usize,
        buffer: IoBuffer,
        priority: IoPriority,
    ) -> io::Result<IoRequest> {
        self.io.transfer(
            extents.file.clone(),
            buffer,
            extents.offsets[index],
            count * extents.stride,
            priority,
        )
    }

    fn lookahead(
        &mut self,
        extents: &Extents,
        first: usize,
        last: usize,
        priority: IoPriority,
    ) -> io::Result<()> {
        if self.active.front().is_some_and(|r| r.first != first)
            || self.active.iter().any(|r| {
                r.file != extents.id
                    || r.first + r.count > last
                    || extents.offsets.get(r.first) != Some(&r.offset)
                    || r.len != r.count * extents.stride
            })
        {
            self.discard();
        }
        let mut i = self.active.back().map_or(first, |r| r.first + r.count);
        let max_len = MAX_TRANSFER.max(extents.stride);
        let align = extents.file.alignment();
        let depth = self.ring_bytes / max_len;
        while i < last && self.active.len() < depth {
            let count = (1..(max_len / extents.stride).min(last - i))
                .take_while(|&j| {
                    extents.offsets[i + j] == extents.offsets[i] + (j * extents.stride) as u64
                })
                .count()
                + 1;
            let buffer = self
                .free
                .pop()
                .filter(|b| {
                    b.bytes().len() >= max_len
                        && (b.bytes().as_ptr() as usize).is_multiple_of(align)
                })
                .unwrap_or_else(|| IoBuffer::new(max_len, align));
            let start = Instant::now();
            let request = match self.read(extents, i, count, buffer, priority) {
                Ok(request) => request,
                Err(error) => {
                    self.discard();
                    return Err(error);
                }
            };
            self.active.push_back(Read {
                file: extents.id,
                offset: extents.offsets[i],
                first: i,
                count,
                len: count * extents.stride,
                start,
                request,
            });
            i += count;
        }
        Ok(())
    }

    fn take(
        &mut self,
        extents: &Extents,
        first: usize,
        last: usize,
    ) -> io::Result<(usize, IoBuffer)> {
        let read = self
            .active
            .pop_front()
            .ok_or_else(|| io::Error::other("missing KV extent request"))?;
        let compatible = read.file == extents.id
            && read.first == first
            && read.count <= last - first
            && extents.offsets.get(first) == Some(&read.offset)
            && read.len == read.count * extents.stride;
        let started = Instant::now();
        let result = read.request.wait();
        let buffer = match result {
            Ok(buffer) if compatible => buffer,
            other => {
                self.discard();
                return Err(other
                    .err()
                    .unwrap_or_else(|| io::Error::other("unexpected KV prefetch range")));
            }
        };
        let wait = started.elapsed();
        self.account_read(read.len, wait);
        if wait >= Duration::from_micros(50) {
            self.consecutive_misses += 1;
            let rate = read.len as f64 / read.start.elapsed().as_secs_f64();
            self.bandwidth = if self.bandwidth == 0. {
                rate
            } else {
                self.bandwidth * 0.875 + rate * 0.125
            };
            // Compare the observed transfer rate to the measured mixed-I/O device ceiling.
            if self.consecutive_misses >= 8 && self.bandwidth < 4.0e9 {
                self.ring_bytes = (self.ring_bytes * 2).min(MAX_RING);
                self.consecutive_misses = 0;
            }
        } else {
            self.consecutive_misses = 0;
        }
        Ok((read.count, buffer))
    }
}

pub(super) struct ScratchDir(PathBuf);

impl ScratchDir {
    pub fn new(parent: &Path) -> io::Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        fs::create_dir_all(parent)?;
        loop {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = parent.join(format!("kv-{}-{n}", std::process::id()));
            match fs::create_dir(&dir) {
                Ok(()) => return Ok(Self(dir)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        }
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_extents_are_chronological_across_rewind_and_branch() {
        let parent = std::env::current_dir()
            .unwrap()
            .join("../../target/kv-tests");
        let dir = ScratchDir::new(&parent).unwrap();
        let mut stream = Stream::new(IoScheduler::standalone(&dir.path(".")).unwrap());
        let mut resident = SlotCache::new(CacheType::Int4, CacheType::Q4_0, false);
        let width = resident.row_bytes();
        let cfg = StreamConfig {
            directory: parent,
            resident_rows: EXTENT_ROWS,
        };
        let mut disk = Extents::new(&dir.path("extents"), &cfg, width).unwrap();
        let row = |pos: usize, salt: usize| -> Vec<u8> {
            (0..width)
                .map(|i| (pos ^ (pos >> 8) ^ i ^ salt) as u8)
                .collect()
        };
        let total = 6 * EXTENT_ROWS + 47;
        let branch = 2 * EXTENT_ROWS + 21;
        for pos in 0..total {
            disk.append_packed(&mut resident, &mut stream, &row(pos, 0))
                .unwrap();
        }
        assert_eq!(resident.next_position(), EXTENT_ROWS);
        assert_eq!(disk.end(&resident), total);
        disk.predict(&mut stream).unwrap();
        disk.truncate(&mut resident, branch, &mut stream).unwrap();
        for pos in branch..total {
            disk.append_packed(&mut resident, &mut stream, &row(pos, 110))
                .unwrap();
        }
        assert_eq!(
            disk.file.size_bytes().unwrap(),
            (disk.offsets.len() * disk.stride) as u64
        );
        let mut next = 0;
        let limit = total - 31;
        disk.predict(&mut stream).unwrap();
        disk.visit(&resident, 0..limit, &mut stream, |start, bytes| {
            assert_eq!(next, start);
            for actual in bytes.chunks_exact(width) {
                assert_eq!(actual, row(next, if next < branch { 0 } else { 110 }));
                next += 1;
            }
        })
        .unwrap();
        let first = 4 * EXTENT_ROWS + 123;
        let mut range_pos = first;
        disk.visit(&resident, first..total, &mut stream, |start, bytes| {
            assert_eq!(range_pos, start);
            for actual in bytes.chunks_exact(width) {
                assert_eq!(actual, row(range_pos, 110));
                range_pos += 1;
            }
        })
        .unwrap();
        assert_eq!(range_pos, total);
        assert_eq!(next, limit);
        assert!(stream.stats.read_bytes > 0);
        assert!(stream.stats.write_bytes > 0);
        disk.clear(&mut stream);
        assert_eq!(disk.file.size_bytes().unwrap(), 0);
    }

    #[test]
    fn speculative_reads_use_file_and_requested_range_and_drain_on_error() {
        let parent = std::env::current_dir()
            .unwrap()
            .join("../../target/kv-tests");
        let dir = ScratchDir::new(&parent).unwrap();
        let mut stream = Stream::new(IoScheduler::standalone(&dir.path(".")).unwrap());
        let mut resident = SlotCache::new(CacheType::Int4, CacheType::Int4, false);
        let width = resident.row_bytes();
        let cfg = StreamConfig {
            directory: parent,
            resident_rows: 0,
        };
        let mut a = Extents::new(&dir.path("a"), &cfg, width).unwrap();
        let mut b = Extents::new(&dir.path("b"), &cfg, width).unwrap();
        for _ in 0..10 * EXTENT_ROWS {
            a.append_packed(&mut resident, &mut stream, &vec![1; width])
                .unwrap();
            b.append_packed(&mut resident, &mut stream, &vec![2; width])
                .unwrap();
        }
        a.predict(&mut stream).unwrap();
        b.visit(&resident, 0..EXTENT_ROWS, &mut stream, |_, rows| {
            assert_eq!(rows.len(), EXTENT_ROWS * width);
            assert!(rows.iter().all(|&x| x == 2));
        })
        .unwrap();
        a.file.set_len(0).unwrap();
        a.predict(&mut stream).unwrap();
        assert!(stream.active.len() > 1);
        assert!(
            a.visit(
                &resident,
                0..10 * EXTENT_ROWS,
                &mut stream,
                |_, _| unreachable!()
            )
            .is_err()
        );
        assert!(stream.active.is_empty());
    }
}
