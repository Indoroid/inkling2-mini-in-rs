//! One I/O owner thread driving io_uring over an O_DIRECT fd, or buffered pread workers when the
//! ring or direct I/O is unavailable. Demand jobs always run before speculative ones.
use io_uring::{IoUring, opcode, types::{CancelBuilder, Fd, Timespec}};
use std::{
    collections::{HashMap, VecDeque},
    fs::{File, OpenOptions},
    io::{self, Write},
    os::{fd::{AsRawFd, FromRawFd, RawFd}, unix::fs::{FileExt, OpenOptionsExt}},
    path::Path,
    sync::{Arc, Condvar, Mutex, mpsc},
    thread::JoinHandle,
};

#[derive(Clone, Debug)]
pub struct ReaderConfig {
    /// Expert reads in flight at once.
    pub queue_depth: usize,
    /// Try O_DIRECT for aligned segments.
    pub direct: bool,
    /// Try io_uring; otherwise `queue_depth` pread worker threads.
    pub ring: bool,
    /// Register slot arenas as fixed buffers when they fit RLIMIT_MEMLOCK.
    pub fixed_buffers: bool,
}

impl Default for ReaderConfig {
    fn default() -> Self {
        Self { queue_depth: 8, direct: true, ring: true, fixed_buffers: true }
    }
}

/// What the reader actually got after probing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Backend {
    pub ring: bool,
    /// Direct-I/O alignment, `None` when every read goes through the page cache.
    pub direct_align: Option<usize>,
    pub fixed_buffers: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Seg {
    pub off: u64,
    pub len: usize,
    /// Destination address inside a slot arena.
    pub dst: usize,
}

pub(crate) struct Job {
    pub tag: u64,
    pub segs: Vec<Seg>,
    transfer: Option<Transfer>,
}

impl Job {
    pub fn expert(tag: u64, segs: Vec<Seg>) -> Self {
        Self { tag, segs, transfer: None }
    }
}

#[derive(Clone, Copy)]
pub enum IoPriority {
    NextKv,
    LaterKv,
    WriteKv,
}

/// File used by the shared scheduler for transient KV extents.
pub struct IoFile(Files);

impl IoFile {
    pub fn open(path: &Path) -> io::Result<Self> {
        let buffered = OpenOptions::new().read(true).write(true).open(path)?;
        Ok(Self(Files::new(buffered, true, true)))
    }

    pub fn set_len(&self, len: u64) -> io::Result<()> {
        self.0.buffered.set_len(len)
    }

    pub fn size_bytes(&self) -> io::Result<u64> {
        Ok(self.0.buffered.metadata()?.len())
    }

    pub fn alignment(&self) -> usize {
        self.0.direct.as_ref().map_or(4096, |(_, align)| *align)
    }
}

/// An owned, aligned buffer which cannot be accessed while a transfer is pending.
pub struct IoBuffer {
    storage: Vec<u8>,
    start: usize,
    capacity: usize,
}

impl IoBuffer {
    pub fn new(capacity: usize, align: usize) -> Self {
        assert!(align.is_power_of_two());
        let storage = vec![0; capacity.checked_add(align - 1).expect("buffer size overflow")];
        let start = storage.as_ptr().align_offset(align);
        Self { storage, start, capacity }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.storage[self.start..][..self.capacity]
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.storage[self.start..][..self.capacity]
    }
}

pub struct IoRequest(mpsc::Receiver<io::Result<IoBuffer>>);

impl IoRequest {
    pub fn wait(self) -> io::Result<IoBuffer> {
        self.0.recv().map_err(|_| io::Error::other("I/O scheduler stopped"))?
    }
}

struct Transfer {
    file: Arc<IoFile>,
    buffer: IoBuffer,
    write: bool,
    reply: mpsc::Sender<io::Result<IoBuffer>>,
}

fn finish(tag: u64, transfer: Option<Transfer>, result: io::Result<()>, done: &Done) {
    if let Some(transfer) = transfer {
        let _ = transfer.reply.send(result.map(|()| transfer.buffer));
    } else {
        done(tag, result);
    }
}

/// Schedules KV transfers on the same queue and submission ring as the experts,
/// or on a standalone instance of that scheduler when expert streaming is off.
#[derive(Clone)]
pub struct IoScheduler(Arc<Reader>);

impl IoScheduler {
    pub(crate) fn shared(reader: &Arc<Reader>) -> Self {
        Self(Arc::clone(reader))
    }

    pub fn standalone(path: &Path) -> io::Result<Self> {
        Ok(Self(Arc::new(Reader::new(
            File::open(path)?, &ReaderConfig::default(), &[], Arc::new(|_, _| {}),
        )?)))
    }

    pub fn transfer(
        &self,
        file: Arc<IoFile>,
        mut buffer: IoBuffer,
        off: u64,
        len: usize,
        priority: IoPriority,
    ) -> io::Result<IoRequest> {
        assert!(len > 0 && len <= buffer.capacity && len <= i32::MAX as usize);
        assert!(off.checked_add(len as u64).is_some());
        let (reply, request) = mpsc::channel();
        let seg = Seg { off, len, dst: buffer.bytes_mut().as_mut_ptr() as usize };
        let job = Job {
            tag: 0,
            segs: vec![seg],
            transfer: Some(Transfer { file, buffer, write: matches!(priority, IoPriority::WriteKv), reply }),
        };
        self.0.enqueue(job, match priority {
            IoPriority::NextKv => QueueClass::NextKv,
            IoPriority::LaterKv => QueueClass::LaterKv,
            IoPriority::WriteKv => QueueClass::WriteKv,
        }).map_err(io::Error::other)?;
        Ok(IoRequest(request))
    }
}

enum QueueClass {
    Demand,
    NextKv,
    Spec,
    LaterKv,
    WriteKv,
}

pub(crate) type Done = Arc<dyn Fn(u64, io::Result<()>) + Send + Sync>;

#[derive(Default)]
struct Queues {
    demand: VecDeque<Job>,
    next_kv: VecDeque<Job>,
    spec: VecDeque<Job>,
    later_kv: VecDeque<Job>,
    write_kv: VecDeque<Job>,
    shutdown: bool,
    /// Set when the ring failed for good; new jobs are refused with this message.
    broken: Option<String>,
    #[cfg(test)]
    break_ring: bool,
}

impl Queues {
    fn pop(&mut self) -> Option<Job> {
        if self.shutdown {
            return None;
        }
        self.demand.pop_front()
            .or_else(|| self.next_kv.pop_front())
            .or_else(|| self.spec.pop_front())
            .or_else(|| self.later_kv.pop_front())
            .or_else(|| self.write_kv.pop_front())
    }

    fn take_spec(&mut self, tag: u64) -> Option<Job> {
        let i = self.spec.iter().position(|j| j.tag == tag)?;
        self.spec.remove(i)
    }
}

struct Queue {
    q: Mutex<Queues>,
    cv: Condvar,
    /// eventfd the ring thread keeps a read armed on, so new jobs wake io_uring_enter.
    wake: Option<File>,
}

struct Files {
    buffered: File,
    direct: Option<(File, usize)>,
}

impl Files {
    fn new(buffered: File, want_direct: bool, write: bool) -> Self {
        let fd_path = format!("/proc/self/fd/{}", buffered.as_raw_fd());
        let direct = if want_direct { open_direct(Path::new(&fd_path), write) } else { None };
        Self { buffered, direct }
    }

    fn fits_direct(&self, off: u64, len: usize, dst: usize) -> bool {
        self.direct.as_ref().is_some_and(|&(_, a)| off.is_multiple_of(a as u64) && len.is_multiple_of(a) && dst.is_multiple_of(a))
    }

    fn fd(&self, direct: bool) -> RawFd {
        match (&self.direct, direct) {
            (Some((f, _)), true) => f.as_raw_fd(),
            _ => self.buffered.as_raw_fd(),
        }
    }

    /// Blocking positional read of one segment, retrying short and interrupted reads.
    fn transfer(&self, s: &Seg, write: bool) -> io::Result<()> {
        // SAFETY: `dst..dst+len` lies in a slot that is in flight for this job only.
        let buf = unsafe { std::slice::from_raw_parts_mut(s.dst as *mut u8, s.len) };
        let mut done = 0;
        while done < s.len {
            let off = s.off + done as u64;
            let f = match &self.direct {
                Some((f, _)) if self.fits_direct(off, s.len - done, s.dst + done) => f,
                _ => &self.buffered,
            };
            let result = if write {
                f.write_at(&buf[done..], off)
            } else {
                f.read_at(&mut buf[done..], off)
            };
            match result {
                Ok(0) => return Err(if write { io::ErrorKind::WriteZero } else { io::ErrorKind::UnexpectedEof }.into()),
                Ok(n) => done += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

/// O_DIRECT fd plus its alignment, or `None` when the filesystem refuses direct reads.
fn open_direct(path: &Path, write: bool) -> Option<(File, usize)> {
    let f = OpenOptions::new().read(true).write(write).custom_flags(libc::O_DIRECT).open(path).ok()?;
    // SAFETY: an all-zero statx is a valid out-parameter.
    let mut st: libc::statx = unsafe { std::mem::zeroed() };
    // SAFETY: valid fd, empty path with AT_EMPTY_PATH, and a writable statx buffer.
    let r = unsafe { libc::statx(f.as_raw_fd(), c"".as_ptr(), libc::AT_EMPTY_PATH, libc::STATX_DIOALIGN, &mut st) };
    let align = if r == 0 && st.stx_mask & libc::STATX_DIOALIGN != 0 {
        if st.stx_dio_offset_align == 0 {
            return None;
        }
        st.stx_dio_offset_align.max(st.stx_dio_mem_align) as usize
    } else {
        4096 // filesystem does not report; the probe read below decides
    };
    let align = align.max(4096);
    let mut probe = vec![0u8; 2 * align];
    let start = probe.as_ptr().align_offset(align);
    f.read_at(&mut probe[start..start + align], 0).ok()?;
    Some((f, align))
}

pub(crate) struct Reader {
    queue: Arc<Queue>,
    threads: Vec<JoinHandle<()>>,
    pub backend: Backend,
}

impl Reader {
    /// `buffers` are the slot arenas `(addr, len)`; they must outlive the reader.
    pub fn new(file: File, cfg: &ReaderConfig, buffers: &[(usize, usize)], done: Done) -> io::Result<Self> {
        let qd = cfg.queue_depth.max(1);
        if qd > 4096 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "queue depth exceeds 4096"));
        }
        let files = Files::new(file, cfg.direct, false);
        let direct_align = files.direct.as_ref().map(|d| d.1);
        let ring = if cfg.ring { IoUring::new((qd * 4 + 1).next_power_of_two() as u32).ok() } else { None };
        let Some(ring) = ring else {
            let queue = Arc::new(Queue { q: Mutex::default(), cv: Condvar::new(), wake: None });
            let files = Arc::new(files);
            let mut reader = Self {
                queue,
                threads: Vec::with_capacity(qd),
                backend: Backend { ring: false, direct_align, fixed_buffers: false },
            };
            for _ in 0..qd {
                let (q, f, d) = (reader.queue.clone(), files.clone(), done.clone());
                reader.threads.push(std::thread::Builder::new().spawn(move || worker(&q, &f, &d))?);
            }
            return Ok(reader);
        };
        let fixed = if cfg.fixed_buffers { register(&ring, buffers) } else { Vec::new() };
        // SAFETY: eventfd returns a fresh fd we own, or -1 which we check.
        let efd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC) };
        if efd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `efd` is a valid, owned, otherwise unused fd.
        let wake = unsafe { File::from_raw_fd(efd) };
        let queue = Arc::new(Queue { q: Mutex::default(), cv: Condvar::new(), wake: Some(wake) });
        let backend = Backend { ring: true, direct_align, fixed_buffers: !fixed.is_empty() };
        let q = queue.clone();
        let thread = std::thread::Builder::new()
            .name("les-io".into())
            .spawn(move || RingLoop { ring, files, fixed, jobs: HashMap::new(), next: 0, qd, wake_buf: Box::new(0) }.run(&q, &done))?;
        Ok(Self { queue, threads: vec![thread], backend })
    }

    /// Queues `job`, or returns the failure message when the reader is broken.
    pub fn submit(&self, job: Job, demand: bool) -> Result<(), String> {
        self.enqueue(job, if demand { QueueClass::Demand } else { QueueClass::Spec })
    }

    fn enqueue(&self, job: Job, class: QueueClass) -> Result<(), String> {
        let mut q = self.queue.q.lock().unwrap();
        if let Some(e) = &q.broken {
            return Err(e.clone());
        }
        match class {
            QueueClass::Demand => &mut q.demand,
            QueueClass::NextKv => &mut q.next_kv,
            QueueClass::Spec => &mut q.spec,
            QueueClass::LaterKv => &mut q.later_kv,
            QueueClass::WriteKv => &mut q.write_kv,
        }.push_back(job);
        drop(q);
        self.wake();
        Ok(())
    }

    /// Makes the ring thread fail as if `io_uring_enter` had returned a fatal error.
    #[cfg(test)]
    pub fn break_ring(&self) {
        self.queue.q.lock().unwrap().break_ring = true;
        self.wake();
    }

    /// Drops a speculative job that has not been submitted yet.
    pub fn cancel(&self, tag: u64) -> bool {
        self.queue.q.lock().unwrap().take_spec(tag).is_some()
    }

    /// Moves a queued speculative job to the demand queue.
    pub fn promote(&self, tag: u64) -> bool {
        let mut q = self.queue.q.lock().unwrap();
        let Some(job) = q.take_spec(tag) else { return false };
        q.demand.push_back(job);
        true
    }

    fn wake(&self) {
        self.queue.cv.notify_one();
        if let Some(mut f) = self.queue.wake.as_ref() {
            let _ = f.write_all(&1u64.to_ne_bytes());
        }
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        self.queue.q.lock().unwrap().shutdown = true;
        self.queue.cv.notify_all();
        self.wake();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// Registers the arenas as fixed buffers in <=1 GiB slices if they fit RLIMIT_MEMLOCK.
fn register(ring: &IoUring, buffers: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut rl = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    // SAFETY: valid out-pointer.
    unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut rl) };
    let total: usize = buffers.iter().map(|b| b.1).sum();
    // headroom for the ring itself and other pinned pages of this user
    if total as u64 + (64 << 20) > rl.rlim_cur {
        return Vec::new();
    }
    let chunks: Vec<(usize, usize)> = buffers
        .iter()
        .flat_map(|&(addr, len)| (0..len).step_by(1 << 30).map(move |o| (addr + o, (len - o).min(1 << 30))))
        .collect();
    let iov: Vec<libc::iovec> = chunks.iter().map(|&(a, l)| libc::iovec { iov_base: a as *mut _, iov_len: l }).collect();
    // SAFETY: the arenas stay mapped until the reader thread (and its ring) is gone.
    match unsafe { ring.submitter().register_buffers(&iov) } {
        Ok(()) => chunks,
        Err(_) => Vec::new(),
    }
}

fn worker(queue: &Queue, files: &Files, done: &Done) {
    loop {
        let job = {
            let mut q = queue.q.lock().unwrap();
            loop {
                if let Some(j) = q.pop() {
                    break j;
                }
                if q.shutdown {
                    return;
                }
                q = queue.cv.wait(q).unwrap();
            }
        };
        let (files, write) = job.transfer.as_ref()
            .map_or((files, false), |t| (&t.file.0, t.write));
        let r = job.segs.iter().try_for_each(|s| files.transfer(s, write));
        finish(job.tag, job.transfer, r, done);
    }
}

const WAKE: u64 = u64::MAX;

struct Progress {
    seg: Seg,
    done: usize,
    direct: bool,
}

struct Pending {
    tag: u64,
    transfer: Option<Transfer>,
    segs: Vec<Progress>,
    left: usize,
    err: Option<io::Error>,
}

struct RingLoop {
    ring: IoUring,
    files: Files,
    fixed: Vec<(usize, usize)>,
    jobs: HashMap<u64, Pending>,
    next: u64,
    qd: usize,
    wake_buf: Box<u64>,
}

impl RingLoop {
    fn run(mut self, queue: &Queue, done: &Done) {
        let wake_fd = queue.wake.as_ref().unwrap().as_raw_fd();
        let mut armed = false;
        loop {
            if !armed {
                let e = opcode::Read::new(Fd(wake_fd), (&raw mut *self.wake_buf).cast(), 8).build().user_data(WAKE);
                // SAFETY: `wake_buf` is boxed and dropped after the ring (field order).
                unsafe { self.ring.submission().push(&e) }.expect("ring sized for qd jobs");
                armed = true;
            }
            let (shutdown, injected) = {
                let mut q = queue.q.lock().unwrap();
                while self.jobs.len() < self.qd {
                    let Some(job) = q.pop() else { break };
                    self.start(job);
                }
                #[cfg(test)]
                let injected = q.break_ring;
                #[cfg(not(test))]
                let injected = false;
                (q.shutdown, injected)
            };
            if shutdown && self.jobs.is_empty() {
                if !self.cancel_submitted() {
                    // Closing the ring alone does not prove that the eventfd read has stopped.
                    std::mem::forget(self.wake_buf);
                }
                return;
            }
            let r = if injected { Err(io::Error::from_raw_os_error(libc::EBADF)) } else { self.ring.submit_and_wait(1).map(drop) };
            match r {
                Ok(()) => {}
                Err(e) if matches!(e.raw_os_error(), Some(libc::EINTR | libc::EBUSY)) => {}
                // A broken ring cannot complete anything: fail every job and refuse new ones, so
                // waiters see an error instead of hanging (audit A2-3).
                Err(e) => return self.fail_all(queue, done, &format!("io_uring_enter: {e}")),
            }
            let cqes: Vec<(u64, i32)> = self.ring.completion().map(|c| (c.user_data(), c.result())).collect();
            for (ud, res) in cqes {
                if ud == WAKE {
                    armed = false;
                    continue;
                }
                let (id, si) = (ud >> 2, (ud & 3) as usize);
                if self.complete(id, si, res) {
                    self.push(id, si);
                } else if self.jobs[&id].left == 0 {
                    let p = self.jobs.remove(&id).unwrap();
                    finish(p.tag, p.transfer, p.err.map_or(Ok(()), Err), done);
                }
            }
        }
    }

    fn cancel_submitted(&self) -> bool {
        match self.ring.submitter().register_sync_cancel(
            Some(Timespec::new().sec(1)),
            CancelBuilder::any().all(),
        ) {
            Ok(()) => true,
            Err(error) => error.kind() == io::ErrorKind::NotFound,
        }
    }

    fn fail_all(self, queue: &Queue, done: &Done, msg: &str) {
        let queued: Vec<Job> = {
            let mut q = queue.q.lock().unwrap();
            q.broken = Some(msg.to_string());
            let q = &mut *q;
            q.demand.drain(..).chain(q.next_kv.drain(..)).chain(q.spec.drain(..))
                .chain(q.later_kv.drain(..)).chain(q.write_kv.drain(..)).collect()
        };
        let cancelled = self.cancel_submitted();
        drop(self.ring);
        if !cancelled {
            // If the kernel cannot confirm cancellation, retain memory that might still
            // be a target. This terminal error path never reuses any of these addresses.
            std::mem::forget(self.wake_buf);
            if self.jobs.values().any(|p| p.transfer.is_none()) {
                // The completion closure owns the expert arenas.
                std::mem::forget(Arc::clone(done));
            }
        }
        for p in self.jobs.into_values() {
            if !cancelled && let Some(transfer) = p.transfer {
                let _ = transfer.reply.send(Err(io::Error::other(msg.to_string())));
                std::mem::forget(transfer.buffer);
            } else {
                finish(p.tag, p.transfer, Err(io::Error::other(msg.to_string())), done);
            }
        }
        for j in queued {
            finish(j.tag, j.transfer, Err(io::Error::other(msg.to_string())), done);
        }
    }

    fn start(&mut self, job: Job) {
        let id = self.next;
        self.next += 1;
        assert!(job.segs.len() <= 4, "at most 4 segments per job");
        let files = job.transfer.as_ref().map_or(&self.files, |t| &t.file.0);
        let segs = job.segs.iter().map(|&seg| Progress { seg, done: 0, direct: files.fits_direct(seg.off, seg.len, seg.dst) }).collect();
        self.jobs.insert(id, Pending { tag: job.tag, transfer: job.transfer, segs, left: job.segs.len(), err: None });
        for si in 0..job.segs.len() {
            self.push(id, si);
        }
    }

    fn push(&mut self, id: u64, si: usize) {
        let job = &self.jobs[&id];
        let p = &job.segs[si];
        let (buf, len, off) = (p.seg.dst + p.done, p.seg.len - p.done, p.seg.off + p.done as u64);
        let (files, write) = job.transfer.as_ref().map_or((&self.files, false), |t| (&t.file.0, t.write));
        let fd = Fd(files.fd(p.direct));
        let e = if write {
            opcode::Write::new(fd, buf as *const u8, len as u32).offset(off).build()
        } else {
            match self.fixed.iter().position(|&(a, l)| a <= buf && buf + len <= a + l) {
                Some(i) => opcode::ReadFixed::new(fd, buf as *mut u8, len as u32, i as u16).offset(off).build(),
                None => opcode::Read::new(fd, buf as *mut u8, len as u32).offset(off).build(),
            }
        };
        // SAFETY: the buffer is an in-flight slot that stays mapped and untouched until this CQE.
        unsafe { self.ring.submission().push(&e.user_data(id << 2 | si as u64)) }.expect("ring sized for qd jobs");
    }

    /// Applies one CQE; returns true when the segment must be resubmitted.
    fn complete(&mut self, id: u64, si: usize, res: i32) -> bool {
        let p = self.jobs.get_mut(&id).unwrap();
        let (files, write) = p.transfer.as_ref().map_or((&self.files, false), |t| (&t.file.0, t.write));
        let align = files.direct.as_ref().map_or(1, |d| d.1);
        let s = &mut p.segs[si];
        let fail = match res {
            r if r == -libc::EINTR || r == -libc::EAGAIN => return true,
            r if r < 0 => io::Error::from_raw_os_error(-r),
            0 => if write { io::ErrorKind::WriteZero } else { io::ErrorKind::UnexpectedEof }.into(),
            r if s.done + r as usize > s.seg.len => io::Error::other("CQE longer than the request"),
            r => {
                s.done += r as usize;
                if s.done < s.seg.len {
                    // short read: an unaligned remainder must leave the O_DIRECT fd
                    s.direct &= s.done.is_multiple_of(align);
                    return true;
                }
                p.left -= 1;
                return false;
            }
        };
        p.left -= 1;
        p.err.get_or_insert(fail);
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(tag: u64) -> Job {
        Job::expert(tag, Vec::new())
    }

    #[test]
    fn kv_priorities_share_the_expert_queue() {
        let mut q = Queues::default();
        q.spec.push_back(job(3));
        q.write_kv.push_back(job(5));
        q.next_kv.push_back(job(2));
        q.demand.push_back(job(1));
        q.later_kv.push_back(job(4));
        assert_eq!((0..5).map(|_| q.pop().unwrap().tag).collect::<Vec<_>>(), [1, 2, 3, 4, 5]);
    }

    #[test]
    fn owned_buffers_report_short_reads_and_keep_other_requests_independent() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/kv-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("reader-kv-test-{}", std::process::id()));
        OpenOptions::new().write(true).create_new(true).open(&path).unwrap();
        let file = Arc::new(IoFile::open(&path).unwrap());
        let io = IoScheduler::standalone(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let align = file.alignment();
        let mut source = IoBuffer::new(align, align);
        source.bytes_mut().fill(17);
        io.transfer(file.clone(), source, 0, align, IoPriority::WriteKv).unwrap().wait().unwrap();
        let short = io.transfer(file.clone(), IoBuffer::new(2 * align, align), 0, 2 * align, IoPriority::NextKv).unwrap();
        let valid = io.transfer(file, IoBuffer::new(align, align), 0, align, IoPriority::NextKv).unwrap();
        assert!(valid.wait().unwrap().bytes().iter().all(|&b| b == 17));
        assert_eq!(short.wait().err().unwrap().kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn demand_jumps_speculative_and_spec_can_be_cancelled_or_promoted() {
        let mut q = Queues::default();
        q.spec.extend([job(1), job(2), job(3)]);
        q.demand.push_back(job(10));
        assert_eq!(q.pop().unwrap().tag, 10);
        assert!(q.take_spec(2).is_some());
        assert!(q.take_spec(2).is_none());
        let promoted = q.take_spec(3).unwrap();
        q.demand.push_back(promoted);
        assert_eq!(q.pop().unwrap().tag, 3);
        assert_eq!(q.pop().unwrap().tag, 1);
        assert!(q.pop().is_none());
        q.demand.push_back(job(4));
        q.shutdown = true;
        assert!(q.pop().is_none());
    }
}
