use anyhow::{Context, Result, ensure};
use std::{
    collections::HashSet,
    io, ptr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
};

#[repr(align(64))]
struct Padded<T>(T);

struct Shared<S> {
    job: AtomicPtr<Job<S>>,
    generation: Padded<AtomicU32>,
    left: Padded<AtomicU32>,
    stop: AtomicBool,
}

struct Job<S> {
    data: *const (),
    run: unsafe fn(*const (), usize, usize, &mut S),
}

pub(crate) struct Pool<S> {
    shared: Arc<Shared<S>>,
    workers: Vec<JoinHandle<()>>,
    cpus: Vec<usize>,
    submit: Mutex<()>,
}

impl<S: Send + 'static> Pool<S> {
    pub fn new(count: usize, scratch: fn() -> S) -> Result<Self> {
        let cpus = cpus()?;
        ensure!(
            count > 0 && count <= cpus.len(),
            "thread count must be in 1..={}",
            cpus.len()
        );
        let mut pool = Self {
            shared: Arc::new(Shared {
                job: AtomicPtr::new(ptr::null_mut()),
                generation: Padded(AtomicU32::new(0)),
                left: Padded(AtomicU32::new(0)),
                stop: AtomicBool::new(false),
            }),
            workers: Vec::with_capacity(count),
            cpus: cpus[..count].to_vec(),
            submit: Mutex::new(()),
        };
        for (rank, &cpu) in pool.cpus.iter().enumerate() {
            let shared = Arc::clone(&pool.shared);
            let (ready, startup) = mpsc::sync_channel(0);
            let handle = thread::Builder::new()
                .name(format!("inkling-{rank}"))
                .spawn(move || match pin(cpu) {
                    Ok(()) => {
                        let mut scratch = Padded(scratch());
                        if ready.send(Ok(())).is_ok() {
                            work(&shared, rank, count, &mut scratch.0);
                        }
                    }
                    Err(error) => {
                        let _ = ready.send(Err(error));
                    }
                })?;
            pool.workers.push(handle);
            startup.recv()??;
        }
        Ok(pool)
    }

    pub fn cpus(&self) -> &[usize] {
        &self.cpus
    }

    pub fn run<F: Fn(usize, usize, &mut S) + Sync>(&self, f: F) {
        unsafe fn call<S, F: Fn(usize, usize, &mut S) + Sync>(
            data: *const (),
            worker: usize,
            count: usize,
            scratch: &mut S,
        ) {
            // SAFETY: run uses a stack-scoped, Sync closure of this type.
            unsafe { (&*data.cast::<F>())(worker, count, scratch) }
        }

        let _submitter = self.submit.lock().unwrap();
        let mut job = Job {
            data: (&raw const f).cast(),
            run: call::<S, F>,
        };
        self.shared
            .left
            .0
            .store(self.workers.len() as u32, Ordering::Relaxed);
        self.shared.job.store(&mut job, Ordering::Relaxed);
        self.shared.generation.0.fetch_add(1, Ordering::Release);
        wake(&self.shared.generation.0, i32::MAX);
        wait(&self.shared.left.0, |left| left != 0);
        self.shared.job.store(ptr::null_mut(), Ordering::Relaxed);
    }
}

impl<S> Drop for Pool<S> {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.generation.0.fetch_add(1, Ordering::Release);
        wake(&self.shared.generation.0, i32::MAX);
        for worker in self.workers.drain(..) {
            worker.join().expect("inference worker panicked");
        }
    }
}

// Let consecutive short jobs pass the barrier without round-tripping through
// the scheduler. The futex still parks workers between visits with longer gaps.
const SPIN_RETRIES: usize = 512;

fn wait(word: &AtomicU32, pending: impl Fn(u32) -> bool) -> u32 {
    loop {
        for _ in 0..SPIN_RETRIES {
            let value = word.load(Ordering::Acquire);
            if !pending(value) {
                return value;
            }
            std::hint::spin_loop();
        }
        let value = word.load(Ordering::Acquire);
        if !pending(value) {
            return value;
        }
        // SAFETY: a futex operates on a naturally aligned 32-bit atomic.
        // If the value changes before entry, WAIT returns without sleeping.
        unsafe {
            libc::syscall(
                libc::SYS_futex,
                word.as_ptr(),
                libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG,
                value,
                ptr::null::<libc::timespec>(),
            );
        }
    }
}

fn wake(word: &AtomicU32, count: i32) {
    // SAFETY: the shared atomic outlives workers in this wait queue.
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word.as_ptr(),
            libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG,
            count,
        );
    }
}

fn work<S>(shared: &Shared<S>, rank: usize, count: usize, scratch: &mut S) {
    let mut last = 0;
    loop {
        last = wait(&shared.generation.0, |generation| generation == last);
        if shared.stop.load(Ordering::Acquire) {
            return;
        }
        // SAFETY: generation publishes the job, and the submitter keeps it
        // alive until every worker has called the closure and dropped its borrow.
        unsafe {
            let job = &*shared.job.load(Ordering::Relaxed);
            // The release profile aborts on panic. In unwind builds abort here
            // as well so a panicking worker cannot strand the submitting thread.
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                (job.run)(job.data, rank, count, scratch);
            }))
            .is_err()
            {
                std::process::abort();
            }
        }
        if shared.left.0.fetch_sub(1, Ordering::AcqRel) == 1 {
            wake(&shared.left.0, 1);
        }
    }
}

fn cpus() -> Result<Vec<usize>> {
    // SAFETY: Linux initializes this cpu_set_t on a successful call.
    let mut allowed = unsafe { std::mem::zeroed::<libc::cpu_set_t>() };
    if unsafe { libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut allowed) } != 0 {
        return Err(io::Error::last_os_error()).context("read CPU affinity");
    }
    let mut cores = Vec::new();
    let mut siblings = Vec::new();
    let mut seen = HashSet::new();
    for cpu in 0..libc::CPU_SETSIZE as usize {
        // SAFETY: cpu is within the bitset.
        if !unsafe { libc::CPU_ISSET(cpu, &allowed) } {
            continue;
        }
        let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
        let group = std::fs::read_to_string(&path).with_context(|| format!("read {path}"))?;
        if seen.insert(group) {
            cores.push(cpu);
        } else {
            siblings.push(cpu);
        }
    }
    cores.extend(siblings);
    Ok(cores)
}

fn pin(cpu: usize) -> Result<()> {
    // SAFETY: cpu came from the process's valid affinity bitset.
    let mut set = unsafe { std::mem::zeroed::<libc::cpu_set_t>() };
    unsafe { libc::CPU_SET(cpu, &mut set) };
    if unsafe { libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error()).with_context(|| format!("pin worker to CPU {cpu}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        hint::black_box,
        time::{Duration, Instant},
    };

    #[test]
    #[ignore = "run on the target host with eight physical cores"]
    fn microbench_pool() -> Result<()> {
        let pool = Pool::new(8, || [0x7f2cab_u64; 16384])?;
        for (words, idle_us) in [(0, 0), (256, 0), (4096, 0), (16384, 0), (256, 50)] {
            let work = |_: usize, _: usize, scratch: &mut [u64; 16384]| {
                let mut sum = 1_u64;
                for &x in &scratch[..words] {
                    sum = sum.wrapping_mul(0xf1553).wrapping_add(x);
                }
                scratch[0] = black_box(sum);
            };
            let mut samples = [0.; 7];
            for _ in 0..100 {
                pool.run(work);
            }
            for sample in &mut samples {
                let start = Instant::now();
                for i in 0..4000 {
                    if idle_us > 0 && i % 16 == 0 {
                        thread::sleep(Duration::from_micros(idle_us));
                    }
                    pool.run(work);
                }
                *sample = start.elapsed().as_secs_f64() * 1e6 / 4000.;
            }
            samples.sort_by(f64::total_cmp);
            println!(
                "pool {words} words {idle_us} us idle {:.2} us/job",
                samples[3]
            );
        }
        Ok(())
    }
}
