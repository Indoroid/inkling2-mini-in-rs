//! Parent-chained global KV blocks and hybrid engine checkpoints.
use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeSet, HashMap, VecDeque},
    fmt,
    fs::{self, File, OpenOptions},
    io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    os::{
        fd::AsRawFd,
        unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt},
    },
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, SystemTime},
};

pub const BLOCK_ROWS: usize = 256;
pub const CHECKPOINT_ROWS: usize = 4096;
const GLOBAL_SLOTS: usize = 8;
const BLOCK_MAGIC: [u8; 8] = *b"INKBLK01";
const CHECK_MAGIC: [u8; 8] = *b"INKCHK01";
const MAX_HYBRID: u64 = 384 << 20;
const CHECKSUM_INIT: u64 = 0xcbf2_9ce4_8422_2325;

#[derive(Clone, Copy, Debug)]
pub enum PrefixPart {
    Extent {
        slot: usize,
        first: usize,
        rows: usize,
    },
    Hybrid {
        position: usize,
    },
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Key {
    id: u128,
    checkpoint: bool,
}

impl Key {
    fn name(self) -> String {
        let ext = if self.checkpoint {
            "checkpoint"
        } else {
            "block"
        };
        format!("{:032x}.{ext}", self.id)
    }

    fn parse(name: &str) -> Option<Self> {
        let (hex, suffix) = name.split_once('.')?;
        let checkpoint = match suffix {
            "block" => false,
            "checkpoint" => true,
            _ => return None,
        };
        if hex.len() != 32
            || !hex
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return None;
        }
        Some(Self {
            id: u128::from_str_radix(hex, 16).ok()?,
            checkpoint,
        })
    }
}

#[derive(Clone)]
struct Record {
    inode: u64,
    parent: u128,
    tokens: Arc<[u32]>,
    bytes: u64,
    used: SystemTime,
}

pub struct PrefixHit {
    pub tokens: usize,
    chain: Vec<Key>,
}

pub struct PrefixStore {
    dir: PathBuf,
    directory: File,
    uid: u32,
    indexed: Option<(i64, i64, i64, i64)>,
    prune_after: Option<SystemTime>,
    total: u64,
    namespace: u128,
    budget: u64,
    ttl: Duration,
    row_bytes: usize,
    records: HashMap<Key, Record>,
    checkpoints: HashMap<u128, Vec<Key>>,
}

impl PrefixStore {
    /// `model` identifies immutable weights. Codec pair and producer mode are part of every key.
    pub fn open(
        parent: &Path,
        model: u64,
        codecs: [&str; 2],
        producer: &str,
        row_bytes: usize,
        budget: u64,
        ttl: Duration,
    ) -> Result<Self> {
        ensure!((1..=8192).contains(&row_bytes), "invalid prefix row width");
        let layout = format!(
            "{model:016x}/{}/{}/{producer}/{row_bytes}",
            codecs[0], codecs[1]
        );
        let namespace = hash128(0, layout.bytes().map(u128::from));
        let dir = parent.join(format!("prefix-{namespace:032x}"));
        fs::create_dir_all(parent)?;
        match fs::DirBuilder::new().mode(0o700).create(&dir) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e.into()),
        }
        let directory = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
            .open(dir)?;
        let metadata = directory.metadata()?;
        // SAFETY: geteuid has no preconditions.
        let uid = unsafe { libc::geteuid() };
        ensure!(
            metadata.uid() == uid && metadata.mode() & 0o022 == 0,
            "unsafe prefix namespace ownership or permissions"
        );
        if metadata.mode() & 0o077 != 0 {
            directory.set_permissions(fs::Permissions::from_mode(0o700))?;
        }
        let dir = PathBuf::from(format!("/proc/self/fd/{}", directory.as_raw_fd()));
        let mut store = Self {
            dir,
            directory,
            uid,
            indexed: None,
            prune_after: None,
            total: 0,
            namespace,
            budget,
            ttl,
            row_bytes,
            records: HashMap::new(),
            checkpoints: HashMap::new(),
        };
        match store.lock() {
            Ok(_lock) => {
                store.sync_index()?;
                store.prune()?;
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
            Err(error) => return Err(error.into()),
        }
        Ok(store)
    }

    /// Finds the deepest checkpoint whose complete parent chain matches the prompt.
    pub fn longest_prefix(&mut self, tokens: &[u32]) -> Result<Option<PrefixHit>> {
        let _lock = self.lock()?;
        self.sync_index()?;
        self.prune()?;
        let mut blocks = Vec::new();
        let mut parent = 0;
        let mut offset = 0;
        let mut best = None;
        loop {
            let suffix = &tokens[offset..];
            if let Some(list) = self.checkpoints.get(&parent) {
                for key in list {
                    let record = &self.records[key];
                    let count = offset + record.tokens.len();
                    if count > 0
                        && suffix.starts_with(&record.tokens)
                        && best.is_none_or(|(n, _, _)| n < count)
                    {
                        best = Some((count, blocks.len(), *key));
                    }
                }
            }
            let Some(block) = suffix.get(..BLOCK_ROWS) else {
                break;
            };
            let key = self.key(parent, block, false);
            let Some(entry) = self.records.get(&key) else {
                break;
            };
            if entry.parent != parent || entry.tokens.as_ref() != block {
                break;
            }
            blocks.push(key);
            parent = key.id;
            offset += BLOCK_ROWS;
        }
        Ok(best.map(|(tokens, n, key)| {
            blocks.truncate(n);
            blocks.push(key);
            PrefixHit {
                tokens,
                chain: blocks,
            }
        }))
    }

    /// Reads bounded, checksummed sections into the caller's fresh sequence.
    /// A corrupt ancestor is removed together with all its descendants.
    pub fn restore(
        &mut self,
        hit: &PrefixHit,
        mut read: impl FnMut(PrefixPart, &mut dyn Read) -> Result<()>,
    ) -> Result<()> {
        let _lock = self.lock()?;
        self.sync_index()?;
        let mut first = 0;
        let mut parent = 0;
        let now = SystemTime::now();
        for &key in &hit.chain {
            let loaded = self.read_record(key, parent, first, &mut read);
            match loaded {
                Ok((rows, file)) => {
                    first += rows;
                    parent = key.id;
                    if let Some(record) = self.records.get_mut(&key) {
                        touch(record, &file, now, self.ttl)?;
                    }
                }
                Err(error) => {
                    if error.is::<Corrupt>() {
                        let mut children = self.children();
                        self.invalidate(key, &mut children)?;
                        self.mark_indexed()?;
                    }
                    return Err(error).with_context(|| format!("prefix record {}", key.name()));
                }
            }
        }
        ensure!(first == hit.tokens, "prefix position changed");
        Ok(())
    }

    /// Stores missing full blocks and a hybrid checkpoint. A partial turn end gets its own
    /// checkpoint record; subsequent full blocks always descend from the last full block.
    pub fn save(
        &mut self,
        tokens: &[u32],
        mut write: impl FnMut(PrefixPart, &mut dyn Write) -> Result<()>,
    ) -> Result<()> {
        if tokens.is_empty() || self.budget == 0 {
            return Ok(());
        }
        let _lock = self.lock()?;
        self.sync_index()?;
        self.prune()?;
        // A prefix needs every full block plus its tail. Avoid writing a chain that cannot fit.
        let minimum = (tokens.len() as u64).saturating_mul((self.row_bytes * GLOBAL_SLOTS) as u64);
        if minimum > self.budget {
            return Ok(());
        }
        let result = (|| -> Result<()> {
            let mut parent = 0;
            let mut first = 0;
            let now = SystemTime::now();
            for block in tokens.chunks_exact(BLOCK_ROWS) {
                let key = self.key(parent, block, false);
                self.save_record(key, parent, block, first, now, &mut write)?;
                first += BLOCK_ROWS;
                parent = key.id;
            }
            let tail = &tokens[first..];
            self.save_record(
                self.key(parent, tail, true),
                parent,
                tail,
                first,
                now,
                &mut write,
            )?;
            Ok(())
        })();
        let pruned = self.prune();
        if result.is_err() || pruned.is_err() {
            self.indexed = None;
        } else {
            self.mark_indexed()?;
        }
        result.and(pruned)
    }

    fn lock(&self) -> io::Result<File> {
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(self.dir.join("lock"))?;
        checked_file(&lock, self.uid)?;
        lock.try_lock().map_err(|error| match error {
            std::fs::TryLockError::WouldBlock => io::ErrorKind::WouldBlock.into(),
            std::fs::TryLockError::Error(e) => e,
        })?;
        Ok(lock)
    }

    fn stamp(&self) -> io::Result<(i64, i64, i64, i64)> {
        let m = self.directory.metadata()?;
        Ok((m.mtime(), m.mtime_nsec(), m.ctime(), m.ctime_nsec()))
    }

    fn mark_indexed(&mut self) -> io::Result<()> {
        self.indexed = Some(self.stamp()?);
        Ok(())
    }

    fn key(&self, parent: u128, tokens: &[u32], checkpoint: bool) -> Key {
        let bytes = parent.to_le_bytes().into_iter().map(u128::from).chain(
            tokens
                .iter()
                .flat_map(|id| id.to_le_bytes().map(u128::from)),
        );
        Key {
            id: hash128(self.namespace, bytes),
            checkpoint,
        }
    }

    fn path(&self, key: Key) -> PathBuf {
        self.dir.join(key.name())
    }

    fn sync_index(&mut self) -> Result<()> {
        if self.indexed == Some(self.stamp()?) {
            return Ok(());
        }
        let mut updated = HashMap::new();
        let mut corrupt = Vec::new();
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            let Some(key) = Key::parse(name) else {
                if name
                    .strip_prefix("writing-")
                    .and_then(|s| s.split_once('-'))
                    .is_some_and(|(pid, nonce)| {
                        pid.parse::<u32>().is_ok() && nonce.parse::<u64>().is_ok()
                    })
                    && owned_record(&entry.metadata()?, self.uid)
                {
                    // All publishers use the namespace lock, so this writer has stopped.
                    fs::remove_file(entry.path())?;
                }
                continue;
            };
            let meta = entry.metadata()?;
            if !owned_record(&meta, self.uid) {
                continue;
            }
            let used = meta.modified()?;
            if let Some(record) = self.records.get(&key)
                && record.inode == meta.ino()
                && record.bytes == meta.len()
                && record.used == used
            {
                updated.insert(key, record.clone());
                continue;
            }
            let mut file = BufReader::new(open_record(&entry.path(), self.uid)?);
            match header(&mut file, key.checkpoint) {
                Ok((parent, tokens)) if self.key(parent, &tokens, key.checkpoint) == key => {
                    updated.insert(
                        key,
                        Record {
                            inode: meta.ino(),
                            parent,
                            tokens: tokens.into(),
                            bytes: meta.len(),
                            used,
                        },
                    );
                }
                Ok(_) => corrupt.push((key, meta.ino())),
                Err(error) if error.is::<Corrupt>() => corrupt.push((key, meta.ino())),
                Err(error) => return Err(error),
            }
        }
        self.records = updated;
        self.total = self.records.values().map(|r| r.bytes).sum();
        self.reindex_checkpoints();
        if !corrupt.is_empty() {
            let mut children = self.children();
            for (key, inode) in corrupt {
                let path = self.path(key);
                let meta = fs::symlink_metadata(&path)?;
                if owned_record(&meta, self.uid) && meta.ino() == inode {
                    fs::remove_file(path)?;
                    self.invalidate(key, &mut children)?;
                }
            }
        }
        self.prune_after = Some(SystemTime::UNIX_EPOCH);
        self.mark_indexed()?;
        Ok(())
    }

    fn reindex_checkpoints(&mut self) {
        self.checkpoints.clear();
        for (&key, record) in &self.records {
            if key.checkpoint {
                self.checkpoints.entry(record.parent).or_default().push(key);
            }
        }
    }

    fn children(&self) -> HashMap<u128, Vec<Key>> {
        let mut children: HashMap<u128, Vec<Key>> = HashMap::new();
        for (&key, record) in &self.records {
            children.entry(record.parent).or_default().push(key);
        }
        children
    }

    fn prune(&mut self) -> Result<()> {
        let now = SystemTime::now();
        if self.total <= self.budget && self.prune_after.is_none_or(|at| now < at) {
            return Ok(());
        }
        let mut oldest: BTreeSet<_> = self
            .records
            .iter()
            .map(|(&key, row)| (row.used, !key.checkpoint, key.id))
            .collect();
        let mut children = self.children();
        while let Some((used, block, id)) = oldest.pop_first() {
            let expiry = if self.ttl.is_zero() {
                None
            } else {
                used.checked_add(self.ttl)
            };
            if self.total <= self.budget && expiry.is_none_or(|at| now < at) {
                break;
            }
            let key = Key {
                id,
                checkpoint: !block,
            };
            let path = self.path(key);
            if let Some(record) = self.records.get_mut(&key) {
                match fs::symlink_metadata(path) {
                    Ok(meta) if owned_record(&meta, self.uid) && meta.ino() == record.inode => {
                        let actual = meta.modified()?;
                        if actual > used {
                            record.used = actual;
                            oldest.insert((actual, block, id));
                            continue;
                        }
                    }
                    Ok(_) => {}
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error.into()),
                }
            }
            self.invalidate(key, &mut children)?;
        }
        self.prune_after = if self.ttl.is_zero() {
            None
        } else {
            self.records
                .values()
                .filter_map(|r| r.used.checked_add(self.ttl))
                .min()
        };
        self.mark_indexed()?;
        Ok(())
    }

    fn invalidate(&mut self, key: Key, children: &mut HashMap<u128, Vec<Key>>) -> Result<()> {
        let mut todo = VecDeque::from([key]);
        while let Some(key) = todo.pop_front() {
            if !key.checkpoint
                && let Some(descendants) = children.remove(&key.id)
            {
                todo.extend(descendants);
            }
            let Some(record) = self.records.get(&key) else {
                continue;
            };
            let path = self.path(key);
            match fs::symlink_metadata(&path) {
                Ok(meta) if owned_record(&meta, self.uid) && meta.ino() == record.inode => {
                    fs::remove_file(path)?
                }
                Ok(_) => {}
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
            if let Some(keys) = self.checkpoints.get_mut(&record.parent) {
                keys.retain(|&k| k != key);
                if keys.is_empty() {
                    self.checkpoints.remove(&record.parent);
                }
            }
            self.total -= record.bytes;
            self.records.remove(&key);
        }
        Ok(())
    }

    fn save_record(
        &mut self,
        key: Key,
        parent: u128,
        tokens: &[u32],
        first: usize,
        now: SystemTime,
        write: &mut impl FnMut(PrefixPart, &mut dyn Write) -> Result<()>,
    ) -> Result<()> {
        let path = self.path(key);
        if let Some(record) = self.records.get_mut(&key) {
            ensure!(
                record.parent == parent && record.tokens.as_ref() == tokens,
                "prefix hash collision"
            );
            if should_touch(record, now, self.ttl) {
                let file = open_record(&path, self.uid)?;
                touch(record, &file, now, self.ttl)?;
            }
            return Ok(());
        }
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let (temp, file) = loop {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let temp = self.dir.join(format!("writing-{}-{n}", std::process::id()));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&temp)
            {
                Ok(file) => break (temp, file),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e.into()),
            }
        };
        let result = (|| -> Result<fs::Metadata> {
            let mut file = BufWriter::new(file);
            file.write_all(if key.checkpoint {
                &CHECK_MAGIC
            } else {
                &BLOCK_MAGIC
            })?;
            file.write_all(&parent.to_le_bytes())?;
            file.write_all(&(tokens.len() as u16).to_le_bytes())?;
            for token in tokens {
                file.write_all(&token.to_le_bytes())?;
            }
            if !tokens.is_empty() {
                let expected = (self.row_bytes * tokens.len()) as u64;
                for slot in 0..GLOBAL_SLOTS {
                    emit_checked(&mut file, Some(expected), |w| {
                        write(
                            PrefixPart::Extent {
                                slot,
                                first,
                                rows: tokens.len(),
                            },
                            w,
                        )
                    })?;
                }
            }
            if key.checkpoint {
                let size_offset = file.stream_position()?;
                file.write_all(&0u64.to_le_bytes())?;
                let size = emit_checked(&mut file, None, |w| {
                    write(
                        PrefixPart::Hybrid {
                            position: first + tokens.len(),
                        },
                        w,
                    )
                })?;
                let end = file.stream_position()?;
                file.seek(SeekFrom::Start(size_offset))?;
                file.write_all(&size.to_le_bytes())?;
                file.seek(SeekFrom::Start(end))?;
            }
            let file = file.into_inner().map_err(|e| e.into_error())?;
            file.set_modified(now)?;
            file.sync_all()?;
            let meta = file.metadata()?;
            let from = std::ffi::CString::new(temp.file_name().unwrap().as_encoded_bytes())?;
            let to = std::ffi::CString::new(key.name())?;
            let fd = self.directory.as_raw_fd();
            // SAFETY: valid directory fd and NUL-terminated names in that directory.
            if unsafe {
                libc::renameat2(fd, from.as_ptr(), fd, to.as_ptr(), libc::RENAME_NOREPLACE)
            } != 0
            {
                return Err(io::Error::last_os_error().into());
            }
            Ok(meta)
        })();
        if result.is_err() {
            let _ = fs::remove_file(&temp);
        }
        let meta = result?;
        self.directory.sync_all()?;
        self.records.insert(
            key,
            Record {
                inode: meta.ino(),
                parent,
                tokens: tokens.into(),
                bytes: meta.len(),
                used: now,
            },
        );
        self.total += meta.len();
        if key.checkpoint {
            self.checkpoints.entry(parent).or_default().push(key);
        }
        if !self.ttl.is_zero()
            && let Some(expiry) = now.checked_add(self.ttl)
        {
            self.prune_after = Some(self.prune_after.map_or(expiry, |old| old.min(expiry)));
        }
        Ok(())
    }

    fn read_record(
        &self,
        key: Key,
        parent: u128,
        first: usize,
        read: &mut impl FnMut(PrefixPart, &mut dyn Read) -> Result<()>,
    ) -> Result<(usize, File)> {
        let mut file = BufReader::new(open_record(&self.path(key), self.uid)?);
        let (actual_parent, tokens) = header(&mut file, key.checkpoint)?;
        if actual_parent != parent || self.key(parent, &tokens, key.checkpoint) != key {
            return Err(Corrupt("prefix manifest mismatch").into());
        }
        if !tokens.is_empty() {
            let size = (self.row_bytes * tokens.len()) as u64;
            for slot in 0..GLOBAL_SLOTS {
                read_checked(&mut file, size, |r| {
                    read(
                        PrefixPart::Extent {
                            slot,
                            first,
                            rows: tokens.len(),
                        },
                        r,
                    )
                })?;
            }
        }
        if key.checkpoint {
            let size = u64::from_le_bytes(word(&mut file)?);
            if size > MAX_HYBRID {
                return Err(Corrupt("invalid hybrid checkpoint length").into());
            }
            read_checked(&mut file, size, |r| {
                read(
                    PrefixPart::Hybrid {
                        position: first + tokens.len(),
                    },
                    r,
                )
            })?;
        }
        if file.read(&mut [0])? != 0 {
            return Err(Corrupt("trailing bytes in prefix record").into());
        }
        Ok((tokens.len(), file.into_inner()))
    }
}

fn owned_record(meta: &fs::Metadata, uid: u32) -> bool {
    meta.is_file() && meta.uid() == uid && meta.nlink() == 1
}

fn checked_file(file: &File, uid: u32) -> io::Result<()> {
    if owned_record(&file.metadata()?, uid) {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "unsafe prefix file",
        ))
    }
}

fn open_record(path: &Path, uid: u32) -> io::Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    checked_file(&file, uid)?;
    Ok(file)
}

fn should_touch(record: &Record, now: SystemTime, ttl: Duration) -> bool {
    let delay = if ttl.is_zero() {
        Duration::from_secs(10)
    } else {
        (ttl / 2).min(Duration::from_secs(10))
    };
    now.duration_since(record.used)
        .is_ok_and(|age| age >= delay)
}

fn touch(record: &mut Record, file: &File, now: SystemTime, ttl: Duration) -> io::Result<()> {
    if should_touch(record, now, ttl) && file.metadata()?.ino() == record.inode {
        file.set_modified(now)?;
        record.used = now;
    }
    Ok(())
}

#[derive(Debug)]
struct Corrupt(&'static str);

impl fmt::Display for Corrupt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for Corrupt {}

fn hash128(namespace: u128, bytes: impl Iterator<Item = u128>) -> u128 {
    let initial = 0x6c62272e07bb014262b821756295c58d ^ namespace;
    bytes.fold(initial, |hash, byte| {
        (hash ^ byte).wrapping_mul(0x1000000000000000000013b)
    })
}

fn header(r: &mut impl Read, checkpoint: bool) -> Result<(u128, Vec<u32>)> {
    let magic = if checkpoint { CHECK_MAGIC } else { BLOCK_MAGIC };
    if word::<8>(r)? != magic {
        return Err(Corrupt("invalid prefix record magic").into());
    }
    let parent = u128::from_le_bytes(word(r)?);
    let n = u16::from_le_bytes(word(r)?) as usize;
    if (checkpoint && n >= BLOCK_ROWS) || (!checkpoint && n != BLOCK_ROWS) {
        return Err(Corrupt("invalid prefix block length").into());
    }
    let tokens = (0..n)
        .map(|_| word(r).map(u32::from_le_bytes))
        .collect::<Result<_>>()?;
    Ok((parent, tokens))
}

fn word<const N: usize>(r: &mut impl Read) -> Result<[u8; N]> {
    let mut b = [0; N];
    if let Err(e) = r.read_exact(&mut b) {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            return Err(Corrupt("truncated prefix record").into());
        }
        return Err(e.into());
    }
    Ok(b)
}

struct HashWriter<'a, W> {
    out: &'a mut W,
    count: u64,
    sum: u64,
    limit: u64,
}

impl<W: Write> Write for HashWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.len() as u64 > self.limit - self.count {
            return Err(io::Error::other("prefix section exceeds length limit"));
        }
        let n = self.out.write(buf)?;
        self.sum = super::hash_bytes(self.sum, &buf[..n]);
        self.count += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }
}

fn emit_checked(
    w: &mut impl Write,
    size: Option<u64>,
    write: impl FnOnce(&mut dyn Write) -> Result<()>,
) -> Result<u64> {
    let mut section = HashWriter {
        out: w,
        count: 0,
        sum: CHECKSUM_INIT,
        limit: size.unwrap_or(MAX_HYBRID),
    };
    write(&mut section)?;
    ensure!(
        size.is_none_or(|size| section.count == size),
        "prefix extent length mismatch"
    );
    section.out.write_all(&section.sum.to_le_bytes())?;
    Ok(section.count)
}

struct HashReader<R> {
    input: io::Take<R>,
    sum: u64,
    truncated: bool,
}

impl<R: Read> Read for HashReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.input.read(buf)?;
        self.truncated |= n == 0 && !buf.is_empty() && self.input.limit() != 0;
        self.sum = super::hash_bytes(self.sum, &buf[..n]);
        Ok(n)
    }
}

fn read_checked(
    r: &mut impl Read,
    size: u64,
    read: impl FnOnce(&mut dyn Read) -> Result<()>,
) -> Result<()> {
    let mut section = HashReader {
        input: r.take(size),
        sum: CHECKSUM_INIT,
        truncated: false,
    };
    let loaded = read(&mut section);
    if section.truncated {
        return Err(Corrupt("truncated prefix section").into());
    }
    loaded?;
    ensure!(section.input.limit() == 0, "partial prefix restore");
    let expected = u64::from_le_bytes(word(section.input.into_inner())?);
    if section.sum != expected {
        return Err(Corrupt("prefix section checksum mismatch").into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(name: &str) -> Self {
            let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/kv-tests");
            let dir = root.join(format!("prefix-{name}-{}", std::process::id()));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    fn store(path: &Path, budget: u64, ttl: Duration) -> PrefixStore {
        PrefixStore::open(path, 913, ["q8_0", "q4_0"], "exact-test", 1, budget, ttl).unwrap()
    }

    fn data(part: PrefixPart) -> Vec<u8> {
        match part {
            PrefixPart::Extent { slot, first, rows } => (first..first + rows)
                .map(|i| (i ^ (i >> 8) ^ slot) as u8)
                .collect(),
            PrefixPart::Hybrid { position } => position.to_le_bytes().to_vec(),
        }
    }

    fn write(part: PrefixPart, out: &mut dyn Write) -> Result<()> {
        Ok(out.write_all(&data(part))?)
    }

    fn read(part: PrefixPart, input: &mut dyn Read) -> Result<()> {
        let mut loaded = Vec::new();
        input.read_to_end(&mut loaded)?;
        ensure!(loaded == data(part), "test contents changed");
        Ok(())
    }

    #[test]
    fn chained_blocks_are_shared_and_branch_before_the_last_checkpoint() {
        let dir = TestDir::new("branch");
        let mut s = store(&dir.0, 1 << 16, Duration::ZERO);
        let ids: Vec<_> = (0..731).collect();
        let mut other = ids[..597].to_vec();
        other[518] = 10_000;
        s.save(&ids[..256], write).unwrap();
        s.save(&ids, write).unwrap();
        s.save(&other, write).unwrap();
        let mut s = store(&dir.0, 1 << 16, Duration::ZERO);
        assert_eq!(s.records.keys().filter(|key| !key.checkpoint).count(), 2);
        for prompt in [&ids[..], &other[..], &ids[..700]] {
            let hit = s.longest_prefix(prompt).unwrap().unwrap();
            let expected = if prompt.len() == 700 {
                256
            } else {
                prompt.len()
            };
            assert_eq!(hit.tokens, expected);
            s.restore(&hit, read).unwrap();
        }
        let mut sparse = PrefixStore::open(
            &dir.0,
            913,
            ["q8_0", "q4_0"],
            "sparse-test",
            1,
            1 << 16,
            Duration::ZERO,
        )
        .unwrap();
        assert!(sparse.longest_prefix(&ids).unwrap().is_none());
    }

    #[test]
    fn corrupt_manifest_and_extent_invalidate_descendants() {
        for (name, offset) in [("manifest", 0), ("extent", 8 + 16 + 2 + 4 * BLOCK_ROWS + 7)] {
            let dir = TestDir::new(name);
            let mut s = store(&dir.0, 1 << 16, Duration::ZERO);
            let tokens: Vec<_> = (0..750).collect();
            s.save(&tokens[..33], write).unwrap();
            s.save(&tokens, write).unwrap();
            let hit = s.longest_prefix(&tokens).unwrap().unwrap();
            let path = s.path(hit.chain[0]);
            let mut bytes = fs::read(&path).unwrap();
            bytes[offset] ^= 177;
            fs::write(path, bytes).unwrap();
            assert!(
                s.restore(&hit, |_, input| Ok(
                    io::copy(input, &mut io::sink()).map(drop)?
                ))
                .is_err()
            );
            let earlier = s.longest_prefix(&tokens).unwrap().unwrap();
            assert_eq!(earlier.tokens, 33);
            let remaining = fs::read_dir(&s.dir).unwrap().count();
            assert_eq!(remaining, 2, "only the earlier checkpoint and lock remain");
        }
    }

    #[test]
    fn consumer_and_transient_source_errors_do_not_invalidate_records() {
        let dir = TestDir::new("io-error");
        let mut s = store(&dir.0, 1 << 16, Duration::ZERO);
        let tokens: Vec<_> = (0..750).collect();
        s.save(&tokens, write).unwrap();
        let hit = s.longest_prefix(&tokens).unwrap().unwrap();
        for kind in [io::ErrorKind::StorageFull, io::ErrorKind::UnexpectedEof] {
            assert!(
                s.restore(&hit, |_, _| Err(io::Error::from(kind).into()))
                    .is_err()
            );
            assert!(hit.chain.iter().all(|&key| s.path(key).exists()));
        }
        let first = s.path(hit.chain[0]);
        let saved = s.dir.join("temporarily-unavailable");
        fs::rename(&first, &saved).unwrap();
        // An open failure from a cached hit is retryable. Keep its descendants on disk.
        assert!(s.restore(&hit, read).is_err());
        assert!(hit.chain[1..].iter().all(|&key| s.path(key).exists()));
        fs::rename(saved, first).unwrap();
        let mut s = store(&dir.0, 1 << 16, Duration::ZERO);
        s.restore(&hit, read).unwrap();
    }

    #[test]
    fn cached_index_reconciles_peers_and_lock_contention_returns_immediately() {
        let dir = TestDir::new("peers");
        let mut a = store(&dir.0, 1 << 16, Duration::ZERO);
        let mut b = store(&dir.0, 1 << 16, Duration::ZERO);
        let x = [1, 2, 3];
        let y = [4, 5, 6];
        a.save(&x, write).unwrap();
        assert!(b.longest_prefix(&x).unwrap().is_some());
        let lock = a.lock().unwrap();
        let err = b.longest_prefix(&x).err().unwrap();
        assert_eq!(
            err.downcast_ref::<io::Error>().unwrap().kind(),
            io::ErrorKind::WouldBlock
        );
        drop(lock);
        b.save(&y, write).unwrap();
        assert!(a.longest_prefix(&y).unwrap().is_some());
        let stamp = a.indexed;
        let indexed = a.records[&a.key(0, &x, true)].tokens.clone();
        assert!(a.longest_prefix(&x).unwrap().is_some());
        assert_eq!(a.indexed, stamp);
        assert!(Arc::ptr_eq(
            &indexed,
            &a.records[&a.key(0, &x, true)].tokens
        ));
    }

    #[test]
    fn namespace_and_records_refuse_aliases_and_preserve_unowned_names() {
        let dir = TestDir::new("aliases");
        let mut s = store(&dir.0, 1 << 16, Duration::ZERO);
        let namespace = fs::read_link(&s.dir).unwrap();
        let outside = dir.0.join("outside");
        fs::create_dir(&outside).unwrap();
        let source = outside.join("keep");
        fs::write(&source, b"untouched").unwrap();
        let unknown = s.dir.join("user-notes.block");
        let legacy = s.dir.join("old.inkstate");
        fs::write(&unknown, b"unknown").unwrap();
        fs::write(&legacy, b"INKSTATE").unwrap();
        let soft = s.path(s.key(0, &[1], true));
        let hard = s.path(s.key(0, &[2], true));
        std::os::unix::fs::symlink(&source, &soft).unwrap();
        fs::hard_link(&source, &hard).unwrap();
        for tokens in [[1], [2]] {
            assert!(s.longest_prefix(&tokens).unwrap().is_none());
            assert!(s.save(&tokens, write).is_err());
        }
        assert_eq!(fs::read(&source).unwrap(), b"untouched");
        assert_eq!(fs::read(&unknown).unwrap(), b"unknown");
        assert_eq!(fs::read(&legacy).unwrap(), b"INKSTATE");
        drop(s);
        fs::rename(&namespace, dir.0.join("previous")).unwrap();
        std::os::unix::fs::symlink(&outside, &namespace).unwrap();
        assert!(
            PrefixStore::open(
                &dir.0,
                913,
                ["q8_0", "q4_0"],
                "exact-test",
                1,
                1 << 16,
                Duration::ZERO
            )
            .is_err()
        );
        assert_eq!(fs::read(source).unwrap(), b"untouched");
    }

    #[test]
    fn ttl_expires_a_parent_and_budget_evicts_the_least_recent_branch() {
        let dir = TestDir::new("evict");
        let mut s = store(&dir.0, 9000, Duration::ZERO);
        let tokens: Vec<_> = (1..350).collect();
        let other: Vec<_> = (900..1249).collect();
        s.save(&tokens, write).unwrap();
        s.save(&other, write).unwrap();
        assert!(s.longest_prefix(&tokens).unwrap().is_some());
        let recent = s.longest_prefix(&other).unwrap().unwrap();
        s.restore(&recent, read).unwrap();
        let third: Vec<_> = (1900..2249).collect();
        s.save(&third, write).unwrap();
        assert!(s.longest_prefix(&tokens).unwrap().is_none());
        assert!(s.longest_prefix(&other).unwrap().is_some());
        assert!(s.longest_prefix(&third).unwrap().is_some());
        assert!(s.records.values().map(|r| r.bytes).sum::<u64>() <= s.budget);

        let past = SystemTime::now() - Duration::from_secs(3600);
        File::open(s.path(recent.chain[0]))
            .unwrap()
            .set_modified(past)
            .unwrap();
        let mut s = store(&dir.0, 9000, Duration::from_secs(1800));
        assert!(s.longest_prefix(&other).unwrap().is_none());
        assert!(s.longest_prefix(&third).unwrap().is_some());
    }
}
