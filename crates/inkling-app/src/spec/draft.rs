//! Token-only predictors. Speculation never writes a proposed token to these indexes.
use super::{Args, Mode, lookup};
use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeSet, HashMap},
    fs::File,
    hash::Hash,
    io::{Read, Write},
    path::Path,
    sync::{Arc, Mutex},
};

const MAP_ORDER: usize = 3;
const CACHE_ORDER: usize = 4;
const SUFFIX_ORDER: usize = 16;
const KEY_CAPACITY: usize = 16_384;
const MAX_CACHE_BYTES: u64 = 4 * 1024 * 1024;
const CACHE_MAGIC: &str = "inkling-spec-cache-v1";

struct Lru<K, V> {
    limit: usize,
    clock: u64,
    entries: HashMap<K, (u64, V)>,
    ages: BTreeSet<(u64, K)>,
}

impl<K: Copy + Hash + Ord, V: Default> Lru<K, V> {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            clock: 0,
            entries: HashMap::new(),
            ages: BTreeSet::new(),
        }
    }

    fn entry(&mut self, key: K) -> &mut V {
        if self.entries.len() == self.limit && !self.entries.contains_key(&key) {
            let (_, oldest) = self.ages.pop_first().expect("full index");
            self.entries.remove(&oldest);
        }
        let (age, value) = self.entries.entry(key).or_default();
        self.ages.remove(&(*age, key));
        self.clock += 1;
        *age = self.clock;
        self.ages.insert((*age, key));
        value
    }

    fn get(&mut self, key: K) -> Option<&V> {
        if self.entries.contains_key(&key) {
            Some(self.entry(key))
        } else {
            None
        }
    }
}

/// Fixed slots keep the memory bound independent of vocabulary size.
/// A new token replaces the lowest count when all slots are occupied.
#[derive(Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
struct Counts([(u32, u32); 4]);

impl Counts {
    fn add(&mut self, token: u32) {
        let slots = &mut self.0;
        if let Some((_, count)) = slots
            .iter_mut()
            .find(|(id, count)| *id == token && *count > 0)
        {
            *count = count.saturating_add(1);
        } else if let Some(slot) = slots.iter_mut().min_by_key(|(_, count)| *count) {
            *slot = (token, 1);
        }
    }

    fn best(&self) -> Option<u32> {
        self.0
            .iter()
            .filter(|(_, count)| *count > 0)
            .max_by_key(|(id, count)| (*count, std::cmp::Reverse(*id)))
            .map(|&(id, _)| id)
    }
}

// Cache keys and suffix keys store tokens most recent first. Padding is outside the vocabulary.
const EMPTY: u32 = u32::MAX;
fn suffix_key<const N: usize>(suffix: &[u32]) -> [u32; N] {
    let mut key = [EMPTY; N];
    for (out, &id) in key.iter_mut().zip(suffix.iter().rev()) {
        *out = id;
    }
    key
}

type CacheKey = [u32; CACHE_ORDER];
type Cache = Lru<CacheKey, Counts>;
type SuffixIndex = Lru<[u32; SUFFIX_ORDER], Counts>;

fn add_suffixes<const N: usize>(index: &mut Lru<[u32; N], Counts>, before: &[u32], next: u32) {
    let mut key = [EMPTY; N];
    for (i, &id) in before.iter().rev().take(N).enumerate() {
        key[i] = id;
        index.entry(key).add(next);
    }
}

fn longest<const N: usize>(index: &mut Lru<[u32; N], Counts>, context: &[u32]) -> Option<u32> {
    (1..=context.len().min(N)).rev().find_map(|n| {
        let key = suffix_key(&context[context.len() - n..]);
        index.get(key).and_then(Counts::best)
    })
}

const HASH_BASE: u64 = 0x9e3779b185ebca87;
const HASH_HIGH: u64 = HASH_BASE.wrapping_mul(HASH_BASE);

fn hash(tokens: &[u32]) -> u64 {
    tokens.iter().fold(0_u64, |hash, &id| {
        hash.wrapping_mul(HASH_BASE).wrapping_add(u64::from(id))
    })
}

#[derive(Default)]
struct ModEntry {
    key: [u32; MAP_ORDER],
    next: u32,
}

enum SharedIndex {
    Mod(Lru<u64, ModEntry>),
    Cache(Cache),
    Suffix(SuffixIndex),
}

/// Owned by a chat session or by the server's model worker for its full lifetime.
#[derive(Clone, Default)]
pub struct DraftSession {
    shared: Option<Arc<Mutex<SharedIndex>>>,
    static_cache: Option<Arc<HashMap<CacheKey, Counts>>>,
}

impl DraftSession {
    pub fn load(args: &Args, fingerprint: impl FnOnce() -> Result<u64>) -> Result<Self> {
        let mut session = Self::new(args.spec);
        if let Some(path) = &args.spec_cache_static {
            session.static_cache = Some(Arc::new(read_static_cache(path, fingerprint()?)?));
        }
        Ok(session)
    }

    pub(super) fn new(mode: Mode) -> Self {
        let shared = match mode {
            Mode::NgramMod => SharedIndex::Mod(Lru::new(KEY_CAPACITY)),
            Mode::NgramCache => SharedIndex::Cache(Cache::new(KEY_CAPACITY)),
            Mode::Suffix => SharedIndex::Suffix(SuffixIndex::new(KEY_CAPACITY)),
            _ => return Self::default(),
        };
        Self {
            shared: Some(Arc::new(Mutex::new(shared))),
            static_cache: None,
        }
    }
}

enum LocalIndex {
    Map(Lru<[u32; MAP_ORDER], u32>),
    Map4(Lru<[u32; MAP_ORDER], Counts>),
    Cache(Cache),
    None,
}

pub(super) struct Drafts {
    mode: Mode,
    seen: usize,
    local: LocalIndex,
    shared: Option<Arc<Mutex<SharedIndex>>>,
    static_cache: Option<Arc<HashMap<CacheKey, Counts>>>,
}

impl Drafts {
    pub(super) fn new(mode: Mode, session: &DraftSession) -> Self {
        let local = match mode {
            Mode::NgramMapK => LocalIndex::Map(Lru::new(KEY_CAPACITY)),
            Mode::NgramMapK4v => LocalIndex::Map4(Lru::new(KEY_CAPACITY)),
            Mode::NgramCache => LocalIndex::Cache(Cache::new(KEY_CAPACITY)),
            _ => LocalIndex::None,
        };
        Self {
            mode,
            seen: 0,
            local,
            shared: session.shared.clone(),
            static_cache: session.static_cache.clone(),
        }
    }

    /// Ingest the initial prompt once and extend it only after successful commits.
    pub(super) fn learn(&mut self, history: &[u32]) {
        let start = self.seen;
        self.seen = history.len();
        let mut shared = self.shared.as_ref().and_then(|index| index.lock().ok());
        if let Some(SharedIndex::Mod(index)) = shared.as_deref_mut() {
            let start = start.max(MAP_ORDER);
            if start >= history.len() {
                return;
            }
            let mut rolling = hash(&history[start - MAP_ORDER..start]);
            for end in start..history.len() {
                let key = history[end - MAP_ORDER..end]
                    .try_into()
                    .expect("three tokens");
                let next = history[end];
                *index.entry(rolling) = ModEntry { key, next };
                rolling = rolling
                    .wrapping_sub(u64::from(key[0]).wrapping_mul(HASH_HIGH))
                    .wrapping_mul(HASH_BASE)
                    .wrapping_add(u64::from(next));
            }
            return;
        }
        if matches!(self.local, LocalIndex::None) && shared.is_none() {
            return;
        }
        for end in start.max(1)..history.len() {
            let before = &history[..end];
            let next = history[end];
            match &mut self.local {
                LocalIndex::Map(index) if end >= MAP_ORDER => {
                    *index.entry(suffix_key(before)) = next;
                }
                LocalIndex::Map4(index) if end >= MAP_ORDER => {
                    index.entry(suffix_key(before)).add(next);
                }
                LocalIndex::Cache(index) => add_suffixes(index, before, next),
                _ => {}
            }
            match shared.as_deref_mut() {
                Some(SharedIndex::Cache(index)) => add_suffixes(index, before, next),
                Some(SharedIndex::Suffix(index)) => add_suffixes(index, before, next),
                _ => {}
            }
        }
    }

    pub(super) fn propose(&mut self, history: &[u32], limit: usize) -> Vec<u32> {
        if matches!(self.mode, Mode::Ngram | Mode::Auto) {
            return lookup(history, limit).unwrap_or_default().to_vec();
        }
        let mut shared = self.shared.as_ref().and_then(|index| index.lock().ok());
        let mut context = history[history.len().saturating_sub(SUFFIX_ORDER)..].to_vec();
        let mut draft = Vec::with_capacity(limit);
        for _ in 0..limit {
            let next = match (&mut self.local, shared.as_deref_mut()) {
                (LocalIndex::Map(index), _) if context.len() >= MAP_ORDER => {
                    index.get(suffix_key(&context)).copied()
                }
                (LocalIndex::Map4(index), _) if context.len() >= MAP_ORDER => {
                    index.get(suffix_key(&context)).and_then(Counts::best)
                }
                (_, Some(SharedIndex::Mod(index))) if context.len() >= MAP_ORDER => {
                    let suffix = &context[context.len() - MAP_ORDER..];
                    index
                        .get(hash(suffix))
                        .filter(|entry| entry.key == suffix)
                        .map(|entry| entry.next)
                }
                (LocalIndex::Cache(local), Some(SharedIndex::Cache(dynamic))) => {
                    longest(local, &context)
                        .or_else(|| longest(dynamic, &context))
                        .or_else(|| {
                            let index = self.static_cache.as_ref()?;
                            (1..=context.len().min(CACHE_ORDER)).rev().find_map(|n| {
                                index
                                    .get(&suffix_key(&context[context.len() - n..]))
                                    .and_then(Counts::best)
                            })
                        })
                }
                (_, Some(SharedIndex::Suffix(index))) => longest(index, &context),
                _ => None,
            };
            let Some(token) = next else { break };
            draft.push(token);
            context.push(token);
        }
        draft
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct StaticCache {
    magic: String,
    fingerprint: u64,
    entries: Vec<(CacheKey, Counts)>,
}

pub struct StaticCacheBuilder(Cache);

impl Default for StaticCacheBuilder {
    fn default() -> Self {
        Self(Cache::new(KEY_CAPACITY))
    }
}

impl StaticCacheBuilder {
    /// Add one file. Never learn a transition from one file into another.
    pub fn add(&mut self, tokens: &[u32]) {
        for (end, &token) in tokens.iter().enumerate().skip(1) {
            add_suffixes(&mut self.0, &tokens[..end], token);
        }
    }

    pub fn write(self, path: &Path, fingerprint: u64) -> Result<()> {
        let mut entries: Vec<_> = self
            .0
            .entries
            .into_iter()
            .map(|(key, (_, counts))| (key, counts))
            .collect();
        entries.sort_unstable_by_key(|(key, _)| *key);
        let cache = StaticCache {
            magic: CACHE_MAGIC.into(),
            fingerprint,
            entries,
        };
        let bytes = serde_json::to_vec(&cache)?;
        ensure!(
            bytes.len() as u64 <= MAX_CACHE_BYTES,
            "speculative cache exceeds size limit"
        );
        File::create_new(path)
            .and_then(|mut file| file.write_all(&bytes))
            .with_context(|| format!("write {}", path.display()))?;
        Ok(())
    }
}

fn read_static_cache(path: &Path, fingerprint: u64) -> Result<HashMap<CacheKey, Counts>> {
    let mut bytes = Vec::new();
    File::open(path)
        .with_context(|| format!("open {}", path.display()))?
        .take(MAX_CACHE_BYTES + 1)
        .read_to_end(&mut bytes)?;
    decode_static_cache(&bytes, fingerprint).with_context(|| format!("load {}", path.display()))
}

fn decode_static_cache(bytes: &[u8], fingerprint: u64) -> Result<HashMap<CacheKey, Counts>> {
    ensure!(
        bytes.len() as u64 <= MAX_CACHE_BYTES,
        "speculative cache exceeds size limit"
    );
    let cache: StaticCache = serde_json::from_slice(bytes)?;
    ensure!(
        cache.magic == CACHE_MAGIC,
        "unsupported speculative cache format"
    );
    ensure!(
        cache.fingerprint == fingerprint,
        "speculative cache model/tokenizer fingerprint mismatch"
    );
    ensure!(
        cache.entries.len() <= KEY_CAPACITY,
        "too many speculative cache entries"
    );
    let mut index = HashMap::with_capacity(cache.entries.len());
    let valid = |id| id < inkling_engine::reference::VOCAB as u32;
    for (key, counts) in cache.entries {
        let len = key.iter().take_while(|&&id| valid(id)).count();
        ensure!(
            len > 0
                && key[len..].iter().all(|&id| id == EMPTY)
                && counts.best().is_some()
                && counts.0.iter().all(|&(id, count)| count == 0 || valid(id)),
            "invalid token in speculative cache"
        );
        ensure!(
            index.insert(key, counts).is_none(),
            "duplicate speculative cache key"
        );
    }
    Ok(index)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes_propose_continuation_chains_from_committed_tokens() {
        use clap::ValueEnum;

        let input = [1, 2, 3, 6, 7, 8, 1, 2, 3];
        for &mode in Mode::value_variants() {
            let mut drafts = Drafts::new(mode, &DraftSession::new(mode));
            drafts.learn(&input);
            let expected: &[u32] = if mode == Mode::Off { &[] } else { &[6, 7] };
            assert_eq!(drafts.propose(&input, 2), expected, "{mode:?}");
        }
    }

    #[test]
    fn map_k_picks_latest_and_k4v_picks_most_frequent() {
        let history = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 5, 1, 2, 3];
        for (mode, expected) in [(Mode::NgramMapK, 5), (Mode::NgramMapK4v, 4)] {
            let mut drafts = Drafts::new(mode, &DraftSession::new(mode));
            drafts.learn(&history);
            assert_eq!(drafts.propose(&history, 1), [expected]);
        }
    }

    #[test]
    fn suffix_prefers_longer_match_then_frequency() {
        let history = [
            5, 1, 2, 3, 4, 8, 9, 1, 2, 3, 4, 7, 5, 1, 2, 3, 4, 8, 9, 1, 2, 3, 4, 6,
        ];
        let mut drafts = Drafts::new(Mode::Suffix, &DraftSession::new(Mode::Suffix));
        drafts.learn(&history);
        assert_eq!(drafts.propose(&[5, 1, 2, 3, 4], 1), [8]);
        assert_eq!(drafts.propose(&[9, 1, 2, 3, 4], 1), [6]);
    }

    #[test]
    fn shared_indexes_keep_history_between_turns_and_isolate_sessions() {
        for mode in [Mode::NgramMod, Mode::NgramCache, Mode::Suffix] {
            let session = DraftSession::new(mode);
            let key = [2, 3, 4];
            let mut writer = Drafts::new(mode, &session);
            writer.learn(&[1, 2, 3, 4, 5, 6]);
            let mut reader = Drafts::new(mode, &session);
            assert_eq!(reader.propose(&key, 2), [5, 6]);
            // An unrelated suffix cannot borrow a continuation from the pool.
            assert!(reader.propose(&[3, 4, 7], 1).is_empty());
            let mut separate = Drafts::new(mode, &DraftSession::new(mode));
            assert!(separate.propose(&key, 2).is_empty());
        }
    }

    #[test]
    fn indexes_evict_lru_and_counts_have_fixed_capacity() {
        let mut index = Lru::<u32, u32>::new(2);
        *index.entry(1) = 11;
        *index.entry(2) = 22;
        assert_eq!(index.get(1), Some(&11));
        *index.entry(3) = 33;
        assert_eq!(index.get(1), Some(&11));
        assert_eq!(index.get(2), None);
        assert_eq!(index.entries.len(), 2);
        assert_eq!(index.ages.len(), 2);

        let mut counts = Counts::default();
        for id in [4, 4, 0, 1, 2, 3, 5, 6] {
            counts.add(id);
        }
        assert_eq!(counts.0.iter().filter(|(_, count)| *count > 0).count(), 4);
        assert_eq!(counts.best(), Some(4));

        let history: Vec<_> = (1..=KEY_CAPACITY as u32 + 16).collect();
        for mode in [Mode::NgramMod, Mode::NgramCache, Mode::Suffix] {
            let session = DraftSession::new(mode);
            let mut drafts = Drafts::new(mode, &session);
            drafts.learn(&history);
            assert!(drafts.propose(&[1, 2, 3], 1).is_empty(), "{mode:?}");
            assert_eq!(
                drafts.propose(&history[history.len() - 4..history.len() - 1], 1),
                [*history.last().unwrap()],
                "{mode:?}"
            );
            let index = session.shared.as_ref().unwrap().lock().unwrap();
            let len = match &*index {
                SharedIndex::Mod(index) => index.entries.len(),
                SharedIndex::Cache(index) => index.entries.len(),
                SharedIndex::Suffix(index) => index.entries.len(),
            };
            assert_eq!(len, KEY_CAPACITY);
        }
    }

    #[test]
    fn static_cache_round_trip_and_fingerprint_rejection() -> Result<()> {
        use std::path::PathBuf;

        struct Temp(PathBuf);
        impl Drop for Temp {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target");
        std::fs::create_dir_all(&dir)?;
        let path = Temp(dir.join(format!("spec-cache-test-{}.json", std::process::id())));
        let mut builder = StaticCacheBuilder::default();
        builder.add(&[1, 2, 3, 4, 5]);
        builder.add(&[20, 21, 22, 23]);
        builder.write(&path.0, 123)?;

        let args = Args {
            spec: Mode::NgramCache,
            spec_cache_static: Some(path.0.clone()),
            ..Args::default()
        };
        let session = DraftSession::load(&args, || Ok(123))?;
        let mut drafts = Drafts::new(args.spec, &session);
        assert_eq!(drafts.propose(&[1, 2, 3], 4), [4, 5]);
        assert!(drafts.propose(&[3, 4, 5], 1).is_empty());
        drafts.learn(&[1, 2, 3, 6]);
        assert_eq!(drafts.propose(&[1, 2, 3], 1), [6]);
        let error = DraftSession::load(&args, || Ok(456))
            .err()
            .expect("wrong fingerprint");
        assert!(format!("{error:#}").contains("fingerprint mismatch"));

        let mut cache: StaticCache = serde_json::from_slice(&std::fs::read(&path.0)?)?;
        cache.magic = "unknown".into();
        assert!(decode_static_cache(&serde_json::to_vec(&cache)?, 123).is_err());
        cache.magic = CACHE_MAGIC.into();
        cache.entries[0].1.0[0] = (u32::MAX, 1);
        assert!(decode_static_cache(&serde_json::to_vec(&cache)?, 123).is_err());
        assert!(decode_static_cache(&vec![0; MAX_CACHE_BYTES as usize + 1], 123).is_err());
        Ok(())
    }
}
