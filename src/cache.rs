//! General-purpose caching utilities.
//!
//! This module contains cache types and helper traits that are used across
//! multiple modules (e.g., `document`, `fonts::cmap`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Extension trait for Mutex to recover from poisoned locks.
///
/// When a thread panics while holding a Mutex, the lock becomes "poisoned"
/// and the standard `.lock().unwrap()` would cascade panics. The library's
/// mutexes guard caches and bookkeeping, so a panic in one caller need not
/// fail every later one; but what the panicking thread left half-written
/// must not be read as if it were whole. Two ways to take such a lock:
///
/// - [`lock_or_reset`](MutexExt::lock_or_reset), for a cache of values that
///   can be computed again (a memo keyed by object or font): a poisoned cache
///   is emptied, so nothing half-written is served and the entries are
///   rebuilt on demand. Use it for a pure memoisation cache that no other
///   state (a byte count, a "filled" flag, a promise that an answer once
///   given stays the same) depends on.
/// - [`lock_or_recover`](MutexExt::lock_or_recover), for state that cannot
///   be rebuilt (counters, logs, configuration, a document's own edits): the
///   state is kept as the panicking thread left it.
///
/// Either way the poisoning is reported once per call site with
/// `log::warn!`, and the poison flag is cleared, so a panic is visible in a
/// caller's logs rather than recovered from in silence.
pub(crate) trait MutexExt<T> {
    /// Lock the mutex, keeping its state if a panicking thread poisoned it.
    fn lock_or_recover(&self) -> CacheGuard<'_, T>;

    /// Lock a rebuildable cache, emptying it if a panicking thread poisoned
    /// it.
    fn lock_or_reset(&self) -> CacheGuard<'_, T>
    where
        T: Default;
}

/// A held lock taken through [`MutexExt`]. It reads as the guarded value.
///
/// Lock order (see `docs/ARCHITECTURE.md`): a document's `load_lock` is the
/// outermost lock and every lock taken through [`MutexExt`] is a leaf, so no
/// object may be loaded while one is held. Debug builds count the leaf locks
/// each thread holds, and taking the load lock with any of them held panics,
/// so a call site that breaks the order fails in tests instead of
/// deadlocking against another thread in production.
pub(crate) struct CacheGuard<'a, T> {
    guard: std::sync::MutexGuard<'a, T>,
}

#[cfg(debug_assertions)]
thread_local! {
    static HELD_LEAF_LOCKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many leaf locks this thread holds. Debug builds only: release builds
/// keep no count.
#[cfg(debug_assertions)]
pub(crate) fn held_leaf_locks() -> usize {
    HELD_LEAF_LOCKS.with(std::cell::Cell::get)
}

impl<'a, T> CacheGuard<'a, T> {
    fn new(guard: std::sync::MutexGuard<'a, T>) -> Self {
        #[cfg(debug_assertions)]
        HELD_LEAF_LOCKS.with(|n| n.set(n.get() + 1));
        Self { guard }
    }
}

impl<T> Drop for CacheGuard<'_, T> {
    fn drop(&mut self) {
        #[cfg(debug_assertions)]
        HELD_LEAF_LOCKS.with(|n| n.set(n.get().saturating_sub(1)));
    }
}

impl<T> std::ops::Deref for CacheGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.guard
    }
}

impl<T> std::ops::DerefMut for CacheGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.guard
    }
}

/// Fail loudly if this thread holds a leaf lock: called where an object is
/// about to be loaded (the lock order, `docs/ARCHITECTURE.md`). Debug builds
/// only. Inside the library's own unit tests it panics; elsewhere it prints
/// the message and aborts the process, so a page worker's `catch_unwind`
/// cannot swallow it and leave a test passing.
#[track_caller]
pub(crate) fn check_no_leaf_lock_held() {
    #[cfg(debug_assertions)]
    {
        let held = held_leaf_locks();
        if held != 0 {
            let msg = format!(
                "an object is loaded while a cache lock is held ({held} held, at {}; see the lock order in docs/ARCHITECTURE.md)",
                std::panic::Location::caller()
            );
            #[cfg(test)]
            panic!("{msg}");
            #[cfg(not(test))]
            {
                eprintln!("{msg}");
                std::process::abort();
            }
        }
    }
}

/// Lock a mutex a condition variable waits on (coordination, not a cache),
/// keeping its state if a panicking thread poisoned it. A condition variable
/// needs the standard guard, and its wait releases the lock, so this lock is
/// not counted as a leaf held across a load.
#[track_caller]
pub(crate) fn lock_for_wait<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    let site = std::panic::Location::caller();
    m.lock().unwrap_or_else(|poisoned| {
        report_poisoned(site, false);
        m.clear_poison();
        poisoned.into_inner()
    })
}

/// Report a poisoned lock once per call site.
fn report_poisoned(site: &'static std::panic::Location<'static>, reset: bool) {
    static REPORTED: Mutex<Vec<&'static std::panic::Location<'static>>> = Mutex::new(Vec::new());
    let first = {
        let mut reported = REPORTED.lock().unwrap_or_else(|p| p.into_inner());
        let first = !reported.contains(&site);
        if first {
            reported.push(site);
        }
        first
    };
    // Logged with `REPORTED` released, so a logger that takes a lock of its
    // own cannot wait on it.
    if first {
        log::warn!(
            "a lock at {site} was poisoned by a thread that panicked while holding it; {}",
            if reset {
                "its cache was emptied and is rebuilt on demand"
            } else {
                "its state was kept as that thread left it"
            }
        );
    }
}

impl<T> MutexExt<T> for Mutex<T> {
    #[track_caller]
    fn lock_or_recover(&self) -> CacheGuard<'_, T> {
        let site = std::panic::Location::caller();
        CacheGuard::new(self.lock().unwrap_or_else(|poisoned| {
            report_poisoned(site, false);
            self.clear_poison();
            poisoned.into_inner()
        }))
    }

    #[track_caller]
    fn lock_or_reset(&self) -> CacheGuard<'_, T>
    where
        T: Default,
    {
        let site = std::panic::Location::caller();
        CacheGuard::new(self.lock().unwrap_or_else(|poisoned| {
            report_poisoned(site, true);
            self.clear_poison();
            let mut guard = poisoned.into_inner();
            *guard = T::default();
            guard
        }))
    }
}

/// One byte budget shared by several caches.
///
/// Each cache that joins it reports the bytes it holds to `used`, and stamps
/// every use with a tick of the shared `clock`, so the uses of all the caches
/// are ordered on one timeline: the owner of the caches evicts the entry used
/// least recently among all of them until `used` fits `max` (see
/// [`BoundedEntryCache::oldest_use`] and [`BoundedEntryCache::evict_least_recent`]).
/// A cache keeps its own entry and byte bounds as well.
#[derive(Debug)]
pub(crate) struct SharedByteBudget {
    used: AtomicUsize,
    max: AtomicUsize,
    clock: AtomicU64,
}

impl SharedByteBudget {
    pub(crate) fn new(max: usize) -> Arc<Self> {
        Arc::new(Self {
            used: AtomicUsize::new(0),
            max: AtomicUsize::new(max),
            clock: AtomicU64::new(0),
        })
    }

    /// The bytes held by every cache that shares the budget.
    pub(crate) fn used(&self) -> usize {
        self.used.load(Ordering::Relaxed)
    }

    pub(crate) fn max(&self) -> usize {
        self.max.load(Ordering::Relaxed)
    }

    /// Set the budget, so a test can exercise it with a small document.
    #[cfg(test)]
    pub(crate) fn set_max(&self, max: usize) {
        self.max.store(max, Ordering::Relaxed);
    }

    /// Whether the caches hold more than the budget.
    pub(crate) fn exceeded(&self) -> bool {
        self.used() > self.max()
    }

    /// Count `bytes` more against the budget, for a holder that is not a
    /// [`BoundedEntryCache`].
    pub(crate) fn charge(&self, bytes: usize) {
        self.used.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Count `bytes` fewer: the inverse of [`Self::charge`]. Never below zero.
    pub(crate) fn release(&self, bytes: usize) {
        let mut held = self.used.load(Ordering::Relaxed);
        while let Err(now) = self.used.compare_exchange_weak(
            held,
            held.saturating_sub(bytes),
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            held = now;
        }
    }

    fn tick(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed) + 1
    }
}

/// Entry-count-bounded cache with LRU-style eviction.
///
/// Used for caches where estimating per-entry byte size is impractical
/// (e.g., `Vec<TextSpan>`, `Vec<PdfImage>`). On insert, when at capacity,
/// the least-recently-used entry is evicted. `get()` promotes the accessed
/// key to the most-recently-used position so hot entries survive eviction.
/// A hasher for the caches' keys: object numbers, page indices and hashes
/// the crate computed itself. The keyed default hasher cost a few percent of
/// reading a page, every glyph's character-map lookup hashing its key; this
/// one mixes a word at a time. It starts from a value drawn at random once a
/// process, so a file cannot choose object numbers that all land in one
/// bucket: the keys it controls are mixed with a seed it cannot know.
#[derive(Clone, Copy)]
pub(crate) struct KeyHasher(u64);

/// Builds [`KeyHasher`]s from the process's seed.
#[derive(Clone, Copy)]
pub(crate) struct SeededKeys(u64);

impl Default for SeededKeys {
    fn default() -> Self {
        static SEED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        Self(*SEED.get_or_init(|| {
            use std::hash::BuildHasher;
            std::collections::hash_map::RandomState::new().hash_one(0x5eed_u64)
        }))
    }
}

impl std::hash::BuildHasher for SeededKeys {
    type Hasher = KeyHasher;
    fn build_hasher(&self) -> KeyHasher {
        KeyHasher(self.0)
    }
}

impl std::hash::Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        // Folded so the high bits, which the mixing fills, reach the table's
        // low bits.
        self.0 ^ (self.0 >> 29)
    }
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(word));
        }
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
    fn write_u8(&mut self, n: u8) {
        self.write_u64(u64::from(n));
    }
    fn write_u16(&mut self, n: u16) {
        self.write_u64(u64::from(n));
    }
    fn write_i64(&mut self, n: i64) {
        self.write_u64(n as u64);
    }
    fn write_i32(&mut self, n: i32) {
        self.write_u64(u64::from(n as u32));
    }
}

type KeyMap<K, V> = HashMap<K, V, SeededKeys>;

pub(crate) struct BoundedEntryCache<K: Eq + std::hash::Hash + Copy, V> {
    /// Each value with the generation of its last use.
    map: KeyMap<K, (V, u64)>,
    /// Keys in the order they were used, each with the generation it was
    /// used at. A key used again is queued again; its older entries are
    /// stale (their generation is not the map's) and eviction skips them, so
    /// a hit costs no search of the queue.
    insertion_order: std::collections::VecDeque<(K, u64)>,
    generation: u64,
    max_entries: usize,
    /// Optional byte bound: the sizer estimates each value's heap use, and
    /// eviction runs until the total fits `max_bytes` as well as
    /// `max_entries`. An entry count alone is size-blind — a thousand small
    /// values and a thousand of twenty megabytes are the same count.
    sizer: Option<fn(&V) -> usize>,
    bytes: usize,
    max_bytes: usize,
    /// The budget this cache's bytes also count against, whose clock
    /// stamps its uses.
    shared: Option<Arc<SharedByteBudget>>,
}

impl<K: Eq + std::hash::Hash + Copy, V> BoundedEntryCache<K, V> {
    pub(crate) fn new(max_entries: usize) -> Self {
        Self {
            map: KeyMap::default(),
            insertion_order: std::collections::VecDeque::new(),
            generation: 0,
            max_entries,
            sizer: None,
            bytes: 0,
            max_bytes: usize::MAX,
            shared: None,
        }
    }

    /// A cache bounded by entries and by the bytes `sizer` reports for them.
    pub(crate) fn with_byte_budget(
        max_entries: usize,
        max_bytes: usize,
        sizer: fn(&V) -> usize,
    ) -> Self {
        Self {
            sizer: Some(sizer),
            max_bytes,
            ..Self::new(max_entries)
        }
    }

    /// The same cache, its bytes also counted against `budget` and its uses
    /// stamped by the budget's clock. The cache does not evict for the shared
    /// budget itself: the owner evicts across all the caches that share it.
    pub(crate) fn sharing(mut self, budget: &Arc<SharedByteBudget>) -> Self {
        self.shared = Some(Arc::clone(budget));
        self
    }

    fn size_of(&self, value: &V) -> usize {
        self.sizer.map_or(0, |f| f(value))
    }

    /// Change the bytes held by `added` and `removed`, here and in the
    /// shared budget.
    fn account(&mut self, added: usize, removed: usize) {
        self.bytes = self.bytes.saturating_sub(removed) + added;
        if let Some(shared) = &self.shared {
            shared.charge(added);
            shared.release(removed);
        }
    }

    /// Bytes retained by the values, as the sizer estimates them.
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    /// Mark `key` used now: queue it at the newest generation.
    fn touch(&mut self, key: K) -> u64 {
        self.generation = match &self.shared {
            Some(shared) => shared.tick(),
            None => self.generation + 1,
        };
        let generation = self.generation;
        self.insertion_order.push_back((key, generation));
        // Stale queue entries pile up under repeated hits; drop them once
        // they outnumber the live ones, keeping the queue in use order.
        if self.insertion_order.len() > 2 * self.map.len() + 16 {
            let map = &self.map;
            self.insertion_order
                .retain(|(k, g)| map.get(k).is_some_and(|(_, live)| live == g) || *g == generation);
        }
        generation
    }

    /// Whether an entry for `key` is kept; unlike [`Self::get`], not a use.
    pub(crate) fn contains_key(&self, key: &K) -> bool {
        self.map.contains_key(key)
    }

    pub(crate) fn get(&mut self, key: &K) -> Option<&V> {
        if self.map.contains_key(key) {
            let generation = self.touch(*key);
            if let Some(entry) = self.map.get_mut(key) {
                entry.1 = generation;
            }
        }
        self.map.get(key).map(|(v, _)| v)
    }

    pub(crate) fn insert(&mut self, key: K, value: V) {
        // On re-insert: replace value and promote to most-recently-used position
        // so LRU eviction order stays accurate.
        let size = self.size_of(&value);
        if self.map.contains_key(&key) {
            let generation = self.touch(key);
            if let Some(entry) = self.map.get_mut(&key) {
                let previous = std::mem::replace(entry, (value, generation));
                let previous_size = self.sizer.map_or(0, |f| f(&previous.0));
                self.account(size, previous_size);
            }
            self.evict_to_bytes();
            return;
        }
        // Evict oldest entries if at capacity
        while self.map.len() >= self.max_entries && !self.map.is_empty() {
            self.evict_oldest();
        }
        // The key is queued for eviction before its entry lands: a panic in
        // between leaves a queued key with no entry, which eviction skips,
        // rather than an entry no eviction can reach.
        let generation = self.touch(key);
        self.map.insert(key, (value, generation));
        self.account(size, 0);
        self.evict_to_bytes();
    }

    /// The keys of the entries kept.
    pub(crate) fn keys(&self) -> Vec<K> {
        self.map.keys().copied().collect()
    }

    /// Take `key`'s entry out of the cache.
    pub(crate) fn remove(&mut self, key: &K) -> Option<V> {
        let (value, _) = self.map.remove(key)?;
        let size = self.size_of(&value);
        self.account(0, size);
        Some(value)
    }

    /// When this cache's least recently used entry was used, on the clock of
    /// its shared budget; `None` when the cache is empty. Queue entries left
    /// stale by later uses are dropped on the way.
    pub(crate) fn oldest_use(&mut self) -> Option<u64> {
        while let Some(&(key, generation)) = self.insertion_order.front() {
            if self
                .map
                .get(&key)
                .is_some_and(|(_, live)| *live == generation)
            {
                return Some(generation);
            }
            self.insertion_order.pop_front();
        }
        None
    }

    /// Evict the least recently used entry, if its use is still `generation`
    /// (another thread may have used or evicted it since it was read with
    /// [`Self::oldest_use`]). Whether an entry was evicted.
    pub(crate) fn evict_least_recent(&mut self, generation: u64) -> bool {
        if self.oldest_use() != Some(generation) {
            return false;
        }
        self.evict_oldest();
        true
    }

    /// Remove the least recently used entry, skipping stale queue entries.
    fn evict_oldest(&mut self) {
        while let Some((old_key, generation)) = self.insertion_order.pop_front() {
            if self
                .map
                .get(&old_key)
                .is_some_and(|(_, live)| *live == generation)
            {
                if let Some((old, _)) = self.map.remove(&old_key) {
                    let size = self.size_of(&old);
                    self.account(0, size);
                }
                return;
            }
        }
    }

    fn evict_to_bytes(&mut self) {
        while self.bytes > self.max_bytes && !self.map.is_empty() {
            self.evict_oldest();
        }
    }

    pub(crate) fn clear(&mut self) {
        self.map.clear();
        self.insertion_order.clear();
        let held = self.bytes;
        self.account(0, held);
    }

    pub(crate) fn len(&self) -> usize {
        self.map.len()
    }
}

/// A cache whose least recently used entry can be found and evicted through
/// a trait object, so the owner of several caches of different types that
/// share one [`SharedByteBudget`] can evict across them.
pub(crate) trait BudgetMember {
    /// See [`BoundedEntryCache::oldest_use`]; `None` as well when the cache
    /// holds one entry, its newest, which the shared budget leaves: a page's
    /// result is read again by the next surface of the same page.
    fn oldest_use(&mut self) -> Option<u64>;
    /// See [`BoundedEntryCache::evict_least_recent`].
    fn evict_least_recent(&mut self, generation: u64) -> bool;
}

impl<K: Eq + std::hash::Hash + Copy, V> BudgetMember for BoundedEntryCache<K, V> {
    fn oldest_use(&mut self) -> Option<u64> {
        if self.len() <= 1 {
            return None;
        }
        BoundedEntryCache::oldest_use(self)
    }

    fn evict_least_recent(&mut self, generation: u64) -> bool {
        BoundedEntryCache::evict_least_recent(self, generation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lock taken through `MutexExt` is a leaf and is counted while its
    /// guard lives; a lock a condition variable waits on is not.
    #[test]
    #[cfg(debug_assertions)]
    fn test_a_leaf_lock_is_counted_while_held_and_a_wait_lock_is_not() {
        let a = Mutex::new(1);
        let b = Mutex::new(Vec::<u8>::new());
        let base = held_leaf_locks();
        {
            let _ga = a.lock_or_recover();
            assert_eq!(held_leaf_locks(), base + 1);
            {
                let _gb = b.lock_or_reset();
                assert_eq!(held_leaf_locks(), base + 2);
            }
            assert_eq!(held_leaf_locks(), base + 1);
        }
        assert_eq!(held_leaf_locks(), base);
        let w = Mutex::new(false);
        let _gw = lock_for_wait(&w);
        assert_eq!(held_leaf_locks(), base);
    }

    /// A mutex left poisoned by a thread that panicked while holding it,
    /// mid-way through an update of `value`.
    fn poisoned<T: Send + 'static>(value: T, half_write: fn(&mut T)) -> Arc<Mutex<T>> {
        let m = Arc::new(Mutex::new(value));
        let held = Arc::clone(&m);
        let _ = std::thread::spawn(move || {
            let mut g = held.lock().unwrap();
            half_write(&mut g);
            panic!("a writer panics mid-update");
        })
        .join();
        assert!(m.is_poisoned());
        m
    }

    #[test]
    fn test_a_recovered_lock_is_no_longer_poisoned() {
        let m = poisoned(vec![1u32], |v| v.push(2));
        assert_eq!(*m.lock_or_recover(), vec![1, 2], "the state is kept");
        assert!(!m.is_poisoned(), "recovering clears the poison, so it is reported once");
    }

    #[test]
    fn test_a_poisoned_cache_comes_back_empty_rather_than_half_written() {
        let m = poisoned(HashMap::from([(1u32, 10u32)]), |c| {
            c.insert(2, 20);
        });
        assert!(m.lock_or_reset().is_empty(), "a rebuildable cache is emptied");
        assert!(!m.is_poisoned());
        m.lock_or_reset().insert(3, 30);
        assert_eq!(m.lock_or_reset().len(), 1, "and works as a cache again");
    }

    #[test]
    fn byte_budget_evicts_the_oldest_until_the_total_fits() {
        let mut c: BoundedEntryCache<u32, Vec<u8>> =
            BoundedEntryCache::with_byte_budget(100, 10, |v| v.len());
        c.insert(1, vec![0; 4]);
        c.insert(2, vec![0; 4]);
        assert_eq!((c.len(), c.bytes()), (2, 8));
        c.insert(3, vec![0; 4]);
        assert_eq!((c.len(), c.bytes()), (2, 8), "the oldest went to make room");
        assert!(c.get(&1).is_none() && c.get(&3).is_some());
        c.insert(4, vec![0; 20]);
        assert_eq!(c.len(), 0, "a value over the whole budget cannot stay");
    }

    #[test]
    fn test_caches_sharing_a_budget_count_their_bytes_together() {
        let budget = SharedByteBudget::new(100);
        let mut a: BoundedEntryCache<u32, Vec<u8>> =
            BoundedEntryCache::with_byte_budget(100, 100, |v: &Vec<u8>| v.len()).sharing(&budget);
        let mut b: BoundedEntryCache<u32, Vec<u8>> =
            BoundedEntryCache::with_byte_budget(100, 100, |v: &Vec<u8>| v.len()).sharing(&budget);
        a.insert(1, vec![0; 30]);
        b.insert(1, vec![0; 50]);
        assert_eq!(budget.used(), 80);
        a.insert(1, vec![0; 10]);
        assert_eq!(budget.used(), 60, "a replaced value is counted once");
        assert_eq!(b.remove(&1).map(|v| v.len()), Some(50));
        assert_eq!(budget.used(), 10);
        a.clear();
        assert_eq!(budget.used(), 0);
        budget.charge(7);
        budget.release(9);
        assert_eq!(budget.used(), 0, "a release never goes below zero");
    }

    #[test]
    fn test_the_least_recent_use_is_found_across_caches() {
        let budget = SharedByteBudget::new(10);
        let mut a: BoundedEntryCache<u32, Vec<u8>> =
            BoundedEntryCache::with_byte_budget(100, 100, |v: &Vec<u8>| v.len()).sharing(&budget);
        let mut b: BoundedEntryCache<u32, Vec<u8>> =
            BoundedEntryCache::with_byte_budget(100, 100, |v: &Vec<u8>| v.len()).sharing(&budget);
        a.insert(1, vec![0; 4]);
        b.insert(1, vec![0; 4]);
        a.insert(2, vec![0; 4]);
        assert!(budget.exceeded(), "the caches do not evict for the shared budget themselves");
        // Using a's first entry again makes b's the oldest of all.
        assert!(a.get(&1).is_some());
        let (oldest_a, oldest_b) = (a.oldest_use().unwrap(), b.oldest_use().unwrap());
        assert!(oldest_b < oldest_a, "{oldest_b} {oldest_a}");
        assert!(!b.evict_least_recent(oldest_b + 1), "a stale use evicts nothing");
        assert!(b.evict_least_recent(oldest_b));
        assert_eq!((b.len(), budget.used()), (0, 8));
        assert!(!budget.exceeded());
        assert_eq!(a.oldest_use(), Some(oldest_a));
    }

    /// The cache answers as before with its seeded key hasher: every key
    /// found again, none confused with another, and two hashers of one
    /// process agree on a key.
    #[test]
    fn test_seeded_key_hasher_finds_every_key() {
        use std::hash::BuildHasher;
        let mut c = BoundedEntryCache::new(10_000);
        for k in 0..5_000u64 {
            c.insert(k * 4096, k);
        }
        for k in 0..5_000u64 {
            assert_eq!(c.get(&(k * 4096)), Some(&k));
        }
        assert_eq!(c.get(&1), None);
        let (a, b) = (SeededKeys::default(), SeededKeys::default());
        assert_eq!(a.hash_one(42u64), b.hash_one(42u64));
    }
}
