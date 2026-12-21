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
