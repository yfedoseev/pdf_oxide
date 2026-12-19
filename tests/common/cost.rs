//! CPU time of the calling thread, for tests that bound the cost of work.
//!
//! A bound on wall-clock time fails on a loaded machine: the test is
//! descheduled, or shares cores with the other test binaries Cargo runs at
//! once, and the time it measures is the machine's, not the code's. The CPU
//! time of the thread that does the work is what the work cost, however long
//! the thread waited for a core.

use std::time::Duration;

/// CPU time the calling thread has used so far.
#[cfg(unix)]
pub fn thread_cpu() -> Duration {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid, writable `timespec` for the call's duration.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    assert_eq!(rc, 0, "the thread CPU clock is unavailable");
    Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32)
}

/// Without a per-thread CPU clock the elapsed time since the first call is
/// the best there is.
#[cfg(not(unix))]
pub fn thread_cpu() -> Duration {
    use std::sync::OnceLock;
    use std::time::Instant;
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed()
}

/// CPU time the whole process has used so far, for work that runs on worker
/// threads of its own, which the calling thread's clock does not see. Other
/// tests of the same binary running at once add to it.
#[cfg(unix)]
pub fn process_cpu() -> Duration {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid, writable `timespec` for the call's duration.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut ts) };
    assert_eq!(rc, 0, "the process CPU clock is unavailable");
    Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32)
}

#[cfg(not(unix))]
pub fn process_cpu() -> Duration {
    thread_cpu()
}

/// Runs `f` and returns its result with the CPU time the calling thread spent.
pub fn cpu_timed<T>(f: impl FnOnce() -> T) -> (T, Duration) {
    let start = thread_cpu();
    let out = f();
    (out, thread_cpu().saturating_sub(start))
}
