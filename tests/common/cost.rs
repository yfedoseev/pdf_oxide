//! CPU time of the calling thread, for tests that bound the cost of work.
//!
//! A bound on wall-clock time fails on a loaded machine: the test is
//! descheduled, or shares cores with the other test binaries Cargo runs at
//! once, and the time it measures is the machine's, not the code's. The CPU
//! time of the thread that does the work is what the work cost, however long
//! the thread waited for a core.

use std::time::Duration;

// The library's own unit tests measure with the same clock.
#[path = "../../src/_tests/lib__test_clock.rs"]
mod clock;
pub(crate) use clock::thread_cpu;

/// The least cost of a small and of a large input. The two alternate, so a
/// busy stretch of the machine slows both, and the least of each is the
/// measurement disturbed least: a single sample of either can be several times
/// what the work costs.
pub fn least_costs(
    mut small: impl FnMut() -> Duration,
    mut large: impl FnMut() -> Duration,
) -> (Duration, Duration) {
    let (mut least_small, mut least_large) = (Duration::MAX, Duration::MAX);
    let mut spent = Duration::ZERO;
    for round in 0..5 {
        // Work of seconds is disturbed little: two rounds of it do.
        if round >= 2 && spent > Duration::from_secs(5) {
            break;
        }
        let (s, l) = (small(), large());
        spent += s + l;
        least_small = least_small.min(s);
        least_large = least_large.min(l);
    }
    (least_small, least_large)
}

/// Fails unless `times` the input costs about `times` as much.
///
/// Linear work costs `times` as much and quadratic work `times` squared. The
/// bound lies halfway between them as factors, at `times` to the power 1.5: at
/// sixteen times the input, a bound of 64 is four times what linear work costs
/// and a quarter of what quadratic work does. Neither a busy machine nor a
/// coverage build, which slows some code more than other code, moves a
/// measurement that far. Below the square root of `times` the measurement is
/// not of the work: it ran on another thread, or a cap ended it early.
#[track_caller]
pub fn assert_linear(times: u32, small: impl FnMut() -> Duration, large: impl FnMut() -> Duration) {
    let (small, large) = least_costs(small, large);
    let ratio = large.as_secs_f64() / small.as_secs_f64().max(1e-6);
    let times = f64::from(times);
    eprintln!("{times} times the input: {small:?}, then {large:?}, ratio {ratio:.1}");
    assert!(
        ratio < times.powf(1.5),
        "{times} times the input took {ratio:.1} times as long ({small:?}, then {large:?}): \
         more than linear growth"
    );
    assert!(
        ratio > times.sqrt(),
        "{times} times the input took only {ratio:.1} times as long ({small:?}, then \
         {large:?}): the work is not what was measured"
    );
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

#[cfg(windows)]
pub fn process_cpu() -> Duration {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn QueryProcessCycleTime(process: *mut c_void, cycles: *mut u64) -> i32;
    }
    let rate = clock::cycles_per_second();
    let mut cycles = 0u64;
    // SAFETY: the pseudo-handle of the calling process is always valid, and
    // `cycles` is a valid, writable `u64` for the call's duration.
    let ok = unsafe { QueryProcessCycleTime(GetCurrentProcess(), &mut cycles) };
    assert_ne!(ok, 0, "the process cycle counter is unavailable");
    Duration::from_secs_f64(cycles as f64 / rate)
}

#[cfg(not(any(unix, windows)))]
pub fn process_cpu() -> Duration {
    thread_cpu()
}

/// Runs `f` and returns its result with the CPU time the calling thread spent.
pub fn cpu_timed<T>(f: impl FnOnce() -> T) -> (T, Duration) {
    let start = thread_cpu();
    let out = f();
    (out, thread_cpu().saturating_sub(start))
}
