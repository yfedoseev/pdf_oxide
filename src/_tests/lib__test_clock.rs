use std::time::Duration;

/// CPU time the calling thread has used so far.
#[cfg(unix)]
pub(crate) fn thread_cpu() -> Duration {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid, writable `timespec` for the call's duration.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    assert_eq!(rc, 0, "the thread CPU clock is unavailable");
    Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32)
}

/// CPU time the calling thread has used so far: the cycles Windows counted for
/// it, at the rate the processor counts them. `GetThreadTimes` advances in
/// steps of a timer tick (about 16 ms), longer than much of what is measured.
#[cfg(windows)]
pub(crate) fn thread_cpu() -> Duration {
    let rate = cycles_per_second();
    Duration::from_secs_f64(thread_cycles() as f64 / rate)
}

#[cfg(windows)]
fn thread_cycles() -> u64 {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThread() -> *mut c_void;
        fn QueryThreadCycleTime(thread: *mut c_void, cycles: *mut u64) -> i32;
    }
    let mut cycles = 0u64;
    // SAFETY: the pseudo-handle of the calling thread is always valid, and
    // `cycles` is a valid, writable `u64` for the call's duration.
    let ok = unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut cycles) };
    assert_ne!(ok, 0, "the thread cycle counter is unavailable");
    cycles
}

/// The rate of the cycle counter. A thread that loses its core while spinning
/// counts too few cycles for the time that passed, never too many, so the
/// highest of several rates is the counter's own.
#[cfg(windows)]
pub(crate) fn cycles_per_second() -> f64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static RATE: OnceLock<f64> = OnceLock::new();
    *RATE.get_or_init(|| {
        (0..8)
            .map(|_| {
                let (start, cycles) = (Instant::now(), thread_cycles());
                while start.elapsed() < Duration::from_millis(2) {
                    std::hint::spin_loop();
                }
                let counted = thread_cycles() - cycles;
                counted as f64 / start.elapsed().as_secs_f64()
            })
            .fold(1.0, f64::max)
    })
}

/// Without a per-thread CPU clock, the time since the first call.
#[cfg(not(any(unix, windows)))]
pub(crate) fn thread_cpu() -> Duration {
    use std::sync::OnceLock;
    use std::time::Instant;
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed()
}
