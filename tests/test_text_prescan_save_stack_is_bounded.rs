//! The text prescan's record of saved graphics states is bounded.
//!
//! Prescanning a content stream over 256 KB follows `q`/`Q` to know the
//! transformation in force at each text region, and kept one saved state per
//! `q` with no limit: a stream that is nothing but `q`, which compresses to
//! almost nothing, held a state for every two bytes. The saved states are now
//! capped, deeper `q`s only counted, so their `Q`s still pair up.

use pdf_oxide::content::parse_and_execute_text_only;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The system allocator, recording the most bytes held at once.
struct Peak;

static HELD: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Peak {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = HELD.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        HELD.fetch_sub(layout.size(), Ordering::Relaxed);
    }
}

#[global_allocator]
static ALLOCATOR: Peak = Peak;

#[test]
fn test_a_stream_of_saves_holds_bounded_state() {
    // Two million `q`, then one text object: 4 MB.
    let mut data = "q ".repeat(2_000_000).into_bytes();
    data.extend_from_slice(b"BT (x) Tj ET\n");

    let before = HELD.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let _ = parse_and_execute_text_only(&data, |_| Ok(()));
    let grew = PEAK.load(Ordering::Relaxed) - before;

    // Two copies of the stream is generous; a state per `q` is ~100 MB more.
    assert!(
        grew < 3 * data.len(),
        "the prescan held {grew} bytes for a {} byte stream",
        data.len()
    );
}
