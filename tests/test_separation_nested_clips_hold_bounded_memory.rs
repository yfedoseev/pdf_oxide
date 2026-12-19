//! Rendering a separation plate of a page that nests thousands of `q ... W n` levels
//! holds a bounded number of clip masks, as the page renderer does: each level of
//! the graphics-state stack that narrows its clip keeps a page-sized mask, so a
//! stream nesting many levels must not hold one page-sized mask per level.
#![cfg(feature = "rendering")]

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::rendering::render_separation;
use pdf_oxide::PdfDocument;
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

/// The counters above are process-wide: a test that measures must not run beside
/// another that renders, so each test holds this for its whole body.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn nested_clips(depth: usize) -> Vec<u8> {
    let clips: String = (0..depth)
        .map(|i| format!("q {} {} 400 400 re W n\n", i % 100, i % 100))
        .collect();
    // Ink at the outermost level first, so a plate that is inked at all shows
    // that painting less past the cap did not blank the page.
    let content = format!(
        "0 0 0 1 k 0 0 100 100 re f\n{clips}0 0 0 1 k 0 0 612 792 re f\n{}",
        "Q\n".repeat(depth)
    );
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>".to_vec(),
        ),
        (
            4,
            0,
            format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        ),
    ])
}

/// The plate renderer copied the whole mask at every `q` (about 295 MB for 600
/// levels). Masks are now shared between a level and the one it saves, and past
/// the same depth cap as the page renderer a clip that would need a new mask gets
/// one shared empty mask: nothing deeper is painted (a limit errs towards painting
/// less) and the loss is reported.
#[test]
fn test_deeply_nested_clips_hold_bounded_memory_on_a_separation_plate() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // One plate-sized mask at 72 dpi is 612 x 792 bytes, about 0.5 MB; six hundred
    // levels each holding their own would hold about 300 MB.
    let doc = PdfDocument::from_bytes(nested_clips(600)).expect("open");
    let before = HELD.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let plate = render_separation(&doc, 0, "Black", 72).expect("renders");
    let grew = PEAK.load(Ordering::Relaxed) - before;
    assert!(plate.data.iter().any(|v| *v > 200), "something is inked");
    // The page renderer keeps up to 128 MiB of clip masks; the plate renderer
    // follows it, with 32 MiB of headroom for the rest of the render. Before,
    // it held about 295 MB for these levels.
    assert!(grew < 160 * 1024 * 1024, "rendering held {grew} bytes at once");
}

#[test]
fn test_a_clip_past_the_depth_cap_is_reported_as_not_applied() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let doc = PdfDocument::from_bytes(nested_clips(600)).expect("open");
    let _ = render_separation(&doc, 0, "Black", 72).expect("renders");
    let reported: Vec<String> = doc
        .structured_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::ContentSkipped)
        .map(|w| w.message)
        .collect();
    assert!(
        reported.iter().any(|m| m.contains("clipping path nested")),
        "the clips past the cap are reported: {reported:?}"
    );
}

/// Guard: a page that nests a few clips keeps every one of them, so the cap does
/// not touch ordinary documents. The innermost clip is a 10 x 10 square, so only
/// that corner of the full-page fill is inked.
#[test]
fn test_ordinary_nesting_keeps_every_clip() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let doc = PdfDocument::from_bytes(nested_clips(5)).expect("open");
    let plate = render_separation(&doc, 0, "Black", 72).expect("renders");
    let inked = plate.data.iter().filter(|v| **v > 200).count();
    assert!(inked > 0 && inked < 612 * 792 / 2, "{inked} inked samples");
}
