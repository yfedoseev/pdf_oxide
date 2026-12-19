//! Saving the graphics state does not copy a long dash array once per save.
//!
//! Input: one page that sets a dash array of 10,001 entries (`[1 1 … 1] 0 d`,
//! an odd count, which §8.4.3.6 repeats to an even one) and then nests 2,000
//! `q` before the matching `Q`s. Nothing is painted.
//!
//! Expected: rendering the page holds memory bounded independently of the
//! product of nesting depth and dash length — the saved states share the one
//! dash array, or a dash array past an implementation limit is refused as a
//! solid line with a warning, or the nesting is capped. A full copy of the
//! state per `q` holds 2,000 copies of an 80 KB array, about 160 MB, and the
//! same few kilobytes of content with a million `q` exhaust memory.
//!
//! ISO 32000-1:2008 §8.4.2: `q` pushes a copy of the graphics state; the
//! standard does not require each copy to own its dash array. Annex C.2,
//! Table C.1, lists `q`/`Q` nesting among the limits an implementation may
//! impose, and Annex C.1 makes exceeding a limit an error rather than
//! unbounded allocation.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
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

/// Entries in the dash array: odd, so it is repeated to 20,002.
const DASH_ENTRIES: usize = 10_001;
/// Nested saves after the dash is set.
const SAVES: usize = 2_000;

fn pdf(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn page() -> Vec<u8> {
    let mut content = String::from("[");
    content.push_str(&"1 ".repeat(DASH_ENTRIES));
    content.push_str("] 0 d\n");
    content.push_str(&"q\n".repeat(SAVES));
    content.push_str(&"Q\n".repeat(SAVES));
    pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 50 50] /Contents 4 0 R >>".to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
    ])
}

#[test]
fn test_nested_saves_hold_bounded_memory() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let before = HELD.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    render_page(&doc, 0, &RenderOptions::with_dpi(72)).expect("renders");
    let grew = PEAK.load(Ordering::Relaxed).saturating_sub(before);
    assert!(
        grew < 48 * 1024 * 1024,
        "rendering {SAVES} nested saves under a {DASH_ENTRIES}-entry dash array held \
         {grew} bytes at once; one copy of the array is about 80 KB"
    );
}
