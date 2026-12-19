//! Rendering deeply nested clips holds a bounded number of clip masks.
//!
//! Each `q … W n` level keeps its own page-sized clip mask so that `Q` can
//! restore the enclosing one (§8.4.4). A stream nesting thousands of such
//! levels therefore held thousands of page-sized masks at once. Past a fixed
//! depth, a new clip now shares one empty mask — nothing deeper is painted,
//! which is reported — instead of allocating another.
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

/// A 612 × 792 page nesting `depth` levels of `q` and a clip, each a little
/// smaller, then a fill.
fn nested_clips(depth: usize) -> Vec<u8> {
    let clips: String = (0..depth)
        .map(|i| format!("q {} {} 400 400 re W n\n", i % 100, i % 100))
        .collect();
    let content = format!("{clips}0 0 1 rg 0 0 612 792 re f\n{}", "Q\n".repeat(depth));
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_deeply_nested_clips_hold_bounded_memory() {
    // One mask at 72 dpi is 612 × 792 bytes, about 0.5 MB; two thousand
    // levels held about a gigabyte.
    let doc = PdfDocument::from_bytes(nested_clips(2_000)).expect("open");
    let before = HELD.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    render_page(&doc, 0, &RenderOptions::with_dpi(72)).expect("renders");
    let grew = PEAK.load(Ordering::Relaxed) - before;
    assert!(grew < 200 * 1024 * 1024, "rendering held {grew} bytes at once");
}
