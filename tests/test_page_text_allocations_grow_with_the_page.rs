//! A page's text is assembled from its runs with allocations that grow with
//! the page, not faster: lines, words and the strings joining them are
//! built once each. Counted with a global allocator of this test binary's
//! own, over `extract_text` on pages of 50 and 400 lines.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Counts the allocations made while counting is on.
struct Counting;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// One untagged page, tall enough for 400 lines, of `lines` lines of six
/// words, each word its own run.
fn page_of_lines(lines: usize) -> Vec<u8> {
    let mut content = String::new();
    for i in 0..lines {
        let y = 5_960.0 - 12.0 * i as f32;
        for (k, word) in ["one", "line", "of", "the", "page", "here"]
            .iter()
            .enumerate()
        {
            content.push_str(&format!("BT /F1 10 Tf {} {y:.2} Td ({word}) Tj ET\n", 72 + 40 * k));
        }
    }
    let objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 6000] \
              /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ];
    common::build_pdf_from_objects(&objects)
}

/// The allocations `extract_text` makes on a page of `lines` lines, the page
/// opened (and its runs read) beforehand; with the glyphs on the page.
fn text_allocations(lines: usize) -> (usize, usize) {
    let doc = PdfDocument::from_bytes(page_of_lines(lines)).expect("open");
    let glyphs: usize = doc
        .extract_spans(0)
        .expect("runs")
        .iter()
        .map(|s| s.text.chars().count())
        .sum();
    ALLOCATIONS.store(0, Ordering::Relaxed);
    COUNTING.store(true, Ordering::Relaxed);
    let text = doc.extract_text(0).expect("text");
    COUNTING.store(false, Ordering::Relaxed);
    assert!(text.contains("one line of the page here"), "the page is read: {text:.200}");
    (ALLOCATIONS.load(Ordering::Relaxed), glyphs)
}

#[test]
fn test_page_text_allocations_grow_with_the_page() {
    // A first read sets up what every read shares (font tables, caches):
    // not charged to either page.
    let _ = text_allocations(10);
    let (small, small_glyphs) = text_allocations(50);
    let (large, large_glyphs) = text_allocations(400);
    eprintln!(
        "allocations: 50 lines {small} ({:.2} per glyph), 400 lines {large} ({:.2} per glyph)",
        small as f64 / small_glyphs.max(1) as f64,
        large as f64 / large_glyphs.max(1) as f64
    );
    // Measured on this page shape: each doubling of the page costs about
    // 2.2x the allocations (11.6 per glyph at 50 lines, 14.5 at 400, 16.0 at
    // 800) — the reading order re-sorts the runs at every level of its
    // cuts, n log n a level over log n levels, not a term in the square of
    // the page. The bounds hold that shape and the per-glyph budget.
    //
    // The budget was 16 a glyph. The column detector now goes on past a
    // second corridor to ask whether the strip beside it is a column (so a
    // table in one column of a two-column page is no third column), and on
    // this page of six word columns aligned down 400 lines it classifies
    // those strips once per question: 19.1 a glyph at 400 lines, 15.5 with
    // the old early exit restored, the 50-to-400 ratio unchanged. The budget
    // is 20 until those classifications are shared, which brings it back.
    assert!(
        large <= 11 * small,
        "50 lines made {small} allocations, 400 lines made {large}: faster than the reading \
         order's cuts grow"
    );
    assert!(
        large <= 20 * large_glyphs,
        "{large} allocations for {large_glyphs} glyphs: more than 20 a glyph"
    );
}
