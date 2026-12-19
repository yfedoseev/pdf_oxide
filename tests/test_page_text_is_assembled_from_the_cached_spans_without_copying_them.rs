//! Assembling a page's text from its cached spans takes one working copy of
//! them, where the assembly starts reordering; it does not copy the page's
//! span list for the layout tables, nor each span it emits.
//!
//! (The working copy itself goes with a compact internal span type that the
//! passes read by index; until then one copy per span is the floor.)
//!
//! The spans of a page are extracted once and kept. Text, Markdown and HTML
//! are then assembled from that list, and each assembly took a whole copy of
//! it, every span's text included, before any pass had changed anything.
//! Each span here carries text of a length nothing else in the file has, so a
//! copy of a span's text allocates a block of exactly that length; the blocks
//! are counted while the page is assembled a second time from the kept spans
//! (other options, so the kept text does not answer).
//!
//! One test in this file: the allocator below counts the whole process.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct Counting;
static WATCHING: AtomicBool = AtomicBool::new(false);
static COPIES: AtomicUsize = AtomicUsize::new(0);
/// Length of every run's text, chosen so no other block has it.
const RUN: usize = 1_021;
/// Runs on the page, one per line.
const RUNS: usize = 300;

fn note(size: usize) {
    if size == RUN && WATCHING.load(Ordering::Relaxed) {
        COPIES.fetch_add(1, Ordering::Relaxed);
    }
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) }
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        note(size);
        unsafe { System.realloc(p, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Text of exactly `RUN` bytes, distinct for each `line`, with no spaces.
fn run_text(line: usize) -> String {
    let head = format!("L{line:04}");
    let pad: String = "abcdefghij"
        .chars()
        .cycle()
        .take(RUN - head.len())
        .collect();
    head + &pad
}

/// One page with `RUNS` lines, each one run of `run_text`, condensed so a line
/// fits the page width.
fn pdf() -> Vec<u8> {
    let height = 40 + RUNS * 12;
    let mut content = String::new();
    for line in 0..RUNS {
        let y = height - 30 - line * 12;
        content.push_str(&format!("BT /F1 10 Tf 10 Tz 20 {y} Td ({}) Tj ET\n", run_text(line)));
    }
    common::build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 {height}] /Contents 4 0 R \
                 /Resources << /Font << /F1 5 0 R >> >> >>"
            )
            .into_bytes(),
        ),
        (4, 0, common::stream_body("", content.as_bytes())),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ])
}

#[test]
fn test_assembling_a_page_again_from_its_kept_spans_copies_no_span_text() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let first = doc.extract_text(0).unwrap();
    assert!(first.contains(&run_text(0)) && first.contains(&run_text(RUNS - 1)), "{first}");
    let other = ConversionOptions {
        extract_tables: false,
        ..Default::default()
    };
    COPIES.store(0, Ordering::Relaxed);
    WATCHING.store(true, Ordering::Relaxed);
    let again = doc.extract_text_with_options(0, &other).unwrap();
    WATCHING.store(false, Ordering::Relaxed);
    let copies = COPIES.load(Ordering::Relaxed);
    assert!(again.contains(&run_text(RUNS / 2)), "{again}");
    assert!(
        copies <= RUNS,
        "assembling the page again from its {RUNS} kept spans allocated {copies} blocks the \
         size of a span's text, more than one working copy: the span list is copied more \
         than once"
    );
}
