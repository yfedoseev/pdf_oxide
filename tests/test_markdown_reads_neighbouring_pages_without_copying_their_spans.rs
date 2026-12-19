//! Deciding whether a lone number at the foot of a page is its page number
//! reads the pages beside it; it does not copy them.
//!
//! With running heads stripped, Markdown keeps a bare number at the foot of a
//! page unless the page before shows one less, or the page after one more.
//! Each look took a whole copy of the neighbouring page's span list. The
//! runs of the neighbouring pages here carry text of a length nothing else in
//! the file has, and the page converted has runs of another length, so a
//! block of the neighbours' length is a copy of a neighbour's span text; the
//! blocks are counted while the middle page is converted. Other passes read
//! the neighbouring pages too (the running heads and feet), so the count is
//! compared with the same document whose middle page has no number at its
//! foot: the look at the neighbours adds no copy.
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
/// Length of every run's text on the first and last page, chosen so no other
/// block has it.
const NEIGHBOUR_RUN: usize = 1_013;
/// Length of every run's text on the middle page.
const MIDDLE_RUN: usize = 1_019;
/// Runs on each page, one per line, above the page number.
const RUNS: usize = 120;

fn note(size: usize) {
    if size == NEIGHBOUR_RUN && WATCHING.load(Ordering::Relaxed) {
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

/// Text of exactly `len` bytes, distinct for each `page` and `line`, no spaces.
fn run_text(page: usize, line: usize, len: usize) -> String {
    let head = format!("P{page}L{line:04}");
    let pad: String = "abcdefghij"
        .chars()
        .cycle()
        .take(len - head.len())
        .collect();
    head + &pad
}

const HEIGHT: usize = 60 + RUNS * 12;

/// A page's content: `RUNS` condensed lines of text, then its label centred
/// at the foot: its number, or for the middle page `middle`.
fn page_content(page: usize, middle: &str) -> String {
    let len = if page == 1 { MIDDLE_RUN } else { NEIGHBOUR_RUN };
    let mut content = String::new();
    for line in 0..RUNS {
        let y = HEIGHT - 30 - line * 12;
        let text = run_text(page, line, len);
        content.push_str(&format!("BT /F1 10 Tf 10 Tz 20 {y} Td ({text}) Tj ET\n"));
    }
    let label = if page == 1 {
        middle.to_string()
    } else {
        (page + 1).to_string()
    };
    content.push_str(&format!("BT /F1 10 Tf 300 20 Td ({label}) Tj ET\n"));
    content
}

fn pdf(middle: &str) -> Vec<u8> {
    let mut objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [4 0 R 6 0 R 8 0 R] /Count 3 >>".to_vec()),
        (3, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ];
    for page in 0..3u32 {
        let id = 4 + 2 * page;
        objects.push((
            id,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 {HEIGHT}] /Contents {} 0 R \
                 /Resources << /Font << /F1 3 0 R >> >> >>",
                id + 1
            )
            .into_bytes(),
        ));
        objects.push((
            id + 1,
            0,
            common::stream_body("", page_content(page as usize, middle).as_bytes()),
        ));
    }
    common::build_pdf_from_objects(&objects)
}

/// Blocks the size of a neighbouring page's span text allocated while the
/// middle page of `pdf(middle)` is converted, after every page was read.
fn copies_converting(middle: &str) -> usize {
    let doc = PdfDocument::from_bytes(pdf(middle)).unwrap();
    // Read every page first, so their spans are kept and the page-number look
    // is allowed (a page read alone reads no other page).
    for page in 0..3 {
        let text = doc.extract_text(page).unwrap();
        assert!(text.contains(&run_text(
            page,
            0,
            if page == 1 { MIDDLE_RUN } else { NEIGHBOUR_RUN }
        )));
    }
    let options = ConversionOptions {
        strip_running_headers_footers: true,
        ..Default::default()
    };
    COPIES.store(0, Ordering::Relaxed);
    WATCHING.store(true, Ordering::Relaxed);
    let markdown = doc.to_markdown(1, &options).unwrap();
    WATCHING.store(false, Ordering::Relaxed);
    let copies = COPIES.load(Ordering::Relaxed);
    assert!(markdown.contains(&run_text(1, RUNS / 2, MIDDLE_RUN)), "{markdown}");
    copies
}

#[test]
fn test_markdown_of_a_page_copies_no_span_text_of_the_pages_beside_it() {
    let with_number = copies_converting("2");
    let without = copies_converting("x");
    assert!(
        with_number <= without,
        "converting the middle page allocated {with_number} blocks the size of a neighbouring \
         page's span text, {without} without a page number at its foot ({RUNS} runs on each \
         neighbour): the pages beside it are copied to decide its page number"
    );
}
