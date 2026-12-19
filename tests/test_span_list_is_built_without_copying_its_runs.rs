//! Building a page's span list keeps each run's text where it was made: the
//! duplicate check compares the texts in place instead of copying each one.
//!
//! The page shows 400 runs, one per line, each with its own text of the same
//! length, a length nothing else on the page has. Every copy of a run's text
//! allocates a block of exactly that length, and those blocks are counted
//! while the page's spans are read. Two per run remain by design: the content
//! parser's operand (the string as the stream writes it) and the spans the
//! call returns, its own. The duplicate check copied every text twice more,
//! once to remember the last run and once as a map key, whether or not the
//! run repeats an earlier one.
//!
//! One test in this file: the allocator below counts the whole process.

use pdf_oxide::PdfDocument;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct Counting;
static WATCHING: AtomicBool = AtomicBool::new(false);
static TEXT_COPIES: AtomicUsize = AtomicUsize::new(0);
/// Every run's text is this long, and no other block on the page is.
const TEXT: usize = 41;
const RUNS: usize = 400;

fn note(size: usize) {
    if !WATCHING.load(Ordering::Relaxed) {
        return;
    }
    if size == TEXT {
        TEXT_COPIES.fetch_add(1, Ordering::Relaxed);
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

/// Run `k`'s text: `TEXT` letters, different for every run.
fn run_text(k: usize) -> String {
    let mut s = format!("line {k:04} of the page");
    let fill = b"abcdefghijklmnopqrstuvwxyz";
    let mut i = k;
    while s.len() < TEXT {
        s.push(fill[i % fill.len()] as char);
        i = i / 3 + 7;
    }
    s
}

fn pdf() -> Vec<u8> {
    let mut content = String::from("BT /F1 1.5 Tf 1.75 TL 20 780 Td\n");
    for k in 0..RUNS {
        content.push_str(&format!("({}) Tj T*\n", run_text(k)));
    }
    content.push_str("ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>".to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_reading_a_page_of_400_runs_does_not_copy_their_texts() {
    assert_eq!(run_text(7).len(), TEXT);
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    TEXT_COPIES.store(0, Ordering::Relaxed);
    WATCHING.store(true, Ordering::Relaxed);
    let spans = doc.extract_spans(0).unwrap();
    WATCHING.store(false, Ordering::Relaxed);
    let copies = TEXT_COPIES.load(Ordering::Relaxed);
    eprintln!("text copies {copies} for {RUNS} runs");

    let read: Vec<&str> = spans.iter().map(|s| s.text.trim()).collect();
    for k in [0, 199, RUNS - 1] {
        assert!(read.contains(&run_text(k).as_str()), "run {k} read: {read:?}");
    }
    assert!(
        copies <= 2 * RUNS,
        "{copies} copies of the run texts for {RUNS} runs: each run's text is copied \
         more than once on its way to the span list"
    );
}
