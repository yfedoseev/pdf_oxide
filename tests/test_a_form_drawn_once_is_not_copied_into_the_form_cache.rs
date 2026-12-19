//! A form XObject drawn once is read, not also copied into the cache that
//! replays repeated forms.
//!
//! Text read from a form is kept so a later draw of the same form, in the
//! same place and state, can replay it instead of reading the form again.
//! Every draw was recorded, spans and glyphs copied into that cache, though
//! a form drawn once is never replayed. Here each of five pages draws its own
//! form once; every run in the forms carries text of a length nothing else in
//! the file has, so each copy of a run's text allocates a block of exactly
//! that length. Reading a run makes some of those blocks however it is drawn
//! (the span, the page's assembly), so the count is compared with the same
//! runs drawn on the pages directly: the forms add no copy.
//!
//! A form drawn twice is still replayed the second time, with the same text
//! (`test_cached_form_spans_replay_as_executed.rs`).
//!
//! One test in this file: the allocator below counts the whole process.

mod common;

use pdf_oxide::PdfDocument;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct Counting;
static WATCHING: AtomicBool = AtomicBool::new(false);
static COPIES: AtomicUsize = AtomicUsize::new(0);
/// Length of every run's text inside the forms, chosen so no other block has it.
const RUN: usize = 1_511;
/// Runs in each form, one per line.
const RUNS: usize = 100;
const PAGES: usize = 5;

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

/// Text of exactly `RUN` bytes, distinct for each `page` and `line`, no spaces.
fn run_text(page: usize, line: usize) -> String {
    let head = format!("P{page}L{line:04}");
    let pad: String = "abcdefghij"
        .chars()
        .cycle()
        .take(RUN - head.len())
        .collect();
    head + &pad
}

const HEIGHT: usize = 60 + RUNS * 12;

/// Five pages; page `p` draws form `p` once. Each form has its own
/// `/Resources` and `RUNS` condensed lines. With `in_forms` false, each page
/// draws the same lines itself.
fn pdf(in_forms: bool) -> Vec<u8> {
    let kids: String = (0..PAGES).map(|p| format!("{} 0 R ", 10 + 3 * p)).collect();
    let mut objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, format!("<< /Type /Pages /Kids [{kids}] /Count {PAGES} >>").into_bytes()),
        (3, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ];
    for p in 0..PAGES {
        let id = (10 + 3 * p) as u32;
        let mut form = String::new();
        for line in 0..RUNS {
            let y = HEIGHT - 30 - line * 12;
            form.push_str(&format!("BT /F1 10 Tf 6 Tz 20 {y} Td ({}) Tj ET\n", run_text(p, line)));
        }
        if !in_forms {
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
            objects.push((id + 1, 0, common::stream_body("", form.as_bytes())));
            continue;
        }
        objects.push((
            id,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 {HEIGHT}] /Contents {} 0 R \
                 /Resources << /XObject << /Fm {} 0 R >> >> >>",
                id + 1,
                id + 2
            )
            .into_bytes(),
        ));
        objects.push((id + 1, 0, common::stream_body("", b"q /Fm Do Q")));
        objects.push((
            id + 2,
            0,
            common::stream_body(
                &format!(
                    "/Type /XObject /Subtype /Form /BBox [0 0 612 {HEIGHT}] \
                     /Resources << /Font << /F1 3 0 R >> >>"
                ),
                form.as_bytes(),
            ),
        ));
    }
    common::build_pdf_from_objects(&objects)
}

/// Blocks the size of a run's text allocated while every page of
/// `pdf(in_forms)` is read.
fn copies_reading(in_forms: bool) -> usize {
    let doc = PdfDocument::from_bytes(pdf(in_forms)).unwrap();
    COPIES.store(0, Ordering::Relaxed);
    WATCHING.store(true, Ordering::Relaxed);
    let texts: Vec<String> = (0..PAGES).map(|p| doc.extract_text(p).unwrap()).collect();
    WATCHING.store(false, Ordering::Relaxed);
    let copies = COPIES.load(Ordering::Relaxed);
    for (p, text) in texts.iter().enumerate() {
        assert!(text.contains(&run_text(p, RUNS / 2)), "page {p}: {text}");
    }
    copies
}

#[test]
fn test_forms_each_drawn_once_are_read_without_a_copy_for_replay() {
    let in_forms = copies_reading(true);
    let direct = copies_reading(false);
    let runs = PAGES * RUNS;
    assert!(
        in_forms <= direct,
        "reading {runs} runs, each in a form drawn once, allocated {in_forms} blocks the size of \
         a run's text, {direct} with the runs drawn on the pages: a form drawn once is copied \
         into the replay cache"
    );
}
