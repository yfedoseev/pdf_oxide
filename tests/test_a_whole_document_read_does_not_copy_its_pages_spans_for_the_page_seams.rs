//! Reading a whole document to text does not copy each page's spans to look
//! across the page breaks.
//!
//! A whole-document read decides at each page break whether the body text
//! runs on (a sentence cut by the break joins the next page). For that it took
//! a deep copy of every page's span list, text included, though the test reads
//! only each run's text, box and size; the copies made a whole-document read
//! cost more than reading its pages one at a time.
//!
//! Every run's text here has a length nothing else in the file has, so a block
//! of that length is a copy of a run's text. The whole-document read may make
//! no more such copies than reading each page on its own does.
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
const RUN: usize = 1_009;
const RUNS: usize = 40;
const PAGES: usize = 4;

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

/// Text of exactly `RUN` bytes, distinct for each page and line, no spaces.
fn run_text(page: usize, line: usize) -> String {
    let head = format!("P{page}L{line:03}");
    let pad: String = "abcdefghij"
        .chars()
        .cycle()
        .take(RUN - head.len())
        .collect();
    head + &pad
}

/// `PAGES` pages of `RUNS` condensed lines each.
fn document() -> Vec<u8> {
    let height = 60 + RUNS * 12;
    let mut objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ];
    let mut kids = String::new();
    for p in 0..PAGES {
        let (page_id, content_id) = (4 + 2 * p as u32, 5 + 2 * p as u32);
        kids.push_str(&format!("{page_id} 0 R "));
        let mut content = String::new();
        for l in 0..RUNS {
            // 1 pt type squeezed to 2 % width: a run of a thousand letters
            // fits a line of the page.
            content.push_str(&format!(
                "BT /F1 1 Tf 2 Tz 20 {} Td ({}) Tj ET\n",
                height - 30 - 12 * l,
                run_text(p, l)
            ));
        }
        objects.push((
            page_id,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 {height}] \
                 /Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
            )
            .into_bytes(),
        ));
        objects.push((content_id, 0, common::stream_body("", content.as_bytes())));
    }
    objects.push((2, 0, format!("<< /Type /Pages /Kids [{kids}] /Count {PAGES} >>").into_bytes()));
    common::build_pdf_from_objects(&objects)
}

/// Copies of a run's text made by `read` on a freshly opened document.
fn copies(read: impl Fn(&PdfDocument)) -> usize {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    COPIES.store(0, Ordering::Relaxed);
    WATCHING.store(true, Ordering::Relaxed);
    read(&doc);
    WATCHING.store(false, Ordering::Relaxed);
    COPIES.load(Ordering::Relaxed)
}

#[test]
fn test_a_whole_document_read_copies_its_runs_no_more_than_reading_each_page() {
    let options = ConversionOptions::default();
    let per_page = copies(|doc| {
        for p in 0..PAGES {
            doc.to_plain_text(p, &options).expect("page");
        }
    });
    // Made before counting starts: it has the runs' length.
    let last_run = run_text(PAGES - 1, RUNS - 1);
    let whole = copies(|doc| {
        let text = doc.to_plain_text_all(&options).expect("document");
        assert!(text.contains(&last_run), "every page is read");
    });
    assert!(
        whole <= per_page,
        "a whole-document read made {whole} copies of the runs' text, the pages one by one {per_page}"
    );
}
