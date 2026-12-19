//! Drawing a form XObject that has resources of its own does not copy the
//! page's fonts and resources for every draw: a page drawing the form 250
//! times copies the page's font table no more often than a page drawing it
//! once.
//!
//! A form with its own `/Resources` (ISO 32000-1:2008 §8.10.1) is read
//! against them, then the page's resources apply again. Saving the page's
//! state by copying it costs one copy of every font name and of the resource
//! dictionary per draw. The page's `/Font` dictionary here names, besides
//! the font it uses, one more font under a name of a length nothing else in
//! the file has; every copy of the page's font table allocates a block of
//! exactly that length, and those blocks are counted. Each draw is at its
//! own position, so no draw is skipped as a repeat of an earlier one.
//!
//! One test in this file: the allocator below counts the whole process.

use pdf_oxide::PdfDocument;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct Counting;
static WATCHING: AtomicBool = AtomicBool::new(false);
static COPIES: AtomicUsize = AtomicUsize::new(0);
/// Length of the spare font's resource name, chosen so no other block has it.
const NAME: usize = 4_321;

fn note(size: usize) {
    if size == NAME && WATCHING.load(Ordering::Relaxed) {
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

/// Four pages, each drawing form 3 `draws` times at distinct positions. The
/// form has its own `/Resources` with font /F2; the pages' fonts are /F1 and
/// the spare one.
fn pdf_drawing_a_form(draws: usize) -> Vec<u8> {
    const PAGES: usize = 4;
    let spare = "S".repeat(NAME);
    let first_page = 6;
    let kids: String = (0..PAGES)
        .map(|p| format!("{} 0 R ", first_page + 2 * p))
        .collect();
    let form_content = "BT /F2 8 Tf 0 0 Td (in the form) Tj ET";
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        format!("<< /Type /Pages /Kids [{kids}] /Count {PAGES} >>"),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 100 12] \
             /Resources << /Font << /F2 5 0 R >> >> /Length {} >>\nstream\n{form_content}\nendstream",
            form_content.len()
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>".to_string(),
    ];
    for p in 0..PAGES {
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {} 0 R \
             /Resources << /Font << /F1 4 0 R /{spare} 4 0 R >> /XObject << /Fm 3 0 R >> >> >>",
            first_page + 2 * p + 1
        ));
        let mut content = format!("BT /F1 12 Tf 72 760 Td (page {p}) Tj ET\n");
        for k in 0..draws {
            let (x, y) = (36 + (k % 5) * 110, 740 - (k / 5) * 13);
            content.push_str(&format!("q 1 0 0 1 {x} {y} cm /Fm Do Q\n"));
        }
        objects.push(format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()));
    }
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    out
}

/// Copies of the spare font's name made while every page's text is read.
fn copies_reading(draws: usize) -> usize {
    let doc = PdfDocument::from_bytes(pdf_drawing_a_form(draws)).unwrap();
    COPIES.store(0, Ordering::Relaxed);
    WATCHING.store(true, Ordering::Relaxed);
    for p in 0..4 {
        let text = doc.extract_text(p).unwrap();
        assert!(text.contains("in the form"), "{text}");
    }
    WATCHING.store(false, Ordering::Relaxed);
    COPIES.load(Ordering::Relaxed)
}

#[test]
fn test_a_form_drawn_250_times_a_page_does_not_copy_the_page_fonts_per_draw() {
    let once = copies_reading(1);
    let many = copies_reading(250);
    assert!(
        many <= once + 8,
        "drawing the form 250 times on each of 4 pages made {many} copies of the page's \
         font names, once a page made {once}: the page's fonts are copied per draw"
    );
}
