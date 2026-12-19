//! A resource dictionary shared by every page is read from the object cache
//! without a deep copy per page: reading twenty pages that share it copies it
//! no more often than reading one.
//!
//! The pages' `/Resources` is one indirect dictionary (ISO 32000-1:2008
//! §7.8.3 lets pages share it through the page tree or a reference). It holds
//! a string of a length nothing else in the file has, so every deep copy of
//! the dictionary allocates a block of exactly that length, and those blocks
//! are counted while the text of every page is read. A cache that hands out a
//! deep copy on every load copies the dictionary several times per page.
//!
//! One test in this file: the allocator below counts the whole process.

use pdf_oxide::PdfDocument;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct Counting;
static WATCHING: AtomicBool = AtomicBool::new(false);
static COPIES: AtomicUsize = AtomicUsize::new(0);
/// The padding string's length, chosen so that no other block has it.
const PAD: usize = 77_777;

fn note(size: usize) {
    if size == PAD && WATCHING.load(Ordering::Relaxed) {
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

/// `pages` pages, each showing one line of text, all naming the same
/// indirect `/Resources` dictionary (object 3), which carries the padding.
fn pdf_sharing_resources(pages: usize) -> Vec<u8> {
    let first_page = 5;
    let kids: String = (0..pages)
        .map(|p| format!("{} 0 R ", first_page + 2 * p))
        .collect();
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        format!("<< /Type /Pages /Kids [{kids}] /Count {pages} >>"),
        format!("<< /Font << /F1 4 0 R >> /Pad <{}> >>", "61".repeat(PAD)),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    for p in 0..pages {
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources 3 0 R \
             /Contents {} 0 R >>",
            first_page + 2 * p + 1
        ));
        let content = format!("BT /F1 12 Tf 72 700 Td (page {p} of the shared set) Tj ET");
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

/// Blocks of the padding's length allocated while every page's text is read.
fn copies_reading(pages: usize) -> usize {
    let doc = PdfDocument::from_bytes(pdf_sharing_resources(pages)).unwrap();
    COPIES.store(0, Ordering::Relaxed);
    WATCHING.store(true, Ordering::Relaxed);
    for p in 0..pages {
        let text = doc.extract_text(p).unwrap();
        assert!(text.contains(&format!("page {p} of")), "{text}");
    }
    WATCHING.store(false, Ordering::Relaxed);
    COPIES.load(Ordering::Relaxed)
}

#[test]
fn test_twenty_pages_sharing_one_resource_dictionary_do_not_copy_it_per_page() {
    let one = copies_reading(1);
    let twenty = copies_reading(20);
    assert!(
        twenty <= one + 2,
        "reading 20 pages that share one /Resources made {twenty} copies of it, \
         one page made {one}: the object cache hands out a deep copy per load"
    );
}
