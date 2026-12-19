//! Comparing a page's fonts with those already read walks their objects as
//! the document holds them; it does not copy each dictionary it reads.
//!
//! One page names 30 fonts besides the one its content draws with. Each of
//! their descriptors carries a `/Pad` string of a length nothing else in the
//! file has, so a copy of a descriptor allocates a block of exactly that
//! length. The objects are read once before counting, so the parse of each
//! descriptor (which makes its string) is not counted. The control pads the
//! descriptors to another length.
//!
//! One test in this file: the allocator below counts the whole process.

mod common;

use pdf_oxide::PdfDocument;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct Counting;
static WATCHING: AtomicBool = AtomicBool::new(false);
static COPIES: AtomicUsize = AtomicUsize::new(0);
const PAD: usize = 5_003;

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

fn pdf(pad: usize) -> Vec<u8> {
    let first = 10u32;
    let names: String = (0..30u32)
        .map(|i| format!("/G{} {} 0 R ", i + 1, first + 3 * i))
        .collect();
    let padding = "p".repeat(pad);
    let mut objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
                 /Resources << /Font << /F1 5 0 R {names}>> >> >>"
            )
            .into_bytes(),
        ),
        (4, 0, common::stream_body("", b"BT /F1 12 Tf 72 700 Td (Selected) Tj ET")),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ];
    for i in 0..30u32 {
        let id = first + 3 * i;
        objects.push((
            id,
            0,
            format!(
                "<< /Type /Font /Subtype /TrueType /BaseFont /Unused{i} /FontDescriptor {} 0 R >>",
                id + 1
            )
            .into_bytes(),
        ));
        objects.push((
            id + 1,
            0,
            format!(
                "<< /Type /FontDescriptor /FontName /Unused{i} /Flags 32 /FontBBox [0 0 1000 1000] \
                 /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 \
                 /Pad ({padding}) /FontFile2 {} 0 R >>",
                id + 2
            )
            .into_bytes(),
        ));
        objects.push((id + 2, 0, common::stream_body("", &[i as u8; 64])));
    }
    common::build_pdf_from_objects(&objects)
}

/// Blocks of `PAD` bytes allocated while the page of `pdf(pad)` is read.
fn copies_reading(pad: usize) -> usize {
    let doc = PdfDocument::from_bytes(pdf(pad)).unwrap();
    // Parse every object first: the walk is what is counted, not the parse.
    for id in 1..=100u32 {
        let _ = doc.load_object(pdf_oxide::object::ObjectRef::new(id, 0));
    }
    COPIES.store(0, Ordering::Relaxed);
    WATCHING.store(true, Ordering::Relaxed);
    let text = doc.extract_text(0).unwrap();
    WATCHING.store(false, Ordering::Relaxed);
    assert!(text.contains("Selected"), "{text:?}");
    COPIES.load(Ordering::Relaxed)
}

#[test]
fn test_reading_a_page_copies_none_of_its_unused_fonts_descriptors() {
    let control = copies_reading(7);
    let padded = copies_reading(PAD);
    assert!(
        padded <= control,
        "reading the page allocated {padded} blocks the size of an unused font descriptor's \
         /Pad string ({control} with a short pad): the font digest copies each object it reads"
    );
}
