//! A page's text builds the fonts its content selects, not every font its
//! resource dictionary names.
//!
//! A resource dictionary maps names to fonts (ISO 32000-1:2008 §7.8.3); a
//! font takes part in the text only when `Tf`, or a graphics state's `/Font`,
//! selects it (§9.3.1, Table 58). Every font the dictionary named was built,
//! its program decoded, on every page that shared the dictionary. Here one
//! page names 50 embedded fonts and draws with one; each program decodes to a
//! length nothing else in the file has, so each decode allocates a block of
//! exactly that length, and those blocks are counted. The programs are
//! stored Flate-compressed: reading a stream object copies the compressed
//! bytes, a block of another length, so only a decode is counted.
//!
//! One test in this file: the allocator below counts the whole process.

mod common;

use pdf_oxide::PdfDocument;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// A bare CFF font program: the `CFF ` table of the tracked OpenType fixture.
fn cff_program() -> Vec<u8> {
    let otf = include_bytes!("fixtures/fonts/StandardSymbolsPS.otf");
    otf[188..188 + 19_436].to_vec()
}

struct Counting;
static WATCHING: AtomicBool = AtomicBool::new(false);
static COPIES: AtomicUsize = AtomicUsize::new(0);
const PROGRAM_LEN: usize = 19_436;
const FONTS: usize = 50;

fn note(size: usize) {
    if size == PROGRAM_LEN && WATCHING.load(Ordering::Relaxed) {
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

/// One page whose `/Font` dictionary names `FONTS` embedded Type1C fonts,
/// each with its own program object; the content draws with /F7 only.
fn pdf() -> Vec<u8> {
    let program = cff_program();
    assert_eq!(program.len(), PROGRAM_LEN);
    assert_eq!(&program[..3], &[1, 0, 4], "a CFF header");
    let packed = {
        use std::io::Write;
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        z.write_all(&program).unwrap();
        z.finish().unwrap()
    };
    assert_ne!(packed.len(), PROGRAM_LEN);
    let first = 10u32;
    let names: String = (0..FONTS as u32)
        .map(|i| format!("/F{i} {} 0 R ", first + 3 * i))
        .collect();
    let mut objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
                 /Resources << /Font << {names}>> >> >>"
            )
            .into_bytes(),
        ),
        (4, 0, common::stream_body("", b"BT /F7 12 Tf 72 700 Td (abc) Tj ET")),
    ];
    for i in 0..FONTS as u32 {
        let id = first + 3 * i;
        objects.push((
            id,
            0,
            format!(
                "<< /Type /Font /Subtype /Type1 /BaseFont /Sym{i} /FirstChar 32 /LastChar 126 \
                 /Widths [{}] /Encoding /WinAnsiEncoding /FontDescriptor {} 0 R >>",
                "500 ".repeat(95),
                id + 1
            )
            .into_bytes(),
        ));
        objects.push((
            id + 1,
            0,
            format!(
                "<< /Type /FontDescriptor /FontName /Sym{i} /Flags 32 /FontBBox [0 0 1000 1000] \
                 /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 \
                 /FontFile3 {} 0 R >>",
                id + 2
            )
            .into_bytes(),
        ));
        objects.push((
            id + 2,
            0,
            common::stream_body("/Subtype /Type1C /Filter /FlateDecode", &packed),
        ));
    }
    common::build_pdf_from_objects(&objects)
}

#[test]
fn test_a_page_naming_fifty_fonts_and_drawing_with_one_decodes_one_program() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    COPIES.store(0, Ordering::Relaxed);
    WATCHING.store(true, Ordering::Relaxed);
    let text = doc.extract_text(0).unwrap();
    WATCHING.store(false, Ordering::Relaxed);
    let copies = COPIES.load(Ordering::Relaxed);
    assert!(text.contains("abc"), "{text:?}");
    assert!(
        copies <= 1,
        "a page naming {FONTS} fonts and drawing with one allocated {copies} blocks the size of \
         a font program: every font the resources name is built"
    );
}
