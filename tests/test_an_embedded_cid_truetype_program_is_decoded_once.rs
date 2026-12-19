//! The TrueType program of a CIDFontType2 font is decoded once when the font
//! is loaded, through the same path every other embedded program takes.
//!
//! A Type0 font's descendant with an embedded `/FontFile2` (ISO 32000-1:2008
//! §9.9) was read twice: once to parse its `cmap` table, and again to keep
//! the program, each read loading and decoding the whole stream. The program
//! here is Flate-compressed: loading its stream object copies the compressed
//! bytes, and only a decode makes a block of the program's own length, which
//! nothing else in the file has. Those blocks are counted while the page is
//! read.
//!
//! One test in this file: the allocator below counts the whole process.

mod common;

use pdf_oxide::PdfDocument;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const PROGRAM: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

struct Counting;
static WATCHING: AtomicBool = AtomicBool::new(false);
static COPIES: AtomicUsize = AtomicUsize::new(0);

fn note(size: usize) {
    if size == PROGRAM.len() && WATCHING.load(Ordering::Relaxed) {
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

/// A ToUnicode CMap mapping the four codes drawn to "WXYZ".
const TO_UNICODE: &str = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def \
/CMapName /Adobe-Identity-UCS def /CMapType 2 def \
1 begincodespacerange <0000> <FFFF> endcodespacerange \
4 beginbfchar <0001> <0057> <0002> <0058> <0003> <0059> <0004> <005A> endbfchar \
endcmap CMapName currentdict /CMap defineresource pop end end";

/// `data` zlib-compressed, as a `/FlateDecode` stream holds it.
fn deflated(data: &[u8]) -> Vec<u8> {
    use std::io::Write;
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    z.write_all(data).unwrap();
    z.finish().unwrap()
}

fn pdf() -> Vec<u8> {
    let content = b"BT /F0 12 Tf 72 700 Td <0001000200030004> Tj ET";
    common::build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F0 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", content)),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type0 /BaseFont /DejaVuSans /Encoding /Identity-H \
              /DescendantFonts [6 0 R] /ToUnicode 9 0 R >>"
                .to_vec(),
        ),
        (
            6,
            0,
            b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /DejaVuSans \
              /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
              /FontDescriptor 7 0 R /CIDToGIDMap /Identity /DW 600 >>"
                .to_vec(),
        ),
        (
            7,
            0,
            b"<< /Type /FontDescriptor /FontName /DejaVuSans /Flags 32 \
              /FontBBox [-1021 -463 1793 1232] /ItalicAngle 0 /Ascent 928 /Descent -236 \
              /CapHeight 729 /StemV 80 /FontFile2 8 0 R >>"
                .to_vec(),
        ),
        (
            8,
            0,
            common::stream_body(
                &format!("/Filter /FlateDecode /Length1 {}", PROGRAM.len()),
                &deflated(PROGRAM),
            ),
        ),
        (9, 0, common::stream_body("", TO_UNICODE.as_bytes())),
    ])
}

#[test]
fn test_a_cid_truetype_program_is_decoded_once_when_its_font_loads() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    COPIES.store(0, Ordering::Relaxed);
    WATCHING.store(true, Ordering::Relaxed);
    let text = doc.extract_text(0).unwrap();
    WATCHING.store(false, Ordering::Relaxed);
    let copies = COPIES.load(Ordering::Relaxed);
    assert!(text.contains("WXYZ"), "{text:?}");
    assert!(
        copies <= 1,
        "loading one CIDFontType2 font decoded its {}-byte program {copies} times",
        PROGRAM.len()
    );
}
