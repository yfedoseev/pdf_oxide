//! A symbolic TrueType font's program is parsed once for the codes a page
//! draws.
//!
//! A symbolic simple TrueType font without an /Encoding maps its codes to
//! glyphs through the program's own `cmap` (ISO 32000-1:2008 §9.6.6.4), and
//! the text of a code without a ToUnicode entry is read from the glyph's
//! name and outline. Each code asked about parsed the program's tables
//! again. The work is counted, not timed: the program parses.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

const PROGRAM: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

/// One page drawing `codes` distinct codes, from 0x30 up, in a symbolic
/// TrueType font with no /Encoding and no /ToUnicode.
fn page_of_codes(codes: u8) -> Vec<u8> {
    let shown: String = (0..codes).map(|k| format!("\\{:03o}", 0x30 + k)).collect();
    let content = format!("BT /F1 10 Tf 40 700 Td ({shown}) Tj ET");
    let widths: String = (0..codes).map(|_| "600 ").collect();
    let mut program = common::stream_body(&format!("/Length1 {}", PROGRAM.len()), PROGRAM);
    // `stream_body` writes its own /Length; /Length1 is the program's size.
    program.shrink_to_fit();
    let objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", content.as_bytes())),
        (
            5,
            0,
            format!(
                "<< /Type /Font /Subtype /TrueType /BaseFont /ABCDEF+Symbolic /FirstChar 48 \
                 /LastChar {} /Widths [{widths}] /FontDescriptor 6 0 R >>",
                0x30 + u32::from(codes) - 1
            )
            .into_bytes(),
        ),
        (
            6,
            0,
            b"<< /Type /FontDescriptor /FontName /ABCDEF+Symbolic /Flags 4 \
              /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 \
              /CapHeight 700 /StemV 80 /FontFile2 7 0 R >>"
                .to_vec(),
        ),
        (7, 0, program),
    ];
    common::build_pdf_from_objects(&objects)
}

fn parses(codes: u8) -> usize {
    let doc = PdfDocument::from_bytes(page_of_codes(codes)).expect("open");
    pdf_oxide::work::reset();
    let text = doc.extract_text(0).expect("text");
    assert!(!text.trim().is_empty(), "the codes are read");
    pdf_oxide::work::count(pdf_oxide::work::Work::FontProgramParses)
}

#[test]
fn test_drawing_more_codes_of_a_symbolic_truetype_font_parses_its_program_no_more() {
    let (few, many) = (parses(5), parses(50));
    assert!(
        many <= few + 2,
        "5 codes parsed the font program {few} times, 50 codes {many} times"
    );
}
