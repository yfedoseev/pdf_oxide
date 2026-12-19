//! A `gs` operator sets the text's font without its graphics state being
//! read in full.
//!
//! `gs` (ISO 32000-1:2008 §8.4.5, Table 58) may set the font with `/Font`;
//! it also sets line widths, dashes and other stroke parameters, which text
//! extraction does not read. Every `gs` parsed the whole dictionary, its dash
//! array included, to find the font.
//!
//! The work is counted, not timed: the dictionaries text extraction parses
//! in full on `gs`, and the scans of the page's fonts for the name of the
//! font each sets, for 100 of them before the text.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

/// One page: 100 `/GS0 gs`, its state setting a line width, a dash and the
/// font Courier at 12 pt, then a line of text in that font (no `Tf`).
fn page() -> Vec<u8> {
    let mut content = String::from("BT 72 700 Td\n");
    for _ in 0..100 {
        content.push_str("/GS0 gs\n");
    }
    content.push_str("(Set by the graphics state) Tj ET\n");
    let objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /ExtGState << /GS0 5 0 R >> >> /Contents 4 0 R >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", content.as_bytes())),
        (5, 0, b"<< /Type /ExtGState /LW 2 /D [[3 2] 0] /Font [6 0 R 12] >>".to_vec()),
        (
            6,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ];
    common::build_pdf_from_objects(&objects)
}

#[test]
fn test_a_hundred_graphics_states_set_the_font_without_a_full_read() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    pdf_oxide::work::reset();
    let spans = doc.extract_spans(0).expect("spans");
    let parses = pdf_oxide::work::count(pdf_oxide::work::Work::ExtGStateParses);
    let scans = pdf_oxide::work::count(pdf_oxide::work::Work::FontResourceScans);
    let text: String = spans.iter().map(|s| s.text.as_str()).collect();
    assert!(text.contains("Set by the graphics state"), "the text is read: {text:?}");
    assert!(
        spans.iter().all(|s| s.font_name.contains("Courier")),
        "the text is in the font the graphics state sets: {:?}",
        spans.iter().map(|s| &s.font_name).collect::<Vec<_>>()
    );
    assert_eq!(parses, 0, "text extraction parsed {parses} graphics states in full");
    assert!(
        scans <= 1,
        "the page's fonts were scanned {scans} times for the font 100 gs set"
    );
}
