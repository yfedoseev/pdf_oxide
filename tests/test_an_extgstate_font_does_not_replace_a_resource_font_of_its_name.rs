//! A font a graphics state's `/Font` entry selects (ISO 32000-1:2008 Table
//! 58) is held apart from the resource font of the same base name: a later
//! `Tf` with the resource name selects the resource font (§7.8.3).
//!
//! The resource font draws code `a` as the glyph `Z` (its `/Differences`); the
//! ExtGState font is the plain face. The text shows which font read each run.

mod common;

use pdf_oxide::PdfDocument;

#[test]
fn test_a_resource_font_selected_after_an_extgstate_font_of_its_name_is_still_itself() {
    let pdf = common::build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /Helvetica 5 0 R >> \
              /ExtGState << /GS1 << /Font [7 0 R 12] >> >> >> >>"
                .to_vec(),
        ),
        (
            4,
            0,
            common::stream_body(
                "",
                b"BT /GS1 gs 72 700 Td (a) Tj ET BT /Helvetica 12 Tf 72 650 Td (a) Tj ET",
            ),
        ),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
              /Encoding << /Differences [97 /Z] >> >>"
                .to_vec(),
        ),
        (7, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ]);
    let text = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(
        text.contains('Z'),
        "the /Helvetica Tf run read with the resource font: {text:?}"
    );
}
