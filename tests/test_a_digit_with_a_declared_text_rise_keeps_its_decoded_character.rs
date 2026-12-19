//! A digit shown with a declared text rise (Ts) is reported as the font
//! decoded it; the rise is the declaration of its script, so the digit is not
//! also rewritten into a Unicode sub- or superscript from its geometry.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

fn text_of(content: &str) -> String {
    let doc = PdfDocument::from_bytes(one_page(content)).unwrap();
    doc.extract_text(0).unwrap().split_whitespace().collect()
}

#[test]
fn test_a_lowered_declared_rise_digit_keeps_the_character_the_font_decoded() {
    let out =
        text_of("BT /F1 14 Tf 72 700 Td (H) Tj /F1 9 Tf -4 Ts (2) Tj 0 Ts /F1 14 Tf (O) Tj ET\n");
    assert_eq!(out, "H2O", "got {out:?}");
}

#[test]
fn test_a_raised_declared_rise_digit_keeps_the_character_the_font_decoded() {
    let out =
        text_of("BT /F1 14 Tf 72 700 Td (x) Tj /F1 9 Tf 5 Ts (2) Tj 0 Ts /F1 14 Tf (y) Tj ET\n");
    assert_eq!(out, "x2y", "got {out:?}");
}
