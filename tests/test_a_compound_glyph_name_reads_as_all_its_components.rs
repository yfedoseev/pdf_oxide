//! A glyph name made of several components reads as all of them.
//!
//! Input: Helvetica with `/Encoding << /BaseEncoding /WinAnsiEncoding
//! /Differences [1 /f_f_i 2 /uni00660069] >>` and no `/ToUnicode`. One page
//! shows `<6F016365>` ("o", code 1, "c", "e") and another line shows
//! `<0102>`.
//!
//! Expected: `office` and `ffifi`. ISO 32000-1:2008 §9.10.2 reads a simple
//! font's codes through the glyph names of its encoding, and the Adobe Glyph
//! List specification (section 2, which §9.10.2 relies on for names outside
//! the standard sets) maps a name joined by underscores to the concatenation
//! of its components' characters (`f_f_i` → "ffi"), and `uni` followed by
//! several groups of four hex digits to that sequence of characters
//! (`uni00660069` → U+0066 U+0069, "fi"). Keeping only the first component
//! gives "ofce"; the multi-group `uni` name gives nothing.

mod common;

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let widths: String = (1..=255).map(|_| "556 ").collect();
    let mut buf = Vec::new();
    let mut off = vec![0usize; 6];
    buf.extend_from_slice(b"%PDF-1.4\n");
    common::obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    common::stream(
        &mut buf,
        &mut off,
        4,
        b"BT /F1 24 Tf 72 700 Td <6F016365> Tj ET\nBT /F1 24 Tf 72 600 Td <0102> Tj ET\n",
    );
    common::obj(
        &mut buf,
        &mut off,
        5,
        &format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
             /Encoding << /Type /Encoding /BaseEncoding /WinAnsiEncoding \
             /Differences [1 /f_f_i 2 /uni00660069] >> \
             /FirstChar 1 /LastChar 255 /Widths [{widths}] >>"
        ),
    );
    common::write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_underscore_and_multi_group_uni_names_read_as_every_component() {
    let doc = PdfDocument::from_bytes(page()).expect("parse");
    let text = doc.extract_text(0).expect("extract");
    assert!(
        text.contains("office"),
        "`f_f_i` is f + f + i (AGL specification section 2); keeping the first \
         component alone reads `ofce`. Got {text:?}"
    );
    assert!(
        text.contains("ffifi"),
        "`f_f_i` then `uni00660069` (U+0066 U+0069) is `ffi` + `fi`. Got {text:?}"
    );
}
