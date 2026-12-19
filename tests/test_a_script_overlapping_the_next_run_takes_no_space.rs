//! A script whose box overlaps the run beside it, in another face, is one
//! token with it in plain text: no space is put between them.
//!
//! Two shapes, each in two fonts of different faces. A raised marker pair
//! after a name, `3` then `*`, the comma run after it drawn from the `*`'s
//! own left edge, so the `*` is overdrawn by it. And an italic `a` with a
//! raised `j` and a lowered `2` both set from where the `a` ends: the `j` is
//! joined to the `a`, and the `2` then begins inside that run. Read as two
//! labels drawn across each other, each seam took a space: `Lund3* ,` and
//! `aj 2,`. A smaller label set lower over another label's tail, not where
//! its last glyph begins, keeps its space.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    // F1 is Helvetica, F2 Times-Italic: two faces.
    let content = "\
BT /F1 10 Tf 1 0 0 1 72 700 Tm (A short note on the order of the edges, by several named authors) Tj ET\n\
BT /F1 10 Tf 1 0 0 1 72 687 Tm (Ann Lee, Bo Lund) Tj ET\n\
BT /F1 7 Tf 1 0 0 1 152.06 690.6 Tm (3) Tj ET\n\
BT /F2 7 Tf 1 0 0 1 156.45 690.6 Tm (*) Tj ET\n\
BT /F1 10 Tf 1 0 0 1 156.45 687 Tm (, Cy Park and Di Ross) Tj ET\n\
BT /F1 10 Tf 1 0 0 1 72 674 Tm (the edges are kept in the list {) Tj ET\n\
BT /F2 10 Tf 1 0 0 1 203.19 674 Tm (a) Tj ET\n\
BT /F2 7 Tf 1 0 0 1 208.19 677.6 Tm (j) Tj ET\n\
BT /F1 7 Tf 1 0 0 1 208.19 671.53 Tm (2) Tj ET\n\
BT /F1 10 Tf 1 0 0 1 212.08 674 Tm (, and each of them is read once.) Tj ET\n\
BT /F1 10 Tf 1 0 0 1 72 661 Tm (the label reads 100uF) Tj ET\n\
BT /F2 7 Tf 1 0 0 1 165.5 658 Tm (C35) Tj ET\n\
BT /F1 10 Tf 1 0 0 1 72 648 Tm (All of them share the work described in the sections below.) Tj ET\n";
    let mut buf = Vec::new();
    let mut off = vec![0usize; 7];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Italic /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_script_overlapping_the_next_run_takes_no_space() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(
        text.contains("Lund3*, Cy Park"),
        "the overdrawn marker meets its comma: {text:?}"
    );
    assert!(
        // The digit may be written as a subscript character.
        text.contains("{aj2, and") || text.contains("{aj\u{2082}, and"),
        "the subscript under the joined superscript meets it: {text:?}"
    );
    // A smaller label set lower over a label's tail, not where its last
    // glyph begins, is a label of its own.
    assert!(
        text.contains("100uF C35"),
        "two labels drawn across each other keep a space: {text:?}"
    );
}
