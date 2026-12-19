//! A word after a subscript joined to an italic letter keeps the space the
//! page leaves before it; a letter after a subscript in the same slant does
//! not take one.
//!
//! An italic `a` with a 7 pt subscript `1` drawn before it in the stream,
//! lowered 2.46 pt and starting 0.63 pt inside the `a`'s advance, then an
//! upright word 1.13 pt after the subscript ends: 0.16 of the subscript's
//! em, 0.11 of the base's. Judged in the base's em the word was glued to
//! the subscript (`a1and`). And an italic `b` with a 6.03 pt subscript
//! `2`, then an italic `c` 1.0 pt on, a product of two variables: read
//! as one token in either em. Invented text.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    // F1 is Helvetica, F2 Times-Italic.
    let content = "\
BT /F1 10 Tf 1 0 0 1 72 700 Tm (Two relays switch the loop between its states, each with one output.) Tj ET\n\
BT /F1 10 Tf 1 0 0 1 72 687 Tm (signals: moreover,) Tj ET\n\
BT /F1 7 Tf 1 0 0 1 160.84 684.54 Tm (1) Tj ET\n\
BT /F2 10 Tf 1 0 0 1 156.47 687 Tm (a) Tj ET\n\
BT /F1 10 Tf 1 0 0 1 165.86 687 Tm (and the second relay are the inputs of the plant.) Tj ET\n\
BT /F1 10 Tf 1 0 0 1 72 674 Tm (where the product is) Tj ET\n\
BT /F1 6.03 Tf 1 0 0 1 182.0 671.54 Tm (2) Tj ET\n\
BT /F2 10 Tf 1 0 0 1 177.06 674 Tm (b) Tj ET\n\
BT /F2 10 Tf 1 0 0 1 186.35 674 Tm (c) Tj ET\n\
BT /F1 10 Tf 1 0 0 1 193.0 674 Tm (and the rest of the loop is linear.) Tj ET\n\
BT /F1 10 Tf 1 0 0 1 72 661 Tm (The rest of the loop is described in the next section.) Tj ET\n\
";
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
fn test_a_word_after_a_joined_subscript_keeps_its_space() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    // The digits may be written as subscript characters.
    assert!(
        text.contains("a1 and the second") || text.contains("a\u{2081} and the second"),
        "the upright word after the subscript keeps its space: {text:?}"
    );
    assert!(
        text.contains("b2c and") || text.contains("b\u{2082}c and"),
        "a letter in the same slant after the subscript takes none: {text:?}"
    );
}
