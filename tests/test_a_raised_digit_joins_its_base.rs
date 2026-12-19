//! A smaller digit drawn just above the base joins that base.
//!
//! §9.3.7 (`docs/spec/pdf.md` Table 105, `Ts`) is the operator that raises
//! a glyph. Producers also raise one by a smaller `Tf` and a shifted `Tm`.
//! Either way the digit is part of the same word (`x2`), not a separate
//! token. The vertical gap is half an em of the base, inside the band the
//! merger already uses, and the digit is under 80 % of the base size.

mod common;

use pdf_oxide::PdfDocument;

fn text_of(content: &str) -> String {
    let doc = PdfDocument::from_bytes(common::one_page(content)).expect("parse");
    doc.extract_text(0).expect("extract")
}

/// Symbol for the base, Helvetica for the marker. Symbol byte 0x73 is σ
/// and 0x46 is Φ (`symbol_encoding_lookup`). The marker stays WinAnsi so
/// `2` and `K` are those characters.
fn symbol_page(content: &str) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 7];
    buf.extend_from_slice(b"%PDF-1.4\n");
    fn obj(buf: &mut Vec<u8>, off: &mut [usize], id: usize, body: &str) {
        off[id] = buf.len();
        buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>",
    );
    let stream = content.as_bytes();
    off[4] = buf.len();
    buf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", stream.len()).as_bytes());
    buf.extend_from_slice(stream);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    obj(&mut buf, &mut off, 5, "<< /Type /Font /Subtype /Type1 /BaseFont /Symbol >>");
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    let xref_off = buf.len();
    buf.extend_from_slice(b"xref\n0 7\n0000000000 65535 f \n");
    for offset in &off[1..] {
        buf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF\n").as_bytes(),
    );
    buf
}

fn text_of_symbol_base(content: &str) -> String {
    let doc = PdfDocument::from_bytes(symbol_page(content)).expect("parse");
    doc.extract_text(0).expect("extract")
}

#[test]
fn test_a_raised_digit_joins_the_letter_it_sits_on() {
    // 'x' at 12 pt starts at x=72 and is about 6 pt wide. The '2' is 7 pt,
    // 6 pt higher, immediately after the letter.
    let text = text_of(
        "BT /F1 12 Tf 1 0 0 1 72 100 Tm (x) Tj ET\n\
         BT /F1 7 Tf 1 0 0 1 79 106 Tm (2) Tj ET\n",
    );
    assert!(text.contains("x2"), "the raised digit stayed a separate token:\n{text:?}");
}

#[test]
fn test_a_subscript_digit_joins_a_greek_base() {
    // Symbol 's' is σ. The digit is Helvetica, 7 pt, half an em below.
    let text = text_of_symbol_base(
        "BT /F1 12 Tf 1 0 0 1 72 100 Tm (s) Tj ET\n\
         BT /F2 7 Tf 1 0 0 1 80 94 Tm (2) Tj ET\n",
    );
    assert!(
        text.contains("σ2"),
        "a subscript digit on a Greek base stayed separate:\n{text:?}"
    );
}

#[test]
fn test_a_subscript_letter_joins_a_greek_base() {
    // Symbol 'F' is Φ.
    // Φ is 6.6 pt wide here, so the advance edge is 78.6. The merger
    // accepts a marker within a quarter em (3 pt) of that edge.
    let text = text_of_symbol_base(
        "BT /F1 12 Tf 1 0 0 1 72 100 Tm (F) Tj ET\n\
         BT /F2 7 Tf 1 0 0 1 80 94 Tm (K) Tj ET\n",
    );
    assert!(
        text.contains("ΦK"),
        "a subscript letter on a Greek base stayed separate:\n{text:?}"
    );
}

#[test]
fn test_formula_digits_join_their_letter_groups() {
    // CH is about 14 pt wide at 12 pt. Each digit is a smaller run on the
    // lowered baseline, at that group's advance edge.
    let text = text_of(
        "BT /F1 12 Tf 1 0 0 1 72 100 Tm (CH) Tj ET\n\
         BT /F1 7 Tf 1 0 0 1 88 94 Tm (3) Tj ET\n\
         BT /F1 12 Tf 1 0 0 1 96 100 Tm (CH) Tj ET\n\
         BT /F1 7 Tf 1 0 0 1 112 94 Tm (2) Tj ET\n",
    );
    assert!(
        text.contains("CH3") && text.contains("CH2"),
        "formula digits stayed off their letter groups:\n{text:?}"
    );
}
