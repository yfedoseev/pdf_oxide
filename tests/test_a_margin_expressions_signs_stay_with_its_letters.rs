//! An expression set small in the margin before a line, its letters in one
//! font and its signs in a symbol font, each in a run of its own. The
//! expression is read whole, its signs between its letters, on every text
//! surface: a sign touching the expression's letters goes where they go.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

// Symbol's reflex subset is code 0xCD and its element sign 0xCE. The line
// is 12 pt from x = 160; the expression is 8 pt, from x = 100, on the line's
// baseline, each run half a point from the next.
const CONTENT: &[u8] =
    b"BT /F1 12 Tf 1 0 0 1 160 500 Tm (the sum over every part is taken once and counted) Tj ET \
BT /F1 8 Tf 1 0 0 1 100 500 Tm (H) Tj ET \
BT /F2 8 Tf 1 0 0 1 106.3 500 Tm <CD> Tj ET \
BT /F1 8 Tf 1 0 0 1 112.5 500 Tm (P) Tj ET \
BT /F2 8 Tf 1 0 0 1 117.4 500 Tm <CE> Tj ET \
BT /F1 8 Tf 1 0 0 1 123.6 500 Tm (Mork) Tj ET \
BT /F1 12 Tf 1 0 0 1 160 486 Tm (and the next line carries on with the text below it.) Tj ET";

fn page() -> Vec<u8> {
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
    stream(&mut buf, &mut off, 4, CONTENT);
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    obj(&mut buf, &mut off, 6, "<< /Type /Font /Subtype /Type1 /BaseFont /Symbol >>");
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_margin_expressions_signs_stay_with_its_letters() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let options = ConversionOptions::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &options).expect("markdown")),
        ("html", doc.to_html(0, &options).expect("html")),
    ] {
        let squeezed: String = out.chars().filter(|c| !c.is_whitespace()).collect();
        assert!(
            squeezed.contains("H\u{2286}P\u{2208}Mork"),
            "{surface}: the expression is read whole: {out:?}"
        );
    }
}
