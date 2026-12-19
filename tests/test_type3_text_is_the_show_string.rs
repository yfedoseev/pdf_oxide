//! Type 3 text is extracted from the string the page shows, not from what a
//! glyph's CharProc draws.
//!
//! §9.6.5: a CharProc "may include path, text, or image objects" — it is a
//! drawing of the glyph. §9.10.2 maps the *shown* character code to Unicode
//! (ToUnicode, else the font's encoding). A CharProc that happens to draw
//! its glyph with text is still a drawing; its text is not the page's text.
//! poppler, pdf.js and pdfium extract the same way.

use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    // Code 65 is named /A by the encoding. Its glyph is drawn by showing "Z"
    // in another font.
    let page = "BT /T3 12 Tf 72 700 Td (AA) Tj ET\n";
    let glyph = "1000 0 0 0 750 750 d1\nBT /H 700 Tf 0 0 Td (Z) Tj ET\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /T3 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{page}endstream", page.len()),
        "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 750 750] \
         /FontMatrix [0.001 0 0 0.001 0 0] /CharProcs << /A 6 0 R >> \
         /Encoding << /Type /Encoding /Differences [65 /A] >> /FirstChar 65 /LastChar 65 \
         /Widths [1000] /Resources << /Font << /H 7 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{glyph}endstream", glyph.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_type3_text_comes_from_the_shown_codes_not_the_charproc() {
    let doc = PdfDocument::from_bytes(pdf()).expect("parse");
    let text = doc.extract_text(0).expect("extract");
    assert_eq!(text.trim(), "AA", "{text:?}");
}
