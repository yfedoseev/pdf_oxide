//! Glyphs shown by one string paint where they would shown one by one.
//!
//! ISO 32000-1 §9.4.3: showing several glyphs with one text-showing operator
//! produces the same result as showing each with its own; consecutive glyphs
//! are positioned by the font's widths, not by a shaper. The renderer shaped
//! each string, so a font's kerning pairs and ligatures moved or merged the
//! glyphs of `(AV) Tj` but not of `(A) Tj (V) Tj`.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn pdf(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 150] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn pixels(content: &str) -> Vec<u8> {
    let doc = PdfDocument::from_bytes(pdf(content)).unwrap();
    render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw())
        .unwrap()
        .data
}

#[test]
fn test_a_kerning_pair_paints_as_two_strings() {
    let one = pixels("BT /F1 72 Tf 40 40 Td (AV) Tj ET");
    let two = pixels("BT /F1 72 Tf 40 40 Td (A) Tj (V) Tj ET");
    assert!(one == two, "(AV) Tj and (A) Tj (V) Tj paint differently");
}

#[test]
fn test_a_ligature_pair_paints_as_two_strings() {
    let one = pixels("BT /F1 72 Tf 40 40 Td (fi) Tj ET");
    let two = pixels("BT /F1 72 Tf 40 40 Td (f) Tj (i) Tj ET");
    assert!(one == two, "(fi) Tj and (f) Tj (i) Tj paint differently");
}
