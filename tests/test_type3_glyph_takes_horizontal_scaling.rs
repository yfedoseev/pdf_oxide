//! A Type 3 glyph is drawn under the horizontal scaling.
//!
//! ISO 32000-1 §9.4.4: text is rendered through
//! Trm = [Tfs×Th 0 0 Tfs 0 Trise] × Tm × CTM, so `Tz` widens or narrows each
//! glyph as well as its advance; §9.6.5 draws a Type 3 glyph through its
//! `/FontMatrix` in that same text space. Type 3 glyphs were scaled by the
//! font size alone while their advances took Th, so under `Tz 50` each glyph
//! overlapped the next and under `Tz 200` they stood apart.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page showing two glyphs of a Type 3 font whose glyph is a filled
/// em square, at 20 pt from x = 10, under `Tz tz`.
fn pdf(tz: u32) -> Vec<u8> {
    let content = format!("BT /T3 20 Tf {tz} Tz 10 10 Td (AA) Tj ET");
    let glyph = "1000 0 0 0 1000 1000 d1 0 0 1000 1000 re f";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 50] /Contents 4 0 R \
         /Resources << /Font << /T3 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1000 1000] \
         /FontMatrix [0.001 0 0 0.001 0 0] /CharProcs << /sq 6 0 R >> \
         /Encoding << /Type /Encoding /Differences [65 /sq] >> \
         /FirstChar 65 /LastChar 65 /Widths [1000] /Resources << >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{glyph}\nendstream", glyph.len()),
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

/// Which x positions (72 dpi, y = 20) are inked.
fn inked(tz: u32, xs: &[usize]) -> Vec<bool> {
    let doc = PdfDocument::from_bytes(pdf(tz)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let y = 20usize;
    xs.iter()
        .map(|&x| img.data[((h - 1 - y) * w + x) * 4] < 128)
        .collect()
}

#[test]
fn test_type3_glyphs_narrow_under_tz_50() {
    // Each square is 10 pt wide and they abut: ink from 10 to 30 only.
    assert_eq!(inked(50, &[12, 25, 35]), vec![true, true, false]);
}

#[test]
fn test_type3_glyphs_widen_under_tz_200() {
    // Each square is 40 pt wide and they abut: ink from 10 to 90, no gap.
    assert_eq!(inked(200, &[15, 49, 51, 85, 95]), vec![true, true, true, true, false]);
}
