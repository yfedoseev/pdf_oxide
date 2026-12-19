//! On a separation plate, text in a clipping render mode clips what
//! follows, as it does on the page.
//!
//! ISO 32000-1:2008 §9.3.6: modes 4-7 add the glyph outlines to the clip
//! path at `ET`. The plate renderer ignored those modes, so a fill after a
//! clipping text object inked the plate across its whole area.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::render_separation;
use pdf_oxide::PdfDocument;

/// A page showing a 100 pt `I` in render mode `mode`, then filling a black
/// rectangle over it and the area around it.
fn page(mode: u8) -> Vec<u8> {
    let content = format!("BT /F1 100 Tf {mode} Tr 50 20 Td (I) Tj ET 0 0 0 1 k 0 0 200 150 re f");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 150] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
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

/// Black plate levels inside the `I` stem (x 60, y 60) and away from it
/// (x 150, y 60).
fn inside_and_outside(mode: u8) -> (u8, u8) {
    let doc = PdfDocument::from_bytes(page(mode)).unwrap();
    let plate = render_separation(&doc, 0, "Black", 72).unwrap();
    let (w, h) = (plate.width as usize, plate.height as usize);
    let at = |x: usize, y: usize| plate.data[(h - 1 - y) * w + x];
    (at(60, 60), at(150, 60))
}

#[test]
fn test_clip_only_text_confines_the_later_fill() {
    let (inside, outside) = inside_and_outside(7);
    assert!(inside > 200, "inked inside the glyph: {inside}");
    assert_eq!(outside, 0, "clipped away outside it");
}

#[test]
fn test_fill_and_clip_text_confines_the_later_fill() {
    let (_, outside) = inside_and_outside(4);
    assert_eq!(outside, 0);
}

#[test]
fn test_non_clipping_text_leaves_the_fill_whole() {
    let (_, outside) = inside_and_outside(0);
    assert!(outside > 200);
}
