//! A negative line width strokes as the thinnest line, not as nothing.
//!
//! ISO 32000-1:2008 §8.4.3.2: the line width is a non-negative number, and
//! a value out of range is forced into range (Annex C); a width of 0 is the
//! thinnest line the device can draw. A negative width was stored as given,
//! and the stroke painted nothing.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 200x200 page stroking a horizontal line at y 10 with `width`.
fn page(width: &str) -> Vec<u8> {
    let content = format!("{width} w 0 0 0 RG 10 10 m 110 10 l S");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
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

/// The darkest pixel on the rows around y 10, x 20..100.
fn darkest(width: &str) -> u8 {
    let doc = PdfDocument::from_bytes(page(width)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let mut min = 255u8;
    for y in 7..=12 {
        for x in 20..100 {
            min = min.min(img.data[((h - 1 - y) * w + x) * 4]);
        }
    }
    min
}

#[test]
fn test_negative_line_width_strokes_a_hairline() {
    assert!(darkest("-2") < 160, "a visible stroke");
}

#[test]
fn test_zero_line_width_strokes_a_hairline() {
    assert!(darkest("0") < 160);
}
