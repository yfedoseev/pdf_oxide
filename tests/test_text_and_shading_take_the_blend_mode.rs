//! Filled text and `sh` paint with the current blend mode.
//!
//! ISO 32000-1:2008 §11.3.5: every painting operation composites with the
//! graphics state's blend mode. Text fills were built with Normal, and `sh`
//! with a default paint, so under `/BM /Screen` they replaced the backdrop
//! instead of lightening it.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page with a 0.4 grey backdrop, then `paint` under `/BM /Screen`.
fn page(paint: &str) -> Vec<u8> {
    let content = format!("0.4 g 0 0 200 200 re f /GS0 gs {paint}");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
         /Resources << /ExtGState << /GS0 << /BM /Screen >> >> /Font << /F1 5 0 R >> \
         /Shading << /Sh0 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 200 0] /Extend [true true] \
         /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [1 0 0] /N 1 >> >>"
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

/// The RGB at PDF point (x, y).
fn at(paint: &str, x: usize, y: usize) -> [u8; 3] {
    let doc = PdfDocument::from_bytes(page(paint)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let i = ((h - 1 - y) * w + x) * 4;
    [img.data[i], img.data[i + 1], img.data[i + 2]]
}

/// Screen(0.4, 1) = 1 and Screen(0.4, 0) = 0.4: red screened over 0.4 grey.
fn screened_red(p: [u8; 3]) -> bool {
    p[0] > 245 && p[1].abs_diff(102) <= 8 && p[2].abs_diff(102) <= 8
}

#[test]
fn test_shading_takes_the_blend_mode() {
    let p = at("/Sh0 sh", 100, 100);
    assert!(screened_red(p), "{p:?}");
}

#[test]
fn test_text_fill_takes_the_blend_mode() {
    // A 200 pt `I`: its stem covers x 30..50 at y 60.
    let p = at("BT 1 0 0 rg /F1 200 Tf 20 20 Td (I) Tj ET", 40, 60);
    assert!(screened_red(p), "{p:?}");
}
