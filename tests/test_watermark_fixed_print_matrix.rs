//! A watermark with /FixedPrint is drawn where its matrix puts it.
//!
//! ISO 32000-1 §12.5.6.22, Table 191: a watermark's /FixedPrint dictionary
//! moves its /Rect to the origin, transforms it by /Matrix, and offsets it by
//! /H and /V (fractions of the media box); the box around the result replaces
//! /Rect when the appearance is fitted. /FixedPrint was never read, so the
//! appearance was fitted to /Rect.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A watermark at /Rect [100 200 150 230] whose appearance fills its box red;
/// `fixed` is its /FixedPrint entry (empty for none).
fn pdf(fixed: &str) -> Vec<u8> {
    let ap = "1 0 0 rg 100 200 50 30 re f";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [4 0 R] >>".to_string(),
        format!(
            "<< /Type /Annot /Subtype /Watermark /Rect [100 200 150 230] {fixed} \
             /AP << /N 5 0 R >> >>"
        ),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [100 200 150 230] /Length {} >>\nstream\n{ap}\nendstream",
            ap.len()
        ),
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

/// Whether the pixel at page point (x, y) is red.
fn red_at(fixed: &str, x: usize, y: usize) -> bool {
    let doc = PdfDocument::from_bytes(pdf(fixed)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let off = ((h - 1 - y) * w + x) * 4;
    img.data[off] > 200 && img.data[off + 1] < 60
}

#[test]
fn test_fixed_print_matrix_moves_the_watermark() {
    let fixed = "/FixedPrint << /Type /FixedPrint /Matrix [1 0 0 1 72 72] >>";
    // [100 200 150 230] at the origin is [0 0 50 30], then [72 72 122 102].
    assert!(red_at(fixed, 97, 87), "drawn at the transformed box");
    assert!(!red_at(fixed, 125, 215), "not at /Rect");
}

#[test]
fn test_fixed_print_h_and_v_offset_by_the_media_box() {
    let fixed = "/FixedPrint << /Type /FixedPrint /H 0.5 /V 0.25 >>";
    // [0 0 50 30] + (306, 198) = [306 198 356 228].
    assert!(red_at(fixed, 330, 213));
}

/// **The control.** Without /FixedPrint the appearance fills /Rect.
#[test]
fn test_without_fixed_print_the_rect_is_used() {
    assert!(red_at("", 125, 215));
}
