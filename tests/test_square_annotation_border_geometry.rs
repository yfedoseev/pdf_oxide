//! A Square annotation's synthesised border follows /RD, corner radii and /U.
//!
//! ISO 32000-1 Table 177: /RD insets the square from /Rect. Table 164: a
//! /Border's first two numbers are corner radii. Table 166: a /BS style of
//! /U is one line along the bottom. The border drawn for a Square without an
//! appearance stream ignored all three and stroked the outer rectangle.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 100×100 page with one red Square annotation over all of it, no /AP.
fn pdf(entries: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Annots [4 0 R] >>".to_string(),
        format!("<< /Type /Annot /Subtype /Square /Rect [0 0 100 100] /C [1 0 0] {entries} >>"),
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

/// Whether page point (x, y) is inked red.
fn red(entries: &str, x: usize, y: usize) -> bool {
    let doc = PdfDocument::from_bytes(pdf(entries)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let off = ((h - 1 - y) * w + x) * 4;
    img.data[off] > 150 && img.data[off + 1] < 150
}

#[test]
fn test_rd_insets_the_square() {
    let e = "/RD [10 10 10 10] /Border [0 0 2]";
    assert!(red(e, 10, 50), "inner edge");
    assert!(!red(e, 0, 50), "not the outer edge");
}

#[test]
fn test_border_radii_round_the_corners() {
    let e = "/Border [18 18 2]";
    assert!(red(e, 50, 0), "mid-edge");
    assert!(!red(e, 1, 1), "corner rounded away");
}

#[test]
fn test_underline_style_strokes_only_the_bottom() {
    let e = "/BS << /S /U /W 2 >>";
    assert!(red(e, 50, 0), "bottom line");
    assert!(!red(e, 50, 99), "no top edge");
    assert!(!red(e, 0, 50), "no side edge");
}

/// **The control.** A plain square strokes all four sides at /Rect.
#[test]
fn test_plain_square_strokes_its_rect() {
    let e = "/Border [0 0 2]";
    assert!(red(e, 1, 1) && red(e, 50, 99) && red(e, 0, 50));
}
