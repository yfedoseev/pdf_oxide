//! An annotation's `/BS` border style takes its own defaults.
//!
//! ISO 32000-1 §12.5.2, Table 164: with `/BS`, `/Border` is ignored.
//! §12.5.4, Table 166: `/W` defaults to 1, `/S` to solid, and `/D` to [3];
//! dash lengths are numbers. With `/BS` but no `/W`, the renderer took the
//! width from `/Border` (so `/Border [0 0 0]` drew no border), extraction
//! left a dashed border's pattern empty when `/D` was absent, and it kept
//! only integer dash lengths.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// One page with a Square annotation carrying `extra`, with no appearance.
fn pdf(extra: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [4 0 R] >>".to_string(),
        format!("<< /Type /Annot /Subtype /Square /Rect [50 50 150 150] /C [0 0 0] {extra} >>"),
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

#[test]
fn test_bs_without_width_draws_a_one_point_border_whatever_border_says() {
    let doc = PdfDocument::from_bytes(pdf("/BS << /S /S >> /Border [0 0 0]")).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    // The left edge of the square, half a point inside /Rect.
    let dark = (0..3).any(|dx| img.data[((h - 1 - 100) * w + 50 + dx) * 4] < 128);
    assert!(dark, "no border drawn");
}

fn dash(extra: &str) -> Option<Vec<f32>> {
    let doc = PdfDocument::from_bytes(pdf(extra)).unwrap();
    let annots = doc.get_annotations(0).unwrap();
    annots[0].border_style.as_ref().unwrap().dash_array.clone()
}

#[test]
fn test_dashed_border_reports_the_default_dash() {
    assert_eq!(dash("/BS << /S /D >>"), Some(vec![3.0]));
}

#[test]
fn test_dash_lengths_are_numbers() {
    assert_eq!(dash("/BS << /S /D /D [2.5 1] >>"), Some(vec![2.5, 1.0]));
}
