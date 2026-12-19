//! A fill of zero width or height paints the pixels its edge crosses.
//!
//! ISO 32000-1:2008 §10.6.4: "A shape shall be scan-converted by painting any
//! pixel whose square region intersects the shape, no matter how small the
//! intersection"; §8.5.3.1: `f` on a degenerate subpath paints the device
//! pixel under it. A rectangle filled with zero width was rejected as
//! enclosing no area and painted nothing, where poppler paints the line.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 200x200 page whose content is `content`.
fn page(content: &str) -> Vec<u8> {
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

/// The darkest grey level among the pixels of `cols` x `rows` (PDF
/// coordinates, y up).
fn darkest(content: &str, cols: std::ops::Range<usize>, rows: std::ops::Range<usize>) -> u8 {
    let doc = PdfDocument::from_bytes(page(content)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let mut min = 255u8;
    for y in rows {
        for x in cols.clone() {
            min = min.min(img.data[((h - 1 - y) * w + x) * 4]);
        }
    }
    min
}

#[test]
fn test_zero_width_fill_paints_its_column() {
    assert!(darkest("0 g 10 10 0 50 re f", 9..12, 20..50) < 200);
}

#[test]
fn test_zero_height_fill_paints_its_row() {
    assert!(darkest("0 g 30 90 50 0 re f", 40..70, 88..92) < 200);
}

#[test]
fn test_zero_area_fill_paints_nothing_away_from_its_edge() {
    assert_eq!(darkest("0 g 10 10 0 50 re f", 20..100, 20..50), 255);
}
