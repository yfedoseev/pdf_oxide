//! A tiling pattern's cell is an implicit non-isolated group: what it paints
//! under a blend mode blends with the page where the pattern is painted.
//!
//! ISO 32000-1:2008 §11.6.7: "the pattern definition shall be treated as if it
//! were implicitly enclosed in a non-isolated transparency group: a
//! non-knockout group for tiling patterns". The cell was rendered into an
//! empty pixmap first, so a Multiply inside it multiplied with nothing.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A red page filled with a tiling pattern whose 50 × 50 cell fills green
/// under `cell_mode`.
fn page(cell_mode: &str) -> Vec<u8> {
    let content = "1 0 0 rg 0 0 100 100 re f /Pattern cs /P0 scn 0 0 100 100 re f";
    let cell = "/G0 gs 0 1 0 rg 0 0 50 50 re f";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /Pattern << /P0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 50 50] \
             /XStep 50 /YStep 50 /Resources << /ExtGState << /G0 << /BM /{cell_mode} >> >> >> \
             /Length {} >>\nstream\n{cell}\nendstream",
            cell.len()
        ),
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

fn at(pdf: Vec<u8>, x: usize, y: usize) -> (u8, u8, u8) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let i = ((h - 1 - y) * w + x) * 4;
    (img.data[i], img.data[i + 1], img.data[i + 2])
}

#[test]
fn test_a_multiply_cell_multiplies_the_page_under_it() {
    // Green × red is black, in every tile.
    for (x, y) in [(25, 25), (75, 75)] {
        let p = at(page("Multiply"), x, y);
        assert!(p.0 < 30 && p.1 < 30 && p.2 < 30, "expected black at ({x}, {y}), got {p:?}");
    }
}

#[test]
fn test_a_normal_cell_covers_the_page() {
    // The control.
    let p = at(page("Normal"), 25, 25);
    assert!(p.1 > 200 && p.0 < 40, "expected green, got {p:?}");
}
