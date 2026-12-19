//! A path filled and stroked by one operator is one object: its stroke does
//! not composite with its own fill.
//!
//! ISO 32000-1:2008 §11.7.4.4: `B`, `B*`, `b` and `b*` paint as if in a
//! knockout group — the stroke knocks out the fill beneath it, each
//! composited with the backdrop at its own alpha — and the group is painted
//! at alpha 1. The fill was painted on the page and the stroke over it, so a
//! half-transparent stroke showed the half-transparent fill through it.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A red page, then a blue fill and a green 20 pt stroke at alpha 0.5 by
/// `op` on the square `[0 0 100 100]`.
fn page(op: &str) -> Vec<u8> {
    let content =
        format!("1 0 0 rg 0 0 200 200 re f /GS0 gs 0 0 1 rg 0 1 0 RG 20 w 0 0 100 100 re {op}");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
         /Resources << /ExtGState << /GS0 << /ca 0.5 /CA 0.5 >> >> >> >>"
            .to_string(),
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

/// The RGB at PDF point (x, y).
fn at(op: &str, x: usize, y: usize) -> [u8; 3] {
    let doc = PdfDocument::from_bytes(page(op)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let i = ((h - 1 - y) * w + x) * 4;
    [img.data[i], img.data[i + 1], img.data[i + 2]]
}

fn near(got: [u8; 3], want: [u8; 3]) -> bool {
    got.iter().zip(want).all(|(g, w)| g.abs_diff(w) <= 6)
}

#[test]
fn test_stroke_knocks_out_the_fill_beneath_it() {
    // Inside the square, under the stroke: green over red only.
    let p = at("B", 95, 50);
    assert!(near(p, [128, 128, 0]), "{p:?}");
}

#[test]
fn test_fill_outside_the_stroke_is_unchanged() {
    let p = at("B", 50, 50);
    assert!(near(p, [128, 0, 128]), "{p:?}");
}

#[test]
fn test_closing_variant_knocks_out_too() {
    let p = at("b*", 95, 50);
    assert!(near(p, [128, 128, 0]), "{p:?}");
}
