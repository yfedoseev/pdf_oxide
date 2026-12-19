//! Drawing a squiggly-underline annotation that has no appearance ends,
//! however wide its quadrilaterals.
//!
//! A `/Squiggly` markup annotation with no `/AP` is drawn as a zigzag under
//! each of its `/QuadPoints` quadrilaterals (Table 179), one turn every 2
//! units. The turns were produced by adding 2 to x until the quad's right
//! edge: a quad spanning 1e30 units asked for 5e29 of them, and at such
//! magnitudes adding 2 no longer changes x at all. The turns are now counted,
//! and a quad wider than a few thousand turns has them stretched.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;
use std::sync::mpsc;
use std::time::Duration;

fn squiggly(quad_right: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [4 0 R] >>".to_string(),
        format!(
            "<< /Type /Annot /Subtype /Squiggly /Rect [10 10 190 30] /C [1 0 0] \
             /QuadPoints [10 30 {quad_right} 30 10 10 {quad_right} 10] >>"
        ),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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

fn renders_in_time(pdf: Vec<u8>) {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let doc = PdfDocument::from_bytes(pdf).expect("open");
        let _ = tx.send(render_page(&doc, 0, &RenderOptions::default()).is_ok());
    });
    let rendered = rx
        .recv_timeout(Duration::from_secs(60))
        .expect("rendering did not finish");
    assert!(rendered, "rendering failed");
}

#[test]
fn test_a_squiggly_spanning_1e30_units_renders() {
    renders_in_time(squiggly("1000000000000000000000000000000.0"));
}

#[test]
fn test_an_ordinary_squiggly_still_renders() {
    renders_in_time(squiggly("190"));
}
