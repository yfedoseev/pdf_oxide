//! A page that overprints and sets a blend mode keeps its process colours.
//!
//! Painting a page that sets a blend mode onto a transparent page group
//! (§11.4.7) met the overprint helper, which recovers a paint's coverage
//! from an opaque backdrop: over transparency a K-only fill painted with
//! `/OP true` came out pure black instead of process black. Such a page keeps
//! the paper as its backdrop, so its colours do not depend on whether some
//! other state on the page sets a blend mode.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A K-only fill under an overprinting state; `blend` adds an unused state
/// that sets `/BM /Multiply`.
fn page(blend: bool) -> Vec<u8> {
    let content = "/O gs 0 0 0 1 k 0 0 100 100 re f";
    let multiply = if blend { " /M << /BM /Multiply >>" } else { "" };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << /ExtGState << /O << /OP true /op true /OPM 1 >>{multiply} >> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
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

fn centre(blend: bool) -> [u8; 3] {
    let doc = PdfDocument::from_bytes(page(blend)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let i = (50 * img.width as usize + 50) * 4;
    [img.data[i], img.data[i + 1], img.data[i + 2]]
}

#[test]
fn test_an_overprinted_k_fill_is_process_black_on_a_page_that_blends() {
    assert_eq!(centre(false), [0x23, 0x1F, 0x20], "the control");
    assert_eq!(centre(true), [0x23, 0x1F, 0x20]);
}
