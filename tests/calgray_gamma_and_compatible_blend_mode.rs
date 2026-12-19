//! CalGray fill colours apply their gamma, and `Compatible` in a `/BM` array
//! is a blend mode like the others.
//!
//! ISO 32000-1:2008 §8.6.5.2: a CalGray component A is converted to
//! luminance as A^Gamma; a fill colour in `[/CalGray << /Gamma 2.2 … >>]`
//! was painted as DeviceGray A, while a CalGray image did apply the gamma.
//! Table 136: `Compatible` is a standard blend mode name, equivalent to
//! Normal; in a `/BM` array the first name the reader recognises is used, so
//! `[/Compatible /Multiply]` is Normal, not Multiply.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn page(resources: &str, content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << {resources} >> >>"
        ),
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

fn centre(pdf: Vec<u8>) -> (u8, u8, u8) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let i = ((h / 2) * w + w / 2) * 4;
    (img.data[i], img.data[i + 1], img.data[i + 2])
}

#[test]
fn test_calgray_fill_applies_its_gamma() {
    // A = 0.5: at Gamma 2.2 the luminance is 0.5^2.2 ≈ 0.22 (about 128 in
    // sRGB), at Gamma 1 it is 0.5 (about 188). Painted as DeviceGray, both
    // come out the same.
    let space = |gamma: &str| {
        format!(
            "/ColorSpace << /Cs0 [/CalGray << /WhitePoint [0.9505 1 1.089] /Gamma {gamma} >>] >>"
        )
    };
    let g22 = centre(page(&space("2.2"), "/Cs0 cs 0.5 sc 0 0 100 100 re f")).0;
    let g1 = centre(page(&space("1"), "/Cs0 cs 0.5 sc 0 0 100 100 re f")).0;
    assert!(g1 > g22 + 30, "Gamma 2.2 must paint darker than Gamma 1: {g22} vs {g1}");
}

#[test]
fn test_compatible_first_in_a_blend_array_is_normal() {
    // Red over a green backdrop: Normal paints red; Multiply paints black.
    let p = centre(page(
        "/ExtGState << /GS0 << /BM [/Compatible /Multiply] >> >>",
        "0 1 0 rg 0 0 100 100 re f /GS0 gs 1 0 0 rg 0 0 100 100 re f",
    ));
    assert!(p.0 > 200 && p.1 < 60, "Compatible is Normal: expected red, got {p:?}");
}

#[test]
fn test_multiply_first_in_a_blend_array_is_multiply() {
    // The control.
    let p = centre(page(
        "/ExtGState << /GS0 << /BM [/Multiply /Normal] >> >>",
        "0 1 0 rg 0 0 100 100 re f /GS0 gs 1 0 0 rg 0 0 100 100 re f",
    ));
    assert!(p.0 < 60 && p.1 < 60, "Multiply of red over green is black: {p:?}");
}
