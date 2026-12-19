//! A stroke painted with a shading pattern takes the stroking alpha.
//!
//! ISO 32000-1:2008 Table 58: `CA` is the constant alpha for stroking and
//! `ca` for everything else. A stroke whose colour is a shading pattern was
//! composited with `ca`, so `/CA 0.3 /ca 1` stroked an opaque gradient.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn page(stroke: &str) -> Vec<u8> {
    let content = format!("/GS0 gs 20 w {stroke} 0 50 m 100 50 l S");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /ExtGState << /GS0 << /CA 0.3 /ca 1 >> >> /Pattern << /Sh0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /PatternType 2 /Shading << /ShadingType 2 /ColorSpace /DeviceGray \
         /Coords [0 0 100 0] /Extend [true true] \
         /Function << /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [0] /N 1 >> >> >>"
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

fn centre_grey(pdf: Vec<u8>) -> u8 {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    img.data[((h / 2) * w + w / 2) * 4]
}

#[test]
fn test_shading_pattern_stroke_is_composited_at_ca() {
    // Black at 30 % over white: 255 × 0.7 ≈ 178.
    let g = centre_grey(page("/Pattern CS /Sh0 SCN"));
    assert!(g.abs_diff(178) <= 8, "expected ~178, got {g}");
}

#[test]
fn test_plain_stroke_is_composited_at_ca() {
    // The control: a device-colour stroke under the same state.
    let g = centre_grey(page("0 G"));
    assert!(g.abs_diff(178) <= 8, "expected ~178, got {g}");
}
