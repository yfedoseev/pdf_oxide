//! A CalRGB colour space's white paints white, whatever its white point.
//!
//! ISO 32000-1:2008 §8.6.5.3: `/WhitePoint` is the space's diffuse white in
//! CIE XYZ, and components 1 1 1 are that white. Output to sRGB, whose white
//! is D65, has to carry the space's white to sRGB's; converting the XYZ of a
//! D50 space with the D65 matrix as it stood painted its white pale yellow,
//! in fills and images alike.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page filled with 1 1 1 in a CalRGB space with a D50 white point and the
/// D50-adapted sRGB primaries, gamma 2.2.
fn page() -> Vec<u8> {
    let content = "/CS0 cs 1 1 1 sc 0 0 100 100 re f";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /ColorSpace << /CS0 [/CalRGB << /WhitePoint [0.9642 1 0.82491] \
         /Gamma [2.2 2.2 2.2] /Matrix [0.4361 0.2225 0.0139 0.3851 0.7169 0.0971 \
         0.1431 0.0606 0.7141] >>] >> >> >>"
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

#[test]
fn test_calrgb_white_paints_white() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let i = (50 * img.width as usize + 50) * 4;
    let px = [img.data[i], img.data[i + 1], img.data[i + 2]];
    assert!(px.iter().all(|&c| c >= 250), "white, not tinted: {px:?}");
}
