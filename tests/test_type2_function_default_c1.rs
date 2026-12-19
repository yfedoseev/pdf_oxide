//! A Type 2 function without `/C1` ends at 1.0 in every output.
//!
//! ISO 32000-1:2008 §7.10.3, Table 40: `/C1` defaults to `[1.0]`, and the
//! function has as many outputs as `/C0` has entries. The default filled only
//! the first output with 1.0 and the others with 0.0, so an RGB axial
//! shading from black with no `/C1` ended red instead of white.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page painted by an axial RGB shading from x 0 to x 100 whose function
/// has `/C0 [0 0 0]` and `c1`.
fn page(c1: &str) -> Vec<u8> {
    let content = "/Sh0 sh";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /Shading << /Sh0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 100 0] /Extend [true true] \
             /Function << /FunctionType 2 /Domain [0 1] /C0 [0 0 0] {c1} /N 1 >> >>"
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

/// The RGB of the pixel at PDF point (x, 50).
fn rgb_at(c1: &str, x: usize) -> [u8; 3] {
    let doc = PdfDocument::from_bytes(page(c1)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let w = img.width as usize;
    let i = (50 * w + x) * 4;
    [img.data[i], img.data[i + 1], img.data[i + 2]]
}

#[test]
fn test_missing_c1_ends_white() {
    let end = rgb_at("", 99);
    assert!(end.iter().all(|&c| c > 230), "the x = 1 end is white: {end:?}");
    let start = rgb_at("", 0);
    assert!(start.iter().all(|&c| c < 25), "the x = 0 end is black: {start:?}");
}

#[test]
fn test_explicit_c1_is_used() {
    let end = rgb_at("/C1 [0 0 1]", 99);
    assert!(end[0] < 25 && end[1] < 25 && end[2] > 230, "{end:?}");
}
