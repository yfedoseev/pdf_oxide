//! Shading functions follow §7.10 for negative inputs and output ranges.
//!
//! ISO 32000-1:2008 Table 40: a Type 2 function is y = C0 + x^N × (C1 − C0);
//! when N is an integer, x may be negative, and x^N is the ordinary power, so
//! an even N gives a positive value. The evaluator computed |x|^N with the
//! sign of x. §7.10.1: a function's outputs are clipped to its /Range; the
//! Type 3 evaluator did not clip.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn assemble(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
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

/// A 200×50 page painted edge to edge by the axial shading `shading`.
fn page(shading: &str) -> Vec<u8> {
    let content = b"q 0 0 200 50 re W n /Sh0 sh Q\n".to_vec();
    assemble(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 50] /Contents 4 0 R \
           /Resources << /Shading << /Sh0 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        shading.as_bytes().to_vec(),
    ])
}

/// The grey level at 15 %, 50 % and 85 % of the width, mid-height.
fn greys(pdf: &[u8]) -> [u8; 3] {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("fixture parses");
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("page renders");
    let (w, h) = (img.width as usize, img.height as usize);
    let mut out = [0u8; 3];
    for (k, frac) in [0.15f32, 0.5, 0.85].iter().enumerate() {
        let x = ((w as f32 - 1.0) * frac) as usize;
        out[k] = img.data[((h / 2) * w + x) * 4];
    }
    out
}

#[test]
fn test_type_2_function_with_even_exponent_is_symmetric_about_zero() {
    // t runs from -1 at the left edge to 1 at the right; y = t², so the
    // gradient is white at both edges and black in the middle.
    let g = greys(&page(
        "<< /ShadingType 2 /ColorSpace /DeviceGray /Coords [0 0 200 0] /Domain [-1 1] \
         /Extend [true true] /Function << /FunctionType 2 /Domain [-1 1] \
         /C0 [0] /C1 [1] /N 2 >> >>",
    ));
    assert!(g[1] < 20, "black at t = 0: {g:?}");
    assert!(g[0] > 80, "(-0.7)² is 0.49, not -0.49 clamped to black: {g:?}");
    assert!(g[0].abs_diff(g[2]) <= 6, "the gradient is symmetric: {g:?}");
}

#[test]
fn test_type_2_function_with_odd_exponent_keeps_the_sign() {
    // y = 0.5 + 0.5·t³ over [-1, 1]: below mid-grey on the left, above on
    // the right.
    let g = greys(&page(
        "<< /ShadingType 2 /ColorSpace /DeviceGray /Coords [0 0 200 0] /Domain [-1 1] \
         /Extend [true true] /Function << /FunctionType 2 /Domain [-1 1] \
         /C0 [0.5] /C1 [1] /N 3 >> >>",
    ));
    assert!(g[0] < g[1] && g[1] < g[2], "{g:?}");
}

#[test]
fn test_type_3_function_output_is_clipped_to_its_range() {
    // The stitched function runs 0 → 1, but the stitching function's /Range
    // is [0 0.5]: nothing is lighter than mid-grey.
    let g = greys(&page(
        "<< /ShadingType 2 /ColorSpace /DeviceGray /Coords [0 0 200 0] \
         /Extend [true true] /Function << /FunctionType 3 /Domain [0 1] /Range [0 0.5] \
         /Bounds [] /Encode [0 1] /Functions [<< /FunctionType 2 /Domain [0 1] \
         /C0 [0] /C1 [1] /N 1 >>] >> >>",
    ));
    assert!(g[2] <= 130, "output past /Range was not clipped: {g:?}");
}
