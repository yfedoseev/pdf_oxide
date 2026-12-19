//! A shading pattern's own /ExtGState is in effect while it paints.
//!
//! ISO 32000-1 Table 76: a shading pattern's /ExtGState holds "graphics state
//! parameters to be put into effect temporarily while the shading pattern is
//! painted". The renderer read the pattern's type, shading, matrix and
//! background, and ignored this entry, so a pattern that asks for 50% opacity
//! painted fully opaque.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 100x100 page filled with a solid red axial shading pattern whose
/// /ExtGState sets the fill alpha to 0.5.
fn pattern_pdf() -> Vec<u8> {
    let content = "/Pattern cs /P0 scn 0 0 100 100 re f\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /Pattern << /P0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Pattern /PatternType 2 /Shading 6 0 R /ExtGState << /ca 0.5 >> >>".to_string(),
        "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 100 0] /Extend [true true] \
         /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [1 0 0] /N 1 >> >>"
            .to_string(),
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

#[test]
fn test_a_shading_patterns_extgstate_alpha_is_applied() {
    let doc = PdfDocument::from_bytes(pattern_pdf()).expect("parse");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = pdf_oxide::rendering::ImageFormat::RawRgba8;
    let img = render_page(&doc, 0, &opts).expect("render");
    let (w, h) = (img.width as usize, img.height as usize);
    let at = (h / 2 * w + w / 2) * 4;
    let (r, g, b) = (img.data[at], img.data[at + 1], img.data[at + 2]);
    // Half-transparent red over white is pink, (255, ~128, ~128); opaque red
    // would be (255, 0, 0).
    assert!(r > 240, "red channel: {r}");
    assert!(
        (100..=160).contains(&g) && (100..=160).contains(&b),
        "not half-transparent: ({r}, {g}, {b})"
    );
}
