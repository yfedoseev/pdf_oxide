//! An axial shading reads `/Coords`, `/Domain` and `/Extend` through indirect
//! references, and one whose function cannot be evaluated is reported rather
//! than silently painted as a black-to-white ramp.
//!
//! Page: 100 x 100 pt, white, painted with `/Sh0 sh`. Object 5 is a Type 2
//! (axial) shading in DeviceRGB whose function runs linearly from red
//! (t = 0) to blue (t = 1).
//!
//! - `/Coords 6 0 R` = `[0 0 100 0]`: x 5 is about (241, 0, 14) and x 94 about
//!   (14, 0, 241).
//! - `/Coords [0 0 100 0] /Domain 6 0 R` = `[0 0.5]`: x 94 maps to t = 0.4725,
//!   about (135, 0, 120).
//! - `/Coords [25 0 75 0] /Extend 6 0 R` = `[true true]`: x 10 is red and x 90
//!   blue (the shading extends past both ends); not white.
//! - `/Function << /FunctionType 7 >>`, an undefined type: a structured warning
//!   naming the shading or function is emitted.
//!
//! ISO 32000-1:2008 §7.3.10 (any array may be an indirect object), §8.7.4.5.3
//! and Table 80 (`/Coords`, `/Domain`, `/Extend` of an axial shading), §7.10.1
//! (FunctionType is 0, 2, 3 or 4).
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

const TOL: i32 = 12;
const RED_TO_BLUE: &str = "<< /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >>";

fn build(objects: &[String]) -> Vec<u8> {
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

/// A page painting the axial shading whose entries besides the type, space
/// and function are `entries`, with `function` as `/Function`; object 6 is
/// `indirect`.
fn shading_page(entries: &str, function: &str, indirect: &str) -> Vec<u8> {
    let content = "/Sh0 sh";
    build(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /Shading << /Sh0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!("<< /ShadingType 2 /ColorSpace /DeviceRGB {entries} /Function {function} >>"),
        indirect.to_string(),
    ])
}

fn render(pdf: Vec<u8>) -> (PdfDocument, pdf_oxide::rendering::RenderedImage) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    (doc, img)
}

fn rgb_at(img: &pdf_oxide::rendering::RenderedImage, x: usize, y: usize) -> [i32; 3] {
    let (w, h) = (img.width as usize, img.height as usize);
    let i = ((h - 1 - y) * w + x) * 4;
    [
        i32::from(img.data[i]),
        i32::from(img.data[i + 1]),
        i32::from(img.data[i + 2]),
    ]
}

fn assert_near(got: [i32; 3], want: [i32; 3], what: &str) {
    assert!(
        got.iter().zip(want).all(|(g, w)| (g - w).abs() <= TOL),
        "{what}: got {got:?}, expected {want:?} (±{TOL})"
    );
}

#[test]
fn test_an_indirect_coords_array_still_paints_the_shading() {
    let (_, img) = render(shading_page("/Coords 6 0 R", RED_TO_BLUE, "[0 0 100 0]"));
    assert_near(rgb_at(&img, 5, 50), [241, 0, 14], "near the start of the axis");
    assert_near(rgb_at(&img, 94, 50), [14, 0, 241], "near the end of the axis");
}

#[test]
fn test_an_indirect_domain_is_applied() {
    let (_, img) =
        render(shading_page("/Coords [0 0 100 0] /Domain 6 0 R", RED_TO_BLUE, "[0 0.5]"));
    assert_near(rgb_at(&img, 94, 50), [135, 0, 120], "t = 0.4725 under Domain [0 0.5]");
}

#[test]
fn test_an_indirect_extend_array_is_applied() {
    let (_, img) =
        render(shading_page("/Coords [25 0 75 0] /Extend 6 0 R", RED_TO_BLUE, "[true true]"));
    assert_near(rgb_at(&img, 10, 50), [255, 0, 0], "extended before the start");
    assert_near(rgb_at(&img, 90, 50), [0, 0, 255], "extended past the end");
}

#[test]
fn test_a_shading_whose_function_cannot_be_evaluated_is_reported() {
    let (doc, _) = render(shading_page(
        "/Coords [0 0 100 0]",
        "<< /FunctionType 7 /Domain [0 1] >>",
        "null",
    ));
    let warnings = doc.structured_warnings();
    assert!(
        warnings.iter().any(|w| {
            let m = w.message.to_lowercase();
            m.contains("shading") || m.contains("function")
        }),
        "an axial shading with an undefined function type painted with no \
         warning; warnings: {:?}",
        warnings.iter().map(|w| &w.message).collect::<Vec<_>>()
    );
}
