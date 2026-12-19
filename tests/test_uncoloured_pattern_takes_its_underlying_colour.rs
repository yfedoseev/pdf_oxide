//! An uncoloured tiling pattern paints in the colour its `scn` operands give
//! in the pattern space's underlying colour space.
//!
//! ISO 32000-1:2008 §8.7.3.3: for a PaintType 2 pattern, the colour space is
//! `[/Pattern underlying]` and `scn` takes the underlying space's components
//! before the pattern name. The renderer converted those components only for
//! device spaces: a Separation or DeviceN underlying space fell back to grey
//! from the first component, and Lab or CalRGB values were read as RGB.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn page(underlying: &str, operands: &str) -> Vec<u8> {
    build(underlying, &format!("/Cs0 cs {operands} /P0 scn 0 0 100 100 re f"))
}

/// The same pattern as a stroking colour: a line 20 pt wide across the
/// middle of the page.
fn stroked_page(underlying: &str, operands: &str) -> Vec<u8> {
    build(underlying, &format!("/Cs0 CS {operands} /P0 SCN 20 w 0 50 m 100 50 l S"))
}

fn build(underlying: &str, content: &str) -> Vec<u8> {
    let cell = "0 0 10 10 re f";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << /ColorSpace << /Cs0 [/Pattern {underlying}] >> \
             /Pattern << /P0 5 0 R >> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /Pattern /PatternType 1 /PaintType 2 /TilingType 1 /BBox [0 0 10 10] \
             /XStep 10 /YStep 10 /Resources << >> /Length {} >>\nstream\n{cell}\nendstream",
            cell.len()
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

fn centre(pdf: Vec<u8>) -> (u8, u8, u8) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let i = ((h / 2) * w + w / 2) * 4;
    (img.data[i], img.data[i + 1], img.data[i + 2])
}

#[test]
fn test_separation_underlying_space_paints_the_ink_colour() {
    // Tint 1 of a spot whose alternate is CMYK 0 1 1 0: red.
    let p = centre(page(
        "[/Separation /Spot /DeviceCMYK << /FunctionType 2 /Domain [0 1] \
         /C0 [0 0 0 0] /C1 [0 1 1 0] /N 1 >>]",
        "1",
    ));
    assert!(p.0 > 180 && p.1 < 90 && p.2 < 90, "expected red, got {p:?}");
}

#[test]
fn test_devicen_underlying_space_paints_the_ink_colour() {
    let p = centre(page(
        "[/DeviceN [/Spot] /DeviceCMYK << /FunctionType 2 /Domain [0 1] \
         /C0 [0 0 0 0] /C1 [0 1 1 0] /N 1 >>]",
        "1",
    ));
    assert!(p.0 > 180 && p.1 < 90 && p.2 < 90, "expected red, got {p:?}");
}

#[test]
fn test_lab_underlying_space_is_converted_not_read_as_rgb() {
    // L* 50, a* 0, b* 0 is a neutral mid grey; read as RGB it is pure red.
    let p = centre(page(
        "[/Lab << /WhitePoint [0.9505 1 1.089] /Range [-100 100 -100 100] >>]",
        "50 0 0",
    ));
    let spread = p.0.max(p.1).max(p.2) - p.0.min(p.1).min(p.2);
    assert!(spread < 20 && (90..160).contains(&p.0), "expected mid grey, got {p:?}");
}

#[test]
fn test_rgb_underlying_space_paints_its_colour() {
    // The control.
    let p = centre(page("/DeviceRGB", "0 0 1"));
    assert!(p.2 > 200 && p.0 < 50 && p.1 < 50, "expected blue, got {p:?}");
}

#[test]
fn test_separation_underlying_space_strokes_the_ink_colour() {
    let p = centre(stroked_page(
        "[/Separation /Spot /DeviceCMYK << /FunctionType 2 /Domain [0 1] \
         /C0 [0 0 0 0] /C1 [0 1 1 0] /N 1 >>]",
        "1",
    ));
    assert!(p.0 > 180 && p.1 < 90 && p.2 < 90, "expected red, got {p:?}");
}
