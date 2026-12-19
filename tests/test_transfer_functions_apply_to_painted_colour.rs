//! A graphics state's transfer function maps each painted colour component,
//! and automatic stroke adjustment keeps a hairline whole.
//!
//! ISO 32000-1:2008 §10.4, Table 58: the transfer function "shall be called"
//! with each device colour component; `/TR2` is the same entry and takes
//! precedence over `/TR`, and `/TR2 /Default` restores the default (the
//! identity on a screen). The specification's own example is the inverting
//! `f(x) = 1 − x`. §10.6.5: with `/SA true` a thin stroke is adjusted to the
//! device grid so it does not vanish. The renderer read neither entry.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// `f(x) = 1 − x`.
const INVERT: &str = "<< /FunctionType 2 /Domain [0 1] /C0 [1] /C1 [0] /N 1 >>";

/// A 100 pt page drawing `content` with the graphics states `gs` (the
/// inner entries of `/ExtGState`), and one 1×1 black DeviceGray image `/Im0`.
fn page(gs: &str, content: &str) -> Vec<u8> {
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << /ExtGState << {gs} >> /XObject << /Im0 5 0 R >> >> >>"
        )
        .into_bytes(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
    ];
    let mut image = b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 \
        /ColorSpace /DeviceGray /BitsPerComponent 8 /Length 1 >>\nstream\n"
        .to_vec();
    image.push(0);
    image.extend_from_slice(b"\nendstream");
    objects.push(image);
    let mut pdf = b"%PDF-1.4\n".to_vec();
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

/// The rendered page at 72 dpi as (width, height, RGBA bytes).
fn render(pdf: Vec<u8>) -> (usize, usize, Vec<u8>) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    (img.width as usize, img.height as usize, img.data)
}

/// The red channel at the page centre.
fn centre_red(pdf: Vec<u8>) -> u8 {
    let (w, h, data) = render(pdf);
    data[((h / 2) * w + w / 2) * 4]
}

#[test]
fn test_inverting_transfer_function_turns_a_black_fill_white() {
    let red = centre_red(page(&format!("/GS0 << /TR {INVERT} >>"), "/GS0 gs 0 g 0 0 100 100 re f"));
    assert!(red >= 250, "0 g under f(x) = 1 − x is white, got {red}");
}

#[test]
fn test_tr2_takes_precedence_over_tr() {
    let red = centre_red(page(
        &format!("/GS0 << /TR {INVERT} /TR2 /Identity >>"),
        "/GS0 gs 0 g 0 0 100 100 re f",
    ));
    assert!(red <= 5, "/TR2 /Identity wins over an inverting /TR, got {red}");
    let red = centre_red(page(
        &format!("/GS0 << /TR /Identity /TR2 {INVERT} >>"),
        "/GS0 gs 0 g 0 0 100 100 re f",
    ));
    assert!(red >= 250, "an inverting /TR2 wins over /TR /Identity, got {red}");
}

#[test]
fn test_tr2_default_resets_an_earlier_transfer_function() {
    let red = centre_red(page(
        &format!("/GS0 << /TR {INVERT} >> /GS1 << /TR2 /Default >>"),
        "/GS0 gs /GS1 gs 0 g 0 0 100 100 re f",
    ));
    assert!(red <= 5, "/TR2 /Default restores the identity, got {red}");
}

#[test]
fn test_transfer_function_maps_an_images_samples() {
    let red =
        centre_red(page(&format!("/GS0 << /TR {INVERT} >>"), "/GS0 gs 100 0 0 100 0 0 cm /Im0 Do"));
    assert!(red >= 250, "a black image under f(x) = 1 − x is white, got {red}");
}

#[test]
fn test_stroke_adjustment_keeps_a_hairline_unbroken() {
    // A 0.1 pt horizontal line across the page at y = 50.3.
    let (w, h, data) = render(page("/GS0 << /SA true >>", "/GS0 gs 0.1 w 0 50.3 m 100 50.3 l S"));
    let dark_in_column = |x: usize| {
        (40..60).any(|y| {
            let i = ((h - 1 - y) * w + x) * 4;
            data[i] < 128
        })
    };
    assert!((5..95).all(dark_in_column), "the hairline has gaps");
}
