//! A calibrated colour space's `/BlackPoint` is the colour its black paints:
//! colours are scaled so that point maps to the output's black and the white
//! point stays white.
//!
//! ISO 32000-1:2008 Tables 63, 64 and 65: CalGray, CalRGB and Lab take an
//! optional `/BlackPoint` `[XB YB ZB]`, "the tristimulus value … of the
//! diffuse black point", default `[0 0 0]`. It was never read, so a space
//! declaring a raised black painted every tone as if its black were zero.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// The D65 white point.
const D65: &str = "/WhitePoint [0.9505 1 1.089]";
/// A black point at a fifth of the D65 white.
const BLACK_FIFTH: &str = "/BlackPoint [0.1901 0.2 0.2178]";

/// A 100 × 100 page whose content runs with colour space `/CS0` = `cs`;
/// object 5, when given, is an image XObject `/Im0`.
fn page(cs: &str, content: &str, image: Option<&str>) -> Vec<u8> {
    let xobject = if image.is_some() {
        "/XObject << /Im0 5 0 R >>"
    } else {
        ""
    };
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << /ColorSpace << /CS0 {cs} >> {xobject} >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    if let Some(image) = image {
        objects.push(image.to_string());
    }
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

/// The page's centre pixel at 72 dpi.
fn centre(pdf: Vec<u8>) -> [u8; 3] {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let i = ((img.height as usize / 2) * img.width as usize + img.width as usize / 2) * 4;
    [img.data[i], img.data[i + 1], img.data[i + 2]]
}

fn fill(cs: &str, colour: &str) -> [u8; 3] {
    centre(page(cs, &format!("/CS0 cs {colour} sc 0 0 100 100 re f"), None))
}

fn near(got: [u8; 3], want: u8) -> bool {
    got.iter().all(|c| c.abs_diff(want) <= 4)
}

#[test]
fn test_cal_gray_black_point_darkens_its_tones() {
    // Y = 0.5 paints sRGB 188; with the black at 0.2 it is (0.5 − 0.2) / 0.8
    // = 0.375, sRGB 165.
    let plain = fill(&format!("[/CalGray << {D65} >>]"), "0.5");
    let black = fill(&format!("[/CalGray << {D65} {BLACK_FIFTH} >>]"), "0.5");
    assert!(near(plain, 188), "no black point: {plain:?}");
    assert!(near(black, 165), "black point at 0.2: {black:?}");
}

#[test]
fn test_cal_rgb_black_point_darkens_its_tones() {
    // The sRGB primaries' matrix: 0.5 0.5 0.5 is linear grey 0.5.
    let matrix = "/Matrix [0.4124 0.2126 0.0193 0.3576 0.7152 0.1192 0.1805 0.0722 0.9505]";
    let plain = fill(&format!("[/CalRGB << {D65} {matrix} >>]"), "0.5 0.5 0.5");
    let black = fill(&format!("[/CalRGB << {D65} {BLACK_FIFTH} {matrix} >>]"), "0.5 0.5 0.5");
    assert!(near(plain, 188), "no black point: {plain:?}");
    assert!(near(black, 165), "black point at 0.2: {black:?}");
}

#[test]
fn test_lab_black_point_darkens_its_tones() {
    // L* 70 is Y 0.4075, sRGB 171; with the black at 0.2, Y 0.2594, sRGB 139.
    let plain = fill(&format!("[/Lab << {D65} >>]"), "70 0 0");
    let black = fill(&format!("[/Lab << {D65} {BLACK_FIFTH} >>]"), "70 0 0");
    assert!(near(plain, 171), "no black point: {plain:?}");
    assert!(near(black, 139), "black point at 0.2: {black:?}");
}

#[test]
fn test_cal_gray_image_black_point_darkens_its_tones() {
    let image = "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /CS0 \
                 /BitsPerComponent 8 /Filter /ASCIIHexDecode /Length 3 >>\nstream\n80>\nendstream";
    let draw = "q 100 0 0 100 0 0 cm /Im0 Do Q";
    let plain = centre(page(&format!("[/CalGray << {D65} >>]"), draw, Some(image)));
    let black = centre(page(&format!("[/CalGray << {D65} {BLACK_FIFTH} >>]"), draw, Some(image)));
    assert!(near(plain, 188), "no black point: {plain:?}");
    assert!(near(black, 165), "black point at 0.2: {black:?}");
}

#[test]
fn test_black_point_not_below_white_is_ignored() {
    // A black point at or above the white cannot be mapped to black.
    let plain = fill(&format!("[/CalGray << {D65} >>]"), "0.5");
    let bad = fill(&format!("[/CalGray << {D65} /BlackPoint [1 1 2] >>]"), "0.5");
    assert_eq!(plain, bad);
}
