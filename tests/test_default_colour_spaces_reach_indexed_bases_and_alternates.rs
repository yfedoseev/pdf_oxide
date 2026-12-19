//! A page's DefaultGray stands in for DeviceGray where an Indexed space's
//! base or a Separation's alternate names it.
//!
//! ISO 32000-1:2008 §8.6.5.6: the substitution applies whichever way a
//! device colour space is selected, including "the base of an Indexed space"
//! and the alternate of a Separation or DeviceN when that alternate is used.
//! A bare `g` took DefaultGray; a palette or tint transform that ended in
//! DeviceGray painted the device grey.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// DefaultGray is CalGray with Gamma 1: grey 0.5 paints about sRGB 0.735.
const DEFAULT_GRAY: &str = "/DefaultGray [/CalGray << /WhitePoint [0.9505 1 1.089] /Gamma 1 >>]";

fn page(colour_spaces: &str, content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << /ColorSpace << {DEFAULT_GRAY} {colour_spaces} >> >> >>"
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

fn centre_grey(pdf: Vec<u8>) -> u8 {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    img.data[((h / 2) * w + w / 2) * 4]
}

#[test]
fn test_a_bare_grey_fill_takes_default_gray() {
    // The control.
    let g = centre_grey(page("", "0.5 g 0 0 100 100 re f"));
    assert!(g.abs_diff(187) <= 6, "expected about 187 (sRGB 0.735), got {g}");
}

#[test]
fn test_an_indexed_base_takes_default_gray() {
    let g =
        centre_grey(page("/Cs0 [/Indexed /DeviceGray 1 <0080>]", "/Cs0 cs 1 sc 0 0 100 100 re f"));
    assert!(g.abs_diff(187) <= 6, "expected about 187 (sRGB 0.735), got {g}");
}

#[test]
fn test_a_separation_alternate_takes_default_gray() {
    let g = centre_grey(page(
        "/Cs0 [/Separation /Spot /DeviceGray << /FunctionType 2 /Domain [0 1] /C0 [1] \
         /C1 [0.5] /N 1 >>]",
        "/Cs0 cs 1 sc 0 0 100 100 re f",
    ));
    assert!(g.abs_diff(187) <= 6, "expected about 187 (sRGB 0.735), got {g}");
}
