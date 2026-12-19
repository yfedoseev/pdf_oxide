//! CIE-based colours are adapted from their white point to the output's.
//!
//! ISO 32000-1:2008 §8.6.5.4 and Table 70: under the default
//! RelativeColorimetric intent, the source white point maps to the white of
//! the output medium. Lab, CalRGB and CalGray values were converted to XYZ
//! relative to their `/WhitePoint` and fed straight into the D65 sRGB matrix,
//! so a D50 white (the common one) rendered yellowish.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

const D50: &str = "/WhitePoint [0.9642 1 0.8249]";

fn page(space: &str, operands: &str) -> Vec<u8> {
    let content = format!("/Cs0 cs {operands} sc 0 0 100 100 re f");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << /ColorSpace << /Cs0 {space} >> >> >>"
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

fn centre(pdf: Vec<u8>) -> (u8, u8, u8) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let i = ((h / 2) * w + w / 2) * 4;
    (img.data[i], img.data[i + 1], img.data[i + 2])
}

fn neutral((r, g, b): (u8, u8, u8), tolerance: u8) -> bool {
    r.max(g).max(b) - r.min(g).min(b) <= tolerance
}

#[test]
fn test_lab_d50_white_renders_white() {
    let p = centre(page(&format!("[/Lab << {D50} /Range [-100 100 -100 100] >>]"), "100 0 0"));
    assert!(p.0 >= 250 && p.1 >= 250 && p.2 >= 250, "{p:?}");
}

#[test]
fn test_lab_d50_mid_grey_is_neutral() {
    let p = centre(page(&format!("[/Lab << {D50} /Range [-100 100 -100 100] >>]"), "50 0 0"));
    assert!(neutral(p, 4), "L* 50, a* b* 0 is neutral: {p:?}");
}

#[test]
fn test_calrgb_d50_white_renders_white() {
    let p = centre(page(&format!("[/CalRGB << {D50} >>]"), "1 1 1"));
    assert!(p.0 >= 250 && p.1 >= 250 && p.2 >= 250, "{p:?}");
}

#[test]
fn test_calgray_d50_grey_is_neutral() {
    let p = centre(page(&format!("[/CalGray << {D50} >>]"), "0.5"));
    assert!(neutral(p, 4), "{p:?}");
}
