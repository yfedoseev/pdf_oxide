//! A /DefaultCMYK ICCBased space whose profile cannot be used paints through
//! its /Alternate DeviceCMYK, once.
//!
//! ISO 32000-1:2008 §8.6.5.5: an ICCBased space that cannot be used falls
//! back to its /Alternate; §8.6.5.6: a DeviceCMYK paint takes /DefaultCMYK.
//! When /DefaultCMYK is such a space with /Alternate /DeviceCMYK, the
//! fallback substituted /DefaultCMYK again, round and round, until the
//! nesting guard painted the first component as grey: white came out black.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn page(content: &str) -> Vec<u8> {
    let profile = "not an ICC profile";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /ColorSpace << /DefaultCMYK [/ICCBased 5 0 R] >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /N 4 /Alternate /DeviceCMYK /Length {} >>\nstream\n{profile}\nendstream",
            profile.len()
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
fn test_no_ink_under_an_unusable_default_cmyk_is_white() {
    let p = centre(page("0 g 0 0 100 100 re f 0 0 0 0 k 0 0 100 100 re f"));
    assert!(p.0 > 240 && p.1 > 240 && p.2 > 240, "expected white, got {p:?}");
}

#[test]
fn test_full_black_ink_under_an_unusable_default_cmyk_is_dark() {
    let p = centre(page("0 0 0 1 k 0 0 100 100 re f"));
    assert!(p.0 < 60 && p.1 < 60 && p.2 < 60, "expected near black, got {p:?}");
}
