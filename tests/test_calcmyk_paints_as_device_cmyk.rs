//! A CalCMYK colour space paints as DeviceCMYK.
//!
//! ISO 32000-1:2008 §8.6.5.1: CalCMYK is reserved and "shall be treated as
//! DeviceCMYK" (PDF 1.2's calibrated CMYK is not defined further). The
//! family name was not recognised, so a CalCMYK fill took its first
//! component as a grey level: 0 1 0 0 (magenta) painted black.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page with a CalCMYK magenta rectangle on the left and a DeviceCMYK
/// one on the right.
fn page() -> Vec<u8> {
    let content = "/CS0 cs 0 1 0 0 sc 0 0 50 50 re f 0 1 0 0 k 50 0 50 50 re f";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 50] /Contents 4 0 R \
         /Resources << /ColorSpace << /CS0 [/CalCMYK << /WhitePoint [0.9505 1 1.089] >>] >> >> >>"
            .to_string(),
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

#[test]
fn test_calcmyk_fill_matches_the_device_cmyk_fill() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let w = img.width as usize;
    let at = |x: usize| {
        let i = (25 * w + x) * 4;
        (img.data[i], img.data[i + 1], img.data[i + 2])
    };
    let (cal, device) = (at(25), at(75));
    assert!(device.0 > 150 && device.1 < 100, "DeviceCMYK magenta: {device:?}");
    assert_eq!(cal, device);
}
