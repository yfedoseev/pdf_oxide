//! A separation plate paints an upscaled image without smoothing unless the
//! image asks for it.
//!
//! ISO 32000-1:2008 §8.9.5.3: `/Interpolate` (default false) asks for
//! smoothing when an image's samples are coarser than the device; without
//! it each sample is a hard-edged block, as the page renderer paints it. The
//! plate renderer always resampled bilinearly, ramping across every block
//! boundary.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::render_separation;
use pdf_oxide::PdfDocument;

/// A 40x40 page showing a 2x2 image in a `/Separation /Black` space, samples
/// `0 255 255 0`, scaled to the whole page; `interpolate` in its dictionary.
fn page(interpolate: &str) -> Vec<u8> {
    let content = b"q 40 0 0 40 0 0 cm /Im Do Q";
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    let mut obj = |pdf: &mut Vec<u8>, body: &[u8]| {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", offsets.len()).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    obj(&mut pdf, b"<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut pdf, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut pdf,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 40 40] /Contents 4 0 R \
          /Resources << /XObject << /Im 5 0 R >> >> >>",
    );
    let mut s = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    s.extend_from_slice(content);
    s.extend_from_slice(b"\nendstream");
    obj(&mut pdf, &s);
    let mut s = format!(
        "<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /BitsPerComponent 8 \
         /ColorSpace [/Separation /Black /DeviceCMYK << /FunctionType 2 /Domain [0 1] \
         /C0 [0 0 0 0] /C1 [0 0 0 1] /N 1 >>] {interpolate} /Length 4 >>\nstream\n"
    )
    .into_bytes();
    s.extend_from_slice(&[0, 255, 255, 0]);
    s.extend_from_slice(b"\nendstream");
    obj(&mut pdf, &s);
    let xref = pdf.len();
    let n = offsets.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// How many plate pixels lie strictly between empty and full ink.
fn intermediate_pixels(interpolate: &str) -> usize {
    let doc = PdfDocument::from_bytes(page(interpolate)).unwrap();
    let plate = render_separation(&doc, 0, "Black", 72).unwrap();
    plate.data.iter().filter(|&&v| v > 20 && v < 235).count()
}

#[test]
fn test_without_interpolate_the_blocks_have_hard_edges() {
    assert_eq!(intermediate_pixels(""), 0);
}

#[test]
fn test_with_interpolate_true_the_blocks_are_smoothed() {
    assert!(intermediate_pixels("/Interpolate true") > 0);
}
