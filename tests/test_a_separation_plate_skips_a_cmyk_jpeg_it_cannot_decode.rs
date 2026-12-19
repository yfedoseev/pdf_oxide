//! A CMYK JPEG that a plate cannot decode (here: its frame header declares more
//! samples than any decode accepts) leaves that image off the plates, with a report,
//! and the plate still renders: one image must not fail the separation of the page.
#![cfg(feature = "rendering")]

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::rendering::render_separation;
use pdf_oxide::PdfDocument;

fn jpeg_declaring_a_huge_frame() -> Vec<u8> {
    let mut out = Vec::new();
    jpeg_encoder::Encoder::new(&mut out, 90)
        .encode(&[255u8, 0, 0, 0], 1, 1, jpeg_encoder::ColorType::Cmyk)
        .expect("encode cmyk jpeg");
    let sof = out
        .windows(2)
        .position(|p| p == [0xFF, 0xC0])
        .expect("baseline SOF0");
    out[sof + 5..sof + 9].copy_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
    out
}

#[test]
fn test_a_cmyk_jpeg_the_plate_cannot_decode_is_skipped_with_a_report() {
    let jpeg = jpeg_declaring_a_huge_frame();
    let content = "0 0 0 1 k 10 10 20 20 re f q 40 0 0 40 50 50 cm /Im1 Do Q";
    let mut image = format!(
        "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceCMYK \
         /BitsPerComponent 8 /Filter /DCTDecode /Length {} >>\nstream\n",
        jpeg.len()
    )
    .into_bytes();
    image.extend_from_slice(&jpeg);
    image.extend_from_slice(b"\nendstream");
    let pdf = build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
              /Resources << /XObject << /Im1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (
            4,
            0,
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        ),
        (5, 0, image),
    ]);
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let plate = render_separation(&doc, 0, "Black", 72).expect("the plate still renders");
    // The rectangle drawn before the image is on the plate.
    let w = plate.width as usize;
    assert!(plate.data[(100 - 20) * w + 20] > 200, "the vector ink is on the plate");
    let skipped: Vec<String> = doc
        .structured_warnings()
        .into_iter()
        .filter(|x| x.category == WarningCategory::ContentSkipped)
        .map(|x| x.message)
        .collect();
    assert!(!skipped.is_empty(), "the image left off the plate is reported");
}
