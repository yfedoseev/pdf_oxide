//! Text recognised in an image that sits inside a form XObject lands on the
//! image as the page shows it, not at the form's own coordinates.
#![cfg(feature = "ocr")]

mod common;

use common::scan::{line, Scripted};
use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::ocr::{ocr_page_spans, OcrExtractOptions};
use pdf_oxide::PdfDocument;

fn page_with_scan_in_a_form() -> Vec<u8> {
    let (w, h) = (1000u32, 250u32);
    let mut samples = vec![77u8; (w * h) as usize];
    samples[0] = 0;
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /XObject << /Fm0 5 0 R >> >> /Contents 4 0 R >>"
                .to_vec(),
        ),
        // The form is drawn at half size, moved up the page.
        (4, 0, stream_body("", b"q 0.5 0 0 0.5 100 400 cm /Fm0 Do Q")),
        (
            5,
            0,
            stream_body(
                "/Type /XObject /Subtype /Form /BBox [0 0 1000 1000] /Matrix [1 0 0 1 40 60] \
                 /Resources << /XObject << /Im0 6 0 R >> >>",
                b"q 800 0 0 200 20 30 cm /Im0 Do Q",
            ),
        ),
        (
            6,
            0,
            stream_body(
                &format!(
                    "/Type /XObject /Subtype /Image /Width {w} /Height {h} \
                     /ColorSpace /DeviceGray /BitsPerComponent 8"
                ),
                &samples,
            ),
        ),
    ])
}

#[test]
fn test_text_read_from_an_image_in_a_form_lies_inside_the_image_on_the_page() {
    let doc = PdfDocument::from_bytes(page_with_scan_in_a_form()).expect("open");
    let image = doc.extract_images(0).expect("images").remove(0);
    let frame = *image.bbox().expect("placed");
    let engine = Scripted::new(vec![(77, vec![line("text in a form", 100.0, 60.0, 900.0, 120.0)])]);
    let spans = ocr_page_spans(&doc, 0, &engine, &OcrExtractOptions::default()).expect("spans");
    assert_eq!(spans.len(), 1);
    let b = spans[0].bbox;
    let slack = 0.5;
    assert!(
        b.x >= frame.x - slack
            && b.y >= frame.y - slack
            && b.x + b.width <= frame.x + frame.width + slack
            && b.y + b.height <= frame.y + frame.height + slack,
        "text {b:?} is outside the image {frame:?}"
    );
}
