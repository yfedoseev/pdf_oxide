//! A page that draws thousands of images, or one image of a size no
//! recogniser could take, costs a bounded amount of work: the images beyond
//! the limits are not decoded, and the samples handed to the recogniser on a
//! page stay under a budget however many images there are.
#![cfg(feature = "ocr")]

mod common;

use common::scan::{scan_page, Placed, Scripted};
use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::ocr::{ocr_page_spans, OcrExtractOptions};
use pdf_oxide::PdfDocument;

/// `count` distinct 16 x 16 images, and one image that claims 20000 x 20000
/// samples with a few bytes of data.
fn page_of_thousands_and_one_huge_image(count: u32) -> Vec<u8> {
    let first = 6u32;
    let mut xobjects = String::new();
    let mut content = String::new();
    for n in 0..count {
        xobjects.push_str(&format!("/Im{n} {} 0 R ", first + n));
        content.push_str(&format!(
            "q 20 0 0 20 {} {} cm /Im{n} Do Q\n",
            10 + n % 500,
            10 + n / 500
        ));
    }
    let huge = first + count;
    xobjects.push_str(&format!("/Huge {huge} 0 R "));
    content.push_str("q 500 0 0 500 50 50 cm /Huge Do Q\n");
    let mut objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                 /Resources << /XObject << {xobjects}>> >> /Contents 4 0 R >>"
            )
            .into_bytes(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ];
    for n in 0..count {
        let mut samples = vec![(n % 251) as u8 + 1; 16 * 16];
        samples[0] = (n / 251) as u8;
        samples[1] = (n % 7) as u8 * 30;
        objects.push((
            first + n,
            0,
            stream_body(
                "/Type /XObject /Subtype /Image /Width 16 /Height 16 \
                 /ColorSpace /DeviceGray /BitsPerComponent 8",
                &samples,
            ),
        ));
    }
    objects.push((
        huge,
        0,
        stream_body(
            "/Type /XObject /Subtype /Image /Width 20000 /Height 20000 \
             /ColorSpace /DeviceGray /BitsPerComponent 8",
            &[7u8; 16],
        ),
    ));
    build_pdf_from_objects(&objects)
}

#[test]
fn test_thousands_of_images_and_one_huge_one_cost_a_bounded_number_of_recognitions() {
    let doc = PdfDocument::from_bytes(page_of_thousands_and_one_huge_image(5000)).expect("open");
    let engine = Scripted::new(vec![]);
    let _ = ocr_page_spans(&doc, 0, &engine, &OcrExtractOptions::default());
    let calls = engine.calls();
    assert!(calls.len() <= 64 * 4, "{} recogniser calls", calls.len());
    let samples: u64 = calls
        .iter()
        .map(|c| u64::from(c.width) * u64::from(c.height))
        .sum();
    assert!(samples <= 1 << 30, "{samples} samples handed to the recogniser");
    assert!(
        calls.iter().all(|c| c.width < 20000 && c.height < 20000),
        "the image of 20000 x 20000 samples is not handed over"
    );
}

/// Guard: a page of a few ordinary images is read in full.
#[test]
fn test_a_few_ordinary_images_are_all_recognised() {
    let images: Vec<Placed> = (0..3u32)
        .map(|n| Placed::upright(100, 40, 10.0, 100.0 * (n + 1) as f32, 100.0, 40.0, 10 + n as u8))
        .collect();
    let doc = PdfDocument::from_bytes(scan_page("", &images)).expect("open");
    let engine = Scripted::new(vec![]);
    let _ = ocr_page_spans(&doc, 0, &engine, &OcrExtractOptions::default());
    assert_eq!(engine.calls().len(), 3);
}
