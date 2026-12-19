//! The text passes skip an inline image without reading its samples; the
//! image API and the renderer still read each one whole (ISO 32000-1:2008
//! §8.9.7). One page draws three inline images, unfiltered, ASCIIHex-encoded
//! and Flate-encoded with decode parameters, then a line of text: each image
//! keeps its size and samples, the page renders them, and the text after them
//! is read.

mod common;

use std::io::Write;

use pdf_oxide::extractors::images::ImageData;
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let mut deflated = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    deflated.write_all(&[0x50, 0x60]).unwrap();
    let deflated = deflated.finish().unwrap();
    let mut content = Vec::new();
    content.extend_from_slice(
        b"q 200 0 0 100 50 600 cm BI /W 2 /H 1 /BPC 8 /CS /G ID \x10\x20\nEI Q\n",
    );
    content.extend_from_slice(
        b"q 200 0 0 100 50 400 cm BI /W 2 /H 1 /BPC 8 /CS /G /F /AHx ID 3040> EI Q\n",
    );
    content.extend_from_slice(
        b"q 200 0 0 100 50 200 cm BI /W 2 /H 1 /BPC 8 /CS /G /F /Fl /DP << /Predictor 1 /Columns 2 >> ID ",
    );
    content.extend_from_slice(&deflated);
    content.extend_from_slice(b"\nEI Q\nBT /F1 12 Tf 300 100 Td (Text after the images) Tj ET\n");
    common::build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", &content)),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ])
}

#[test]
fn test_each_inline_image_keeps_its_size_and_samples_and_the_text_after_them_is_read() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    assert!(doc
        .extract_text(0)
        .unwrap()
        .contains("Text after the images"));
    let images = doc.extract_images(0).unwrap();
    let samples: Vec<Vec<u8>> = images
        .iter()
        .map(|im| {
            assert_eq!((im.width(), im.height()), (2, 1));
            match im.data() {
                ImageData::Raw { pixels, .. } => pixels.clone(),
                ImageData::Jpeg(_) => panic!("an inline image read as JPEG"),
            }
        })
        .collect();
    assert_eq!(samples, vec![vec![0x10, 0x20], vec![0x30, 0x40], vec![0x50, 0x60]]);
}

#[cfg(feature = "rendering")]
#[test]
fn test_the_page_renders_each_inline_image() {
    use pdf_oxide::rendering::{render_page, RenderOptions};
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let page = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("render");
    let (w, h) = (page.width as usize, page.height as usize);
    assert_eq!((w, h), (612, 792));
    // Each image fills 200 x 100 points from x 50; a sample's grey is its
    // value, the left sample over the left half and the right over the right.
    let at = |x: usize, y_from_bottom: usize| page.data[((h - 1 - y_from_bottom) * w + x) * 4];
    for (bottom, left, right) in [(600, 0x10u8, 0x20u8), (400, 0x30, 0x40), (200, 0x50, 0x60)] {
        let y = bottom + 50;
        let (l, r) = (at(100, y), at(200, y));
        assert!(
            l.abs_diff(left) <= 2 && r.abs_diff(right) <= 2,
            "image at {bottom}: {l:#x} {r:#x}"
        );
    }
}
