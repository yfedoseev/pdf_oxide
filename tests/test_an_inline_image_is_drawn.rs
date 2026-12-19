//! A one-sample inline image (`BI … ID … EI`) is drawn over the area its
//! CTM maps the unit square to (§8.9.7), in its sample's colour.

#![cfg(feature = "rendering")]

mod common;

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A letter page whose content is `content`.
fn page(content: &[u8]) -> PdfDocument {
    let objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << >> \
              /Contents 4 0 R >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", content)),
    ];
    PdfDocument::from_bytes(common::build_pdf_from_objects(&objects)).expect("open")
}

/// The pixel a 72 dpi raw render shows at PDF point `(x, y)`.
fn pixel(image: &[u8], x: usize, y: usize) -> [u8; 4] {
    let off = ((792 - 1 - y) * 612 + x) * 4;
    [image[off], image[off + 1], image[off + 2], image[off + 3]]
}

#[test]
fn test_a_one_sample_inline_image_is_drawn_in_its_colour() {
    let mut content = b"q 50 0 0 50 100 300 cm BI /W 1 /H 1 /CS /RGB /BPC 8 ID ".to_vec();
    content.extend_from_slice(&[0xff, 0x80, 0x40]);
    content.extend_from_slice(b" EI Q");
    let doc = page(&content);
    let image = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("render");
    assert_eq!(pixel(&image.data, 125, 325), [0xff, 0x80, 0x40, 0xff], "the image's centre");
    assert_eq!(pixel(&image.data, 300, 600), [0xff, 0xff, 0xff, 0xff], "the page outside it");
}

#[test]
fn test_four_one_sample_inline_images_are_each_drawn() {
    let mut content = Vec::new();
    for (x, y, intent) in [
        (50, 350, "AbsoluteColorimetric"),
        (150, 350, "RelativeColorimetric"),
        (50, 250, "Saturation"),
        (150, 250, "Perceptual"),
    ] {
        content.extend_from_slice(
            format!("q 50 0 0 50 {x} {y} cm BI /W 1 /H 1 /CS /RGB /BPC 8 /Intent /{intent} ID ")
                .as_bytes(),
        );
        content.extend_from_slice(&[0x20, 0x60, 0xa0]);
        content.extend_from_slice(b" EI Q\n");
    }
    let doc = page(&content);
    let image = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("render");
    for (x, y) in [(75, 375), (175, 375), (75, 275), (175, 275)] {
        assert_eq!(pixel(&image.data, x, y), [0x20, 0x60, 0xa0, 0xff], "the image at ({x}, {y})");
    }
}

#[test]
fn test_an_inline_image_whose_data_runs_past_its_samples_is_drawn_from_its_first() {
    // One sample's three bytes, then more the image does not need: a stream
    // longer than its dimensions. The image is its first sample.
    let mut content = b"q 50 0 0 50 100 300 cm BI /W 1 /H 1 /CS /RGB /BPC 8 ID ".to_vec();
    content.extend_from_slice(&[0xff, 0x80, 0x40, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66]);
    content.extend_from_slice(b" EI Q");
    let doc = page(&content);
    let image = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("render");
    assert_eq!(pixel(&image.data, 125, 325), [0xff, 0x80, 0x40, 0xff], "the image's centre");
}
