//! An image is written between the text above it and the text below it, in
//! Markdown and in HTML, not after the page's last line; an image beside no
//! text below it still follows the text.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A page with a paragraph at the top, a 100 pt square image under it and a
/// paragraph under that; `with_text_below` leaves the image last.
fn page(with_text_below: bool) -> Vec<u8> {
    let mut content = String::from(
        "BT /F1 11 Tf 72 740 Td (The paragraph that stands above the picture.) Tj ET\n\
         q 100 0 0 100 72 560 cm /Im1 Do Q\n",
    );
    if with_text_below {
        content.push_str(
            "BT /F1 11 Tf 72 520 Td (The paragraph that stands below the picture.) Tj ET\n",
        );
    }
    let pixels = vec![128u8; 40 * 40];
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> /XObject << /Im1 6 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
        (
            6,
            0,
            stream_body(
                "/Type /XObject /Subtype /Image /Width 40 /Height 40 \
                 /ColorSpace /DeviceGray /BitsPerComponent 8",
                &pixels,
            ),
        ),
    ])
}

fn options() -> ConversionOptions {
    ConversionOptions {
        include_images: true,
        embed_images: true,
        ..Default::default()
    }
}

#[test]
fn test_a_markdown_image_is_set_between_the_text_around_it() {
    let doc = PdfDocument::from_bytes(page(true)).unwrap();
    let md = doc.to_markdown(0, &options()).unwrap();
    let above = md.find("stands above").expect("text above");
    let image = md.find("![").expect("image");
    let below = md.find("stands below").expect("text below");
    assert!(above < image && image < below, "{md:?}");
    assert!(!md.contains("\n---\n"), "an image set in the flow needs no rule: {md:?}");
}

#[test]
fn test_an_html_image_is_set_between_the_text_around_it() {
    let doc = PdfDocument::from_bytes(page(true)).unwrap();
    let html = doc.to_html(0, &options()).unwrap();
    let above = html.find("stands above").expect("text above");
    let image = html.find("<img").expect("image");
    let below = html.find("stands below").expect("text below");
    assert!(above < image && image < below, "{html:?}");
}

/// Guard: with no text under it, the image follows the text, as before.
#[test]
fn test_an_image_with_no_text_below_follows_the_text() {
    let doc = PdfDocument::from_bytes(page(false)).unwrap();
    let md = doc.to_markdown(0, &options()).unwrap();
    assert!(md.find("stands above").unwrap() < md.find("![").unwrap(), "{md:?}");
    let html = doc.to_html(0, &options()).unwrap();
    assert!(html.find("stands above").unwrap() < html.find("<img").unwrap(), "{html:?}");
    assert_eq!(html.matches("<img").count(), 1, "{html:?}");
}
