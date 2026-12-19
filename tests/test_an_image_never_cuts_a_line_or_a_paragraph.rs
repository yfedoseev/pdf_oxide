//! An image is set between paragraphs only: before a line that starts a
//! paragraph below it. Text beside it, text laid over it (a watermark, a
//! letterhead) and a background that covers the page leave it where it always
//! was, after the text, and no paragraph is cut or loses a hyphen join.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page(image_cm: &str, text: &str) -> Vec<u8> {
    let content = format!("q {image_cm} cm /Im1 Do Q\n{text}");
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

fn td(x: f32, y: f32, t: &str) -> String {
    format!("BT /F1 11 Tf {x} {y} Td ({t}) Tj ET\n")
}

fn check(pdf: Vec<u8>, intact: &[&str]) -> (String, String) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let md = doc.to_markdown(0, &options()).unwrap();
    let html = doc.to_html(0, &options()).unwrap();
    for needle in intact {
        assert!(md.contains(needle), "{needle:?} cut in markdown: {md:?}");
    }
    assert_eq!(md.matches("![").count(), 1, "{md:?}");
    assert_eq!(html.matches("<img").count(), 1, "{html:?}");
    (md, html)
}

#[test]
fn test_text_beside_a_figure_is_not_cut_by_it() {
    let text = td(190.0, 640.0, "Words that stand beside the picture and")
        + &td(190.0, 626.0, "go on past its lower edge into the page.");
    let (md, _) = check(
        page("100 0 0 100 72 560", &text),
        &["Words that stand beside the picture and go on past its lower edge into the page."],
    );
    assert!(md.find("![").unwrap() > md.find("Words that").unwrap(), "{md:?}");
}

#[test]
fn test_a_watermark_under_body_text_does_not_cut_a_paragraph_or_a_hyphen_join() {
    let mut text = String::new();
    let lines = [
        "The statement of the case was put to the",
        "government and the reply of the govern-",
        "ment came back within the week after it",
    ];
    for (k, l) in lines.iter().enumerate() {
        text.push_str(&td(72.0, 560.0 - 14.0 * k as f32, l));
    }
    let (md, _) = check(
        page("300 0 0 300 72 400", &text),
        &["government and the reply of the government came"],
    );
    assert!(md.find("![").unwrap() > md.find("The statement").unwrap(), "{md:?}");
}

#[test]
fn test_a_background_covering_the_page_stays_after_the_text() {
    let text = td(72.0, 700.0, "A paragraph set over a picture that covers the whole page.");
    let (md, _) = check(page("612 0 0 792 0 0", &text), &["A paragraph set over a picture"]);
    assert!(md.find("![").unwrap() > md.find("A paragraph").unwrap(), "{md:?}");
}
