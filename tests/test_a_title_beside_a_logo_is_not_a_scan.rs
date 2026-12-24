//! A page of a few clean characters beside a picture smaller than the page is
//! text with an image region, not a scan without a text layer.

mod common;
use common::raw_pdf::{one_page, stream_body, HELVETICA};
use pdf_oxide::extractors::auto::PageKind;
use pdf_oxide::PdfDocument;

fn kind(content: &str) -> PageKind {
    let image = stream_body(
        "/Type /XObject /Subtype /Image /Width 30 /Height 10 /ColorSpace /DeviceRGB \
         /BitsPerComponent 8",
        &[0; 900],
    );
    let pdf = one_page(
        "/Resources << /Font << /F1 5 0 R >> /XObject << /I 6 0 R >> >>",
        content,
        HELVETICA,
        vec![image],
    );
    let doc = PdfDocument::from_bytes(pdf).expect("opens");
    doc.classify_page(0).expect("classifies").kind
}

const LOGO: &str = "q 300 0 0 100 100 500 cm /I Do Q ";

#[test]
fn test_a_short_title_and_a_logo_are_text_and_image() {
    let page = format!("{LOGO} BT /F1 24 Tf 72 700 Td (Annual Report) Tj ET");
    assert_eq!(kind(&page), PageKind::ImageText);
}

#[test]
fn test_a_picture_alone_or_under_hidden_text_is_still_a_scan() {
    assert_eq!(kind(LOGO), PageKind::Scanned);
    let hidden = format!("{LOGO} BT 3 Tr /F1 24 Tf 72 700 Td (Annual Report) Tj ET");
    assert_eq!(kind(&hidden), PageKind::Scanned);
}
