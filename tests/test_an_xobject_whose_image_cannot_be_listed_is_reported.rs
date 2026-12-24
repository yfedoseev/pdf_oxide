//! `page_image_handles` says when an XObject the page draws is left out of
//! its list, so a damaged page is not taken for one without images.

mod common;
use common::raw_pdf::{one_page_bodies, raw_pdf, stream_body, HELVETICA};
use pdf_oxide::PdfDocument;

fn handles(xobject: Option<Vec<u8>>) -> (usize, Vec<String>) {
    let missing = usize::from(xobject.is_none());
    let bodies = one_page_bodies(
        "/Resources << /XObject << /I 6 0 R >> >>",
        "q 612 0 0 792 0 0 cm /I Do /I Do Q",
        HELVETICA,
        xobject.into_iter().collect(),
    );
    let doc = PdfDocument::from_bytes(raw_pdf(&bodies, missing)).expect("opens");
    let found = doc.page_image_handles(0).expect("reads").len();
    let messages = doc
        .structured_warnings()
        .into_iter()
        .map(|w| w.message)
        .filter(|m| m.contains("/I left out of the images"))
        .collect();
    (found, messages)
}

#[test]
fn test_each_unusable_target_is_reported_once() {
    let no_width = stream_body("/Type /XObject /Subtype /Image /Height 4", b"abc");
    let no_subtype = stream_body("/Type /XObject", b"abc");
    let no_data = b"<< /Subtype /Image /Width 4 /Height 4 >>".to_vec();
    let present = [
        b"(text)".to_vec(),
        b"null".to_vec(),
        no_width,
        no_subtype,
        no_data,
    ];
    for target in std::iter::once(None).chain(present.into_iter().map(Some)) {
        let (found, messages) = handles(target.clone());
        assert_eq!((found, messages.len()), (0, 1), "{target:?}: {messages:?}");
    }
}

#[test]
fn test_a_usable_image_is_listed_without_a_report() {
    let image = stream_body(
        "/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
         /BitsPerComponent 8",
        b"a",
    );
    assert_eq!(handles(Some(image)), (2, Vec::new()));
}
