//! An object may be the resources of one page and the `/XObject` dictionary of another.
//! What was found in the one is not taken for what the other holds.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::PdfDocument;

#[test]
fn test_a_form_is_read_from_an_object_that_was_read_as_resources() {
    let form = "/Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources << /Font << /F1 \
                << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >>";
    let image = "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
                 /ColorSpace /DeviceGray";
    let page = |resources: &str, contents: u32| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources {resources} \
             /Contents {contents} 0 R >>"
        )
        .into_bytes()
    };
    let file = build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_vec()),
        (3, 0, page("7 0 R", 5)),
        (4, 0, page("<< /XObject 7 0 R >>", 6)),
        (5, 0, stream_body("", b"q 9 0 0 9 50 50 cm /Im Do Q")),
        (6, 0, stream_body("", b"/Fm Do")),
        (7, 0, b"<< /XObject << /Im 8 0 R >> /Fm 9 0 R >>".to_vec()),
        (8, 0, stream_body(image, b"x")),
        (9, 0, stream_body(form, b"BT /F1 12 Tf 72 700 Td (Text) Tj ET")),
    ]);
    let document = PdfDocument::from_bytes(file).expect("opened");
    assert_eq!(document.extract_text(0).expect("text"), "");
    assert_eq!(document.extract_text(1).expect("text"), "Text");
}
