//! A form whose resources cannot be read is left out, and is no longer walked after that:
//! the forms after it are not taken for ones within it (ISO 32000-1:2008 §8.10.1).

mod common;

use common::{build_pdf_from_objects, make_unreadable, stream_body};
use pdf_oxide::PdfDocument;

/// More than the forms that may be nested.
const FAILING: u32 = 120;

/// A page that draws forms with the resources 5, which cannot be read, and then one with an
/// image.
fn file() -> Vec<u8> {
    let failing = 10..10 + FAILING;
    let names: String = failing
        .clone()
        .map(|id| format!("/X{id} {id} 0 R "))
        .collect();
    let content: String = failing.clone().map(|id| format!("/X{id} Do ")).collect();
    let form = |resources: &str, content: &str| {
        let entries =
            format!("/Type /XObject /Subtype /Form /BBox [0 0 90 90] /Resources {resources}");
        stream_body(&entries, content.as_bytes())
    };
    let page = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
         /Resources << /XObject << {names} /Good 6 0 R >> >> >>"
    );
    let image = "/Type /XObject /Subtype /Image /Width 32 /Height 32 /BitsPerComponent 8 \
                 /ColorSpace /DeviceGray";
    let mut objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (3, 0, page.into_bytes()),
        (4, 0, stream_body("", format!("{content} /Good Do").as_bytes())),
        (5, 0, b"<< /XObject << /I 7 0 R >> >>".to_vec()),
        (6, 0, form("<< /XObject << /I 7 0 R >> >>", "32 0 0 32 9 9 cm /I Do")),
        (7, 0, stream_body(image, &[99; 32 * 32])),
    ];
    objects.extend(failing.map(|id| (id, 0, form("5 0 R", "32 0 0 32 9 9 cm /I Do"))));
    let mut file = build_pdf_from_objects(&objects);
    make_unreadable(&mut file, 5);
    file
}

#[test]
fn test_an_image_after_forms_that_fail_is_listed() {
    let document = PdfDocument::from_bytes(file()).expect("document");
    let handles = document.page_image_handles(0).expect("handles");
    let sizes: Vec<_> = handles.iter().map(|h| (h.width, h.height)).collect();
    assert_eq!(sizes, [(32, 32)]);
}

#[test]
fn test_an_image_after_forms_that_fail_is_extracted() {
    let document = PdfDocument::from_bytes(file()).expect("document");
    let images = document.extract_images(0).expect("images");
    let sizes: Vec<_> = images.iter().map(|i| (i.width(), i.height())).collect();
    assert_eq!(sizes, [(32, 32)]);
}
