//! PDF/A-1 has no transparency (ISO 19005-1 §6.4): the validator names each
//! entry that brings it, however deep in the page's forms it stands.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::compliance::{validate_pdf_a, ErrorCode, PdfALevel};
use pdf_oxide::PdfDocument;

/// What makes a page with `resources` transparent; `extra` are the objects
/// from 5 on.
fn found(resources: &str, extra: &[Vec<u8>]) -> Vec<String> {
    let page = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << {resources} >> >>"
    );
    let mut objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (3, 0, page.into_bytes()),
        (4, 0, stream_body("", b"q Q")),
    ];
    for (id, body) in (5..).zip(extra) {
        objects.push((id, 0, body.clone()));
    }
    let doc = PdfDocument::from_bytes(build_pdf_from_objects(&objects)).unwrap();
    let result = validate_pdf_a(&doc, PdfALevel::A1b).unwrap();
    let is_transparency = |code: &ErrorCode| *code == ErrorCode::TransparencyNotAllowed;
    let errors = result.errors.into_iter();
    errors
        .filter(|e| is_transparency(&e.code))
        .map(|e| e.message)
        .collect()
}

fn image(entries: &str) -> Vec<u8> {
    let entries = format!(
        "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
         /ColorSpace /DeviceGray {entries}"
    );
    stream_body(&entries, &[0])
}

fn form(resources: &str) -> Vec<u8> {
    let entries =
        format!("/Type /XObject /Subtype /Form /BBox [0 0 9 9] /Resources << {resources} >>");
    stream_body(&entries, b"q Q")
}

/// An image has a soft mask as `/SMask`, or in its own data where that is JPEG
/// 2000 (Table 89).
#[test]
fn test_an_image_with_a_soft_mask_is_named() {
    let masked = "image XObject 'Pic' carries a soft mask (/SMask)";
    let masked_in_data = "image XObject 'Pic' carries a soft mask (/SMaskInData)";
    for (entries, expected) in [
        ("/SMask 6 0 R", vec![masked]),
        ("/Filter /JPXDecode /SMaskInData 1", vec![masked_in_data]),
        ("/Filter [/JPXDecode] /SMaskInData 2 /SMask null", vec![masked_in_data]),
        ("/Filter 7 0 R /SMaskInData 1", vec![masked_in_data]),
        ("/Filter [7 0 R] /SMaskInData 1", vec![masked_in_data]),
        ("/Filter /JPXDecode /SMaskInData 0", vec![]),
        ("/SMaskInData 1", vec![]),
        ("/Filter [/FlateDecode] /SMaskInData 1 /SMask 6 0 R", vec![masked]),
        ("/SMask null", vec![]),
        ("", vec![]),
    ] {
        let objects = [image(entries), image(""), b"/JPXDecode".to_vec()];
        let found = found("/XObject << /Pic 5 0 R >>", &objects);
        assert_eq!(found, expected, "{entries}");
    }
}

#[test]
fn test_what_a_form_inside_a_form_brings_is_named() {
    let inner = "/ExtGState << /Faint << /ca 0.5 >> >> /XObject << /Pic 7 0 R >>";
    let extra = [
        form("/XObject << /Inner 6 0 R >>"),
        form(inner),
        image("/SMask 8 0 R"),
        image(""),
    ];
    let found = found("/XObject << /Outer 5 0 R >>", &extra);
    let expected = [
        "ExtGState 'Faint' sets /ca 0.5 (less than fully opaque)",
        "image XObject 'Pic' carries a soft mask (/SMask)",
    ];
    assert_eq!(found, expected);
}

/// A form that two names lead to, or that leads to itself, is read once.
#[test]
fn test_a_form_is_read_once_and_in_name_order() {
    let extra = [
        form("/ExtGState << /Faint << /ca 0.5 >> >> /XObject << /Again 5 0 R >>"),
        image("/SMask 7 0 R"),
        image(""),
    ];
    let found = found("/XObject << /D 6 0 R /B 5 0 R /C 6 0 R /A 5 0 R /E 6 0 R >>", &extra);
    let expected = [
        "ExtGState 'Faint' sets /ca 0.5 (less than fully opaque)",
        "image XObject 'C' carries a soft mask (/SMask)",
        "image XObject 'D' carries a soft mask (/SMask)",
        "image XObject 'E' carries a soft mask (/SMask)",
    ];
    assert_eq!(found, expected);
}
