//! Conversion to PDF/A gives a form field with no appearance the picture of
//! what the page shows there (ISO 19005-2 §6.3.3 requires an appearance).
//! The picture is taken as pixels, not encoded and read again, and is the
//! part of the page the field covers.

#![cfg(feature = "rendering")]

mod common;

use common::form_pages::form_of_pages;
use pdf_oxide::compliance::{convert_to_pdf_a, PdfALevel};
use pdf_oxide::object::Object;
use pdf_oxide::rendering::{render_page_region, RenderOptions};
use pdf_oxide::PdfDocument;

/// The entry `key` of `object`, a dictionary or a stream, with a reference
/// resolved.
fn entry(doc: &PdfDocument, object: &Object, key: &str) -> Object {
    let value = object.as_dict().and_then(|dict| dict.get(key));
    let value = value.unwrap_or_else(|| panic!("no /{key} in {object:?}"));
    match value.as_reference() {
        Some(r) => doc.load_object(r).expect("object"),
        None => value.clone(),
    }
}

#[test]
fn test_a_field_s_picture_is_the_page_under_it() {
    let form = form_of_pages(2);
    let source = PdfDocument::from_bytes(form.clone()).expect("open");
    let mut converted = PdfDocument::from_bytes(form).expect("open");
    convert_to_pdf_a(&mut converted, PdfALevel::A2b).expect("convert");
    let converted =
        PdfDocument::from_bytes(converted.source_bytes().expect("bytes")).expect("re-open");

    for index in 0..2 {
        let annotations = converted.get_annotations(index).expect("annotations");
        let widget = annotations[0].raw_dict.clone().expect("dictionary");
        let widget = Object::Dictionary(widget);
        let form = entry(&converted, &entry(&converted, &widget, "AP"), "N");
        let images = entry(&converted, &entry(&converted, &form, "Resources"), "XObject");
        let image = entry(&converted, &images, "Im");

        let options = RenderOptions::with_dpi(144).as_raw();
        let drawn = render_page_region(&source, index, (72.0, 600.0, 228.0, 20.0), &options)
            .expect("region");
        let rgb: Vec<u8> = drawn
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]])
            .collect();
        assert_eq!(entry(&converted, &image, "Width"), Object::Integer(drawn.width.into()));
        assert_eq!(entry(&converted, &image, "Height"), Object::Integer(drawn.height.into()));
        assert!(
            image.decode_stream_data().expect("pixels") == rgb,
            "the picture of page {index}"
        );
    }
}

#[cfg(feature = "test-support")]
#[test]
fn test_a_field_s_picture_is_not_encoded_on_the_way() {
    use pdf_oxide::work::{count, reset, Work};

    let mut converted = PdfDocument::from_bytes(form_of_pages(8)).expect("open");
    reset();
    convert_to_pdf_a(&mut converted, PdfALevel::A2b).expect("convert");
    assert_eq!(count(Work::PngsEncoded), 0);

    let bytes = converted.source_bytes().expect("bytes");
    let converted = PdfDocument::from_bytes(bytes).expect("re-open");
    for index in 0..8 {
        let annotations = converted.get_annotations(index).expect("annotations");
        let widget = annotations[0].raw_dict.clone().expect("dictionary");
        entry(&converted, &entry(&converted, &Object::Dictionary(widget), "AP"), "N");
    }
}
