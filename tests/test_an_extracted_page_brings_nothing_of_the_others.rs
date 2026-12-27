#![cfg(feature = "test-support")]
//! A page extracted into a file of its own has what it shows, and nothing of
//! the pages left out. What those draw is not read for it, and one that is
//! damaged does not stop the extraction.

mod common;

use common::make_unreadable;
use common::raw_pdf::{one_page_bodies, raw_pdf, stream_body, HELVETICA};
use pdf_oxide::editor::{DocumentEditor, FormFieldValue};
use pdf_oxide::object::ObjectRef;
use pdf_oxide::work::{self, Work};
use pdf_oxide::PdfDocument;

const FONTS: &str = "/Resources << /Font << /F1 5 0 R >> >>";
const CONTENT: &str = "BT /F1 12 Tf 20 700 Td (FIRST) Tj ET";

/// Page 1 shows `FIRST`; object 6 is page 2, with the entries `second`; `more`
/// is from object 7 on, and `catalog` adds to the catalog.
fn two_pages(catalog: &str, first: &str, second: &str, more: Vec<Vec<u8>>) -> Vec<u8> {
    let page = format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {second} >>");
    let mut objects = vec![page.into_bytes()];
    objects.extend(more);
    let mut bodies = one_page_bodies(&format!("{FONTS} {first}"), CONTENT, HELVETICA, objects);
    bodies[0] = format!("<< /Type /Catalog /Pages 2 0 R {catalog} >>").into_bytes();
    bodies[1] = b"<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >>".to_vec();
    raw_pdf(&bodies, 0)
}

fn first_page_of(file: Vec<u8>) -> Vec<u8> {
    let mut editor = DocumentEditor::from_bytes(file).expect("open");
    editor.extract_pages_to_bytes(&[0]).expect("extract")
}

fn text_of(file: &[u8]) -> String {
    let document = PdfDocument::from_bytes(file.to_vec()).expect("open the extracted file");
    document.extract_text(0).expect("text").trim().to_string()
}

/// Both pages show the one widget of a field, so the page extracted keeps it.
#[test]
fn test_a_field_two_pages_show_stays_with_the_one_extracted() {
    let field = "<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /V (VALUE) \
                 /Rect [20 300 200 320] >>";
    let file = two_pages(
        "/AcroForm << /Fields [7 0 R] >>",
        "/Annots [7 0 R]",
        "/Annots [7 0 R]",
        vec![field.as_bytes().to_vec()],
    );
    let mut extracted = DocumentEditor::from_bytes(first_page_of(file)).expect("open");
    let value = extracted.get_form_field_value("name").expect("read");
    assert_eq!(value, Some(FormFieldValue::Text("VALUE".into())));
}

/// Of a page left out, neither the annotations nor the field its widget
/// belongs to can be read.
#[test]
fn test_a_damaged_page_does_not_stop_the_extraction_of_another() {
    let widget = "<< /Type /Annot /Subtype /Widget /Parent 7 0 R /Rect [20 300 200 320] >>";
    for second in ["/Annots 7 0 R", "/Annots [8 0 R]"] {
        let mut file = two_pages(
            "/AcroForm << /Fields [] >>",
            "",
            second,
            vec![b"null".to_vec(), widget.as_bytes().to_vec()],
        );
        make_unreadable(&mut file, 7);
        let document = PdfDocument::from_bytes(file.clone()).expect("open");
        assert!(document.load_object(ObjectRef::new(7, 0)).is_err());
        assert_eq!(text_of(&first_page_of(file)), "FIRST");
    }
}

/// The objects read to extract page 1 are as many when page 2 draws one image
/// as when it draws fifty.
#[test]
fn test_what_a_page_left_out_draws_is_not_read() {
    let objects_read = |images: usize| {
        let image = stream_body(
            "/Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceGray",
            b"0",
        );
        let names: String = (0..images)
            .map(|i| format!("/Im{i} {} 0 R ", i + 7))
            .collect();
        let file = two_pages(
            "",
            "",
            &format!("/Resources << /XObject << {names} >> >>"),
            vec![image; images],
        );
        let mut editor = DocumentEditor::from_bytes(file).expect("open");
        work::reset();
        let extracted = editor.extract_pages_to_bytes(&[0]).expect("extract");
        let read = work::count(Work::ObjectLineBuffers);
        assert_eq!(text_of(&extracted), "FIRST");
        read
    };
    assert_eq!(objects_read(50), objects_read(1));
}
