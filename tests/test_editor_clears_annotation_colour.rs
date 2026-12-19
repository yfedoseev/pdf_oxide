//! Clearing the colour of an annotation read from the file removes its /C.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::document::PdfDocument;
use pdf_oxide::editor::DocumentEditor;

fn document() -> Vec<u8> {
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R \
              /Annots [5 0 R] >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", b"0 g")),
        (
            5,
            0,
            b"<< /Type /Annot /Subtype /Square /Rect [10 10 30 30] /C [1 0 0] >>".to_vec(),
        ),
    ])
}

#[test]
fn test_editor_clearing_the_colour_removes_the_c_entry() {
    let mut editor = DocumentEditor::from_bytes(document()).unwrap();
    let mut page = editor.get_page(0).unwrap();
    page.annotation_mut(0).unwrap().clear_color();
    editor.save_page(page).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let annots = doc.get_annotations(0).unwrap();
    assert_eq!(annots[0].color, None);
    assert!(!annots[0].raw_dict.as_ref().unwrap().contains_key("C"));
}

#[test]
fn test_editor_leaves_the_colour_alone_when_it_is_not_edited() {
    let mut editor = DocumentEditor::from_bytes(document()).unwrap();
    let page = editor.get_page(0).unwrap();
    editor.save_page(page).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert_eq!(doc.get_annotations(0).unwrap()[0].color, Some(vec![1.0, 0.0, 0.0]));
}
