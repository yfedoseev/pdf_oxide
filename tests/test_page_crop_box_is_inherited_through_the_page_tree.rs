//! `/CropBox` is inheritable (ISO 32000-1 Table 30): the editor answers with
//! the box the page's own node or its nearest ancestor sets.

mod common;
use common::raw_pdf::raw_pdf;
use pdf_oxide::editor::DocumentEditor;

fn page(entries: &str) -> Vec<u8> {
    format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << >> {entries} >>")
        .into_bytes()
}

fn editor(root_entries: &str) -> DocumentEditor {
    let pdf = raw_pdf(
        &[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            format!("<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 {root_entries} >>").into_bytes(),
            page(""),
            page("/CropBox [10 20 300 400]"),
        ],
        0,
    );
    DocumentEditor::from_bytes(pdf).expect("opens")
}

#[test]
fn test_a_page_without_a_box_has_its_ancestors() {
    let mut editor = editor("/CropBox [0 60 595 842]");
    assert_eq!(editor.get_page_crop_box(0).unwrap(), Some([0.0, 60.0, 595.0, 842.0]));
    assert_eq!(editor.get_page_crop_box(1).unwrap(), Some([10.0, 20.0, 300.0, 400.0]));
}

#[test]
fn test_no_box_anywhere_is_none_and_a_set_box_wins() {
    let mut editor = editor("");
    assert_eq!(editor.get_page_crop_box(0).unwrap(), None);
    editor.set_page_crop_box(0, [1.0, 2.0, 3.0, 4.0]).unwrap();
    assert_eq!(editor.get_page_crop_box(0).unwrap(), Some([1.0, 2.0, 3.0, 4.0]));
    assert!(editor.get_page_crop_box(2).is_err());
}
