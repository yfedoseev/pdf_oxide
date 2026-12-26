//! A page edit stays with its page when pages are removed and merged.
//!
//! The editor keeps its edits by the page's index in the source. The save
//! also walked the merged pages, which have no such index, and looked their
//! edits up by position: after a removal, the first merged page stood at the
//! position of an edited source page, and the save failed.

mod common;

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::geometry::Rect;
use pdf_oxide::writer::form_fields::TextFieldWidget;
use pdf_oxide::PdfDocument;

fn three_pages() -> Vec<u8> {
    common::build_pdf_with_page_extras(3, |i| {
        format!("BT /F1 12 Tf 72 300 Td (Source page {i}) Tj ET\n")
    })
}

fn merged_page() -> Vec<u8> {
    common::one_page("BT /F1 12 Tf 72 300 Td (Merged page) Tj ET\n")
}

/// The rotation and the text of every page.
fn pages(file: &[u8]) -> Vec<(i32, String)> {
    let doc = PdfDocument::from_bytes(file.to_vec()).unwrap();
    (0..doc.page_count().unwrap())
        .map(|i| (doc.get_page_rotation(i).unwrap(), doc.extract_text(i).unwrap()))
        .collect()
}

#[test]
fn test_a_rotation_stays_with_its_page_after_a_removal_and_a_merge() {
    let mut editor = DocumentEditor::from_bytes(three_pages()).unwrap();
    editor.set_page_rotation(2, 180).unwrap();
    editor.remove_page(0).unwrap();
    editor.merge_from_bytes(&merged_page()).unwrap();

    let source = pages(&three_pages());
    let merged = pages(&merged_page());
    assert_eq!(
        pages(&editor.save_to_bytes().unwrap()),
        [
            source[1].clone(),
            (180, source[2].1.clone()),
            merged[0].clone()
        ]
    );
}

#[test]
fn test_a_merged_page_is_written_once() {
    let mut editor = DocumentEditor::from_bytes(three_pages()).unwrap();
    editor.merge_from_bytes(&merged_page()).unwrap();
    let saved = editor.save_to_bytes().unwrap();

    let text = String::from_utf8_lossy(&saved);
    let mut numbers: Vec<&str> = text
        .lines()
        .filter(|line| line.ends_with(" 0 obj"))
        .collect();
    numbers.sort_unstable();
    let written = numbers.len();
    assert!(written > 4, "the pages and the catalog are objects of the file");
    numbers.dedup();
    assert_eq!(numbers.len(), written, "an object is defined twice");
}

fn field(name: &str) -> TextFieldWidget {
    TextFieldWidget::new(name, Rect::new(72.0, 200.0, 100.0, 20.0)).with_value("v")
}

/// The field would be listed in the form and written nowhere.
#[test]
fn test_a_field_for_a_merged_page_is_refused() {
    let mut editor = DocumentEditor::from_bytes(three_pages()).unwrap();
    editor.merge_from_bytes(&merged_page()).unwrap();
    let refusal = "Invalid operation: page 3 was merged or duplicated in this session and has no \
                   source page; save and reopen the document to edit it this way";
    let plain = editor.add_form_field(3, field("Name")).unwrap_err();
    assert_eq!(plain.to_string(), refusal);
    let nested = editor.add_form_field_hierarchical(3, field("Address.City"));
    assert_eq!(nested.unwrap_err().to_string(), refusal);
    assert_eq!(editor.get_form_fields().unwrap().len(), 0);
}

#[test]
fn test_a_field_goes_on_the_page_named_after_a_removal() {
    let mut editor = DocumentEditor::from_bytes(three_pages()).unwrap();
    editor.remove_page(0).unwrap();
    editor.add_form_field(1, field("Name")).unwrap();
    let saved = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let fields = |page| {
        let annotations = saved.get_annotations(page).unwrap();
        annotations
            .into_iter()
            .filter_map(|a| a.field_name)
            .collect::<Vec<_>>()
    };
    assert_eq!((fields(0), fields(1)), (vec![], vec!["Name".to_string()]));
}
