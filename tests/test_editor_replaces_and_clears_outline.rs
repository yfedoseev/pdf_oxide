//! `DocumentEditor::set_outline` replaces the document outline on save and
//! `DocumentEditor::clear_outline` removes it.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::document::PdfDocument;
use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::outline::Destination;
use pdf_oxide::writer::{OutlineBuilder, OutlineItem};

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

/// Two pages and an outline of two items, "Old Alpha" and "Old Beta".
fn document_with_outline() -> Vec<u8> {
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R /Outlines 6 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 5 0 R >>".to_vec(),
        ),
        (
            4,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 5 0 R >>".to_vec(),
        ),
        (5, 0, stream_body("", b"0 g")),
        (6, 0, b"<< /Type /Outlines /First 7 0 R /Last 8 0 R /Count 2 >>".to_vec()),
        (
            7,
            0,
            b"<< /Title (Old Alpha) /Parent 6 0 R /Next 8 0 R /Dest [3 0 R /Fit] >>".to_vec(),
        ),
        (
            8,
            0,
            b"<< /Title (Old Beta) /Parent 6 0 R /Prev 7 0 R /Dest [4 0 R /Fit] >>".to_vec(),
        ),
    ])
}

fn reload(bytes: Vec<u8>) -> PdfDocument {
    PdfDocument::from_bytes(bytes).unwrap()
}

#[test]
fn test_editor_set_outline_replaces_the_existing_outline() {
    let mut editor = DocumentEditor::from_bytes(document_with_outline()).unwrap();
    let mut outline = OutlineBuilder::new();
    outline.add_item(OutlineItem::new("New Chapter", 1));
    outline.child("New Section", 0);
    editor.set_outline(outline);
    let bytes = editor.save_to_bytes().unwrap();

    let doc = reload(bytes.clone());
    let items = doc.get_outline().unwrap().expect("an outline is saved");
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].title, "New Chapter");
    assert!(matches!(items[0].dest, Some(Destination::PageIndex(1))));
    assert_eq!(items[0].children.len(), 1);
    assert_eq!(items[0].children[0].title, "New Section");
    assert!(matches!(items[0].children[0].dest, Some(Destination::PageIndex(0))));
    assert!(!contains(&bytes, b"Old Alpha"), "the replaced items are not written");
}

#[test]
fn test_editor_clear_outline_removes_the_outline() {
    let mut editor = DocumentEditor::from_bytes(document_with_outline()).unwrap();
    editor.clear_outline();
    let bytes = editor.save_to_bytes().unwrap();

    let doc = reload(bytes.clone());
    assert!(doc.get_outline().unwrap().is_none());
    assert!(!doc
        .catalog()
        .unwrap()
        .as_dict()
        .unwrap()
        .contains_key("Outlines"));
    assert!(!contains(&bytes, b"Old Beta"), "the cleared items are not written");
}

#[test]
fn test_editor_set_outline_on_a_document_without_one() {
    let mut editor = DocumentEditor::from_bytes(common::one_page("0 g")).unwrap();
    let mut outline = OutlineBuilder::new();
    outline.add_item(OutlineItem::new("Only", 0));
    editor.set_outline(outline);
    let doc = reload(editor.save_to_bytes().unwrap());
    let items = doc.get_outline().unwrap().unwrap();
    assert_eq!(items[0].title, "Only");
}

#[test]
fn test_editor_set_outline_with_a_page_out_of_range_fails_the_save() {
    let mut editor = DocumentEditor::from_bytes(document_with_outline()).unwrap();
    let mut outline = OutlineBuilder::new();
    outline.add_item(OutlineItem::new("Nowhere", 7));
    editor.set_outline(outline);
    assert!(editor.save_to_bytes().is_err());
}

#[test]
fn test_editor_set_then_clear_leaves_no_outline() {
    let mut editor = DocumentEditor::from_bytes(document_with_outline()).unwrap();
    let mut outline = OutlineBuilder::new();
    outline.add_item(OutlineItem::new("Transient", 0));
    editor.set_outline(outline);
    editor.clear_outline();
    let doc = reload(editor.save_to_bytes().unwrap());
    assert!(doc.get_outline().unwrap().is_none());
}

/// An editor given no outline call saves the outline it opened with.
#[test]
fn test_editor_save_without_outline_calls_keeps_the_outline() {
    let mut editor = DocumentEditor::from_bytes(document_with_outline()).unwrap();
    editor.set_title("edited");
    let doc = reload(editor.save_to_bytes().unwrap());
    let items = doc.get_outline().unwrap().unwrap();
    let titles: Vec<&str> = items.iter().map(|i| i.title.as_str()).collect();
    assert_eq!(titles, ["Old Alpha", "Old Beta"]);
}

/// The outline of `document_with_outline`, with each item's action and
/// destination in objects of their own.
fn document_with_linked_outline() -> Vec<u8> {
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R /Outlines 6 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 5 0 R >>".to_vec(),
        ),
        (
            4,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 5 0 R >>".to_vec(),
        ),
        (5, 0, stream_body("", b"0 g")),
        (6, 0, b"<< /Type /Outlines /First 7 0 R /Last 8 0 R /Count 2 >>".to_vec()),
        (7, 0, b"<< /Title (Old Alpha) /Parent 6 0 R /Next 8 0 R /A 9 0 R >>".to_vec()),
        (8, 0, b"<< /Title (Old Beta) /Parent 6 0 R /Prev 7 0 R /Dest 10 0 R >>".to_vec()),
        (9, 0, b"<< /S /URI /URI (https://old-action-marker.invalid/) >>".to_vec()),
        (10, 0, b"[4 0 R /Fit]".to_vec()),
    ])
}

#[test]
fn test_editor_set_outline_drops_the_objects_the_old_items_pointed_at() {
    let mut editor = DocumentEditor::from_bytes(document_with_linked_outline()).unwrap();
    let mut outline = OutlineBuilder::new();
    outline.add_item(OutlineItem::new("New", 0));
    editor.set_outline(outline);
    // Without garbage collection, so only the outline's own handling decides
    // what is written.
    let bytes = editor
        .save_to_bytes_with_options(SaveOptions {
            garbage_collect: false,
            ..SaveOptions::full_rewrite()
        })
        .unwrap();
    assert!(!contains(&bytes, b"old-action-marker"), "the old item's action is not written");
    for old in 6..=10 {
        let header = format!("\n{old} 0 obj");
        assert!(!contains(&bytes, header.as_bytes()), "object {old} belonged to the old outline");
    }
    let doc = reload(bytes);
    assert_eq!(doc.page_count().unwrap(), 2, "the pages the old items named stay");
    assert_eq!(doc.get_outline().unwrap().unwrap()[0].title, "New");
}

#[test]
fn test_editor_set_outline_can_name_a_duplicated_page() {
    let mut editor = DocumentEditor::from_bytes(document_with_outline()).unwrap();
    assert_eq!(editor.duplicate_page(0).unwrap(), 2);
    let mut outline = OutlineBuilder::new();
    outline.add_item(OutlineItem::new("Copy", 2));
    outline.add_item(OutlineItem::new("Second", 1));
    editor.set_outline(outline);
    let doc = reload(editor.save_to_bytes().unwrap());
    assert_eq!(doc.page_count().unwrap(), 3);
    let items = doc.get_outline().unwrap().unwrap();
    assert!(matches!(items[0].dest, Some(Destination::PageIndex(2))), "{:?}", items[0].dest);
    assert!(matches!(items[1].dest, Some(Destination::PageIndex(1))));
}
