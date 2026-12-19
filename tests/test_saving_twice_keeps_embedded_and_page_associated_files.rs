//! Saving does not consume the files queued for embedding: a second save
//! writes them again, and a file tied to a page that is gone is skipped.

use pdf_oxide::associated_files::AfOwner;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::writer::{AFRelationship, DocumentBuilder, EmbeddedFile, PageSize};
use pdf_oxide::PdfDocument;

fn two_pages() -> Vec<u8> {
    let mut b = DocumentBuilder::new();
    b.page(PageSize::Letter)
        .at(72.0, 700.0)
        .text("first")
        .done();
    b.page(PageSize::Letter)
        .at(72.0, 700.0)
        .text("second")
        .done();
    b.build().unwrap()
}

fn csv(name: &str) -> EmbeddedFile {
    EmbeddedFile::new(name, b"a,b\n1,2\n".to_vec()).with_af_relationship(AFRelationship::Data)
}

#[test]
fn test_a_second_save_still_writes_the_page_associated_file() {
    let mut editor = DocumentEditor::from_bytes(two_pages()).unwrap();
    editor.associate_file_with_page(1, csv("rows.csv")).unwrap();
    let first = editor.save_to_bytes().unwrap();
    let second = editor.save_to_bytes().unwrap();
    for out in [first, second] {
        let doc = PdfDocument::from_bytes(out).unwrap();
        let on_page = doc.associated_files(AfOwner::Page(1)).unwrap();
        assert_eq!(on_page.len(), 1, "the file is gone");
        assert_eq!(on_page[0].name, "rows.csv");
    }
}

#[test]
fn test_a_second_save_still_writes_the_embedded_file() {
    let mut editor = DocumentEditor::from_bytes(two_pages()).unwrap();
    editor.embed_file("notes.txt", b"hello".to_vec()).unwrap();
    let first = editor.save_to_bytes().unwrap();
    let second = editor.save_to_bytes().unwrap();
    assert!(first.windows(9).any(|w| w == b"notes.txt"));
    assert!(second.windows(9).any(|w| w == b"notes.txt"), "the file is gone");
}

#[test]
fn test_a_page_keeps_the_files_it_already_lists() {
    let mut editor = DocumentEditor::from_bytes(two_pages()).unwrap();
    editor.associate_file_with_page(0, csv("one.csv")).unwrap();
    let saved = editor.save_to_bytes().unwrap();
    let mut editor = DocumentEditor::from_bytes(saved).unwrap();
    editor.associate_file_with_page(0, csv("two.csv")).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let mut names: Vec<String> = doc
        .associated_files(AfOwner::Page(0))
        .unwrap()
        .into_iter()
        .map(|f| f.name)
        .collect();
    names.sort();
    assert_eq!(names, ["one.csv", "two.csv"]);
}

#[test]
fn test_a_file_associated_with_a_removed_page_is_not_embedded() {
    let mut editor = DocumentEditor::from_bytes(two_pages()).unwrap();
    editor
        .associate_file_with_page(1, csv("orphan.csv"))
        .unwrap();
    editor.remove_page(1).unwrap();
    let out = editor.save_to_bytes().unwrap();
    assert!(!out.windows(10).any(|w| w == b"orphan.csv"), "an orphaned file was embedded");
}
