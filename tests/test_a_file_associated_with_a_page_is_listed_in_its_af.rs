//! A file associated with a page is embedded and listed in that page's /AF
//! array with its relationship, and the document's own /AF is left alone.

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

#[test]
fn test_a_page_lists_the_file_associated_with_it() {
    let mut editor = DocumentEditor::from_bytes(two_pages()).unwrap();
    let file = EmbeddedFile::new("rows.csv", b"a,b\n1,2\n".to_vec())
        .with_af_relationship(AFRelationship::Data);
    editor.associate_file_with_page(1, file).unwrap();
    let out = editor.save_to_bytes().unwrap();

    let doc = PdfDocument::from_bytes(out).unwrap();
    assert!(doc.associated_files(AfOwner::Page(0)).unwrap().is_empty());
    let on_page = doc.associated_files(AfOwner::Page(1)).unwrap();
    assert_eq!(on_page.len(), 1);
    assert_eq!(on_page[0].name, "rows.csv");
    assert_eq!(on_page[0].relationship, "Data");
    assert_eq!(on_page[0].data, b"a,b\n1,2\n");
    assert!(doc.associated_files(AfOwner::Document).unwrap().is_empty());
}

#[test]
fn test_a_page_that_does_not_exist_is_refused() {
    let mut editor = DocumentEditor::from_bytes(two_pages()).unwrap();
    let file = EmbeddedFile::new("x.txt", b"x".to_vec());
    assert!(editor.associate_file_with_page(2, file).is_err());
}
