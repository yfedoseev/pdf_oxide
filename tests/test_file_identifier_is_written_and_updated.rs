//! A written file carries a file identifier, and an update changes its second
//! half.
//!
//! ISO 32000-1 §14.4: the trailer's `/ID` is two byte strings; the first is a
//! permanent identifier, set when the file is created, and the second "shall
//! be a changing identifier" for each version. `PdfWriter` wrote no `/ID`, a
//! full rewrite wrote one only when encrypting, and an incremental update
//! copied the old one, so an updated file claimed to be unchanged.

use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::writer::PdfWriter;
use pdf_oxide::PdfDocument;

fn fresh() -> Vec<u8> {
    let mut writer = PdfWriter::new();
    writer.add_page(612.0, 792.0);
    writer.finish().expect("build")
}

#[test]
fn test_a_new_file_has_an_identifier() {
    let doc = PdfDocument::from_bytes(fresh()).unwrap();
    let (permanent, changing) = doc.file_identifier().expect("no /ID");
    assert_eq!(permanent.len(), 16);
    assert_eq!(permanent, changing, "a new file's two halves are the same");
}

#[test]
fn test_a_rewrite_keeps_the_first_half_and_changes_the_second() {
    let source = fresh();
    let (permanent, changing) = PdfDocument::from_bytes(source.clone())
        .unwrap()
        .file_identifier()
        .unwrap();
    let mut editor = DocumentEditor::from_bytes(source).unwrap();
    editor.set_title("Edited");
    let saved = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let (p2, c2) = saved.file_identifier().expect("the rewrite dropped /ID");
    assert_eq!(p2, permanent, "the permanent identifier changed");
    assert_ne!(c2, changing, "the changing identifier did not change");
}

#[test]
fn test_an_incremental_update_changes_the_second_half() {
    let source = fresh();
    let (permanent, changing) = PdfDocument::from_bytes(source.clone())
        .unwrap()
        .file_identifier()
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("in.pdf");
    std::fs::write(&input, &source).unwrap();
    let mut editor = DocumentEditor::open(&input).unwrap();
    editor.set_title("Edited");
    let output = dir.path().join("out.pdf");
    editor
        .save_with_options(&output, SaveOptions::incremental())
        .unwrap();
    let saved = PdfDocument::open(&output).unwrap();
    let (p2, c2) = saved.file_identifier().expect("no /ID after the update");
    assert_eq!(p2, permanent);
    assert_ne!(c2, changing, "an updated file claims to be unchanged");
}
