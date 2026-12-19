//! A merged document declares the newer of the two versions.
//!
//! ISO 32000-1 Annex I.2: a document's version should be the most recent of
//! the writing product's, the original file's, and the inserted file's.
//! Merging a PDF 1.7 file into a 1.4 one saved a 1.4 header over pages that
//! use 1.7 features.

mod common;

use pdf_oxide::editor::DocumentEditor;

fn with_version(version: &str) -> Vec<u8> {
    let mut pdf = common::one_page("BT /F1 12 Tf 72 700 Td (Page) Tj ET");
    assert!(pdf.starts_with(b"%PDF-1.4"));
    pdf[5..8].copy_from_slice(version.as_bytes());
    pdf
}

fn merged_header(target: &str, inserted: &str) -> String {
    let mut editor = DocumentEditor::from_bytes(with_version(target)).unwrap();
    editor.merge_from_bytes(&with_version(inserted)).unwrap();
    let saved = editor.save_to_bytes().unwrap();
    String::from_utf8_lossy(&saved[..8]).into_owned()
}

#[test]
fn test_merging_a_1_7_file_into_a_1_4_file_saves_1_7() {
    assert_eq!(merged_header("1.4", "1.7"), "%PDF-1.7");
}

/// **The control.** An older inserted file does not lower the version.
#[test]
fn test_merging_a_1_4_file_into_a_1_7_file_keeps_1_7() {
    assert_eq!(merged_header("1.7", "1.4"), "%PDF-1.7");
}
