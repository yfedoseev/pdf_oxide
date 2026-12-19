//! Saving a document with a whiteout region warns that the covered text is
//! still in the file.
//!
//! A whiteout region is a white rectangle drawn over the page: the glyphs
//! under it stay in the content stream, so search, copy and extraction still
//! find them. Removing content is redaction (ISO 32000-1 §12.5.6.23), a
//! separate, destructive step. Covering text and saving with nothing said
//! lets a caller who took the cover for removal publish the text.

mod common;

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::extractors::warnings::{drain_global_warnings, WarningCategory};
use pdf_oxide::redaction::RedactionOptions;

fn page() -> Vec<u8> {
    common::one_page("BT /F1 12 Tf 72 700 Td (Account 0042) Tj ET")
}

fn whiteout_warnings() -> Vec<String> {
    drain_global_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::ContentChanged && w.message.contains("whiteout"))
        .map(|w| w.message)
        .collect()
}

#[test]
fn test_a_whiteout_region_warns_on_save_that_its_text_remains() {
    let _ = drain_global_warnings();
    let mut editor = DocumentEditor::from_bytes(page()).unwrap();
    editor.erase_region(0, [60.0, 690.0, 300.0, 720.0]).unwrap();
    let bytes = editor.save_to_bytes().unwrap();
    let warned = whiteout_warnings();
    assert_eq!(warned.len(), 1, "{warned:?}");
    assert!(warned[0].contains("redact"), "the warning points to redaction: {warned:?}");
    // The text is indeed still there.
    let doc = pdf_oxide::PdfDocument::from_bytes(bytes).unwrap();
    assert!(doc.extract_text(0).unwrap().contains("0042"));
}

#[test]
fn test_destructive_redaction_and_a_plain_save_raise_no_whiteout_warning() {
    let _ = drain_global_warnings();
    let mut editor = DocumentEditor::from_bytes(page()).unwrap();
    editor.save_to_bytes().unwrap();
    assert!(whiteout_warnings().is_empty());

    let mut editor = DocumentEditor::from_bytes(page()).unwrap();
    editor
        .add_redaction(0, [60.0, 690.0, 300.0, 720.0], None)
        .unwrap();
    editor
        .apply_redactions_destructive(RedactionOptions::default())
        .unwrap();
    let bytes = editor.save_to_bytes().unwrap();
    assert!(whiteout_warnings().is_empty());
    let doc = pdf_oxide::PdfDocument::from_bytes(bytes).unwrap();
    assert!(!doc.extract_text(0).unwrap().contains("0042"));
}
