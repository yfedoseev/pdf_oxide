//! An incremental save refuses the edits it cannot write.
//!
//! `write_incremental` appends the editor's modified objects and its `/Info`
//! after the untouched original, and nothing else. Every other kind of pending
//! edit — a removed or reordered page, a whiteout region, a staged or applied
//! redaction, an added form field, an embedded file, overlay content, a page
//! property change — lived in state that path never read, so the save
//! reported success and wrote a file without the edit. For a destructive
//! redaction that is the worst outcome available: the caller believes the
//! content is gone, and it is in the output, untouched.
//!
//! ISO 32000-1:2008 §7.5.6 lets an update carry any change, so these are not
//! impossible — only unimplemented. Until they are written, the save fails and
//! says which edit it would have dropped; a full rewrite carries all of them.
//! Metadata, which the incremental path does write, still saves.

mod common;

use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::geometry::Rect;
use pdf_oxide::writer::form_fields::TextFieldWidget;

fn two_pages() -> Vec<u8> {
    common::build_pdf_with_page_extras(2, |i| format!("BT /F1 12 Tf 72 700 Td (Page {i}) Tj ET"))
}

fn incremental(editor: &mut DocumentEditor) -> pdf_oxide::Result<()> {
    let dir = tempfile::tempdir().expect("tempdir");
    editor.save_with_options(dir.path().join("out.pdf"), SaveOptions::incremental())
}

#[test]
fn test_incremental_save_refuses_a_removed_page() {
    let mut editor = DocumentEditor::from_bytes(two_pages()).expect("open");
    editor.remove_page(1).expect("remove");
    let err = incremental(&mut editor).expect_err("a removed page cannot be written incrementally");
    assert!(err.to_string().contains("page"), "{err}");
}

#[test]
fn test_incremental_save_refuses_a_whiteout_region() {
    let mut editor = DocumentEditor::from_bytes(two_pages()).expect("open");
    editor
        .erase_region(0, [70.0, 690.0, 200.0, 720.0])
        .expect("erase");
    assert!(incremental(&mut editor).is_err());
}

#[test]
fn test_incremental_save_refuses_a_new_form_field() {
    let mut editor = DocumentEditor::from_bytes(two_pages()).expect("open");
    editor
        .add_form_field(0, TextFieldWidget::new("email", Rect::new(72.0, 600.0, 200.0, 20.0)))
        .expect("add");
    assert!(incremental(&mut editor).is_err());
}
