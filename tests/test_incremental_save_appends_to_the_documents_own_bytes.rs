//! An incremental update is appended to the bytes the document was read from.
//!
//! `write_incremental` re-read the original from `source_path`. An editor
//! opened with `DocumentEditor::from_bytes` has no such file, so every
//! incremental save of it failed with an IO error; and an editor opened from
//! a path appended its update to whatever the file held at save time, while
//! the update's cross-reference offsets and `/Prev` (ISO 32000-1:2008 §7.5.6)
//! were computed from the bytes it had read. The update goes after the bytes
//! the document was read from; a file changed since it was opened is refused.

mod common;

use pdf_oxide::editor::{DocumentEditor, SaveOptions};

#[test]
fn test_incremental_save_of_an_editor_opened_from_bytes_succeeds() {
    let source = common::build_pdf_with_page_extras(1, |_| String::new());
    let mut editor = DocumentEditor::from_bytes(source.clone()).expect("open");
    editor.set_title("Updated");
    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("out.pdf");
    editor
        .save_with_options(&out, SaveOptions::incremental())
        .expect("incremental save");
    let written = std::fs::read(&out).expect("read");
    assert!(written.starts_with(&source), "the update must follow the original bytes");
    assert!(written.len() > source.len());
    assert!(written.windows(7).any(|w| w == b"Updated"));
}

/// An editor opened from a path reads its file by offset; a file changed on
/// disk after it was opened is no longer the document the update's offsets
/// and `/Prev` were computed from, so the save is refused, loudly, and
/// nothing is written — neither an update appended to the new file's bytes
/// nor one appended to a mix of the two.
#[test]
fn test_incremental_save_refuses_a_file_changed_since_it_was_read() {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("src.pdf");
    let source = common::build_pdf_with_page_extras(1, |_| String::new());
    std::fs::write(&src, &source).expect("write");
    let mut editor = DocumentEditor::open(&src).expect("open");
    // The file changes on disk after it was read.
    std::fs::write(&src, b"%PDF-1.4\nnot the document that was opened\n").expect("overwrite");
    editor.set_title("Updated");
    let out = dir.path().join("out.pdf");
    let err = editor
        .save_with_options(&out, SaveOptions::incremental())
        .expect_err("an incremental save over a changed file");
    assert!(err.to_string().contains("changed or was truncated"), "{err}");
    assert!(!out.exists(), "nothing is written");
}
