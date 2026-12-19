//! An incremental update starts on a new line after the original `%%EOF`.
//!
//! ISO 32000-1 §7.5.5: the last line of a file contains only `%%EOF`, and an
//! update is appended after it (§7.5.6). A source that ended `%%EOF` with no
//! end-of-line marker had its first appended object written straight after
//! it, `%%EOF15 0 obj`, so the original's last line no longer held only the
//! marker.

use pdf_oxide::editor::{DocumentEditor, SaveOptions};

#[test]
fn test_update_after_an_unterminated_eof_begins_a_new_line() {
    let mut source = std::fs::read("tests/fixtures/simple.pdf").unwrap();
    while source.last().is_some_and(|b| b.is_ascii_whitespace()) {
        source.pop();
    }
    assert!(source.ends_with(b"%%EOF"));
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("in.pdf");
    std::fs::write(&input, &source).unwrap();

    let mut editor = DocumentEditor::open(&input).unwrap();
    editor.set_title("Updated");
    let output = dir.path().join("out.pdf");
    editor
        .save_with_options(&output, SaveOptions::incremental())
        .unwrap();

    let saved = std::fs::read(&output).unwrap();
    let after = &saved[source.len()..];
    assert!(
        after.starts_with(b"\n") || after.starts_with(b"\r"),
        "the update follows %%EOF on the same line: {:?}",
        String::from_utf8_lossy(&after[..after.len().min(20)])
    );
}
