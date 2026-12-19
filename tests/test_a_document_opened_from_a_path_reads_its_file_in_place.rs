//! A document opened from a path reads its file by offset instead of holding
//! a copy of it (ISO 32000-1:2008 §7.5.5–7.5.6: every object is found by its
//! byte offset), and reads it as it was when opened: a file truncated or
//! rewritten while the document is open is an error, never its new or
//! missing bytes.

mod common;

use common::build_pdf_with_page_extras;
use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::PdfDocument;
use std::io::Write;

/// Pages of text whose content streams run past the reader's 64 KiB blocks,
/// so a page is read across several of them.
fn long_pages() -> Vec<u8> {
    pages_of_lines(2500)
}

/// Four pages of `lines` lines of text each.
fn pages_of_lines(lines: usize) -> Vec<u8> {
    build_pdf_with_page_extras(4, |page| {
        (0..lines)
            .map(|line| {
                format!("BT /F1 9 Tf 72 {} Td (page {page} line {line}) Tj ET\n", line % 700)
            })
            .collect()
    })
}

fn write_temp(bytes: &[u8]) -> tempfile::NamedTempFile {
    let mut file = tempfile::NamedTempFile::new().expect("temp file");
    file.write_all(bytes).expect("write");
    file.flush().expect("flush");
    file
}

fn all_text(doc: &PdfDocument) -> Vec<String> {
    (0..doc.page_count().expect("pages"))
        .map(|p| doc.extract_text(p).expect("text"))
        .collect()
}

#[test]
fn test_a_document_read_from_its_file_equals_the_same_bytes_read_from_memory() {
    let bytes = long_pages();
    assert!(bytes.len() > 4 * 64 * 1024, "the fixture spans many blocks");
    let file = write_temp(&bytes);
    let from_file = PdfDocument::open(file.path()).expect("open path");
    let from_memory = PdfDocument::from_bytes(bytes.clone()).expect("from bytes");

    let text = all_text(&from_file);
    assert!(text[3].contains("page 3 line 2499"), "the last line of the last page is read");
    assert_eq!(text, all_text(&from_memory));

    let ids = from_memory.all_object_ids();
    assert_eq!(from_file.all_object_ids(), ids);
    for id in ids {
        let r = pdf_oxide::object::ObjectRef::new(id, 0);
        assert_eq!(
            from_file.load_object(r).expect("object from the file"),
            from_memory.load_object(r).expect("object from memory"),
            "object {id}"
        );
    }
    assert_eq!(from_file.source_len(), bytes.len() as u64);
    assert_eq!(*from_file.source_bytes().expect("bytes"), bytes);
}

/// A file with no usable cross-reference table is repaired by scanning it
/// (§7.5.4 offsets rebuilt from the `N G obj` headers); the scan reads the
/// file a window at a time and finds what reading it whole finds.
#[test]
fn test_a_damaged_file_is_repaired_from_its_file_as_from_its_bytes() {
    let mut bytes = long_pages();
    let at = bytes
        .windows(9)
        .rposition(|w| w == b"startxref")
        .expect("startxref");
    bytes.truncate(at);
    bytes.extend_from_slice(b"startxref\n999999999\n%%EOF\n");
    let file = write_temp(&bytes);
    let from_file = PdfDocument::open(file.path()).expect("repaired from the file");
    let from_memory = PdfDocument::from_bytes(bytes).expect("repaired from bytes");
    assert_eq!(all_text(&from_file), all_text(&from_memory));
    assert!(all_text(&from_file)[2].contains("page 2 line 17"));
}

#[test]
fn test_a_file_truncated_while_open_is_an_error_not_missing_text() {
    let bytes = long_pages();
    let file = write_temp(&bytes);
    let doc = PdfDocument::open(file.path()).expect("open");
    assert_eq!(doc.page_count().expect("pages"), 4);
    // The last pages' content streams lie in the half cut off.
    file.as_file()
        .set_len(bytes.len() as u64 / 2)
        .expect("truncate");
    let err = doc
        .extract_text(3)
        .expect_err("a page read from a truncated file is an error");
    assert!(err.to_string().contains("changed or was truncated"), "{err}");
    assert!(doc.source_bytes().is_err(), "the original bytes are gone");
}

#[test]
fn test_a_file_rewritten_while_open_is_an_error_not_the_new_files_text() {
    let bytes = long_pages();
    let file = write_temp(&bytes);
    let doc = PdfDocument::open(file.path()).expect("open");
    assert_eq!(doc.page_count().expect("pages"), 4);
    // Another document of the same length, written later than the open.
    let other: Vec<u8> = bytes
        .iter()
        .map(|&b| if b == b'l' { b'L' } else { b })
        .collect();
    std::fs::write(file.path(), &other).expect("rewrite");
    let later = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
    std::fs::File::options()
        .write(true)
        .open(file.path())
        .and_then(|f| f.set_modified(later))
        .expect("set the modification time");
    match doc.extract_text(2) {
        Err(err) => assert!(err.to_string().contains("changed or was truncated"), "{err}"),
        Ok(text) => panic!("read the rewritten file as the opened one: {}", &text[..80]),
    }
}

/// An incremental update (§7.5.6) of a document read from its file appends
/// to the file's bytes, which it reads from the file.
#[test]
fn test_an_incremental_save_of_a_file_backed_document_appends_to_its_file() {
    let bytes = pages_of_lines(700);
    let file = write_temp(&bytes);
    let out = tempfile::NamedTempFile::new().expect("output");
    let mut editor = DocumentEditor::open(file.path()).expect("editor");
    editor.set_title("An updated title");
    editor
        .save_with_options(out.path(), SaveOptions::incremental())
        .expect("incremental save");
    let saved = std::fs::read(out.path()).expect("read output");
    assert!(saved.starts_with(&bytes), "the update follows the original bytes");
    let reopened = PdfDocument::open(out.path()).expect("reopen");
    assert_eq!(all_text(&reopened), all_text(&PdfDocument::from_bytes(bytes).expect("orig")));
    let mut check = DocumentEditor::open(out.path()).expect("editor of the output");
    assert_eq!(check.get_info().expect("info").title.as_deref(), Some("An updated title"));
}

/// Saving an editor over the very file it opened — incrementally, which
/// rewrites the file in place, or in full — leaves the editor reading the
/// document it opened, and a second save works.
#[test]
fn test_an_editor_saved_over_its_own_file_keeps_reading_the_document_it_opened() {
    let bytes = pages_of_lines(700);
    let dir = tempfile::tempdir().expect("dir");
    let path = dir.path().join("in-place.pdf");
    std::fs::write(&path, &bytes).expect("write");
    let expected = all_text(&PdfDocument::from_bytes(bytes.clone()).expect("orig"));

    let mut editor = DocumentEditor::open(&path).expect("editor");
    editor.set_title("First");
    editor
        .save_with_options(&path, SaveOptions::incremental())
        .expect("incremental save over the source");
    let after_first = std::fs::read(&path).expect("read");
    assert!(after_first.starts_with(&bytes));
    editor.set_title("Second");
    editor
        .save_with_options(&path, SaveOptions::incremental())
        .expect("a second incremental save over the source");
    let after_second = std::fs::read(&path).expect("read");
    assert!(
        after_second.starts_with(&bytes),
        "the update still follows the bytes the editor opened"
    );
    assert_eq!(all_text(&PdfDocument::open(&path).expect("reopen")), expected);

    editor.set_title("Third");
    editor.save(&path).expect("full rewrite over the source");
    let reopened = PdfDocument::open(&path).expect("reopen");
    assert_eq!(all_text(&reopened), expected);
    let mut check = DocumentEditor::open(&path).expect("editor of the output");
    assert_eq!(check.get_info().expect("info").title.as_deref(), Some("Third"));
}

/// The whole-document text read fails when the file was truncated, rather
/// than leaving the pages it could not read out of an `Ok` result.
#[test]
fn test_the_whole_documents_text_from_a_truncated_file_is_an_error() {
    let bytes = long_pages();
    let file = write_temp(&bytes);
    let doc = PdfDocument::open(file.path()).expect("open");
    assert_eq!(doc.page_count().expect("pages"), 4);
    file.as_file()
        .set_len(bytes.len() as u64 / 2)
        .expect("truncate");
    let err = doc
        .extract_all_text()
        .expect_err("the document's text from a truncated file is an error");
    assert!(err.to_string().contains("changed or was truncated"), "{err}");
}

/// Another document open on a file an editor saves over keeps reading the
/// file it opened: the save replaces the file rather than rewriting it in
/// place.
#[cfg(unix)]
#[test]
fn test_a_document_open_on_a_file_an_editor_saves_over_keeps_reading_it() {
    let bytes = pages_of_lines(700);
    let dir = tempfile::tempdir().expect("dir");
    let path = dir.path().join("shared.pdf");
    std::fs::write(&path, &bytes).expect("write");
    let reader = PdfDocument::open(&path).expect("reader");
    let mut editor = DocumentEditor::open(&path).expect("editor");
    editor.set_title("Saved over");
    editor
        .save_with_options(&path, SaveOptions::incremental())
        .expect("incremental save over the file");
    let expected = all_text(&PdfDocument::from_bytes(bytes).expect("orig"));
    assert_eq!(all_text(&reader), expected);
}
