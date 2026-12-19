//! The document information dictionary reads back whole, from the read-only
//! document as from the editor.
//!
//! ISO 32000-1:2008 §14.3.3 (Table 317) defines the entries — Title, Author,
//! Subject, Keywords, Creator, Producer, CreationDate, ModDate — as text strings
//! and dates, and §7.3.10 lets any value be an indirect reference. The only
//! reader, `DocumentEditor::get_info`, read `/Info` only when the trailer held
//! a reference, and took an entry only when its value was a direct string, so
//! a title stored as `5 0 R` came back `None`. The read-only `PdfDocument` had
//! no reader at all, which left the bindings built on it (Python, WASM) with
//! nothing to expose.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

/// `info` is written as the trailer's `/Info` value; object 5 is the string
/// `(Referenced title)` and object 6 a complete information dictionary.
fn with_info(info: &str) -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 7];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, b"");
    obj(&mut buf, &mut off, 5, "(Referenced title)");
    obj(
        &mut buf,
        &mut off,
        6,
        // Author is UTF-16BE with a byte-order mark (§7.9.2.2): "Zoë".
        "<< /Title 5 0 R /Author <FEFF005A006F00EB> /Subject (Tests) \
         /Keywords (pdf, info) /Creator (Writer) /Producer (Press) \
         /CreationDate (D:20260101120000Z) /ModDate (D:20260922080000Z) >>",
    );
    write_xref(&mut buf, &off);
    String::from_utf8_lossy(&buf)
        .replace("/Root 1 0 R >>", &format!("/Root 1 0 R /Info {info} >>"))
        .into_bytes()
}

fn assert_whole(info: &pdf_oxide::editor::DocumentInfo) {
    assert_eq!(info.title.as_deref(), Some("Referenced title"));
    assert_eq!(info.author.as_deref(), Some("Zoë"));
    assert_eq!(info.subject.as_deref(), Some("Tests"));
    assert_eq!(info.keywords.as_deref(), Some("pdf, info"));
    assert_eq!(info.creator.as_deref(), Some("Writer"));
    assert_eq!(info.producer.as_deref(), Some("Press"));
    assert_eq!(info.creation_date.as_deref(), Some("D:20260101120000Z"));
    assert_eq!(info.mod_date.as_deref(), Some("D:20260922080000Z"));
}

#[test]
fn test_read_only_document_reads_every_information_entry() {
    let doc = PdfDocument::from_bytes(with_info("6 0 R")).expect("open");
    assert_whole(&doc.document_info().expect("info"));
}

#[test]
fn test_editor_reads_an_entry_stored_as_a_reference() {
    let mut editor = DocumentEditor::from_bytes(with_info("6 0 R")).expect("open");
    assert_whole(&editor.get_info().expect("info"));
}

/// Table 15 asks for an indirect reference; a direct dictionary is still the
/// document's information, and readers take it.
#[test]
fn test_a_direct_information_dictionary_is_read() {
    let direct = "<< /Title (Direct) /Producer (Press) >>";
    let doc = PdfDocument::from_bytes(with_info(direct)).expect("open");
    let info = doc.document_info().expect("info");
    assert_eq!(info.title.as_deref(), Some("Direct"));
    let mut editor = DocumentEditor::from_bytes(with_info(direct)).expect("open");
    assert_eq!(editor.get_info().expect("info").title.as_deref(), Some("Direct"));
}

#[test]
fn test_a_document_without_information_reads_empty() {
    let doc = PdfDocument::from_bytes(with_info("null")).expect("open");
    let info = doc.document_info().expect("info");
    assert!(info.title.is_none() && info.producer.is_none() && info.mod_date.is_none());
}
