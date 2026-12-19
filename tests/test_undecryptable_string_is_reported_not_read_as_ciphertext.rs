//! A string in an encrypted file that does not decrypt has no value
//! (ISO 32000-1 §7.6.2). It must not be handed on as its ciphertext, and the
//! loss must be reported in the structured warnings. Bytes that read as a
//! text string were left in the clear by their producer and are kept, still
//! reported.

use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::writer::{DocumentBuilder, DocumentMetadata, PageSize};
use pdf_oxide::PdfDocument;

const TITLE: &str = "Round Trip";

/// A one-page file titled `TITLE`, saved with AES-256 and an empty user
/// password.
fn encrypted_file() -> Vec<u8> {
    let mut builder = DocumentBuilder::new();
    builder = builder.metadata(DocumentMetadata::new().title(TITLE));
    {
        let page = builder.page(PageSize::Letter);
        page.at(72.0, 720.0).text("Body").done();
    }
    let plain = builder.build().expect("build the plain file");
    let mut editor = DocumentEditor::from_bytes(plain).expect("open the plain file");
    let config = EncryptionConfig::new("", "owner").with_algorithm(EncryptionAlgorithm::Aes256);
    editor
        .save_to_bytes_with_options(SaveOptions::with_encryption(config))
        .expect("save encrypted")
}

/// The same file with the encrypted `/Title` replaced by the hex digits
/// `hex`, which must be shorter than it; the digits left over are replaced
/// by white space inside the hex string (§7.3.4.3), so no offset moves.
fn with_title_hex(mut bytes: Vec<u8>, hex: &str) -> Vec<u8> {
    let key = b"/Title <";
    let start = bytes
        .windows(key.len())
        .position(|w| w == key)
        .expect("the encrypted /Title is written as a hex string in the clear")
        + key.len();
    let end = start
        + bytes[start..]
            .iter()
            .position(|&b| b == b'>')
            .expect("the hex string is closed");
    assert!(end - start > hex.len(), "the encrypted title is longer than the replacement");
    bytes[start..start + hex.len()].copy_from_slice(hex.as_bytes());
    for b in &mut bytes[start + hex.len()..end] {
        *b = b' ';
    }
    bytes
}

/// 17 bytes (an IV and one stray byte), which no AES string can be, and
/// which are control codes, not text.
fn truncated_ciphertext() -> String {
    "00".repeat(16) + "13"
}

/// A title a producer left in the clear: 11 bytes, too short to decrypt,
/// that read as text.
const PLAIN: &str = "Plain title";

fn hex(s: &str) -> String {
    s.bytes().map(|b| format!("{b:02X}")).collect()
}

fn open(bytes: Vec<u8>) -> PdfDocument {
    let doc = PdfDocument::from_bytes(bytes).expect("parse");
    assert!(doc.authenticate(b"").expect("authenticate"), "the empty user password opens it");
    doc
}

fn string_warnings(doc: &PdfDocument) -> Vec<String> {
    doc.structured_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::Encryption && w.message.contains("/Title"))
        .map(|w| w.message)
        .collect()
}

#[test]
fn test_undecryptable_title_is_not_read_as_its_ciphertext() {
    let doc = open(with_title_hex(encrypted_file(), &truncated_ciphertext()));
    let info = doc.document_info().expect("the document still loads");
    let title = info.title.unwrap_or_default();
    assert!(title.is_empty(), "the undecryptable title was read as {title:?}");
    let warnings = string_warnings(&doc);
    assert_eq!(warnings.len(), 1, "one warning names the /Title string: {warnings:?}");
}

#[test]
fn test_decryptable_title_reads_back_without_a_warning() {
    let doc = open(encrypted_file());
    let info = doc.document_info().expect("read /Info");
    assert_eq!(info.title.as_deref(), Some(TITLE));
    assert!(string_warnings(&doc).is_empty());
}

#[test]
fn test_undecryptable_title_that_reads_as_text_is_kept_and_reported() {
    let doc = open(with_title_hex(encrypted_file(), &hex(PLAIN)));
    let info = doc.document_info().expect("the document still loads");
    assert_eq!(info.title.as_deref(), Some(PLAIN), "a title left in the clear is kept");
    let warnings = string_warnings(&doc);
    assert_eq!(warnings.len(), 1, "it is still reported: {warnings:?}");
}
