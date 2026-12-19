//! An incremental save on an encrypted document appends encrypted objects.
//!
//! ISO 32000-1:2008 §7.5.6: the added trailer "shall contain all the entries
//! except the Prev entry … from the previous trailer", so it repeats
//! `/Encrypt` and `/ID`; §7.6.2: strings and streams are encrypted under the
//! file key with each object's own number and generation (Algorithm 1), and
//! the key is the document's — `/ID` feeds its derivation, so a fresh key
//! would not decrypt. An appended object written in the clear is read by a
//! conforming reader as ciphertext and comes out as noise, which is why the
//! save refused encrypted sources until it could do this.

use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::writer::{DocumentBuilder, DocumentMetadata, PageSize};
use pdf_oxide::PdfDocument;

const BODY: &str = "INCREMENTAL-BODY-5d21";
const NEW_TITLE: &str = "Appended Title 9c4e";
const USER: &str = "user-pw";
const OWNER: &str = "owner-pw";

fn encrypted_source(algorithm: EncryptionAlgorithm) -> Vec<u8> {
    let mut builder = DocumentBuilder::new().metadata(DocumentMetadata::new().title("Original"));
    builder
        .page(PageSize::Letter)
        .at(72.0, 720.0)
        .text(BODY)
        .done();
    let plain = builder.build().expect("build");
    let mut editor = DocumentEditor::from_bytes(plain).expect("open plain");
    editor
        .save_to_bytes_with_options(SaveOptions::with_encryption(
            EncryptionConfig::new(USER, OWNER).with_algorithm(algorithm),
        ))
        .expect("encrypt")
}

/// Save a new title incrementally; returns the source and the output bytes.
fn save_incrementally(algorithm: EncryptionAlgorithm) -> (Vec<u8>, Vec<u8>) {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("source.pdf");
    let out = dir.path().join("updated.pdf");
    let source = encrypted_source(algorithm);
    std::fs::write(&src, &source).expect("write source");
    let doc = PdfDocument::open(&src).expect("open source");
    assert!(doc.authenticate(USER.as_bytes()).expect("authenticate"));
    let mut editor = DocumentEditor::from_document(doc).expect("editor");
    editor.set_title(NEW_TITLE);
    editor
        .save_with_options(&out, SaveOptions::incremental())
        .expect("incremental save on an encrypted source");
    (source, std::fs::read(&out).expect("read output"))
}

fn check(algorithm: EncryptionAlgorithm) {
    let (source, output) = save_incrementally(algorithm);
    assert!(
        output.starts_with(&source),
        "{algorithm:?}: the update must append to the original"
    );

    let doc = PdfDocument::from_bytes(output.clone()).expect("reopen");
    assert!(doc.is_encrypted(), "{algorithm:?}: the updated file is still encrypted");
    assert!(
        doc.authenticate(USER.as_bytes()).expect("authenticate"),
        "{algorithm:?}: the original password opens the updated file"
    );
    let info = doc.document_info().expect("info");
    assert_eq!(
        info.title.as_deref(),
        Some(NEW_TITLE),
        "{algorithm:?}: the appended /Info decrypts to the new title"
    );
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains(BODY), "{algorithm:?}: the original page still decrypts: {text:?}");

    let appended = &output[source.len()..];
    assert!(
        !appended
            .windows(NEW_TITLE.len())
            .any(|w| w == NEW_TITLE.as_bytes()),
        "{algorithm:?}: the appended title is written in the clear"
    );
}

#[test]
fn test_incremental_save_on_aes_256_appends_encrypted_objects() {
    check(EncryptionAlgorithm::Aes256);
}

// Revision 4 and below need primitives the FIPS build refuses to write.
#[cfg(not(feature = "fips"))]
#[test]
fn test_incremental_save_on_aes_128_appends_encrypted_objects() {
    check(EncryptionAlgorithm::Aes128);
}

// Revision 4 and below need primitives the FIPS build refuses to write.
#[cfg(not(feature = "fips"))]
#[test]
fn test_incremental_save_on_rc4_128_appends_encrypted_objects() {
    check(EncryptionAlgorithm::Rc4_128);
}
