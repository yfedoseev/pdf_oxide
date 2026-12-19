//! An encrypted file keys each string and stream with the object's number
//! and generation, so reading and re-writing an object that has a generation
//! other than 0 must use that generation to decrypt it.
#![cfg(not(feature = "fips"))]

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::PdfDocument;

const STRING: &[u8] = b"SECRET-STRING-VALUE";
const STREAM: &[u8] = b"SECRET-STREAM-DATA";

/// A page and, hanging from the catalog, a dictionary `5 2` with a string
/// and a stream `6 2`, both of generation 2.
fn plain_document() -> Vec<u8> {
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R /Extra 5 2 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>".to_vec(),
        ),
        (4, 0, stream_body("", b"0 g")),
        (5, 2, b"<< /Secret (SECRET-STRING-VALUE) /Data 6 2 R >>".to_vec()),
        (6, 2, stream_body("", STREAM)),
    ])
}

fn round_trip(algorithm: EncryptionAlgorithm) -> Vec<u8> {
    let mut plain = DocumentEditor::from_bytes(plain_document()).unwrap();
    let config = EncryptionConfig::new("user-pw", "owner-pw").with_algorithm(algorithm);
    let encrypted = plain
        .save_to_bytes_with_options(SaveOptions::with_encryption(config))
        .unwrap();

    let doc = PdfDocument::from_bytes(encrypted).unwrap();
    assert!(doc.authenticate(b"user-pw").unwrap());
    let mut editor = DocumentEditor::from_document(doc).unwrap();
    editor.set_title("edited");
    editor.save_to_bytes().unwrap()
}

fn assert_object_survived(bytes: Vec<u8>) {
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    assert!(!doc.is_encrypted());
    let dict = doc.load_object(ObjectRef::new(5, 2)).unwrap();
    assert_eq!(
        dict.as_dict().and_then(|d| d.get("Secret")),
        Some(&Object::String(STRING.to_vec())),
        "the string of a generation-2 object decrypts with generation 2"
    );
    let stream = doc.load_object(ObjectRef::new(6, 2)).unwrap();
    assert_eq!(stream.decode_stream_data().unwrap(), STREAM);
}

#[test]
fn test_rewrite_of_encrypted_rc4_source_keeps_generation_two_object() {
    assert_object_survived(round_trip(EncryptionAlgorithm::Rc4_128));
}

#[test]
fn test_rewrite_of_encrypted_aes_source_keeps_generation_two_object() {
    assert_object_survived(round_trip(EncryptionAlgorithm::Aes128));
}
