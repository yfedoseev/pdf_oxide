//! A caller that walks the object graph can read the streams of an encrypted
//! document: decoded, or decrypted and still in their filters.
//!
//! ISO 32000-1:2008 §7.6.2: a stream is decrypted, with the key of its own
//! object number, before its filters are applied.

use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::writer::{DocumentBuilder, PageSize};
use pdf_oxide::{Error, PdfDocument};

const TEXT: &str = "A line of the page";

/// The algorithms this build can write: one without the older algorithms, as
/// the FIPS build is, has only the last.
const ALGORITHMS: &[EncryptionAlgorithm] = &[
    #[cfg(legacy_crypto)]
    EncryptionAlgorithm::Rc4_40,
    #[cfg(legacy_crypto)]
    EncryptionAlgorithm::Rc4_128,
    #[cfg(legacy_crypto)]
    EncryptionAlgorithm::Aes128,
    EncryptionAlgorithm::Aes256,
];

fn one_page() -> Vec<u8> {
    let mut builder = DocumentBuilder::new();
    builder
        .page(PageSize::Letter)
        .at(72.0, 720.0)
        .text(TEXT)
        .done();
    builder.build().unwrap()
}

/// [`one_page`], encrypted with `user` as the password to open it.
fn encrypted(algorithm: EncryptionAlgorithm, user: &str) -> PdfDocument {
    let config = EncryptionConfig::new(user, "owner").with_algorithm(algorithm);
    let bytes = DocumentEditor::from_bytes(one_page())
        .unwrap()
        .save_to_bytes_with_options(SaveOptions::with_encryption(config))
        .unwrap();
    PdfDocument::from_bytes(bytes).unwrap()
}

/// The page's content stream, found through the page dictionary.
fn content_stream(document: &PdfDocument) -> (Object, ObjectRef) {
    let page = document.get_page(0).unwrap();
    let contents = page.as_dict().unwrap().get("Contents").unwrap();
    let reference = match contents {
        Object::Array(parts) => parts[0].as_reference(),
        one => one.as_reference(),
    }
    .unwrap();
    (document.load_object(reference).unwrap(), reference)
}

#[test]
fn test_a_stream_is_decoded_and_decrypted_with_the_key_of_its_object() {
    let plain = PdfDocument::from_bytes(one_page()).unwrap();
    let (stream, _) = content_stream(&plain);
    let expected = stream.decode_stream_data().unwrap();
    for &algorithm in ALGORITHMS {
        let document = encrypted(algorithm, "");
        let (stream, reference) = content_stream(&document);

        let decoded = document
            .decode_stream_with_encryption(&stream, reference)
            .unwrap();
        assert_eq!(decoded, expected, "{algorithm:?}");
        assert_ne!(stream.decode_stream_data().ok().as_ref(), Some(&decoded), "{algorithm:?}");

        // Decrypted only, the stream's own filters give the same data.
        let stored = document.decrypt_stream_for_copy(stream, reference).unwrap();
        assert_eq!(stored.decode_stream_data().unwrap(), decoded, "{algorithm:?}");
    }
}

#[test]
fn test_a_stream_is_not_read_before_the_password_is_given() {
    let document = encrypted(EncryptionAlgorithm::Aes256, "user");
    let stream = Object::Stream {
        dict: std::collections::HashMap::new(),
        data: vec![0; 32].into(),
    };
    let reference = ObjectRef::new(4, 0);
    let decoded = document.decode_stream_with_encryption(&stream, reference);
    assert!(matches!(decoded, Err(Error::EncryptedPdf)), "{decoded:?}");
    let stored = document.decrypt_stream_for_copy(stream, reference);
    assert!(matches!(stored, Err(Error::EncryptedPdf)), "{stored:?}");

    assert!(document.authenticate(b"user").unwrap());
    let (stream, reference) = content_stream(&document);
    assert!(document
        .decode_stream_with_encryption(&stream, reference)
        .is_ok());
}
