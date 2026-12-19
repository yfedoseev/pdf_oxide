//! Two properties of the encryption dictionary the editor writes.
//!
//! * `/EncryptMetadata` (ISO 32000-1 Table 20): when false, the document's
//!   metadata stream is written unencrypted so indexers can read it.
//! * `/R` (Table 20): 2 only when no "revision 3 or greater" permission
//!   (Table 22 bits 9-12) is cleared; 3 when any of them is cleared.

// The FIPS build writes no revision below 5, so the tests using these helpers are not built there.
#![cfg_attr(feature = "fips", allow(dead_code, unused_imports))]

mod common;

use common::{obj, write_xref};
#[cfg(legacy_crypto)]
use pdf_oxide::editor::Permissions;
use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::object::Object;
use pdf_oxide::PdfDocument;

const XMP_MARKER: &str = "xmp-marker-4c1e9";

/// A one-page PDF whose catalog names an XMP metadata stream.
fn pdf_with_xmp() -> Vec<u8> {
    let xmp = format!(
        "<?xpacket begin='' id='W5M0MpCehiHzreSzNTczkc9d'?><x:xmpmeta xmlns:x='adobe:ns:meta/'>\
         <rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'>\
         <rdf:Description xmlns:dc='http://purl.org/dc/elements/1.1/'>\
         <dc:title>{XMP_MARKER}</dc:title></rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end='w'?>"
    );
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 6];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R /Metadata 5 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>",
    );
    off[4] = buf.len();
    buf.extend_from_slice(b"4 0 obj\n<< /Length 0 >>\nstream\n\nendstream\nendobj\n");
    off[5] = buf.len();
    buf.extend_from_slice(
        format!(
            "5 0 obj\n<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n{xmp}\nendstream\nendobj\n",
            xmp.len()
        )
        .as_bytes(),
    );
    write_xref(&mut buf, &off);
    buf
}

fn save(config: EncryptionConfig) -> Vec<u8> {
    let mut editor = DocumentEditor::from_bytes(pdf_with_xmp()).expect("open");
    editor
        .save_to_bytes_with_options(SaveOptions::with_encryption(config))
        .expect("save encrypted")
}

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|w| w == needle.as_bytes())
}

fn encrypt_dict(bytes: &[u8]) -> std::collections::HashMap<String, Object> {
    let doc = PdfDocument::from_bytes(bytes.to_vec()).expect("parse");
    let enc = doc
        .trailer()
        .as_dict()
        .unwrap()
        .get("Encrypt")
        .expect("/Encrypt")
        .clone();
    match enc {
        Object::Reference(r) => doc.load_object(r).expect("load").as_dict().unwrap().clone(),
        Object::Dictionary(d) => d,
        other => panic!("unexpected /Encrypt {other:?}"),
    }
}

#[cfg(not(feature = "fips"))]
#[test]
fn test_clear_metadata_stays_readable_when_the_config_says_so() {
    let config = EncryptionConfig::new("user-pw", "owner-pw")
        .with_algorithm(EncryptionAlgorithm::Aes128)
        .with_encrypt_metadata(false);
    let bytes = save(config);
    let dict = encrypt_dict(&bytes);
    assert_eq!(dict.get("EncryptMetadata"), Some(&Object::Boolean(false)));
    assert!(contains(&bytes, XMP_MARKER), "the XMP stream is written in the clear");
    let doc = PdfDocument::from_bytes(bytes).expect("parse");
    assert!(
        doc.authenticate(b"user-pw").expect("auth"),
        "still opens with the user password"
    );
}

/// Guard: by default the metadata is encrypted like everything else.
#[cfg(not(feature = "fips"))]
#[test]
fn test_metadata_is_encrypted_by_default() {
    let bytes = save(
        EncryptionConfig::new("user-pw", "owner-pw").with_algorithm(EncryptionAlgorithm::Aes128),
    );
    let dict = encrypt_dict(&bytes);
    assert!(
        !dict.contains_key("EncryptMetadata")
            || dict.get("EncryptMetadata") == Some(&Object::Boolean(true))
    );
    assert!(!contains(&bytes, XMP_MARKER), "the XMP stream is encrypted");
}

#[test]
fn test_clear_metadata_with_a_cipher_that_cannot_honour_it_is_refused() {
    let config = EncryptionConfig::new("u", "o")
        .with_algorithm(EncryptionAlgorithm::Rc4_128)
        .with_encrypt_metadata(false);
    let mut editor = DocumentEditor::from_bytes(pdf_with_xmp()).expect("open");
    assert!(editor
        .save_to_bytes_with_options(SaveOptions::with_encryption(config))
        .is_err());
}

#[cfg(legacy_crypto)]
#[test]
fn test_rc4_40_with_a_revision_3_permission_cleared_is_written_as_revision_3() {
    let mut permissions = Permissions::all();
    permissions.print_high_quality = false;
    let bytes = save(
        EncryptionConfig::new("u", "o")
            .with_algorithm(EncryptionAlgorithm::Rc4_40)
            .with_permissions(permissions),
    );
    let dict = encrypt_dict(&bytes);
    assert_eq!(dict.get("R"), Some(&Object::Integer(3)));
    let doc = PdfDocument::from_bytes(bytes).expect("parse");
    assert!(doc.authenticate(b"u").expect("auth"), "the file opens with its user password");
}

/// Guard: with every permission granted, RC4-40 stays revision 2 and still
/// opens (the form older readers expect).
#[cfg(legacy_crypto)]
#[test]
fn test_rc4_40_with_all_permissions_stays_revision_2() {
    let bytes = save(
        EncryptionConfig::new("u", "o")
            .with_algorithm(EncryptionAlgorithm::Rc4_40)
            .with_permissions(Permissions::all()),
    );
    let dict = encrypt_dict(&bytes);
    assert_eq!(dict.get("R"), Some(&Object::Integer(2)));
    let doc = PdfDocument::from_bytes(bytes).expect("parse");
    assert!(doc.authenticate(b"u").expect("auth"));
}

/// Guard: bits that exist in revision 2 (print, modify, copy, annotate) do not
/// force revision 3.
#[cfg(legacy_crypto)]
#[test]
fn test_rc4_40_with_only_revision_2_permissions_cleared_stays_revision_2() {
    let mut permissions = Permissions::all();
    permissions.copy = false;
    permissions.modify = false;
    let bytes = save(
        EncryptionConfig::new("u", "o")
            .with_algorithm(EncryptionAlgorithm::Rc4_40)
            .with_permissions(permissions),
    );
    assert_eq!(encrypt_dict(&bytes).get("R"), Some(&Object::Integer(2)));
}
