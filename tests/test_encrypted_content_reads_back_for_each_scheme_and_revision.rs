//! Every scheme and revision the editor writes must give back the content it
//! encrypted, not just authenticate.
//!
//! The encryption dictionary and the stream encryptor are built by two
//! pieces of code that must agree on the file key; a pair that disagrees
//! writes a file that authenticates (the verifier only needs `/U`) and then
//! decrypts every string and stream to noise. Each case below reopens the
//! saved bytes with a password and reads the page text, the permissions and,
//! where the dictionary says so, the clear metadata.
//!
//! ISO 32000-1:2008 Table 20 (`/R`, `/EncryptMetadata`, `/Perms`), Table 22
//! (`/P` bits), Algorithms 2 to 5.

mod common;

use common::{obj, write_xref};
use pdf_oxide::editor::{
    DocumentEditor, EncryptionAlgorithm, EncryptionConfig, Permissions, SaveOptions,
};
use pdf_oxide::object::Object;
use pdf_oxide::PdfDocument;

const CANARY: &str = "ReadsBackCanary";
const XMP_MARKER: &str = "xmp-marker-4c1e9";

/// A one-page PDF with `CANARY` as page text, a Helvetica font, a string
/// in the information dictionary and an XMP stream.
fn plain() -> Vec<u8> {
    let xmp = format!(
        "<?xpacket begin='' id='W5M0MpCehiHzreSzNTczkc9d'?><x:xmpmeta xmlns:x='adobe:ns:meta/'>\
         <rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'>\
         <rdf:Description xmlns:dc='http://purl.org/dc/elements/1.1/'>\
         <dc:title>{XMP_MARKER}</dc:title></rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end='w'?>"
    );
    let content = format!("BT /F1 12 Tf 72 700 Td ({CANARY}) Tj ET");
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 7];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R /Metadata 5 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 6 0 R >> >> >>",
    );
    off[4] = buf.len();
    buf.extend_from_slice(
        format!(
            "4 0 obj\n<< /Length {} >>\nstream\n{content}\nendstream\nendobj\n",
            content.len()
        )
        .as_bytes(),
    );
    off[5] = buf.len();
    buf.extend_from_slice(
        format!(
            "5 0 obj\n<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n{xmp}\nendstream\nendobj\n",
            xmp.len()
        )
        .as_bytes(),
    );
    obj(&mut buf, &mut off, 6, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    write_xref(&mut buf, &off);
    buf
}

fn save(config: EncryptionConfig) -> Vec<u8> {
    let mut editor = DocumentEditor::from_bytes(plain()).expect("open");
    editor
        .save_to_bytes_with_options(SaveOptions::with_encryption(config))
        .expect("save encrypted")
}

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|w| w == needle.as_bytes())
}

fn encrypt_dict(doc: &PdfDocument) -> std::collections::HashMap<String, Object> {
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

/// Reopen `bytes` with `password`: it must authenticate and give the page text.
fn reopen(bytes: &[u8], password: &str) -> PdfDocument {
    let doc = PdfDocument::from_bytes(bytes.to_vec()).expect("parse");
    assert!(doc.is_encrypted());
    assert!(doc.authenticate(password.as_bytes()).expect("authenticate"), "{password}");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains(CANARY), "the page text reads back, got {text:?}");
    doc
}

#[cfg(legacy_crypto)]
#[test]
fn test_rc4_40_revision_2_content_reads_back_with_its_permissions() {
    let mut permissions = Permissions::all();
    permissions.copy = false;
    permissions.modify = false;
    let bytes = save(
        EncryptionConfig::new("user", "owner")
            .with_algorithm(EncryptionAlgorithm::Rc4_40)
            .with_permissions(permissions),
    );
    assert!(!contains(&bytes, CANARY), "the page text is not in the clear");
    let doc = reopen(&bytes, "user");
    let dict = encrypt_dict(&doc);
    assert_eq!(dict.get("R"), Some(&Object::Integer(2)));
    assert_eq!(dict.get("V"), Some(&Object::Integer(1)));
    let p = doc.permissions().expect("permissions");
    assert!(!p.copy && !p.modify && p.print_low_res && p.annotate, "{p:?}");
}

#[cfg(legacy_crypto)]
#[test]
fn test_rc4_40_revision_3_content_reads_back_with_its_permissions() {
    let mut permissions = Permissions::all();
    permissions.print_high_quality = false;
    permissions.assemble = false;
    let bytes = save(
        EncryptionConfig::new("user", "owner")
            .with_algorithm(EncryptionAlgorithm::Rc4_40)
            .with_permissions(permissions),
    );
    assert!(!contains(&bytes, CANARY), "the page text is not in the clear");
    let doc = reopen(&bytes, "user");
    assert_eq!(encrypt_dict(&doc).get("R"), Some(&Object::Integer(3)));
    let p = doc.permissions().expect("permissions");
    assert!(!p.print_high_res && !p.assemble && p.copy && p.fill_forms, "{p:?}");
    // The owner password opens it too, to the same text.
    reopen(&bytes, "owner");
}

// Revision 4 needs MD5 and RC4-family primitives, which the FIPS build refuses.
#[cfg(not(feature = "fips"))]
#[test]
fn test_aes_128_with_clear_metadata_encrypts_the_content_and_not_the_metadata() {
    let bytes = save(
        EncryptionConfig::new("user", "owner")
            .with_algorithm(EncryptionAlgorithm::Aes128)
            .with_encrypt_metadata(false),
    );
    assert!(contains(&bytes, XMP_MARKER), "the metadata stream stays readable");
    assert!(!contains(&bytes, CANARY), "the page text is not in the clear");
    let doc = reopen(&bytes, "user");
    assert_eq!(encrypt_dict(&doc).get("EncryptMetadata"), Some(&Object::Boolean(false)));
}

// Revision 4 needs MD5 and RC4-family primitives, which the FIPS build refuses.
#[cfg(not(feature = "fips"))]
#[test]
fn test_aes_128_with_encrypted_metadata_hides_the_metadata() {
    let bytes =
        save(EncryptionConfig::new("user", "owner").with_algorithm(EncryptionAlgorithm::Aes128));
    assert!(!contains(&bytes, XMP_MARKER), "the metadata stream is encrypted by default");
    reopen(&bytes, "user");
}

#[test]
fn test_aes_256_revision_6_content_reads_back_under_either_password() {
    let mut permissions = Permissions::all();
    permissions.copy = false;
    let bytes = save(
        EncryptionConfig::new("user", "owner")
            .with_algorithm(EncryptionAlgorithm::Aes256)
            .with_permissions(permissions),
    );
    assert!(!contains(&bytes, CANARY), "the page text is not in the clear");
    let doc = reopen(&bytes, "user");
    let dict = encrypt_dict(&doc);
    assert_eq!(dict.get("R"), Some(&Object::Integer(6)));
    // ISO 32000-2 Table 21: /Perms is 16 bytes, /UE and /OE 32.
    let len = |key: &str| match dict.get(key) {
        Some(Object::String(s)) => s.len(),
        other => panic!("/{key} is {other:?}"),
    };
    assert_eq!((len("Perms"), len("UE"), len("OE")), (16, 32, 32));
    assert!(!doc.permissions().expect("permissions").copy);
    reopen(&bytes, "owner");
}

#[cfg(feature = "fips")]
#[test]
fn test_the_fips_build_refuses_to_write_revision_4() {
    let mut editor = DocumentEditor::from_bytes(plain()).expect("open");
    let config = EncryptionConfig::new("user", "owner").with_algorithm(EncryptionAlgorithm::Aes128);
    assert!(editor
        .save_to_bytes_with_options(SaveOptions::with_encryption(config))
        .is_err());
}
