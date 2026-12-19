//! An AES-256 (R6) encryption dictionary carries `/Perms`, the 16-byte block
//! that lets a reader check `/P` against tampering.
//!
//! The local specification copy is ISO 32000-1:2008, which has no R6. The
//! layout checked here is the published structure of the block (ISO 32000-2,
//! Algorithm 10 / 13): `/P` as 4 little-endian bytes, `FF FF FF FF`, `T` or `F`
//! for `/EncryptMetadata`, the bytes `adb`, then 4 arbitrary bytes, encrypted
//! with AES-256 in ECB mode under the file encryption key. The block is
//! decrypted here with the `aes` crate directly, not with the code under test.

use aes::cipher::{BlockCipherDecrypt, KeyInit};
use aes::Aes256;
use pdf_oxide::editor::{
    DocumentEditor, EncryptionAlgorithm, EncryptionConfig, Permissions, SaveOptions,
};
use pdf_oxide::encryption::EncryptionHandler;
use pdf_oxide::object::Object;
use pdf_oxide::writer::{DocumentBuilder, PageSize};
use pdf_oxide::PdfDocument;

const USER_PASSWORD: &str = "user-password";
const OWNER_PASSWORD: &str = "owner-password";

fn plain_pdf() -> Vec<u8> {
    let mut builder = DocumentBuilder::new();
    {
        let page = builder.page(PageSize::Letter);
        page.at(72.0, 720.0).text("perms canary").done();
    }
    builder.build().expect("build plain pdf")
}

fn restricted() -> Permissions {
    Permissions {
        print: true,
        copy: false,
        ..Permissions::default()
    }
}

fn write_aes256(permissions: Permissions) -> Vec<u8> {
    let mut editor = DocumentEditor::from_bytes(plain_pdf()).expect("open plain pdf");
    let config = EncryptionConfig::new(USER_PASSWORD, OWNER_PASSWORD)
        .with_algorithm(EncryptionAlgorithm::Aes256)
        .with_permissions(permissions);
    editor
        .save_to_bytes_with_options(SaveOptions::with_encryption(config))
        .expect("save encrypted pdf")
}

/// The `/Encrypt` dictionary, the first `/ID` string and the file key that
/// the user password unwraps.
fn encrypt_dict_and_key(bytes: Vec<u8>) -> (std::collections::HashMap<String, Object>, Vec<u8>) {
    let doc = PdfDocument::from_bytes(bytes).expect("parse the file we wrote");
    let trailer = doc.trailer().as_dict().expect("trailer").clone();
    let encrypt = match trailer.get("Encrypt").expect("/Encrypt") {
        Object::Reference(r) => doc.load_object(*r).expect("load /Encrypt"),
        other => other.clone(),
    };
    let id = match trailer.get("ID") {
        Some(Object::Array(a)) => a[0].as_string().expect("id string").to_vec(),
        _ => Vec::new(),
    };
    let mut handler = EncryptionHandler::new(&encrypt, id).expect("handler");
    assert!(handler
        .authenticate(USER_PASSWORD.as_bytes())
        .expect("auth"));
    let key = handler.encryption_key().expect("file key").to_vec();
    (encrypt.as_dict().expect("dict").clone(), key)
}

fn decrypt_perms(key: &[u8], perms: &[u8]) -> [u8; 16] {
    let cipher = Aes256::new_from_slice(key).expect("32-byte key");
    let mut block = aes::Block::try_from(&perms[..16]).expect("one block");
    cipher.decrypt_block(&mut block);
    block.into()
}

#[test]
fn test_aes256_dictionary_carries_a_perms_block_that_decodes_to_p() {
    let permissions = restricted();
    let expected_p = permissions.to_bits();
    let (dict, key) = encrypt_dict_and_key(write_aes256(permissions));

    let perms = match dict.get("Perms") {
        Some(Object::String(s)) => s.clone(),
        other => panic!("/Perms must be a string in an R6 dictionary, got {other:?}"),
    };
    assert_eq!(perms.len(), 16, "/Perms is one AES block");

    let block = decrypt_perms(&key, &perms);
    assert_eq!(block[..4], expected_p.to_le_bytes(), "bytes 0-3 are /P little-endian");
    assert_eq!(block[4..8], [0xFF; 4], "bytes 4-7 are all ones");
    assert_eq!(block[8], b'T', "EncryptMetadata defaults to true");
    assert_eq!(&block[9..12], b"adb", "bytes 9-11 are the marker");
    // The same value /P carries in the dictionary.
    assert_eq!(dict.get("P"), Some(&Object::Integer(expected_p as i64)));
}

#[test]
fn test_aes256_perms_follows_the_permissions_that_were_written() {
    let all = write_aes256(Permissions::all());
    let none = write_aes256(Permissions::default());
    let (d1, k1) = encrypt_dict_and_key(all);
    let (d2, k2) = encrypt_dict_and_key(none);
    let b1 = decrypt_perms(
        &k1,
        d1.get("Perms")
            .and_then(|o| o.as_string())
            .expect("perms 1"),
    );
    let b2 = decrypt_perms(
        &k2,
        d2.get("Perms")
            .and_then(|o| o.as_string())
            .expect("perms 2"),
    );
    assert_ne!(b1[..4], b2[..4], "different permissions give different /P in /Perms");
}

#[test]
fn test_aes256_perms_mismatch_is_reported_when_p_is_changed() {
    // Change /P in the written bytes: the reader must now notice the
    // disagreement between /P and /Perms.
    let bytes = write_aes256(restricted());
    let original = restricted().to_bits();
    let needle = format!("/P {original}");
    let text = String::from_utf8_lossy(&bytes).into_owned();
    assert!(text.contains(&needle), "the writer states /P as a plain integer");
    let changed = text.replacen(&needle, &format!("/P {}", original ^ (1 << 4)), 1);
    // Same length (both are 5+ digit negatives of equal width) keeps offsets valid.
    assert_eq!(changed.len(), text.len());
    let doc = PdfDocument::from_bytes(changed.into_bytes()).expect("parse");
    assert!(doc.authenticate(USER_PASSWORD.as_bytes()).expect("auth"));
    let warned = doc
        .structured_warnings()
        .iter()
        .any(|w| w.message.contains("/Perms"));
    assert!(warned, "a /P that disagrees with /Perms is reported");
}

#[test]
fn test_untampered_aes256_document_opens_without_a_perms_warning() {
    let doc = PdfDocument::from_bytes(write_aes256(restricted())).expect("parse");
    assert!(doc.authenticate(USER_PASSWORD.as_bytes()).expect("auth"));
    assert!(
        !doc.structured_warnings()
            .iter()
            .any(|w| w.message.contains("/Perms")),
        "an intact document must not warn about /Perms"
    );
}

/// Guard: a dictionary written without `/Perms` (as earlier versions did) is
/// still opened by its passwords and gives the same file key; the entry is
/// only a tamper check.
#[test]
fn test_aes256_dictionary_without_perms_still_authenticates() {
    use pdf_oxide::encryption::{Algorithm, EncryptDictBuilder};
    let (mut dict, key) = EncryptDictBuilder::new(Algorithm::Aes256)
        .user_password(USER_PASSWORD.as_bytes())
        .owner_password(OWNER_PASSWORD.as_bytes())
        .permissions(-3904)
        .build_with_key(b"file-id")
        .expect("build");
    dict.perms = None;
    let obj = dict.to_object();
    assert!(obj.as_dict().unwrap().get("Perms").is_none());
    for password in [USER_PASSWORD, OWNER_PASSWORD] {
        let mut handler = EncryptionHandler::new(&obj, b"file-id".to_vec()).expect("handler");
        assert!(handler.authenticate(password.as_bytes()).expect("auth"));
        assert_eq!(handler.encryption_key(), key.as_deref());
    }
}
