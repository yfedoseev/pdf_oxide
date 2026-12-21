use super::*;
use std::collections::HashMap;

// Note: Full integration tests would require creating encrypted PDFs
// or using real encrypted PDF samples. These are basic unit tests.

#[cfg(legacy_crypto)]
#[test]
fn test_compute_object_key_rc4() {
    let base_key = &[0x01, 0x23, 0x45, 0x67, 0x89];
    let handler = create_test_handler(Algorithm::RC4_40);

    let obj_key = handler
        .compute_object_key(base_key, 1, 0, handler.algorithm)
        .unwrap();

    // Key should be (5 + 5).min(16) = 10 bytes
    assert_eq!(obj_key.len(), 10);
}

#[cfg(legacy_crypto)]
#[test]
fn test_compute_object_key_aes() {
    let base_key = &[0x01; 16];
    let handler = create_test_handler(Algorithm::Aes128);

    let obj_key = handler
        .compute_object_key(base_key, 1, 0, handler.algorithm)
        .unwrap();

    // Key should be (16 + 5).min(16) = 16 bytes
    assert_eq!(obj_key.len(), 16);
}

#[cfg(legacy_crypto)]
#[test]
fn test_decrypt_stream_aes128_with_short_key() {
    // RC4-40 produces a 10-byte key; AES needs 16. Should error, not panic.
    let mut handler = create_test_handler(Algorithm::Aes128);
    handler.encryption_key = Some(vec![0x01; 5]);
    let data = vec![0u8; 32];
    let result = handler.decrypt_stream(&data, 1, 0);
    assert!(result.is_err());
    let err_msg = format!("{}", result.unwrap_err());
    assert!(err_msg.contains("AES-128 object key too short"), "got: {}", err_msg);
}

#[test]
fn test_decrypt_stream_aes256_with_short_key() {
    let mut handler = create_test_handler(Algorithm::Aes256);
    handler.encryption_key = Some(vec![0x01; 16]); // 16 bytes, need 32
    let data = vec![0u8; 32];
    let result = handler.decrypt_stream(&data, 1, 0);
    assert!(result.is_err());
    let err_msg = format!("{}", result.unwrap_err());
    assert!(err_msg.contains("AES-256 file key too short"), "got: {}", err_msg);
}

#[test]
fn test_decrypt_stream_aes256_uses_key_directly() {
    // Verify AES-256 uses the file encryption key directly, not per-object key
    use crate::encryption::aes;

    let mut handler = create_test_handler(Algorithm::Aes256);
    let file_key = vec![0x42u8; 32];
    handler.encryption_key = Some(file_key.clone());

    // Create test data: encrypt with the file key directly
    let iv = [0u8; 16];
    let plaintext = b"Hello, AES-256!!"; // 16 bytes
    let encrypted = aes::aes256_encrypt(&file_key, &iv, plaintext).unwrap();

    // Prepend IV to ciphertext (as PDF spec requires)
    let mut data = iv.to_vec();
    data.extend_from_slice(&encrypted);

    // Decrypt through the handler — should use file key directly
    let result = handler.decrypt_stream(&data, 1, 0).unwrap();
    assert_eq!(&result, plaintext);
}

/// §7.6.5 Table 20: strings and streams name their own crypt filters.
/// A document with RC4 strings (/StrF → V2) and AES streams (/StmF →
/// AESV2) had its strings decrypted with AES, the streams' method.
#[cfg(legacy_crypto)]
#[test]
fn test_strings_use_their_own_crypt_filter() {
    let mut handler = create_test_handler(Algorithm::Aes128);
    handler.dict.stream_crypt_method = Some("AESV2".to_string());
    handler.dict.string_crypt_method = Some("V2".to_string());
    handler.string_algorithm = handler.dict.string_algorithm().unwrap();
    let key = handler.encryption_key.clone().unwrap();
    let rc4_key = handler
        .compute_object_key(&key, 7, 0, Algorithm::Rc4_128)
        .unwrap();
    let ciphertext = super::super::rc4::rc4_crypt(&rc4_key, b"Plain string").unwrap();
    assert_eq!(handler.decrypt_string(&ciphertext, 7, 0).unwrap(), b"Plain string");
}

/// §7.6.5 Table 20: embedded file streams are decrypted with the crypt
/// filter `/EFF` names. A document that encrypts only its attachments
/// (`/StmF /Identity /EFF /StdCF`) had them returned as ciphertext,
/// since every stream went through `/StmF`'s Identity filter.
#[cfg(legacy_crypto)]
#[test]
fn test_embedded_files_use_the_eff_crypt_filter() {
    let mut encrypt = HashMap::new();
    encrypt.insert("Filter".to_string(), Object::Name("Standard".to_string()));
    encrypt.insert("V".to_string(), Object::Integer(4));
    encrypt.insert("R".to_string(), Object::Integer(4));
    encrypt.insert("Length".to_string(), Object::Integer(128));
    encrypt.insert("P".to_string(), Object::Integer(-1028));
    encrypt.insert("O".to_string(), Object::String(vec![0; 32]));
    encrypt.insert("U".to_string(), Object::String(vec![0; 32]));
    let mut std_cf = HashMap::new();
    std_cf.insert("CFM".to_string(), Object::Name("V2".to_string()));
    std_cf.insert("AuthEvent".to_string(), Object::Name("EFOpen".to_string()));
    let mut cf = HashMap::new();
    cf.insert("StdCF".to_string(), Object::Dictionary(std_cf));
    encrypt.insert("CF".to_string(), Object::Dictionary(cf));
    encrypt.insert("StmF".to_string(), Object::Name("Identity".to_string()));
    encrypt.insert("StrF".to_string(), Object::Name("Identity".to_string()));
    encrypt.insert("EFF".to_string(), Object::Name("StdCF".to_string()));

    let mut handler =
        EncryptionHandler::new(&Object::Dictionary(encrypt.clone()), b"id".to_vec()).unwrap();
    assert!(handler.content_is_plain());
    // Without a key, the attachment is refused rather than returned as
    // ciphertext.
    assert!(handler.decrypt_embedded_file(b"secret", 9, 0).is_err());

    handler.encryption_key = Some(vec![0x01; 16]);
    let key = handler.encryption_key.clone().unwrap();
    let rc4_key = handler
        .compute_object_key(&key, 9, 0, Algorithm::Rc4_128)
        .unwrap();
    let ciphertext = super::super::rc4::rc4_crypt(&rc4_key, b"attachment").unwrap();
    assert_eq!(handler.decrypt_embedded_file(&ciphertext, 9, 0).unwrap(), b"attachment");
    // **The control.** Other streams stay under /StmF's Identity filter.
    assert_eq!(handler.decrypt_stream(&ciphertext, 9, 0).unwrap(), ciphertext);

    // Table 20: an absent /EFF is the filter /StmF names.
    encrypt.remove("EFF");
    let dict = EncryptDict::from_object(&Object::Dictionary(encrypt.clone())).unwrap();
    assert!(dict.embedded_files_identity);
    encrypt.insert("StmF".to_string(), Object::Name("StdCF".to_string()));
    let dict = EncryptDict::from_object(&Object::Dictionary(encrypt)).unwrap();
    assert!(!dict.embedded_files_identity);
    assert_eq!(dict.embedded_file_crypt_method.as_deref(), Some("V2"));
}

/// A crypt filter with recipients of its own decrypts with the key its
/// envelope gave, used as is; one whose envelope this recipient could
/// not open is an error, never the document key.
#[test]
fn test_a_filter_with_its_own_recipients_uses_its_own_key() {
    let mut handler = create_test_handler(Algorithm::Aes128);
    handler
        .dict
        .crypt_filter_methods
        .insert("PageCF".to_string(), "AESV2".to_string());
    let key = vec![0x42; 16];
    let iv = [9u8; 16];
    let mut data = iv.to_vec();
    data.extend(super::super::aes::aes128_encrypt(&key, &iv, b"Hello").unwrap());
    handler.filter_keys.insert("PageCF".to_string(), Some(key));
    assert_eq!(handler.decrypt_with_crypt_filter("PageCF", &data).unwrap(), b"Hello");

    handler.filter_keys.insert("PageCF".to_string(), None);
    assert!(handler.decrypt_with_crypt_filter("PageCF", &data).is_err());
}

fn create_test_handler(algorithm: Algorithm) -> EncryptionHandler {
    EncryptionHandler {
        dict: EncryptDict {
            filter: "Standard".to_string(),
            sub_filter: None,
            version: match algorithm {
                Algorithm::RC4_40 => 1,
                Algorithm::Rc4_128 => 2,
                Algorithm::Aes128 => 4,
                Algorithm::Aes256 => 5,
                Algorithm::None => 0,
            },
            length: Some(match algorithm {
                Algorithm::RC4_40 => 40,
                Algorithm::Rc4_128 => 128,
                Algorithm::Aes128 => 128,
                Algorithm::Aes256 => 256,
                Algorithm::None => 0,
            }),
            revision: match algorithm {
                Algorithm::RC4_40 => 2,
                Algorithm::Rc4_128 => 3,
                Algorithm::Aes128 => 4,
                Algorithm::Aes256 => 5,
                Algorithm::None => 0,
            },
            owner_password: vec![0; 32],
            user_password: vec![0; 32],
            permissions: -1,
            encrypt_metadata: true,
            owner_encryption: None,
            user_encryption: None,
            perms: None,
            stream_crypt_method: None,
            string_crypt_method: None,
            streams_identity: false,
            strings_identity: false,
            embedded_file_crypt_method: None,
            embedded_files_identity: false,
            crypt_filter_methods: HashMap::new(),
        },
        encryption_key: Some(vec![0x01; 16]),
        file_id: b"test_id".to_vec(),
        algorithm,
        string_algorithm: algorithm,
        embedded_file_algorithm: algorithm,
        filter_keys: HashMap::new(),
    }
}

/// An authenticated AES-256 handler holding `key`, for tests outside
/// this module that need strings decrypted (or refused) without building
/// an encrypted file. AES-256 derives no per-object key, so no MD5 is
/// needed and the handler works in every feature set.
pub(crate) fn aes256_handler_for_tests(key: [u8; 32]) -> EncryptionHandler {
    let mut handler = create_test_handler(Algorithm::Aes256);
    handler.encryption_key = Some(key.to_vec());
    handler
}
