use super::*;

#[cfg(legacy_crypto)]
#[test]
fn test_object_key_derivation_rc4() {
    let key = vec![0x01, 0x02, 0x03, 0x04, 0x05]; // 40-bit key
    let handler = EncryptionWriteHandler::from_key(key, Algorithm::RC4_40, true);

    let obj_key1 = handler.derive_object_key(1, 0).unwrap();
    let obj_key2 = handler.derive_object_key(2, 0).unwrap();
    let obj_key3 = handler.derive_object_key(1, 1).unwrap();

    // Different objects should have different keys
    assert_ne!(obj_key1, obj_key2);
    assert_ne!(obj_key1, obj_key3);

    // Key should be derived to correct length (n+5, max 16)
    assert_eq!(obj_key1.len(), 10); // 5 + 5 = 10
}

#[cfg(legacy_crypto)]
#[test]
fn test_object_key_derivation_aes128() {
    let key = vec![0u8; 16]; // 128-bit key
    let handler = EncryptionWriteHandler::from_key(key, Algorithm::Aes128, true);

    let obj_key1 = handler.derive_object_key(1, 0).unwrap();
    let obj_key2 = handler.derive_object_key(2, 0).unwrap();

    // Different objects should have different keys
    assert_ne!(obj_key1, obj_key2);

    // Key should be 16 bytes (min(16+5, 16))
    assert_eq!(obj_key1.len(), 16);
}

#[test]
fn test_object_key_derivation_aes256() {
    let key = vec![0u8; 32]; // 256-bit key
    let handler = EncryptionWriteHandler::from_key(key.clone(), Algorithm::Aes256, true);

    let obj_key = handler.derive_object_key(1, 0).unwrap();

    // For AES-256 (R>=5), the key should be unchanged
    assert_eq!(obj_key, key);
}

#[cfg(legacy_crypto)]
#[test]
fn test_rc4_encryption_roundtrip() {
    let key = vec![0x01, 0x02, 0x03, 0x04, 0x05];
    let handler = EncryptionWriteHandler::from_key(key, Algorithm::RC4_40, true);

    let plaintext = b"Hello, encrypted world!";
    let ciphertext = handler.encrypt_string(plaintext, 1, 0).unwrap();

    // RC4 is symmetric - encrypt again to decrypt
    let obj_key = handler.derive_object_key(1, 0).unwrap();
    let decrypted = rc4::rc4_crypt(&obj_key, &ciphertext).unwrap();

    assert_eq!(&decrypted, plaintext);
}

#[cfg(legacy_crypto)]
#[test]
fn test_aes_encryption() {
    let key = vec![0u8; 16];
    let handler = EncryptionWriteHandler::from_key(key, Algorithm::Aes128, true);

    let plaintext = b"Hello, AES encrypted world!";
    let ciphertext = handler.encrypt_stream(plaintext, 1, 0).unwrap();

    // Ciphertext should have IV prepended (16 bytes) + encrypted data
    assert!(ciphertext.len() >= 16);

    // First 16 bytes are the IV
    let iv = &ciphertext[..16];
    let encrypted = &ciphertext[16..];

    // Decrypt to verify
    let obj_key = handler.derive_object_key(1, 0).unwrap();
    let decrypted = aes::aes128_decrypt(&obj_key, iv, encrypted).unwrap();

    assert_eq!(&decrypted, plaintext);
}
