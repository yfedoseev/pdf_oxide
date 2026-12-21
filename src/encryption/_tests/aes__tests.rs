use super::*;

#[test]
fn aes128_encrypt_decrypt_round_trip() {
    let key = b"PDF-AES-128-key!"; // 16 bytes
    let iv = b"AES-IV-16-bytes!"; // 16 bytes
    let plaintext = b"PDF Standard Security Handler V=4 stream content.";
    let ciphertext = aes128_encrypt(key, iv, plaintext).unwrap();
    let decrypted = aes128_decrypt(key, iv, &ciphertext).unwrap();
    assert_eq!(decrypted, plaintext);
}

#[test]
fn aes128_encrypt_block_aligned() {
    // 16-byte aligned plaintext — PKCS#7 must still pad with a
    // full block of 0x10.
    let key = [0x42u8; 16];
    let iv = [0x13u8; 16];
    let plaintext = [0x0au8; 16];
    let ciphertext = aes128_encrypt(&key, &iv, &plaintext).unwrap();
    assert_eq!(ciphertext.len(), 32, "PKCS#7 must add a full padding block");
    let decrypted = aes128_decrypt(&key, &iv, &ciphertext).unwrap();
    assert_eq!(decrypted, plaintext);
}

#[test]
fn aes256_no_padding_round_trip() {
    let key = [0x07u8; 32];
    let iv = [0u8; 16]; // V=5 key wrap uses zero IV
    let plaintext = [0xa5u8; 32];
    let ciphertext = aes256_encrypt_no_padding(&key, &iv, &plaintext).unwrap();
    let decrypted = aes256_decrypt_no_padding(&key, &iv, &ciphertext).unwrap();
    assert_eq!(decrypted, plaintext);
}

#[test]
fn aes_rejects_short_key() {
    let result = aes128_encrypt(&[0u8; 8], &[0u8; 16], b"data1234data1234");
    assert!(result.is_err());
}
