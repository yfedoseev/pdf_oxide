use super::*;

fn provider() -> RustCryptoProvider {
    RustCryptoProvider::new()
}

#[test]
fn name_and_legacy_policy() {
    let p = provider();
    assert_eq!(p.name(), "rust-crypto");
    #[cfg(legacy_crypto)]
    assert!(p.is_legacy_allowed());
    #[cfg(not(legacy_crypto))]
    assert!(!p.is_legacy_allowed());
}

// --- Hash vectors (RFCs / NIST FIPS 180-4) ---

use hex_literal::hex;

#[cfg(legacy_crypto)]
#[test]
fn md5_empty() {
    let p = provider();
    let mut h = p.hasher(HashAlgorithm::Md5).unwrap();
    h.update(b"");
    assert_eq!(h.finalize(), hex!("d41d8cd98f00b204e9800998ecf8427e"));
}

#[cfg(legacy_crypto)]
#[test]
fn md5_abc() {
    let p = provider();
    let mut h = p.hasher(HashAlgorithm::Md5).unwrap();
    h.update(b"abc");
    assert_eq!(h.finalize(), hex!("900150983cd24fb0d6963f7d28e17f72"));
}

#[test]
fn sha256_abc() {
    let p = provider();
    let mut h = p.hasher(HashAlgorithm::Sha256).unwrap();
    h.update(b"abc");
    assert_eq!(
        h.finalize(),
        hex!("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    );
}

#[test]
fn sha384_abc() {
    let p = provider();
    let mut h = p.hasher(HashAlgorithm::Sha384).unwrap();
    h.update(b"abc");
    assert_eq!(
        h.finalize(),
        hex!(
            "cb00753f45a35e8bb5a03d699ac65007"
            "272c32ab0eded1631a8b605a43ff5bed"
            "8086072ba1e7cc2358baeca134c825a7"
        )
    );
}

#[test]
fn sha512_abc() {
    let p = provider();
    let mut h = p.hasher(HashAlgorithm::Sha512).unwrap();
    h.update(b"abc");
    assert_eq!(
        h.finalize(),
        hex!(
            "ddaf35a193617abacc417349ae204131"
            "12e6fa4e89a97ea20a9eeee64b55d39a"
            "2192992a274fc1a836ba3c23a3feebbd"
            "454d4423643ce80e2a9ac94fa54ca49f"
        )
    );
}

#[cfg(feature = "signatures")]
#[test]
fn sha1_abc() {
    let p = provider();
    let mut h = p.hasher(HashAlgorithm::Sha1).unwrap();
    h.update(b"abc");
    assert_eq!(h.finalize(), hex!("a9993e364706816aba3e25717850c26c9cd0d89d"));
}

// --- AES round-trip (NIST CAVP would need fixed inputs — round-trip
// is sufficient to prove the provider plumbs both directions correctly;
// byte-equal tests against the existing aes::aes128_encrypt come in
// Phase 3 once that module routes through the trait).

#[test]
fn aes128_cbc_pkcs7_round_trip() {
    let p = provider();
    let key = [0x42u8; 16];
    let iv = [0x13u8; 16];
    let plaintext = b"PDF Standard Security Handler V=4 stream content.";
    let ct = p
        .symmetric()
        .aes_cbc_encrypt(AesKeySize::Aes128, &key, &iv, plaintext, Padding::Pkcs7)
        .unwrap();
    let pt = p
        .symmetric()
        .aes_cbc_decrypt(AesKeySize::Aes128, &key, &iv, &ct, Padding::Pkcs7)
        .unwrap();
    assert_eq!(pt, plaintext);
}

#[test]
fn aes256_cbc_no_pad_round_trip() {
    let p = provider();
    let key = [0x07u8; 32];
    let iv = [0u8; 16]; // matches V=5 key-wrap zero IV
    let plaintext = [0xa5u8; 32]; // exactly 2 blocks (UE/OE shape)
    let ct = p
        .symmetric()
        .aes_cbc_encrypt(AesKeySize::Aes256, &key, &iv, &plaintext, Padding::None)
        .unwrap();
    let pt = p
        .symmetric()
        .aes_cbc_decrypt(AesKeySize::Aes256, &key, &iv, &ct, Padding::None)
        .unwrap();
    assert_eq!(pt, plaintext);
}

#[test]
fn aes_cbc_no_pad_rejects_unaligned_input() {
    let p = provider();
    let key = [0u8; 16];
    let iv = [0u8; 16];
    let result = p.symmetric().aes_cbc_encrypt(
        AesKeySize::Aes128,
        &key,
        &iv,
        b"15 bytes only..",
        Padding::None,
    );
    assert!(matches!(result, Err(Error::InvalidInput(_))));
}

#[test]
fn aes_rejects_wrong_key_length() {
    let p = provider();
    let result = p.symmetric().aes_cbc_encrypt(
        AesKeySize::Aes128,
        &[0u8; 8], // too short
        &[0u8; 16],
        b"data1234data1234",
        Padding::None,
    );
    assert!(matches!(result, Err(Error::InvalidInput(_))));
}

// --- RC4 round-trip (PDF R≤4 path).

#[cfg(legacy_crypto)]
#[test]
fn rc4_round_trip() {
    let p = provider();
    let key = b"PDF-encrypt-key";
    let plaintext = b"Sensitive PDF content stream.";
    let ct = p.symmetric().rc4(key, plaintext).unwrap();
    let pt = p.symmetric().rc4(key, &ct).unwrap();
    assert_eq!(pt, plaintext);
}

// --- Random bytes — non-zero output, non-determinism.

#[test]
fn random_bytes_are_non_constant() {
    let p = provider();
    let mut a = [0u8; 32];
    let mut b = [0u8; 32];
    p.random_bytes(&mut a).unwrap();
    p.random_bytes(&mut b).unwrap();
    assert_ne!(a, b, "random_bytes must not return constant data");
}
