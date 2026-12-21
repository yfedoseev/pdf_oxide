use super::*;
use hex_literal::hex;

fn provider() -> AwsLcProvider {
    AwsLcProvider::new()
}

#[test]
fn name_and_legacy_policy() {
    let p = provider();
    assert_eq!(p.name(), "aws-lc-rs");
    assert!(!p.is_legacy_allowed());
}

#[test]
fn md5_rejected() {
    let p = provider();
    let result = p.hasher(HashAlgorithm::Md5);
    assert!(matches!(result, Err(Error::AlgorithmNotPermitted { .. })));
}

#[test]
fn rc4_rejected() {
    let p = provider();
    let result = p.symmetric().rc4(b"key", b"data");
    assert!(matches!(result, Err(Error::AlgorithmNotPermitted { .. })));
}

#[test]
fn pss_sha1_rejected() {
    let p = provider();
    let pubkey = RsaPublicKey {
        modulus_be: &[0u8; 256],
        exponent_be: &[0x01, 0x00, 0x01],
    };
    let result = p
        .verifier()
        .verify_rsa_pss(&pubkey, HashAlgorithm::Sha1, b"message", &[0u8; 256]);
    assert!(matches!(result, Err(Error::AlgorithmNotPermitted { .. })));
}

// --- Hash vectors against NIST FIPS 180-4 ---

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

// --- AES round-trip ---

#[test]
fn aes128_cbc_pkcs7_round_trip() {
    let p = provider();
    let key = [0x42u8; 16];
    let iv = [0x13u8; 16];
    let plaintext = b"PDF Standard Security V=4 stream content.";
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
    let iv = [0u8; 16];
    let plaintext = [0xa5u8; 32];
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
fn random_bytes_non_constant() {
    let p = provider();
    let mut a = [0u8; 32];
    let mut b = [0u8; 32];
    p.random_bytes(&mut a).unwrap();
    p.random_bytes(&mut b).unwrap();
    assert_ne!(a, b);
}

#[test]
fn cross_provider_aes_compat() {
    // AES-128 is deterministic given key+IV+plaintext+padding —
    // so the FIPS provider must produce byte-identical ciphertext
    // to the default RustCryptoProvider. This catches API
    // mismatches (wrong padding mode, wrong IV interpretation)
    // immediately.
    use super::super::RustCryptoProvider;

    let key = [0x42u8; 16];
    let iv = [0x13u8; 16];
    let plaintext = b"FIPS-vs-rust-crypto byte-equality check.";

    let aws_lc = AwsLcProvider::new();
    let rust = RustCryptoProvider::new();

    let aws_ct = aws_lc
        .symmetric()
        .aes_cbc_encrypt(AesKeySize::Aes128, &key, &iv, plaintext, Padding::Pkcs7)
        .unwrap();
    let rust_ct = rust
        .symmetric()
        .aes_cbc_encrypt(AesKeySize::Aes128, &key, &iv, plaintext, Padding::Pkcs7)
        .unwrap();

    assert_eq!(aws_ct, rust_ct, "FIPS and rust-crypto AES-CBC must match");
}
