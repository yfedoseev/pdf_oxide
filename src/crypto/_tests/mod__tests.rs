use super::*;

/// Trait-object compile check: `CryptoProvider` must be usable
/// behind `Box<dyn CryptoProvider>` (so we can store the active
/// provider in a `OnceLock<Arc<dyn CryptoProvider>>` later).
#[test]
fn crypto_provider_is_object_safe() {
    fn _assert_object_safe(_: Box<dyn CryptoProvider>) {}
}

/// Sub-traits must be object-safe too.
#[test]
fn sub_traits_object_safe() {
    fn _hasher(_: Box<dyn Hasher>) {}
    fn _sym(_: &dyn SymmetricCipher) {}
    fn _ver(_: &dyn SignatureVerifier) {}
    fn _signer(_: Box<dyn Signer>) {}
}

#[test]
fn hash_algorithm_output_sizes_match_spec() {
    assert_eq!(HashAlgorithm::Md5.output_size(), 16);
    assert_eq!(HashAlgorithm::Sha1.output_size(), 20);
    assert_eq!(HashAlgorithm::Sha256.output_size(), 32);
    assert_eq!(HashAlgorithm::Sha384.output_size(), 48);
    assert_eq!(HashAlgorithm::Sha512.output_size(), 64);
}

#[test]
fn fips_approved_set_excludes_legacy() {
    // SHA-2 family is approved.
    assert!(HashAlgorithm::Sha256.is_fips_approved());
    assert!(HashAlgorithm::Sha384.is_fips_approved());
    assert!(HashAlgorithm::Sha512.is_fips_approved());
    // MD5 and SHA-1 are not.
    assert!(!HashAlgorithm::Md5.is_fips_approved());
    assert!(!HashAlgorithm::Sha1.is_fips_approved());
}

#[test]
fn aes_key_size_bytes() {
    assert_eq!(AesKeySize::Aes128.key_bytes(), 16);
    assert_eq!(AesKeySize::Aes256.key_bytes(), 32);
}

#[test]
fn error_display_includes_kind_and_name() {
    let err = not_permitted(AlgorithmKind::Hash, "MD5", "FIPS 140-3 forbids MD5");
    let s = err.to_string();
    assert!(s.contains("hash"));
    assert!(s.contains("MD5"));
    assert!(s.contains("FIPS"));
}

#[test]
fn signing_algorithm_names_round_trip() {
    let alg = SigningAlgorithm {
        asym: AsymmetricAlgorithm::Rsa(RsaScheme::Pkcs1v15),
        hash: HashAlgorithm::Sha256,
    };
    assert_eq!(alg.name(), "RSA-PKCS1v15-SHA256");

    let alg = SigningAlgorithm {
        asym: AsymmetricAlgorithm::Ecdsa(EcCurve::P256),
        hash: HashAlgorithm::Sha256,
    };
    assert_eq!(alg.name(), "ECDSA-P256-SHA256");
}
