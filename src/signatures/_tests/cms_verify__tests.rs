use super::*;

#[test]
fn test_a_valid_outcome_without_a_digest_oid_is_an_error_not_a_panic() {
    assert!(digest_oid_of_valid_outcome(None).is_err());
    let sha256 = ObjectIdentifier::new_unwrap("2.16.840.1.101.3.4.2.1");
    assert_eq!(digest_oid_of_valid_outcome(Some(sha256)).unwrap(), sha256);
}

#[test]
fn leading_octet_string_ignores_padding() {
    assert_eq!(leading_octet_string(&[0x04, 0x02, 0xAA, 0xBB, 0, 0]), Some(&[0xAA, 0xBB][..]));
    let long = [&[0x04, 0x81, 0x80][..], &[7u8; 128], &[0; 4]].concat();
    assert_eq!(leading_octet_string(&long).map(<[u8]>::len), Some(128));
    assert_eq!(leading_octet_string(&[0x30, 0x02, 1, 2]), None);
    assert_eq!(leading_octet_string(&[0x04, 0x05, 1]), None, "shorter than declared");
}

#[test]
fn rejects_non_cms_bytes() {
    let err = verify_signer(b"not a CMS blob").unwrap_err();
    assert!(matches!(err, Error::InvalidPdf(_)));
}

#[test]
fn rejects_empty_bytes() {
    let err = verify_signer(&[]).unwrap_err();
    assert!(matches!(err, Error::InvalidPdf(_)));
}

#[test]
fn detached_rejects_non_cms_bytes() {
    let err = verify_signer_detached(b"not a CMS blob", b"content").unwrap_err();
    assert!(matches!(err, Error::InvalidPdf(_)));
}

#[test]
fn ecdsa_p256_invalid_key_returns_unknown() {
    assert_eq!(
        verify_ecdsa_pairing(
            EcCurve::P256,
            HashAlgorithm::Sha256,
            b"not-a-sec1-point",
            b"hello",
            b"not-a-sig"
        ),
        SignerVerify::Unknown,
    );
}

#[test]
fn ecdsa_p256_round_trip() {
    use p256::ecdsa::{signature::Signer, Signature, SigningKey};
    let sk = SigningKey::from_slice(&[1u8; 32]).expect("valid test key");
    let vk = *sk.verifying_key();
    let pub_key_bytes = vk.to_sec1_point(false).as_bytes().to_vec();
    let msg = b"round-trip test";
    let sig: Signature = sk.sign(msg);
    let sig_der = sig.to_der();
    assert_eq!(
        verify_ecdsa_pairing(
            EcCurve::P256,
            HashAlgorithm::Sha256,
            &pub_key_bytes,
            msg,
            sig_der.as_bytes()
        ),
        SignerVerify::Valid,
    );
    assert_eq!(
        verify_ecdsa_pairing(
            EcCurve::P256,
            HashAlgorithm::Sha256,
            &pub_key_bytes,
            b"wrong message",
            sig_der.as_bytes()
        ),
        SignerVerify::Invalid,
    );
}

#[test]
fn ecdsa_p384_invalid_key_returns_unknown() {
    assert_eq!(
        verify_ecdsa_pairing(
            EcCurve::P384,
            HashAlgorithm::Sha384,
            b"not-a-sec1-point",
            b"hello",
            b"not-a-sig"
        ),
        SignerVerify::Unknown,
    );
}

#[test]
fn ecdsa_p384_round_trip() {
    use p384::ecdsa::{signature::Signer, Signature, SigningKey};
    let sk = SigningKey::from_slice(&[2u8; 48]).expect("valid test key");
    let vk = *sk.verifying_key();
    let pub_key_bytes = vk.to_sec1_point(false).as_bytes().to_vec();
    let msg = b"round-trip test";
    let sig: Signature = sk.sign(msg);
    let sig_der = sig.to_der();
    assert_eq!(
        verify_ecdsa_pairing(
            EcCurve::P384,
            HashAlgorithm::Sha384,
            &pub_key_bytes,
            msg,
            sig_der.as_bytes()
        ),
        SignerVerify::Valid,
    );
    assert_eq!(
        verify_ecdsa_pairing(
            EcCurve::P384,
            HashAlgorithm::Sha384,
            &pub_key_bytes,
            b"wrong message",
            sig_der.as_bytes()
        ),
        SignerVerify::Invalid,
    );
}
#[test]
fn ecdsa_p256_with_sha384_and_sha512_round_trip() {
    use p256::ecdsa::{signature::hazmat::PrehashSigner, Signature, SigningKey};
    use sha2::Digest;
    let sk = SigningKey::from_slice(&[3u8; 32]).expect("valid test key");
    let pub_key_bytes = sk.verifying_key().to_sec1_point(false).as_bytes().to_vec();
    let msg = b"mixed pairing";
    for (hash, digest) in [
        (HashAlgorithm::Sha384, sha2::Sha384::digest(msg).to_vec()),
        (HashAlgorithm::Sha512, sha2::Sha512::digest(msg).to_vec()),
    ] {
        let sig: Signature = sk.sign_prehash(&digest).expect("signs the prehash");
        let der = sig.to_der();
        assert_eq!(
            verify_ecdsa_pairing(EcCurve::P256, hash, &pub_key_bytes, msg, der.as_bytes()),
            SignerVerify::Valid,
            "{hash:?}",
        );
        assert_eq!(
            verify_ecdsa_pairing(
                EcCurve::P256,
                hash,
                &pub_key_bytes,
                b"other message",
                der.as_bytes()
            ),
            SignerVerify::Invalid,
            "{hash:?}",
        );
    }
}

#[test]
fn ecdsa_with_an_unsupported_digest_is_unknown_not_a_pass() {
    use p256::ecdsa::{signature::Signer, Signature, SigningKey};
    let sk = SigningKey::from_slice(&[4u8; 32]).expect("valid test key");
    let pub_key_bytes = sk.verifying_key().to_sec1_point(false).as_bytes().to_vec();
    let msg = b"sha-1 is not offered";
    let sig: Signature = sk.sign(msg);
    let der = sig.to_der();
    assert_eq!(
        verify_ecdsa_pairing(
            EcCurve::P256,
            HashAlgorithm::Sha1,
            &pub_key_bytes,
            msg,
            der.as_bytes()
        ),
        SignerVerify::Unknown,
    );
}

// ── RSASSA-PSS parameters ───────────────────────────────────────────

fn tlv(tag: u8, content: &[u8]) -> Vec<u8> {
    let mut out = vec![tag, content.len() as u8];
    out.extend_from_slice(content);
    out
}

const SHA1_OID: &[u8] = &[0x06, 0x05, 0x2B, 0x0E, 0x03, 0x02, 0x1A];
const SHA256_OID: &[u8] = &[
    0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x01,
];
const MGF1_OID: &[u8] = &[
    0x06, 0x09, 0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x01, 0x08,
];

/// `hash` as an AlgorithmIdentifier SEQUENCE (with its NULL parameters).
fn alg(oid: &[u8]) -> Vec<u8> {
    tlv(0x30, &[oid, &[0x05, 0x00]].concat())
}

fn pss_params(hash: &[u8], mgf_hash: &[u8], salt: Option<&[u8]>) -> Vec<u8> {
    let mut body = tlv(0xA0, &alg(hash));
    body.extend(tlv(0xA1, &tlv(0x30, &[MGF1_OID, &alg(mgf_hash)].concat())));
    if let Some(salt) = salt {
        body.extend(tlv(0xA2, &tlv(0x02, salt)));
    }
    body
}

fn parsed(body: &[u8]) -> Option<PssParams> {
    parse_pss_params(&Any::new(der::Tag::Sequence, body).expect("a sequence"))
}

#[test]
fn test_the_standard_pss_parameters_are_read() {
    let p = parsed(&pss_params(SHA256_OID, SHA256_OID, Some(&[0x20]))).expect("parses");
    assert_eq!((p.hash, p.mgf_hash, p.salt_len), (ID_SHA_256, ID_SHA_256, 32));
}

#[test]
fn test_a_different_mask_hash_is_read_as_different() {
    let p = parsed(&pss_params(SHA256_OID, SHA1_OID, Some(&[0x20]))).expect("parses");
    assert_eq!((p.hash, p.mgf_hash), (ID_SHA_256, ID_SHA_1));
}

#[test]
fn test_absent_pss_fields_take_the_rfc_defaults() {
    let p = parsed(&[]).expect("an empty parameter sequence parses");
    assert_eq!((p.hash, p.mgf_hash, p.salt_len), (ID_SHA_1, ID_SHA_1, 20));
    // Only the hash given: the mask hash and the salt keep their defaults.
    let p = parsed(&tlv(0xA0, &alg(SHA256_OID))).expect("parses");
    assert_eq!((p.hash, p.mgf_hash, p.salt_len), (ID_SHA_256, ID_SHA_1, 20));
}

#[test]
fn test_hostile_pss_parameters_are_refused_without_panicking() {
    let good = pss_params(SHA256_OID, SHA256_OID, Some(&[0x20]));
    // Every truncation of a good parameter block parses or is refused; none panics.
    for cut in 0..good.len() {
        let _ = parsed(&good[..cut]);
    }
    // Indefinite length, a length of length past four bytes, a length past the data.
    assert!(parsed(&[0xA0, 0x80, 0x00, 0x00]).is_none());
    assert!(parsed(&[0xA0, 0x85, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]).is_none());
    assert!(parsed(&[0xA0, 0x7F, 0x30]).is_none());
    // A salt that does not fit four bytes; a hash that is not an OID.
    assert!(parsed(&tlv(0xA2, &tlv(0x02, &[1, 2, 3, 4, 5]))).is_none());
    assert!(parsed(&tlv(0xA0, &tlv(0x30, &[0x04, 0x01, 0x00]))).is_none());
    // A mask generator that is not MGF1.
    assert!(parsed(&tlv(0xA1, &tlv(0x30, &[SHA256_OID, &alg(SHA256_OID)].concat()))).is_none());
}

fn checked(body: &[u8], digest: ObjectIdentifier, hash: HashAlgorithm) -> bool {
    let any = Any::new(der::Tag::Sequence, body).expect("a sequence");
    pss_parameters_are_the_checked_ones(Some(&any), digest, hash)
}

#[test]
fn test_only_the_digest_hash_mask_and_digest_length_salt_are_the_checked_pss_parameters() {
    let sha256 = HashAlgorithm::Sha256;
    // Same hash, same mask hash, a 32-byte salt: the checked parameters.
    assert!(checked(&pss_params(SHA256_OID, SHA256_OID, Some(&[0x20])), ID_SHA_256, sha256));
    // A different mask hash, a different salt length, a PSS hash that is not
    // the SignerInfo's digest: not checked.
    assert!(!checked(&pss_params(SHA256_OID, SHA1_OID, Some(&[0x20])), ID_SHA_256, sha256));
    assert!(!checked(&pss_params(SHA256_OID, SHA256_OID, Some(&[0x14])), ID_SHA_256, sha256));
    assert!(!checked(&pss_params(SHA1_OID, SHA1_OID, Some(&[0x14])), ID_SHA_256, sha256));
    // The salt left out means 20 bytes, which is not SHA-256's length.
    assert!(!checked(&pss_params(SHA256_OID, SHA256_OID, None), ID_SHA_256, sha256));
}

#[test]
fn test_absent_or_unparseable_pss_parameters_are_not_the_checked_ones() {
    assert!(!pss_parameters_are_the_checked_ones(None, ID_SHA_256, HashAlgorithm::Sha256));
    assert!(!checked(&[0xA0, 0x80], ID_SHA_256, HashAlgorithm::Sha256));
}
