//! A signature's `/Contents` value is parsed as the CMS structure it holds,
//! whether the slot is zero-padded after the structure or the structure is
//! written with BER indefinite lengths.
//!
//! ISO 32000-1:2008 Table 252, `/Contents`: "Space for the Contents value
//! must be allocated before the message digest is computed." The slot is
//! reserved before the signature exists and is necessarily larger than the
//! signature written into it, so every real signature is followed by zero
//! bytes. A parser that insists on consuming the whole slot rejects them
//! all as "trailing data".
//!
//! RFC 5652 encodes `SignedData` in BER, which permits the indefinite
//! length form (length octet `0x80`, content closed by `00 00`) and
//! constructed OCTET STRINGs made of primitive segments. Signing tools emit
//! both routinely; a strict DER decoder rejects them as malformed.
//!
//! The fixtures are the crate's own `openssl cms -sign` blobs; the padded
//! and BER forms are derived from them here, so a test failure points at
//! the parser and not at a producer.

#![cfg(feature = "signatures")]

use pdf_oxide::signatures::{
    extract_signer_certificate_der, verify_signer, verify_signer_detached, SignerVerify,
};

const ATTACHED: &[u8] = include_bytes!("fixtures/signatures/rsa_sha256_round_trip.cms");
const DETACHED: &[u8] = include_bytes!("fixtures/signatures/rsa_sha256_detached.cms");
const DETACHED_CONTENT: &[u8] =
    include_bytes!("fixtures/signatures/rsa_sha256_detached_content.bin");

/// The blob followed by the zero bytes that fill a reserved `/Contents` slot.
fn zero_padded(der: &[u8], pad: usize) -> Vec<u8> {
    let mut v = der.to_vec();
    v.resize(der.len() + pad, 0);
    v
}

/// Read one BER/DER header at `pos`: (tag octet, content length, header end).
fn header(buf: &[u8], pos: usize) -> (u8, usize, usize) {
    let tag = buf[pos];
    assert_ne!(tag & 0x1F, 0x1F, "single-octet tags only in these fixtures");
    let l = buf[pos + 1];
    if l < 0x80 {
        (tag, l as usize, pos + 2)
    } else {
        let n = (l & 0x7F) as usize;
        let mut len = 0usize;
        for &b in &buf[pos + 2..pos + 2 + n] {
            len = (len << 8) | b as usize;
        }
        (tag, len, pos + 2 + n)
    }
}

/// Re-encode a DER blob in BER: every constructed value takes the
/// indefinite length form, and every OCTET STRING longer than `segment`
/// becomes a constructed string of primitive segments (the streaming
/// encoders' form). Primitive values are left as they are.
fn to_indefinite_ber(der: &[u8], segment: usize) -> Vec<u8> {
    fn rewrite(buf: &[u8], out: &mut Vec<u8>, segment: usize) {
        let mut pos = 0;
        while pos < buf.len() {
            let (tag, len, start) = header(buf, pos);
            let end = start + len;
            let content = &buf[start..end];
            if tag & 0x20 != 0 {
                out.extend_from_slice(&[tag, 0x80]);
                rewrite(content, out, segment);
                out.extend_from_slice(&[0x00, 0x00]);
            } else if tag == 0x04 && len > segment {
                out.extend_from_slice(&[0x24, 0x80]);
                for chunk in content.chunks(segment) {
                    out.extend_from_slice(&definite(0x04, chunk));
                }
                out.extend_from_slice(&[0x00, 0x00]);
            } else {
                out.extend_from_slice(&buf[pos..end]);
            }
            pos = end;
        }
    }
    let mut out = Vec::new();
    rewrite(der, &mut out, segment);
    out
}

fn definite(tag: u8, content: &[u8]) -> Vec<u8> {
    let mut v = vec![tag];
    let n = content.len();
    if n < 0x80 {
        v.push(n as u8);
    } else if n < 0x100 {
        v.extend_from_slice(&[0x81, n as u8]);
    } else {
        v.extend_from_slice(&[0x82, (n >> 8) as u8, n as u8]);
    }
    v.extend_from_slice(content);
    v
}

#[test]
fn test_zero_padded_contents_verify_like_the_bare_structure() {
    // The issue's controlled pair: the same DER with and without the pad.
    assert_eq!(verify_signer(ATTACHED).unwrap(), SignerVerify::Valid);
    let padded = zero_padded(ATTACHED, 64);
    assert_eq!(
        verify_signer(&padded).expect("padded /Contents parses"),
        SignerVerify::Valid,
        "the reserved slot's zero tail is not part of the structure"
    );
}

#[test]
fn test_zero_padded_detached_signature_still_binds_its_content() {
    let padded = zero_padded(DETACHED, 4096);
    assert_eq!(
        verify_signer_detached(&padded, DETACHED_CONTENT).expect("padded /Contents parses"),
        SignerVerify::Valid
    );
    let mut tampered = DETACHED_CONTENT.to_vec();
    tampered[0] ^= 1;
    assert_eq!(
        verify_signer_detached(&padded, &tampered).unwrap(),
        SignerVerify::Invalid,
        "padding tolerance does not loosen the content check"
    );
}

#[test]
fn test_signer_certificate_is_read_from_padded_contents() {
    let bare = extract_signer_certificate_der(ATTACHED).unwrap();
    let padded = extract_signer_certificate_der(&zero_padded(ATTACHED, 64))
        .expect("certificate is found behind the padding");
    assert_eq!(bare, padded);
}

#[test]
fn test_indefinite_length_ber_contents_verify() {
    let ber = to_indefinite_ber(DETACHED, usize::MAX);
    assert_ne!(ber, DETACHED, "the fixture really was rewritten");
    assert_eq!(ber[1], 0x80, "outer ContentInfo uses the indefinite form");
    assert_eq!(
        verify_signer_detached(&ber, DETACHED_CONTENT).expect("BER /Contents parses"),
        SignerVerify::Valid
    );
    assert_eq!(
        extract_signer_certificate_der(&ber).unwrap(),
        extract_signer_certificate_der(DETACHED).unwrap()
    );
}

#[test]
fn test_segmented_octet_strings_in_ber_contents_verify() {
    // Streaming encoders write long OCTET STRINGs (the encapsulated
    // content, the signature value) as constructed strings of segments.
    let ber = to_indefinite_ber(ATTACHED, 100);
    assert!(
        ber.windows(2).any(|w| w == [0x24, 0x80]),
        "a constructed OCTET STRING is present"
    );
    assert_eq!(
        verify_signer(&ber).expect("segmented BER /Contents parses"),
        SignerVerify::Valid
    );
}

#[test]
fn test_ber_contents_with_a_zero_padded_slot_verify() {
    // Real files combine both: a BER structure inside a reserved slot.
    let padded = zero_padded(&to_indefinite_ber(DETACHED, 200), 512);
    assert_eq!(
        verify_signer_detached(&padded, DETACHED_CONTENT).expect("parses"),
        SignerVerify::Valid
    );
}

#[test]
fn test_garbage_after_a_truncated_structure_is_still_an_error() {
    // Tolerating the tail must not turn a truncated blob into a success.
    let cut = &ATTACHED[..ATTACHED.len() / 2];
    assert!(verify_signer(cut).is_err());
    assert!(verify_signer(&zero_padded(cut, 64)).is_err());
}
