use super::*;
use cms::cert::x509::attr::Attribute;
use der::oid::ObjectIdentifier;
use der::Decode;
use der::Encode;

const ID_AA_SIG_TS: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113549.1.9.16.2.14");

/// A minimal well-formed DER SEQUENCE standing in for a token
/// (round-trip exercises the wrapping; real tokens are larger but
/// structurally just a SEQUENCE here).
fn fake_token() -> Vec<u8> {
    // SEQUENCE { INTEGER 1, OCTET STRING "ts" }
    vec![0x30, 0x07, 0x02, 0x01, 0x01, 0x04, 0x02, b't', b's']
}

#[test]
fn attribute_round_trips_with_correct_oid() {
    let token = fake_token();
    let attr_der = build_signature_timestamp_attr(&token).unwrap();
    let parsed = Attribute::from_der(&attr_der).expect("valid DER Attribute");
    assert_eq!(parsed.oid, ID_AA_SIG_TS);
    assert_eq!(parsed.values.len(), 1, "one TimeStampToken value");
    // Deterministic DER: re-encode is byte-identical.
    assert_eq!(parsed.to_der().unwrap(), attr_der);
}

#[test]
fn token_bytes_are_embedded_verbatim() {
    let token = fake_token();
    let attr = build_signature_timestamp_attr(&token).unwrap();
    assert!(
        attr.windows(token.len()).any(|w| w == token.as_slice()),
        "the token DER must be embedded unchanged in the attribute"
    );
}

#[test]
fn rejects_non_sequence_token_fail_closed() {
    // An INTEGER, an OCTET STRING, empty — none is a valid token.
    assert!(build_signature_timestamp_attr(&[0x02, 0x01, 0x00]).is_err());
    assert!(build_signature_timestamp_attr(&[0x04, 0x01, 0xAA]).is_err());
    assert!(build_signature_timestamp_attr(&[]).is_err());
}

#[test]
fn rejects_non_self_delimiting_token_fail_closed() {
    // Starts with 0x30 but has trailing garbage after the element:
    // a bare first-byte check would wrongly accept this.
    let mut trailing = fake_token();
    trailing.extend_from_slice(&[0xDE, 0xAD]);
    assert!(
        build_signature_timestamp_attr(&trailing).is_err(),
        "token with trailing bytes must be rejected"
    );
    // Truncated: header claims 7 content bytes, only 3 present.
    assert!(
        build_signature_timestamp_attr(&[0x30, 0x07, 0x02, 0x01, 0x01]).is_err(),
        "truncated token must be rejected"
    );
    // Indefinite-length (BER, not DER) must be rejected.
    assert!(
        build_signature_timestamp_attr(&[0x30, 0x80, 0x00, 0x00]).is_err(),
        "indefinite-length encoding must be rejected"
    );
    // Exactly one element with no trailing bytes still works.
    assert!(build_signature_timestamp_attr(&fake_token()).is_ok());
}
