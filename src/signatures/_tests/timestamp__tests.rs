use super::token_builder::{
    signed_token, signed_token_by, tst_info, ImprintHash, OID_CT_TSTINFO, OID_DATA,
};
use super::*;
use hex_literal::hex;

fn token(hash: ImprintHash, econtent_type: &[u8], stamped: &[u8]) -> Vec<u8> {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("test certificate");
    let creds =
        crate::signatures::SigningCredentials::from_pkcs12(&p12, "testpass").expect("credentials");
    signed_token(&creds.certificate, &creds.private_key, econtent_type, &tst_info(hash, stamped))
}

#[test]
fn test_a_signed_tstinfo_token_verifies_and_its_imprint_binds_the_stamped_bytes() {
    let ts =
        Timestamp::from_der(&token(ImprintHash::Sha256, OID_CT_TSTINFO, b"abc")).expect("parses");
    assert!(ts.verify().expect("checkable"));
    assert_eq!(ts.imprint_matches(b"abc"), Some(true));
    assert_eq!(ts.imprint_matches(b"abd"), Some(false));
}

#[test]
fn test_a_sha1_imprint_binds_nothing() {
    let ts =
        Timestamp::from_der(&token(ImprintHash::Sha1, OID_CT_TSTINFO, b"abc")).expect("parses");
    assert_eq!(ts.imprint_matches(b"abc"), None);
    assert_eq!(ts.imprint_matches(b"abd"), None);
}

#[test]
fn test_a_token_whose_content_is_not_typed_as_a_tstinfo_cannot_be_verified() {
    let ts = Timestamp::from_der(&token(ImprintHash::Sha256, OID_DATA, b"abc")).expect("parses");
    assert!(matches!(ts.verify(), Err(Error::InvalidPdf(_))));
}

#[test]
fn test_a_token_whose_tstinfo_was_altered_fails_the_tsa_signature() {
    let mut bytes = token(ImprintHash::Sha256, OID_CT_TSTINFO, b"abc");
    let imprint = {
        use sha2::{Digest, Sha256};
        Sha256::digest(b"abc").to_vec()
    };
    let at = bytes
        .windows(imprint.len())
        .position(|w| w == imprint.as_slice())
        .expect("imprint present");
    bytes[at] ^= 0xFF;
    let ts = Timestamp::from_der(&bytes).expect("still parses");
    assert!(!ts.verify().expect("checkable"));
}

/// Anyone with a signing certificate can sign a TSTInfo; only a time-stamping
/// authority's certificate makes it a time stamp (RFC 3161 §2.3).
#[test]
fn test_a_token_signed_with_an_ordinary_certificate_is_no_time_stamp() {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("test certificate");
    let creds =
        crate::signatures::SigningCredentials::from_pkcs12(&p12, "testpass").expect("credentials");
    let bytes = signed_token_by(
        &creds.certificate,
        &creds.private_key,
        OID_CT_TSTINFO,
        &tst_info(ImprintHash::Sha256, b"abc"),
    );
    let ts = Timestamp::from_der(&bytes).expect("parses");
    let err = ts.verify().unwrap_err();
    assert!(err.to_string().contains("not for time stamping"), "{err}");
}

/// The reference TimeStampResp from the x509-tsp crate's own
/// tests — openssl-generated, 2023-06-07 gen_time.
const TSP_RESPONSE: &[u8] = &hex!(
    "3082028403030201003082027B06092A864886F70D010702A082026C30820268020103310F300D06096086480165030402010500"
);

/// A bare TSTInfo: SHA-256 imprint of "abc", nonce 0x314CFCE4E0651827.
pub(crate) const BARE_TST_INFO: &[u8] = &hex!(
    "3081B302010106042A0304013031300D060960864801650304020105000420BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD020104180F32303233303630373131323632365A300A020101800201F48101640101FF0208314CFCE4E0651827A048A4463044310B30090603550406130255533113301106035504080C0A536F6D652D5374617465310D300B060355040A0C04546573743111300F06035504030C085465737420545341"
);

#[test]
fn timestamp_from_bare_tstinfo() {
    // Extracted from the crate's reference response — this is the
    // TSTInfo SEQUENCE hand-unwrapped from TSP_RESPONSE above. The
    // bytes below were produced by running the x509-tsp
    // `response_test` and calling `.to_der()` on the TstInfo.
    let bare_tstinfo: &[u8] = &hex!(
        "3081B302010106042A0304013031300D060960864801650304020105000420BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD020104180F32303233303630373131323632365A300A020101800201F48101640101FF0208314CFCE4E0651827A048A4463044310B30090603550406130255533113301106035504080C0A536F6D652D5374617465310D300B060355040A0C04546573743111300F06035504030C085465737420545341"
    );
    let ts = Timestamp::from_der(bare_tstinfo).expect("parse bare TSTInfo");
    assert_eq!(ts.time(), 1_686_137_186); // 2023-06-07T11:26:26Z
    assert_eq!(ts.serial(), "04");
    assert_eq!(ts.policy_oid(), "1.2.3.4.1");
    assert_eq!(ts.hash_algorithm(), HashAlgorithm::Sha256);
    assert_eq!(
        ts.message_imprint(),
        hex!("BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD")
    );
    assert_eq!(ts.tsa_name(), "CN=Test TSA,O=Test,ST=Some-State,C=US");
    assert_eq!(ts.token_bytes(), bare_tstinfo);
}

#[test]
fn timestamp_rejects_garbage() {
    let err = Timestamp::from_der(b"not a timestamp").unwrap_err();
    assert!(matches!(err, Error::InvalidPdf(_)), "expected InvalidPdf, got {err:?}");
}

#[test]
fn verify_bare_tstinfo_returns_err() {
    // A Timestamp parsed from bare TSTInfo bytes has no outer CMS
    // SignedData and therefore no TSA signature to verify.
    let bare_tstinfo: &[u8] = &hex!(
        "3081B302010106042A0304013031300D060960864801650304020105000420BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD020104180F32303233303630373131323632365A300A020101800201F48101640101FF0208314CFCE4E0651827A048A4463044310B30090603550406130255533113301106035504080C0A536F6D652D5374617465310D300B060355040A0C04546573743111300F06035504030C085465737420545341"
    );
    let ts = Timestamp::from_der(bare_tstinfo).expect("parse bare TSTInfo");
    let err = ts.verify().unwrap_err();
    assert!(matches!(err, Error::InvalidPdf(_)), "expected InvalidPdf, got {err:?}");
}

#[test]
fn test_imprint_matches_the_hash_of_the_data_it_stamps() {
    // The fixture's imprint is the SHA-256 of "abc".
    let ts = Timestamp::from_der(BARE_TST_INFO).expect("parse bare TSTInfo");
    assert_eq!(ts.imprint_matches(b"abc"), Some(true));
    assert_eq!(ts.imprint_matches(b"abd"), Some(false));
    assert_eq!(ts.imprint_matches(b""), Some(false));
}

#[test]
fn hash_algorithm_variants_match_ffi_enum() {
    // The FFI `pdf_timestamp_get_hash_algorithm` returns an i32
    // that every binding's Timestamp class decodes — pin the
    // numeric contract so we can't silently renumber.
    assert_eq!(HashAlgorithm::Sha1 as i32, 1);
    assert_eq!(HashAlgorithm::Sha256 as i32, 2);
    assert_eq!(HashAlgorithm::Sha384 as i32, 3);
    assert_eq!(HashAlgorithm::Sha512 as i32, 4);
    assert_eq!(HashAlgorithm::Unknown as i32, 0);
}

/// What a time-stamping authority signs is a TSTInfo and not a document made of the same
/// bytes: its token is no signature of one (RFC 5652 §11.1).
#[test]
fn test_a_time_stamp_token_is_no_signature_of_a_document() {
    use crate::signatures::{verify_signer_detached, SignerVerify};
    let content = tst_info(ImprintHash::Sha256, b"abc");
    let as_token = token(ImprintHash::Sha256, OID_CT_TSTINFO, b"abc");
    let as_data = token(ImprintHash::Sha256, OID_DATA, b"abc");
    let verify = crate::signatures::cms_verify::verify_time_stamp;
    assert_eq!(
        [
            verify_signer_detached(&as_data, &content).expect("data"),
            verify_signer_detached(&as_token, &content).expect("token"),
            verify(&as_token, &content).expect("token"),
            verify(&as_data, &content).expect("data"),
        ],
        [
            SignerVerify::Valid,
            SignerVerify::Invalid,
            SignerVerify::Valid,
            SignerVerify::Invalid,
        ]
    );
}

/// A token is read only if the name of its authority has as many attributes as a name has
/// use for.
#[test]
fn test_a_tsa_name_of_very_many_attributes_is_refused() {
    fn tlv(tag: u8, content: &[u8]) -> Vec<u8> {
        let length = u32::try_from(content.len()).expect("short").to_be_bytes();
        [&[tag, 0x84][..], &length, content].concat()
    }
    let with_name_of = |attributes: usize| {
        // SET { SEQUENCE { commonName, PrintableString } }
        let attribute = tlv(0x31, &tlv(0x30, &hex!("0603550403130141")));
        let name = tlv(0xA4, &tlv(0x30, &attribute.repeat(attributes)));
        let info = tst_info(ImprintHash::Sha256, b"abc");
        // Its own header is two bytes: the content is under 128 bytes long.
        assert_eq!(usize::from(info[1]), info.len() - 2);
        let content = [&info[2..], &tlv(0xA0, &name)].concat();
        Timestamp::from_der(&tlv(0x30, &content)).map(|_| ())
    };
    assert!(with_name_of(256).is_ok());
    assert_eq!(
        with_name_of(257).unwrap_err().to_string(),
        "Invalid PDF: the TSA name of a timestamp has more than 256 attributes"
    );
}
