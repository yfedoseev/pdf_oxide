use super::*;

/// A document timestamp proves the bytes its imprint hashes: a token for
/// other bytes is invalid, and a token this reader cannot check (a bare
/// TSTInfo has no TSA signature) is unknown, never valid.
#[cfg(feature = "signatures")]
#[test]
fn test_a_document_timestamp_must_stamp_the_bytes_it_is_checked_against() {
    use super::super::cms_verify::SignerVerify;
    // The fixture's imprint is the SHA-256 of "abc".
    let token = super::super::timestamp::tests::BARE_TST_INFO;
    assert_eq!(verify_document_timestamp(token, b"abd").unwrap(), SignerVerify::Invalid);
    assert_eq!(verify_document_timestamp(token, b"abc").unwrap(), SignerVerify::Unknown);
    assert_eq!(
        verify_document_timestamp(b"not a token", b"abc").unwrap(),
        SignerVerify::Invalid
    );
}

/// Certificate chains are not validated: no trust roots can be loaded,
/// as the module documentation says.
#[cfg(feature = "signatures")]
#[test]
#[allow(deprecated)]
fn test_no_trust_roots_are_loaded_so_chains_are_not_validated() {
    assert!(matches!(
        SignatureVerifier::new().load_system_roots(),
        Err(Error::Unsupported(_))
    ));
}

/// §12.8.1: the bytes a /ByteRange leaves out are the /Contents hex
/// string and nothing else.
#[test]
fn test_gap_must_be_exactly_the_contents_string() {
    let data = b"0123<ABCD>5678";
    assert!(gap_is_the_contents_string(data, &[0, 4, 10, 4]));
    assert!(!gap_is_the_contents_string(data, &[0, 3, 10, 4]), "one byte more");
    assert!(!gap_is_the_contents_string(data, &[0, 4, 11, 3]), "one byte more");
    assert!(!gap_is_the_contents_string(b"0123<AB) >5678", &[0, 4, 10, 4]), "not hex");
    assert!(!gap_is_the_contents_string(data, &[0, 4, 99, 4]), "past the end");
    assert!(!gap_is_the_contents_string(data, &[0, -1, 10, 4]));
}
use std::collections::HashMap;

fn make_sig_dict() -> Object {
    let mut dict = HashMap::new();
    dict.insert("Type".to_string(), Object::Name("Sig".to_string()));
    dict.insert("Filter".to_string(), Object::Name("Adobe.PPKLite".to_string()));
    dict.insert("SubFilter".to_string(), Object::Name("adbe.pkcs7.detached".to_string()));
    dict.insert("Name".to_string(), Object::String(b"Test Signer".to_vec()));
    dict.insert("Reason".to_string(), Object::String(b"Testing".to_vec()));
    dict.insert("Location".to_string(), Object::String(b"Test City".to_vec()));
    dict.insert("M".to_string(), Object::String(b"D:20240101120000Z".to_vec()));
    dict.insert(
        "ByteRange".to_string(),
        Object::Array(vec![
            Object::Integer(0),
            Object::Integer(100),
            Object::Integer(200),
            Object::Integer(50),
        ]),
    );
    Object::Dictionary(dict)
}

#[test]
fn test_extract_signature_info() {
    let verifier = SignatureVerifier::new();
    let sig_dict = make_sig_dict();

    let info = verifier.extract_signature_info(&sig_dict).unwrap();

    assert_eq!(info.signer_name, Some("Test Signer".to_string()));
    assert_eq!(info.reason, Some("Testing".to_string()));
    assert_eq!(info.location, Some("Test City".to_string()));
    assert_eq!(info.sub_filter, Some(SignatureSubFilter::Pkcs7Detached));
    assert_eq!(info.byte_range, vec![0, 100, 200, 50]);

    // This assertion used to read `assert!(info.covers_whole_document)`,
    // and it was pinning the defect: `[0 100 200 50]` covers bytes
    // 0..100 and 200..250, and the flag was true only because the array has
    // four elements. `extract_signature_info` takes no file length, so it
    // now fails closed.
    assert!(
        !info.covers_whole_document,
        "the length-less entry point cannot decide coverage and must not \
             claim it"
    );

    // Given the length, the same range is decided rather than assumed: it
    // covers a 250-byte file exactly, and nothing longer.
    let sized = verifier
        .extract_signature_info_with_file_size(&sig_dict, 250)
        .unwrap();
    assert!(sized.covers_whole_document, "0..100 + 200..250 spans 250 bytes");
    let longer = verifier
        .extract_signature_info_with_file_size(&sig_dict, 981)
        .unwrap();
    assert!(!longer.covers_whole_document, "the same range leaves bytes 250..981 unsigned");
}

#[test]
fn test_quick_check_valid() {
    let verifier = SignatureVerifier::new();
    let sig_dict = make_sig_dict();

    let result = verifier.quick_check(&sig_dict).unwrap();
    assert!(result);
}

#[test]
fn test_quick_check_missing_byte_range() {
    let verifier = SignatureVerifier::new();
    let mut dict = HashMap::new();
    dict.insert("Type".to_string(), Object::Name("Sig".to_string()));
    dict.insert("SubFilter".to_string(), Object::Name("adbe.pkcs7.detached".to_string()));
    let sig_dict = Object::Dictionary(dict);

    let result = verifier.quick_check(&sig_dict).unwrap();
    assert!(!result);
}

/// A one-page file, signed with the test certificate.
fn signed_page() -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td (Signed) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("test fixture must exist");
    let credentials =
        super::super::SigningCredentials::from_pkcs12(&p12, "testpass").expect("credentials");
    super::super::sign_pdf_bytes(&pdf, &credentials, super::super::SignOptions::default())
        .expect("signing")
}

fn first_signature(pdf: &[u8]) -> SignatureInfo {
    let doc = crate::PdfDocument::from_bytes(pdf.to_vec()).expect("the file opens");
    super::super::enumerate_signatures(&doc)
        .expect("signatures")
        .remove(0)
}

/// §12.8.1: a signature vouches for the revision its /ByteRange covers.
/// The file as signed is intact; bytes after that revision make it
/// modified; a changed signed byte makes it invalid.
#[test]
fn test_the_detached_verdict_tells_intact_modified_and_invalid_apart() {
    let signed = signed_page();
    let info = first_signature(&signed);
    assert_eq!(verify_detached(&signed, &info).unwrap(), DetachedVerdict::Intact);

    let mut appended = signed.clone();
    appended.extend_from_slice(b"% a later revision\n");
    assert_eq!(verify_detached(&appended, &info).unwrap(), DetachedVerdict::Modified);

    let mut altered = signed.clone();
    let at = altered
        .windows(6)
        .position(|w| w == b"Signed")
        .expect("page text");
    altered[at] = b'X';
    assert_eq!(verify_detached(&altered, &info).unwrap(), DetachedVerdict::Invalid);
}

/// The bytes a /ByteRange leaves out must be the /Contents string: a
/// range that starts after the first byte of the file is refused.
#[test]
fn test_the_detached_verdict_refuses_a_range_that_skips_the_file_start() {
    let signed = signed_page();
    let mut info = first_signature(&signed);
    let br = info.byte_range.clone();
    info.byte_range = vec![1, br[1] - 1, br[2], br[3]];
    assert_eq!(verify_detached(&signed, &info).unwrap(), DetachedVerdict::Invalid);
}

/// The gap must be this signature's own `/Contents`, not some other hex
/// string of the same length.
#[test]
fn test_the_gap_must_hold_the_signatures_own_contents() {
    let data = b"0123<ABCD00>5678";
    assert!(gap_holds_these_contents(data, &[0, 4, 12, 4], &[0xAB, 0xCD]));
    assert!(gap_holds_these_contents(data, &[0, 4, 12, 4], &[0xAB, 0xCD, 0, 0]));
    assert!(!gap_holds_these_contents(data, &[0, 4, 12, 4], &[0xAB, 0xCE]));
    assert!(gap_holds_these_contents(b"<ABC>", &[0, 0, 5, 0], &[0xAB, 0xC0]), "odd digit");
}

/// §12.8.1: the full verifier, like the detached verdict, refuses a file
/// whose `/ByteRange` gap holds some other hex string than the
/// `/Contents` it is asked to verify.
#[test]
fn test_verify_refuses_a_gap_that_is_not_the_signatures_own_contents() {
    let signed = signed_page();
    let info = first_signature(&signed);
    let contents = info.contents().expect("/Contents").to_vec();
    let br = info.byte_range().to_vec();
    let mut d = std::collections::HashMap::new();
    d.insert("Type".to_string(), Object::Name("Sig".to_string()));
    d.insert("Filter".to_string(), Object::Name("Adobe.PPKLite".to_string()));
    d.insert("SubFilter".to_string(), Object::Name("adbe.pkcs7.detached".to_string()));
    d.insert(
        "ByteRange".to_string(),
        Object::Array(br.iter().map(|i| Object::Integer(*i)).collect()),
    );
    d.insert("Contents".to_string(), Object::String(contents.clone()));
    let dict = Object::Dictionary(d);
    // Trust the test certificate, so the verdict is the signature's.
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("test fixture must exist");
    let credentials =
        super::super::SigningCredentials::from_pkcs12(&p12, "testpass").expect("credentials");
    let mut verifier = SignatureVerifier::new();
    verifier.add_trusted_root(credentials.certificate.clone());
    let intact = verifier.verify(&signed, &dict, &contents).unwrap();
    assert_ne!(intact.status, VerificationStatus::Invalid, "{intact:?}");

    let mut altered = signed.clone();
    let (start, end) = (br[1] as usize + 1, br[2] as usize - 1);
    altered[start..end].fill(b'0');
    let r = verifier.verify(&altered, &dict, &contents).unwrap();
    assert_eq!(r.status, VerificationStatus::Invalid, "{r:?}");
}

#[test]
fn test_trusted_roots() {
    let mut verifier = SignatureVerifier::new();
    let test_cert = vec![1, 2, 3, 4];

    assert!(!verifier.is_certificate_trusted(&test_cert));

    verifier.add_trusted_root(test_cert.clone());
    assert!(verifier.is_certificate_trusted(&test_cert));
}

/// White space between the digits of a hex string is ignored (§7.3.4.3); the
/// same bytes outside the delimiters are bytes nothing signed.
#[test]
fn test_white_space_inside_the_contents_string_is_part_of_it() {
    let data = b"0123<AB\n C D>5678";
    assert!(gap_is_the_contents_string(data, &[0, 4, 13, 4]));
    assert!(gap_holds_these_contents(data, &[0, 4, 13, 4], &[0xAB, 0xCD]));
    assert!(!gap_holds_these_contents(data, &[0, 4, 13, 4], &[0xAB, 0xCE]));
    assert!(!gap_is_the_contents_string(b"0123<ABCD> 5678", &[0, 4, 11, 4]));
    assert!(!gap_is_the_contents_string(b"0123 <ABCD>5678", &[0, 4, 11, 4]));
}
