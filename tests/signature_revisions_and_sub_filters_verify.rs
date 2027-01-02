//! Signatures verify over the revision they signed, and each SubFilter is
//! read the way ISO 32000-1 defines it.
//!
//! ISO 32000-1:2008:
//! - §12.8.1: each signature is followed by an incremental save, so an
//!   earlier signature's `/ByteRange` covers only the revision it signed.
//!   Requiring every range to reach the end of the file made the first
//!   signature of a twice-signed document invalid.
//! - §12.8.3.3.1: for `adbe.pkcs7.sha1` the SignedData encapsulates the
//!   SHA-1 digest of the signed bytes; the signer wrote a detached signature
//!   under that name, and the verifier read it as one.
//! - Table 252: for `adbe.x509.rsa_sha1`, `/Contents` is a PKCS#1 signature
//!   and `/Cert` holds the certificate; it was parsed as CMS and reported
//!   invalid.
#![cfg(feature = "signatures")]

use cms::content_info::ContentInfo;
use cms::signed_data::SignedData;
use der::{Decode, Encode};
use pdf_oxide::object::Object;
use pdf_oxide::signatures::{
    sign_pdf_bytes, ByteRangeCalculator, SignOptions, SignatureSubFilter, SignatureVerifier,
    SigningCredentials, VerificationStatus,
};
use sha1::{Digest, Sha1};
use std::collections::HashMap;

fn credentials() -> SigningCredentials {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("the test certificate");
    SigningCredentials::from_pkcs12(&p12, "testpass").expect("credentials")
}

/// A verifier that trusts the test certificate, so a verdict reflects the
/// signature rather than the certificate's (self-signed) trust.
fn verifier() -> SignatureVerifier {
    let mut v = SignatureVerifier::new();
    v.add_trusted_root(credentials().certificate.clone());
    v
}

fn unsigned() -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td (Signed revision) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn sign(pdf: &[u8], sub_filter: SignatureSubFilter) -> Vec<u8> {
    let opts = SignOptions {
        sub_filter,
        ..Default::default()
    };
    sign_pdf_bytes(pdf, &credentials(), opts).expect("signing")
}

fn unhex(hex: &[u8]) -> Vec<u8> {
    hex.chunks(2)
        .map(|p| u8::from_str_radix(std::str::from_utf8(p).unwrap(), 16).unwrap())
        .collect()
}

/// The signature dictionary that `sign` appended after `from`: its
/// `/ByteRange`, `/SubFilter`, `/Contents` (padding included) and, when
/// present, `/Cert`.
fn appended_signature(signed: &[u8], from: usize) -> (Object, Vec<u8>) {
    let tail = &signed[from..];
    let find = |key: &[u8]| tail.windows(key.len()).position(|w| w == key);
    let br = find(b"/ByteRange [").expect("/ByteRange") + 12;
    let end = br + tail[br..].iter().position(|&b| b == b']').unwrap();
    let range: Vec<Object> = std::str::from_utf8(&tail[br..end])
        .unwrap()
        .split_whitespace()
        .map(|s| Object::Integer(s.parse().unwrap()))
        .collect();
    let ct = find(b"/Contents <").expect("/Contents") + 11;
    let close = ct + tail[ct..].iter().position(|&b| b == b'>').unwrap();
    let contents = unhex(&tail[ct..close]);
    let sf = find(b"/SubFilter /").expect("/SubFilter") + 12;
    let sf_end = sf
        + tail[sf..]
            .iter()
            .position(|b| b" /\n\r>".contains(b))
            .unwrap();
    let mut d = HashMap::new();
    d.insert("Type".to_string(), Object::Name("Sig".to_string()));
    d.insert("Filter".to_string(), Object::Name("Adobe.PPKLite".to_string()));
    d.insert(
        "SubFilter".to_string(),
        Object::Name(String::from_utf8(tail[sf..sf_end].to_vec()).unwrap()),
    );
    d.insert("ByteRange".to_string(), Object::Array(range));
    d.insert("Contents".to_string(), Object::String(contents.clone()));
    if let Some(cert) = find(b"/Cert <") {
        let c = cert + 7;
        let c_end = c + tail[c..].iter().position(|&b| b == b'>').unwrap();
        d.insert("Cert".to_string(), Object::String(unhex(&tail[c..c_end])));
    }
    (Object::Dictionary(d), contents)
}

#[test]
fn test_both_signatures_of_a_twice_signed_document_verify() {
    let pdf = unsigned();
    let once = sign(&pdf, SignatureSubFilter::Pkcs7Detached);
    let twice = sign(&once, SignatureSubFilter::Pkcs7Detached);
    let verifier = verifier();

    let (first, first_contents) = appended_signature(&twice, pdf.len());
    let r1 = verifier.verify(&twice, &first, &first_contents).unwrap();
    assert!(r1.status.is_ok(), "the first signature covers its own revision: {r1:?}");
    // Valid for what it signed, not for the file as it now stands.
    assert_eq!(r1.status, VerificationStatus::ValidWithWarnings, "{r1:?}");
    assert!(r1.document_modified, "{r1:?}");
    assert!(
        !r1.signature_info.covers_whole_document,
        "the first signature does not cover the later revision: {r1:?}"
    );

    let (second, second_contents) = appended_signature(&twice, once.len());
    let r2 = verifier.verify(&twice, &second, &second_contents).unwrap();
    assert!(r2.status.is_ok(), "{r2:?}");
    assert!(r2.signature_info.covers_whole_document, "{r2:?}");
}

#[test]
fn test_first_signature_is_invalid_once_its_revision_is_altered() {
    // The control: changing a byte inside the first revision invalidates it.
    let pdf = unsigned();
    let once = sign(&pdf, SignatureSubFilter::Pkcs7Detached);
    let mut twice = sign(&once, SignatureSubFilter::Pkcs7Detached);
    let at = twice
        .windows(15)
        .position(|w| w == b"Signed revision")
        .unwrap();
    twice[at] = b's';
    let (first, contents) = appended_signature(&twice, pdf.len());
    let r = verifier().verify(&twice, &first, &contents).unwrap();
    assert!(!r.status.is_ok(), "{r:?}");
}

#[test]
fn test_pkcs7_sha1_encapsulates_the_sha1_of_the_signed_bytes() {
    let pdf = unsigned();
    let signed = sign(&pdf, SignatureSubFilter::Pkcs7Sha1);
    let (dict, contents) = appended_signature(&signed, pdf.len());
    let range: Vec<i64> = match dict.as_dict().unwrap().get("ByteRange") {
        Some(Object::Array(a)) => a.iter().map(|o| o.as_integer().unwrap()).collect(),
        _ => unreachable!(),
    };
    let signed_bytes = ByteRangeCalculator::extract_signed_bytes(
        &signed,
        &[range[0], range[1], range[2], range[3]],
    )
    .unwrap();
    // Trailing zero padding of /Contents is not part of the DER.
    let info = ContentInfo::from_der(&contents[..der_length(&contents)]).expect("CMS ContentInfo");
    let sd: SignedData = info.content.decode_as().expect("SignedData");
    let econtent = sd
        .encap_content_info
        .econtent
        .expect("adbe.pkcs7.sha1 encapsulates its content");
    let digest = econtent.to_der().unwrap();
    let digest = &digest[digest.len() - 20..];
    assert_eq!(digest, Sha1::digest(&signed_bytes).as_slice());

    let r = verifier().verify(&signed, &dict, &contents).unwrap();
    assert!(r.status.is_ok(), "{r:?}");
}

#[test]
fn test_x509_rsa_sha1_is_verified_against_its_certificate() {
    let pdf = unsigned();
    let signed = sign(&pdf, SignatureSubFilter::X509RsaSha1);
    let (dict, contents) = appended_signature(&signed, pdf.len());
    let r = verifier().verify(&signed, &dict, &contents).unwrap();
    assert!(r.status.is_ok(), "adbe.x509.rsa_sha1 verifies against /Cert: {r:?}");
}

/// The length of the DER element at the start of `bytes`.
fn der_length(bytes: &[u8]) -> usize {
    let n = bytes[1];
    if n < 0x80 {
        2 + n as usize
    } else {
        let k = (n & 0x7F) as usize;
        let len = bytes[2..2 + k]
            .iter()
            .fold(0usize, |a, &b| (a << 8) | b as usize);
        2 + k + len
    }
}

/// §12.8.1: the range leaves out the /Contents string and nothing else; a
/// range that skips more leaves signed-looking content unsigned.
#[test]
fn test_a_range_that_leaves_out_more_than_contents_is_invalid() {
    let pdf = unsigned();
    let signed = sign(&pdf, SignatureSubFilter::Pkcs7Detached);
    let (dict, contents) = appended_signature(&signed, pdf.len());
    let mut d = dict.as_dict().unwrap().clone();
    let Some(Object::Array(range)) = d.get("ByteRange").cloned() else {
        unreachable!()
    };
    let n: Vec<i64> = range.iter().map(|o| o.as_integer().unwrap()).collect();
    // Leave out ten more bytes before /Contents.
    d.insert(
        "ByteRange".to_string(),
        Object::Array(
            [n[0], n[1] - 10, n[2], n[3]]
                .into_iter()
                .map(Object::Integer)
                .collect(),
        ),
    );
    let r = verifier()
        .verify(&signed, &Object::Dictionary(d), &contents)
        .unwrap();
    assert_eq!(r.status, VerificationStatus::Invalid, "{r:?}");
}

/// §12.8.1: the range leaves out exactly the signature's own `/Contents`.
/// A file whose gap holds another hex string of the same length is not the
/// file this signature signed.
#[test]
fn test_gap_that_is_not_the_signatures_own_contents_is_invalid() {
    let pdf = unsigned();
    let signed = sign(&pdf, SignatureSubFilter::Pkcs7Detached);
    let (dict, contents) = appended_signature(&signed, pdf.len());
    let intact = verifier().verify(&signed, &dict, &contents).unwrap();
    assert_ne!(intact.status, VerificationStatus::Invalid, "{intact:?}");

    let Some(Object::Array(range)) = dict.as_dict().unwrap().get("ByteRange").cloned() else {
        unreachable!()
    };
    let n: Vec<usize> = range
        .iter()
        .map(|o| o.as_integer().unwrap() as usize)
        .collect();
    let mut altered = signed.clone();
    altered[n[1] + 1..n[2] - 1].fill(b'0');
    let r = verifier().verify(&altered, &dict, &contents).unwrap();
    assert_eq!(r.status, VerificationStatus::Invalid, "{r:?}");
}

/// A signature over other bytes than the file has says that the file was modified; one that
/// does not verify for another reason does not.
#[test]
fn test_altered_signed_bytes_are_a_modification() {
    let pdf = unsigned();
    for sub_filter in [
        SignatureSubFilter::Pkcs7Detached,
        SignatureSubFilter::Pkcs7Sha1,
    ] {
        let signed = sign(&pdf, sub_filter);
        let (signature, contents) = appended_signature(&signed, pdf.len());
        let result = |file: &[u8], contents: &[u8]| {
            let result = verifier().verify(file, &signature, contents).unwrap();
            (result.status, result.document_modified)
        };
        assert!(!result(&signed, &contents).1, "{sub_filter:?}");
        let mut altered = signed.clone();
        let at = signed.windows(6).position(|w| w == b"Signed").unwrap();
        altered[at] = b's';
        let invalid = VerificationStatus::Invalid;
        assert_eq!(result(&altered, &contents), (invalid, true), "{sub_filter:?}");
        // The signature value is the last of the signer's entries: with another last byte
        // the document is the one that was signed, and the signature is wrong.
        let end = contents.iter().rposition(|&byte| byte != 0).unwrap();
        let mut forged = signed.clone();
        let key = b"/Contents <";
        let at = signed.windows(key.len()).rposition(|w| w == key).unwrap() + key.len();
        let digit = &mut forged[at + 2 * end + 1];
        *digit = if *digit == b'1' { b'2' } else { b'1' };
        let (_, contents) = appended_signature(&forged, pdf.len());
        assert_eq!(result(&forged, &contents), (invalid, false), "{sub_filter:?}");
    }
}
