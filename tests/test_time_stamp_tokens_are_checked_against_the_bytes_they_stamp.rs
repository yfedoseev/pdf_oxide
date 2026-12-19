//! A document time-stamp (`/SubFilter /ETSI.RFC3161`) says something about a
//! file only when its token is a signed TSTInfo whose message imprint is the
//! hash of the bytes the `/ByteRange` names. The tokens here come from a
//! throwaway TSA that signs with the test certificate; a verdict of `Intact`
//! means the token is internally consistent, not that the TSA is trusted
//! (no trust store is consulted).
#![cfg(feature = "signatures")]

#[path = "common/time_stamp_token.rs"]
mod time_stamp_token;

use pdf_oxide::document::PdfDocument;
use pdf_oxide::error::Result;
use pdf_oxide::signatures::{
    enumerate_signatures, sign_pdf_bytes_pades, verify_detached, DetachedVerdict, PadesLevel,
    RevocationMaterial, SignOptions, SignatureSubFilter, SigningCredentials, Timestamp,
};
use time_stamp_token::{signed_token, tst_info, ImprintHash, OID_CT_TSTINFO, OID_DATA};

fn credentials() -> SigningCredentials {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("the test certificate");
    SigningCredentials::from_pkcs12(&p12, "testpass").expect("credentials")
}

fn unsigned() -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td (Stamped revision) Tj ET";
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

/// How the throwaway TSA misbehaves, if it does.
#[derive(Clone, Copy)]
enum Tsa {
    Honest,
    /// Stamps different bytes than it was given.
    StampsOtherBytes,
    /// A SHA-1 message imprint.
    Sha1Imprint,
    /// The signed content is not typed as a TSTInfo.
    ContentIsNotTstInfo,
}

fn token_for(tsa: Tsa, input: &[u8]) -> Vec<u8> {
    let creds = credentials();
    let (hash, stamped, econtent_type): (_, Vec<u8>, &[u8]) = match tsa {
        Tsa::Honest => (ImprintHash::Sha256, input.to_vec(), OID_CT_TSTINFO),
        Tsa::StampsOtherBytes => {
            let mut other = input.to_vec();
            other.push(b'!');
            (ImprintHash::Sha256, other, OID_CT_TSTINFO)
        },
        Tsa::Sha1Imprint => (ImprintHash::Sha1, input.to_vec(), OID_CT_TSTINFO),
        Tsa::ContentIsNotTstInfo => (ImprintHash::Sha256, input.to_vec(), OID_DATA),
    };
    signed_token(&creds.certificate, &creds.private_key, econtent_type, &tst_info(hash, &stamped))
}

/// A signed file with a document time-stamp over everything, from `tsa`.
/// The signature's own time-stamp attribute (the first token requested)
/// always comes from an honest TSA, so only the document time-stamp varies.
fn document_stamped_by(tsa: Tsa) -> Vec<u8> {
    let calls = std::cell::Cell::new(0);
    let timestamper = |input: &[u8]| -> Result<Vec<u8>> {
        calls.set(calls.get() + 1);
        let which = if calls.get() == 1 { Tsa::Honest } else { tsa };
        Ok(token_for(which, input))
    };
    let opts = SignOptions {
        sub_filter: SignatureSubFilter::CadesDetached,
        ..Default::default()
    };
    sign_pdf_bytes_pades(
        &unsigned(),
        &credentials(),
        opts,
        PadesLevel::BLta,
        Some(&timestamper),
        &RevocationMaterial::default(),
    )
    .expect("signing")
}

fn document_time_stamp_verdict(pdf: &[u8]) -> DetachedVerdict {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("opens");
    let stamps: Vec<_> = enumerate_signatures(&doc)
        .expect("signatures")
        .into_iter()
        .filter(|s| s.sub_filter == Some(SignatureSubFilter::Rfc3161))
        .collect();
    assert_eq!(stamps.len(), 1, "one document time-stamp");
    verify_detached(pdf, &stamps[0]).expect("verdict")
}

#[test]
fn test_a_time_stamp_of_the_bytes_it_covers_holds() {
    let pdf = document_stamped_by(Tsa::Honest);
    assert_eq!(document_time_stamp_verdict(&pdf), DetachedVerdict::Intact);
}

#[test]
fn test_a_time_stamp_of_other_bytes_is_invalid() {
    let pdf = document_stamped_by(Tsa::StampsOtherBytes);
    assert_eq!(document_time_stamp_verdict(&pdf), DetachedVerdict::Invalid);
}

#[test]
fn test_a_time_stamp_with_a_sha1_imprint_is_unknown_not_valid() {
    let pdf = document_stamped_by(Tsa::Sha1Imprint);
    assert_eq!(document_time_stamp_verdict(&pdf), DetachedVerdict::Unknown);
}

#[test]
fn test_a_time_stamp_whose_content_is_not_a_tstinfo_is_not_valid() {
    // The signature over the content holds, but a signature over something
    // typed as id-data is not a time-stamp.
    let pdf = document_stamped_by(Tsa::ContentIsNotTstInfo);
    assert_eq!(document_time_stamp_verdict(&pdf), DetachedVerdict::Unknown);
}

#[test]
fn test_a_time_stamp_token_verifies_by_its_own_signature() {
    let token = token_for(Tsa::Honest, b"abc");
    let stamp = Timestamp::from_der(&token).expect("parses");
    assert!(stamp.verify().expect("checkable"));
}

#[test]
fn test_a_time_stamp_token_with_a_tampered_tstinfo_fails_its_signature() {
    let mut token = token_for(Tsa::Honest, b"abc");
    // Flip a byte of the imprint inside the encapsulated TSTInfo: still a
    // parseable TSTInfo, but not the one the TSA signed.
    let imprint = {
        use sha2::{Digest, Sha256};
        Sha256::digest(b"abc").to_vec()
    };
    let at = token
        .windows(imprint.len())
        .position(|w| w == imprint.as_slice())
        .expect("imprint present");
    token[at] ^= 0xFF;
    let stamp = Timestamp::from_der(&token).expect("still parses");
    assert!(!stamp.verify().expect("checkable"));
}

#[test]
fn test_a_token_whose_content_is_not_typed_as_a_tstinfo_is_refused() {
    let token = token_for(Tsa::ContentIsNotTstInfo, b"abc");
    // The content is a TSTInfo structurally, so it parses; verification
    // refuses it because it is not typed as one.
    let stamp = Timestamp::from_der(&token).expect("parses");
    assert!(stamp.verify().is_err());
}
