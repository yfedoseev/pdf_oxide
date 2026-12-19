//! The verdict on every signature of a file, taken together.
//!
//! ISO 32000-1:2008 §12.8.1 gives each signature the bytes its `/ByteRange`
//! names; a file signed more than once has an earlier signature that covers
//! only a revision behind the file (§7.5.6). A document-level check combines
//! the per-signature verdicts: one failure fails the file, a file with no
//! signature is not a verified one, and the latest signature says whether the
//! file was changed after it.

#![cfg(feature = "signatures")]

mod common;

use common::one_page;
use pdf_oxide::signatures::{
    enumerate_signatures, sign_pdf_bytes, verify_all_signatures, DocumentSignatureVerdict,
    SignOptions, SigningCredentials,
};
use pdf_oxide::PdfDocument;

fn credentials() -> SigningCredentials {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    SigningCredentials::from_pkcs12(&p12, "testpass").expect("p12")
}

fn sign(pdf: &[u8]) -> Vec<u8> {
    sign_pdf_bytes(pdf, &credentials(), SignOptions::default()).expect("sign")
}

fn verdict(pdf: &[u8]) -> DocumentSignatureVerdict {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("open");
    verify_all_signatures(&doc).expect("verify")
}

#[test]
fn test_a_file_without_a_signature_is_not_a_verified_file() {
    let pdf = one_page("BT /F1 12 Tf 72 700 Td (Hi) Tj ET");
    assert_eq!(verdict(&pdf), DocumentSignatureVerdict::NoSignatures);
}

#[test]
fn test_a_file_signed_once_and_untouched_is_intact() {
    let signed = sign(&one_page("BT /F1 12 Tf 72 700 Td (Hi) Tj ET"));
    assert_eq!(verdict(&signed), DocumentSignatureVerdict::Intact);
}

#[test]
fn test_a_changed_byte_in_the_signed_range_is_invalid() {
    let mut signed = sign(&one_page("BT /F1 12 Tf 72 700 Td (Hi) Tj ET"));
    let at = signed
        .windows(4)
        .position(|w| w == b"(Hi)")
        .expect("the page text");
    signed[at + 2] = b'j';
    assert_eq!(verdict(&signed), DocumentSignatureVerdict::Invalid);
}

#[test]
fn test_bytes_added_after_the_signature_leave_it_valid_for_its_revision() {
    let mut signed = sign(&one_page("BT /F1 12 Tf 72 700 Td (Hi) Tj ET"));
    signed.extend_from_slice(b"\n% appended after signing\n");
    assert_eq!(verdict(&signed), DocumentSignatureVerdict::Modified);
}

#[test]
fn test_a_file_signed_twice_is_intact_when_the_latest_covers_it_all() {
    let twice = sign(&sign(&one_page("BT /F1 12 Tf 72 700 Td (Hi) Tj ET")));
    let doc = PdfDocument::from_bytes(twice.clone()).expect("open");
    assert_eq!(enumerate_signatures(&doc).expect("enumerate").len(), 2);
    assert_eq!(verdict(&twice), DocumentSignatureVerdict::Intact);
}
