//! Signatures of a document opened from a path are verified from its file:
//! each `/ByteRange` (ISO 32000-1:2008 §12.8.1) is read from the bytes the
//! file holds, and the revision a signature covers is read from the file's
//! first bytes (§7.5.6) rather than from a copy of them.

#![cfg(feature = "signatures")]

mod common;

use common::one_page;
use pdf_oxide::signatures::{
    enumerate_signatures, sign_pdf_bytes, verify_all_signatures, DocumentSignatureVerdict,
    SignOptions, SigningCredentials,
};
use pdf_oxide::PdfDocument;
use std::io::Write;

fn credentials() -> SigningCredentials {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    SigningCredentials::from_pkcs12(&p12, "testpass").expect("p12")
}

fn sign(pdf: &[u8]) -> Vec<u8> {
    sign_pdf_bytes(pdf, &credentials(), SignOptions::default()).expect("sign")
}

/// The verdict on `pdf` opened from a file, checked against the verdict on
/// the same bytes in memory.
fn verdict_from_file(pdf: &[u8]) -> DocumentSignatureVerdict {
    let mut file = tempfile::NamedTempFile::new().expect("temp file");
    file.write_all(pdf).expect("write");
    file.flush().expect("flush");
    let doc = PdfDocument::open(file.path()).expect("open");
    let from_file = verify_all_signatures(&doc).expect("verify");
    let in_memory =
        verify_all_signatures(&PdfDocument::from_bytes(pdf.to_vec()).expect("open bytes"))
            .expect("verify bytes");
    assert_eq!(from_file, in_memory, "the file and its bytes verify alike");
    from_file
}

#[test]
fn test_a_signed_file_opened_from_its_path_is_intact() {
    let signed = sign(&one_page("BT /F1 12 Tf 72 700 Td (Hi) Tj ET"));
    assert_eq!(verdict_from_file(&signed), DocumentSignatureVerdict::Intact);
}

#[test]
fn test_a_file_signed_twice_opened_from_its_path_is_intact() {
    let twice = sign(&sign(&one_page("BT /F1 12 Tf 72 700 Td (Hi) Tj ET")));
    let mut file = tempfile::NamedTempFile::new().expect("temp file");
    file.write_all(&twice).expect("write");
    let doc = PdfDocument::open(file.path()).expect("open");
    assert_eq!(enumerate_signatures(&doc).expect("enumerate").len(), 2);
    assert_eq!(verdict_from_file(&twice), DocumentSignatureVerdict::Intact);
}

#[test]
fn test_a_signed_file_updated_after_signing_opened_from_its_path_is_modified() {
    let mut signed = sign(&one_page("BT /F1 12 Tf 72 700 Td (Hi) Tj ET"));
    signed.extend_from_slice(b"\n% appended after signing\n");
    assert_eq!(verdict_from_file(&signed), DocumentSignatureVerdict::Modified);
}

#[test]
fn test_a_changed_byte_in_a_signed_file_opened_from_its_path_is_invalid() {
    let mut signed = sign(&one_page("BT /F1 12 Tf 72 700 Td (Hi) Tj ET"));
    let at = signed
        .windows(4)
        .position(|w| w == b"(Hi)")
        .expect("the page text");
    signed[at + 2] = b'j';
    assert_eq!(verdict_from_file(&signed), DocumentSignatureVerdict::Invalid);
}

/// A signed file rewritten after it was opened is not verified as if it
/// were the file opened.
#[test]
fn test_a_signed_file_changed_after_it_was_opened_is_not_verified() {
    let signed = sign(&one_page("BT /F1 12 Tf 72 700 Td (Hi) Tj ET"));
    let mut file = tempfile::NamedTempFile::new().expect("temp file");
    file.write_all(&signed).expect("write");
    file.flush().expect("flush");
    let doc = PdfDocument::open(file.path()).expect("open");
    file.as_file()
        .set_len(signed.len() as u64 - 10)
        .expect("truncate");
    let err = verify_all_signatures(&doc).expect_err("a truncated file does not verify");
    assert!(err.to_string().contains("changed or was truncated"), "{err}");
}
