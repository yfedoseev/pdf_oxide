//! A signature held by a kid of a `/Sig` field is found.
//!
//! ISO 32000-1:2008 §12.7.3.1, Table 220: `/FT` is inheritable, so a
//! terminal field that names no type is of its parent's. Signature
//! enumeration treated a dictionary as a signature field only when its own
//! `/FT` was `/Sig`, and so skipped a signature whose field type sat on the
//! parent.

#![cfg(feature = "signatures")]

mod common;

use common::{obj, write_xref};
use pdf_oxide::signatures::{count_signatures, enumerate_signatures};
use pdf_oxide::PdfDocument;

const SIGNATURE: &str = "<< /Type /Sig /Filter /Adobe.PPKLite /SubFilter /adbe.pkcs7.detached \
                         /ByteRange [0 10 20 5] /Contents <00000000> /Name (Signer) >>";

fn file(parent: &str, kid: &str) -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 8];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R /AcroForm 5 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(&mut buf, &mut off, 3, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>");
    obj(&mut buf, &mut off, 4, "<< >>");
    obj(&mut buf, &mut off, 5, "<< /Fields [6 0 R] >>");
    obj(&mut buf, &mut off, 6, &format!("<< /T (group) /Kids [7 0 R] {parent} >>"));
    obj(&mut buf, &mut off, 7, &format!("<< /Parent 6 0 R /T (sig) {kid} >>"));
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_signature_in_a_kid_of_a_signature_field_is_found() {
    let doc = PdfDocument::from_bytes(file("/FT /Sig", &format!("/V {SIGNATURE}"))).expect("open");
    let sigs = enumerate_signatures(&doc).expect("enumerate");
    assert_eq!(sigs.len(), 1);
    assert_eq!(sigs[0].signer_name.as_deref(), Some("Signer"));
    assert_eq!(count_signatures(&doc).unwrap(), 1);
}

#[test]
fn test_value_in_a_kid_of_a_text_field_is_not_a_signature() {
    let doc = PdfDocument::from_bytes(file("/FT /Tx", &format!("/V {SIGNATURE}"))).expect("open");
    assert!(enumerate_signatures(&doc).expect("enumerate").is_empty());
}

#[test]
fn test_a_kid_own_type_overrides_the_parents() {
    let doc = PdfDocument::from_bytes(file("/FT /Tx", &format!("/FT /Sig /V {SIGNATURE}")))
        .expect("open");
    assert_eq!(enumerate_signatures(&doc).expect("enumerate").len(), 1);
}
