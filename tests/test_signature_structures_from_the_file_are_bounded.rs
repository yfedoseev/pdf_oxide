//! Signature structures read from a file cannot crash the reader.
//!
//! - `ByteRangeCalculator::extract_signed_bytes` cast the four `/ByteRange`
//!   integers straight to `usize` and added them. ISO 32000-1:2008 §12.8.1
//!   (Table 252) makes them byte offsets and lengths, so a negative one is
//!   malformed; cast, it became a huge number and the addition overflowed — a
//!   panic, reachable from every binding that reads a document's signatures.
//! - `enumerate_signatures` descended an AcroForm field's `/Kids` with no
//!   record of the fields it had entered, so a field listing itself among its
//!   own kids (§12.7.3.1 makes the field hierarchy a tree) recursed until the
//!   stack ran out.
//!
//! Both are an error or an answer now; neither is a crash.

#![cfg(feature = "signatures")]

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::signatures::{enumerate_signatures, ByteRangeCalculator};
use pdf_oxide::PdfDocument;

#[test]
fn test_negative_byte_range_is_an_error() {
    let data = [0u8; 100];
    assert!(ByteRangeCalculator::extract_signed_bytes(&data, &[0, -1, 10, 10]).is_err());
    assert!(ByteRangeCalculator::extract_signed_bytes(&data, &[-5, 10, 20, 10]).is_err());
}

#[test]
fn test_overflowing_byte_range_is_an_error() {
    let data = [0u8; 100];
    assert!(ByteRangeCalculator::extract_signed_bytes(&data, &[i64::MAX, 1, 0, 0]).is_err());
    assert!(ByteRangeCalculator::extract_signed_bytes(&data, &[0, 10, 1, i64::MAX]).is_err());
}

#[test]
fn test_in_range_byte_range_is_extracted() {
    let data: Vec<u8> = (0..100u8).collect();
    let signed = ByteRangeCalculator::extract_signed_bytes(&data, &[0, 10, 90, 10]).unwrap();
    assert_eq!(signed, [&data[0..10], &data[90..100]].concat());
}

#[test]
fn test_field_listing_itself_among_its_kids_does_not_recurse_forever() {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 7];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R /AcroForm 5 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, b"");
    obj(&mut buf, &mut off, 5, "<< /Fields [6 0 R] >>");
    obj(&mut buf, &mut off, 6, "<< /T (group) /Kids [6 0 R] >>");
    write_xref(&mut buf, &off);
    let doc = PdfDocument::from_bytes(buf).expect("open");
    let _ = enumerate_signatures(&doc);
}
