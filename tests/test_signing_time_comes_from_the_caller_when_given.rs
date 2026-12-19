//! The signing time written to a signature's `/M` entry (ISO 32000-1:2008
//! Table 252) can be supplied by the caller, so a host without a system clock
//! (a browser build) need not read one. Without it, the clock is read.

#![cfg(feature = "signatures")]

mod common;

use common::one_page;
use pdf_oxide::error::Error;
use pdf_oxide::signatures::{
    enumerate_signatures, sign_pdf_bytes, SignOptions, SigningCredentials,
};
use pdf_oxide::PdfDocument;

fn credentials() -> SigningCredentials {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    SigningCredentials::from_pkcs12(&p12, "testpass").expect("p12")
}

fn page() -> Vec<u8> {
    one_page("BT /F1 12 Tf 72 700 Td (Hi) Tj ET")
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn test_the_given_signing_time_is_written_to_the_signature() {
    // 2026-04-21 12:00:00 UTC.
    let opts = SignOptions::default().with_signing_time(1_776_772_800);
    let signed = sign_pdf_bytes(&page(), &credentials(), opts).expect("sign");
    assert!(contains(&signed, b"/M (D:20260421120000Z)"));
    let doc = PdfDocument::from_bytes(signed).expect("reopen");
    let info = enumerate_signatures(&doc).expect("enumerate").remove(0);
    assert_eq!(info.signing_time.as_deref(), Some("D:20260421120000Z"));
}

/// Guard: with no time given the clock is read, as before.
#[test]
fn test_without_a_given_time_the_signature_carries_the_current_date() {
    let signed = sign_pdf_bytes(&page(), &credentials(), SignOptions::default()).expect("sign");
    let doc = PdfDocument::from_bytes(signed).expect("reopen");
    let info = enumerate_signatures(&doc).expect("enumerate").remove(0);
    let date = info.signing_time.expect("/M");
    assert!(date.starts_with("D:20") && date.ends_with('Z'), "{date}");
}

#[test]
fn test_a_signing_time_before_1970_is_refused() {
    let opts = SignOptions::default().with_signing_time(-1);
    let result = sign_pdf_bytes(&page(), &credentials(), opts);
    assert!(matches!(result, Err(Error::InvalidPdf(_))), "{result:?}");
}

#[test]
fn test_a_certificate_validity_check_takes_the_time_from_the_caller() {
    let creds = credentials();
    let (not_before, not_after) = creds.validity().expect("validity");
    assert!(creds.is_valid_at(not_before).unwrap());
    assert!(creds.is_valid_at(not_after).unwrap());
    assert!(!creds.is_valid_at(not_before - 1).unwrap());
    assert!(!creds.is_valid_at(not_after + 1).unwrap());
}

#[test]
fn test_a_signing_time_past_year_9999_is_refused() {
    let opts = SignOptions::default().with_signing_time(253_402_300_800);
    let result = sign_pdf_bytes(&page(), &credentials(), opts);
    assert!(matches!(result, Err(Error::InvalidPdf(_))), "{result:?}");
}

/// The last second a PDF date can name still signs.
#[test]
fn test_the_last_second_of_year_9999_is_written() {
    let opts = SignOptions::default().with_signing_time(253_402_300_799);
    let signed = sign_pdf_bytes(&page(), &credentials(), opts).expect("sign");
    assert!(contains(&signed, b"/M (D:99991231235959Z)"));
}
