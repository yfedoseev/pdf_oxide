//! Work that only looks at the pages or fields of a document does not copy
//! them.
//!
//! An object a caller asks for is a copy of the cached one, with all it holds.
//! Counting pages, opening an editor, signing and checking asked for one of
//! every page and field to read a single entry of each.

#![cfg(feature = "test-support")]

mod common;

use common::form_pages::form_of_pages;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::redaction::RedactionOptions;
use pdf_oxide::work::{count, reset, Work};
use pdf_oxide::PdfDocument;

/// The objects `job` copies on a form of 5 and of 45 pages.
fn copies(job: impl Fn(Vec<u8>)) -> (usize, usize) {
    let of = |pages| {
        let form = form_of_pages(pages);
        reset();
        job(form);
        count(Work::ObjectCopies)
    };
    (of(5), of(45))
}

/// Fails unless `job` copies as many objects on a long form as on a short one.
#[track_caller]
fn assert_no_copy_for_a_page(job: impl Fn(Vec<u8>)) {
    let (few, many) = copies(job);
    assert_eq!(few, many, "objects copied on 5 and on 45 pages");
}

#[test]
fn test_counting_pages_copies_no_page() {
    assert_no_copy_for_a_page(|form| {
        let doc = PdfDocument::from_bytes(form).expect("open");
        assert!(doc.page_count().expect("count") >= 5);
    });
}

#[test]
fn test_opening_an_editor_copies_no_page() {
    assert_no_copy_for_a_page(|form| {
        let editor = DocumentEditor::from_bytes(form).expect("open");
        assert!(editor.current_page_count() >= 5);
    });
}

#[cfg(feature = "signatures")]
#[test]
fn test_signing_copies_no_field() {
    use pdf_oxide::signatures::{sign_pdf_bytes, SignOptions, SigningCredentials};
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    let credentials = SigningCredentials::from_pkcs12(&p12, "testpass").expect("credentials");
    assert_no_copy_for_a_page(|form| {
        sign_pdf_bytes(&form, &credentials, SignOptions::default()).expect("sign");
    });
}

#[test]
fn test_sanitizing_copies_no_page_with_nothing_to_remove() {
    assert_no_copy_for_a_page(|form| {
        let mut editor = DocumentEditor::from_bytes(form).expect("open");
        editor
            .sanitize_document(RedactionOptions::default())
            .expect("sanitize");
    });
}
