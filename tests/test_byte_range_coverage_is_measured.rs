//! `covers_whole_document` reports coverage, not array arity.
//!
//! One line decided it:
//!
//! ```ignore
//! info.covers_whole_document = info.byte_range.len() == 4;
//! ```
//!
//! That is the array's *arity*, and Table 252 (`pdf.md:30623`) fixes arity at
//! "pairs of integers" for every conforming signature — so the flag was true of
//! every well-formed `/ByteRange` regardless of what it covered, `[0 0 0 0]`
//! included. It reached callers through `python.rs` and `wasm.rs`, so the wrong
//! answer crossed two bindings.
//!
//! **The spec says *should*, not *shall*** — §12.8.1 (`pdf.md:30545`): the range
//! "should be the entire file … **Other ranges may be used** but since they do
//! not check for all changes to the document, their use is not recommended."
//! Partial coverage is legal. That is precisely why this predicate must be
//! right: its only job is to tell a caller which of the two permitted shapes
//! they are holding, and one that cannot distinguish them has no purpose.
//!
//! The information was already in the crate.
//! `ByteRangeCalculator::validate_byte_range` decides exactly this property —
//! starts at 0, ends at the file size, first range does not overrun the second
//! — and the verifier simply never called it.

#![cfg(feature = "signatures")]

use pdf_oxide::object::Object;
use pdf_oxide::signatures::SignatureVerifier;
use std::collections::HashMap;

const FILE_SIZE: usize = 981;

/// A signature dictionary carrying this `/ByteRange`.
fn sig_dict(range: &[i64]) -> Object {
    let mut d = HashMap::new();
    d.insert("Type".to_string(), Object::Name("Sig".to_string()));
    d.insert("Filter".to_string(), Object::Name("Adobe.PPKLite".to_string()));
    d.insert("SubFilter".to_string(), Object::Name("adbe.pkcs7.detached".to_string()));
    d.insert(
        "ByteRange".to_string(),
        Object::Array(range.iter().map(|i| Object::Integer(*i)).collect()),
    );
    Object::Dictionary(d)
}

fn covers(range: &[i64]) -> bool {
    let v = SignatureVerifier::new();
    v.extract_signature_info_with_file_size(&sig_dict(range), FILE_SIZE)
        .expect("extract")
        .covers_whole_document
}

#[test]
fn test_zero_byte_range_does_not_cover_the_document() {
    assert!(
        !covers(&[0, 0, 0, 0]),
        "[0 0 0 0] covers no bytes at all and must not report whole-document \
         coverage"
    );
}

#[test]
fn test_two_byte_range_does_not_cover_the_document() {
    assert!(!covers(&[0, 1, 2, 1]), "[0 1 2 1] covers two bytes of {FILE_SIZE}");
}

#[test]
fn test_range_not_starting_at_zero_does_not_cover_the_document() {
    assert!(
        !covers(&[5, 10, 20, 30]),
        "a range starting at byte 5 leaves the header unsigned"
    );
}

#[test]
fn test_range_ending_before_eof_does_not_cover_the_document() {
    assert!(
        !covers(&[0, 100, 200, 300]),
        "500 != {FILE_SIZE}: everything after byte 500 is unsigned, which is \
         where an attacker would append"
    );
}

#[test]
fn test_genuine_full_coverage_range_still_reports_true() {
    // **Not optional.** The four assertions above are all satisfied by a build
    // that returns `false` unconditionally. CONTRIBUTING §7 — "if a test's name
    // says what it proves, it proves that" — is the reason this sits beside
    // them rather than being left implied.
    //
    // A real signature: bytes 0..312 and 800..981, with the /Contents hex
    // string in the hole between them. First range ends at 312 <= 800, second
    // ends at 800 + 181 == 981 == the file size.
    assert!(
        covers(&[0, 312, 800, 181]),
        "a /ByteRange that does span the file must still report true, or the \
         predicate has simply been replaced by `false`"
    );
}

#[test]
fn test_without_a_file_size_the_answer_fails_closed() {
    // `extract_signature_info` cannot decide coverage — it takes no length — so
    // it must not report the reassuring value. An integrity assertion that
    // cannot be evaluated fails closed.
    let v = SignatureVerifier::new();
    let info = v
        .extract_signature_info(&sig_dict(&[0, 312, 800, 181]))
        .expect("extract");
    assert!(
        !info.covers_whole_document,
        "the length-less entry point must fail closed, even for a range that \
         would cover the document, because it cannot know that"
    );
    // The range itself is still reported, so a caller that has the length can
    // decide for itself.
    assert_eq!(info.byte_range, vec![0, 312, 800, 181]);
}

#[test]
fn test_arity_alone_no_longer_decides() {
    // The defect in one assertion: every case below has exactly four elements,
    // which is all the old predicate looked at.
    let four_elements: [&[i64]; 5] = [
        &[0, 0, 0, 0],
        &[0, 1, 2, 1],
        &[5, 10, 20, 30],
        &[0, 100, 200, 300],
        &[0, 312, 800, 181],
    ];
    let answers: Vec<bool> = four_elements.iter().map(|r| covers(r)).collect();
    assert!(
        answers.iter().any(|a| *a) && answers.iter().any(|a| !*a),
        "five four-element ranges must not all get the same answer: {answers:?}"
    );
}
