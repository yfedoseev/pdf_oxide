//! A word set glyph by glyph, each glyph followed by a `TJ` offset, keeps
//! its glyphs out of one run with the offsets' spaces between them.
//!
//! The space the extractor draws for a skipped `TJ` offset may be overlapped
//! by the next run by up to a quarter em: a bold heading's word gaps can be
//! narrower than that space. Between the glyphs of a letter-spaced word the
//! offset is no word gap, and taking every glyph and space into one run gave
//! `w o r d s` runs that stood across a listing's columns.

mod common;

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    common::one_page(
        "BT /F1 8 Tf 72 700 Td \
         [(s) -150 (c) -150 (r) -150 (a) -150 (t) -150 (c) -150 (h)] TJ ET\n\
         BT /F1 8 Tf 72 688 Td \
         [(p) -150 (a) -150 (d) -150 (s)] TJ ET",
    )
}

/// Whether `text` holds three or more single glyphs in a row, each followed
/// by a space: a letter-spaced word taken into one run with its offsets.
fn glyphs_with_spaces(text: &str) -> bool {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    tokens
        .windows(3)
        .any(|w| w.iter().all(|t| t.chars().count() == 1))
}

#[test]
fn test_a_letter_spaced_word_keeps_its_glyphs_out_of_one_spaced_run() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    let joined: Vec<&str> = spans
        .iter()
        .map(|s| s.text.as_str())
        .filter(|t| glyphs_with_spaces(t))
        .collect();
    assert!(joined.is_empty(), "glyphs and offset spaces taken into one run: {joined:?}");
}
