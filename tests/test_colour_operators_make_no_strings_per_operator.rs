//! Colour operators make no strings per operator.
//!
//! Each device colour operator (`g`, `rg`, `k` and their stroke forms, `sc`,
//! `scn`) asked whether the page sets a Default* colour space (§8.6.5.6)
//! under a cache key built with `format!` on every call, and copied the
//! current colour space's name to make the call. A content stream that sets
//! a colour before every glyph made two strings a glyph for nothing.
//!
//! The work is counted, not timed: the strings made for colour operators,
//! for 1,000 and for 8,000 operators before the same text. Built once per
//! page, they do not grow with the operators.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

/// `ops` fill and stroke grey operators, alternating, then one line of text.
fn page(ops: usize) -> Vec<u8> {
    let mut content = String::new();
    for i in 0..ops {
        let level = (i % 10) as f64 / 10.0;
        content.push_str(&format!("{level} g {level} G\n"));
    }
    content.push_str("BT /F1 12 Tf 72 700 Td (Coloured text) Tj ET\n");
    common::sized_page(&content, (612.0, 792.0), "", "", &[])
}

fn strings(ops: usize) -> usize {
    let doc = PdfDocument::from_bytes(page(ops)).expect("open");
    pdf_oxide::work::reset();
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("Coloured text"), "the text is read: {text:?}");
    pdf_oxide::work::count(pdf_oxide::work::Work::ColourStrings)
}

#[test]
fn test_eight_times_the_colour_operators_make_no_more_colour_strings() {
    let (small, large) = (strings(1_000), strings(8_000));
    assert!(
        large <= small + 8,
        "1,000 colour operators made {small} strings, 8,000 made {large}"
    );
}
