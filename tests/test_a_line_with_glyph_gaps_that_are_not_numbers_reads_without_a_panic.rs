//! A malformed page whose glyph widths are not numbers still reads.
//!
//! ISO 32000-1:2008 Annex C caps a real at about ±3.403e38, so a font size at
//! that limit is legal to the lexer. A string of two glyphs at that size
//! overflows to an infinite advance, and a text matrix with a zero horizontal
//! scale multiplies it into NaN: the run's width is not a number while its x is
//! a finite one. The gap after that run says nothing about spacing. Sorting
//! such gaps with a comparator that calls NaN equal to everything is not a
//! total order, and the standard sort may panic on it, taking the whole page
//! with it. The x positions below are an order of NaN among the other gaps in
//! which the sort notices.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const HUGE: &str = "340000000000000000000000000000000000000.0";

/// `(width is poisoned, x)` for each run of one baseline.
const RUNS: &[(bool, u32)] = &[
    (false, 36),
    (false, 43),
    (false, 54),
    (true, 65),
    (false, 73),
    (true, 85),
    (false, 93),
    (true, 104),
    (false, 112),
    (false, 119),
    (false, 127),
    (false, 139),
    (false, 147),
    (false, 158),
    (false, 170),
    (false, 179),
    (false, 190),
    (false, 199),
    (false, 209),
    (false, 219),
    (false, 229),
    (false, 286),
];

fn poisoned_line() -> PdfDocument {
    let mut content = String::from("BT\n");
    for (k, &(poisoned, x)) in RUNS.iter().enumerate() {
        if poisoned {
            content += &format!("q /F1 {HUGE} Tf 0 0 0 1 {x} 720 Tm (a b) Tj Q\n");
        } else {
            // Alternating sizes keep the ordinary glyphs in runs of their own,
            // so the line has enough gaps for the sort to look at.
            let size = if k % 2 == 1 { 13 } else { 12 };
            content += &format!("/F1 {size} Tf 1 0 0 1 {x} 720 Tm (a) Tj\n");
        }
    }
    content += "ET";
    PdfDocument::from_bytes(common::one_page(&content)).expect("open")
}

#[test]
fn test_text_reads_a_line_whose_gaps_are_not_all_numbers() {
    let text = poisoned_line().extract_text(0).expect("text");
    assert!(text.contains('a'), "{text:?}");
}

#[test]
fn test_every_surface_reads_a_line_whose_gaps_are_not_all_numbers() {
    let doc = poisoned_line();
    let options = ConversionOptions::default();
    assert!(doc
        .to_markdown(0, &options)
        .expect("markdown")
        .contains('a'));
    assert!(doc.to_html(0, &options).expect("html").contains('a'));
    assert!(doc
        .to_plain_text(0, &options)
        .expect("plain text")
        .contains('a'));
    assert!(!doc.extract_spans(0).expect("spans").is_empty());
    assert!(!doc.extract_chars(0).expect("chars").is_empty());
    assert!(!doc.extract_words(0).expect("words").is_empty());
    assert!(!doc.extract_text_lines(0).expect("lines").is_empty());
}
