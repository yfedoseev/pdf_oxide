//! Lines of short tokens stacked under one another are not cut into a table.
//!
//! A graphics test page labels each sample it draws with the operators that
//! draw it — numbers, single letters, bracketed lists — one line under another, all
//! starting at one x. Some tokens of the lines happen to start at the same
//! x, and the text-table reader took those for columns; every pair of them
//! stood a gutter apart but one, whose cells run on as one line a word
//! space apart, and a table of one ragged pair was let through: the lines
//! came out cut into cells, `[3 | 5]`. A pair whose cells run on as one line
//! in a row is words of a line, not a ragged column.
//! The page: a heading, four lines of tokens under it at one x, a token to
//! the right of the heading, one more line lower down, and another sample's
//! label far to the right, higher up.
//! Expected: no Markdown table; every line reads whole.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Line cap and dash pattern operators, the patterns those of the line dash
/// pattern examples of ISO 32000-1:2008 §8.4.3.6.
const LINES: [&str; 4] = [
    "0 J [] 0 d",
    "2 J [20] 24 d [3] 0 d",
    "0 J [20] 24 d [2] 1 d",
    "1 J [20] 24 d [3 5] 6 d",
];

fn page() -> Vec<u8> {
    // A label of another sample far to the right, higher up.
    let mut c = String::from("BT /F1 20 Tf 555 325 Td (2 j) Tj ET\n");
    c.push_str("BT /F1 20 Tf 5 210 Td (Line Dash Pattern: d. Solid) Tj ET\n");
    for (k, line) in LINES.iter().enumerate() {
        let y = 190.0 - 20.0 * k as f32;
        c.push_str(&format!("BT /F1 15 Tf 175 {y} Td ({line}) Tj ET\n"));
    }
    c.push_str("BT /F1 15 Tf 425 210 Td (40*40) Tj ET\n");
    c.push_str("BT /F1 15 Tf 225 60 Td ([1 2 5 7 8 1 4 5 12 4 5] 0 d) Tj ET\n");
    common::one_page(&c)
}

#[test]
fn test_lines_of_short_tokens_are_not_cut_into_a_table() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert!(!md.lines().any(|l| l.starts_with('|')), "the lines are cut into a table: {md}");
    for line in LINES {
        assert!(md.contains(line), "`{line}` is not whole: {md}");
    }
}
