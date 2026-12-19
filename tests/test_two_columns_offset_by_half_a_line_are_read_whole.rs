//! Two columns whose lines sit half a line apart are read a column at a time.
//!
//! A two-column page sets each column on its own grid of baselines; when
//! the right column's lines fall half a line below the left column's, each
//! line of one column stands between two lines of the other. Read across
//! the page by baseline, the lines of the two columns came out interleaved,
//! a fragment of each in turn. Untagged content is read by its layout
//! (ISO 32000-1:2008 §14.8.2.3): each column top to bottom, then the next.
//! The page: a heading over two columns of eight lines each, the right
//! column's baselines 6 pt below the left column's (half its 12 pt leading).
//! Expected: in text and Markdown each column's lines follow one another in
//! order, the left column's all before the right column's.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const LEFT: [&str; 8] = [
    "alpha one begins the left column here",
    "alpha two carries the left column on",
    "alpha three is the third line of it",
    "alpha four runs on below the third",
    "alpha five keeps the column going",
    "alpha six is near the column end",
    "alpha seven is the next to last line",
    "alpha eight closes the left column",
];
const RIGHT: [&str; 8] = [
    "omega one begins the right column",
    "omega two carries the right one on",
    "omega three is its third line here",
    "omega four runs on below the third",
    "omega five keeps this column going",
    "omega six is near the column end",
    "omega seven is the next to last",
    "omega eight closes the right column",
];

fn page() -> Vec<u8> {
    let mut c = String::from("BT /F1 14 Tf 72 720 Td (A page in two columns) Tj ET\n");
    for (k, l) in LEFT.iter().enumerate() {
        let y = 690.0 - 12.0 * k as f32;
        c.push_str(&format!("BT /F1 10 Tf 72 {y} Td ({l}) Tj ET\n"));
    }
    for (k, l) in RIGHT.iter().enumerate() {
        let y = 684.0 - 12.0 * k as f32;
        c.push_str(&format!("BT /F1 10 Tf 320 {y} Td ({l}) Tj ET\n"));
    }
    common::one_page(&c)
}

/// Whether each line's first two words appear in `out` in the given order.
fn in_order(out: &str, lines: &[&str]) -> bool {
    let mut at = 0;
    for l in lines {
        let key = l.split_whitespace().take(2).collect::<Vec<_>>().join(" ");
        match out[at..].find(&key) {
            Some(i) => at += i + key.len(),
            None => return false,
        }
    }
    true
}

#[test]
fn test_two_columns_offset_by_half_a_line_are_read_a_column_at_a_time() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    let all: Vec<&str> = LEFT.iter().chain(RIGHT.iter()).copied().collect();
    assert!(in_order(&text, &all), "text interleaves the columns: {text}");
    assert!(in_order(&md, &all), "markdown interleaves the columns: {md}");
}
