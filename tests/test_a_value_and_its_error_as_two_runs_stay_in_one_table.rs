//! An unruled table of values set with their errors as two runs is read as
//! a table.
//!
//! A results table sets each value and its error as two runs a word space
//! apart: "49.7", then "± 1.3". Read from text alone, the value and the
//! error came out as neighbouring columns, so most neighbouring cells of
//! every row ran on a word space apart (ISO 32000-1:2008 §9.3.3), and the
//! gate that refuses lines of words cut into cells refused the whole table.
//! A column whose runs go on the column left of it a word space after them,
//! on most rows where both hold text, is now joined to it, and the joined
//! columns face the gates.
//! The page: a header and six rows of a label and three values, each value
//! drawn as two runs, the value and then its error a space after it.
//! Expected: a Markdown table whose row for each label holds every value
//! and error.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Per row: a label and three (value, error) pairs.
const ROWS: [(&str, [(&str, &str); 3]); 6] = [
    ("Sample A", [("49.7", "1.3"), ("12.4", "0.8"), ("7.15", "0.21")]),
    ("Sample B", [("51.2", "1.1"), ("11.9", "0.6"), ("7.42", "0.19")]),
    ("Sample C", [("47.3", "1.6"), ("13.0", "0.9"), ("6.98", "0.25")]),
    ("Sample D", [("50.1", "1.2"), ("12.7", "0.7"), ("7.31", "0.18")]),
    ("Sample E", [("48.8", "1.4"), ("12.2", "0.5"), ("7.07", "0.22")]),
    ("Sample F", [("52.6", "1.0"), ("11.5", "0.8"), ("7.56", "0.20")]),
];

/// The value columns' x; the label starts at 60.
const VALUE_X: [f32; 3] = [180.0, 290.0, 400.0];

/// The width of `text` in 9 pt Helvetica (digits 556, period 278).
fn width(text: &str) -> f32 {
    text.chars()
        .map(|c| if c == '.' { 0.278 } else { 0.556 })
        .sum::<f32>()
        * 9.0
}

fn page() -> Vec<u8> {
    let mut c = String::new();
    let top = 700.0f32;
    c.push_str(&format!("BT /F1 9 Tf 60 {top} Td (Run) Tj ET\n"));
    for (x, h) in VALUE_X.iter().zip(["Alpha", "Beta", "Gamma"]) {
        c.push_str(&format!("BT /F1 9 Tf {x} {top} Td ({h}) Tj ET\n"));
    }
    for (k, (label, pairs)) in ROWS.iter().enumerate() {
        let y = top - 14.0 * (k + 1) as f32;
        c.push_str(&format!("BT /F1 9 Tf 60 {y} Td ({label}) Tj ET\n"));
        for (x, (value, error)) in VALUE_X.iter().zip(pairs) {
            c.push_str(&format!("BT /F1 9 Tf {x} {y} Td ({value}) Tj ET\n"));
            // The error a space (0.278 em) after the value: "± 1.3", the
            // plus-minus sign in WinAnsiEncoding.
            let at = x + width(value) + 0.278 * 9.0;
            c.push_str(&format!("BT /F1 9 Tf {at} {y} Td (\\261 {error}) Tj ET\n"));
        }
    }
    common::one_page(&c)
}

#[test]
fn test_a_value_and_its_error_as_two_runs_stay_in_one_table() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    for (label, pairs) in ROWS {
        let line = md
            .lines()
            .find(|l| l.starts_with('|') && l.contains(label))
            .unwrap_or_else(|| panic!("`{label}` is not a table row: {md}"));
        for (value, error) in pairs {
            assert!(
                line.contains(value) && line.contains(error),
                "row `{label}` lacks {value} ± {error}: `{line}` in {md}"
            );
        }
    }
}
