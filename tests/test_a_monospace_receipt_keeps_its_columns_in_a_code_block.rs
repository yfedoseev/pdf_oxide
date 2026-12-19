//! Lines set in a monospace face, each drawn as runs at columns of the page's
//! character grid (a till receipt), are a code block whose lines keep those
//! columns: a run that starts n characters after the end of the one before is
//! n spaces after it, and each row of the page is a row of the block.

mod common;

use common::text_pages::{mono, text_pdf, Line};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Courier at 10 pt: every character is 6 pt wide.
const CW: f32 = 6.0;

/// A row of the receipt: runs at (column, text).
fn row(y: f32, runs: &[(usize, &str)]) -> (Vec<Line>, String) {
    let lines = runs
        .iter()
        .map(|(col, text)| mono(72.0 + CW * *col as f32, y, 10.0, text))
        .collect();
    let mut expected = String::new();
    for (col, text) in runs {
        while expected.chars().count() < *col {
            expected.push(' ');
        }
        expected.push_str(text);
    }
    (lines, expected)
}

fn receipt() -> (Vec<Line>, Vec<String>) {
    let rows: Vec<(f32, Vec<(usize, &str)>)> = vec![
        (700.0, vec![(0, "STORE 0042"), (20, "TILL 3")]),
        (686.0, vec![(4, "THANK YOU FOR SHOPPING")]),
        (672.0, vec![(0, "DATE 2026-10-24"), (24, "12:45")]),
    ];
    let mut lines = Vec::new();
    let mut expected = Vec::new();
    for (y, runs) in rows {
        let (l, e) = row(y, &runs);
        lines.extend(l);
        expected.push(e);
    }
    (lines, expected)
}

#[test]
fn test_a_monospace_receipt_keeps_its_columns_in_markdown() {
    let (lines, expected) = receipt();
    let doc = PdfDocument::from_bytes(text_pdf(&[lines], &[])).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    let body: Vec<&str> = md
        .lines()
        .skip_while(|l| !l.starts_with("```"))
        .skip(1)
        .take_while(|l| !l.starts_with("```"))
        .collect();
    assert_eq!(body, expected, "{md:?}");
}

#[test]
fn test_a_monospace_receipt_keeps_its_columns_in_html() {
    let (lines, expected) = receipt();
    let doc = PdfDocument::from_bytes(text_pdf(&[lines], &[])).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    let start = html.find("<pre><code>").expect("a code block") + "<pre><code>".len();
    let end = html[start..].find("</code></pre>").expect("block end") + start;
    let body: Vec<&str> = html[start..end].lines().collect();
    assert_eq!(body, expected, "{html:?}");
}
