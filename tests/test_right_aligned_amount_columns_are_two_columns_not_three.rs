//! A column of amounts set flush right is one column, whatever the lengths of
//! its figures: the left edges of `9` and `1,234,567.89` differ by dozens of
//! points, their right edges do not.
//!
//! Page: a label column at x=72 and two amount columns whose figures end at
//! x=420 and x=500; a bold header row, five body rows 18 pt apart, all in
//! Helvetica 10 pt with no rules. Expected from `extract_tables`: one table
//! with three columns, every row holding its label and its two amounts in
//! them, and the markdown writes the same rows.
//!
//! ISO 32000-1:2008 §9.4.4 (a run is placed by where it starts and advances
//! along the writing axis, so a right-aligned figure starts further left the
//! longer it is), §14.8.4.3.4 (a table's column is its cells' alignment, not
//! only a left edge).

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

/// Helvetica advance in thousandths of an em for the characters used here.
fn advance(c: char) -> f32 {
    match c {
        '0'..='9' => 556.0,
        ',' | '.' => 278.0,
        _ => 556.0,
    }
}

fn width(text: &str, size: f32) -> f32 {
    text.chars().map(advance).sum::<f32>() * size / 1000.0
}

const ROWS: [[&str; 3]; 5] = [
    ["Revenue", "1,234,567.89", "1,100,000.50"],
    ["Other income", "9", "12"],
    ["Interest", "345.60", "1,020.00"],
    ["Rebates", "88", "7"],
    ["Total", "1,234,990.49", "1,101,039.50"],
];

fn page() -> Vec<u8> {
    let mut c = String::new();
    for (x_right, label) in [(420.0f32, "2024"), (500.0, "2023")] {
        let x = x_right - width(label, 10.0);
        c.push_str(&format!("BT /F1 10 Tf {x} 700 Td ({label}) Tj ET\n"));
    }
    for (k, row) in ROWS.iter().enumerate() {
        let y = 682.0 - 18.0 * k as f32;
        c.push_str(&format!("BT /F1 10 Tf 72 {y} Td ({}) Tj ET\n", row[0]));
        for (x_right, amount) in [(420.0f32, row[1]), (500.0, row[2])] {
            let x = x_right - width(amount, 10.0);
            c.push_str(&format!("BT /F1 10 Tf {x} {y} Td ({amount}) Tj ET\n"));
        }
    }
    one_page(&c)
}

#[test]
fn test_two_right_aligned_amount_columns_are_two_columns() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 1, "{tables:?}");
    assert_eq!(tables[0].col_count, 3, "{:?}", tables[0]);
}

#[test]
fn test_every_amount_stays_in_its_own_column_and_row() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    for row in ROWS {
        let line = md
            .lines()
            .find(|l| l.starts_with('|') && l.contains(row[0]))
            .unwrap_or_else(|| panic!("no row for {}: {md}", row[0]));
        let cells: Vec<&str> = line.trim_matches('|').split('|').map(str::trim).collect();
        assert_eq!(cells, row, "{md}");
    }
}
