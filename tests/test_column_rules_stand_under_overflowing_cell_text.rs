//! A ruled table whose long text overflows across empty cells keeps its
//! columns.
//!
//! Lines drawn through the middle of the glyphs of six text lines or more
//! are taken for a layout grid over the text and left out of table
//! detection. A ruled table whose remarks run on from the first column over
//! the empty cells beside them crosses its own column rules the same way,
//! and its rules were dropped with a grid's: the lattice was lost and the
//! table read from text alone, its values set at varying insets in their
//! cells. A set of column rules closed at both ends by standing row rules,
//! with most of the text inside in its cells, is a table's lattice.
//! The page: a ruled table of four columns and nine rows; rows two to seven
//! hold one remark each, running from the first column over the second
//! column's rule and the third's into the third column; the header and the
//! last two rows hold a value in every cell, each row at its own inset.
//! Expected: the header and the last two rows are Markdown table rows of
//! exactly their four values.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// The column rules: the remark, 8 pt Helvetica from x 54, runs through
/// the middle of a glyph at x 153.1 and at x 272.7.
const COLS: [f32; 5] = [50.0, 153.1, 272.7, 400.0, 520.0];
/// Rows of four values, each row at its own inset into the cells, 30 pt
/// and more apart, so the values line up only in the ruled cells.
const FULL: [([&str; 4], f32); 3] = [
    (["Item", "Key", "Class", "Note"], 4.0),
    (["Alpha", "A1", "Basic", "Kept"], 40.0),
    (["Beta", "B2", "Plain", "Held"], 70.0),
];

fn page() -> Vec<u8> {
    let (top, pitch, rows) = (700.0f32, 14.0f32, 9usize);
    let bottom = top - pitch * rows as f32;
    let mut c = String::from("0.5 w\n");
    for k in 0..=rows {
        let y = top - pitch * k as f32;
        c.push_str(&format!("{} {y} m {} {y} l S\n", COLS[0], COLS[4]));
    }
    for x in COLS {
        c.push_str(&format!("{x} {bottom} m {x} {top} l S\n"));
    }
    let baseline = |r: usize| top - pitch * (r + 1) as f32 + 4.0;
    let remark = "overflowing-remark-set-across-empty-cells-beside-the-values";
    for r in 1..=6 {
        c.push_str(&format!("BT /F1 8 Tf 54 {} Td (R{r}-{remark}) Tj ET\n", baseline(r)));
    }
    for ((values, inset), r) in FULL.iter().zip([0usize, 7, 8]) {
        for (x, v) in COLS.iter().zip(values) {
            c.push_str(&format!("BT /F1 8 Tf {} {} Td ({v}) Tj ET\n", x + inset, baseline(r)));
        }
    }
    common::one_page(&c)
}

#[test]
fn test_column_rules_stand_under_overflowing_cell_text() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    for (values, _) in FULL {
        let line = md
            .lines()
            .find(|l| l.starts_with('|') && l.contains(values[0]))
            .unwrap_or_else(|| panic!("`{}` is not a table row: {md}", values[0]));
        let cells: Vec<&str> = line
            .trim()
            .trim_matches('|')
            .split('|')
            .map(str::trim)
            .collect();
        assert!(
            cells.len() == 4 && cells.iter().zip(values).all(|(c, v)| c.contains(v)),
            "the row's four columns, a value in each: `{line}` in {md}"
        );
    }
}
