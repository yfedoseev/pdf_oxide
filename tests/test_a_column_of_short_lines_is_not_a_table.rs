//! A column of short lines with underlines drawn under some is not a table.
//!
//! A page of styled sample lines — one line under another at one x, a few
//! underlined with a drawn bar — was read as a table: its cells were the
//! lines' words, `| Underline | 5 |`, cut where a word of one line fell
//! under a word of another. Most neighbouring cells of such rows run on as
//! one line a word space apart (ISO 32000-1:2008 §9.3.3); a table's columns
//! stand apart. Rows like these are lines of words, not rows of a table.
//! The page: six short lines, three with a filled bar under them, and runs
//! of a space alone between some of them.
//! Expected: no Markdown table; every line reads whole.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const LINES: [(&str, f32, f32); 6] = [
    ("Line 1", 710.76, 10.02),
    ("Line 2", 699.24, 10.02),
    ("Line 4", 676.26, 10.02),
    ("Underline 5", 664.74, 10.02),
    ("BoldLine 6", 653.22, 10.02),
    ("ItalicLine 8", 628.32, 12.0),
];

fn page() -> Vec<u8> {
    // The bars drawn under three of the lines.
    let mut c = String::from(
        "90 662.94 51.18 0.72 re f\n90 651.06 51.18 1.08 re f\n90 625.8 61.98 1.26 re f\n",
    );
    for (text, y, size) in LINES {
        c.push_str(&format!("BT /F1 {size} Tf 90 {y} Td ({text} ) Tj ET\n"));
    }
    for (y, size) in [
        (687.78, 10.02),
        (641.7, 10.02),
        (614.52, 12.0),
        (600.72, 12.0),
        (588.9, 10.02),
    ] {
        c.push_str(&format!("BT /F1 {size} Tf 90 {y} Td ( ) Tj ET\n"));
    }
    common::one_page(&c)
}

#[test]
fn test_a_column_of_short_lines_is_not_a_table() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert!(!md.lines().any(|l| l.starts_with('|')), "the lines are read as a table: {md}");
    for (text, _, _) in LINES {
        assert!(md.contains(text), "`{text}` is not whole: {md}");
    }
}
