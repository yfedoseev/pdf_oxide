//! A table whose values sit half a line lower than their labels is still rows
//! of cells: a row is the labels and values that overlap vertically, not only
//! the runs that share a baseline.
//!
//! Page: a header (PROPERTY, TEST METHOD, BAND A, BAND B, BAND C) over a rule,
//! then three rows 30 pt apart. Each row has a label line, a second line
//! under it ("range, kPa"), a method at the label's baseline, and three band
//! values whose baselines are 5 pt below the label's. Expected: one table
//! of four rows (header and three) in which each row holds its label, its
//! method and its three values.
//!
//! ISO 32000-1:2008 §9.4.4 (positions are set run by run, with no notion of a
//! shared baseline), §14.8.4.3.4 (a table row is the cells that stand across
//! the table at one height).

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

fn text(c: &mut String, x: f32, y: f32, size: f32, t: &str) {
    c.push_str(&format!("BT /F1 {size} Tf {x} {y} Td ({t}) Tj ET\n"));
}

const BANDS: [[&str; 3]; 3] = [
    ["7 - 35", "21 - 55", "35 - 83"],
    ["1 - 5", "3 - 8", "5 - 12"],
    ["Black", "Black", "Grey"],
];
const LABELS: [&str; 3] = ["Compression", "Tensile", "Colour"];
const METHODS: [&str; 3] = ["ASTM D1", "ASTM D2", "Visual"];

fn page() -> Vec<u8> {
    let mut c = String::new();
    for (x, h) in [
        (72.0, "PROPERTY"),
        (260.0, "TEST METHOD"),
        (380.0, "BAND A"),
        (450.0, "BAND B"),
        (520.0, "BAND C"),
    ] {
        text(&mut c, x, 720.0, 9.0, h);
    }
    c.push_str("0.5 w 72 714 m 560 714 l S\n");
    for k in 0..3 {
        let y = 690.0 - 30.0 * k as f32;
        text(&mut c, 72.0, y, 9.0, LABELS[k]);
        text(&mut c, 72.0, y - 10.0, 9.0, "range, kPa");
        text(&mut c, 260.0, y, 9.0, METHODS[k]);
        for (x, v) in [380.0, 450.0, 520.0].iter().zip(BANDS[k]) {
            text(&mut c, *x, y - 5.0, 9.0, v);
        }
    }
    one_page(&c)
}

#[test]
fn test_values_half_a_line_below_their_labels_are_one_table() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 1, "{tables:?}");
    assert!(tables[0].rows.len() >= 4, "{:?}", tables[0]);
}

#[test]
fn test_each_row_holds_its_label_method_and_values() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    for k in 0..3 {
        let line = md
            .lines()
            .find(|l| l.starts_with('|') && l.contains(LABELS[k]))
            .unwrap_or_else(|| panic!("no row for {}: {md}", LABELS[k]));
        assert!(line.contains(METHODS[k]), "{line}");
        for v in BANDS[k] {
            assert!(line.contains(v), "{line}");
        }
    }
}
