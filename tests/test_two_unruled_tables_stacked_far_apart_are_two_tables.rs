//! Two unruled tables set one above the other on the same columns, a wide
//! gap between them, are two tables: the gap between them does not unmake
//! either.
//!
//! Page one: one unruled table, four rows of three columns aligned by
//! whitespace alone (10 pt type, 14 pt rows). Page two: that table and,
//! 7 em below its last row, a second table of four rows on the same column
//! positions. Expected from `extract_tables` (text fallback on, the
//! default): one table on page one; two tables on page two, each with its
//! own four rows.
//!
//! ISO 32000-1:2008 §9.4.4 (text positioning): the columns are given by the
//! runs' positions alone. A gap of several lines between two groups of rows
//! separates them; it does not make either group prose.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

const XS: [f32; 3] = [72.0, 220.0, 340.0];
const UPPER: [[&str; 3]; 4] = [
    ["Item", "Qty", "Price"],
    ["Bolt", "40", "0.25"],
    ["Nut", "65", "0.10"],
    ["Washer", "120", "0.05"],
];
const LOWER: [[&str; 3]; 4] = [
    ["Tool", "Units", "Cost"],
    ["Drill", "3", "89.00"],
    ["Saw", "2", "45.50"],
    ["Clamp", "8", "12.75"],
];

fn block(c: &mut String, top: f32, rows: &[[&str; 3]; 4]) {
    for (k, row) in rows.iter().enumerate() {
        let y = top - 14.0 * k as f32;
        for (x, t) in XS.iter().zip(row) {
            c.push_str(&format!("BT /F1 10 Tf {x} {y} Td ({t}) Tj ET\n"));
        }
    }
}

fn page(both: bool) -> Vec<u8> {
    let mut c = String::new();
    block(&mut c, 700.0, &UPPER);
    if both {
        // Last upper baseline 658; the next table's first baseline is one row
        // pitch plus 7 em (70 pt) lower.
        block(&mut c, 658.0 - 14.0 - 70.0, &LOWER);
    }
    one_page(&c)
}

fn holds(t: &pdf_oxide::structure::table_extractor::Table, label: &str) -> bool {
    t.rows
        .iter()
        .any(|r| r.cells.iter().any(|c| c.text.trim() == label))
}

#[test]
fn test_one_unruled_table_is_found() {
    let doc = PdfDocument::from_bytes(page(false)).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 1, "{tables:?}");
    assert_eq!(tables[0].rows.len(), 4, "{tables:?}");
}

#[test]
fn test_two_unruled_tables_far_apart_are_two_tables() {
    let doc = PdfDocument::from_bytes(page(true)).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 2, "{tables:?}");
    let upper = tables.iter().find(|t| holds(t, "Bolt"));
    let lower = tables.iter().find(|t| holds(t, "Drill"));
    let (Some(upper), Some(lower)) = (upper, lower) else {
        panic!("each table is found: {tables:?}");
    };
    assert!(!holds(upper, "Drill") && !holds(lower, "Bolt"), "{tables:?}");
    assert_eq!(upper.rows.len(), 4, "{tables:?}");
    assert_eq!(lower.rows.len(), 4, "{tables:?}");
}
