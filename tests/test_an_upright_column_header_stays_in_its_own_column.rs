//! A column header set upright — a run turned a quarter turn, reading up the
//! page, as a narrow table column's label is — is the text of its own column's
//! header cell, even when the label is longer than the column is wide.
//!
//! The run's box is laid out along its baseline from its origin, so measured
//! as if it ran across the page its middle lies a column or two to the right
//! of the glyphs; the header landed in the neighbouring column, or in another
//! table beside this one. ISO 32000-1:2008 §9.4.4: the text matrix sets the
//! writing direction, and the run's advance is along it.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

/// Column dividers: a method column, then three narrow value columns.
const XS: [f32; 5] = [72.0, 172.0, 202.0, 232.0, 262.0];
/// Row lines, top first: a tall header row and five body rows.
const YS: [f32; 7] = [700.0, 620.0, 605.0, 590.0, 575.0, 560.0, 545.0];

const ROWS: [(&str, [&str; 3]); 5] = [
    ("First method", ["0.1", "0.2", "0.3"]),
    ("Second method", ["1.1", "1.2", "1.3"]),
    ("Third method", ["2.1", "2.2", "2.3"]),
    ("Fourth method", ["3.1", "3.2", "3.3"]),
    ("Fifth method", ["4.1", "4.2", "4.3"]),
];

fn page() -> Vec<u8> {
    let mut c = String::from("0.5 w\n");
    for y in YS {
        c.push_str(&format!("{} {y} m {} {y} l S\n", XS[0], XS[4]));
    }
    for x in XS {
        c.push_str(&format!("{x} {} m {x} {} l S\n", YS[0], YS[6]));
    }
    c.push_str("BT /F1 8 Tf 76 640 Td (Method) Tj ET\n");
    // Upright headers: each reads up the page from near the bottom of its
    // column, the glyphs just left of the origin's x.
    for (x, label) in [
        (191.0, "Hallucination"),
        (221.0, "Planning"),
        (251.0, "Reasoning"),
    ] {
        c.push_str(&format!("BT /F1 8 Tf 0 1 -1 0 {x} 624 Tm ({label}) Tj ET\n"));
    }
    for (k, (name, values)) in ROWS.iter().enumerate() {
        let y = 609.0 - 15.0 * k as f32;
        c.push_str(&format!("BT /F1 8 Tf 76 {y} Td ({name}) Tj ET\n"));
        for (x, v) in [175.0, 205.0, 235.0].iter().zip(values) {
            c.push_str(&format!("BT /F1 8 Tf {x} {y} Td ({v}) Tj ET\n"));
        }
    }
    one_page(&c)
}

#[test]
fn test_each_upright_header_is_its_own_columns_header() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 1, "one table");
    let text = |r: usize| -> Vec<String> {
        tables[0].rows[r]
            .cells
            .iter()
            .map(|c| c.text.trim().to_string())
            .collect()
    };
    assert_eq!(text(0), ["Method", "Hallucination", "Planning", "Reasoning"]);
    assert_eq!(text(1), ["First method", "0.1", "0.2", "0.3"]);
}
