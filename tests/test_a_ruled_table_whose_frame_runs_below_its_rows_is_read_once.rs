//! A ruled table whose outer frame runs on below its last row — an empty
//! band inside the frame, under the rows — is one table, and its text is
//! read once on every surface.
//!
//! The grid was found twice, once from the frame and once from the row
//! rules, and both were kept: the page printed the table twice.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

const ROWS: [[&str; 3]; 4] = [
    ["Name", "Count", "Share"],
    ["Alpha", "12", "40%"],
    ["Beta", "8", "26%"],
    ["Gamma", "10", "34%"],
];

fn page() -> Vec<u8> {
    let mut c = String::from("1.4 w 95 170 247 256 re S\n");
    for x in [141.0, 279.0] {
        c.push_str(&format!("{x} 170 m {x} 426 l S\n"));
    }
    for y in [399.5, 378.0, 356.5, 335.0] {
        c.push_str(&format!("95 {y} m 342 {y} l S\n"));
    }
    for (k, row) in ROWS.iter().enumerate() {
        let y = 409.4 - 22.3 * k as f32;
        for (x, t) in [102.5, 148.0, 286.8].iter().zip(row) {
            c.push_str(&format!("BT /F1 8 Tf {x} {y} Td ({t}) Tj ET\n"));
        }
    }
    one_page(&c)
}

#[test]
fn test_the_table_is_found_once() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    assert_eq!(doc.extract_tables(0).unwrap().len(), 1);
}

#[test]
fn test_each_cell_is_read_once() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = Default::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        for word in ["Name", "Alpha", "Beta", "Gamma", "40%", "26%", "34%"] {
            assert_eq!(out.matches(word).count(), 1, "{surface}: {word}: {out}");
        }
    }
}
