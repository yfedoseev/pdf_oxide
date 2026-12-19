//! A section title set directly over a table stays a heading.
//!
//! Page: lines of body text, then a title set larger than the body, standing
//! alone, and right under it a ruled table of two rows and two columns.
//!
//! Expected: the Markdown writes the title as a heading, as it does for the
//! same title over a paragraph, and the table after it. The table's first
//! run is where the writer breaks off the line it is building to write the
//! table: the title is that line, and it keeps its heading level there.
//!
//! The heading is decided by its size against the body's (no structure tree
//! types it; ISO 32000-1:2008 §14.8.4 is silent on untagged pages), and the
//! table by its rules (§8.5.3: stroked path segments).

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

/// Body lines, the title, then the table under it.
fn page(table: bool) -> Vec<u8> {
    let mut c = String::new();
    for k in 0..8 {
        let y = 720 - 12 * k;
        let line = format!("A line of the body text, number {k}, runs on.");
        c += &format!("BT /F1 9 Tf 72 {y} Td ({line}) Tj ET\n");
    }
    c += "BT /F1 14 Tf 72 600 Td (Part Codes) Tj ET\n";
    if table {
        c += "0 G 0.5 w 72 590 m 372 590 l S 72 570 m 372 570 l S 72 550 m 372 550 l S\n";
        c += "72 550 m 72 590 l S 222 550 m 222 590 l S 372 550 m 372 590 l S\n";
        for (y, l, r) in [(576, "Code", "Meaning"), (556, "C0G", "Class one")] {
            c += &format!("BT /F1 9 Tf 76 {y} Td ({l}) Tj ET BT /F1 9 Tf 226 {y} Td ({r}) Tj ET\n");
        }
    } else {
        c += "BT /F1 9 Tf 72 580 Td (A paragraph under the title.) Tj ET\n";
    }
    one_page(&c)
}

fn markdown(table: bool) -> String {
    let doc = PdfDocument::from_bytes(page(table)).unwrap();
    doc.to_markdown(0, &Default::default()).unwrap()
}

#[test]
fn test_a_title_over_a_paragraph_is_a_heading() {
    let md = markdown(false);
    assert!(
        md.lines()
            .any(|l| l.starts_with('#') && l.contains("Part Codes")),
        "the title is a heading: {md}"
    );
}

#[test]
fn test_a_title_set_directly_over_a_table_stays_a_heading() {
    let md = markdown(true);
    assert!(md.contains("| Code"), "the table is found: {md}");
    assert!(
        md.lines()
            .any(|l| l.starts_with('#') && l.contains("Part Codes")),
        "the title over the table is a heading: {md}"
    );
}
