//! The numbers drawn over a figure's picture — a heat map's ranks, a chart's
//! labels — stand in rows and columns because the picture does. They are not
//! cells of a table, and a line of body text above the picture is not pulled
//! into one as its header.
//!
//! Page: a sentence of body text across the page; under it a picture
//! (200 x 120 pt, an inline image) with three rows of small numbers drawn
//! over it, each row led by a name, the numbers in six aligned columns; and
//! under the picture a row of axis labels. Expected from the markdown: no
//! table row, and the sentence written whole on one line.
//!
//! ISO 32000-1:2008 §8.9.5 (an image paints a unit square mapped by the
//! current matrix; text drawn over it is painted over it, separately),
//! §14.8.4.3.4 (a table is cells in rows and columns of content).

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

const SENTENCE: &str = "The quiet harbour lanterns may share colours so they can all be lit in one steady and even manner";

fn page() -> Vec<u8> {
    let mut c = String::new();
    c.push_str(&format!("BT /F1 10 Tf 60 640 Td ({SENTENCE}) Tj ET\n"));
    c.push_str("q 200 0 0 120 100 500 cm BI /W 2 /H 2 /BPC 8 /CS /G ID abcd EI Q\n");
    let names = ["Model One", "Model Two", "Model Three"];
    let rows: [[&str; 6]; 3] = [
        ["8", "2", "36", "15", "4", "7"],
        ["1", "3", "5", "26", "7", "4"],
        ["1", "37", "28", "5", "64", "9"],
    ];
    for (k, (name, row)) in names.iter().zip(rows).enumerate() {
        let y = 600.0 - 30.0 * k as f32;
        c.push_str(&format!("BT /F1 6 Tf 104 {y} Td ({name}) Tj ET\n"));
        for (j, n) in row.iter().enumerate() {
            c.push_str(&format!("BT /F1 6 Tf {} {y} Td ({n}) Tj ET\n", 160.0 + 22.0 * j as f32));
        }
    }
    for (j, n) in ["1", "16", "32", "48", "64", "80"].iter().enumerate() {
        c.push_str(&format!("BT /F1 6 Tf {} 490 Td ({n}) Tj ET\n", 160.0 + 22.0 * j as f32));
    }
    one_page(&c.replace("\\\n", "\n"))
}

#[test]
fn test_numbers_over_a_picture_are_not_a_table_in_the_markdown() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    assert!(!md.lines().any(|l| l.starts_with('|')), "{md}");
    assert!(md.lines().any(|l| l.contains(SENTENCE)), "{md}");
}
