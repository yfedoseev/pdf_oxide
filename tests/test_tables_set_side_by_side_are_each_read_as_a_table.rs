//! Tables set side by side on the same rows are each a table: the text of
//! one table beside another is not a line of prose the middle table cuts.
//!
//! Page one: three closed 3x3 ruled grids at x = 50, 230 and 410, on the same
//! row lines, every cell holding a word. Expected: three tables from
//! `extract_tables`, and three tables in the markdown and in the HTML, each
//! cell's word read once.
//!
//! Page two: one closed 3x3 ruled grid in the middle of the page, with a
//! margin note on each side of it, far from the grid, on the baseline of its
//! second row. Expected: one table on every surface.
//!
//! ISO 32000-1:2008 §14.8.4.3.4: a table row holds its cells; nothing in the
//! clause makes text in another table, or distant text on the same
//! baseline, part of a row.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

const LEFTS: [f32; 3] = [50.0, 230.0, 410.0];
const COL: f32 = 50.0;
const ROW: f32 = 20.0;
const TOP: f32 = 700.0;

/// The words of grid `g`, row `r`, column `c`: unique on the page.
fn word(g: usize, r: usize, c: usize) -> String {
    let stems = ["Pin", "Mode", "Port"];
    let tags = ["Amber", "Basil", "Cedar"];
    format!("{}{}{}", stems[c], tags[g], ["x", "y", "z"][r])
}

fn grid(c: &mut String, left: f32, g: usize) {
    for k in 0..4 {
        let y = TOP - ROW * k as f32;
        c.push_str(&format!("{left} {y} m {} {y} l S\n", left + 3.0 * COL));
        let x = left + COL * k as f32;
        c.push_str(&format!("{x} {TOP} m {x} {} l S\n", TOP - 3.0 * ROW));
    }
    for r in 0..3 {
        let y = TOP - ROW * (r + 1) as f32 + 6.0;
        for col in 0..3 {
            let x = left + COL * col as f32 + 3.0;
            c.push_str(&format!("BT /F1 6 Tf {x} {y} Td ({}) Tj ET\n", word(g, r, col)));
        }
    }
}

fn three_grids_page() -> Vec<u8> {
    let mut c = String::from("0.5 w\n");
    for (g, left) in LEFTS.iter().enumerate() {
        grid(&mut c, *left, g);
    }
    one_page(&c)
}

fn grid_between_margin_notes_page() -> Vec<u8> {
    let mut c = String::from("0.5 w\n");
    grid(&mut c, 230.0, 1);
    let y = TOP - 2.0 * ROW + 6.0;
    c.push_str(&format!("BT /F1 6 Tf 40 {y} Td (Left margin note) Tj ET\n"));
    c.push_str(&format!("BT /F1 6 Tf 500 {y} Td (Right margin note) Tj ET\n"));
    one_page(&c)
}

fn markdown_table_count(md: &str) -> usize {
    let mut count = 0;
    let mut open = false;
    for line in md.lines() {
        let in_table = line.trim_start().starts_with('|');
        if in_table && !open {
            count += 1;
        }
        open = in_table;
    }
    count
}

#[test]
fn test_three_tables_side_by_side_are_three_tables_in_the_table_api() {
    let doc = PdfDocument::from_bytes(three_grids_page()).unwrap();
    assert_eq!(doc.extract_tables(0).unwrap().len(), 3);
}

#[test]
fn test_three_tables_side_by_side_are_three_tables_in_markdown_and_html() {
    let doc = PdfDocument::from_bytes(three_grids_page()).unwrap();
    let opts = Default::default();
    let md = doc.to_markdown(0, &opts).unwrap();
    assert_eq!(markdown_table_count(&md), 3, "markdown: {md}");
    let html = doc.to_html(0, &opts).unwrap();
    assert_eq!(html.matches("<table").count(), 3, "html: {html}");
    for g in 0..3 {
        for r in 0..3 {
            for c in 0..3 {
                let w = word(g, r, c);
                assert_eq!(md.matches(&w).count(), 1, "markdown: {w}: {md}");
                assert_eq!(html.matches(&w).count(), 1, "html: {w}: {html}");
            }
        }
    }
}

#[test]
fn test_a_table_between_two_distant_margin_notes_is_still_a_table() {
    let doc = PdfDocument::from_bytes(grid_between_margin_notes_page()).unwrap();
    assert_eq!(doc.extract_tables(0).unwrap().len(), 1, "table api");
    let opts = Default::default();
    let md = doc.to_markdown(0, &opts).unwrap();
    assert_eq!(markdown_table_count(&md), 1, "markdown: {md}");
    let html = doc.to_html(0, &opts).unwrap();
    assert_eq!(html.matches("<table").count(), 1, "html: {html}");
}
