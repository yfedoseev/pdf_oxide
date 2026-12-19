//! A ruled form of three stacked sections, each with its own columns, keeps
//! its middle section as a table when that section opens with a title band
//! drawn across its full width: the band is a header cell spanning every
//! column, not a stretch of page between two tables.
//!
//! Page: one outer frame, 400 pt wide. Section A: three rows of two columns.
//! Section B: a full-width title row with no dividers, then three rows of
//! four columns. Section C: three rows of three columns. Every row line is
//! drawn across the full width; each section's dividers run through its own
//! rows only. Expected: every cell of section B, its title included, is the
//! text of a cell of a table from `extract_tables`, and each is written on a
//! table row of the markdown, once.
//!
//! ISO 32000-1:2008 §14.8.4.3.4 (a table is rows of cells) and §14.8.5.7,
//! Table 349 (`ColSpan`: a cell may span every column of its row).

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

const LEFT: f32 = 72.0;
const RIGHT: f32 = 472.0;
const ROW: f32 = 20.0;
const TOP: f32 = 720.0;

const A: [[&str; 2]; 3] = [
    ["Holder", "Sample entry"],
    ["Number", "A-1029"],
    ["Region", "Inland"],
];
const B_TITLE: &str = "Section two summary";
const B: [[&str; 4]; 3] = [
    ["Source", "Gross", "Relief", "Net"],
    ["Wages", "4100", "300", "3800"],
    ["Rents", "900", "75", "825"],
];
const C: [[&str; 3]; 3] = [
    ["Signed", "Dated", "Place"],
    ["Yes", "Spring", "Harbor"],
    ["No", "Autumn", "Valley"],
];

fn cols(n: usize) -> Vec<f32> {
    (0..=n)
        .map(|i| LEFT + (RIGHT - LEFT) * i as f32 / n as f32)
        .collect()
}

fn section<const N: usize>(c: &mut String, top: f32, rows: &[[&str; N]]) {
    let xs = cols(N);
    let bottom = top - ROW * rows.len() as f32;
    for x in &xs[1..N] {
        c.push_str(&format!("{x} {top} m {x} {bottom} l S\n"));
    }
    for (k, row) in rows.iter().enumerate() {
        let y = top - ROW * (k + 1) as f32 + 6.0;
        for (i, t) in row.iter().enumerate() {
            c.push_str(&format!("BT /F1 9 Tf {} {y} Td ({t}) Tj ET\n", xs[i] + 4.0));
        }
    }
}

fn page() -> Vec<u8> {
    // Rows, top first: A (3), B title (1), B body (3), C (3).
    let rows = 10;
    let bottom = TOP - ROW * rows as f32;
    let mut c = String::from("0.5 w\n");
    for k in 0..=rows {
        let y = TOP - ROW * k as f32;
        c.push_str(&format!("{LEFT} {y} m {RIGHT} {y} l S\n"));
    }
    for x in [LEFT, RIGHT] {
        c.push_str(&format!("{x} {TOP} m {x} {bottom} l S\n"));
    }
    section(&mut c, TOP, &A);
    let title_top = TOP - 3.0 * ROW;
    c.push_str(&format!(
        "BT /F1 9 Tf {} {} Td ({B_TITLE}) Tj ET\n",
        LEFT + 4.0,
        title_top - ROW + 6.0
    ));
    section(&mut c, title_top - ROW, &B);
    section(&mut c, title_top - 4.0 * ROW, &C);
    one_page(&c)
}

fn section_b_texts() -> Vec<&'static str> {
    let mut v = vec![B_TITLE];
    v.extend(B.iter().flat_map(|r| r.iter().copied()));
    v
}

#[test]
fn test_every_cell_of_the_middle_section_is_a_table_cell() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    let cells: Vec<String> = tables
        .iter()
        .flat_map(|t| t.rows.iter().flat_map(|r| r.cells.iter()))
        .map(|c| c.text.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect();
    for t in section_b_texts() {
        assert!(cells.iter().any(|c| c == t), "{t:?} is not a table cell: {cells:?}");
    }
}

#[test]
fn test_every_cell_of_the_middle_section_is_on_a_markdown_table_row_once() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    for t in section_b_texts() {
        assert_eq!(md.matches(t).count(), 1, "{t:?} once: {md}");
        let on_table_row = md
            .lines()
            .any(|l| l.trim_start().starts_with('|') && l.contains(t));
        assert!(on_table_row, "{t:?} is not on a table row: {md}");
    }
}
