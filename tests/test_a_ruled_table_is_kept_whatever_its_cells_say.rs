//! A fully ruled table is a table whatever its cells hold: placeholder cells
//! (`..` for a value not available) and descriptions that begin in lower
//! case do not turn a closed grid of cells into prose.
//!
//! Page one: a closed 4-column, 6-row grid of yearly figures in which 7 of
//! the 24 cells are `..`. Page two: a closed 3-column, 5-row grid of options,
//! defaults and lower-case descriptions of three or four words. Expected on
//! each: one table from `extract_tables`, and one table in the markdown with
//! every row.
//!
//! ISO 32000-1:2008 §8.5 draws the rules and §14.8.4.3.4 describes a table
//! as rows of cells; the cells' wording is no part of either. Lattice
//! detection as practised by other readers takes the cells from the rules.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

const FIGURES: [[&str; 4]; 6] = [
    ["Year", "North", "South", "East"],
    ["2019", "41.2", "..", "12.9"],
    ["2020", "..", "..", "13.4"],
    ["2021", "44.0", "38.1", ".."],
    ["2022", "..", "39.7", "14.2"],
    ["2023", "46.3", "..", ".."],
];

const OPTIONS: [[&str; 3]; 5] = [
    ["Option", "Default", "Effect"],
    ["-v", "off", "print every step taken"],
    ["-q", "on", "hide all warnings"],
    ["-n", "off", "show what would change"],
    ["-k", "on", "keep going after errors"],
];

/// A closed grid of `rows` with columns at `xs` (left edge first, right edge
/// last), each row 20 pt tall from `top`.
fn ruled_grid<const N: usize>(rows: &[[&str; N]], xs: &[f32]) -> Vec<u8> {
    let top = 700.0;
    let mut c = String::from("0.5 w\n");
    for k in 0..=rows.len() {
        let y = top - 20.0 * k as f32;
        c.push_str(&format!("{} {y} m {} {y} l S\n", xs[0], xs[xs.len() - 1]));
    }
    let bottom = top - 20.0 * rows.len() as f32;
    for x in xs {
        c.push_str(&format!("{x} {top} m {x} {bottom} l S\n"));
    }
    for (k, row) in rows.iter().enumerate() {
        let y = top - 20.0 * (k + 1) as f32 + 6.0;
        for (i, t) in row.iter().enumerate() {
            c.push_str(&format!("BT /F1 9 Tf {} {y} Td ({t}) Tj ET\n", xs[i] + 4.0));
        }
    }
    one_page(&c)
}

fn markdown_table_rows(md: &str) -> Vec<Vec<String>> {
    let mut tables: Vec<Vec<String>> = Vec::new();
    let mut open = false;
    for line in md.lines() {
        let t = line.trim();
        if t.starts_with('|') {
            if !open {
                tables.push(Vec::new());
                open = true;
            }
            let separator =
                t.contains('-') && t.chars().all(|c| matches!(c, '|' | '-' | ':' | ' '));
            // A header row the converter left blank is no row of the page.
            let blank = t.split('|').all(|c| c.trim().is_empty());
            if !separator && !blank {
                tables.last_mut().unwrap().push(t.to_string());
            }
        } else {
            open = false;
        }
    }
    tables
}

fn assert_one_table(pdf: Vec<u8>, rows: usize, probe: &str) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 1, "extract_tables: {tables:?}");
    assert_eq!(tables[0].rows.len(), rows, "extract_tables rows: {tables:?}");
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    let md_tables = markdown_table_rows(&md);
    assert_eq!(md_tables.len(), 1, "markdown: {md}");
    assert_eq!(md_tables[0].len(), rows, "markdown rows: {md}");
    assert!(
        md_tables[0].iter().any(|r| r.contains(probe)),
        "{probe} is in the markdown table: {md}"
    );
}

#[test]
fn test_a_ruled_table_with_placeholder_cells_is_a_table() {
    assert_one_table(
        ruled_grid(&FIGURES, &[72.0, 140.0, 210.0, 280.0, 350.0]),
        FIGURES.len(),
        "41.2",
    );
}

#[test]
fn test_a_ruled_table_with_lower_case_descriptions_is_a_table() {
    assert_one_table(
        ruled_grid(&OPTIONS, &[72.0, 140.0, 210.0, 400.0]),
        OPTIONS.len(),
        "print every step taken",
    );
}
