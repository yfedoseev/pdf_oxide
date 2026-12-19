//! A register description is two tables: a grid of bit cells (a label column
//! then one cell per bit, rows "Bit number", "ID" and "Reset") bounded by
//! fills and hairlines, and below it the field table. The grid's rows are
//! rows of a table, not loose lines, and its digits are read in place, not
//! after the rest of the page.
//!
//! Page: a bold heading and an address line; the grid with a label column
//! x=56..140 filled grey and eight 20 pt bit cells x=140..300 outlined in
//! 0.25 pt hairlines (digits 7..0 in the first row, "A" in the last cell of
//! the second, eight "0" in the third, label "Reset 0x00"); under it a field
//! table of a grey header row and one body row. Expected: two tables from
//! `extract_tables` (the grid with 9 columns and 3 rows, the field table with
//! 4 columns), and the markdown writes the "Reset 0x00" row as one table row
//! holding its eight zeros, in page order before the field table.
//!
//! ISO 32000-1:2008 §8.5.3 (a filled or stroked path bounds a cell), §9.4.4
//! (runs are placed where the page puts them), §14.8.4.3.4 (a table is rows
//! of cells; a cell is the region its borders or fill bound).

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

fn text(c: &mut String, x: f32, y: f32, size: f32, t: &str) {
    c.push_str(&format!("BT /F1 {size} Tf {x} {y} Td ({t}) Tj ET\n"));
}

fn page() -> Vec<u8> {
    let mut c = String::new();
    text(&mut c, 56.0, 720.0, 11.0, "Register CONFIG");
    text(&mut c, 56.0, 706.0, 9.0, "Address offset 0x504");
    // The grid: three rows of 16 pt.
    let (top, h) = (690.0f32, 16.0f32);
    for r in 0..3 {
        let y1 = top - h * r as f32;
        let y0 = y1 - h;
        c.push_str(&format!("0.85 g 56 {y0} 84 {h} re f\n"));
        if r == 0 {
            c.push_str(&format!("0.92 g 140 {y0} 160 {h} re f\n"));
        }
        c.push_str("0 g 0.25 w\n");
        for k in 0..=8 {
            let x = 140.0 + 20.0 * k as f32;
            c.push_str(&format!("{x} {y0} m {x} {y1} l S\n"));
        }
        c.push_str(&format!("56 {y1} m 300 {y1} l S\n56 {y0} m 300 {y0} l S\n"));
    }
    text(&mut c, 58.0, 678.0, 8.0, "Bit number");
    text(&mut c, 58.0, 662.0, 8.0, "ID");
    text(&mut c, 58.0, 646.0, 8.0, "Reset 0x00");
    for k in 0..8 {
        let x = 148.0 + 20.0 * k as f32;
        text(&mut c, x, 678.0, 8.0, &(7 - k).to_string());
        text(&mut c, x, 646.0, 8.0, "0");
    }
    text(&mut c, 148.0 + 140.0, 662.0, 8.0, "A");
    // The field table: header row filled, one body row.
    let cols = [56.0f32, 90.0, 130.0, 200.0, 300.0];
    c.push_str("0.8 g 56 600 244 16 re f\n0 g 0.25 w\n");
    for x in cols {
        c.push_str(&format!("{x} 600 m {x} 584 l S\n"));
    }
    c.push_str("56 616 m 300 616 l S\n56 600 m 300 600 l S\n56 584 m 300 584 l S\n");
    for (x, t) in cols.iter().zip(["ID", "R/W", "Field", "Description"]) {
        text(&mut c, x + 2.0, 604.0, 8.0, t);
    }
    for (x, t) in cols.iter().zip(["A", "RW", "ENABLE", "Enables the unit"]) {
        text(&mut c, x + 2.0, 588.0, 8.0, t);
    }
    one_page(&c)
}

#[test]
fn test_a_bit_grid_of_filled_cells_and_its_field_table_are_two_tables() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 2, "{tables:?}");
    assert!(tables.iter().any(|t| t.col_count == 9 && t.rows.len() == 3), "{tables:?}");
}

#[test]
fn test_the_reset_row_is_one_table_row_in_page_order() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    let reset = md
        .lines()
        .position(|l| l.starts_with('|') && l.contains("Reset 0x00"))
        .unwrap_or_else(|| panic!("no Reset row: {md}"));
    let line = md.lines().nth(reset).unwrap();
    assert_eq!(line.matches('0').count() - "0x00".matches('0').count(), 8, "{line}");
    let field = md
        .lines()
        .position(|l| l.starts_with('|') && l.contains("ENABLE"))
        .unwrap_or_else(|| panic!("no field row: {md}"));
    assert!(reset < field, "{md}");
}
