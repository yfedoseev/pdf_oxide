//! Two register descriptions stacked on one page, each a grid of filled bit
//! cells drawn over faint hairlines of a 32-column grid of which only eight
//! bits are used, with white separators between the fills, then a field
//! table. Each block is a bit grid and a field table; the second register's
//! heading and description are text between the blocks, not rows of the
//! first block's field table; each "Reset" label stays in its row.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

fn text(c: &mut String, x: f32, y: f32, size: f32, t: &str) {
    c.push_str(&format!("BT /F1 {size} Tf {x} {y} Td ({t}) Tj ET\n"));
}

/// One register block with its top at `top`; returns the y of its bottom.
fn block(
    c: &mut String,
    top: f32,
    name: &str,
    offset: &str,
    reset: &str,
    white: bool,
    faint: bool,
    cols: usize,
) -> f32 {
    text(c, 56.0, top, 11.0, name);
    text(c, 56.0, top - 14.0, 9.0, offset);
    let (grid_top, h) = (top - 24.0, 16.0f32);
    let (left, bit_w, bits) = (120.0f32, 12.0f32, cols);
    let right = left + bit_w * bits as f32;
    for r in 0..3 {
        let y1 = grid_top - h * r as f32;
        let y0 = y1 - h;
        // The label column fill, and the fills of the eight bits in use.
        c.push_str(&format!("0.85 g 56 {y0} {} {h} re f\n", left - 56.0));
        for k in (bits - 8)..bits {
            let x = left + bit_w * k as f32;
            c.push_str(&format!("0.92 g {x} {y0} {bit_w} {h} re f\n"));
        }
        // White separators between the fills.
        c.push_str("1 G 1 w\n");
        for k in (bits - 8)..=bits {
            if !white {
                break;
            }
            let x = left + bit_w * k as f32;
            c.push_str(&format!("{x} {y0} m {x} {y1} l S\n"));
        }
        // Faint hairlines across all thirty-two columns.
        c.push_str("0.9 G 0.1 w\n");
        for k in 0..=bits {
            if !faint && k + 8 < bits {
                continue;
            }
            let x = left + bit_w * k as f32;
            c.push_str(&format!("{x} {y0} m {x} {y1} l S\n"));
        }
        c.push_str(&format!("{left} {y1} m {right} {y1} l S\n{left} {y0} m {right} {y0} l S\n"));
        c.push_str("0 G 0 g\n");
    }
    text(c, 58.0, grid_top - 12.0, 8.0, "Bit number");
    text(c, 58.0, grid_top - 28.0, 8.0, "ID");
    text(c, 58.0, grid_top - 44.0, 8.0, reset);
    for k in 0..8 {
        let x = left + bit_w * (bits - 8 + k) as f32 + 3.0;
        text(c, x, grid_top - 12.0, 8.0, &(7 - k).to_string());
        text(c, x, grid_top - 44.0, 8.0, "0");
    }
    text(c, left + bit_w * (bits - 1) as f32 + 3.0, grid_top - 28.0, 8.0, "A");
    // The field table under it: a filled header row and one body row.
    let ft = grid_top - 3.0 * h - 14.0;
    let cols = [56.0f32, 100.0, 140.0, 220.0, right];
    c.push_str(&format!("0.8 g 56 {} {} 16 re f\n0 g 0.25 w\n", ft - 16.0, right - 56.0));
    for x in cols {
        c.push_str(&format!("{x} {ft} m {x} {} l S\n", ft - 32.0));
    }
    for y in [ft, ft - 16.0, ft - 32.0] {
        c.push_str(&format!("56 {y} m {right} {y} l S\n"));
    }
    for (x, t) in cols.iter().zip(["ID", "R/W", "Field", "Description"]) {
        text(c, x + 2.0, ft - 12.0, 8.0, t);
    }
    for (x, t) in cols.iter().zip(["A", "RW", "ENABLE", "Enables the unit"]) {
        text(c, x + 2.0, ft - 28.0, 8.0, t);
    }
    ft - 32.0
}

fn page_with(white: bool, faint: bool, cols: usize) -> Vec<u8> {
    let mut c = String::new();
    let bottom = block(
        &mut c,
        740.0,
        "Register ONE",
        "Address offset 0x12",
        "Reset 0x00",
        white,
        faint,
        cols,
    );
    text(&mut c, 56.0, bottom - 20.0, 11.0, "Register TWO");
    text(&mut c, 56.0, bottom - 34.0, 9.0, "Address offset 0x13");
    text(
        &mut c,
        56.0,
        bottom - 46.0,
        9.0,
        "Holds the threshold the thermistor is compared to.",
    );
    block(
        &mut c,
        bottom - 66.0,
        "Register THREE",
        "Address offset 0x14",
        "Reset 0x02",
        white,
        faint,
        cols,
    );
    one_page(&c)
}

fn page() -> Vec<u8> {
    page_with(true, true, 32)
}

#[test]
#[ignore = "open: a 32-column bit grid with 8 used columns is dropped by the wide-grid density rule of Table::is_real_grid and cells_are_ruled_boxes_in"]
fn test_stacked_register_blocks_are_a_bit_grid_and_a_field_table_each() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 4, "{tables:?}");
}

#[test]
#[ignore = "open: see the bit grid test"]
fn test_a_register_heading_between_blocks_is_not_a_row_of_the_table_above() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    for line in md.lines().filter(|l| l.starts_with('|')) {
        for stray in ["Register TWO", "Address offset 0x13", "thermistor"] {
            assert!(!line.contains(stray), "{stray:?} swallowed by a table row: {md}");
        }
    }
    for reset in ["Reset 0x00", "Reset 0x02"] {
        let row = md
            .lines()
            .find(|l| l.starts_with('|') && l.contains(reset))
            .unwrap_or_else(|| panic!("{reset:?} is in no table row: {md}"));
        assert_eq!(row.matches('0').count() - reset.matches('0').count(), 8, "{row}");
    }
    let two = md.find("Register TWO").expect("heading");
    let enable = md.find("ENABLE").expect("field row");
    assert!(enable < two, "page order: {md}");
}
