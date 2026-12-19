//! A ruled table wider than the usual column ceiling is found when a small
//! ruled table sits above it on the same page, and keeps every column.
//!
//! Page: a small ruled grid (2 columns, 3 rows) near the top; below it a
//! ruled grid of 18 columns and 4 rows, 30 pt per column, its header at 6 pt.
//! Expected from `extract_tables` (rule-based detection only): two tables,
//! the second with 18 columns and 4 rows; and the markdown writes both as
//! tables.
//!
//! ISO 32000-1:2008 §8.5.3 (stroked paths draw the rules, whatever their
//! count), §14.8.4.3.4 (a table is rows of cells, of any width).

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

fn grid(c: &mut String, xs: &[f32], ys: &[f32]) {
    c.push_str("0.5 w\n");
    for y in ys {
        c.push_str(&format!("{} {y} m {} {y} l S\n", xs[0], xs[xs.len() - 1]));
    }
    for x in xs {
        c.push_str(&format!("{x} {} m {x} {} l S\n", ys[0], ys[ys.len() - 1]));
    }
}

fn page() -> Vec<u8> {
    let mut c = String::new();
    grid(&mut c, &[72.0, 172.0, 272.0], &[720.0, 700.0, 680.0, 660.0]);
    for (k, row) in [["Item", "Amount"], ["Alpha", "10"], ["Beta", "20"]]
        .iter()
        .enumerate()
    {
        let y = 706.0 - 20.0 * k as f32;
        for (x, t) in [75.0, 175.0].iter().zip(row) {
            c.push_str(&format!("BT /F1 9 Tf {x} {y} Td ({t}) Tj ET\n"));
        }
    }
    let xs: Vec<f32> = (0..=18).map(|i| 36.0 + 30.0 * i as f32).collect();
    grid(&mut c, &xs, &[560.0, 540.0, 520.0, 500.0, 480.0]);
    let mut header = vec!["Segment".to_string()];
    header.extend((1..=12).map(|m| format!("M{m}")));
    header.extend((1..=4).map(|q| format!("Q{q}")));
    header.push("FY".to_string());
    for (k, name) in ["North", "South", "East"].iter().enumerate() {
        let y = 526.0 - 20.0 * k as f32;
        let mut cells = vec![name.to_string()];
        cells.extend((0..17).map(|j| (101 + 17 * k + j).to_string()));
        for (x, t) in xs.iter().zip(&cells) {
            c.push_str(&format!("BT /F1 6 Tf {} {y} Td ({t}) Tj ET\n", x + 2.0));
        }
    }
    for (x, t) in xs.iter().zip(&header) {
        c.push_str(&format!("BT /F1 6 Tf {} 546 Td ({t}) Tj ET\n", x + 2.0));
    }
    one_page(&c)
}

#[test]
fn test_a_wide_ruled_table_below_a_small_table_is_found() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 2, "{tables:?}");
    let wide = tables.iter().max_by_key(|t| t.col_count).unwrap();
    assert_eq!(wide.col_count, 18, "{wide:?}");
    assert_eq!(wide.rows.len(), 4, "{wide:?}");
}

#[test]
fn test_a_wide_ruled_table_below_a_small_table_is_written_as_a_table() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    let wide_rows = md
        .lines()
        .filter(|l| l.starts_with('|') && l.contains("M12"))
        .count();
    assert_eq!(wide_rows, 1, "{md}");
    assert!(
        md.lines()
            .any(|l| l.starts_with('|') && l.contains("Alpha")),
        "{md}"
    );
}
