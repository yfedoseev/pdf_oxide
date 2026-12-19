//! Table detection does not turn on fixed sizes that a real table can fall
//! outside of: a narrow rule-band table, an unruled CJK table with one long
//! description cell, and a ruled grid drawn with many separate strokes are
//! each a table.
//!
//! Page (narrow rules): a two-column table bounded by a top rule, a rule
//! under its header and a bottom rule, the rules 90 pt long; a control page
//! has the same text and rules 160 pt long. Expected from the rule-based
//! detectors (`text_fallback: false`): one table on each.
//!
//! Page (CJK): an unruled three-column table in a Type0 font, a header and
//! five rows, one description cell 16 ideographs long; a control page has
//! that cell 3 ideographs long. Expected from `extract_tables`: one table on
//! each.
//!
//! Page (many strokes): a closed grid of 14 columns and 27 rows, each cell
//! stroked as its own four segments (1512 paths), each cell holding a
//! number. Expected: one table from `extract_tables`, and the markdown
//! writes the grid's rows as table rows.
//!
//! ISO 32000-1:2008 §8.5.3 (stroked paths draw the rules, whatever their
//! length or count), §9.4.4 (runs placed by position), §14.8.4.3.4 (a table
//! is rows of cells, of any width or script).

mod common;

use common::one_page;
use common::scripts::{type0_page, Placed};
use pdf_oxide::structure::spatial_table_detector::TableDetectionConfig;
use pdf_oxide::PdfDocument;

const NARROW: [[&str; 2]; 4] = [
    ["Key", "Value"],
    ["Alpha", "1.2"],
    ["Beta", "3.4"],
    ["Gamma", "5.6"],
];

fn rule_band_page(right: f32) -> Vec<u8> {
    let mut c = String::new();
    c.push_str(&format!("0.8 w 100 700 m {right} 700 l S\n"));
    c.push_str(&format!("0.3 w 100 684 m {right} 684 l S\n"));
    c.push_str(&format!("0.8 w 100 622 m {right} 622 l S\n"));
    for (k, row) in NARROW.iter().enumerate() {
        let y = if k == 0 {
            689.0
        } else {
            688.0 - 18.0 * k as f32
        };
        for (x, t) in [103.0, 150.0].iter().zip(row) {
            c.push_str(&format!("BT /F1 8 Tf {x} {y} Td ({t}) Tj ET\n"));
        }
    }
    one_page(&c)
}

fn rules_only() -> TableDetectionConfig {
    TableDetectionConfig {
        text_fallback: false,
        ..Default::default()
    }
}

/// An unruled CJK table: parameter, value, description. `long` makes the
/// third row's description 16 ideographs.
fn cjk_page(long: bool) -> Vec<u8> {
    let third = if long {
        "工作范围内的典型数值在室温下测得"
    } else {
        "典型值"
    };
    let rows: [[&str; 3]; 6] = [
        ["参数", "数值", "说明"],
        ["电压", "3.3", "额定值"],
        ["电流", "1.5", "最大值"],
        ["温度", "25", third],
        ["频率", "50", "标称值"],
        ["功率", "10", "最小值"],
    ];
    let xs = [72.0, 160.0, 240.0];
    let mut runs = Vec::new();
    for (k, row) in rows.iter().enumerate() {
        let y = 700.0 - 18.0 * k as f32;
        for (x, t) in xs.iter().zip(row) {
            runs.push(Placed {
                x: *x,
                y,
                size: 10.0,
                text: t.to_string(),
            });
        }
    }
    type0_page(&runs, false)
}

const COLS: usize = 14;
const ROWS: usize = 27;

fn many_strokes_page() -> Vec<u8> {
    let (w, h, left, top) = (36.0, 20.0, 54.0, 740.0);
    let mut c = String::from("0.5 w\n");
    for r in 0..ROWS {
        for col in 0..COLS {
            let x0 = left + w * col as f32;
            let y1 = top - h * r as f32;
            let (x1, y0) = (x0 + w, y1 - h);
            c.push_str(&format!("{x0} {y1} m {x1} {y1} l S\n"));
            c.push_str(&format!("{x1} {y1} m {x1} {y0} l S\n"));
            c.push_str(&format!("{x1} {y0} m {x0} {y0} l S\n"));
            c.push_str(&format!("{x0} {y0} m {x0} {y1} l S\n"));
            let n = r * COLS + col + 1;
            c.push_str(&format!("BT /F1 7 Tf {} {} Td ({n}) Tj ET\n", x0 + 3.0, y0 + 6.0));
        }
    }
    one_page(&c)
}

#[test]
fn test_a_rule_band_table_with_rules_160_points_long_is_a_table() {
    let doc = PdfDocument::from_bytes(rule_band_page(260.0)).unwrap();
    let tables = doc.extract_tables_with_config(0, rules_only()).unwrap();
    assert_eq!(tables.len(), 1, "{tables:?}");
}

#[test]
fn test_a_rule_band_table_with_rules_90_points_long_is_a_table() {
    let doc = PdfDocument::from_bytes(rule_band_page(190.0)).unwrap();
    let tables = doc.extract_tables_with_config(0, rules_only()).unwrap();
    assert_eq!(tables.len(), 1, "{tables:?}");
}

#[test]
fn test_an_unruled_cjk_table_of_short_cells_is_a_table() {
    let doc = PdfDocument::from_bytes(cjk_page(false)).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 1, "{tables:?}");
}

#[test]
fn test_an_unruled_cjk_table_with_one_long_description_is_a_table() {
    let doc = PdfDocument::from_bytes(cjk_page(true)).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 1, "{tables:?}");
}

#[test]
fn test_a_grid_of_many_separate_strokes_is_a_table_on_every_surface() {
    let doc = PdfDocument::from_bytes(many_strokes_page()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 1, "table api found {} tables", tables.len());
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    let table_rows = md
        .lines()
        .filter(|l| l.trim_start().starts_with('|'))
        .count();
    assert!(table_rows >= ROWS, "markdown has {table_rows} table lines:\n{md}");
    let last = (ROWS * COLS).to_string();
    assert!(
        md.lines()
            .any(|l| l.trim_start().starts_with('|') && l.contains(&last)),
        "the last cell is in a markdown table row:\n{md}"
    );
}
