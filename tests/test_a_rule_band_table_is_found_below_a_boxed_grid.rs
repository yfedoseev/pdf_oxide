//! A table ruled with horizontal rules only (a top rule, a rule under the
//! header and a bottom rule, no verticals) is found whatever else is on the
//! page: a closed grid table elsewhere, or a framed box, does not hide it.
//!
//! Page one: the rule-band table alone, four rows of three columns. Page
//! two: the same table, with a closed 3x3 grid table 180 pt above it. Page
//! three: the same table, with an empty framed box (a figure frame) 160 pt
//! above it. Expected: the rule-band table from the rule-based detectors
//! (`text_fallback: false`) on every page, so two tables on page two and one
//! on pages one and three; and the markdown shows the rule-band table's rows
//! as table rows on each.
//!
//! ISO 32000-1:2008 §8.5.3.1 (stroked paths draw the rules) and §14.8.4.3.4
//! (a table is rows of cells). Rules that do not touch or cross form
//! separate tables.

mod common;

use common::one_page;
use pdf_oxide::structure::spatial_table_detector::TableDetectionConfig;
use pdf_oxide::PdfDocument;

const BAND: [[&str; 3]; 4] = [
    ["Model", "Score", "Time"],
    ["Alpha", "0.91", "12"],
    ["Beta", "0.87", "15"],
    ["Gamma", "0.78", "9"],
];
const BAND_XS: [f32; 3] = [100.0, 260.0, 400.0];

fn rule_band(c: &mut String) {
    c.push_str("0.8 w 90 400 m 500 400 l S\n");
    c.push_str("0.3 w 90 380 m 500 380 l S\n");
    c.push_str("0.8 w 90 310 m 500 310 l S\n");
    for (k, row) in BAND.iter().enumerate() {
        let y = if k == 0 {
            386.0
        } else {
            384.0 - 22.0 * k as f32
        };
        for (x, t) in BAND_XS.iter().zip(row) {
            c.push_str(&format!("BT /F1 10 Tf {x} {y} Td ({t}) Tj ET\n"));
        }
    }
}

fn grid_above(c: &mut String) {
    c.push_str("0.5 w\n");
    for k in 0..4 {
        let y = 640.0 - 20.0 * k as f32;
        c.push_str(&format!("90 {y} m 390 {y} l S\n"));
        let x = 90.0 + 100.0 * k as f32;
        c.push_str(&format!("{x} 640 m {x} 580 l S\n"));
    }
    let cells = [
        ["Code", "Shelf", "Owner"],
        ["K1", "Upper", "Stores"],
        ["K2", "Lower", "Office"],
    ];
    for (r, row) in cells.iter().enumerate() {
        let y = 640.0 - 20.0 * (r + 1) as f32 + 6.0;
        for (i, t) in row.iter().enumerate() {
            let x = 94.0 + 100.0 * i as f32;
            c.push_str(&format!("BT /F1 9 Tf {x} {y} Td ({t}) Tj ET\n"));
        }
    }
}

fn page(above: &str) -> Vec<u8> {
    let mut c = String::new();
    match above {
        "grid" => grid_above(&mut c),
        "frame" => c.push_str("0.5 w 90 560 410 120 re S\n"),
        _ => {},
    }
    rule_band(&mut c);
    one_page(&c)
}

fn rules_only() -> TableDetectionConfig {
    TableDetectionConfig {
        text_fallback: false,
        ..Default::default()
    }
}

/// True when some table holds the rule-band table's rows: "Alpha" and its
/// score in one row.
fn holds_the_band(tables: &[pdf_oxide::structure::table_extractor::Table]) -> bool {
    tables.iter().any(|t| {
        t.rows.iter().any(|r| {
            let texts: Vec<&str> = r.cells.iter().map(|c| c.text.trim()).collect();
            texts.contains(&"Alpha") && texts.contains(&"0.91")
        })
    })
}

fn markdown_has_band_row(md: &str) -> bool {
    md.lines()
        .any(|l| l.trim_start().starts_with('|') && l.contains("Alpha") && l.contains("0.91"))
}

#[test]
fn test_the_rule_band_table_alone_is_found() {
    let doc = PdfDocument::from_bytes(page("none")).unwrap();
    let tables = doc.extract_tables_with_config(0, rules_only()).unwrap();
    assert_eq!(tables.len(), 1, "{tables:?}");
    assert!(holds_the_band(&tables), "{tables:?}");
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    assert!(markdown_has_band_row(&md), "markdown: {md}");
}

#[test]
fn test_the_rule_band_table_is_found_below_a_grid_table() {
    let doc = PdfDocument::from_bytes(page("grid")).unwrap();
    let tables = doc.extract_tables_with_config(0, rules_only()).unwrap();
    assert_eq!(tables.len(), 2, "{tables:?}");
    assert!(holds_the_band(&tables), "{tables:?}");
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    assert!(markdown_has_band_row(&md), "markdown: {md}");
}

#[test]
fn test_the_rule_band_table_is_found_below_a_framed_box() {
    let doc = PdfDocument::from_bytes(page("frame")).unwrap();
    let tables = doc.extract_tables_with_config(0, rules_only()).unwrap();
    assert_eq!(tables.len(), 1, "{tables:?}");
    assert!(holds_the_band(&tables), "{tables:?}");
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    assert!(markdown_has_band_row(&md), "markdown: {md}");
}
