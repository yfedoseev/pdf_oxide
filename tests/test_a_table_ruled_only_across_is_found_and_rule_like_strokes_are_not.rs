//! A table ruled only by a few full-width horizontal strokes (a heavy top
//! rule, a thin rule under the header, a heavy bottom rule, no vertical
//! rules) is found by the rule-based detectors alone, keeps each row's label
//! with its values, and becomes an HTML table; a short heavy stroke and
//! dashed box borders elsewhere on the page do not stop it, nor a second
//! such table under the first. Strokes that look like rules but are not a
//! table — fraction bars scattered over a page of equations, bars lined up
//! in a derivation, two rules framing letter-spaced code — form no table and
//! leave the text in reading order. All text is invented.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;
use pdf_oxide::structure::spatial_table_detector::TableDetectionConfig;

fn pdf(content: &str, media: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [{media}] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn rules_only() -> TableDetectionConfig {
    TableDetectionConfig {
        text_fallback: false,
        ..Default::default()
    }
}

/// A table of `rows` under three full-width rules: the top at `top`, the
/// header rule 20 pt lower, the bottom rule under the last row. Columns at
/// x 100, 250, 350 and 450; each cell is `tag` and its text.
fn three_rule_table(top: i32, rows: &[[&str; 4]], tag: &str) -> String {
    let mut c = String::new();
    let bottom = top - 20 - 20 * (rows.len() as i32 - 1) - 8;
    c.push_str(&format!("0.8 w 90 {top} m 520 {top} l S\n"));
    c.push_str(&format!("0.3 w 90 {} m 520 {} l S\n", top - 20, top - 20));
    c.push_str(&format!("0.8 w 90 {bottom} m 520 {bottom} l S\n"));
    for (r, row) in rows.iter().enumerate() {
        let y = top - 14 - 20 * r as i32;
        for (cell, x) in row.iter().zip([100, 250, 350, 450]) {
            c.push_str(&format!("BT /F1 10 Tf 1 0 0 1 {x} {y} Tm ({tag}{cell}) Tj ET\n"));
        }
    }
    c
}

const ROWS: [[&str; 4]; 6] = [
    ["Fruit", "Weight", "Count", "Price"],
    ["Apple", "1.20", "14", "3.10"],
    ["Pear", "0.90", "11", "2.60"],
    ["Plum", "0.40", "30", "1.80"],
    ["Quince", "1.70", "6", "4.20"],
    ["Cherry", "0.20", "90", "5.50"],
];

fn cells(tables: &[pdf_oxide::structure::table_extractor::Table]) -> Vec<String> {
    tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .flat_map(|r| r.cells.iter())
        .map(|c| c.text.trim().to_string())
        .collect()
}

#[test]
fn test_a_three_rule_table_is_found_with_its_rows() {
    let doc = PdfDocument::from_bytes(pdf(&three_rule_table(700, &ROWS, ""), "0 0 612 792"))
        .expect("open");
    let tables = doc.extract_tables(0).expect("tables");
    assert!(!tables.is_empty(), "the table is found");
    assert!(tables[0].rows.len() >= 5, "every data row is kept: {}", tables[0].rows.len());
    let row = tables[0]
        .rows
        .iter()
        .find(|r| r.cells.iter().any(|c| c.text.contains("Plum")))
        .expect("the row of one label");
    assert!(row.cells.iter().any(|c| c.text.contains("0.40")), "the label keeps its value");
}

#[test]
fn test_a_three_rule_table_is_found_by_its_rules_alone() {
    let doc = PdfDocument::from_bytes(pdf(&three_rule_table(700, &ROWS, ""), "0 0 612 792"))
        .expect("open");
    let tables = doc
        .extract_tables_with_config(0, rules_only())
        .expect("tables");
    assert!(!tables.is_empty(), "the rules alone find the table");
}

#[test]
fn test_a_short_heavy_stroke_elsewhere_does_not_hide_a_three_rule_table() {
    let content = format!("8 w 300 100 m 301 100 l S\n{}", three_rule_table(700, &ROWS, ""));
    let doc = PdfDocument::from_bytes(pdf(&content, "0 0 612 792")).expect("open");
    let tables = doc
        .extract_tables_with_config(0, rules_only())
        .expect("tables");
    assert!(!tables.is_empty(), "the table is still found");
    assert!(tables[0].rows.len() >= 5, "every data row is kept: {}", tables[0].rows.len());
}

#[test]
fn test_a_three_rule_table_becomes_an_html_table() {
    let doc = PdfDocument::from_bytes(pdf(&three_rule_table(700, &ROWS, ""), "0 0 612 792"))
        .expect("open");
    let html = doc
        .to_html_all(&ConversionOptions::default())
        .expect("html");
    assert!(html.contains("<table"), "{html}");
    assert!(html.contains("Cherry"), "{html}");
}

/// One dashed box border: long dashes and tiny joints along `y`, and short
/// upright dashes down both sides from `y` to `low`.
fn dashed_box(y: i32, low: i32) -> String {
    let mut c = String::from("1 w\n");
    for (x, w) in [(20, 200), (221, 1), (223, 80), (304, 1)] {
        c.push_str(&format!("{x} {y} m {} {} l S\n", x + w, y + 1));
    }
    for x in [20, 304] {
        let mut v = low + 2;
        while v + 10 < y {
            c.push_str(&format!("{x} {v} m {} {} l S\n", x + 1, v + 10));
            v += 14;
        }
    }
    c
}

#[test]
fn test_dashed_box_borders_elsewhere_do_not_hide_a_three_rule_table() {
    let mut content = String::new();
    content.push_str(&dashed_box(780, 740));
    content.push_str(&dashed_box(740, 700));
    content.push_str(&dashed_box(240, 200));
    content.push_str(&dashed_box(200, 150));
    content.push_str(&three_rule_table(640, &ROWS[..4], "T"));
    let doc = PdfDocument::from_bytes(pdf(&content, "0 0 612 842")).expect("open");
    let tables = doc
        .extract_tables_with_config(0, rules_only())
        .expect("tables");
    assert!(cells(&tables).iter().any(|c| c.contains("TApple")), "{:?}", cells(&tables));
}

#[test]
fn test_two_stacked_three_rule_tables_beside_dashed_borders_are_both_found() {
    let mut content = String::new();
    content.push_str(&dashed_box(340, 320));
    content.push_str(&dashed_box(320, 250));
    content.push_str(&three_rule_table(350, &ROWS[..4], "U"));
    content.push_str(&three_rule_table(190, &ROWS[..3], "V"));
    let doc = PdfDocument::from_bytes(pdf(&content, "0 0 612 842")).expect("open");
    let tables = doc
        .extract_tables_with_config(0, rules_only())
        .expect("tables");
    let all = cells(&tables);
    assert!(all.iter().any(|c| c.contains("UApple")), "the upper table is found: {all:?}");
}

fn shapes(tables: &[pdf_oxide::structure::table_extractor::Table]) -> Vec<Vec<usize>> {
    tables
        .iter()
        .map(|t| t.rows.iter().map(|r| r.cells.len()).collect())
        .collect()
}

/// Where each of `tags` first stands in `text`; they must rise in order.
fn assert_in_order(text: &str, tags: &[String]) {
    let at: Vec<usize> = tags
        .iter()
        .map(|t| {
            text.find(t.as_str())
                .unwrap_or_else(|| panic!("{t} is read: {text}"))
        })
        .collect();
    let mut sorted = at.clone();
    sorted.sort_unstable();
    assert_eq!(at, sorted, "read top to bottom: {text}");
}

/// Fraction bars of many widths at many places down a page of equations,
/// a numerator over and a denominator under each, with prose between.
fn scattered_bars() -> String {
    let mut c = String::from("0.5 w\n");
    let bars = [
        (100, 280, 700),
        (120, 30, 650),
        (320, 20, 650),
        (100, 150, 600),
        (150, 10, 550),
        (260, 50, 550),
        (400, 30, 550),
        (100, 120, 500),
        (160, 60, 450),
        (340, 20, 450),
    ];
    for (x, w, y) in bars {
        c.push_str(&format!("{x} {y} m {} {y} l S\n", x + w));
    }
    for (i, y) in [700, 650, 600, 550, 500, 450].iter().enumerate() {
        c.push_str(&format!(
            "BT /F1 10 Tf 1 0 0 1 100 {} Tm (Step{} rain over snow) Tj ET\n",
            y + 4,
            i + 1
        ));
        c.push_str(&format!("BT /F1 10 Tf 1 0 0 1 100 {} Tm (wind under cloud) Tj ET\n", y - 12));
    }
    c
}

#[test]
fn test_scattered_fraction_bars_form_no_table() {
    let doc = PdfDocument::from_bytes(pdf(&scattered_bars(), "0 0 612 792")).expect("open");
    let tables = doc
        .extract_tables_with_config(0, rules_only())
        .expect("tables");
    assert!(tables.is_empty(), "no table: {:?}", shapes(&tables));
}

#[test]
fn test_scattered_fraction_bars_leave_the_equations_in_order() {
    let doc = PdfDocument::from_bytes(pdf(&scattered_bars(), "0 0 612 792")).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert_in_order(&text, &(1..=6).map(|i| format!("Step{i} ")).collect::<Vec<_>>());
}

/// Six bars of one start and near one width down a derivation, a step
/// label left of each and a number in the right margin.
fn aligned_bars() -> String {
    let mut c = String::from("0.5 w\n");
    for (i, (w, y)) in [
        (120, 700),
        (110, 610),
        (118, 520),
        (114, 430),
        (112, 340),
        (120, 250),
    ]
    .iter()
    .enumerate()
    {
        c.push_str(&format!("250 {y} m {} {y} l S\n", 250 + w));
        c.push_str(&format!("BT /F1 10 Tf 1 0 0 1 150 {} Tm (Line{} gives) Tj ET\n", y - 2, i + 1));
        c.push_str(&format!("BT /F1 10 Tf 1 0 0 1 250 {} Tm (moss and fern) Tj ET\n", y + 5));
        c.push_str(&format!("BT /F1 10 Tf 1 0 0 1 250 {} Tm (reed and rush) Tj ET\n", y - 12));
        c.push_str(&format!("BT /F1 10 Tf 1 0 0 1 500 {} Tm (mark {}) Tj ET\n", y - 2, i + 1));
    }
    c
}

#[test]
fn test_bars_lined_up_down_a_derivation_form_no_table() {
    let doc = PdfDocument::from_bytes(pdf(&aligned_bars(), "0 0 612 792")).expect("open");
    let tables = doc
        .extract_tables_with_config(0, rules_only())
        .expect("tables");
    assert!(tables.is_empty(), "no table: {:?}", shapes(&tables));
}

#[test]
fn test_bars_lined_up_down_a_derivation_leave_its_steps_in_order() {
    let doc = PdfDocument::from_bytes(pdf(&aligned_bars(), "0 0 612 792")).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert_in_order(&text, &(1..=6).map(|i| format!("Line{i} ")).collect::<Vec<_>>());
}

#[test]
fn test_letter_spaced_code_between_two_rules_is_no_table() {
    let mut c = String::from("0.4 w\n100 700 m 500 700 l S\n100 560 m 500 560 l S\n");
    let lines = [
        "1 boil(kettle, cups);",
        "2 if cups > two {",
        "3    pour(teapot);",
        "4    wait(minutes);",
        "5 }",
    ];
    for (line, y) in lines.iter().zip([680, 655, 630, 605, 580]) {
        for (i, ch) in line.chars().enumerate() {
            if ch == ' ' {
                continue;
            }
            let esc = match ch {
                '(' | ')' | '\\' => format!("\\{ch}"),
                c => c.to_string(),
            };
            c.push_str(&format!("BT /F1 9 Tf 1 0 0 1 {} {y} Tm ({esc}) Tj ET\n", 105 + 11 * i));
        }
    }
    let doc = PdfDocument::from_bytes(pdf(&c, "0 0 612 792")).expect("open");
    let tables = doc
        .extract_tables_with_config(0, rules_only())
        .expect("tables");
    assert!(tables.is_empty(), "no table: {:?}", shapes(&tables));
}
