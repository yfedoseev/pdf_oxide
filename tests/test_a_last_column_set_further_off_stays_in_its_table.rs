//! A table's last columns stay in it under a wide title.
//!
//! Text-table detection first splits the page into page columns at x-gaps
//! of 20 pt or more that have a paragraph-wide run on one side. A page
//! gutter has such a run beside it, level with the other side's text; a
//! title above a table is beside none of its rows.
//! A title set above the table, wide enough to span every gap but the last
//! two, left those the only gaps on the page, and they were taken for
//! gutters beside the title, though the title stands beside none of the
//! table's rows: the last two columns came out as a table of their own.
//! The page: a long title, a header row and five rows of a label, six
//! figures and a last value; a note under the table.
//! Expected: one Markdown table whose rows hold every value, the last
//! column's among them.
//! A running header set at the top right, above the last columns, reaches
//! above the title without standing level with it: it does not make the
//! gap beside the title a gutter either.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const COLUMNS: [f32; 8] = [54.0, 144.0, 201.6, 259.2, 316.8, 374.4, 424.8, 482.4];
const HEADER: [&str; 8] = ["Area", "FY22", "FY23", "FY24", "FY25", "Chg", "Plan", "Gap"];
const ROWS: [[&str; 8]; 5] = [
    [
        "Northern Ridges",
        "5,012",
        "5,210",
        "5,488",
        "5,612",
        "+2%",
        "5,600",
        "+12",
    ],
    [
        "Valley Sums",
        "1,840",
        "1,902",
        "1,975",
        "2,041",
        "+3%",
        "2,030",
        "+11",
    ],
    [
        "Lakeside Index",
        "240",
        "248",
        "256",
        "262",
        "+2%",
        "260",
        "+2",
    ],
    ["Coastal Total", "67", "70", "72", "75", "+4%", "74", "+1"],
    ["Island Counts", "12", "14", "13", "16", "+23%", "15", "+1"],
];

/// The page, with `extra` content drawn after the table.
fn page(extra: &str) -> Vec<u8> {
    // The title spans x 54 to 399, over every gap between the columns but
    // the last two.
    let mut c =
        String::from("BT /F1 18 Tf 54 720 Td (Annual Catalogue - Seasonal Summary Q2) Tj ET\n");
    for (x, h) in COLUMNS.iter().zip(HEADER) {
        c.push_str(&format!("BT /F1 11 Tf {x} 648 Td ({h}) Tj ET\n"));
    }
    for (k, row) in ROWS.iter().enumerate() {
        let y = 619.2 - 25.2 * k as f32;
        for (x, t) in COLUMNS.iter().zip(row) {
            c.push_str(&format!("BT /F1 11 Tf {x} {y} Td ({t}) Tj ET\n"));
        }
    }
    c.push_str("BT /F1 9 Tf 54 374.4 Td (Source: field counts, spring season.) Tj ET\n");
    c.push_str(extra);
    common::one_page(&c)
}

/// Every row of `ROWS` is a Markdown table row holding all its values.
fn assert_rows_whole(pdf: Vec<u8>) {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    for row in ROWS {
        let line = md
            .lines()
            .find(|l| l.starts_with('|') && l.contains(row[0]))
            .unwrap_or_else(|| panic!("`{}` is not a table row: {md}", row[0]));
        for v in &row[1..] {
            assert!(line.contains(v), "row `{}` lacks {v}: `{line}` in {md}", row[0]);
        }
    }
}

#[test]
fn test_a_last_column_set_further_off_stays_in_its_table() {
    assert_rows_whole(page(""));
}

#[test]
fn test_a_running_header_above_the_last_columns_makes_no_gutter() {
    // A running header over the "Plan" column, above the title's line.
    assert_rows_whole(page("BT /F1 9 Tf 428 770 Td (Page 3) Tj ET\n"));
}
