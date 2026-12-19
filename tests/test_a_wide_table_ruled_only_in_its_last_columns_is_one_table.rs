//! A wide table whose last columns are ruled reads as one table.
//!
//! A data sheet's packaging page sets one wide table — part, status,
//! material, package, pins, quantity, carrier and then three columns of
//! finish, rating and marking — and rules only the last three columns. The
//! ruled part was read as a table of its own; the table read from the
//! page's text, which holds every column, overlapped it and was dropped,
//! and a narrower text-read table beside the ruled part left a column out
//! of both.
//! The page: a header row and twelve rows of nine columns; the last two
//! columns boxed by rules, the others not.
//! Expected: one Markdown table whose rows hold every column's value.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const COLUMNS: [f32; 9] = [40.0, 100.0, 170.0, 240.0, 295.0, 325.0, 365.0, 430.0, 500.0];

fn row(k: usize) -> [String; 9] {
    [
        format!("PART-{k:02}"),
        "In production".into(),
        "Carbon steel".into(),
        "Small box".into(),
        format!("{}", 8 + k % 3 * 4),
        format!("{}", 25 + 100 * (k % 2)),
        "Paper tube".into(),
        format!("Finish {}", k % 3),
        format!("Mark {k:02}"),
    ]
}

fn page() -> Vec<u8> {
    let mut c = String::from("0.5 w\n");
    let header = [
        "Part", "Status", "Material", "Package", "Pins", "Qty", "Carrier", "Finish", "Marking",
    ];
    for (x, h) in COLUMNS.iter().zip(header) {
        c.push_str(&format!("BT /F1 8 Tf {x} 700 Td ({h}) Tj ET\n"));
    }
    for k in 0..12 {
        let y = 684.0 - 14.0 * k as f32;
        for (x, t) in COLUMNS.iter().zip(row(k)) {
            c.push_str(&format!("BT /F1 8 Tf {x} {y} Td ({t}) Tj ET\n"));
        }
    }
    // Rules round the last two columns only: the column rules and a rule
    // under each row.
    let (top, bottom) = (712.0f32, 684.0 - 14.0 * 11.0 - 6.0);
    for x in [425.0f32, 495.0, 532.0] {
        c.push_str(&format!("{x} {bottom} m {x} {top} l S\n"));
    }
    for k in 0..=13 {
        let y = top - 14.0 * k as f32;
        if y >= bottom {
            c.push_str(&format!("425 {y} m 532 {y} l S\n"));
        }
    }
    common::one_page(&c)
}

#[test]
fn test_a_wide_table_ruled_only_in_its_last_columns_is_one_table() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    for k in [0usize, 5, 11] {
        let r = row(k);
        let line = md
            .lines()
            .find(|l| l.starts_with('|') && l.contains(&r[0]))
            .unwrap_or_else(|| panic!("row {k} is not a table row: {md}"));
        // Each value whole in a cell of its own: a two-word value is not
        // split at its word space.
        for v in [&r[2], &r[3], &r[6], &r[7], &r[8]] {
            assert!(line.contains(&format!("| {v} |")), "row {k} lacks {v}: `{line}` in {md}");
        }
    }
}
