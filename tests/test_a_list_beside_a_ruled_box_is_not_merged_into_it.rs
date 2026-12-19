//! A list set beside a ruled box is not merged into the box's table.
//!
//! A wider table read from the page's text replaces the ruled tables it is
//! made of — a table whose last columns are ruled reads as one table — but
//! only when the ruled rows go on along its rows. An invoice sets its list
//! of appointments, unruled, beside a ruled box of totals; read from text
//! the two make one wide grid, the box inside it, and the list's rows and
//! the box's rows were run together into one table.
//! The page: four appointments of four fields on the left, unruled; to
//! their right a ruled box of five totals, each a label and an amount, on
//! rows of their own.
//! Expected: no Markdown table row holds both an appointment and a total.
//! The same holds when the list is set at the box's leading, each of its
//! lines level with a row of the box: the list stands far further from the
//! box than its own columns stand from each other, and is a list beside it.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const VISITS: [[&str; 4]; 4] = [
    ["Anna", "Check-up", "May 12", "12:00"],
    ["Boris", "Cleaning", "May 22", "09:30"],
    ["Clara", "Filling", "May 29", "14:15"],
    ["Dmitri", "Recall", "Oct 23", "18:00"],
];
const TOTALS: [(&str, &str); 5] = [
    ("Total Charges", "640.00"),
    ("Total Credits", "640.00"),
    ("Bill Total", "640.00"),
    ("Insurance", "0.00"),
    ("Balance", "0.00"),
];

/// The page: the list's header line at `head`, its first visit at `first`
/// and the visits `leading` apart.
fn page(head: f32, first: f32, leading: f32) -> Vec<u8> {
    let mut c = String::from("0.5 w\n");
    let cols = [40.0f32, 110.0, 190.0, 250.0];
    for (x, h) in cols.iter().zip(["Patient", "Reason", "Date", "Time"]) {
        c.push_str(&format!("BT /F1 8 Tf {x} {head} Td ({h}) Tj ET\n"));
    }
    for (k, visit) in VISITS.iter().enumerate() {
        let y = first - leading * k as f32;
        for (x, t) in cols.iter().zip(visit.iter()) {
            c.push_str(&format!("BT /F1 8 Tf {x} {y} Td ({t}) Tj ET\n"));
        }
    }
    // The ruled box of totals, its rows 13 pt apart from 650 down.
    let (left, mid, right, top) = (380.0f32, 470.0f32, 540.0f32, 656.0f32);
    for k in 0..=TOTALS.len() {
        let y = top - 13.0 * k as f32;
        c.push_str(&format!("{left} {y} m {right} {y} l S\n"));
    }
    let bottom = top - 13.0 * TOTALS.len() as f32;
    for x in [left, mid, right] {
        c.push_str(&format!("{x} {bottom} m {x} {top} l S\n"));
    }
    for (k, (label, amount)) in TOTALS.iter().enumerate() {
        let y = top - 13.0 * (k + 1) as f32 + 3.5;
        c.push_str(&format!("BT /F1 8 Tf 384 {y} Td ({label}) Tj ET\n"));
        c.push_str(&format!("BT /F1 8 Tf 476 {y} Td ({amount}) Tj ET\n"));
    }
    common::one_page(&c)
}

/// No Markdown table row holds both a visit and a total, and every total
/// is kept.
fn assert_apart(pdf: Vec<u8>) {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    for line in md.lines().filter(|l| l.starts_with('|')) {
        let visit = VISITS.iter().any(|v| line.contains(v[0]));
        let total = TOTALS.iter().any(|(label, _)| line.contains(label));
        assert!(!(visit && total), "a visit and a total share a row: `{line}` in {md}");
    }
    for (label, _) in TOTALS {
        assert!(md.contains(label), "{label} is kept: {md}");
    }
}

#[test]
fn test_a_list_beside_a_ruled_box_is_not_merged_into_its_table() {
    assert_apart(page(640.0, 624.0, 18.0));
}

#[test]
fn test_a_list_at_the_leading_of_a_ruled_box_beside_it_is_not_merged() {
    // The box's rows have their baselines at 646.5 and 13 pt apart.
    assert_apart(page(646.5, 633.5, 13.0));
}
