//! A page of many vertical rules groups its column dividers in time close
//! to proportional to its rules.
//!
//! Table detection groups the page's vertical rules by their extent: rules
//! of one extent are a table's column dividers. Each rule was compared with
//! every group made so far, the first whose ends were within 2 pt taking
//! it, so a page of V rules of different extents made V groups and V²/2
//! comparisons; the groups drawn a row at a time were then joined, each
//! comparison copying and sorting both groups' positions.
//!
//! The work is counted, not timed: the groups a rule is compared with.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

/// `rules` short vertical rules, each of its own extent, under a ruled box
/// that frames a line of text (a page whose rules frame no text is not
/// searched for tables at all).
fn page(rules: usize) -> Vec<u8> {
    let height = 160.0 + 3.0 * rules as f64;
    let mut content = String::from("0.5 w\n");
    let (top, bottom) = (height - 40.0, height - 80.0);
    content.push_str(&format!(
        "72 {top} m 540 {top} l S 72 {bottom} m 540 {bottom} l S 72 {bottom} m 72 {top} l S 540 {bottom} m 540 {top} l S\n"
    ));
    content.push_str(&format!(
        "BT /F1 9 Tf 80 {} Td (framed words of the page) Tj ET\n",
        bottom + 15.0
    ));
    for i in 0..rules {
        let (x, y) = (40.0 + (i % 50) as f64 * 10.0, 30.0 + 3.0 * i as f64);
        content.push_str(&format!("{x} {y} m {x} {} l S\n", y + 20.0));
    }
    common::sized_page(&content, (600.0, height), "", "", &[])
}

fn cost(rules: usize) -> usize {
    let doc = PdfDocument::from_bytes(page(rules)).expect("open");
    pdf_oxide::work::reset();
    let _ = doc.extract_tables(0).expect("tables");
    pdf_oxide::work::count(pdf_oxide::work::Work::DividerGroups)
}

#[test]
fn test_eight_times_the_vertical_rules_are_grouped_with_about_eight_times_the_work() {
    let (small, large) = (cost(250), cost(2_000));
    assert!(small > 0, "the grouping's work is counted");
    assert!(
        large <= 11 * small,
        "250 rules made {small} comparisons, 2,000 made {large}: {:.1}x",
        large as f64 / small as f64
    );
}
