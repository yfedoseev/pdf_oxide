//! Runs painted over one another are read as the separate runs they are:
//! two labels drawn from nearly one origin over the same extent are two
//! lines, not one word; a footer stamped over another is read whole before
//! the other begins; the relation sign of a displayed fraction is not glued
//! to the denominator drawn after it and to its left. A small kerned overlap
//! inside a word still joins it, and two runs side by side on one baseline
//! still share a line. All text is invented.

mod common;

use common::run_page;

use pdf_oxide::PdfDocument;

fn text(rows: &str) -> String {
    run_page::read(rows, "text")
}

/// The trimmed text of each span in reading order.
fn span_order(rows: &str) -> Vec<String> {
    PdfDocument::from_bytes(run_page::pdf(rows))
        .expect("open")
        .extract_spans(0)
        .expect("spans")
        .into_iter()
        .map(|s| s.text.trim().to_string())
        .filter(|t| !t.is_empty())
        .collect()
}

fn at(order: &[String], word: &str) -> usize {
    order
        .iter()
        .position(|t| t.contains(word))
        .unwrap_or_else(|| panic!("{word} is read: {order:?}"))
}

#[test]
fn test_two_labels_drawn_from_nearly_one_origin_are_not_one_word() {
    let out = text(
        "R0\t9\t100\t250\t300.0009\thighest
R0\t9\t100\t250.9\t300\tlowest
",
    );
    assert!(!out.contains("highestlowest") && !out.contains("lowesthighest"), "{out:?}");
    assert!(out.contains("highest") && out.contains("lowest"), "{out:?}");
}

#[test]
fn test_a_small_kerned_overlap_inside_a_word_joins_it() {
    // "Wind" at 10 pt ends at about 122.8; "mill" starts at 122.
    let out = text(
        "R0\t10\t100\t100\t700\tWind
R0\t10\t100\t122\t700\tmill
",
    );
    assert!(out.contains("Windmill"), "{out:?}");
}

#[test]
fn test_a_footer_stamped_over_another_is_read_whole_before_it() {
    let order = span_order(
        "R0\t7\t100\t200\t500\tNorth
R0\t7\t100\t280\t500\tGate
R1\t9\t100\t203.5\t498.2\tSouth
R1\t9\t100\t330\t498.2\tBridge
",
    );
    let (north, gate) = (at(&order, "North"), at(&order, "Gate"));
    let (south, bridge) = (at(&order, "South"), at(&order, "Bridge"));
    assert!(gate < south, "one footer is read whole before the other: {order:?}");
    assert!(north < gate && south < bridge, "each footer keeps its order: {order:?}");
}

#[test]
fn test_two_runs_side_by_side_on_one_baseline_read_left_to_right() {
    let order = span_order(
        "R0\t9\t100\t300\t500\tSouth
R1\t9\t100\t100\t500\tNorth
",
    );
    assert!(at(&order, "North") < at(&order, "South"), "{order:?}");
}

/// A displayed fraction: a bar, the numerator and a small index over it,
/// the relation sign to its right at mid-height, and the denominator drawn
/// last, under the bar and left of the sign.
const FRACTION: &str = "\
re\t200\t600\t14\t0.4
R0\t8\t100\t200\t601.5\tdy
R0\t6\t100\t209.5\t601.5\t2
R0\t12\t100\t218\t598.5\t=
R0\t8\t100\t203\t590\tdx
";

#[test]
fn test_a_relation_sign_is_not_glued_to_the_denominator_drawn_after_it() {
    let out = text(FRACTION);
    assert!(!out.contains("=dx"), "{out:?}");
    assert!(out.contains('=') && out.contains("dx") && out.contains("dy"), "{out:?}");
}

#[test]
fn test_a_denominator_two_ems_back_from_its_sign_is_kept() {
    let out = text(
        "R0\t12\t100\t150\t400\t=
R0\t12\t100\t135\t394\tdt
",
    );
    assert!(out.contains('=') && out.contains("dt"), "{out:?}");
}
