//! The labels of a scatter chart, set where the data put them, are not the
//! cells of a table.
//!
//! The page: a title, four quadrant captions in two columns and two rows, and
//! nine product labels of a smaller size scattered between the rows. A grid
//! found over the captions gathered the scattered labels into one cell, so
//! the Markdown was a two-by-two table whose cells held mixed labels.

mod common;

use common::one_page;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    // The chart's frame and its two axes cross at the middle.
    let mut c =
        String::from("1 w 20 430 340 330 re S\n190 430 m 190 760 l S\n20 590 m 360 590 l S\n");
    let mut put = |size: u32, x: f32, y: f32, t: &str| {
        c.push_str(&format!("BT /F1 {size} Tf {x} {y} Td ({t}) Tj ET\n"));
    };
    put(15, 53.0, 767.0, "Reach and Engagement of Several Products");
    put(12, 79.0, 739.5, "Promote More");
    put(12, 246.0, 739.5, "Expand Features");
    put(9, 307.0, 694.0, "Product Alpha");
    put(9, 235.0, 678.0, "Product Beta");
    put(9, 283.0, 662.0, "Product Gamma");
    put(9, 210.0, 646.0, "Product Delta");
    put(9, 262.0, 630.0, "Product Epsilon");
    put(9, 165.0, 615.0, "Our Own Product");
    put(9, 252.0, 615.0, "Product Zeta");
    put(9, 204.0, 599.0, "Product Eta");
    put(12, 84.0, 580.5, "Re-evaluate");
    put(12, 234.0, 580.5, "Improve Engagement");
    put(12, 29.0, 417.0, "Low Reach");
    put(12, 203.0, 417.0, "High Reach");
    one_page(&c)
}

#[test]
fn test_labels_scattered_over_a_chart_are_not_a_markdown_table() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(!md.lines().any(|l| l.trim_start().starts_with('|')), "{md}");
    for label in [
        "Product Alpha",
        "Product Beta",
        "Product Eta",
        "Promote More",
        "Improve Engagement",
    ] {
        assert!(md.contains(label), "{label} missing:\n{md}");
    }
}
