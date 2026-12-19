//! The numbers along a plot's axes and the legend inside its frame are
//! figure furniture, not table cells, and the caption under the plot is not
//! pulled into one.
//!
//! Page: a framed plot (200 x 200 pt), y tick labels right-aligned left of the
//! frame (0 to 80 in steps of 10), x tick labels under it (1, 16, 32, 48, 64),
//! a legend of three line swatches with labels inside the frame, a polyline,
//! and the caption "Figure 1: A synthetic plot." under the labels. Expected:
//! no table from `extract_tables`, no table row in the markdown, and the
//! caption written as a line of text.
//!
//! ISO 32000-1:2008 §8.5.3 (the frame, ticks and polyline are stroked paths
//! drawn with the labels), §14.8.4.3.4 (a table is cells standing in rows
//! and columns of a grid of content, not labels along a drawn axis).

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

fn text(c: &mut String, x: f32, y: f32, size: f32, t: &str) {
    c.push_str(&format!("BT /F1 {size} Tf {x} {y} Td ({t}) Tj ET\n"));
}

fn page() -> Vec<u8> {
    let mut c = String::new();
    c.push_str("0.8 w 120 400 200 200 re S\n");
    for (k, label) in ["0", "10", "20", "30", "40", "50", "60", "70", "80"]
        .iter()
        .enumerate()
    {
        let y = 400.0 + 25.0 * k as f32;
        c.push_str(&format!("114 {y} m 120 {y} l S\n"));
        text(&mut c, 108.0 - 5.0 * label.len() as f32, y - 3.0, 8.0, label);
    }
    for (k, label) in ["1", "16", "32", "48", "64"].iter().enumerate() {
        let x = 120.0 + 50.0 * k as f32;
        c.push_str(&format!("{x} 400 m {x} 394 l S\n"));
        text(&mut c, x - 2.0 * label.len() as f32, 384.0, 8.0, label);
    }
    for (k, label) in ["Series one", "Series two", "Series three"]
        .iter()
        .enumerate()
    {
        let y = 560.0 - 15.0 * k as f32;
        c.push_str(&format!("130 {y} m 150 {y} l S\n"));
        text(&mut c, 155.0, y - 3.0, 8.0, label);
    }
    c.push_str("1 w 120 420 m 170 480 l 220 450 l 270 540 l 320 500 l S\n");
    text(&mut c, 160.0, 350.0, 9.0, "Figure 1: A synthetic plot.");
    one_page(&c)
}

#[test]
fn test_a_framed_plot_with_ticks_and_a_legend_has_no_table() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert!(tables.is_empty(), "{tables:?}");
}

#[test]
fn test_the_caption_under_a_plot_is_text_and_the_ticks_are_not_rows() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    assert!(!md.lines().any(|l| l.starts_with('|')), "{md}");
    assert!(
        md.lines()
            .any(|l| l.contains("Figure 1: A synthetic plot.")),
        "{md}"
    );
}
