//! Three lines of prose whose words happen to line up are not a table.
//!
//! A page carrying three short lines — an editor's evaluation stamp, each
//! line one `Tj` — has no ruling, so the converters' text-only spatial
//! fallback runs. It works on word spans, and with every line starting at
//! the same x the second and third words of the three lines fall into the
//! same x bands. The detector read that as a 3 × 3 grid, and both `.md` and
//! `.html` printed `| Copyright | (c) by | Foxit Software Company, 2004 |`
//! where `.text` and every reference engine print three lines.
//!
//! What separates the two shapes is the gap between one cell and the next
//! on a row. Here every such gap is the word space inside a single run — a
//! quarter of an em in Helvetica — and a word space joins the words either
//! side of it into one phrase; it does not divide two cells. A table with
//! cells in the same places but a column gutter between them is still a
//! table, which is the control below.

mod common;

use pdf_oxide::PdfDocument;

fn line(y: f32, text: &str) -> String {
    format!("BT /F1 10 Tf 1 0 0 1 300 {y} Tm ({text}) Tj ET\n")
}

fn cell(x: f32, y: f32, text: &str) -> String {
    format!("BT /F1 10 Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
}

/// The stamp: three lines, one run each, words separated by one space.
fn stamp() -> Vec<u8> {
    let mut c = String::new();
    c.push_str(&line(680.0, "Edited by Foxit PDF Editor"));
    c.push_str(&line(669.0, "Copyright \\(c\\) by Foxit Software Company, 2004"));
    c.push_str(&line(659.0, "For Evaluation Only."));
    common::one_page(&c)
}

/// The same nine phrases as separate runs with a 30 pt gutter between
/// columns — a grid by any reading.
fn gridded() -> Vec<u8> {
    let rows = [
        ["Edited", "by Foxit", "PDF Editor"],
        ["Copyright", "(c) by", "Foxit Software Company, 2004"],
        ["For", "Evaluation", "Only."],
    ];
    let xs = [300.0, 380.0, 460.0];
    let mut c = String::new();
    for (r, row) in rows.iter().enumerate() {
        let y = 680.0 - 11.0 * r as f32;
        for (x, text) in xs.iter().zip(row) {
            c.push_str(&cell(*x, y, &text.replace('(', "\\(").replace(')', "\\)")));
        }
    }
    common::one_page(&c)
}

#[test]
fn test_prose_lines_with_aligned_words_are_not_a_markdown_table() {
    let doc = PdfDocument::from_bytes(stamp()).expect("open");
    let md = doc.to_markdown(0, &Default::default()).expect("markdown");
    assert!(
        !md.lines().any(|l| l.trim_start().starts_with('|')),
        "three prose lines became a table:\n{md}"
    );
    assert!(md.contains("Copyright (c) by Foxit Software Company, 2004"), "{md}");
}

#[test]
fn test_prose_lines_with_aligned_words_are_not_an_html_table() {
    let doc = PdfDocument::from_bytes(stamp()).expect("open");
    let html = doc.to_html(0, &Default::default()).expect("html");
    assert!(!html.contains("<table"), "three prose lines became a table:\n{html}");
    assert!(html.contains("Edited by Foxit PDF Editor"), "{html}");
}

#[test]
fn test_the_same_phrases_across_a_gutter_are_still_a_table() {
    let doc = PdfDocument::from_bytes(gridded()).expect("open");
    let md = doc.to_markdown(0, &Default::default()).expect("markdown");
    assert!(
        md.lines().any(|l| l.starts_with("| Copyright")),
        "a three-column grid with 30 pt gutters lost its table:\n{md}"
    );
}
