//! A ruled table in one column of a two-column page leaves the page read
//! column by column.
//!
//! The text surface takes a detected table's runs out of the flow before it
//! decides how the rest of the page reads. Measuring columns on what is left
//! made a right column that was mostly table look like a few stray lines
//! beside a full left column, and the page was then read in rows: each line
//! of the left column took the line of the right column beside it. The cells
//! are still on the page, so the question is asked of the whole page.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

const LEFT_X: f32 = 60.0;
const RIGHT_X: f32 = 322.0;
const MEASURE: f32 = 230.0;
const LEADING: f32 = 11.0;
const TOP: f32 = 720.0;

fn line(x: f32, y: f32, size: f32, text: &str) -> String {
    format!("BT /F1 {size} Tf 1 0 0 1 {x:.2} {y:.2} Tm ({text}) Tj ET ")
}

fn ruled_table(top: f32, rows: usize) -> String {
    let xs = [RIGHT_X, RIGHT_X + 110.0, RIGHT_X + MEASURE];
    let pitch = 12.0;
    let bottom = top - pitch * rows as f32;
    let mut s = String::from("0.5 w ");
    for x in xs {
        s += &format!("{x:.2} {bottom:.2} m {x:.2} {top:.2} l S ");
    }
    for r in 0..=rows {
        let y = top - pitch * r as f32;
        s += &format!("{:.2} {y:.2} m {:.2} {y:.2} l S ", xs[0], xs[2]);
    }
    for r in 0..rows {
        let y = top - pitch * (r as f32 + 1.0) + 3.5;
        s += &line(xs[0] + 4.0, y, 8.0, &format!("Part{r}"));
        s += &line(xs[1] + 4.0, y, 8.0, &format!("Case{r}"));
    }
    s
}

/// Lines of many lengths, so no one length stands out as a column of its own.
fn run_of_words(i: usize) -> String {
    "of word".repeat(1 + i % 5)
}

/// A title and a notice across the page, a long list on the left, and on the
/// right a few lines of prose over a table that fills the rest of the column.
fn page() -> Vec<u8> {
    let mut content = line(LEFT_X, 760.0, 14.0, "A title set across the whole of the page");
    for i in 0..26 {
        let y = TOP - i as f32 * LEADING;
        content += &line(LEFT_X, y, 9.0, &format!("Left item {i} {}", run_of_words(i)));
    }
    for i in 0..9 {
        let y = TOP - i as f32 * LEADING;
        content += &line(RIGHT_X, y, 9.0, &format!("Right sentence {i} {}", run_of_words(i)));
    }
    content += &ruled_table(TOP - 10.0 * LEADING, 22);
    // A figure under both columns, its caption centred across the gutter.
    content += &line(LEFT_X + 20.0, 300.0, 8.0, "Pin label one");
    content += &line(RIGHT_X + 20.0, 300.0, 8.0, "Pin label two");
    content += &line(260.0, 280.0, 9.0, "Figure caption centred");
    content += &line(
        LEFT_X,
        60.0,
        9.0,
        "A notice set across the whole of the page below both of the columns of the page",
    );
    one_page(&content)
}

#[test]
fn test_no_line_of_one_column_takes_a_line_of_the_other() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    for l in text.lines() {
        assert!(
            !(l.contains("Left item") && l.contains("Right sentence")),
            "a line holds both columns: {l:?}\n{text}"
        );
    }
}

#[test]
fn test_each_column_reads_through_before_the_next() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let last_left = text.find("Left item 25").expect("last left line");
    let first_right = text.find("Right sentence 0").expect("first right line");
    assert!(last_left < first_right, "the columns are read across each other:\n{text}");
}

#[test]
fn test_the_table_follows_the_prose_above_it_in_its_column() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let last_prose = text
        .find("Right sentence 8")
        .expect("the column's last line");
    let table = text.find("Part0").expect("the table's first cell");
    assert!(last_prose < table, "the table came before the prose above it:\n{text}");
}
