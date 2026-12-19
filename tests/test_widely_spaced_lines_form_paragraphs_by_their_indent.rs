//! Lines set at a wide pitch are one paragraph, and an indented first line
//! opens the next one.
//!
//! Double-spaced text (12 pt on a 24 pt pitch) and a scan's text layer both
//! put every line more than one and a half font sizes below the one before.
//! The line pitch of the page is the page's own measure: a gap of that size is
//! a wrapped line, not a paragraph break. Where a paragraph is marked only by
//! its indented first line, the indent opens it.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

/// Three paragraphs of three lines each, 12 pt on a 24 pt pitch, left margin
/// 72, the first line of each paragraph indented 36 pt, no extra gap.
fn page() -> Vec<u8> {
    let paragraphs = [
        [
            "First paragraph opens here and runs on to the end of this line and",
            "carries over onto a second line of the same paragraph before it",
            "ends on a third and last short line.",
        ],
        [
            "Second paragraph starts with an indented line which has some more",
            "words so that it fills the width of the measure and then wraps to",
            "a closing line.",
        ],
        [
            "Third paragraph begins likewise with an indent and goes on for a",
            "while across the page in order to wrap once more before the",
            "final line.",
        ],
    ];
    let mut content = String::new();
    let mut y = 700;
    for para in &paragraphs {
        for (k, line) in para.iter().enumerate() {
            let x = if k == 0 { 108 } else { 72 };
            content.push_str(&format!("BT /F1 12 Tf 1 0 0 1 {x} {y} Tm ({line}) Tj ET "));
            y -= 24;
        }
    }
    one_page(&content)
}

fn blocks(s: &str) -> Vec<String> {
    s.split("\n\n")
        .map(|b| b.trim().to_string())
        .filter(|b| !b.is_empty())
        .collect()
}

#[test]
fn test_widely_spaced_lines_form_paragraphs_by_their_indent() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    let b = blocks(&md);
    assert_eq!(b.len(), 3, "three paragraphs expected: {md:?}");
    assert!(
        b[0].starts_with("First paragraph") && b[0].contains("last short line"),
        "{md:?}"
    );
    assert!(b[1].starts_with("Second paragraph") && b[1].contains("closing line"), "{md:?}");
    assert!(b[2].starts_with("Third paragraph") && b[2].contains("final line"), "{md:?}");
    let html = doc.to_html(0, &Default::default()).unwrap();
    assert_eq!(html.matches("<p>").count(), 3, "three <p>: {html}");
    let text = doc.to_plain_text(0, &Default::default()).unwrap();
    assert_eq!(blocks(&text).len(), 3, "three blocks in plain text: {text:?}");
}

#[test]
fn test_widely_spaced_lines_that_end_a_sentence_short_open_the_next_paragraph() {
    // Items at a 24 pt pitch with no indent: a line that ends a sentence well
    // short of the right edge ends its paragraph; the wrapped ones join.
    let lines = [
        ("Item one runs across the whole width of the measure of this page and wraps", 72),
        ("onto a second line that ends its sentence here.", 72),
        ("Item two is a short single line.", 72),
        (
            "Item three runs across the whole width of the measure of this page and wraps",
            72,
        ),
        ("onto a second line that ends it there.", 72),
        (
            "Closing words fill the measure of the page for the last line of the page here ok",
            72,
        ),
    ];
    let mut content = String::new();
    for (k, (line, x)) in lines.iter().enumerate() {
        let y = 700 - 24 * k as i32;
        content.push_str(&format!("BT /F1 12 Tf 1 0 0 1 {x} {y} Tm ({line}) Tj ET "));
    }
    let doc = PdfDocument::from_bytes(one_page(&content)).expect("open");
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    let b = blocks(&md);
    assert_eq!(b.len(), 4, "four paragraphs expected: {md:?}");
    assert!(b[0].contains("Item one") && b[0].contains("ends its sentence here"), "{md:?}");
    assert!(b[1].starts_with("Item two"), "{md:?}");
}

#[test]
fn test_a_short_line_on_a_widely_spaced_page_ends_its_paragraph() {
    let lines = [
        "A paragraph of full width that runs across the measure of the page and wraps",
        "onto a second line which also runs across the measure of the page and ends",
        "Further reading:",
        "A second paragraph of full width that runs across the measure of this page and",
        "onto a closing line.",
    ];
    let mut content = String::new();
    for (k, line) in lines.iter().enumerate() {
        let y = 700 - 24 * k as i32;
        content.push_str(&format!("BT /F1 12 Tf 1 0 0 1 72 {y} Tm ({line}) Tj ET "));
    }
    // Two more full-width lines so the page's right edge is well established.
    for k in 0..3 {
        let y = 700 - 24 * (lines.len() + k) as i32;
        content.push_str(&format!(
            "BT /F1 12 Tf 1 0 0 1 72 {y} Tm (Another full line of running text that fills the measure of the page here) Tj ET "
        ));
    }
    let doc = PdfDocument::from_bytes(one_page(&content)).expect("open");
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    let b = blocks(&md);
    // A short line ends its paragraph: what follows it opens the next one.
    let label = b
        .iter()
        .find(|x| x.contains("Further reading:"))
        .expect("label");
    assert!(
        !label.contains("A second paragraph"),
        "the label ran into the next paragraph: {md:?}"
    );
}

#[test]
fn test_items_set_in_from_wrapped_lines_at_the_margin_open_paragraphs() {
    // Items whose first line is set in 21 pt and whose wrapped line starts at
    // the page margin: the margin is the wrapped lines', the items are marked
    // by their indent.
    let lines = [
        (
            111,
            "Item one is set in from the margin and runs across the whole width of the page",
        ),
        (90, "and its wrapped line sits at the margin and ends its sentence here."),
        (
            111,
            "Item two is set in from the margin and runs across the whole width of the page",
        ),
        (90, "and its wrapped line sits at the margin and ends its sentence here."),
        (
            111,
            "Item three is set in from the margin and runs across the whole width of the page",
        ),
        (90, "and its wrapped line sits at the margin and ends its sentence here."),
        (
            111,
            "Item four is set in from the margin and runs across the whole width of the page",
        ),
        (90, "and its wrapped line sits at the margin and ends its sentence here."),
    ];
    let mut content = String::new();
    for (k, (x, line)) in lines.iter().enumerate() {
        let y = 700 - 24 * k as i32;
        content.push_str(&format!("BT /F1 10.5 Tf 1 0 0 1 {x} {y} Tm ({line}) Tj ET "));
    }
    let doc = PdfDocument::from_bytes(one_page(&content)).expect("open");
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    assert_eq!(blocks(&md).len(), 4, "four items expected: {md:?}");
}
