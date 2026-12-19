//! A paragraph whose lines are set a little larger than the page's most common
//! size is a paragraph, not a run of headings.
//!
//! Page: a paragraph of three lines in 12 pt beside a column of figures, each
//! figure its own 10 pt run. Counted in runs, the figures make 10 pt the page's
//! most common size, and the paragraph's lines stand a fifth over it.
//!
//! Expected: the paragraph's first lines are not written as headings. Each
//! goes on into the next line of the page, at its left edge, one line pitch
//! down, in the same size and weight: a sentence running on is a paragraph's
//! line. A title set alone at that size, with nothing of its size under it,
//! is still a heading.
//!
//! The decision is by layout (size, weight, position); untagged pages have
//! no heading structure of their own (ISO 32000-1:2008 §14.8.4 types an
//! element only where a structure tree is given).

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

const LINES: [&str; 3] = [
    "The count of filings sent to the office has risen fast.",
    "Over the past six years the filings grew by half, rising from",
    "three hundred a year to more than seven hundred a year now.",
];

/// The column of figures, then either the paragraph or a lone title over a
/// line of the figures' size.
fn page(paragraph: bool) -> Vec<u8> {
    let mut c = String::new();
    for k in 0..40 {
        let y = 740 - 14 * k;
        c += &format!("BT /F1 10 Tf 480 {y} Td ({}) Tj ET\n", 100 + 7 * k);
    }
    if paragraph {
        for (k, line) in LINES.iter().enumerate() {
            let y = 700 - 14 * k as i32;
            c += &format!("BT /F1 12 Tf 72 {y} Td ({line}) Tj ET\n");
        }
    } else {
        c += "BT /F1 12 Tf 72 700 Td (Filing Counts) Tj ET\n";
        c += "BT /F1 10 Tf 72 680 Td (The figures beside are counts of filings a year.) Tj ET\n";
    }
    one_page(&c)
}

fn markdown(paragraph: bool) -> String {
    let doc = PdfDocument::from_bytes(page(paragraph)).unwrap();
    doc.to_markdown(0, &Default::default()).unwrap()
}

#[test]
fn test_the_lines_of_a_paragraph_set_over_the_page_base_are_not_headings() {
    let md = markdown(true);
    assert!(md.contains("filings sent to the office"), "the paragraph is read: {md}");
    assert!(
        !md.lines().any(|l| l.starts_with('#')),
        "no line of the paragraph is a heading: {md}"
    );
}

#[test]
fn test_a_title_alone_at_that_size_is_still_a_heading() {
    let md = markdown(false);
    assert!(
        md.lines()
            .any(|l| l.starts_with('#') && l.contains("Filing Counts")),
        "the lone title is a heading: {md}"
    );
}
