//! A line-end hyphen is closed against the next line of ITS OWN column, never
//! against a line of the column beside it, however the columns' baselines
//! meet: three dense columns at different line pitches.

mod common;

use common::text_pages::{line, text_pdf};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A column of `lines` at `pitch`, starting at `y`, in which every third line
/// breaks a word at a hyphen: the word is `stem-` then `tail` on the next line.
fn column(
    x: f32,
    y: f32,
    pitch: f32,
    tag: &str,
    stem: &str,
    tail: &str,
) -> Vec<common::text_pages::Line> {
    let mut out = Vec::new();
    for k in 0..12 {
        let text = match k % 3 {
            0 => format!("{tag}{k} the agency shall have the duty to {stem}-"),
            1 => format!("{tail} of the rules and to report on it"),
            _ => format!("{tag}{k} what was done in the last full year"),
        };
        out.push(line(x, y - pitch * k as f32, 8.5, &text));
    }
    out
}

#[test]
#[ignore = "open: columns set 0.7 em apart are not told from one line by hyphen_line_start (GUTTER_MIN_EM is 0.75 em), so the first hyphenated line of the page closes against the next column's line"]
fn test_a_hyphen_is_not_closed_across_the_columns_of_a_dense_page() {
    let mut page = Vec::new();
    page.extend(column(40.0, 740.0, 11.0, "A", "administra", "tion"));
    page.extend(column(203.0, 740.0, 10.0, "B", "orga", "nization"));
    page.extend(column(366.0, 740.0, 12.0, "C", "compen", "sation"));
    let doc = PdfDocument::from_bytes(text_pdf(&[page], &[])).unwrap();
    let text = doc.extract_text(0).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    for (surface, out) in [("text", &text), ("markdown", &md)] {
        for glued in [
            "administraB",
            "administraC",
            "orgaA",
            "orgaC",
            "compenA",
            "compenB",
        ] {
            assert!(!out.contains(glued), "{surface}: {glued:?} joins two columns: {out}");
        }
        // Whatever the surface, the three words are made whole.
        for word in ["administration", "organization", "compensation"] {
            assert!(out.contains(word), "{surface}: {word:?} not whole: {out}");
        }
    }
}
