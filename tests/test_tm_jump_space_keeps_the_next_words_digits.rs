//! A word space inferred at a `Tm` jump does not split the next word's digit.
//!
//! When a `Tm` moves the text point along the line by more than a word space
//! within one text object, the extractor continues the same run and writes a
//! space for the skipped distance. The space went into the run's text without
//! an entry in its per-glyph width array, which ISO 32000-1:2008 §9.4.4 has
//! one of per glyph and which is indexed the way the text is. The array then
//! ended one glyph short of the text, and the pass that reads a short array as
//! the seam between two concatenated runs put its seam one glyph before the
//! end: `Col1` and `Row2`, two table cells, came out `Col1 Row 2`, and every
//! cell ending in a digit on such a row lost its digit to a space.
//!
//! v0.3.78 wrote no space there at all (`Col1Row2`). The space is right; the
//! width it stands for has to come with it.

mod common;

use pdf_oxide::PdfDocument;

fn cells(first: &str, second: &str) -> PdfDocument {
    let content = format!(
        "BT /F1 10.8 Tf 1 0 0 1 72 695.7 Tm ({first}) Tj 1 0 0 1 104.4 695.7 Tm ({second}) Tj ET"
    );
    PdfDocument::from_bytes(common::one_page(&content)).expect("open")
}

#[test]
fn test_cell_ending_in_a_digit_keeps_it_after_a_tm_jump() {
    for (a, b) in [("Col1", "Row2"), ("Val1", "Val2"), ("x", "Cal2")] {
        let text = cells(a, b).extract_text(0).expect("text");
        assert_eq!(text.trim(), format!("{a} {b}"), "cells {a:?} and {b:?}");
    }
}

#[test]
fn test_run_continued_across_a_tm_jump_has_a_width_per_character() {
    let doc = cells("Col1", "Row2");
    for span in doc.extract_spans(0).expect("spans") {
        if !span.char_widths.is_empty() {
            assert_eq!(
                span.char_widths.len(),
                span.text.chars().count(),
                "{:?} carries {} widths",
                span.text,
                span.char_widths.len()
            );
        }
    }
}
