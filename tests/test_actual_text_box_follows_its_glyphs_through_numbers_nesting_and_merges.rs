//! The box of an `/ActualText` replacement is the extent of the glyphs it
//! replaces: from the first glyph drawn to the end of the last, through
//! nested marked content, and a search inside it is never measured from
//! glyph positions, even once it is merged with its neighbours.
//!
//! ISO 32000-1:2008 §14.9.4 makes the replacement the text of the whole
//! marked-content sequence. A number in a `TJ` array moves the glyphs after
//! it (§9.4.3): one between two strings is part of the extent, but one
//! before the first string or after the last moves only the pen, not any
//! drawn glyph. A sequence may hold marked content of its own (§14.6), which
//! is still part of what the replacement stands for.
//!
//! Helvetica advances (thousandths of an em): `A` 667, `B` 667, `C` 722,
//! `D` 722, `o` 556, `c` 500, `e` 556, `X` 667. At 20 pt `A` is 13.34 pt.

mod common;

use common::one_page;
use pdf_oxide::search::{SearchOptions, TextSearcher};
use pdf_oxide::PdfDocument;

const TOLERANCE: f32 = 0.5;

/// The left edge and width of the extracted span holding `marker`.
fn run_of(content: &str, marker: char) -> (f32, f32) {
    let doc = PdfDocument::from_bytes(one_page(content)).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    let run = spans
        .iter()
        .find(|s| s.text.contains(marker))
        .unwrap_or_else(|| panic!("no span holds {marker:?}: {spans:?}"));
    (run.bbox.x, run.bbox.width)
}

fn assert_box(actual: (f32, f32), left: f32, width: f32) {
    assert!(
        (actual.0 - left).abs() <= TOLERANCE && (actual.1 - width).abs() <= TOLERANCE,
        "expected {left} wide {width}, got {actual:?}"
    );
}

#[test]
fn test_a_number_after_the_last_string_is_not_part_of_the_box() {
    // `1000` after `A` moves the pen 20 pt back; the box was 13.34 − 20 =
    // −6.66 wide.
    let content = "BT /F1 20 Tf 72 700 Td /Span << /ActualText (W) >> BDC [(A) 1000] TJ EMC ET";
    assert_box(run_of(content, 'W'), 72.0, 13.34);
    let content = "BT /F1 20 Tf 72 700 Td /Span << /ActualText (W) >> BDC [(A) -333] TJ EMC ET";
    assert_box(run_of(content, 'W'), 72.0, 13.34);
}

#[test]
fn test_a_number_before_the_first_string_moves_the_box_without_widening_it() {
    // `-500` moves the first glyph 10 pt right: it is drawn from 82.
    let content = "BT /F1 20 Tf 72 700 Td /Span << /ActualText (W) >> BDC [-500 (A)] TJ EMC ET";
    assert_box(run_of(content, 'W'), 82.0, 13.34);
}

#[test]
fn test_nested_marked_content_inside_the_replacement_is_part_of_its_box() {
    // `ABCD` is 2778 units, 55.56 pt; the inner sequence draws `CD`.
    let content = "BT /F1 20 Tf 72 700 Td /Span << /ActualText (WXYZ) >> BDC [(AB)] TJ \
                   /Span << /MCID 3 >> BDC [(CD)] TJ EMC EMC ET";
    assert_box(run_of(content, 'X'), 72.0, 55.56);
}

/// `o`, a replacement `ffi` for one drawn `X`, and `ce` on one line touch
/// and are read as one run. The replacement's characters stand for no glyph
/// each, so a match inside it keeps the run's box, however the run's
/// characters were given widths when it was joined.
#[test]
fn test_a_replacement_merged_with_its_neighbours_is_still_not_measured() {
    let content = "BT /F1 20 Tf 72 700 Td (o) Tj /Span << /ActualText (ffi) >> BDC (X) Tj EMC \
                   (ce) Tj ET";
    let doc = PdfDocument::from_bytes(one_page(content)).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("office"), "{text:?}");
    let hits = TextSearcher::search(&doc, "ffi", &SearchOptions::new().with_literal(true))
        .expect("search");
    assert_eq!(hits.len(), 1, "{hits:?}");
    assert!(!hits[0].bbox_from_glyphs, "{hits:?}");
}

#[test]
fn test_a_number_ending_one_show_operator_is_part_of_the_box_when_a_later_one_draws() {
    // `A`, a 10 pt move, then `B` from a second operator of the same
    // sequence: 13.34 + 10 + 13.34 = 36.68 pt. A positive number moves `B`
    // back: 13.34 − 10 + 13.34 = 16.68 pt.
    let scope = |shows: &str| {
        format!("BT /F1 20 Tf 72 700 Td /Span << /ActualText (W) >> BDC {shows} EMC ET")
    };
    assert_box(run_of(&scope("[(A) -500] TJ [(B)] TJ"), 'W'), 72.0, 36.68);
    assert_box(run_of(&scope("[(A) -500] TJ (B) Tj"), 'W'), 72.0, 36.68);
    assert_box(run_of(&scope("[(A) 500] TJ (B) Tj"), 'W'), 72.0, 16.68);
}

/// The spans and the text of a page whose only text is one replacement
/// `P` holding a nested replacement `Q`.
fn nested(shows: &str) -> (Vec<(String, f32, f32)>, String) {
    let content = format!("BT /F1 20 Tf 72 700 Td {shows} ET");
    let doc = PdfDocument::from_bytes(one_page(&content)).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    let spans = spans
        .iter()
        .filter(|s| !s.text.trim().is_empty())
        .map(|s| (s.text.clone(), s.bbox.x, s.bbox.width))
        .collect();
    (spans, doc.extract_text(0).expect("text"))
}

#[test]
fn test_a_replacement_nested_in_another_is_covered_by_the_outer_one() {
    // The outer `P` stands for the whole sequence, the inner one's glyph
    // included: one run `P` over `A` and `B`, 26.68 pt, and no `Q`, whether
    // the glyphs are shown by `Tj` or `TJ`, and whether the inner sequence
    // comes before or after the outer one's own glyph.
    let p = "/Span << /ActualText (P) >> BDC";
    let q = "/Span << /ActualText (Q) >> BDC";
    for shows in [
        format!("{p} (A) Tj {q} (B) Tj EMC EMC"),
        format!("{p} [(A)] TJ {q} [(B)] TJ EMC EMC"),
        format!("{p} (A) Tj {q} [(B)] TJ EMC EMC"),
        format!("{p} {q} (A) Tj EMC (B) Tj EMC"),
        format!("{p} {q} [(A)] TJ EMC [(B)] TJ EMC"),
    ] {
        let (spans, text) = nested(&shows);
        assert_eq!(spans.len(), 1, "{shows}: {spans:?}");
        let (run, left, width) = &spans[0];
        assert_eq!(run.trim(), "P", "{shows}: {spans:?}");
        assert_box((*left, *width), 72.0, 26.68);
        assert!(!text.contains('Q'), "{shows}: {text:?}");
    }
}
