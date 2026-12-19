//! A text-search match's box covers the matched glyphs, not the whole run.
//!
//! The page text is a run of glyphs, each drawn at its own origin and moved
//! on by its own advance (ISO 32000-1:2008 §9.4.4: `tx = (w0 × Tfs + Tc +
//! Tw) × Th`). A match is some of those glyphs, so its box runs from the
//! origin of its first glyph to the end of its last glyph's advance, on the
//! run's baseline and height. A match that crosses runs or lines has one box
//! for each run it touches, and its overall box is their union.
//!
//! Every fixture is set in Helvetica, whose advances (in thousandths of an
//! em) are fixed by its AFM metrics: `H` 722, `e` 556, `l` 222, `o` 556,
//! space 278, `W` 944, `r` 333, `d` 556, `A` 667, `g` 556, `a` 556, `i` 222,
//! `n` 556, `p` 556, `h` 556, `B` 667, `t` 278, `G` 778, `m` 833, `T` 611,
//! `w` 722.

mod common;

use common::one_page;
use pdf_oxide::geometry::Rect;
use pdf_oxide::search::{SearchOptions, TextSearcher};
use pdf_oxide::PdfDocument;

const TOLERANCE: f32 = 0.5;

fn search(content: &str, pattern: &str) -> Vec<pdf_oxide::search::SearchResult> {
    let doc = PdfDocument::from_bytes(one_page(content)).expect("open");
    TextSearcher::search(&doc, pattern, &SearchOptions::new().with_literal(true)).expect("search")
}

fn left(r: &Rect) -> f32 {
    r.x
}

fn right(r: &Rect) -> f32 {
    r.x + r.width
}

fn near(actual: f32, expected: f32) -> bool {
    (actual - expected).abs() <= TOLERANCE
}

/// `World` in `Hello World Again` at 20 pt starts after `Hello ` (2556 units,
/// 51.12 pt) and is 2611 units (52.22 pt) wide. The run is 5167 + 278 + 2557
/// units (160.04 pt) wide; the match box is a third of that.
#[test]
fn test_a_word_in_the_middle_of_a_run_gets_its_own_box() {
    let results = search("BT /F1 20 Tf 72 700 Td (Hello World Again) Tj ET", "World");
    assert_eq!(results.len(), 1, "{results:?}");
    let hit = &results[0];
    let (x0, x1) = (72.0 + 51.12, 72.0 + 51.12 + 52.22);
    assert!(
        near(left(&hit.bbox), x0) && near(right(&hit.bbox), x1),
        "the box of `World` runs {x0}..{x1}; got {:?}",
        hit.bbox
    );
    assert_eq!(hit.span_boxes.len(), 1, "{:?}", hit.span_boxes);
    assert!(
        near(left(&hit.span_boxes[0]), x0) && near(right(&hit.span_boxes[0]), x1),
        "{:?}",
        hit.span_boxes
    );
    // The match keeps the run's baseline and height.
    assert!(hit.bbox.height > 0.0, "{:?}", hit.bbox);
}

/// With `3 Tc 5 Tw` every glyph advances 3 pt further and the space 5 pt
/// more again, so `World` starts at 72 + 51.12 + 6 × 3 + 5 = 146.12, not at
/// the 123.12 the nominal widths add up to. Its last glyph's advance ends at
/// 146.12 + 52.22 + 5 × 3 = 213.34, the `d` included its own character
/// spacing; without that spacing the ink ends at 210.34.
#[test]
fn test_a_match_box_follows_character_and_word_spacing() {
    let results = search("BT /F1 20 Tf 3 Tc 5 Tw 72 700 Td (Hello World Again) Tj ET", "World");
    assert_eq!(results.len(), 1, "{results:?}");
    let b = results[0].bbox;
    assert!(near(left(&b), 146.12), "`World` starts at 146.12 under Tc and Tw; got {b:?}");
    assert!(
        right(&b) >= 210.34 - TOLERANCE && right(&b) <= 213.34 + TOLERANCE,
        "`World` ends between 210.34 and 213.34; got {b:?}"
    );
}

/// `Beta ` at 20 pt and `Gamma` at 12 pt are drawn by two show operators in
/// two sizes. `Beta` starts after `Alpha ` (2835 units at 20 pt, 56.7 pt) and
/// is 2057 units (41.14 pt) wide; `Gamma` starts after `Alpha Beta ` (5170
/// units at 20 pt, 103.4 pt) and is 3556 units at 12 pt (42.672 pt) wide.
#[test]
fn test_a_match_across_two_runs_has_a_box_for_each() {
    let results = search(
        "BT /F1 20 Tf 72 700 Td (Alpha Beta ) Tj /F1 12 Tf (Gamma Delta) Tj ET",
        "Beta Gamma",
    );
    assert_eq!(results.len(), 1, "{results:?}");
    let hit = &results[0];
    let (beta0, gamma1) = (72.0 + 56.7, 72.0 + 103.4 + 42.672);
    assert!(
        near(left(&hit.bbox), beta0) && near(right(&hit.bbox), gamma1),
        "the match runs {beta0}..{gamma1}; got {:?}",
        hit.bbox
    );
    for piece in &hit.span_boxes {
        assert!(
            left(piece) >= beta0 - TOLERANCE && right(piece) <= gamma1 + TOLERANCE,
            "each run's box stays inside the match: {:?}",
            hit.span_boxes
        );
    }
}

/// `Two` closes the first line and `Three` opens the second. `Two` starts
/// after `One ` (2168 units, 43.36 pt) and is 1889 units (37.78 pt) wide;
/// `Three` is 2612 units (52.24 pt) wide from the left margin.
#[test]
fn test_a_match_across_two_lines_has_a_box_on_each_line() {
    let results =
        search("BT /F1 20 Tf 72 700 Td (One Two) Tj 0 -30 Td (Three Four) Tj ET", "Two Three");
    assert_eq!(results.len(), 1, "{results:?}");
    let hit = &results[0];
    assert_eq!(hit.span_boxes.len(), 2, "one box per line: {:?}", hit.span_boxes);
    let (first, second) = (&hit.span_boxes[0], &hit.span_boxes[1]);
    assert!(
        near(left(first), 72.0 + 43.36) && near(right(first), 72.0 + 43.36 + 37.78),
        "`Two` on the first line: {first:?}"
    );
    assert!(
        near(left(second), 72.0) && near(right(second), 72.0 + 52.24),
        "`Three` on the second line: {second:?}"
    );
    assert!(first.y > second.y, "the first line is above the second");
}
