//! The span an `/ActualText` replacement is extracted as takes the box of the
//! content it replaces.
//!
//! ISO 32000-1:2008 §14.9.4: the `/ActualText` of a marked-content sequence
//! is the text that shall be used in place of the content the sequence
//! encloses. The replacement has no geometry of its own; the glyphs it stands
//! for do. Shown by a `TJ`, the replacement came out as a span of zero width
//! at the array's start, so a search or a redaction built from it covered
//! nothing.
//!
//! Helvetica advances (thousandths of an em): `A` 667, `B` 667, `C` 722,
//! `D` 722. At 20 pt, `ABCD` is 2778 units, 55.56 pt; each `120` in a `TJ`
//! array moves the next glyph 2.4 pt left (§9.4.3).

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

const TOLERANCE: f32 = 0.5;

/// The extracted span holding `marker` and its left edge and width.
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
fn test_actual_text_over_a_tj_array_takes_the_array_s_extent() {
    // 55.56 − 3 × 2.4 = 48.36 pt.
    let content = "BT /F1 20 Tf 72 700 Td /Span << /ActualText (WXYZ) >> BDC \
                   [(A) 120 (B) 120 (C) 120 (D)] TJ EMC ET";
    assert_box(run_of(content, 'X'), 72.0, 48.36);
}

#[test]
fn test_actual_text_over_a_tj_string_takes_the_string_s_extent() {
    let content = "BT /F1 20 Tf 72 700 Td /Span << /ActualText (WXYZ) >> BDC (ABCD) Tj EMC ET";
    assert_box(run_of(content, 'X'), 72.0, 55.56);
}

#[test]
fn test_actual_text_over_two_tj_arrays_takes_both_extents() {
    let content = "BT /F1 20 Tf 72 700 Td /Span << /ActualText (WXYZ) >> BDC \
                   [(AB)] TJ [(CD)] TJ EMC ET";
    assert_box(run_of(content, 'X'), 72.0, 55.56);
}
