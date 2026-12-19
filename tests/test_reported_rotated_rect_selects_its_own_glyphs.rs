//! The rectangle a rotated run reports must select that run.
//!
//! `TextSpan::bbox` stores the run's extents in the *unrotated* frame: a run
//! drawn with `Tm [0 18 -18 0]` advances along page **y**, so its advance lands
//! in `height` while `width` carries only the font size. `page_bbox()` maps
//! those extents into the frame the run displays in, and every one of the eight
//! rotation × mirror combinations lands on the right hull.
//!
//! Found that **no internal consumer read it.** `page_bbox()` had call
//! sites only in the bindings, while `LayoutObjectSpatial for TextSpan` — what
//! `extract_spans_in_rect` and `extract_text_excluding_rects` filter on —
//! returned the raw `self.bbox`. So a caller doing the obvious round trip, take
//! the rectangle the library reports for a span and ask for the spans in it,
//! got nothing back. The CHANGELOG had told users that round trip worked.
//!
//! The correct sibling was already one call away: `PathContent::rendered_bbox`
//! is exactly this accessor for paths, and `extract_paths_in_rect`,
//! `extract_rects_in_rect` and `extract_lines_in_rect` all filter on it. Only
//! the text side was reading the stored rectangle.
//!
//! Every assertion below is paired with the same page drawn upright, which must
//! be unaffected: `page_bbox()` returns `bbox` unchanged at
//! `rotation_degrees == 0`, so no upright page can move.

use pdf_oxide::geometry::Rect;
use pdf_oxide::layout::RectFilterMode;
use pdf_oxide::PdfDocument;

/// Helvetica advances in thousandths of an em, so `/Widths` and the extracted
/// geometry describe the same run.
fn widths_array() -> String {
    (32u8..=122)
        .map(|c| match c as char {
            'M' => "833",
            'N' | 'V' => "722",
            'J' | 'S' | 'A' => "611",
            ' ' => "278",
            _ => "556",
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn build_pdf(content: Vec<u8>) -> Vec<u8> {
    let font = format!(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
         /FirstChar 32 /LastChar 122 /Widths [{}] >>",
        widths_array()
    );
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] \
          /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        font.into_bytes(),
    ];

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// One run of `MEASURED` under the given text matrix.
fn page_with_matrix(tm: &str) -> Vec<u8> {
    build_pdf(format!("BT /F1 1 Tf {tm} Tm (MEASURED) Tj ET\n").into_bytes())
}

/// A run rotated 90° anticlockwise: it advances along page +y.
const ROTATED: &str = "0 18 -18 0 200 300";
/// The same run drawn upright at the same origin.
const UPRIGHT: &str = "18 0 0 18 200 300";

/// The one span on the page, and the rectangle the library reports for it.
fn only_span_rect(tm: &str) -> (Rect, Rect) {
    let doc = PdfDocument::from_bytes(page_with_matrix(tm)).expect("fixture parses");
    let spans = doc.extract_spans(0).expect("spans");
    assert_eq!(spans.len(), 1, "the fixture draws exactly one run; got {spans:?}");
    (spans[0].bbox, spans[0].page_bbox())
}

/// How many spans does a region query over `rect` return?
fn spans_in(tm: &str, rect: Rect, mode: RectFilterMode) -> usize {
    let doc = PdfDocument::from_bytes(page_with_matrix(tm)).expect("fixture parses");
    doc.extract_spans_in_rect(0, rect, mode)
        .expect("region query")
        .len()
}

#[test]
fn test_fixture_really_is_rotated() {
    // The premise. If the two rectangles were equal the round trip below would
    // pass whatever `LayoutObjectSpatial` returned, and prove nothing.
    let (stored, reported) = only_span_rect(ROTATED);
    assert!(
        (stored.width - reported.width).abs() > 1.0,
        "`Tm {ROTATED}` must transpose the run's extents: stored {stored:?}, \
         reported {reported:?}. Without that difference this file tests nothing."
    );
    assert!(
        reported.height > reported.width,
        "a run advancing along +y displays tall and narrow; got {reported:?}"
    );
}

#[test]
fn test_rect_a_rotated_span_reports_selects_that_span() {
    let (_, reported) = only_span_rect(ROTATED);
    assert_eq!(
        spans_in(ROTATED, reported, RectFilterMode::FullyContained),
        1,
        "feeding a span's own reported rectangle back to `extract_spans_in_rect` \
         must return that span. The filter compared it against the stored \
         unrotated `bbox`, which lies in a different frame, so the round trip \
         the CHANGELOG advertised returned nothing."
    );
}

#[test]
fn test_rect_an_upright_span_reports_selects_that_span() {
    // The counter-case. This passed before the change and must keep passing:
    // `page_bbox()` returns `bbox` unchanged at `rotation_degrees == 0`.
    let (stored, reported) = only_span_rect(UPRIGHT);
    assert_eq!(stored, reported, "an upright run's reported rect is its stored rect, unchanged");
    assert_eq!(spans_in(UPRIGHT, reported, RectFilterMode::FullyContained), 1);
}

#[test]
fn test_region_beside_the_rotated_run_still_selects_nothing() {
    // The negative control. Reading the displayed rect must not widen the
    // filter into one that matches everything — a region well clear of the run
    // must stay empty, on the rotated page as on the upright one.
    let elsewhere = Rect::new(400.0, 600.0, 100.0, 100.0);
    assert_eq!(
        spans_in(ROTATED, elsewhere, RectFilterMode::Intersects),
        0,
        "a region 200 pt away from the run must select nothing"
    );
    assert_eq!(spans_in(UPRIGHT, elsewhere, RectFilterMode::Intersects), 0);
}

#[test]
fn test_stored_rect_of_a_rotated_run_no_longer_selects_it() {
    // The other half of the same statement, and the one that would go
    // unnoticed: the *old* answer must now be wrong. The stored rect is a wide
    // short box where the run displays tall and narrow, so asking for the spans
    // fully inside it must not return the run — otherwise the filter is reading
    // both frames and the fix has changed nothing.
    let (stored, _) = only_span_rect(ROTATED);
    assert_eq!(
        spans_in(ROTATED, stored, RectFilterMode::FullyContained),
        0,
        "the unrotated {stored:?} does not contain the run as displayed"
    );
}
