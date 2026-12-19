//! A page whose art is many small filled curve markers reads exactly as the
//! same page without them, while its paths still report every curve.
//!
//! Text layout asks only whether a path is a rule, a rectangle or a table
//! primitive, and a 2 pt marker is none of those; the path query is the one
//! that needs the curves (ISO 32000-1:2008 §8.5.2, §8.5.3). A path that
//! holds a move, a curve and a line is not a straight line.

mod common;

use common::one_page;
use pdf_oxide::elements::PathOperation;
use pdf_oxide::PdfDocument;

const MARKERS: usize = 300;

/// A ruled 2 x 2 grid of words, then `markers` filled curve marks 2 pt wide.
fn page(markers: usize) -> Vec<u8> {
    let mut c = String::from(
        "0.5 w 72 700 m 372 700 l S 72 670 m 372 670 l S 72 640 m 372 640 l S \
         72 700 m 72 640 l S 222 700 m 222 640 l S 372 700 m 372 640 l S \
         BT /F1 12 Tf 80 680 Td (Alpha) Tj 150 0 Td (Beta) Tj ET \
         BT /F1 12 Tf 80 650 Td (Gamma) Tj 150 0 Td (Delta) Tj ET\n",
    );
    for i in 0..markers {
        let (x, y) = (100.0 + (i % 20) as f32 * 9.0, 300.0 + (i / 20) as f32 * 9.0);
        c.push_str(&format!(
            "{x} {y} m {} {} {} {} {} {} c f\n",
            x + 0.5,
            y + 1.0,
            x + 1.5,
            y + 1.0,
            x + 2.0,
            y
        ));
    }
    one_page(&c)
}

#[test]
fn test_a_page_of_curve_markers_reads_like_the_page_without_them() {
    let opts = Default::default();
    let with = PdfDocument::from_bytes(page(MARKERS)).unwrap();
    let without = PdfDocument::from_bytes(page(0)).unwrap();
    assert_eq!(with.extract_text(0).unwrap(), without.extract_text(0).unwrap());
    assert_eq!(with.to_markdown(0, &opts).unwrap(), without.to_markdown(0, &opts).unwrap());
    assert_eq!(with.to_html(0, &opts).unwrap(), without.to_html(0, &opts).unwrap());

    let curves = with
        .extract_paths(0)
        .unwrap()
        .iter()
        .filter(|p| {
            p.operations
                .iter()
                .any(|o| matches!(o, PathOperation::CurveTo(..)))
        })
        .count();
    assert_eq!(curves, MARKERS, "the path query keeps every curve");
}

#[test]
fn test_a_path_of_a_move_a_curve_and_a_line_is_not_a_straight_line() {
    let content = "0.5 w 100 500 m 120 520 150 520 200 500 c 300 500 l S\n";
    let doc = PdfDocument::from_bytes(one_page(content)).unwrap();
    assert!(doc.extract_lines(0).unwrap().is_empty(), "a curve is not a line");
    let paths = doc.extract_paths(0).unwrap();
    assert_eq!(paths.len(), 1);
    assert!(paths[0]
        .operations
        .iter()
        .any(|o| matches!(o, PathOperation::CurveTo(..))));
}
