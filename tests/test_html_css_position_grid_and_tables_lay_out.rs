//! `position`, `display: grid` with explicit tracks, and tables are laid out
//! by the HTML to PDF pipeline (CSS Positioned Layout 3, CSS Grid 1,
//! CSS 2.1 chapter 17), not parsed and left inert.
//!
//! Before, `position` and the inset properties were never read, grid items
//! piled into one implicit column, and the cells of a table stacked down the
//! page as text.

use pdf_oxide::api::Pdf;
use pdf_oxide::PdfDocument;

const FONT: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

fn convert(html: &str, css: &str) -> PdfDocument {
    let pdf = Pdf::from_html_css(html, css, FONT.to_vec()).expect("convert");
    PdfDocument::from_bytes(pdf.into_bytes()).expect("reopen")
}

/// `(x, y)` of the span whose text contains `needle`; y grows upward.
fn at(doc: &PdfDocument, needle: &str) -> (f32, f32) {
    let spans = doc.extract_spans(0).expect("spans");
    let s = spans
        .iter()
        .find(|s| s.text.contains(needle))
        .unwrap_or_else(|| panic!("{needle:?} not on the page: {:?}", spans));
    (s.bbox.x, s.bbox.y)
}

/// Points in a CSS px.
const PT: f32 = 0.75;

#[test]
fn test_relative_position_offsets_a_box_from_where_it_would_be() {
    let plain = convert("<div>mark</div>", "");
    let moved = convert("<div>mark</div>", "div { position: relative; left: 40px; top: 20px }");
    let (x0, y0) = at(&plain, "mark");
    let (x1, y1) = at(&moved, "mark");
    assert!((x1 - x0 - 40.0 * PT).abs() < 1.5, "x moved by {}", x1 - x0);
    assert!((y0 - y1 - 20.0 * PT).abs() < 1.5, "y moved down by {}", y0 - y1);
}

#[test]
fn test_absolute_position_places_a_box_by_its_insets() {
    let plain = convert("<p>flow</p><div>mark</div>", "");
    let placed = convert(
        "<p>flow</p><div>mark</div>",
        "div { position: absolute; left: 100px; top: 300px; width: 120px }",
    );
    let (fx, fy) = at(&plain, "flow");
    let (px, py) = at(&placed, "mark");
    // Out of the flow: the box is at its insets from the page's content origin.
    assert!((px - fx - 100.0 * PT).abs() < 2.0, "x {px} vs {fx}");
    assert!((fy - py - 300.0 * PT).abs() < 6.0, "y {py} vs {fy}");
}

#[test]
fn test_grid_template_columns_put_items_in_columns_and_rows() {
    let doc = convert(
        "<div class=g><span>A1</span><span>B2</span><span>C3</span></div>",
        ".g { display: grid; grid-template-columns: 100px 200px } span { display: block }",
    );
    let (ax, ay) = at(&doc, "A1");
    let (bx, by) = at(&doc, "B2");
    let (cx, cy) = at(&doc, "C3");
    assert!((ay - by).abs() < 1.0, "A and B share a row");
    assert!(
        (bx - ax - 100.0 * PT).abs() < 1.5,
        "B is one 100px track to the right: {}",
        bx - ax
    );
    assert!(cy < ay - 6.0, "C wraps to the second row");
    assert!((cx - ax).abs() < 1.0, "C is in the first column");
}

#[test]
fn test_grid_placement_by_line_and_span() {
    let doc = convert(
        "<div class=g><span class=a>AA</span><span class=b>BB</span></div>",
        ".g { display: grid; grid-template-columns: 100px 100px 100px } span { display: block } \
         .a { grid-column: 2 / 4 } .b { grid-column: 1; grid-row: 2 }",
    );
    let (ax, ay) = at(&doc, "AA");
    let (bx, by) = at(&doc, "BB");
    assert!(by < ay - 6.0, "BB is on the row below");
    assert!((ax - bx - 100.0 * PT).abs() < 1.5, "AA starts at the second line: {}", ax - bx);
}

#[test]
fn test_table_cells_sit_in_rows_and_columns() {
    let doc = convert(
        "<table><tr><td>AA</td><td>BB</td></tr><tr><td>CC</td><td>DD</td></tr></table>",
        "td { width: 120px }",
    );
    let (ax, ay) = at(&doc, "AA");
    let (bx, by) = at(&doc, "BB");
    let (cx, cy) = at(&doc, "CC");
    let (dx, dy) = at(&doc, "DD");
    assert!((ay - by).abs() < 1.0 && (cy - dy).abs() < 1.0, "cells of a row share a line");
    assert!(bx > ax + 20.0 && (bx - dx).abs() < 1.0, "columns line up: {ax} {bx} {dx}");
    assert!((ax - cx).abs() < 1.0);
    assert!(cy < ay - 6.0, "the second row is below the first");
}

#[test]
fn test_a_cell_with_colspan_spans_two_columns() {
    let doc = convert(
        "<table><tr><td colspan=2>WIDE</td></tr><tr><td>LEFT</td><td>RIGHT</td></tr></table>",
        "td { width: 100px }",
    );
    let (wx, wy) = at(&doc, "WIDE");
    let (lx, ly) = at(&doc, "LEFT");
    let (rx, ry) = at(&doc, "RIGHT");
    assert!(ly < wy - 6.0 && (ly - ry).abs() < 1.0);
    assert!((wx - lx).abs() < 1.0, "WIDE starts in the first column");
    assert!(rx > lx + 20.0);
}
