//! Where a positioned box goes follows its containing block (CSS Positioned
//! Layout 3): the insets move a box only when it is positioned, an absolute
//! box is placed from the padding box of its nearest positioned ancestor (the
//! page's content area when there is none), a sticky box is moved in to its
//! inset at the page's first scroll position, and `fixed` is said to be
//! approximated rather than silently treated as something else.

use pdf_oxide::api::Pdf;
use pdf_oxide::extractors::warnings::drain_global_warnings;
use pdf_oxide::PdfDocument;

const FONT: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

/// Points in a CSS px.
const PT: f32 = 0.75;

fn convert(html: &str) -> PdfDocument {
    let pdf = Pdf::from_html_css(html, "", FONT.to_vec()).expect("convert");
    PdfDocument::from_bytes(pdf.into_bytes()).expect("reopen")
}

/// `(x, y)` of the span whose text contains `needle`; y grows upward.
fn at(doc: &PdfDocument, page: usize, needle: &str) -> (f32, f32) {
    let spans = doc.extract_spans(page).expect("spans");
    let s = spans
        .iter()
        .find(|s| s.text.contains(needle))
        .unwrap_or_else(|| panic!("{needle:?} not on page {page}: {spans:?}"));
    (s.bbox.x, s.bbox.y)
}

fn origin() -> (f32, f32) {
    at(
        &convert("<div style='position: absolute; left: 0; top: 0'>MARK</div>"),
        0,
        "MARK",
    )
}

#[test]
fn test_insets_do_not_move_a_box_that_is_not_positioned() {
    let (x0, y0) = at(&convert("<div>MARK</div>"), 0, "MARK");
    let (x1, y1) = at(&convert("<div style='left: 100px; top: 50px'>MARK</div>"), 0, "MARK");
    assert!(
        (x1 - x0).abs() < 0.5 && (y1 - y0).abs() < 0.5,
        "moved to {x1},{y1} from {x0},{y0}"
    );
}

/// A sticky box at the top of the page, in a parent tall enough, is moved
/// down to its `top` inset; its `left` inset would take a box as wide as its
/// parent out of it, so it does not move sideways.
#[test]
fn test_a_sticky_box_moves_in_to_its_inset_but_not_out_of_its_containing_block() {
    let _ = drain_global_warnings();
    let (x0, y0) = at(&convert("<div style='height: 300px'><div>MARK</div></div>"), 0, "MARK");
    let doc = convert(
        "<div style='height: 300px'><div style='position: sticky; top: 50px; left: 100px'>\
         MARK</div></div>",
    );
    let (x1, y1) = at(&doc, 0, "MARK");
    assert!((x1 - x0).abs() < 0.5, "{x1} {x0}");
    assert!((y0 - y1 - 50.0 * PT).abs() < 0.5, "{y1} {y0}");
    let said = drain_global_warnings();
    assert!(!said.iter().any(|w| w.message.contains("sticky")), "{said:?}");
}

/// An absolute box in a relative one is placed from the padding box of it.
#[test]
fn test_an_absolute_box_is_placed_from_its_positioned_parent() {
    let (ox, oy) = origin();
    let doc = convert(
        "<div style='position: relative; margin-left: 100px; padding-top: 40px; \
         border-left-width: 10px; border-top-width: 10px; border-style: solid; height: 200px'>\
         <div style='position: absolute; left: 5px; top: 7px'>MARK</div></div>",
    );
    let (x, y) = at(&doc, 0, "MARK");
    // Border box at x = 100, y = 0; the padding box starts 10px inside it.
    assert!((x - ox - (100.0 + 10.0 + 5.0) * PT).abs() < 1.0, "x {}", x - ox);
    assert!((oy - y - (10.0 + 7.0) * PT).abs() < 1.0, "y {}", oy - y);
}

/// With no positioned ancestor the page's content area is the containing
/// block, whatever box the absolute one sits in.
#[test]
fn test_an_absolute_box_with_no_positioned_ancestor_is_placed_from_the_page() {
    let (ox, oy) = origin();
    let doc = convert(
        "<div style='margin-left: 100px; padding-top: 60px; height: 200px'>\
         <div style='position: absolute; left: 10px; top: 20px'>MARK</div></div>",
    );
    let (x, y) = at(&doc, 0, "MARK");
    assert!((x - ox - 10.0 * PT).abs() < 1.0, "x {}", x - ox);
    assert!((oy - y - 20.0 * PT).abs() < 1.0, "y {}", oy - y);
}

#[test]
fn test_a_percentage_inset_is_a_share_of_the_containing_block() {
    let (ox, _) = origin();
    // The relative parent is 400px wide, 100px in from the page's edge: 25%
    // is 100px from its padding edge.
    let doc = convert(
        "<div style='position: relative; margin-left: 100px; width: 400px; height: 100px'>\
         <div style='position: absolute; left: 25%; top: 0'>MARK</div></div>",
    );
    let (x, _) = at(&doc, 0, "MARK");
    assert!((x - ox - 200.0 * PT).abs() < 1.5, "x {}", x - ox);
}

#[test]
fn test_a_fixed_box_is_placed_from_the_page_and_the_approximation_is_said() {
    let _ = drain_global_warnings();
    let (ox, oy) = origin();
    let doc = convert(
        "<div style='margin-left: 100px; padding-top: 60px; height: 200px'>\
         <div style='position: fixed; left: 10px; top: 20px'>MARK</div></div>",
    );
    let (x, y) = at(&doc, 0, "MARK");
    assert!((x - ox - 10.0 * PT).abs() < 1.0 && (oy - y - 20.0 * PT).abs() < 1.0);
    let said = drain_global_warnings();
    assert_eq!(said.iter().filter(|w| w.message.contains("fixed")).count(), 1, "{said:?}");
}

/// Many boxes that use an unlaid-out feature raise one warning, not one each.
#[test]
fn test_an_unsupported_feature_is_said_once_for_the_document() {
    let _ = drain_global_warnings();
    let mut html = String::new();
    for _ in 0..30 {
        html.push_str(
            "<div style='position: fixed; columns: 2; column-rule: 1px solid; \
             border: 1px dashed'>x</div>",
        );
    }
    let _ = convert(&html);
    let said = drain_global_warnings();
    for feature in ["fixed", "column-rule", "dashed"] {
        let n = said.iter().filter(|w| w.message.contains(feature)).count();
        assert_eq!(n, 1, "{feature}: {said:?}");
    }
}
