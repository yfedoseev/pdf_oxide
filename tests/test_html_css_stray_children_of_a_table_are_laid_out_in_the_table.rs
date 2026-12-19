//! What a table holds that is not a row, a cell or a caption (CSS 2.1
//! section 17.2.1: it is wrapped in anonymous table boxes) is laid out as a
//! row of its own, once, and never left at the origin of the page. A table with
//! several captions stacks them, a bottom caption goes below the rows, and a
//! table with a width fills it.

use pdf_oxide::api::Pdf;
use pdf_oxide::extractors::warnings::drain_global_warnings;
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
        .unwrap_or_else(|| panic!("{needle:?} not on the page: {spans:?}"));
    (s.bbox.x, s.bbox.y)
}

fn count(doc: &PdfDocument, needle: &str) -> usize {
    doc.extract_text(0).expect("text").matches(needle).count()
}

const TABLE: &str = ".t { display: table } .r { display: table-row } .c { display: table-cell } \
                     .cap { display: table-caption }";

#[test]
fn test_a_block_in_a_table_is_a_row_of_its_own_and_painted_once() {
    let doc = convert(
        "<div class=t><div>STRAYBLOCK</div><div class=r><div class=c>CELLONE</div>\
         <div class=c>CELLTWO</div></div></div>",
        TABLE,
    );
    assert_eq!(count(&doc, "STRAYBLOCK"), 1);
    let (_, stray_y) = at(&doc, "STRAYBLOCK");
    let (_, cell_y) = at(&doc, "CELLONE");
    assert!(
        stray_y > cell_y + 6.0,
        "the stray row is above the cell row: {stray_y} {cell_y}"
    );
    // Both cells are still side by side.
    let (_, two_y) = at(&doc, "CELLTWO");
    assert!((two_y - cell_y).abs() < 1.0);
}

#[test]
fn test_text_directly_in_a_table_is_shown_once() {
    let doc = convert(
        "<div class=t>LOOSETEXT<div class=r><div class=c>CELLONE</div></div></div>",
        TABLE,
    );
    assert_eq!(count(&doc, "LOOSETEXT"), 1);
    let (_, loose_y) = at(&doc, "LOOSETEXT");
    let (_, cell_y) = at(&doc, "CELLONE");
    assert!(loose_y > cell_y + 6.0, "{loose_y} {cell_y}");
}

#[test]
fn test_a_block_in_a_row_that_is_not_a_cell_is_not_left_at_the_page_origin() {
    let _ = drain_global_warnings();
    let doc = convert(
        "<div class=t><div class=r><div>STRAYINROW</div><div class=c>CELLONE</div></div></div>",
        TABLE,
    );
    let text = doc.extract_text(0).unwrap();
    assert!(text.matches("STRAYINROW").count() <= 1, "{text:?}");
    assert_eq!(count(&doc, "CELLONE"), 1);
    if text.contains("STRAYINROW") {
        let (_, stray_y) = at(&doc, "STRAYINROW");
        let (_, cell_y) = at(&doc, "CELLONE");
        assert!(
            (stray_y - cell_y).abs() > 6.0 || at(&doc, "STRAYINROW").0 != at(&doc, "CELLONE").0
        );
    } else {
        let warnings = drain_global_warnings();
        assert!(
            warnings
                .iter()
                .any(|w| w.message.contains("outside any layout")),
            "left out without saying so: {warnings:?}"
        );
    }
}

#[test]
fn test_captions_stack_and_a_bottom_caption_goes_below_the_rows() {
    let doc = convert(
        "<div class=t><div class=cap>CAPONE</div><div class=cap>CAPTWO</div>\
         <div class=cap style='caption-side: bottom'>CAPBOTTOM</div>\
         <div class=r><div class=c>CELLONE</div></div></div>",
        TABLE,
    );
    let (_, one) = at(&doc, "CAPONE");
    let (_, two) = at(&doc, "CAPTWO");
    let (_, cell) = at(&doc, "CELLONE");
    let (_, bottom) = at(&doc, "CAPBOTTOM");
    assert!(one > two + 6.0, "the captions do not overlap: {one} {two}");
    assert!(two > cell + 6.0, "{two} {cell}");
    assert!(bottom < cell - 6.0, "the bottom caption is under the rows: {bottom} {cell}");
}

#[test]
fn test_a_table_with_a_width_spreads_its_columns_across_it() {
    let narrow = convert(
        "<div class=t><div class=r><div class=c style='padding: 0 30px'>AAA</div>\
         <div class=c style='padding: 0 30px'>BBB</div></div></div>",
        TABLE,
    );
    let wide = convert(
        "<div class=t style='width: 400px'><div class=r>\
         <div class=c style='padding: 0 30px'>AAA</div>\
         <div class=c style='padding: 0 30px'>BBB</div></div></div>",
        TABLE,
    );
    let gap = |d: &PdfDocument| at(d, "BBB").0 - at(d, "AAA").0;
    assert!(gap(&wide) > gap(&narrow) + 100.0 * 0.75, "{} {}", gap(&wide), gap(&narrow));
}

/// Rows past the limit are not laid out, and that is said; the page is made.
#[test]
fn test_a_table_of_far_too_many_rows_is_cut_with_a_warning() {
    let _ = drain_global_warnings();
    let mut html = String::from("<table>");
    for _ in 0..40_000 {
        html.push_str("<tr><td>r</td></tr>");
    }
    html.push_str("</table>");
    let pdf = Pdf::from_html_css(&html, "", FONT.to_vec());
    assert!(pdf.is_ok());
    let warnings = drain_global_warnings();
    assert!(warnings.iter().any(|w| w.message.contains("rows")), "{warnings:?}");
}
