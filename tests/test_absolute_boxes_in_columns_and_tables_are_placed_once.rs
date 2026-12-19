//! An absolute box is placed once, from the padding box of its nearest
//! positioned ancestor (CSS Positioned Layout 3 §3.1), whatever boxes the
//! layout makes between the two: the anonymous wrapper a stray child of a
//! table gets is not positioned, so it adds nothing to where the box lands.
//!
//! The box is compared with the same box without the table: at
//! `left: 0; top: 0` it lands at the same point inside a table or a plain
//! block.

use pdf_oxide::api::Pdf;
use pdf_oxide::PdfDocument;

const FONT: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

fn convert(html: &str) -> PdfDocument {
    let pdf = Pdf::from_html_css(html, "", FONT.to_vec()).expect("convert");
    PdfDocument::from_bytes(pdf.into_bytes()).expect("reopen")
}

/// `(x, y)` of the span whose text contains `needle` on the first page.
fn at(html: &str, needle: &str) -> (f32, f32) {
    let doc = convert(html);
    let spans = doc.extract_spans(0).expect("spans");
    let s = spans
        .iter()
        .find(|s| s.text.contains(needle))
        .unwrap_or_else(|| panic!("{needle:?} not on the page: {spans:?}"));
    (s.bbox.x, s.bbox.y)
}

fn assert_same_place(case: &str, got: (f32, f32), want: (f32, f32)) {
    assert!(
        (got.0 - want.0).abs() < 0.5 && (got.1 - want.1).abs() < 0.5,
        "{case}: the absolute box is at {got:?}, not {want:?} where its containing block puts it"
    );
}

const BOX: &str = "position: relative; border: 20px solid black; padding: 30px";
const MARK: &str = "<div style='position: absolute; left: 0; top: 0'>MARK</div>";

#[test]
fn test_an_absolute_box_inside_a_table_is_placed_from_its_containing_block() {
    let plain = at(&format!("<div style='{BOX}'>{MARK}</div>"), "MARK");
    let table = at(
        &format!(
            "<div style='{BOX}'><table style='border: 10px solid black'>{MARK}\
             <tr><td>cell</td></tr></table></div>"
        ),
        "MARK",
    );
    assert_same_place("as a child of a table", table, plain);
}
