//! A subscript and a superscript on one base keep the order they are drawn in.
//!
//! The pair can look like a fraction's denominator and numerator: the subscript
//! starts a little left of the longer superscript and is narrower. Reading the
//! subscript after the superscript, as a stacked fraction is read, would
//! reorder every such pair, so the pair stays as drawn, whether its base is
//! body-sized or a script-sized bracket.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

fn text_of(content: &str) -> String {
    let doc = PdfDocument::from_bytes(one_page(content)).expect("open");
    doc.extract_text(0).expect("text")
}

#[test]
fn test_a_subscript_left_of_a_longer_superscript_stays_as_drawn() {
    // The same sizes and offsets on a body-size base with no operator
    // between: a subscript `i` and a superscript `xy`, which stay in x order.
    let text = text_of(
        "BT /F1 10 Tf 1 0 0 1 100 500 Tm (A) Tj ET \
         BT /F1 7 Tf 1 0 0 1 111.1 496.6 Tm (i) Tj ET \
         BT /F1 7 Tf 1 0 0 1 114 503.9 Tm (xy) Tj ET \
         BT /F1 10 Tf 1 0 0 1 126 500 Tm (end of the line) Tj ET",
    );
    let line = text
        .lines()
        .find(|l| l.contains("end of the line"))
        .unwrap_or_else(|| panic!("no line: {text:?}"));
    let (i, x) = (line.find('i'), line.find("xy"));
    assert!(i.is_some() && x.is_some() && i < x, "a script pair was reordered: {line:?}");
}

#[test]
fn test_a_script_pair_after_a_script_sized_bracket_stays_as_drawn() {
    // A script-sized `)` is no sign: the pair after it is a subscript and a
    // superscript of one base and keeps its drawn order.
    let text = text_of(
        "BT /F1 10 Tf 1 0 0 1 60 500 Tm (the value of) Tj ET \
         BT /F1 10 Tf 1 0 0 1 100 500 Tm (A) Tj ET \
         BT /F1 7 Tf 1 0 0 1 108 501.5 Tm (\\)) Tj ET \
         BT /F1 7 Tf 1 0 0 1 114 505.4 Tm (xy) Tj ET \
         BT /F1 7 Tf 1 0 0 1 111.1 498.1 Tm (z) Tj ET \
         BT /F1 10 Tf 1 0 0 1 126 500 Tm (end of the line) Tj ET",
    );
    let (z, x) = (text.find('z'), text.find("xy"));
    assert!(z.is_some() && x.is_some() && z < x, "a script pair was reordered: {text:?}");
}
