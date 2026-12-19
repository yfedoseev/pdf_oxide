//! A margin stamp drawn with `cm` inside the text object is on the page.
//!
//! §9.4.1 (`docs/spec/pdf.md`:17244) allows general graphics-state operators
//! inside a text object. `cm` is one (§8.4.4). The fixture is
//! `0 1 -1 0 0 0 cm` then `1 0 0 1 200 -20 Tm`. The text matrix's y is −20,
//! off the media box, until that rotation is applied — (x, y) becomes
//! (−y, x), so the origin lands at (20, 200). A reader that ignores `cm`
//! inside `BT`/`ET` drops the run as off-page.

mod common;

use pdf_oxide::PdfDocument;

fn stamp(show: &str) -> Vec<u8> {
    common::one_page(&format!(
        "BT /F1 12 Tf 72 700 Td (BODY) Tj ET\n\
         q BT 0 1 -1 0 0 0 cm 1 0 0 1 200 -20 Tm /F1 12 Tf {show} ET Q\n"
    ))
}

#[test]
fn test_a_literal_stamp_rotated_by_cm_inside_bt_is_extracted() {
    let doc = PdfDocument::from_bytes(stamp("(STAMP) Tj")).expect("parse");
    let text = doc.extract_text(0).expect("extract");
    assert!(text.contains("BODY"), "the upright body must still extract:\n{text:?}");
    assert!(
        text.contains("STAMP"),
        "the margin stamp is on the page once cm is applied inside BT; \
         without it the text matrix sits at y=-20 and the run is dropped:\n{text:?}"
    );
}

#[test]
fn test_a_hex_stamp_rotated_by_cm_inside_bt_is_extracted() {
    // TJ takes an array. `<6172586976>` is the bytes of "arXiv" (§7.3.4.3).
    let doc = PdfDocument::from_bytes(stamp("[<6172586976>] TJ")).expect("parse");
    let text = doc.extract_text(0).expect("extract");
    assert!(
        text.contains("arXiv"),
        "a hex-string TJ under the same rotation must decode to the stamp:\n{text:?}"
    );
}
