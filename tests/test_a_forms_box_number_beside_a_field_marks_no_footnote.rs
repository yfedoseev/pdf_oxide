//! A form's small box number beside a field is not a footnote reference,
//! though the row of boxes at the page's foot opens with the same number. That
//! row carries more box numbers of the same small size along it, each before
//! its field's value; a note's mark opens its line once. Markdown and HTML
//! made the number a link to a "note" built from the row of boxes.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    common::one_page(
        "BT /F1 10 Tf 40 740 Td (Harbour dues slip for the quay berths and the river moorings of the year) Tj ET\n\
         BT /F1 10 Tf 40 700 Td (Fill in one slip for each boat that used a berth) Tj ET\n\
         BT /F1 10 Tf 40 686 Td (at the quay during the year and keep a copy) Tj ET\n\
         BT /F1 10 Tf 40 672 Td (with the harbour log for at least six years) Tj ET\n\
         BT /F1 7 Tf 40 500 Td (Berth total) Tj ET\n\
         BT /F1 5 Tf 90 504 Td (12) Tj ET\n\
         BT /F1 10 Tf 40 470 Td ($1.07) Tj ET\n\
         BT /F1 5 Tf 40 62 Td (12) Tj ET\n\
         BT /F1 9 Tf 52 60 Td (424242) Tj ET\n\
         BT /F1 5 Tf 140 62 Td (14) Tj ET\n\
         BT /F1 9 Tf 150 60 Td (77) Tj ET\n\
         BT /F1 5 Tf 180 62 Td (16) Tj ET\n\
         BT /F1 9 Tf 190 60 Td (O) Tj ET\n\
         BT /F1 7 Tf 205 60 Td (Read the notes on the next pages) Tj ET\n",
    )
}

#[test]
fn test_a_forms_box_number_beside_a_field_marks_no_footnote() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(!md.contains("[^12]"), "box number read as a footnote mark: {md:?}");
    assert!(md.contains("Read the notes on the next pages"), "foot line lost: {md:?}");
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(!html.contains("#fn-12"), "html box number read as a footnote mark: {html:?}");
}
