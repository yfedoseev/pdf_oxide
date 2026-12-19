//! A footnote's text is joined from its runs as the line draws them: a
//! subscript set against its base (`H` then a lowered `2`) stays one word with
//! it, and a space appears only where the line has one. The note's runs were
//! joined with a space between every two, and a formula in a note read
//! `H 2 O` in Markdown and HTML while the body and the plain text read `H2O`.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    common::one_page(
        "BT /F1 10 Tf 72 700 Td (The river runs past the old mill and the stone bridge) Tj ET\n\
         BT /F1 10 Tf 72 686 Td (before it turns west toward the wide and sandy delta) Tj ET\n\
         BT /F1 10 Tf 72 672 Td (where the water slows and the salt marsh begins) Tj ET\n\
         BT /F1 10 Tf 72 658 Td (and the tide carries fine silt back up the channel) Tj \
         /F1 6 Tf 4 Ts (2) Tj 0 Ts ET\n\
         BT /F1 10 Tf 72 644 Td (twice a day through every season of the year) Tj ET\n\
         BT /F1 10 Tf 72 630 Td (so the banks shift a little after every storm) Tj ET\n\
         BT /F1 6 Tf 72 60 Td (2) Tj ET\n\
         BT /F1 8 Tf 80 60 Td (Measured as H) Tj /F1 5 Tf -0.5 Ts (2) Tj \
         /F1 8 Tf 0 Ts (O by weight at the gauge.) Tj ET\n",
    )
}

#[test]
fn test_a_subscript_in_a_footnote_stays_against_its_base() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(
        md.contains("[^2]: Measured as H2O by weight"),
        "note text split at its subscript: {md:?}"
    );
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(!html.contains("H 2 O"), "html note text split at its subscript: {html:?}");
    assert!(html.contains("H2O by weight"), "html note text lost: {html:?}");
}
