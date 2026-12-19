//! A short line of a figure set under a bulleted list, starting with a number
//! (`3.3 V` and a part's labels), stays out of the list item in Markdown.
//!
//! A pass that joins a short value line to the label line above it (an
//! amount under its caption) took the figure's first line for a value and the
//! list item for its label, and the item read on into the figure.

mod common;

use common::one_page;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

#[test]
fn test_a_figure_line_under_a_list_item_stays_out_of_the_item() {
    let content = "BT /F1 10 Tf 72 720 Td (The device answers in three bytes:) Tj ET\n\
                   BT /F1 10 Tf 88 700 Td (\\225) Tj ET\n\
                   BT /F1 10 Tf 98 700 Td (First byte: the address it was sent) Tj ET\n\
                   BT /F1 10 Tf 88 688 Td (\\225) Tj ET\n\
                   BT /F1 10 Tf 98 688 Td (Third byte: the device returns the low byte) Tj ET\n\
                   BT /F1 6 Tf 120 660 Td (3.3 V) Tj ET\n\
                   BT /F1 6 Tf 140 652 Td (Part) Tj ET\n\
                   BT /F1 6 Tf 160 645 Td (VDD) Tj ET\n";
    let doc = PdfDocument::from_bytes(one_page(content)).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    let item = md
        .lines()
        .find(|l| l.contains("Third byte"))
        .unwrap_or_else(|| panic!("item lost: {md:?}"));
    assert!(!item.contains("3.3 V"), "the figure's line joined the list item: {md:?}");
    assert!(md.contains("3.3 V"), "the figure's line is kept: {md:?}");
}
