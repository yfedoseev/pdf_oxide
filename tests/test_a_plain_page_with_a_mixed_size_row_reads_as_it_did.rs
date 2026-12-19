//! Guards for the row sort: a single-column untagged page with a row of
//! mixed sizes (a superscript marker, a footnote mark, a larger initial)
//! reads in the same order on every surface, top to bottom and left to
//! right along each row.

mod layout_support;

use layout_support::{in_order, page_from_stream};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::ReadingOrder;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    page_from_stream(
        "BT /F1 10 Tf 72 700 Td (The energy is E = mc) Tj ET\n\
         BT /F1 7 Tf 166.76 703.5 Td (2) Tj ET\n\
         BT /F1 10 Tf 170.7 700 Td (in these units.) Tj ET\n\
         BT /F1 10 Tf 72 686 Td (A second line follows with a note) Tj ET\n\
         BT /F1 7 Tf 216.5 689.5 Td (1) Tj ET\n\
         BT /F1 10 Tf 220.4 686 Td (here.) Tj ET\n\
         BT /F1 10 Tf 72 672 Td (The last line ends the page.) Tj ET\n",
    )
}

#[test]
fn test_a_row_with_a_superscript_reads_along_the_row_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = ConversionOptions::default();
    let spans: String = doc
        .extract_spans_with_reading_order(0, ReadingOrder::TopToBottom)
        .unwrap()
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    for (what, out) in [
        ("top-to-bottom spans", spans),
        ("extract_text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        if let Err(e) = in_order(
            &out,
            &[
                "The energy",
                "mc",
                "2",
                "in these units",
                "A second line",
                "1",
                "here.",
                "The last line",
            ],
        ) {
            panic!("{what}: {e}");
        }
    }
}
