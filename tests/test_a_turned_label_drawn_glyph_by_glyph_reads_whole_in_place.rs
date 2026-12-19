//! An axis label turned up the page, drawn one glyph per text object inside
//! the width of the upright text around it, reads whole and in order. Read in
//! place, its glyphs were sorted as if they were upright rows and the label
//! came apart (`N)` with the `(` two rows down); the glyphs of a turned line
//! advance along its own direction (ISO 32000-1 §9.4.4) and are one line.

mod common;

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    common::one_page(
        "BT /F1 10 Tf 72 700 Td (The pull on each mooring rope was measured at the harbour wall.) Tj ET\n\
         BT /F1 10 Tf 72 686 Td (Each rope was tested five times at every state of the tide.) Tj ET\n\
         BT /F1 8 Tf 0 1 -1 0 188.41 438.16 Tm (\\() Tj ET\n\
         BT /F1 8 Tf 0 1 -1 0 188.41 440.82 Tm (N) Tj ET\n\
         BT /F1 8 Tf 0 1 -1 0 188.41 446.60 Tm (\\)) Tj ET\n\
         BT /F1 8 Tf 196 420 Td (2) Tj ET\n\
         BT /F1 8 Tf 196 440 Td (3) Tj ET\n\
         BT /F1 8 Tf 196 460 Td (4) Tj ET\n\
         BT /F1 8 Tf 210 400 Td (North   South   River) Tj ET\n\
         BT /F1 10 Tf 72 360 Td (Figure 4: The pull on the ropes at each pier over one tide.) Tj ET\n",
    )
}

#[test]
fn test_a_turned_label_drawn_glyph_by_glyph_reads_whole_in_place() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("(N)"), "turned label came apart: {text:?}");
    let md = doc
        .to_markdown(0, &pdf_oxide::converters::ConversionOptions::default())
        .unwrap();
    assert!(md.contains("(N)"), "turned label came apart in markdown: {md:?}");
    let html = doc
        .to_html(0, &pdf_oxide::converters::ConversionOptions::default())
        .unwrap();
    assert!(html.contains("(N)"), "turned label came apart in html: {html:?}");
}
