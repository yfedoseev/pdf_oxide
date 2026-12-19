//! A line drawn a few glyphs per run, each run started a point inside the
//! last glyph of the one before, at the same place on every page, is read in
//! place and whole. A run that began a point inside the one before covered a
//! quarter of that one-glyph run's box and was taken for an overlay drawn over
//! the text; repeating on every page, it was lifted to the page's end, and the
//! line read `t -harbour` with `ide` alone at the bottom. One run after another
//! on one baseline, in one size, overlapping by a fraction of an em, is the
//! line's next piece (ISO 32000-1 §9.4.4: the pen advances along the line).

mod common;

use pdf_oxide::PdfDocument;

fn extra(_page: usize) -> String {
    "BT /F1 10 Tf 72 700 Td (A short body line above the address line.) Tj ET\n\
     BT /F1 11 Tf 150.00 640 Td (h) Tj ET\n\
     BT /F1 11 Tf 155.12 640 Td (ttps:) Tj ET\n\
     BT /F1 11 Tf 174.91 640 Td (//exa) Tj ET\n\
     BT /F1 11 Tf 197.75 640 Td (mple.or) Tj ET\n\
     BT /F1 11 Tf 233.43 640 Td (g/cat) Tj ET\n\
     BT /F1 11 Tf 256.28 640 Td (alog/) Tj ET\n\
     BT /F1 11 Tf 279.13 640 Td (t) Tj ET\n\
     BT /F1 11 Tf 281.19 640 Td (ide) Tj ET\n\
     BT /F1 11 Tf 294.86 640 Td (-harbour/item) Tj ET\n\
     BT /F1 10 Tf 72 600 Td (Another body line below it, on every page.) Tj ET\n"
        .to_string()
}

#[test]
fn test_a_line_drawn_in_kerned_pieces_on_every_page_is_read_in_place() {
    let doc = PdfDocument::from_bytes(common::build_pdf_with_page_extras(3, extra)).unwrap();
    for page in 0..3 {
        let text = doc.extract_text(page).unwrap();
        assert!(
            text.contains("tide-harbour/item"),
            "page {page}: a piece lifted out of its line: {text:?}"
        );
        assert!(
            !text.lines().any(|l| l.trim() == "ide"),
            "page {page}: a piece read alone after the page: {text:?}"
        );
    }
}
