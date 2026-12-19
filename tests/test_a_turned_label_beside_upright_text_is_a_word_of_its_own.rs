//! A label turned a quarter up a table's margin, standing beside the upright
//! text of its row, is a word of its own. A turned run's stored box is laid
//! along x, so its end measured two points from the cell text beside it and
//! the two were glued into one word (`TueCalm day`); the glyphs of one word
//! advance along one direction (ISO 32000-1 §9.4.4).

mod common;

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    common::one_page(
        "BT /F1 16 Tf 40 760 Td (Weekly plan) Tj ET\n\
         BT /F1 9 Tf 85 700 Td (Swim two thousand metres easy) Tj ET\n\
         BT /F1 9 Tf 85 688 Td (with a long warm down at the end) Tj ET\n\
         BT /F1 16 Tf 85 607 Td (Calm day) Tj ET\n\
         BT /F1 12 Tf 0 1 -1 0 62.32 599.65 Tm (Tue) Tj ET\n\
         BT /F1 9 Tf 85 552 Td (Run forty minutes with a warm up) Tj ET\n\
         BT /F1 9 Tf 85 540 Td (of fifteen minutes in zone two) Tj ET\n",
    )
}

#[test]
fn test_a_turned_label_beside_upright_text_is_a_word_of_its_own() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(!text.contains("TueCalm"), "turned label glued to the cell text: {text:?}");
    assert!(text.contains("Calm day"), "cell text lost: {text:?}");
    assert!(text.contains("Tue"), "turned label lost: {text:?}");
}
