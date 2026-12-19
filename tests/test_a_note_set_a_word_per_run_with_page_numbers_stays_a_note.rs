//! A footnote set a word per run, loosely, whose text names page numbers in
//! the note's own size (`See pages 12 and 14`), stays a note. A row of a
//! form's box numbers, which is no note, sets each number before a larger
//! field value; numbers that run on in the note's size are its text.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    common::one_page(
        "BT /F1 10 Tf 72 700 Td (The river carries silt down past the old mill and the stone bridge) Tj ET\n\
         BT /F1 10 Tf 72 686 Td (before it reaches the harbour, where the dredgers keep the channel open) Tj ET\n\
         BT /F1 10 Tf 72 672 Td (for the boats that come in on every tide) Tj /F1 7 Tf 4 Ts (1) Tj 0 Ts ET\n\
         BT /F1 10 Tf 72 658 Td (and leave again before the water falls too far.) Tj ET\n\
         BT /F1 7 Tf 72.00 60 Td (1) Tj ET\n\
         BT /F1 7 Tf 82.89 60 Td (See) Tj ET\n\
         BT /F1 7 Tf 102.34 60 Td (pages) Tj ET\n\
         BT /F1 7 Tf 128.41 60 Td (12) Tj ET\n\
         BT /F1 7 Tf 143.20 60 Td (and) Tj ET\n\
         BT /F1 7 Tf 161.87 60 Td (14) Tj ET\n\
         BT /F1 7 Tf 176.66 60 Td (of) Tj ET\n\
         BT /F1 7 Tf 189.49 60 Td (the) Tj ET\n\
         BT /F1 7 Tf 206.22 60 Td (harbour) Tj ET\n\
         BT /F1 7 Tf 237.35 60 Td (log.) Tj ET\n",
    )
}

#[test]
fn test_a_note_set_a_word_per_run_with_page_numbers_stays_a_note() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("tide[^1]"), "the note's mark was not linked: {md}");
    assert!(md.contains("[^1]: See pages 12 and 14"), "the note was lost: {md}");
}
