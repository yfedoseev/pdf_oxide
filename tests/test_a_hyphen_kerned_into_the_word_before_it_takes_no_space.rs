//! A hyphen drawn a point and a half inside the last letter of the run before
//! it, in a font with real metrics, joins the compound it opens. The overlap
//! was taken for a width-table artefact and a space put before the hyphen
//! (`Two -Step`); an overlap of a fraction of an em between runs of one
//! face with true advances is the font's kerning (ISO 32000-1 §9.4.4).

mod common;

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    common::one_page(
        "BT /F1 10 Tf 72 700 Td (Every morning we run the) Tj ET\n\
         BT /F1 10 Tf 72 686 Td (Our Two) Tj 36.95 0 Td (-) Tj 3.33 0 Td \
         (Step walk around the park) Tj ET\n\
         BT /F1 10 Tf 72 672 Td (and then we walk back home.) Tj ET\n",
    )
}

#[test]
fn test_a_hyphen_kerned_into_the_word_before_it_takes_no_space() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("Two-Step walk"), "space put before a kerned hyphen: {text:?}");
}
