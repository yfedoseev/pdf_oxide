//! A raised citation and the stacked scripts of a decimal are drawn against
//! their base, where the base's advance ends, and read on the base's line:
//! the paragraph is not split around them.

mod layout_support;

use layout_support::page_from_stream;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn markdown(content: &str) -> String {
    PdfDocument::from_bytes(page_from_stream(content))
        .unwrap()
        .to_markdown(0, &ConversionOptions::default())
        .unwrap()
}

#[test]
fn test_a_citation_raised_by_text_rise_stays_in_its_paragraph() {
    let md = markdown(
        "BT /F1 10 Tf 72 700 Td (The exchanger works by a strict one-way path) Tj ET\n\
         BT /F1 10 Tf 72 688 Td (antiport that drives contraction 52-) Tj /F1 7 Tf 3.6 Ts (54) Tj \
         0 Ts /F1 10 Tf (.) Tj ET\n\
         BT /F1 10 Tf 72 676 Td (A following sentence continues the same paragraph.) Tj ET\n",
    );
    let start = md.find("strict").expect("first line");
    let end = md.find("same paragraph").expect("last line");
    assert!(!md[start..end].contains("\n\n"), "the paragraph is split: {md:?}");
    assert!(md.contains("52-54") || md.contains("52- 54"), "{md:?}");
}

#[test]
fn test_a_decimal_with_stacked_scripts_beside_it_is_read_in_line() {
    // "7.5" at 12 pt ends at 200 + 12 * (0.556 + 0.278 + 0.556) = 216.68.
    let md = markdown(
        "BT /F1 10 Tf 72 700 Td (The measured value was) Tj ET\n\
         BT /F1 12 Tf 200 700 Td (7.5) Tj ET\n\
         BT /F1 7 Tf 216.68 704.5 Td (+1.17) Tj ET\n\
         BT /F1 7 Tf 216.68 697.5 Td (-0.88) Tj ET\n\
         BT /F1 10 Tf 245 700 Td (in these units.) Tj ET\n",
    );
    let at = md.find("7.5").expect("the number is whole");
    let tail = &md[at..];
    assert!(tail.contains("+1.17") && tail.contains("-0.88"), "{md:?}");
    let units = md.find("in these units").expect("the line's end");
    let last_script = md.rfind("-0.88").unwrap().max(md.rfind("+1.17").unwrap());
    assert!(last_script < units, "a script was read after the line's end: {md:?}");
}
