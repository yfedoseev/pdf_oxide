//! A number in a `TJ` array is subtracted from the vertical coordinate in
//! vertical writing, so a positive one opens a gap down the line and a negative
//! one closes it up (ISO 32000-1:2008 §9.4.3, Table 109).

use pdf_oxide::document::PdfDocument;

mod common;
use common::raw_pdf::one_page;

const FONT: &str = "<< /Type /Font /Subtype /Type0 /BaseFont /Song /Encoding /UniGB-UCS2-V \
    /DescendantFonts [<< /Type /Font /Subtype /CIDFontType0 /BaseFont /Song \
    /CIDSystemInfo << /Registry (Adobe) /Ordering (GB1) /Supplement 2 >> /DW 1000 >>] >>";

fn page(show: &str) -> PdfDocument {
    let content = format!("BT /F1 12 Tf 1 0 0 1 100 700 Tm {show} ET");
    let resources = "/Resources << /Font << /F1 5 0 R >> >>";
    PdfDocument::from_bytes(one_page(resources, &content, FONT, vec![])).expect("open")
}

fn characters(show: &str) -> String {
    let chars = page(show).extract_chars(0).expect("characters");
    chars.iter().map(|c| c.char).collect()
}

fn text(show: &str) -> String {
    page(show)
        .extract_text(0)
        .expect("text")
        .trim_end()
        .to_string()
}

#[test]
fn test_a_positive_number_opens_a_word_gap() {
    assert_eq!(characters("[<4E00> 500 <4E8C>] TJ"), "一 二");
    assert_eq!(characters("[<00610062> 500 <00630064>] TJ"), "ab cd");
    assert_eq!(text("[<00610062> 500 <00630064>] TJ"), "ab cd");
}

#[test]
fn test_a_negative_number_opens_none() {
    assert_eq!(characters("[<4E00> -300 <4E8C>] TJ"), "一二");
    assert_eq!(characters("[<00610062> -300 <00630064>] TJ"), "abcd");
    assert_eq!(text("[<00610062> -300 <00630064>] TJ"), "abcd");
}

/// A positive `Tc` draws the glyphs of a vertical line together (§9.3.2): a
/// number that only gives that back is no gap, and a larger one is.
#[test]
fn test_a_number_is_weighed_against_the_spacing_of_the_line() {
    for (show, expected) in [
        ("2.4 Tc [<00610062> 200 <00630064>] TJ", "abcd"),
        ("2.4 Tc [<00610062> 500 <00630064>] TJ", "ab cd"),
        ("-2.4 Tc [<00610062> 200 <00630064>] TJ", "ab cd"),
        ("-2.4 Tc [<00610062> -200 <00630064>] TJ", "abcd"),
    ] {
        assert_eq!(characters(show), expected, "{show}");
        assert_eq!(text(show), expected, "{show}");
    }
}

/// A stroke set a gap away from the sign before it strikes the sign after it,
/// which the text of the page gives as one character.
#[test]
fn test_a_mark_after_a_gap_does_not_join_the_sign_before_it() {
    let show = "[<2225> 500 <0338003D>] TJ";
    assert_eq!(characters(show), "∥ \u{338}=");
    assert_eq!(text(show), "∥ ≠");
}
