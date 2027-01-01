//! A word processor makes the italic of a face that has none by the text
//! matrix: `1 0 .33 1` leans every glyph forward (ISO 32000-1:2008 §8.3.3,
//! §9.4.4). Its characters and spans said they were upright.

mod common;

use common::raw_pdf::{one_page, HELVETICA};
use pdf_oxide::PdfDocument;

/// `HH H` drawn with `matrix` as the text matrix, under `ctm`, in Helvetica
/// or its oblique: whether each character and each span is italic.
fn italics(ctm: &str, font: &str, matrix: &str) -> (Vec<bool>, Vec<bool>) {
    let fonts = "/Resources << /Font << /F1 5 0 R /F2 6 0 R >> >>";
    let oblique = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique >>".to_vec();
    let content = format!("{ctm} cm BT {font} 12 Tf {matrix} 100 100 Tm [(HH)-300(H)] TJ ET");
    let page =
        PdfDocument::from_bytes(one_page(fonts, &content, HELVETICA, vec![oblique])).unwrap();
    let chars = page.extract_chars(0).unwrap();
    let spans = page.extract_spans(0).unwrap();
    assert!(!chars.is_empty() && !spans.is_empty(), "{ctm} {matrix}");
    (
        chars.iter().map(|c| c.is_italic).collect(),
        spans.iter().map(|s| s.is_italic).collect(),
    )
}

fn all(expected: bool, (chars, spans): (Vec<bool>, Vec<bool>)) -> bool {
    chars.iter().chain(&spans).all(|&italic| italic == expected)
}

const UPRIGHT_PAGE: &str = "1 0 0 1 0 0";
const FLIPPED_PAGE: &str = "1 0 0 -1 0 792";

#[test]
fn test_text_leaning_forward_is_italic() {
    for (ctm, matrix) in [
        (UPRIGHT_PAGE, "1 0 .33 1"),
        (UPRIGHT_PAGE, "1 0 .2126 1"),
        (UPRIGHT_PAGE, "12 0 4 12"),
        // Drawn upright on a page whose axis points down.
        (FLIPPED_PAGE, "1 0 .33 -1"),
        // Turned a quarter.
        (UPRIGHT_PAGE, "0 1 -1 .33"),
        // Slanted by the page's own matrix.
        ("1 0 .33 1 0 0", "1 0 0 1"),
    ] {
        assert!(all(true, italics(ctm, "/F1", matrix)), "{ctm} cm {matrix} Tm");
    }
}

#[test]
fn test_text_turned_scaled_or_leaning_back_is_not_italic() {
    for (ctm, matrix) in [
        (UPRIGHT_PAGE, "1 0 0 1"),
        (UPRIGHT_PAGE, "2 0 0 1"),
        (UPRIGHT_PAGE, "1 0 .05 1"),
        (UPRIGHT_PAGE, "1 0 -.33 1"),
        (UPRIGHT_PAGE, ".866 .5 -.5 .866"),
        (UPRIGHT_PAGE, "0 1 -1 0"),
        (FLIPPED_PAGE, "1 0 0 -1"),
    ] {
        assert!(all(false, italics(ctm, "/F1", matrix)), "{ctm} cm {matrix} Tm");
    }
}

#[test]
fn test_an_italic_font_stays_italic() {
    assert!(all(true, italics(UPRIGHT_PAGE, "/F2", "1 0 0 1")));
}

/// The space a gap reads as leans with the text, so a slanted phrase is one
/// span.
#[test]
fn test_a_slanted_phrase_is_one_span() {
    let (_, spans) = italics(UPRIGHT_PAGE, "/F1", "1 0 .33 1");
    assert_eq!(spans, [true]);
}
