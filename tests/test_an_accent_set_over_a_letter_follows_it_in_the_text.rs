//! A spacing accent drawn at the origin of the letter after it, as a formula
//! sets an accented symbol (`F` with a circumflex, which has no precomposed
//! form), reads as the letter followed by its combining mark (§9.10.2; a
//! combining mark follows its base). The run then carries no glyph origins:
//! the mark has none of its own on the letter. Given the letter's, the mark's
//! box opened before the letter's and the text put the accent first.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

/// `Enc(`, then the circumflex (WinAnsi 0x88, U+02C6) and `F` drawn at one
/// origin, then `*)`, all on one line.
fn accented_formula() -> Vec<u8> {
    one_page(
        "BT /F1 10 Tf 72 700 Td (Enc\\() Tj ET \
         BT /F1 10 Tf 93.9 700 Td (\\210) Tj ET \
         BT /F1 10 Tf 93.9 700 Td (F) Tj ET \
         BT /F1 10 Tf 100.0 700 Td (*\\)) Tj ET",
    )
}

#[test]
fn test_an_accent_set_over_a_letter_follows_it_in_the_text() {
    let doc = PdfDocument::from_bytes(accented_formula()).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("F\u{0302}"), "the mark follows its letter: {text:?}");
    assert!(!text.contains("\u{0302}F"), "the mark never opens the letter: {text:?}");
    let spans = doc.extract_spans(0).expect("spans");
    for s in spans.iter().filter(|s| s.text.contains('\u{0302}')) {
        assert!(s.char_x_offsets.is_empty(), "{s:?}");
    }
}
