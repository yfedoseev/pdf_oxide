//! A mark drawn as its own zero-width run after the letter it decorates stays
//! on that letter, where the next letter begins at the same x.
//!
//! Page: the word "Mandala" with dots below its `n` and `d`, written as a
//! producer that overlays marks writes it: a run `Man`, the dot as its own
//! run placed (by `Td`) at the right edge of the `n` and slightly above the
//! baseline, the letter `d` beginning at that edge, a second dot at the right
//! edge of the `d`, then the rest of the word. Expected from `extract_text`:
//! the word with its dots under the `n` and the `d`, not under the letters
//! that begin where those end.
//!
//! ISO 32000-1:2008 §9.4.4 (a run is placed by its origin; its outline lies
//! wherever the font draws it); Unicode: a combining mark follows its base.

mod common;

use common::scripts::type0_page_from_stream;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let stream = "BT /F1 1 Tf 11 0 0 11 78 700 Tm\n\
        [\u{27E8}Ma\u{27E9} -19 \u{27E8}n\u{27E9}] TJ\n\
        1.5 0.045 Td \u{27E8}\u{323}\u{27E9} Tj\n\
        0 -0.045 TD \u{27E8}d\u{27E9} Tj\n\
        0.5 0.045 Td \u{27E8}\u{323}\u{27E9} Tj\n\
        T*\n\
        [\u{27E8}a\u{27E9} -2 \u{27E8}l\u{27E9} -9 \u{27E8}a\u{27E9}] TJ\n\
        ET\n";
    type0_page_from_stream(stream, false)
}

#[test]
fn test_a_dot_below_drawn_after_its_base_stays_on_that_base() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("Ma\u{1E47}\u{1E0D}ala"), "{text:?}");
}
