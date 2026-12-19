//! Words of a right-to-left script come out of word extraction whole and in
//! their logical order.
//!
//! The lines are drawn as producers draw them: the glyphs in visual order,
//! left to right as they stand on the page. Word extraction joins the glyphs
//! of one word across the gaps the font's advances leave and splits only at
//! the word spaces (ISO 32000-1:2008 §9.4.4); the order of the letters inside
//! a word is the logical one (§9.10 gives the characters, UAX #9 their
//! order). A guard that undoes a join when the pen moves back is for runs
//! drawn left to right and must not cut a right-to-left word.

mod common;

use common::scripts::{type0_page, Placed};
use pdf_oxide::PdfDocument;

const SIZE: f32 = 12.0;

/// Three lines of four invented words each, letters of the Arabic alphabet.
const LINES: [[&str; 4]; 3] = [
    [
        "\u{0628}\u{062A}\u{062B}",
        "\u{062C}\u{062D}\u{062E}",
        "\u{062F}\u{0630}\u{0631}",
        "\u{0632}\u{0633}\u{0634}",
    ],
    [
        "\u{0635}\u{0636}\u{0637}",
        "\u{0638}\u{0639}\u{063A}",
        "\u{0641}\u{0642}\u{0643}",
        "\u{0644}\u{0645}\u{0646}",
    ],
    [
        "\u{0647}\u{0648}\u{064A}",
        "\u{0628}\u{0644}\u{0645}",
        "\u{0633}\u{0631}\u{062F}",
        "\u{0646}\u{0648}\u{0631}",
    ],
];

fn page() -> Vec<u8> {
    let runs: Vec<Placed> = LINES
        .iter()
        .enumerate()
        .map(|(i, words)| {
            Placed::right_aligned(500.0, 700.0 - 20.0 * i as f32, SIZE, words.join(" "))
        })
        .collect();
    type0_page(&runs, false)
}

#[test]
fn test_right_to_left_words_are_extracted_whole_in_logical_order() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let words: Vec<String> = doc
        .extract_words(0)
        .expect("words")
        .iter()
        .map(|w| w.text.trim().to_string())
        .filter(|w| !w.is_empty())
        .collect();
    for word in LINES.iter().flatten() {
        assert!(words.iter().any(|w| w == word), "{word} is not a whole word: {words:?}");
    }
    assert_eq!(words.len(), 12, "a word was split or joined: {words:?}");
}

#[test]
fn test_right_to_left_lines_keep_every_letter_in_text() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    for word in LINES.iter().flatten() {
        assert!(text.contains(word), "{word} is not read in logical order: {text}");
    }
}
