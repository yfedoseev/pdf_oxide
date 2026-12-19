//! The column search reads about as many obstacles per candidate on a page
//! of eight times the words.
//!
//! The column finder searches a page's empty rectangles among the boxes of
//! its text; a page whose words are each drawn by their own `BT … ET` gives
//! it a box per word. Each candidate rectangle kept the list of every
//! obstacle that may lie inside it and read the whole list twice, to pick
//! the obstacle nearest its centre and to split it, so the reads per
//! candidate grew with the page's words.
//!
//! Two columns of 200 lines, eight words each, drawn one text object per
//! word and one show per line. The work is counted, not timed: the obstacles
//! the search reads, which for the per-word page may be at most 1.5 times the
//! per-line page's (it was 2.3 times).

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

const WORDS_PER_LINE: usize = 8;

/// `lines` lines in two columns, eight words each; each word its own text
/// object, or each line one show.
fn page(lines: usize, per_word: bool) -> Vec<u8> {
    let per_column = lines.div_ceil(2);
    let height = 60.0 + 11.0 * per_column as f64;
    let mut content = String::new();
    for l in 0..lines {
        let (column, row) = (l / per_column, l % per_column);
        let (x, y) = (40.0 + 300.0 * column as f64, height - 30.0 - 11.0 * row as f64);
        let words: Vec<String> = (0..WORDS_PER_LINE).map(|w| format!("w{l}x{w}")).collect();
        if per_word {
            // Helvetica at 8 pt: each word is drawn where the line's one show
            // would put it, a space (2.224 pt) after the previous.
            let mut at = x;
            for w in &words {
                content.push_str(&format!("BT /F1 8 Tf {at:.3} {y} Td ({w}) Tj ET\n"));
                at += word_width(w) + 2.224;
            }
        } else {
            content.push_str(&format!("BT /F1 8 Tf {x} {y} Td ({}) Tj ET\n", words.join(" ")));
        }
    }
    common::sized_page(&content, (640.0, height), "", "", &[])
}

/// A word's width in Helvetica at 8 pt: `w` 722, `x` 500, digits 556 (/1000 em).
fn word_width(word: &str) -> f64 {
    word.chars()
        .map(|c| match c {
            'w' => 0.722,
            'x' => 0.5,
            _ => 0.556,
        })
        .sum::<f64>()
        * 8.0
}

/// The obstacles the column search reads for the page, and the words read.
fn reads(lines: usize, per_word: bool) -> usize {
    let doc = PdfDocument::from_bytes(page(lines, per_word)).expect("open");
    pdf_oxide::work::reset();
    let text = doc.extract_text(0).expect("text");
    let words = text
        .split_whitespace()
        .filter(|w| w.starts_with('w'))
        .count();
    assert_eq!(words, lines * WORDS_PER_LINE, "every word is read");
    let reads = pdf_oxide::work::count(pdf_oxide::work::Work::CoverObstacleReads);
    assert!(reads > 0, "the column search runs");
    reads
}

#[test]
fn test_words_drawn_one_per_text_object_cost_the_column_search_about_what_their_lines_cost() {
    let lines = 200;
    let (words, whole) = (reads(lines, true), reads(lines, false));
    assert!(
        2 * words <= 3 * whole,
        "the search read {words} obstacles for one text object per word, {whole} for one show per line"
    );
}
