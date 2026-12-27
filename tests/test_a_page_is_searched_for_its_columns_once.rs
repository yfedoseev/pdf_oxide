//! A page of many small boxes is searched for its columns once, and its
//! blocks are compared only where one may be the other's strip of labels.
//!
//! The search splits the page about its boxes, and different splits lead to
//! the same empty rectangle: on a form of small boxes three out of four are
//! ones examined before. The page's order in HTML needs the search twice and
//! makes it once. The work is counted, not timed.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::work::{self, Work};
use pdf_oxide::PdfDocument;

/// Two columns of `rows` lines, each word a text object of its own.
fn page(rows: usize) -> Vec<u8> {
    let mut content = String::new();
    for row in 0..rows {
        let y = 760 - 9 * row;
        for (column, left) in [40, 330].into_iter().enumerate() {
            for word in 0..6 {
                // Words of different lengths, so that few edges line up.
                let letters = 3 + (5 * row + 3 * word + column) % 6;
                let text = &"abcdefghij"[..letters];
                let x = left + 42 * word + (row * 3 + word) % 7;
                content.push_str(&format!("BT /F1 7 Tf {x} {y} Td ({text}) Tj ET\n"));
            }
        }
    }
    common::one_page(&content)
}

/// The words between the tags of `html`.
fn words_of(html: &str) -> Vec<String> {
    let after_tags = html.split('<').filter_map(|part| part.split_once('>'));
    after_tags
        .flat_map(|(_, text)| text.split_whitespace())
        .map(str::to_string)
        .collect()
}

/// The work of kind `kinds` done to give `content` as HTML.
fn work_of<const N: usize>(content: Vec<u8>, kinds: [Work; N]) -> [usize; N] {
    let doc = PdfDocument::from_bytes(content).expect("open");
    work::reset();
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    let done = kinds.map(work::count);
    // Every word is there, whatever order the page is given in.
    let mut words = words_of(&html);
    words.sort_unstable();
    let mut drawn = doc.extract_words(0).expect("words");
    drawn.sort_unstable_by(|a, b| a.text.cmp(&b.text));
    assert!(words.iter().eq(drawn.iter().map(|word| &word.text)));
    done
}

#[test]
fn test_a_page_is_searched_once_and_no_rectangle_twice() {
    let [searches, rectangles] =
        work_of(page(80), [Work::SeparatorSearches, Work::CoverCandidates]);
    assert_eq!(searches, 1);
    // Each examined as often as it was found, and in two searches: 54,000.
    assert!(rectangles <= 15_000, "{rectangles} rectangles examined");
}

/// Single words all over the page: none has the two lines of a strip of
/// labels, so none is compared with the others, as all of them
/// were. Three labels beside three lines are one strip, and are compared.
#[test]
fn test_only_a_block_that_can_be_a_strip_is_compared() {
    let mut content = String::new();
    for row in 0..14 {
        for column in 0..6 {
            let (x, y) = (40 + 90 * column + 5 * (row % 3), 750 - 40 * row);
            content.push_str(&format!("BT /F1 7 Tf {x} {y} Td (abc) Tj ET\n"));
        }
    }
    let words = work_of(common::one_page(&content), [Work::StripPairs]);
    for (line, label) in ["7.", "8.", "9."].into_iter().enumerate() {
        let y = 160 - 9 * line;
        content.push_str(&format!("BT /F1 7 Tf 40 {y} Td ({label}) Tj ET\n"));
        content.push_str(&format!("BT /F1 7 Tf 58 {y} Td (abc abcd abcde abc abcdef) Tj ET\n"));
    }
    let [with_labels] = work_of(common::one_page(&content), [Work::StripPairs]);
    assert_eq!(words, [0]);
    assert!(with_labels > 0 && with_labels < 1_000, "{with_labels} pairs");
}
