//! Centred lines of a title page, their words spread apart, are no table.
//!
//! A title page sets a publisher's imprint as short centred lines whose
//! words stand far apart, under a block of body text. Read as a block of
//! its own, the gaps between the words looked like column gutters and the
//! lines came out as a Markdown table, one word to a cell. A table's
//! columns line up from row to row; the words of centred lines of
//! different lengths do not.
//! The page: a paragraph, then well below it three centred lines of two to
//! four words with wide gaps between the words, and a footer line.
//! Expected: no table, and every word read once in Markdown.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// The imprint's lines, word by word; each is centred on the page with a
/// wide gap between its words.
const IMPRINT: [&[&str]; 3] = [
    &["PORTLAND", "HARBOR"],
    &["GREENE,", "WALKER", "&", "SONS"],
    &["210", "RIVER", "STREET"],
];

fn page() -> Vec<u8> {
    let mut c = String::new();
    for (k, line) in [
        "The tale is told again for readers young and old, with the",
        "pictures drawn for the first printing of the book.",
    ]
    .iter()
    .enumerate()
    {
        let y = 600 - 14 * k as i32;
        c.push_str(&format!("BT /F1 11 Tf 72 {y} Td ({line}) Tj ET\n"));
    }
    // Words of 10 pt capitals, about 7 pt a letter, with 30 pt between
    // words, each line centred on x = 306.
    for (k, words) in IMPRINT.iter().enumerate() {
        let y = 300 - 22 * k as i32;
        let width: f32 = words.iter().map(|w| 7.0 * w.len() as f32).sum::<f32>()
            + 30.0 * (words.len() - 1) as f32;
        let mut x = 306.0 - width / 2.0;
        for w in words.iter() {
            c.push_str(&format!("BT /F1 10 Tf {x:.1} {y} Td ({w}) Tj ET\n"));
            x += 7.0 * w.len() as f32 + 30.0;
        }
    }
    c.push_str("BT /F1 9 Tf 290 60 Td (1925) Tj ET\n");
    common::one_page(&c)
}

#[test]
fn test_centered_title_lines_with_spread_words_are_no_table() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert!(!md.contains('|'), "the imprint was written as a table: {md}");
    for word in IMPRINT.iter().flat_map(|l| l.iter()) {
        assert_eq!(md.matches(word).count(), 1, "{word} not read once: {md}");
    }
}
