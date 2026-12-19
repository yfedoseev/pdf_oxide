//! Columns of vertical writing are lines in Markdown, as in text.
//!
//! A page of vertical Japanese sets one line of verse per column, the
//! columns of different lengths, close together. Text output gave each
//! column a line; Markdown joined neighbouring columns into one run of text,
//! two lines of verse read as one. A column of vertical writing (WMode 1,
//! ISO 32000-1:2008 §9.7.4.3) is a line: Markdown separates columns as it
//! separates the lines of a horizontal paragraph block.
//! A column's runs share no baseline with the next column's; two
//! neighbouring columns of one length end at one height, and Markdown, which
//! told lines apart by height alone, took them for one line.
//! The page: six columns of kana, from the right, 18 pt or 24 pt apart, of five to
//! sixteen glyphs each, two neighbours of one length.
//! Expected: in text and Markdown, each column's text is whole and no line
//! holds two columns.

mod common;

use common::scripts::{type0_page, Placed};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const COLUMNS: [&str; 6] = [
    "あかるいそらのした",
    "かぜがふく",
    "ひかりがゆれてはまたしずかになる",
    "とおくのやまなみがみえる",
    "みずのおとがきこえるよる",
    "ゆめのつづき",
];

fn page(pitch: f32) -> Vec<u8> {
    let runs: Vec<Placed> = COLUMNS
        .iter()
        .enumerate()
        .map(|(k, text)| Placed {
            x: 500.0 - pitch * k as f32,
            y: 720.0,
            size: 12.0,
            text: text.to_string(),
        })
        .collect();
    type0_page(&runs, true)
}

#[test]
fn test_columns_of_vertical_writing_are_lines_in_markdown() {
    columns_are_lines(18.0);
}

/// Columns a full glyph apart (a pitch of two em), as vertical Japanese is
/// often set: still one line each.
#[test]
fn test_columns_two_em_apart_are_lines_in_markdown() {
    columns_are_lines(24.0);
}

fn columns_are_lines(pitch: f32) {
    let doc = PdfDocument::from_bytes(page(pitch)).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    let text = doc.extract_text(0).expect("text");
    for (surface, out) in [("text", &text), ("markdown", &md)] {
        for column in COLUMNS {
            assert!(out.contains(column), "{surface}: `{column}` is not whole: {out}");
        }
        for line in out.lines() {
            let held = COLUMNS.iter().filter(|c| line.contains(*c)).count();
            assert!(held <= 1, "{surface}: one line holds {held} columns: `{line}` in {out}");
        }
    }
}
