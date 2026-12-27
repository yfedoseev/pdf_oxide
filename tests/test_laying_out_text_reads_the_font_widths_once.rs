#![cfg(feature = "test-support")]
//! A PDF made from text or Markdown measures each word against the widths of
//! its font. The tables of the fourteen standard fonts were built again for
//! every measurement, three for each word, so that 150 paragraphs took a
//! minute to lay out in a release build.

use pdf_oxide::api::Pdf;
use pdf_oxide::work::{self, Work};

/// How often laying out two thousand words builds the tables of a process that
/// has laid out a text before.
fn tables_built(lay_out: impl Fn(&str)) -> usize {
    let text = "lorem ipsum dolor sit amet\n".repeat(400);
    lay_out(&text);
    work::reset();
    lay_out(&text);
    work::count(Work::StandardFontSetups)
}

#[test]
fn test_markdown_is_laid_out_without_building_the_font_tables_for_each_word() {
    let built = tables_built(|text| {
        Pdf::from_markdown(text).unwrap();
    });
    assert_eq!(built, 0);
}

#[test]
fn test_text_is_laid_out_without_building_the_font_tables_for_each_word() {
    let built = tables_built(|text| {
        Pdf::from_text(text).unwrap();
    });
    assert_eq!(built, 0);
}
