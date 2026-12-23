//! A PDF made from text or Markdown measures each word against the widths of
//! its font. The tables of the fourteen standard fonts were built again for
//! every measurement, three for each word, so that 150 paragraphs took a
//! minute to lay out in a release build.
//!
//! The cost is held against what the tables cost to build: two thousand words
//! are laid out in less time than a hundred sets of tables take.

mod common;

use common::cost::{least_costs, thread_cpu};
use pdf_oxide::api::Pdf;
use pdf_oxide::writer::FontManager;

fn assert_costs_less_than_a_hundred_font_tables(mut lay_out: impl FnMut(&str)) {
    let text = "lorem ipsum dolor sit amet\n".repeat(400);
    let (tables, layout) = least_costs(
        || {
            let start = thread_cpu();
            for _ in 0..100 {
                std::hint::black_box(FontManager::new());
            }
            thread_cpu() - start
        },
        || {
            let start = thread_cpu();
            lay_out(&text);
            thread_cpu() - start
        },
    );
    assert!(layout < tables, "2,000 words took {layout:?}, a hundred font tables {tables:?}");
}

#[test]
fn test_markdown_is_laid_out_without_building_the_font_tables_for_each_word() {
    assert_costs_less_than_a_hundred_font_tables(|text| {
        Pdf::from_markdown(text).unwrap();
    });
}

#[test]
fn test_text_is_laid_out_without_building_the_font_tables_for_each_word() {
    assert_costs_less_than_a_hundred_font_tables(|text| {
        Pdf::from_text(text).unwrap();
    });
}
