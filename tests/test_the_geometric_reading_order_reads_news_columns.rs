//! The column-aware geometric reading order, chosen explicitly, reads a page
//! of two or three columns column by column, and reads a page whose headline
//! spans some of its columns band by band: the headline, the columns under
//! it, then what stands beside or below. A form of labels and values a few
//! lines apart, and a single column, still read row by row.

mod common;

use common::news_page::{assert_in_order, bold, column, news_pdf, text, Mark};
use pdf_oxide::pipeline::{
    ReadingOrderContext, ReadingOrderStrategyType, TextPipeline, TextPipelineConfig,
};
use pdf_oxide::PdfDocument;

/// The page's runs in the order the geometric strategy reads them, one run
/// per line of the result.
fn geometric_order(marks: Vec<Mark>) -> String {
    let doc = PdfDocument::from_bytes(news_pdf(&[marks])).expect("the page parses");
    let spans = doc.extract_spans(0).expect("spans");
    let mut config = TextPipelineConfig::default();
    config.reading_order.strategy = ReadingOrderStrategyType::Geometric;
    let ordered = TextPipeline::with_config(config)
        .process(spans, ReadingOrderContext::new())
        .expect("ordered");
    ordered
        .iter()
        .map(|o| o.span.text.trim().to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn test_two_columns_of_prose_are_read_column_by_column() {
    let mut page = column("LA", 54.0, 700.0, 10.0, 12.0, 12);
    page.extend(column("RB", 320.0, 700.0, 10.0, 12.0, 12));
    let got = geometric_order(page);
    assert_in_order(&got, &["LA01", "LA12", "RB01", "RB12"]);
}

#[test]
fn test_three_columns_of_prose_are_read_column_by_column() {
    let mut page = column("CA", 36.0, 700.0, 9.0, 11.0, 14);
    page.extend(column("CB", 222.0, 700.0, 9.0, 11.0, 14));
    page.extend(column("CC", 408.0, 700.0, 9.0, 11.0, 14));
    let got = geometric_order(page);
    assert_in_order(&got, &["CA01", "CA14", "CB01", "CB14", "CC01", "CC14"]);
}

#[test]
fn test_a_banner_over_two_columns_is_read_before_them() {
    let mut page = vec![bold(54.0, 740.0, 24.0, "Banner over the whole page width")];
    page.extend(column("LA", 54.0, 700.0, 10.0, 12.0, 12));
    page.extend(column("RB", 320.0, 700.0, 10.0, 12.0, 12));
    let got = geometric_order(page);
    assert_in_order(&got, &["Banner over", "LA01", "LA12", "RB01", "RB12"]);
}

/// A headline over the first two of three columns, its story under it, and
/// a second story with its own headline in the third column: the first
/// story is read whole before the second.
#[test]
fn test_a_headline_over_two_of_three_columns_keeps_its_story_together() {
    let mut page = vec![bold(36.0, 740.0, 22.0, "Lead story set across two")];
    page.extend(column("AA", 36.0, 705.0, 9.0, 11.0, 16));
    page.extend(column("AB", 222.0, 705.0, 9.0, 11.0, 16));
    page.push(bold(408.0, 740.0, 14.0, "Second story"));
    page.extend(column("BC", 408.0, 715.0, 9.0, 11.0, 18));
    let got = geometric_order(page);
    assert_in_order(
        &got,
        &[
            "Lead story",
            "AA01",
            "AA16",
            "AB01",
            "AB16",
            "Second story",
            "BC01",
            "BC18",
        ],
    );
}

/// A headline across both columns in the middle of the page opens a second
/// story: the columns above it are read, then the headline, then the columns
/// under it.
#[test]
fn test_a_headline_across_the_page_between_two_stories_splits_the_columns() {
    let mut page = column("UA", 54.0, 720.0, 10.0, 12.0, 10);
    page.extend(column("UB", 320.0, 720.0, 10.0, 12.0, 10));
    page.push(bold(54.0, 570.0, 22.0, "Second story set across the page"));
    page.extend(column("DA", 54.0, 535.0, 10.0, 12.0, 10));
    page.extend(column("DB", 320.0, 535.0, 10.0, 12.0, 10));
    let got = geometric_order(page);
    assert_in_order(
        &got,
        &[
            "UA01",
            "UA10",
            "UB01",
            "UB10",
            "Second story",
            "DA01",
            "DA10",
            "DB01",
            "DB10",
        ],
    );
}

/// A headline over two of three columns that runs a little into the gutter
/// beside them: the third column is still read after the first two, not
/// beside the headline.
#[test]
fn test_a_headline_running_into_the_gutter_keeps_its_story_together() {
    let mut page = vec![bold(36.0, 740.0, 22.0, "Lead story set across two lines")];
    page.extend(column("AA", 36.0, 705.0, 9.0, 11.0, 16));
    page.extend(column("AB", 222.0, 705.0, 9.0, 11.0, 16));
    // The headline ends near x = 362, five points short of the third column.
    page.extend(column("BC", 368.0, 740.0, 9.0, 11.0, 20));
    let got = geometric_order(page);
    assert_in_order(&got, &["Lead story", "AA01", "AA16", "AB01", "AB16", "BC01", "BC20"]);
}

/// Guard: a list whose numbers are runs of their own, its items at a
/// paragraph's pitch, is read item by item.
#[test]
fn test_a_list_with_its_numbers_drawn_apart_is_read_item_by_item() {
    let mut page = Vec::new();
    for (k, item) in [
        "the first item of the list runs on",
        "the second item is a little shorter",
        "the third item of the list runs on too",
        "the fourth item closes the list",
    ]
    .iter()
    .enumerate()
    {
        let y = 700.0 - 13.0 * k as f32;
        page.push(text(72.0, y, 10.0, &format!("{}.", k + 1)));
        page.push(text(96.0, y, 10.0, item));
    }
    let got = geometric_order(page);
    assert_in_order(
        &got,
        &[
            "1.",
            "the first item",
            "2.",
            "the second item",
            "3.",
            "the third item",
        ],
    );
}

/// Guard: a form of labels and values set several lines apart is read row
/// by row, each label beside its value.
#[test]
fn test_a_form_of_labels_and_values_is_still_read_row_by_row() {
    let mut page = Vec::new();
    for (k, (label, value)) in [
        ("Name of holder", "First value"),
        ("Address of holder", "Second value"),
        ("Date of issue", "Third value"),
        ("Place of issue", "Fourth value"),
    ]
    .iter()
    .enumerate()
    {
        let y = 700.0 - 48.0 * k as f32;
        page.push(text(54.0, y, 10.0, label));
        page.push(text(320.0, y, 10.0, value));
    }
    let got = geometric_order(page);
    assert_in_order(
        &got,
        &[
            "Name of holder",
            "First value",
            "Address of holder",
            "Second value",
            "Date of issue",
            "Third value",
        ],
    );
}

/// Guard: a single column is read top to bottom.
#[test]
fn test_a_single_column_is_read_top_to_bottom() {
    let mut page = vec![bold(54.0, 740.0, 18.0, "A title")];
    page.extend(column("SA", 54.0, 700.0, 10.0, 12.0, 20));
    let got = geometric_order(page);
    assert_in_order(&got, &["A title", "SA01", "SA10", "SA20"]);
}
