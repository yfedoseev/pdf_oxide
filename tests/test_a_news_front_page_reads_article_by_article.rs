//! An untagged front page of several stories is read story by story: the
//! lead story's headline over two columns, its byline and both its columns
//! (a picture and its caption in their place among them), then the second
//! story in the third column, then the boxed brief in the fourth. No line of
//! one story is read between the lines of another, in plain text, markdown
//! or HTML.

mod common;

use common::news_page::{assert_in_order, bold, column, news_pdf, oblique, text, Mark};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Four columns 126 pt wide with 12 pt gutters, at x = 36, 174, 312, 450.
fn front_page() -> Vec<Mark> {
    let mut page = vec![bold(36.0, 740.0, 22.0, "Lead story across two")];
    page.push(bold(36.0, 716.0, 9.5, "Ana Pell"));
    page.extend(column("AA", 36.0, 700.0, 9.0, 11.0, 20));
    page.extend(column("AB", 174.0, 700.0, 9.0, 11.0, 8));
    page.push(Mark::Image {
        x: 174.0,
        y: 528.0,
        w: 120.0,
        h: 80.0,
    });
    page.push(oblique(174.0, 518.0, 7.0, "A picture of the mill"));
    page.extend(column("AC", 174.0, 502.0, 9.0, 11.0, 8));
    page.push(bold(312.0, 740.0, 16.0, "Second story"));
    page.extend(column("BC", 312.0, 716.0, 9.0, 11.0, 22));
    page.push(Mark::Stroke {
        x: 446.0,
        y: 570.0,
        w: 134.0,
        h: 178.0,
    });
    page.push(bold(452.0, 732.0, 11.0, "Brief"));
    page.extend(column("CD", 452.0, 716.0, 9.0, 11.0, 12));
    page
}

const ORDER: [&str; 15] = [
    "Lead story across two",
    "Ana Pell",
    "AA01",
    "AA20",
    "AB01",
    "AB08",
    "A picture of the mill",
    "AC01",
    "AC08",
    "Second story",
    "BC01",
    "BC22",
    "Brief",
    "CD01",
    "CD12",
];

fn doc() -> PdfDocument {
    PdfDocument::from_bytes(news_pdf(&[front_page()])).expect("the page parses")
}

#[test]
fn test_a_front_page_reads_story_by_story_in_plain_text() {
    let text = doc().extract_text(0).expect("text");
    assert_in_order(&text, &ORDER);
}

#[test]
fn test_a_front_page_reads_story_by_story_in_markdown() {
    let options = ConversionOptions {
        detect_headings: true,
        ..ConversionOptions::default()
    };
    let md = doc().to_markdown(0, &options).expect("markdown");
    assert_in_order(&md, &ORDER);
    assert!(
        md.lines()
            .any(|l| l.starts_with('#') && l.contains("Lead story across two")),
        "the lead headline is a heading: {md}"
    );
    assert!(
        md.lines()
            .any(|l| l.starts_with('#') && l.contains("Second story")),
        "the second headline is a heading: {md}"
    );
}

#[test]
fn test_a_front_page_reads_story_by_story_in_html() {
    let html = doc()
        .to_html(0, &ConversionOptions::default())
        .expect("html");
    assert_in_order(&html, &ORDER);
}

/// The caption is read right after its picture: no line of the body stands
/// between the markdown's picture and its caption.
#[test]
fn test_a_caption_follows_its_picture_in_markdown() {
    let options = ConversionOptions {
        include_images: true,
        ..ConversionOptions::default()
    };
    let md = doc().to_markdown(0, &options).expect("markdown");
    let caption = common::news_page::pos(&md, "A picture of the mill");
    let image = md
        .find("![")
        .unwrap_or_else(|| panic!("the picture is in the markdown: {md}"));
    assert!(image < caption, "the caption follows its picture: {md}");
    let between = &md[image..caption];
    assert!(
        !["AA0", "AB0", "AC0", "BC0", "CD0"]
            .iter()
            .any(|t| between.contains(t)),
        "no body line between the picture and its caption: {md}"
    );
}

/// Guard: a title line with a small label at its far end, over a body
/// column and a sidebar that starts well below it, is read as one line
/// before the body: the label is part of the title line, not the head of
/// the sidebar.
#[test]
fn test_a_title_line_with_a_label_at_its_end_reads_before_the_body() {
    let mut page = vec![bold(36.0, 740.0, 24.0, "Weekly river news")];
    page.push(text(470.0, 744.0, 10.0, "Issue twelve"));
    page.extend(column("WA", 36.0, 700.0, 10.0, 12.0, 24));
    page.extend(column("WB", 330.0, 640.0, 10.0, 12.0, 12));
    let doc = PdfDocument::from_bytes(news_pdf(&[page])).expect("the page parses");
    let text = doc.extract_text(0).expect("text");
    assert_in_order(&text, &["Weekly river news", "Issue twelve", "WA01", "WA24"]);
}
