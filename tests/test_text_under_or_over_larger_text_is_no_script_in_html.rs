//! A run is a superscript or subscript only beside the text it rides on, a
//! fraction of its size and a few characters wide. A caption under a big
//! number, the first line of text beside a drop cap, body text under a
//! heading and a small label over a field are lines of their own.

mod common;

use common::text_pages::{body_lines, bold, line, text_pdf, width};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn html(page: Vec<common::text_pages::Line>) -> String {
    let doc = PdfDocument::from_bytes(text_pdf(&[page], &[])).unwrap();
    doc.to_html(0, &ConversionOptions::default()).unwrap()
}

fn assert_no_script(name: &str, h: &str) {
    assert!(
        !h.contains("<sub>") && !h.contains("<sup>"),
        "{name}: a line became a script: {h}"
    );
}

#[test]
fn test_a_caption_under_a_big_number_is_no_subscript() {
    let mut page = vec![
        bold(72.0, 700.0, 36.0, "42"),
        line(72.0, 690.0, 10.0, "units per hour"),
    ];
    page.extend(body_lines(72.0, 660.0, 10.0, 12.0, 3));
    assert_no_script("number", &html(page));
}

#[test]
fn test_the_first_line_beside_a_drop_cap_is_no_superscript() {
    let mut page = vec![
        line(72.0, 676.0, 44.0, "T"),
        line(72.0 + width("T", 44.0), 700.0, 10.0, "he river rises over the field in spring"),
        line(72.0 + width("T", 44.0), 688.0, 10.0, "and falls again once the snow has gone"),
    ];
    page.extend(body_lines(72.0, 660.0, 10.0, 12.0, 3));
    assert_no_script("drop cap", &html(page));
}

#[test]
fn test_body_text_under_a_heading_is_no_subscript() {
    let mut page = vec![
        bold(72.0, 700.0, 20.0, "Annual Report"),
        line(72.0, 694.0, 10.0, "the figures follow"),
    ];
    page.extend(body_lines(72.0, 682.0, 10.0, 12.0, 3));
    assert_no_script("heading", &html(page));
}

#[test]
fn test_a_label_over_a_field_value_is_no_script() {
    let page = vec![
        line(72.0, 706.0, 7.0, "required"),
        line(72.0, 700.0, 11.0, "Name of the applicant"),
        line(300.0, 700.0, 11.0, "Maria Chen"),
    ];
    assert_no_script("form", &html(page));
}
