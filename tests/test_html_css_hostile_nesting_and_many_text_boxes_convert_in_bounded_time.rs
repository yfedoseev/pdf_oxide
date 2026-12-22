//! The HTML to PDF pipeline converts a document with very deep inline nesting
//! and thousands of text boxes in time that grows in proportion to its size:
//! the font and the inherited text properties of a box are found once, not
//! once per measurement or per block. Growth is measured as a ratio (n against
//! 4n), so a loaded machine does not fail the test and a quadratic pipeline
//! does.

mod common;

use pdf_oxide::api::Pdf;
use std::time::Duration;

const FONT: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

/// The conversion runs on a thread of its own: the time is the process's.
fn time_of(html: &str) -> Duration {
    let started = common::cost::process_cpu();
    let pdf = Pdf::from_html_css(html, "", FONT.to_vec());
    let took = common::cost::process_cpu().saturating_sub(started);
    assert!(pdf.is_ok(), "{:?}", pdf.err());
    took
}

fn assert_linear(small: &str, large: &str) {
    let (n, n4) = common::cost::least_costs(|| time_of(small), || time_of(large));
    // Four times the input: linear is 4x, quadratic 16x. The bound leaves room
    // for noise and for the page count growing with the text.
    assert!(n4.as_secs_f64() < n.as_secs_f64() * 9.0 + 1.0, "n took {n:?}, 4n took {n4:?}");
    assert!(n > Duration::from_millis(10), "{n:?} is not the time of the conversion");
    // A hang guard, not a speed bound.
    assert!(n4 < Duration::from_secs(300), "4n took {n4:?}");
}

fn nested_paragraphs(count: usize) -> String {
    // 200 nested blocks (the parser flattens past 256), holding blocks of
    // text each broken into several inline elements.
    let mut html = String::new();
    for _ in 0..200 {
        html.push_str("<div style=\"font-size:11px\">");
    }
    for i in 0..count {
        html.push_str(&format!("<p>word{i} <b>bold</b> <i>more words here</i> tail</p>"));
    }
    for _ in 0..200 {
        html.push_str("</div>");
    }
    html
}

fn long_paragraph(count: usize) -> String {
    let mut html = String::from("<p style=\"text-align:justify;width:300px\">");
    for i in 0..count {
        html.push_str(&format!("<span>w{i}</span> "));
    }
    html.push_str("</p>");
    html
}

#[test]
fn test_thousands_of_paragraphs_under_deep_nesting_convert_in_linear_time() {
    assert_linear(&nested_paragraphs(500), &nested_paragraphs(2000));
}

#[test]
fn test_one_long_paragraph_of_many_inline_elements_converts_in_linear_time() {
    assert_linear(&long_paragraph(1000), &long_paragraph(4000));
}
