//! A title the document's outline lists for a page is a heading on that
//! page, at the entry's depth, though it is set in the body's size and its
//! number is a run of its own. A line of the page that only contains the
//! words of a title is no heading.

mod common;

use common::text_pages::{body_lines, bold, line, text_pdf};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn pages() -> Vec<Vec<common::text_pages::Line>> {
    let mut page = vec![
        bold(72.0, 740.0, 9.0, "Overview"),
        bold(72.0, 700.0, 9.0, "6.5 "),
        bold(90.0, 700.0, 9.0, "Electrical Characteristics"),
        line(
            72.0,
            400.0,
            9.0,
            "see the Electrical Characteristics for the limits that apply here",
        ),
    ];
    page.extend(body_lines(72.0, 686.0, 9.0, 11.0, 6));
    vec![page]
}

fn outline() -> Vec<common::text_pages::Entry<'static>> {
    vec![("Overview", 0, 0), ("6.5 Electrical Characteristics", 0, 1)]
}

#[test]
fn test_an_outline_entry_names_the_heading_on_its_page() {
    let doc = PdfDocument::from_bytes(text_pdf(&pages(), &outline())).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    let lines: Vec<&str> = md.lines().collect();
    assert!(lines.contains(&"# Overview"), "{md:?}");
    assert!(lines.contains(&"## 6.5 Electrical Characteristics"), "{md:?}");
    // The sentence that holds the title's words is body text.
    assert!(
        lines
            .iter()
            .any(|l| !l.starts_with('#') && l.contains("the Electrical Characteristics for")),
        "{md:?}"
    );
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(html.contains("<h1>Overview</h1>"), "{html:?}");
    assert!(html.contains("<h2>6.5 Electrical Characteristics</h2>"), "{html:?}");
}

/// Guard: the same page without an outline keeps the typography's verdict, and
/// a title the outline sends to another page is not a heading here.
#[test]
fn test_a_title_listed_for_another_page_is_not_a_heading() {
    let doc = PdfDocument::from_bytes(text_pdf(&pages(), &[])).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(!md.lines().any(|l| l.starts_with("# Overview")), "{md:?}");
    let mut two = pages();
    two.push(body_lines(72.0, 700.0, 9.0, 11.0, 4));
    let moved = vec![("Overview", 1, 0), ("6.5 Electrical Characteristics", 1, 1)];
    let doc = PdfDocument::from_bytes(text_pdf(&two, &moved)).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(!md.lines().any(|l| l.starts_with("# Overview")), "{md:?}");
}
