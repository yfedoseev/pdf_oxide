//! `Pdf::from_html` keeps all of the document's text.
//!
//! The simple HTML path turned tags into markdown by string replacement, then
//! dropped everything from each `<` to the next `>`. A `<` in text (`1 < 2`)
//! therefore deleted the rest of the document without an error; upper-case
//! tags (`<H1>`) were stripped without their line break; and entities
//! (`&amp;`) were printed as written. It now reads the document with the HTML
//! parser.

use pdf_oxide::api::Pdf;
use pdf_oxide::PdfDocument;

fn text_of(html: &str) -> String {
    let pdf = Pdf::from_html(html).expect("convert");
    let doc = PdfDocument::from_bytes(pdf.into_bytes()).expect("re-open");
    (0..doc.page_count().unwrap())
        .map(|i| doc.extract_text(i).unwrap())
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn test_a_less_than_sign_in_text_keeps_what_follows() {
    let text = text_of("<p>1 < 2 and 3 < 4</p><p>the rest</p>");
    assert!(text.contains("1 < 2 and 3 < 4"), "got {text:?}");
    assert!(text.contains("the rest"), "got {text:?}");
}

#[test]
fn test_upper_case_tags_and_entities_are_read() {
    let text = text_of("<H1>Title</H1><P>Salt &amp; pepper</P>");
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert!(lines.contains(&"Title"), "heading not on its own line: {lines:?}");
    assert!(text.contains("Salt & pepper"), "entity not decoded: {text:?}");
}
