//! A heading is measured against the document's body size, so the same
//! heading size has the same level on every page. A page that also carries a
//! smaller line (a note, a caption) must not move its body measure.

mod common;

use common::text_pages::{body_lines, bold, line, text_pdf};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn heading_line(md: &str, title: &str) -> String {
    md.lines()
        .find(|l| l.contains(title))
        .unwrap_or_else(|| panic!("{title:?} missing: {md:?}"))
        .to_string()
}

#[test]
fn test_a_heading_keeps_its_level_from_page_to_page() {
    // Body 14 pt on both pages; page one also sets a 10 pt note.
    let mut page_a = body_lines(72.0, 600.0, 14.0, 18.0, 8);
    page_a.push(bold(72.0, 700.0, 18.0, "Section Heading Alpha"));
    page_a.push(line(72.0, 60.0, 10.0, "a note set in smaller type at the foot of the page"));
    let mut page_b = body_lines(72.0, 600.0, 14.0, 18.0, 8);
    page_b.push(bold(72.0, 700.0, 18.0, "Section Heading Beta"));
    let pdf = text_pdf(&[page_a, page_b], &[]);
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = ConversionOptions::default();
    let a = heading_line(&doc.to_markdown(0, &opts).unwrap(), "Section Heading Alpha");
    let b = heading_line(&doc.to_markdown(1, &opts).unwrap(), "Section Heading Beta");
    let level = |l: &str| l.chars().take_while(|&c| c == '#').count();
    assert!(level(&a) > 0, "page one: not a heading: {a:?}");
    assert!(level(&b) > 0, "page two: not a heading: {b:?}");
    assert_eq!(level(&a), level(&b), "levels differ: {a:?} vs {b:?}");
}
