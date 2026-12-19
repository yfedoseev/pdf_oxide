//! A quotation set large in the middle of an article is not a heading, though
//! it is far over the body's size; the article's own title is.

mod common;

use common::text_pages::{body_lines, bold, line, text_pdf};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

#[test]
fn test_a_pull_quote_set_large_is_not_a_heading() {
    let mut page = vec![bold(72.0, 740.0, 22.0, "Annual Report Summary")];
    page.extend(body_lines(72.0, 700.0, 10.0, 12.0, 6));
    page.push(line(72.0, 600.0, 22.0, "\"The river does not remember the field\""));
    page.push(line(90.0, 580.0, 9.0, "\u{2014} A. Person, on the river"));
    page.extend(body_lines(72.0, 560.0, 10.0, 12.0, 6));
    let doc = PdfDocument::from_bytes(text_pdf(&[page], &[])).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(
        md.lines()
            .any(|l| l.starts_with('#') && l.contains("Annual Report Summary")),
        "title lost: {md:?}"
    );
    assert!(
        !md.lines()
            .any(|l| l.starts_with('#') && l.contains("does not remember")),
        "pull quote promoted: {md:?}"
    );
    assert!(md.contains("does not remember the field"), "quote text lost: {md:?}");
}

/// Guard: a title that is a quotation, with no attribution under it, is a
/// heading as before; the quotation marks alone decide nothing.
#[test]
fn test_a_large_quoted_title_without_an_attribution_is_still_a_heading() {
    let mut page = vec![line(
        72.0,
        740.0,
        22.0,
        "\"The river does not remember the field\"",
    )];
    page.extend(body_lines(72.0, 700.0, 10.0, 12.0, 6));
    let doc = PdfDocument::from_bytes(text_pdf(&[page], &[])).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(
        md.lines()
            .any(|l| l.starts_with('#') && l.contains("does not remember")),
        "{md:?}"
    );
}
