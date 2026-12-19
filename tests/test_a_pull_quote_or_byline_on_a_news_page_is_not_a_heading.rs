//! On a news page, a quotation set large between the lines of an article's
//! body (a pull quote) and a bold line of names under a headline (a byline)
//! are not section headings, in markdown or HTML. The headline is, and so are
//! a large section title and a bold sub-heading set between paragraphs.

mod common;

use common::news_page::{bold, column, news_pdf, text, Mark};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn markdown_and_html(marks: Vec<Mark>) -> (String, String) {
    let doc = PdfDocument::from_bytes(news_pdf(&[marks])).expect("the page parses");
    let options = ConversionOptions {
        detect_headings: true,
        ..ConversionOptions::default()
    };
    (
        doc.to_markdown(0, &options).expect("markdown"),
        doc.to_html(0, &options).expect("html"),
    )
}

fn md_heading_with(md: &str, needle: &str) -> bool {
    md.lines().any(|l| l.starts_with('#') && l.contains(needle))
}

fn html_heading_with(html: &str, needle: &str) -> bool {
    html.split("<h").skip(1).any(|piece| {
        piece.starts_with(|c: char| c.is_ascii_digit())
            && piece
                .split("</h")
                .next()
                .is_some_and(|h| h.contains(needle))
    })
}

/// A two-line pull quote at 16 pt, in the regular face and with no
/// attribution, set between two runs of one paragraph's 10 pt lines.
fn page_with_a_pull_quote(quote: [&str; 2]) -> Vec<Mark> {
    page_with_large_lines_at(90.0, quote)
}

/// The same page with the two large lines set from `x`.
fn page_with_large_lines_at(x: f32, quote: [&str; 2]) -> Vec<Mark> {
    let mut page = vec![bold(72.0, 740.0, 24.0, "River crossing reopens")];
    page.extend(column("PA", 72.0, 700.0, 10.0, 12.0, 6));
    page.push(text(x, 618.0, 16.0, quote[0]));
    page.push(text(x, 598.0, 16.0, quote[1]));
    page.extend(column("PB", 72.0, 572.0, 10.0, 12.0, 6));
    page
}

#[test]
fn test_a_pull_quote_wrapped_over_two_lines_between_body_lines_is_not_a_heading() {
    let (md, html) = markdown_and_html(page_with_a_pull_quote([
        "\u{201C}The ferry kept the old",
        "names of the fields\u{201D}",
    ]));
    assert!(md_heading_with(&md, "River crossing"), "headline lost: {md}");
    assert!(!md_heading_with(&md, "ferry kept"), "pull quote promoted: {md}");
    assert!(!md_heading_with(&md, "names of the fields"), "pull quote promoted: {md}");
    assert!(!html_heading_with(&html, "ferry kept"), "pull quote promoted: {html}");
    assert!(md.contains("ferry kept the old"), "quote text lost: {md}");
}

/// Guard: a section title set at the same size and place, not opened and
/// closed by quotation marks, stays a heading.
#[test]
fn test_a_large_section_title_between_body_lines_is_still_a_heading() {
    let (md, html) =
        markdown_and_html(page_with_a_pull_quote(["Repairs to the", "western landing"]));
    assert!(md_heading_with(&md, "Repairs to the"), "section title lost: {md}");
    assert!(html_heading_with(&html, "Repairs to the"), "section title lost: {html}");
}

/// Guard: a quoted section title set at the column's edge, not in from it,
/// between two paragraphs stays a heading.
#[test]
fn test_a_quoted_section_title_flush_with_the_body_is_still_a_heading() {
    let (md, html) = markdown_and_html(page_with_large_lines_at(
        72.0,
        [
            "\u{201C}The ferry kept the old",
            "names of the fields\u{201D}",
        ],
    ));
    assert!(md_heading_with(&md, "ferry kept"), "quoted section title lost: {md}");
    assert!(html_heading_with(&html, "ferry kept"), "quoted section title lost: {html}");
}

/// A headline, a bold line of names a little over the body size directly
/// under it, then the article's body.
#[test]
fn test_a_bold_byline_under_a_headline_is_not_a_heading() {
    let mut page = vec![bold(72.0, 740.0, 24.0, "River crossing reopens")];
    page.push(bold(72.0, 714.0, 10.5, "Ana Pell and Ilo Varn"));
    page.extend(column("BA", 72.0, 696.0, 10.0, 12.0, 12));
    let (md, html) = markdown_and_html(page);
    assert!(md_heading_with(&md, "River crossing"), "headline lost: {md}");
    assert!(!md_heading_with(&md, "Ana Pell"), "byline promoted: {md}");
    assert!(!html_heading_with(&html, "Ana Pell"), "byline promoted: {html}");
    assert!(md.contains("Ana Pell and Ilo Varn"), "byline lost: {md}");
}

/// Guard: the same bold line set between two paragraphs of the body is a
/// sub-heading.
#[test]
fn test_a_bold_line_between_paragraphs_is_still_a_heading() {
    let mut page = vec![bold(72.0, 740.0, 24.0, "River crossing reopens")];
    page.extend(column("SA", 72.0, 700.0, 10.0, 12.0, 6));
    page.push(bold(72.0, 610.0, 10.5, "Work on the landing"));
    page.extend(column("SB", 72.0, 590.0, 10.0, 12.0, 6));
    let (md, html) = markdown_and_html(page);
    assert!(md_heading_with(&md, "Work on the landing"), "sub-heading lost: {md}");
    assert!(html_heading_with(&html, "Work on the landing"), "sub-heading lost: {html}");
}

/// A page of small print: entries at 7 pt, a short notice at 10 pt, and one
/// 14 pt section head. Only the section head is a heading.
#[test]
fn test_a_small_print_page_makes_only_its_section_head_a_heading() {
    let mut page = vec![bold(36.0, 750.0, 14.0, "Notices and sales")];
    page.extend(column("KA", 36.0, 725.0, 7.0, 8.5, 40));
    page.extend(column("KB", 222.0, 725.0, 7.0, 8.5, 40));
    page.push(text(408.0, 725.0, 10.0, "Offices open late"));
    page.push(text(408.0, 712.0, 10.0, "on the first Monday"));
    page.extend(column("KC", 408.0, 695.0, 7.0, 8.5, 30));
    let (md, _) = markdown_and_html(page);
    assert!(md_heading_with(&md, "Notices and sales"), "section head lost: {md}");
    let headings: Vec<&str> = md.lines().filter(|l| l.starts_with('#')).collect();
    assert_eq!(headings.len(), 1, "only the section head is a heading: {headings:?}\n{md}");
}

/// Guard: a bold sub-heading set well under a title, further than the
/// title's own line pitch, opens a section: it stays a heading.
#[test]
fn test_a_bold_sub_heading_set_well_under_a_title_is_still_a_heading() {
    let mut page = vec![bold(72.0, 740.0, 24.0, "River crossing reopens")];
    page.push(bold(72.0, 700.0, 10.5, "Overview of the works"));
    page.extend(column("OA", 72.0, 682.0, 10.0, 12.0, 12));
    let (md, html) = markdown_and_html(page);
    assert!(md_heading_with(&md, "Overview of the works"), "sub-heading lost: {md}");
    assert!(html_heading_with(&html, "Overview of the works"), "sub-heading lost: {html}");
}

/// Guard: a section's bold sub-heading right under a display title, whose
/// style the page sets again for the next section, stays a heading; so does
/// the next one.
#[test]
fn test_a_sub_heading_under_a_title_in_a_style_the_page_repeats_is_a_heading() {
    let mut page = vec![bold(36.0, 740.0, 40.0, "PRACTICAL")];
    page.push(bold(36.0, 712.0, 10.5, "Local offices"));
    page.extend(column("LA", 36.0, 696.0, 10.0, 12.0, 8));
    page.push(bold(36.0, 586.0, 10.5, "Regional offices"));
    page.extend(column("LB", 36.0, 570.0, 10.0, 12.0, 8));
    let (md, html) = markdown_and_html(page);
    assert!(md_heading_with(&md, "Local offices"), "sub-heading lost: {md}");
    assert!(md_heading_with(&md, "Regional offices"), "sub-heading lost: {md}");
    assert!(html_heading_with(&html, "Local offices"), "sub-heading lost: {html}");
}

/// Guard: a section label in bold under a running title only two fifths
/// larger stays a heading.
#[test]
fn test_a_section_label_under_a_running_title_is_a_heading() {
    let mut page = vec![bold(36.0, 750.0, 14.0, "PRODUCT GUIDE")];
    page.push(bold(36.0, 736.0, 10.0, "Getting started"));
    page.extend(column("GA", 36.0, 712.0, 9.5, 11.5, 10));
    let (md, html) = markdown_and_html(page);
    assert!(md_heading_with(&md, "Getting started"), "section label lost: {md}");
    assert!(html_heading_with(&html, "Getting started"), "section label lost: {html}");
}
