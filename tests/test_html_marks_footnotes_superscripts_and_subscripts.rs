//! HTML carries what Markdown does for a page's footnotes and raised or
//! lowered runs: a marker with its definition at the page foot is a link to
//! it and the definition links back; a raised run is `<sup>` and a lowered
//! one `<sub>`; a block of monospace lines is `<pre><code>`. The scripts are
//! set by their own text rise (`Ts`, ISO 32000-1 §9.3.7), against the last
//! character of their word.

mod common;

use common::text_pages::{body_lines, line, mono, raised, text_pdf, width};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<common::text_pages::Line> {
    let mut p = vec![
        line(72.0, 700.0, 11.0, "As shown by the survey"),
        raised(72.0 + width("As shown by the survey", 11.0), 700.0, 7.0, 4.0, "1"),
        line(72.0, 620.0, 11.0, "A second remark on the same survey"),
        raised(72.0 + width("A second remark on the same survey", 11.0), 620.0, 7.0, 4.0, "1"),
        line(72.0, 540.0, 11.0, "The results were stable"),
        raised(72.0 + width("The results were stable", 11.0), 540.0, 7.0, 4.0, "12"),
        line(72.0, 500.0, 11.0, "The base of the logarithm"),
        raised(72.0 + width("The base of the logarithm", 11.0), 500.0, 7.0, -2.0, "10"),
        mono(72.0, 400.0, 10.0, "let total = 1;"),
        mono(72.0, 388.0, 10.0, "    total += 2;"),
        line(72.0, 60.0, 7.0, "1"),
        line(80.0, 60.0, 7.0, "Smith and Jones 2019"),
    ];
    p.extend(body_lines(72.0, 680.0, 11.0, 14.0, 3));
    p
}

fn html() -> String {
    let doc = PdfDocument::from_bytes(text_pdf(&[page()], &[])).unwrap();
    doc.to_html(0, &ConversionOptions::default()).unwrap()
}

#[test]
fn test_html_links_a_footnote_marker_to_its_definition() {
    let h = html();
    assert!(h.contains("<sup id=\"fnref-1\"><a href=\"#fn-1\">1</a></sup>"), "{h}");
    // Two markers of one note: one element takes the id, both link to the note.
    assert_eq!(h.matches("id=\"fnref-1\"").count(), 1, "{h}");
    assert_eq!(h.matches("href=\"#fn-1\"").count(), 2, "{h}");
    assert!(h.contains("<p id=\"fn-1\">"), "{h}");
    assert!(h.contains("href=\"#fnref-1\""), "{h}");
    // The definition is written once, after the flow, not at the page foot's
    // place in the body.
    assert_eq!(h.matches("Smith and Jones 2019").count(), 1, "{h}");
}

#[test]
fn test_html_marks_a_raised_run_as_a_superscript_and_a_lowered_one_as_a_subscript() {
    let h = html();
    // No definition stands for `12`, so it is a plain superscript.
    assert!(h.contains("<sup>12</sup>"), "{h}");
    assert!(h.contains("<sub>10</sub>"), "{h}");
}

/// Guard: monospace lines were already a `<pre><code>` block.
#[test]
fn test_html_keeps_monospace_lines_as_a_code_block() {
    let h = html();
    assert!(h.contains("<pre><code>let total = 1;"), "{h}");
}

#[test]
fn test_html_all_scopes_footnote_ids_to_their_page() {
    let doc = PdfDocument::from_bytes(text_pdf(&[page(), page()], &[])).unwrap();
    let h = doc.to_html_all(&ConversionOptions::default()).unwrap();
    assert!(h.contains("id=\"p1-fn-1\"") && h.contains("id=\"p2-fn-1\""), "{h}");
    assert!(h.contains("href=\"#p2-fnref-1\""), "{h}");
}
