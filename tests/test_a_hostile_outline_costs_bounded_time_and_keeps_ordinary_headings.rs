//! An outline of tens of thousands of long titles all going to one page is
//! read in bounded time, and the page's ordinary headings are still found.

mod common;

use common::text_pages::{bold, line, text_pdf};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

#[test]
fn test_a_hostile_outline_costs_bounded_time_and_keeps_ordinary_headings() {
    let page = vec![
        bold(72.0, 740.0, 9.0, "Overview"),
        line(72.0, 726.0, 9.0, "the text of the page goes on under its heading for a line"),
    ];
    let long: Vec<String> = (0..20_000)
        .map(|k| format!("{k:05}{}", "x".repeat(500)))
        .collect();
    let mut entries: Vec<(&str, usize, usize)> = vec![("Overview", 0, 0)];
    entries.extend(long.iter().map(|t| (t.as_str(), 0usize, 0usize)));
    let doc = PdfDocument::from_bytes(text_pdf(&[page], &entries)).unwrap();
    let started = common::cost::thread_cpu();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(
        common::cost::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(120),
        "{:?}",
        common::cost::thread_cpu().saturating_sub(started)
    );
    assert!(md.lines().any(|l| l == "# Overview"), "{md:?}");
}
