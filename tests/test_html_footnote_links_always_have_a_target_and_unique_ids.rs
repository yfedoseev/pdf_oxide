//! Every `href="#id"` the HTML writes names an element it also writes, and an
//! id is written once in the document, though a footnote marker falls in a
//! heading and every page restarts its numbering.

mod common;

use common::text_pages::{body_lines, bold, line, raised, text_pdf, width};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<common::text_pages::Line> {
    let title = "Results of the survey";
    let mut p = vec![
        bold(72.0, 700.0, 16.0, title),
        raised(72.0 + width(title, 16.0) * 1.1, 700.0, 8.0, 5.0, "1"),
        line(72.0, 60.0, 7.0, "1"),
        line(80.0, 60.0, 7.0, "Collected by hand in the spring"),
    ];
    p.extend(body_lines(72.0, 660.0, 10.0, 14.0, 4));
    p
}

fn ids_and_targets(html: &str) -> (Vec<String>, Vec<String>) {
    let mut ids = Vec::new();
    let mut targets = Vec::new();
    for part in html.split("id=\"").skip(1) {
        ids.push(part.split('"').next().unwrap().to_string());
    }
    for part in html.split("href=\"#").skip(1) {
        targets.push(part.split('"').next().unwrap().to_string());
    }
    (ids, targets)
}

#[test]
fn test_every_footnote_link_has_a_target_and_ids_are_unique() {
    let doc = PdfDocument::from_bytes(text_pdf(&[page(), page()], &[])).unwrap();
    for html in [
        doc.to_html(0, &ConversionOptions::default()).unwrap(),
        doc.to_html_all(&ConversionOptions::default()).unwrap(),
    ] {
        let (ids, targets) = ids_and_targets(&html);
        for t in &targets {
            assert!(ids.contains(t), "href #{t} has no element: {html}");
        }
        let mut sorted = ids.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), ids.len(), "an id is written twice: {html}");
    }
}
