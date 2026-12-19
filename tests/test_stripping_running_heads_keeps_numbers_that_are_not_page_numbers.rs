//! With `strip_running_headers_footers`, a lone number in the page's edge band
//! is removed only when it follows the page sequence. A column of years near
//! the top, or figures at the foot, are content.

mod layout_support;

use layout_support::pages_from_streams;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn at(x: f32, y: f32, text: &str) -> String {
    format!("BT /F1 10 Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
}

fn strip() -> ConversionOptions {
    ConversionOptions {
        strip_running_headers_footers: true,
        ..ConversionOptions::default()
    }
}

#[test]
fn test_years_near_the_top_of_pages_are_kept_when_stripping() {
    let years = ["1998", "2003", "2011", "2017", "2021"];
    let contents: Vec<String> = (0..5)
        .map(|p| {
            let mut c = at(72.0, 760.0, years[(p * 2) % 5]);
            for r in 0..10 {
                c.push_str(&at(
                    72.0,
                    600.0 - 14.0 * r as f32,
                    &format!("Body words of line {r} on page {p}"),
                ));
            }
            c
        })
        .collect();
    let doc = PdfDocument::from_bytes(pages_from_streams(&contents)).unwrap();
    for p in 0..5 {
        let md = doc.to_markdown(p, &strip()).unwrap();
        assert!(md.contains(years[(p * 2) % 5]), "page {p}: the year was stripped: {md:?}");
    }
}

#[test]
fn test_page_numbers_that_follow_the_page_sequence_are_stripped() {
    let contents: Vec<String> = (0..5)
        .map(|p| {
            let mut c = at(300.0, 30.0, &format!("{}", p + 1));
            for r in 0..10 {
                c.push_str(&at(
                    72.0,
                    600.0 - 14.0 * r as f32,
                    &format!("Body words of line {r} on page {p}"),
                ));
            }
            c
        })
        .collect();
    let doc = PdfDocument::from_bytes(pages_from_streams(&contents)).unwrap();
    let md = doc.to_markdown(2, &strip()).unwrap();
    assert!(md.contains("Body words of line 0 on page 2"), "{md:?}");
    assert!(!md.lines().any(|l| l.trim() == "3"), "the folio stayed: {md:?}");
}
