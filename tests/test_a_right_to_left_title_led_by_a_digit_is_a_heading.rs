//! A right-to-left title set two fifths over the body is a heading whether its
//! number is written with an ASCII digit or an Arabic-Indic one.

mod common;

use common::scripts::{type0_page, Placed, Script};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page(title: &str) -> Vec<u8> {
    let mut runs = vec![Placed::right_aligned(520.0, 700.0, 16.0, title.to_string())];
    for k in 0..6 {
        runs.push(Placed::right_aligned(
            520.0,
            660.0 - 12.0 * k as f32,
            10.0,
            Script::Arabic.line(0, k, 40.0),
        ));
    }
    type0_page(&runs, false)
}

#[test]
fn test_a_right_to_left_title_led_by_a_digit_is_a_heading() {
    for title in ["1 مقدمة", "\u{0661} مقدمة", "4.10 ملخص"] {
        let doc = PdfDocument::from_bytes(page(title)).unwrap();
        let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
        let name = title.split(' ').nth(1).unwrap();
        assert!(
            md.lines().any(|l| l.starts_with('#') && l.contains(name)),
            "markdown: {title:?} is no heading: {md:?}"
        );
        let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
        assert!(
            html.lines()
                .any(|l| l.starts_with("<h") && l.contains(name)),
            "html: {title:?} is no heading: {html:?}"
        );
    }
}
