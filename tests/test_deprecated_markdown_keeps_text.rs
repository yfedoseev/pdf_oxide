//! The deprecated span converter and the text post-processor do not rewrite
//! the text they are given.
//!
//! Three passes corrupted it: a regex inserted a space after every `.!?;:,`
//! followed by a letter, so `example.com` became `example. com` and `i.e.`
//! became `i. e.`; a "special character" pass put spaces around typographic
//! quotes and dashes and between adjacent Greek letters; and a figure detector
//! dropped spans that were all Greek or a lone math operator.
#![allow(deprecated)]

use pdf_oxide::converters::text_post_processor::TextPostProcessor;
use pdf_oxide::converters::{ConversionOptions, MarkdownConverter};
use pdf_oxide::geometry::Rect;
use pdf_oxide::layout::TextSpan;

fn span(text: &str, y: f32, sequence: usize) -> TextSpan {
    TextSpan {
        text: text.to_string(),
        bbox: Rect::new(72.0, y, 6.0 * text.chars().count() as f32, 12.0),
        font_size: 12.0,
        sequence,
        ..Default::default()
    }
}

#[test]
fn test_the_post_processor_keeps_quotes_dashes_and_greek() {
    for text in ["“quoted” — and – this", "αβγ and Δx", "e.g. example.com"] {
        assert_eq!(TextPostProcessor::process(text), text);
    }
}

#[test]
fn test_the_span_converter_keeps_domains_greek_and_operators() {
    let spans = [
        span("Visit example.com, i.e. the site.", 700.0, 0),
        span("αβγδ", 680.0, 1),
        span("∑", 660.0, 2),
    ];
    let md = MarkdownConverter::new()
        .convert_page_from_spans(&spans, &ConversionOptions::default())
        .unwrap();
    assert!(md.contains("example.com"), "{md:?}");
    assert!(md.contains("i.e."), "{md:?}");
    assert!(md.contains("αβγδ"), "{md:?}");
    assert!(md.contains('∑'), "{md:?}");
}
