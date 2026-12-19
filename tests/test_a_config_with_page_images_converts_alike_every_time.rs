//! The images a configuration carries are placed by each conversion on its
//! own: the same configuration converted twice, or a clone of it, gives the
//! same output with every image written each time.

use pdf_oxide::geometry::Rect;
use pdf_oxide::layout::TextSpan;
use pdf_oxide::pipeline::config::{OutputConfig, TextPipelineConfig};
use pdf_oxide::pipeline::converters::{
    HtmlOutputConverter, MarkdownOutputConverter, OutputConverter,
};
use pdf_oxide::pipeline::{OrderedTextSpan, PageImage};
use std::sync::Arc;

fn span(text: &str, y: f32, order: usize) -> OrderedTextSpan {
    OrderedTextSpan::new(
        TextSpan {
            text: text.to_string(),
            bbox: Rect::new(72.0, y, 200.0, 11.0),
            font_size: 11.0,
            ..Default::default()
        },
        order,
    )
}

#[test]
fn test_a_config_with_page_images_converts_alike_every_time() {
    let spans = vec![
        span("The paragraph above the picture.", 740.0, 0),
        span("The paragraph below the picture.", 500.0, 1),
    ];
    let image = PageImage::new((72.0, 560.0, 172.0, 660.0), "![Image 1](x.png)".to_string());
    let config = TextPipelineConfig {
        output: OutputConfig {
            page_images: Some(Arc::new(vec![image])),
            ..Default::default()
        },
        ..Default::default()
    };
    let converter = MarkdownOutputConverter::new();
    let first = converter.convert_with_tables(&spans, &[], &config).unwrap();
    let second = converter
        .convert_with_tables(&spans, &[], &config.clone())
        .unwrap();
    assert_eq!(first, second);
    assert_eq!(first.matches("![Image 1]").count(), 1, "{first:?}");
    assert!(
        first.find("above").unwrap() < first.find("![Image").unwrap()
            && first.find("![Image").unwrap() < first.find("below").unwrap(),
        "{first:?}"
    );
    let html = HtmlOutputConverter::new();
    let a = html.convert_with_tables(&spans, &[], &config).unwrap();
    let b = html.convert_with_tables(&spans, &[], &config).unwrap();
    assert_eq!(a, b);
}
