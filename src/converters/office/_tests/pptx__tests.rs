use super::*;

#[test]
fn test_pptx_converter_new() {
    let config = OfficeConfig::default();
    let converter = PptxConverter::new(config);
    assert_eq!(converter.config.default_font, "Helvetica");
}

#[test]
fn test_slide_content_default() {
    let slide = SlideContent {
        number: 1,
        title: Some("Test Title".to_string()),
        text_boxes: vec![],
    };
    assert_eq!(slide.number, 1);
    assert_eq!(slide.title, Some("Test Title".to_string()));
}
