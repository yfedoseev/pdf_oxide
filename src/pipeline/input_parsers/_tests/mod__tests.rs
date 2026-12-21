use super::*;

#[test]
fn test_default_config() {
    let config = InputParserConfig::default();
    assert_eq!(config.page_width, 612.0);
    assert_eq!(config.page_height, 792.0);
    assert_eq!(config.default_font_size, 12.0);
}

#[test]
fn test_a4_config() {
    let config = InputParserConfig::a4();
    assert_eq!(config.page_width, 595.0);
    assert_eq!(config.page_height, 842.0);
}

#[test]
fn test_content_dimensions() {
    let config = InputParserConfig::default();
    // 612 - 72 - 72 = 468
    assert_eq!(config.content_width(), 468.0);
    // 792 - 72 - 72 = 648
    assert_eq!(config.content_height(), 648.0);
}

#[test]
fn test_create_parser_markdown() {
    let parser = create_parser("markdown").unwrap();
    assert_eq!(parser.name(), "MarkdownParser");
    assert_eq!(parser.mime_type(), "text/markdown");
}

#[test]
fn test_create_parser_text() {
    let parser = create_parser("text").unwrap();
    assert_eq!(parser.name(), "PlainTextParser");
    assert_eq!(parser.mime_type(), "text/plain");
}

#[test]
fn test_create_parser_unknown() {
    assert!(create_parser("unknown").is_none());
}

#[test]
fn test_parser_for_extension() {
    assert!(parser_for_extension("md").is_some());
    assert!(parser_for_extension("txt").is_some());
    assert!(parser_for_extension("html").is_some());
    assert!(parser_for_extension("htm").is_some());
    assert!(parser_for_extension("pdf").is_none());
}

#[test]
fn test_create_parser_html() {
    let parser = create_parser("html").unwrap();
    assert_eq!(parser.name(), "html");
    assert_eq!(parser.mime_type(), "text/html");
}

#[test]
fn test_content_start_y() {
    let config = InputParserConfig::default();
    // page_height (792) - margin_top (72) = 720
    assert_eq!(config.content_start_y(), 720.0);
}
