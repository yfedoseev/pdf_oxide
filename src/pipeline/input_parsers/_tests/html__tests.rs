use super::*;

#[test]
fn test_html_parser_creation() {
    let parser = HtmlParser::new();
    assert_eq!(parser.name(), "html");
    assert_eq!(parser.mime_type(), "text/html");
}

#[test]
fn test_parse_simple_html() {
    let parser = HtmlParser::new();
    let config = InputParserConfig::default();
    let html = "<p>Hello, World!</p>";
    let elements = parser.parse(html, &config).unwrap();

    assert!(!elements.is_empty());
    if let ContentElement::Text(text) = &elements[0] {
        assert_eq!(text.text, "Hello, World!");
    } else {
        panic!("Expected text element");
    }
}

#[test]
fn test_parse_headings() {
    let parser = HtmlParser::new();
    let config = InputParserConfig::default();
    let html = "<h1>Title</h1><p>Content</p>";
    let elements = parser.parse(html, &config).unwrap();

    assert!(elements.len() >= 2);

    // First element should be the heading
    if let ContentElement::Text(text) = &elements[0] {
        assert_eq!(text.text, "Title");
        assert_eq!(text.font.size, 24.0); // h1 size
    } else {
        panic!("Expected text element for heading");
    }
}

#[test]
fn test_parse_bold_italic() {
    let parser = HtmlParser::new();
    let config = InputParserConfig::default();
    let html = "<b>Bold</b> <i>Italic</i>";
    let elements = parser.parse(html, &config).unwrap();

    assert!(!elements.is_empty());
}

#[test]
fn test_html_entities() {
    let parser = HtmlParser::new();
    let config = InputParserConfig::default();
    let html = "<p>&amp; &lt; &gt; &quot;</p>";
    let elements = parser.parse(html, &config).unwrap();

    if let ContentElement::Text(text) = &elements[0] {
        assert!(text.text.contains('&'));
        assert!(text.text.contains('<'));
        assert!(text.text.contains('>'));
    }
}

#[test]
fn test_strip_comments() {
    let input = "Hello <!-- this is a comment --> World";
    let result = strip_html_comments(input);
    assert_eq!(result, "Hello  World");
}

#[test]
fn test_horizontal_rule() {
    let parser = HtmlParser::new();
    let config = InputParserConfig::default();
    let html = "<p>Before</p><hr><p>After</p>";
    let elements = parser.parse(html, &config).unwrap();

    // Should have text, hr, text
    let has_path = elements
        .iter()
        .any(|e| matches!(e, ContentElement::Path(_)));
    assert!(has_path);
}

#[test]
fn test_list_items() {
    let parser = HtmlParser::new();
    let config = InputParserConfig::default();
    let html = "<ul><li>Item 1</li><li>Item 2</li></ul>";
    let elements = parser.parse(html, &config).unwrap();

    // Should have bullet points
    let texts: Vec<_> = elements
        .iter()
        .filter_map(|e| {
            if let ContentElement::Text(t) = e {
                Some(&t.text)
            } else {
                None
            }
        })
        .collect();

    assert!(texts.iter().any(|t| t.contains('•')));
}

#[test]
fn test_numeric_entity() {
    let decoded = decode_html_entity("&#65;");
    assert_eq!(decoded, "A");

    let decoded_hex = decode_html_entity("&#x41;");
    assert_eq!(decoded_hex, "A");
}

#[test]
fn test_parse_tag() {
    let (name, closing) = parse_tag("p");
    assert_eq!(name, "p");
    assert!(!closing);

    let (name, closing) = parse_tag("/p");
    assert_eq!(name, "p");
    assert!(closing);

    let (name, closing) = parse_tag("div class=\"test\"");
    assert_eq!(name, "div");
    assert!(!closing);
}
