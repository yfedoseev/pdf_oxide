use super::*;

#[test]
fn test_parse_heading() {
    let parser = MarkdownParser::new();

    assert_eq!(parser.parse_heading("# Title"), Some((1, "Title")));
    assert_eq!(parser.parse_heading("## Section"), Some((2, "Section")));
    assert_eq!(parser.parse_heading("### Subsection"), Some((3, "Subsection")));
    assert_eq!(parser.parse_heading("Not a heading"), None);
    assert_eq!(parser.parse_heading("####### Too many"), None);
}

#[test]
fn test_is_horizontal_rule() {
    let parser = MarkdownParser::new();

    assert!(parser.is_horizontal_rule("---"));
    assert!(parser.is_horizontal_rule("***"));
    assert!(parser.is_horizontal_rule("___"));
    assert!(parser.is_horizontal_rule("- - -"));
    assert!(!parser.is_horizontal_rule("--"));
    assert!(!parser.is_horizontal_rule("text"));
}

#[test]
fn test_parse_list_item() {
    let parser = MarkdownParser::new();

    assert_eq!(parser.parse_list_item("- Item"), Some("Item"));
    assert_eq!(parser.parse_list_item("* Item"), Some("Item"));
    assert_eq!(parser.parse_list_item("1. First"), Some("First"));
    assert_eq!(parser.parse_list_item("10. Tenth"), Some("Tenth"));
    assert_eq!(parser.parse_list_item("Not a list"), None);
}

#[test]
fn test_parse_code_block() {
    let parser = MarkdownParser::new();

    let lines = ["```rust", "let x = 1;", "```"];
    let (content, consumed) = parser.parse_code_block(&lines);
    assert_eq!(content, "let x = 1;");
    assert_eq!(consumed, 3);
}

#[test]
fn test_parse_simple_markdown() {
    let parser = MarkdownParser::new();
    let config = InputParserConfig::default();

    let input = "# Hello World\n\nThis is a paragraph.";
    let elements = parser.parse(input, &config).unwrap();

    assert!(elements.len() >= 2); // At least heading and paragraph

    // First element should be heading
    if let ContentElement::Text(text) = &elements[0] {
        assert_eq!(text.text, "Hello World");
        assert!(text.style.weight.is_bold());
    } else {
        panic!("Expected text element");
    }
}

#[test]
fn test_heading_sizes() {
    let parser = MarkdownParser::new();
    let base = 12.0;

    assert_eq!(parser.heading_size(1, base), 24.0); // 2x
    assert_eq!(parser.heading_size(2, base), 18.0); // 1.5x
    assert_eq!(parser.heading_size(3, base), 15.0); // 1.25x
}

#[test]
fn test_custom_heading_sizes() {
    let parser = MarkdownParser::new().with_heading_sizes([36.0, 28.0, 22.0, 18.0, 14.0, 12.0]);

    assert_eq!(parser.heading_size(1, 12.0), 36.0);
    assert_eq!(parser.heading_size(2, 12.0), 28.0);
}
