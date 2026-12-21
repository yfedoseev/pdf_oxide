use super::*;

#[test]
fn test_parse_simple_text() {
    let parser = PlainTextParser::new();
    let config = InputParserConfig::default();

    let input = "Hello World";
    let elements = parser.parse(input, &config).unwrap();

    assert_eq!(elements.len(), 1);
    if let ContentElement::Text(text) = &elements[0] {
        assert_eq!(text.text, "Hello World");
    } else {
        panic!("Expected text element");
    }
}

#[test]
fn test_parse_multiple_paragraphs() {
    let parser = PlainTextParser::new();
    let config = InputParserConfig::default();

    let input = "First paragraph.\n\nSecond paragraph.";
    let elements = parser.parse(input, &config).unwrap();

    assert_eq!(elements.len(), 2);

    if let ContentElement::Text(text) = &elements[0] {
        assert_eq!(text.text, "First paragraph.");
    }
    if let ContentElement::Text(text) = &elements[1] {
        assert_eq!(text.text, "Second paragraph.");
    }
}

#[test]
fn test_preserve_line_breaks() {
    let parser = PlainTextParser::new().with_preserved_line_breaks(true);
    let config = InputParserConfig::default();

    let input = "Line 1\nLine 2\nLine 3";
    let elements = parser.parse(input, &config).unwrap();

    assert_eq!(elements.len(), 3);
}

#[test]
fn test_reflow_text() {
    let parser = PlainTextParser::new().with_preserved_line_breaks(false);
    let config = InputParserConfig::default();

    let input = "Line 1\nLine 2\nLine 3";
    let elements = parser.parse(input, &config).unwrap();

    // Should be reflowed into one paragraph
    assert_eq!(elements.len(), 1);

    if let ContentElement::Text(text) = &elements[0] {
        assert_eq!(text.text, "Line 1 Line 2 Line 3");
    }
}

#[test]
fn test_split_paragraphs() {
    let parser = PlainTextParser::new();

    let input = "Para 1 line 1\nPara 1 line 2\n\nPara 2";
    let paragraphs = parser.split_paragraphs(input);

    assert_eq!(paragraphs.len(), 2);
    assert_eq!(paragraphs[0], "Para 1 line 1 Para 1 line 2");
    assert_eq!(paragraphs[1], "Para 2");
}

#[test]
fn test_reading_order() {
    let parser = PlainTextParser::new();
    let config = InputParserConfig::default();

    let input = "First\n\nSecond\n\nThird";
    let elements = parser.parse(input, &config).unwrap();

    for (i, element) in elements.iter().enumerate() {
        if let ContentElement::Text(text) = element {
            assert_eq!(text.reading_order, Some(i));
        }
    }
}

#[test]
fn test_empty_input() {
    let parser = PlainTextParser::new();
    let config = InputParserConfig::default();

    let elements = parser.parse("", &config).unwrap();
    assert!(elements.is_empty());
}

#[test]
fn test_whitespace_only() {
    let parser = PlainTextParser::new();
    let config = InputParserConfig::default();

    let elements = parser.parse("   \n\n   ", &config).unwrap();
    assert!(elements.is_empty());
}
