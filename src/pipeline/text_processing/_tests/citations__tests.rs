use super::*;

#[test]
fn test_detect_numeric_bracket() {
    let detector = CitationDetector::new();
    let text = "Text [1] here";
    let citations = detector.detect_citations(text);
    assert!(!citations.is_empty());
}
