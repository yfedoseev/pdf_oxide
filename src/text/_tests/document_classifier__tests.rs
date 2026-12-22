use super::*;

#[test]
fn test_citation_detection() {
    assert!(DocumentClassifier::looks_like_citation("et al"));
    assert!(DocumentClassifier::looks_like_citation("et. al"));
    assert!(DocumentClassifier::looks_like_citation("[1]"));
    assert!(DocumentClassifier::looks_like_citation("[42]"));
    assert!(!DocumentClassifier::looks_like_citation("hello world"));
}

#[test]
fn test_math_symbol_detection() {
    assert!(DocumentClassifier::contains_math_symbols("π is pi"));
    assert!(DocumentClassifier::contains_math_symbols("∫ is integral"));
    assert!(!DocumentClassifier::contains_math_symbols("hello world"));
}

#[test]
fn test_math_symbol_recognition() {
    assert!(DocumentClassifier::is_math_symbol('π'));
    assert!(DocumentClassifier::is_math_symbol('∫'));
    assert!(DocumentClassifier::is_math_symbol('≈'));
    assert!(!DocumentClassifier::is_math_symbol('a'));
}

#[test]
fn test_form_field_detection() {
    assert!(DocumentClassifier::contains_form_field_markers("Name: ___________"));
    assert!(DocumentClassifier::contains_form_field_markers("[X] Check here"));
    assert!(DocumentClassifier::contains_form_field_markers("Address: _______"));
    assert!(!DocumentClassifier::contains_form_field_markers("This is normal text"));
}

#[test]
fn test_justified_text_detection() {
    assert!(DocumentClassifier::looks_justified(
        "This  is  justified  text  with  variable  spacing"
    ));
    assert!(!DocumentClassifier::looks_justified("Short text"));
    assert!(!DocumentClassifier::looks_justified(""));
}

#[test]
fn test_word_gap_extraction() {
    let gaps = DocumentClassifier::extract_word_gaps("word1 word2  word3");
    assert!(!gaps.is_empty());
    // Should detect gaps between words
    assert!(gaps.len() >= 2);
}

#[test]
fn test_classify_form_document() {
    let lines = vec![
        "Name: ___________",
        "Address: _______",
        "Phone: ___________",
        "[X] Check here",
    ];

    let (doc_type, stats) = DocumentClassifier::classify_lines(lines.into_iter());

    // Should detect as form due to high form field percentage
    assert_eq!(doc_type, DocumentType::Form);
    assert!(stats.form_field_percentage > 15.0);
}

#[test]
fn test_academic_characteristics_detection() {
    let lines = vec![
        "Abstract: We prove that π ≈ ∑ contribution",
        "Smith et al. (2020) showed π in ∫ dx",
        "From [1] we know ∂ exists with ∞ solutions",
        "Therefore λ > 0 and α ∈ (0,1)",
    ];

    let (_doc_type, stats) = DocumentClassifier::classify_lines(lines.into_iter());

    // Should detect academic characteristics: citations and math symbols
    // Classification depends on all detected metrics working together
    assert!(stats.math_symbols_count > 2, "Should detect multiple math symbols");
    assert!(stats.citation_percentage > 0.0, "Should detect academic citations");
}

#[test]
fn test_classify_justified_document() {
    let lines = vec![
        "This  is  justified  text  with  variable  spacing  throughout",
        "The  document  maintains  consistent  margins  on  both  sides",
        "Justified  alignment  is  common  in  policy  and  legal  texts",
        "Each  line  extends  to  the  right  margin  with  adjustments",
    ];

    let (doc_type, stats) = DocumentClassifier::classify_lines(lines.into_iter());

    // Should detect justified text characteristics
    assert!(stats.justified_lines_percentage > 30.0);
    // Will classify based on all detected characteristics
    // May be Policy, Government, Academic, or Mixed depending on other metrics
    assert!(matches!(
        doc_type,
        DocumentType::Policy
            | DocumentType::Government
            | DocumentType::Academic
            | DocumentType::Mixed
    ));
}

#[test]
fn test_statistics_calculation() {
    let lines = vec!["short", "medium length", "very long line here"];

    let (_doc_type, stats) = DocumentClassifier::classify_lines(lines.into_iter());

    // Should calculate statistics
    assert!(stats.line_count > 0);
    assert!(stats.avg_chars_per_line > 0.0);
    assert!(stats.char_variance >= 0.0);
}

#[test]
fn test_empty_document() {
    let lines: Vec<&str> = vec![];
    let (_doc_type, stats) = DocumentClassifier::classify_lines(lines.into_iter());

    // Should handle empty documents gracefully
    assert_eq!(stats.line_count, 0);
    assert_eq!(stats.avg_chars_per_line, 0.0);
}
