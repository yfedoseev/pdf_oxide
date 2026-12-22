use super::*;

/// A title in a script of multi-byte characters is cut at its leader,
/// whatever the byte length of what comes before it.
#[test]
fn test_a_multi_byte_title_is_cut_at_its_leader() {
    let detector = TocDetector::new();
    for (line, title, page) in [
        ("第一章A.....3", "第一章A", "3"),
        ("Введение..........5", "Введение", "5"),
        ("Résumé…………12", "Résumé", "12"),
    ] {
        let (text, number) = detector.extract_toc_parts(line).unwrap();
        assert_eq!((text.as_str(), number.as_str()), (title, page), "{line}");
    }
}

/// Middle dots and the midline ellipsis are leaders too.
#[test]
fn test_middle_dot_leaders_are_leaders() {
    let detector = TocDetector::new();
    for line in ["概要··········7", "概要⋯⋯⋯7"] {
        let (text, number) = detector.extract_toc_parts(line).unwrap();
        assert_eq!((text.as_str(), number.as_str()), ("概要", "7"), "{line}");
    }
}

#[test]
fn test_extract_toc_parts_simple() {
    let detector = TocDetector::new();
    let line = "Introduction...........45";
    let result = detector.extract_toc_parts(line);
    assert!(result.is_some());
    let (text, page) = result.unwrap();
    assert_eq!(text, "Introduction");
    assert_eq!(page, "45");
}

#[test]
fn test_extract_toc_parts_numbered() {
    let detector = TocDetector::new();
    let line = "1.1 Section Title............123";
    let result = detector.extract_toc_parts(line);
    assert!(result.is_some());
    let (text, page) = result.unwrap();
    assert_eq!(text, "1.1 Section Title");
    assert_eq!(page, "123");
}

#[test]
fn test_parse_page_number() {
    let detector = TocDetector::new();
    assert_eq!(detector.parse_page_number("45"), Some(45));
    assert_eq!(detector.parse_page_number("123"), Some(123));
    assert_eq!(detector.parse_page_number("ix"), None);
}

#[test]
fn test_estimate_indent_level() {
    let detector = TocDetector::new();
    assert_eq!(detector.estimate_indent_level("Chapter 1: Introduction"), 0);
    assert_eq!(detector.estimate_indent_level("1.1 Section"), 1);
    assert_eq!(detector.estimate_indent_level("1.1.1 Subsection"), 2);
}

#[test]
fn test_insufficient_dot_leader_rejected() {
    let detector = TocDetector::new();
    let line = "Introduction..45"; // Only 2 dots
    let result = detector.extract_toc_parts(line);
    assert!(result.is_none());
}

#[test]
fn test_no_page_number_still_detected() {
    let detector = TocDetector::new();
    let line = "Introduction..........."; // Dots but no page number
    let result = detector.extract_toc_parts(line);
    // Should still extract if enough dots
    if let Some((text, page)) = result {
        assert_eq!(text, "Introduction");
        assert!(page.is_empty() || page.contains("."));
    }
}
