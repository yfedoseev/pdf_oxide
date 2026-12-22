use super::*;

fn create_char_info(code: u32) -> CharacterInfo {
    CharacterInfo {
        code,
        glyph_id: Some(1),
        width: 0.5,
        x_position: 0.0,
        tj_offset: None,
        font_size: 12.0,
        is_ligature: false,
        original_ligature: None,
        protected_from_split: false,
    }
}

fn string_to_chars(s: &str) -> Vec<CharacterInfo> {
    s.chars().map(|ch| create_char_info(ch as u32)).collect()
}

#[test]
fn test_email_pattern_detection() {
    let chars = string_to_chars("user@example.com");
    assert!(PatternDetector::has_email_pattern(&chars), "Should detect email pattern");
}

#[test]
fn test_email_pattern_no_domain() {
    let chars = string_to_chars("user@example");
    assert!(
        !PatternDetector::has_email_pattern(&chars),
        "Should not detect email without dot in domain"
    );
}

#[test]
fn test_url_pattern_http() {
    let chars = string_to_chars("http://example.com");
    assert!(PatternDetector::has_url_pattern(&chars), "Should detect http:// URL");
}

#[test]
fn test_url_pattern_https() {
    let chars = string_to_chars("https://example.com");
    assert!(PatternDetector::has_url_pattern(&chars), "Should detect https:// URL");
}

#[test]
fn test_email_protection() {
    let mut chars = string_to_chars("user@example.com");
    let config = PatternPreservationConfig::default();

    PatternDetector::mark_pattern_contexts(&mut chars, &config).unwrap();

    // All characters should be protected
    for (i, ch) in chars.iter().enumerate() {
        assert!(ch.protected_from_split, "Character {} should be protected", i);
    }
}

#[test]
fn test_url_protection() {
    let mut chars = string_to_chars("http://example.com");
    let config = PatternPreservationConfig::default();

    PatternDetector::mark_pattern_contexts(&mut chars, &config).unwrap();

    // All characters should be protected
    for (i, ch) in chars.iter().enumerate() {
        assert!(ch.protected_from_split, "Character {} should be protected", i);
    }
}

#[test]
fn test_pattern_detection_disabled() {
    let mut chars = string_to_chars("user@example.com");
    let config = PatternPreservationConfig {
        preserve_patterns: false,
        detect_emails: true,
        detect_urls: true,
    };

    PatternDetector::mark_pattern_contexts(&mut chars, &config).unwrap();

    // No characters should be protected when disabled
    for ch in &chars {
        assert!(!ch.protected_from_split, "Characters should not be protected when disabled");
    }
}

#[test]
fn test_mixed_content() {
    let mut chars = string_to_chars("Contact user@example.com for more info");
    let config = PatternPreservationConfig::default();

    PatternDetector::mark_pattern_contexts(&mut chars, &config).unwrap();

    // Extract email portion
    let email_start = "Contact ".len();
    let email_end = email_start + "user@example.com".len();

    // Email characters should be protected
    for i in email_start..email_end {
        assert!(chars[i].protected_from_split, "Email character {} should be protected", i);
    }

    // Non-email characters should not be protected
    for i in 0..email_start {
        assert!(
            !chars[i].protected_from_split,
            "Non-email character {} should not be protected",
            i
        );
    }
}
