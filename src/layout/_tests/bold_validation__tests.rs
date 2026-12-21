use super::*;

// ============================================================================
// EXISTING TESTS (Phase 2)
// ============================================================================

#[test]
fn test_valid_bold_group() {
    let group = BoldGroup {
        text: "hello".to_string(),
        is_bold: true,
        first_char_in_group: Some('h'),
        last_char_in_group: Some('o'),
    };

    assert_eq!(BoldMarkerValidator::can_insert_markers(&group), BoldMarkerDecision::Insert);
}

#[test]
fn test_whitespace_only_group() {
    let group = BoldGroup {
        text: "   ".to_string(),
        is_bold: true,
        first_char_in_group: Some(' '),
        last_char_in_group: Some(' '),
    };

    assert_eq!(
        BoldMarkerValidator::can_insert_markers(&group),
        BoldMarkerDecision::Skip(ValidatorError::WhitespaceOnly)
    );
}

#[test]
fn test_invalid_opening_boundary() {
    let group = BoldGroup {
        text: "hello".to_string(),
        is_bold: true,
        first_char_in_group: Some(' '), // Space boundary!
        last_char_in_group: Some('o'),
    };

    assert_eq!(
        BoldMarkerValidator::can_insert_markers(&group),
        BoldMarkerDecision::Skip(ValidatorError::InvalidOpeningBoundary)
    );
}

#[test]
fn test_invalid_closing_boundary() {
    let group = BoldGroup {
        text: "hello".to_string(),
        is_bold: true,
        first_char_in_group: Some('h'),
        last_char_in_group: Some(' '), // Space boundary!
    };

    assert_eq!(
        BoldMarkerValidator::can_insert_markers(&group),
        BoldMarkerDecision::Skip(ValidatorError::InvalidClosingBoundary)
    );
}

#[test]
fn test_predict_markdown() {
    let valid = BoldGroup {
        text: "hello".to_string(),
        is_bold: true,
        first_char_in_group: Some('h'),
        last_char_in_group: Some('o'),
    };

    assert_eq!(BoldMarkerValidator::predict_markdown(&valid), "**hello**");

    let whitespace = BoldGroup {
        text: "   ".to_string(),
        is_bold: true,
        first_char_in_group: Some(' '),
        last_char_in_group: Some(' '),
    };

    assert_eq!(BoldMarkerValidator::predict_markdown(&whitespace), "   ");
}

// ============================================================================
// NEW TESTS (Task B.2: Enhanced Boundary Validation)
// ============================================================================

#[test]
fn test_bold_respects_word_boundaries() {
    // Bold content must have word boundaries before/after

    // Valid: space before and after
    assert!(BoldMarkerValidator::validate_boundary_context("word ", "bold", " text"));

    // Valid: beginning of line
    assert!(BoldMarkerValidator::validate_boundary_context("", "bold", " text"));

    // Valid: end of line
    assert!(BoldMarkerValidator::validate_boundary_context("word ", "bold", ""));

    // Valid: full isolation
    assert!(BoldMarkerValidator::validate_boundary_context("", "bold", ""));
}

#[test]
fn test_bold_between_spaces() {
    // Bold only when surrounded by word boundaries or line boundaries

    // Invalid: no space before (mid-word start)
    assert!(!BoldMarkerValidator::validate_boundary_context("the", "Bold", " word"));

    // Invalid: no space after (mid-word end)
    assert!(!BoldMarkerValidator::validate_boundary_context("the ", "bold", "ness"));

    // Invalid: both sides mid-word
    assert!(!BoldMarkerValidator::validate_boundary_context("the", "Bold", "ness"));
}

#[test]
fn test_camelcase_split_not_bolded_individually() {
    // Edge case from word fusion fix: split CamelCase words
    // "theGeneral" splits into "the" and "General"
    // If "General" is bolded, it shouldn't be marked as bold in markdown
    // because it's mid-word in the original PDF context

    // Scenario: "the" + "General" where "General" is marked bold
    // If we try to bold "General" without context, it looks like:
    // "the**General**" which violates CamelCase integrity

    // With context checking:
    assert!(BoldMarkerValidator::validate_boundary_context("the ", "General", "")); // Valid if preceded by space

    // But if no space (as in CamelCase fusion case):
    assert!(!BoldMarkerValidator::validate_boundary_context("the", "General", ""));
    // Invalid: mid-word
}

#[test]
fn test_newline_as_boundary() {
    // Newlines should be treated as word boundaries

    // Valid: newline before
    assert!(BoldMarkerValidator::validate_boundary_context("text\n", "bold", " more"));

    // Valid: newline after
    assert!(BoldMarkerValidator::validate_boundary_context("text ", "bold", "\n"));

    // Valid: newlines on both sides
    assert!(BoldMarkerValidator::validate_boundary_context("text\n", "bold", "\n"));
}

#[test]
fn test_punctuation_not_bolded() {
    // Punctuation-only content should not be marked bold
    // This is part of the pre-validation filter (Task B.1)

    // Test that validator rejects non-alphanumeric opening/closing
    let punct_group = BoldGroup {
        text: "---".to_string(),
        is_bold: true,
        first_char_in_group: Some('-'),
        last_char_in_group: Some('-'),
    };

    // This should fail the opening boundary check (- is not alphanumeric)
    // The validator checks boundaries before word content
    assert_eq!(
        BoldMarkerValidator::can_insert_markers(&punct_group),
        BoldMarkerDecision::Skip(ValidatorError::InvalidOpeningBoundary)
    );
}

#[test]
fn test_numeric_content_can_be_bold() {
    // Numbers can be bold if part of content
    let num_group = BoldGroup {
        text: "2024".to_string(),
        is_bold: true,
        first_char_in_group: Some('2'),
        last_char_in_group: Some('4'),
    };

    assert_eq!(BoldMarkerValidator::can_insert_markers(&num_group), BoldMarkerDecision::Insert);
}

#[test]
fn test_alphanumeric_mixed_content() {
    // Mixed alphanumeric should work
    let mixed_group = BoldGroup {
        text: "version2024".to_string(),
        is_bold: true,
        first_char_in_group: Some('v'),
        last_char_in_group: Some('4'),
    };

    assert_eq!(
        BoldMarkerValidator::can_insert_markers(&mixed_group),
        BoldMarkerDecision::Insert
    );
}

#[test]
fn test_no_empty_bold_markers_regression() {
    // Verify the combined fix prevents empty bold markers

    // Scenario 1: Whitespace-only content (caught by pre-filter)
    let empty_group = BoldGroup {
        text: " ".to_string(),
        is_bold: true,
        first_char_in_group: Some(' '),
        last_char_in_group: Some(' '),
    };

    assert_eq!(
        BoldMarkerValidator::can_insert_markers(&empty_group),
        BoldMarkerDecision::Skip(ValidatorError::WhitespaceOnly)
    );

    // Scenario 2: Non-word content (caught by neutralize logic)
    // This is tested in test_punctuation_not_bolded

    // If both filters work, no empty bold markers can be created
    assert_eq!(BoldMarkerValidator::predict_markdown(&empty_group), " ");
}

// ============================================================================
// NEW TESTS (Fix 2B: Unicode Whitespace Handling)
// ============================================================================

#[test]
fn test_fix_2b_nbsp_treated_as_whitespace() {
    // Fix 2B: Non-breaking space (U+00A0) should be treated as whitespace
    // This is common in justified PDF documents

    let nbsp_group = BoldGroup {
        text: "\u{00A0}hello".to_string(), // NBSP + content
        is_bold: true,
        first_char_in_group: Some('\u{00A0}'),
        last_char_in_group: Some('o'),
    };

    // Should reject due to invalid opening boundary (NBSP is whitespace)
    assert_eq!(
        BoldMarkerValidator::can_insert_markers(&nbsp_group),
        BoldMarkerDecision::Skip(ValidatorError::InvalidOpeningBoundary)
    );
}

#[test]
fn test_fix_2b_figure_space_treated_as_whitespace() {
    // Fix 2B: Figure space (U+2007) should be treated as whitespace
    // Used in tables for alignment

    let fig_space_group = BoldGroup {
        text: "hello\u{2007}".to_string(), // Content + figure space
        is_bold: true,
        first_char_in_group: Some('h'),
        last_char_in_group: Some('\u{2007}'),
    };

    // Should reject due to invalid closing boundary
    assert_eq!(
        BoldMarkerValidator::can_insert_markers(&fig_space_group),
        BoldMarkerDecision::Skip(ValidatorError::InvalidClosingBoundary)
    );
}

#[test]
fn test_fix_2b_narrow_nbsp_treated_as_whitespace() {
    // Fix 2B: Narrow no-break space (U+202F) should be treated as whitespace
    // Used in French and German typography

    let narrow_nbsp_group = BoldGroup {
        text: "hello\u{202F}world".to_string(), // NBSP in middle
        is_bold: true,
        first_char_in_group: Some('h'),
        last_char_in_group: Some('d'),
    };

    // Should accept: has word content, valid boundaries
    assert_eq!(
        BoldMarkerValidator::can_insert_markers(&narrow_nbsp_group),
        BoldMarkerDecision::Insert
    );
    // The narrow space in the middle doesn't affect boundaries
}

#[test]
fn test_fix_2b_ideographic_space_treated_as_whitespace() {
    // Fix 2B: Ideographic space (U+3000) should be treated as whitespace
    // Used in Asian typesetting

    let ideo_space_group = BoldGroup {
        text: "hello\u{3000}".to_string(), // Content + ideographic space
        is_bold: true,
        first_char_in_group: Some('h'),
        last_char_in_group: Some('\u{3000}'),
    };

    // Should reject due to invalid closing boundary
    assert_eq!(
        BoldMarkerValidator::can_insert_markers(&ideo_space_group),
        BoldMarkerDecision::Skip(ValidatorError::InvalidClosingBoundary)
    );
}

#[test]
fn test_fix_2b_unicode_bom_treated_as_whitespace() {
    // Fix 2B: Zero-width no-break space / BOM (U+FEFF) should be treated as whitespace
    // Rarely appears in PDFs but defensive against edge cases

    let bom_group = BoldGroup {
        text: "\u{FEFF}hello".to_string(), // BOM + content
        is_bold: true,
        first_char_in_group: Some('\u{FEFF}'),
        last_char_in_group: Some('o'),
    };

    // Should reject due to invalid opening boundary
    assert_eq!(
        BoldMarkerValidator::can_insert_markers(&bom_group),
        BoldMarkerDecision::Skip(ValidatorError::InvalidOpeningBoundary)
    );
}

#[test]
fn test_fix_2b_has_word_content_with_unicode_whitespace() {
    // Fix 2B: has_word_content() detects actual content amid Unicode whitespace

    // NBSP only = no content
    let nbsp_only = BoldGroup {
        text: "\u{00A0}\u{00A0}".to_string(),
        is_bold: true,
        first_char_in_group: Some('\u{00A0}'),
        last_char_in_group: Some('\u{00A0}'),
    };
    assert!(!nbsp_only.has_word_content());

    // Mixed: NBSP + content = has content
    let nbsp_mixed = BoldGroup {
        text: "\u{00A0}hello\u{00A0}".to_string(),
        is_bold: true,
        first_char_in_group: Some('\u{00A0}'),
        last_char_in_group: Some('\u{00A0}'),
    };
    assert!(nbsp_mixed.has_word_content());

    // Figure space + content
    let fig_mixed = BoldGroup {
        text: "\u{2007}world\u{2007}".to_string(),
        is_bold: true,
        first_char_in_group: Some('\u{2007}'),
        last_char_in_group: Some('\u{2007}'),
    };
    assert!(fig_mixed.has_word_content());
}

#[test]
fn test_fix_2b_no_empty_markers_with_unicode_spaces() {
    // Fix 2B: Integration test - Unicode spaces can't create empty bold markers
    // Even if content is surrounded by NBSP, we either accept valid text or reject empty

    // Scenario 1: Only Unicode whitespace = rejected
    let unicode_only = BoldGroup {
        text: "\u{00A0}\u{2007}\u{202F}\u{3000}".to_string(),
        is_bold: true,
        first_char_in_group: Some('\u{00A0}'),
        last_char_in_group: Some('\u{3000}'),
    };

    // WhitespaceOnly is caught before boundary checks (validator
    // rejects all-whitespace content at the top level).
    assert_eq!(
        BoldMarkerValidator::can_insert_markers(&unicode_only),
        BoldMarkerDecision::Skip(ValidatorError::WhitespaceOnly)
    );
    // Prediction: no bold markers
    assert_eq!(BoldMarkerValidator::predict_markdown(&unicode_only), unicode_only.text);

    // Scenario 2: Actual content with Unicode spaces around it
    // If boundaries are trimmed, content is valid
    // (This is covered by Fix 2A tests, but here we validate boundaries don't accept Unicode spaces)
    let valid_with_unicode = BoldGroup {
        text: "\u{00A0}hello\u{00A0}".to_string(),
        is_bold: true,
        first_char_in_group: Some('h'), // From trimming (Fix 2A)
        last_char_in_group: Some('o'),  // From trimming (Fix 2A)
    };

    // With trimmed boundaries, this should be valid
    assert_eq!(
        BoldMarkerValidator::can_insert_markers(&valid_with_unicode),
        BoldMarkerDecision::Insert
    );
}

#[test]
fn test_fix_2b_policy_pdf_scenario() {
    // Fix 2B: Real-world scenario from policy PDFs
    // These documents often use NBSP for justified spacing and alignment

    // Anti-Bribery policy example: "Policy" followed by NBSP (for spacing)
    let policy_text = BoldGroup {
        text: "Policy\u{00A0}".to_string(), // "Policy" + NBSP
        is_bold: true,
        first_char_in_group: Some('P'),
        last_char_in_group: Some('\u{00A0}'), // NBSP at boundary
    };

    // Should reject: NBSP is not a valid closing boundary
    assert_eq!(
        BoldMarkerValidator::can_insert_markers(&policy_text),
        BoldMarkerDecision::Skip(ValidatorError::InvalidClosingBoundary)
    );
}

#[test]
fn test_fix_2b_combined_with_ascii_whitespace() {
    // Fix 2B: Both ASCII and Unicode whitespace should be handled
    // Content: "text" with regular space and NBSP around it

    let combined = BoldGroup {
        text: " \u{00A0}text\u{00A0} ".to_string(),
        is_bold: true,
        first_char_in_group: Some(' '), // Could be space or NBSP
        last_char_in_group: Some(' '),  // Could be space or NBSP
    };

    // Validator should reject (boundaries are whitespace)
    assert_eq!(
        BoldMarkerValidator::can_insert_markers(&combined),
        BoldMarkerDecision::Skip(ValidatorError::InvalidOpeningBoundary)
    );

    // But has_word_content should be true (there's actual content)
    assert!(combined.has_word_content());
}

#[test]
fn test_fix_2b_unicode_space_in_middle_allowed() {
    // Fix 2B: Unicode spaces in the MIDDLE of content are fine
    // Only boundaries matter for bold marker validity

    // "hello NBSP world" - should be valid content with internal spacing
    let internal_space = BoldGroup {
        text: "hello\u{00A0}world".to_string(),
        is_bold: true,
        first_char_in_group: Some('h'),
        last_char_in_group: Some('d'),
    };

    // Should accept: valid word boundaries, has content
    assert_eq!(
        BoldMarkerValidator::can_insert_markers(&internal_space),
        BoldMarkerDecision::Insert
    );
    assert_eq!(BoldMarkerValidator::predict_markdown(&internal_space), "**hello\u{00A0}world**");
}
