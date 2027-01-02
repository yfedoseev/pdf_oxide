use super::*;

/// Test that ACADEMIC profile uses aggressive thresholds
///
/// Academic papers have tight spacing (especially around punctuation).
/// The profile should:
/// - Use lower TJ offset threshold (-90 instead of -120)
/// - Use lower word margin ratio (0.12 instead of 0.1)
/// - Enable adaptive threshold for dynamic adjustment
#[test]
fn test_academic_profile_thresholds() {
    let profile =
        crate::config::ExtractionProfile::for_document_type(crate::config::DocumentType::Academic);

    // Academic papers should be more aggressive with space insertion
    assert!(
        profile.tj_offset_threshold < -100.0,
        "Academic should use lower TJ threshold for more spaces"
    );

    // Academic papers should have tighter word margins
    assert!(
        profile.word_margin_ratio <= 0.15,
        "Academic should use conservative word margin"
    );

    // Verify we can create a config from the profile
    let config = TextExtractionConfig::with_space_threshold(profile.tj_offset_threshold);
    assert_eq!(config.space_insertion_threshold, profile.tj_offset_threshold);
}

/// Test that POLICY profile uses conservative thresholds
///
/// Policy documents (like GDPR) have justified text with precise spacing.
/// The profile should:
/// - Use higher TJ offset threshold (-110 to preserve structure)
/// - Use higher word margin ratio (0.18-0.2 for justified text)
/// - Preserve column boundaries and table structure
#[test]
fn test_policy_profile_thresholds() {
    let profile =
        crate::config::ExtractionProfile::for_document_type(crate::config::DocumentType::Policy);

    // Policy documents should be more conservative to preserve structure
    assert!(
        profile.tj_offset_threshold > -120.0,
        "Policy should use higher TJ threshold to avoid over-spacing"
    );

    // Policy documents should have looser word margins for justified text
    assert!(
        profile.word_margin_ratio >= 0.15,
        "Policy should use higher word margin for justified text"
    );

    let config = TextExtractionConfig::with_space_threshold(profile.tj_offset_threshold);
    assert_eq!(config.space_insertion_threshold, profile.tj_offset_threshold);
}

/// Test that FORM profile preserves field boundaries
///
/// Forms have checkboxes, fields, and precise layout.
/// The profile should:
/// - Use conservative thresholds to avoid merging fields
/// - High column boundary threshold to preserve structure
/// - Enable adaptive threshold for form field detection
#[test]
fn test_form_profile_thresholds() {
    let profile =
        crate::config::ExtractionProfile::for_document_type(crate::config::DocumentType::Form);

    // Forms should preserve field structure with conservative spacing
    assert!(
        profile.tj_offset_threshold >= -120.0,
        "Form profile should be conservative with space insertion"
    );

    let config = TextExtractionConfig::with_space_threshold(profile.tj_offset_threshold);
    assert_eq!(config.space_insertion_threshold, profile.tj_offset_threshold);
}

/// Test that profile selection works correctly for document types
#[test]
fn test_profile_selection_for_document_types() {
    let academic =
        crate::config::ExtractionProfile::for_document_type(crate::config::DocumentType::Academic);
    let policy =
        crate::config::ExtractionProfile::for_document_type(crate::config::DocumentType::Policy);
    let form =
        crate::config::ExtractionProfile::for_document_type(crate::config::DocumentType::Form);
    let mixed =
        crate::config::ExtractionProfile::for_document_type(crate::config::DocumentType::Mixed);

    // Verify each profile has distinct thresholds
    let thresholds = [
        academic.tj_offset_threshold,
        policy.tj_offset_threshold,
        form.tj_offset_threshold,
        mixed.tj_offset_threshold,
    ];

    // At least some profiles should have different thresholds
    let unique_count = thresholds
        .iter()
        .filter(|t| !thresholds.iter().skip(1).any(|other| other == *t))
        .count();

    assert!(
        unique_count > 0,
        "Profiles should have different thresholds for different document types"
    );
}

/// Test that TextExtractionConfig can accept a profile
#[test]
fn test_config_with_profile() {
    let profile = crate::config::ExtractionProfile::ACADEMIC;

    // Should be able to create config with profile thresholds
    let config = TextExtractionConfig::with_space_threshold(profile.tj_offset_threshold);

    assert_eq!(config.space_insertion_threshold, profile.tj_offset_threshold);
}

/// Test that profiles have reasonable threshold ranges
#[test]
fn test_profile_thresholds_in_reasonable_range() {
    let profiles = vec![
        crate::config::ExtractionProfile::CONSERVATIVE,
        crate::config::ExtractionProfile::ACADEMIC,
        crate::config::ExtractionProfile::POLICY,
        crate::config::ExtractionProfile::FORM,
    ];

    for profile in profiles {
        // TJ offsets should be negative (per PDF spec)
        assert!(
            profile.tj_offset_threshold < 0.0,
            "TJ threshold must be negative ({})",
            profile.name
        );

        // Should be in reasonable range (-150 to -50)
        assert!(
            profile.tj_offset_threshold >= -150.0 && profile.tj_offset_threshold <= -50.0,
            "TJ threshold out of range for {} ({})",
            profile.name,
            profile.tj_offset_threshold
        );

        // Word margin ratios should be positive and reasonable (0.05 to 0.25)
        assert!(
            profile.word_margin_ratio > 0.0 && profile.word_margin_ratio < 1.0,
            "Word margin ratio must be between 0 and 1 for {}",
            profile.name
        );

        // Space threshold EM ratio should be positive
        #[allow(deprecated)] // the knob is kept and still has a value
        let space_threshold_em_ratio = profile.space_threshold_em_ratio;
        assert!(
            space_threshold_em_ratio > 0.0,
            "Space threshold EM ratio must be positive for {}",
            profile.name
        );
    }
}

/// Test that multiple profiles can coexist
#[test]
fn test_multiple_profiles_independent() {
    let academic =
        crate::config::ExtractionProfile::for_document_type(crate::config::DocumentType::Academic);
    let policy =
        crate::config::ExtractionProfile::for_document_type(crate::config::DocumentType::Policy);

    // Create configs from both profiles
    let academic_config = TextExtractionConfig::with_space_threshold(academic.tj_offset_threshold);
    let policy_config = TextExtractionConfig::with_space_threshold(policy.tj_offset_threshold);

    // Verify they have different thresholds
    assert_ne!(
        academic_config.space_insertion_threshold, policy_config.space_insertion_threshold,
        "Academic and policy configs should have different thresholds"
    );
}

/// Test that default config is backward-compatible
#[test]
fn test_default_config_backward_compatible() {
    let default_config = TextExtractionConfig::default();
    let conservative_profile = crate::config::ExtractionProfile::CONSERVATIVE;

    // Default should match or be compatible with conservative profile
    assert_eq!(
        default_config.space_insertion_threshold, conservative_profile.tj_offset_threshold,
        "Default config should use conservative threshold for backward compatibility"
    );
}

/// Test that adjacent table cell values get spaces inserted between them.
///
/// Simulates a form where two "$0.00" values are in adjacent cells with
/// a small positive gap (1pt). The merge logic should insert a space because
/// the spans are clearly separate tokens (ending/starting with digits/currency).
#[test]
fn test_adjacent_table_cell_values_not_concatenated() {
    let mut extractor = TextExtractor::new();
    extractor.merging_config = SpanMergingConfig::legacy();

    // "$0.00" at 10pt font is about 30pt wide (5 chars * ~6pt average width)
    // Second value starts at x=131, creating a 1pt gap (100 + 30 = 130, gap = 1pt)
    extractor.spans = vec![
        TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            past_pen: Vec::new(),
            text_rise: 0.0,
            artifact_type: None,
            text: "$0.00".to_string(),
            bbox: Rect::new(100.0, 700.0, 30.0, 10.0),
            font_name: "F1".to_string(),
            font_size: 10.0,
            font_weight: FontWeight::Normal,
            color: Color::black(),
            mcid: None,
            mcid_scope: None,
            sequence: 0,
            bdc_seq: 0,
            split_boundary_before: false,
            offset_semantic: false,
            is_italic: false,
            is_monospace: false,
            char_spacing: 0.0,
            word_spacing: 0.0,
            horizontal_scaling: 100.0,
            primary_detected: false,
            char_widths: vec![],
            char_x_offsets: Vec::new(),
            heading_level: None,
            rotation_degrees: 0.0,
            bidi_settled: false,
            wmode: 0,
            rtl_draw_logical: false,
            visual_order: false,
            mirrored: false,
            page_rotation_applied: 0,
            render_mode: 0,
            replacement_text: false,
            caps: Default::default(),
            clipped: false,
            font_key: 0,
        },
        TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            past_pen: Vec::new(),
            text_rise: 0.0,
            artifact_type: None,
            text: "$0.00".to_string(),
            bbox: Rect::new(131.0, 700.0, 30.0, 10.0), // 1pt gap
            font_name: "F1".to_string(),
            font_size: 10.0,
            font_weight: FontWeight::Normal,
            color: Color::black(),
            mcid: None,
            mcid_scope: None,
            sequence: 1,
            bdc_seq: 0,
            split_boundary_before: false,
            offset_semantic: false,
            is_italic: false,
            is_monospace: false,
            char_spacing: 0.0,
            word_spacing: 0.0,
            horizontal_scaling: 100.0,
            primary_detected: false,
            char_widths: vec![],
            char_x_offsets: Vec::new(),
            heading_level: None,
            rotation_degrees: 0.0,
            bidi_settled: false,
            wmode: 0,
            rtl_draw_logical: false,
            visual_order: false,
            mirrored: false,
            page_rotation_applied: 0,
            render_mode: 0,
            replacement_text: false,
            caps: Default::default(),
            clipped: false,
            font_key: 0,
        },
    ];

    extractor.merge_adjacent_spans();
    assert_eq!(extractor.spans.len(), 1, "Adjacent spans should merge");
    assert_eq!(
        extractor.spans[0].text, "$0.00 $0.00",
        "Adjacent table cell values should have space between them, got: '{}'",
        extractor.spans[0].text
    );
}

/// Test that adjacent numeric values with small gaps get spaces.
/// Covers cases like "100200" that should be "100 200" in table contexts.
/// Two values a gap apart in any script's digits are two values, as
/// `100` and `200` are.
#[test]
fn test_adjacent_values_in_any_scripts_digits_are_two() {
    for (a, b) in [("١٠٠", "٢٠٠"), ("१००", "२००"), ("๑๐๐", "๒๐๐")] {
        let mut extractor = TextExtractor::new();
        extractor.merging_config = SpanMergingConfig::legacy();
        let span = |text: &str, x: f32| TextSpan {
            text: text.to_string(),
            bbox: Rect::new(x, 500.0, 18.0, 10.0),
            font_name: "F1".to_string(),
            font_size: 10.0,
            ..TextSpan::default()
        };
        extractor.spans = vec![span(a, 200.0), span(b, 219.5)];
        extractor.merge_adjacent_spans();
        let text: String = extractor.spans.iter().map(|s| s.text.as_str()).collect();
        // Arabic-Indic values read right to left, as their line does.
        assert!(
            text.contains(&format!("{a} {b}")) || text.contains(&format!("{b} {a}")),
            "{text:?}"
        );
    }
}

#[test]
fn test_adjacent_numeric_values_not_concatenated() {
    let mut extractor = TextExtractor::new();
    extractor.merging_config = SpanMergingConfig::legacy();

    extractor.spans = vec![
        TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            past_pen: Vec::new(),
            text_rise: 0.0,
            artifact_type: None,
            text: "100".to_string(),
            bbox: Rect::new(200.0, 500.0, 18.0, 10.0),
            font_name: "F1".to_string(),
            font_size: 10.0,
            font_weight: FontWeight::Normal,
            color: Color::black(),
            mcid: None,
            mcid_scope: None,
            sequence: 0,
            bdc_seq: 0,
            split_boundary_before: false,
            offset_semantic: false,
            is_italic: false,
            is_monospace: false,
            char_spacing: 0.0,
            word_spacing: 0.0,
            horizontal_scaling: 100.0,
            primary_detected: false,
            char_widths: vec![],
            char_x_offsets: Vec::new(),
            heading_level: None,
            rotation_degrees: 0.0,
            bidi_settled: false,
            wmode: 0,
            rtl_draw_logical: false,
            visual_order: false,
            mirrored: false,
            page_rotation_applied: 0,
            render_mode: 0,
            replacement_text: false,
            caps: Default::default(),
            clipped: false,
            font_key: 0,
        },
        TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            past_pen: Vec::new(),
            text_rise: 0.0,
            artifact_type: None,
            text: "200".to_string(),
            bbox: Rect::new(219.5, 500.0, 18.0, 10.0), // 1.5pt gap
            font_name: "F1".to_string(),
            font_size: 10.0,
            font_weight: FontWeight::Normal,
            color: Color::black(),
            mcid: None,
            mcid_scope: None,
            sequence: 1,
            bdc_seq: 0,
            split_boundary_before: false,
            offset_semantic: false,
            is_italic: false,
            is_monospace: false,
            char_spacing: 0.0,
            word_spacing: 0.0,
            horizontal_scaling: 100.0,
            primary_detected: false,
            char_widths: vec![],
            char_x_offsets: Vec::new(),
            heading_level: None,
            rotation_degrees: 0.0,
            bidi_settled: false,
            wmode: 0,
            rtl_draw_logical: false,
            visual_order: false,
            mirrored: false,
            page_rotation_applied: 0,
            render_mode: 0,
            replacement_text: false,
            caps: Default::default(),
            clipped: false,
            font_key: 0,
        },
    ];

    extractor.merge_adjacent_spans();
    assert_eq!(extractor.spans.len(), 1, "Adjacent spans should merge");
    assert_eq!(
        extractor.spans[0].text, "100 200",
        "Adjacent numeric values should have space between them, got: '{}'",
        extractor.spans[0].text
    );
}

/// Ensure that true word fragments (zero gap) still merge without space.
/// E.g., "Hel" + "lo" with gap=0 should become "Hello" not "Hel lo".
#[test]
fn test_word_fragments_zero_gap_no_space() {
    let mut extractor = TextExtractor::new();
    extractor.merging_config = SpanMergingConfig::legacy();

    extractor.spans = vec![
        TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            past_pen: Vec::new(),
            text_rise: 0.0,
            artifact_type: None,
            text: "Hel".to_string(),
            bbox: Rect::new(100.0, 700.0, 18.0, 12.0),
            font_name: "F1".to_string(),
            font_size: 12.0,
            font_weight: FontWeight::Normal,
            color: Color::black(),
            mcid: None,
            mcid_scope: None,
            sequence: 0,
            bdc_seq: 0,
            split_boundary_before: false,
            offset_semantic: false,
            is_italic: false,
            is_monospace: false,
            char_spacing: 0.0,
            word_spacing: 0.0,
            horizontal_scaling: 100.0,
            primary_detected: false,
            char_widths: vec![],
            char_x_offsets: Vec::new(),
            heading_level: None,
            rotation_degrees: 0.0,
            bidi_settled: false,
            wmode: 0,
            rtl_draw_logical: false,
            visual_order: false,
            mirrored: false,
            page_rotation_applied: 0,
            render_mode: 0,
            replacement_text: false,
            caps: Default::default(),
            clipped: false,
            font_key: 0,
        },
        TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            past_pen: Vec::new(),
            text_rise: 0.0,
            artifact_type: None,
            text: "lo".to_string(),
            bbox: Rect::new(118.0, 700.0, 12.0, 12.0), // 0pt gap
            font_name: "F1".to_string(),
            font_size: 12.0,
            font_weight: FontWeight::Normal,
            color: Color::black(),
            mcid: None,
            mcid_scope: None,
            sequence: 1,
            bdc_seq: 0,
            split_boundary_before: false,
            offset_semantic: false,
            is_italic: false,
            is_monospace: false,
            char_spacing: 0.0,
            word_spacing: 0.0,
            horizontal_scaling: 100.0,
            primary_detected: false,
            char_widths: vec![],
            char_x_offsets: Vec::new(),
            heading_level: None,
            rotation_degrees: 0.0,
            bidi_settled: false,
            wmode: 0,
            rtl_draw_logical: false,
            visual_order: false,
            mirrored: false,
            page_rotation_applied: 0,
            render_mode: 0,
            replacement_text: false,
            caps: Default::default(),
            clipped: false,
            font_key: 0,
        },
    ];

    extractor.merge_adjacent_spans();
    assert_eq!(extractor.spans.len(), 1, "Adjacent spans should merge");
    assert_eq!(
        extractor.spans[0].text, "Hello",
        "Zero-gap word fragments should merge without space, got: '{}'",
        extractor.spans[0].text
    );
}

// ========================================================================
// Digit runs a gap apart are never joined with an invented decimal point
// ========================================================================

/// Spans of `text` at `(x, width)` on one baseline, in one font at
/// `size`, merged as `extract_text` merges them.
fn merged_digit_runs(runs: &[(&str, f32, f32)], size: f32) -> Vec<String> {
    let mut extractor = TextExtractor::new();
    extractor.merging_config = SpanMergingConfig::legacy();
    extractor.spans = runs
        .iter()
        .enumerate()
        .map(|(i, (text, x, width))| TextSpan {
            text: text.to_string(),
            bbox: Rect::new(*x, 700.0, *width, size),
            font_name: "F1".to_string(),
            font_size: size,
            sequence: i,
            ..TextSpan::default()
        })
        .collect();
    extractor.merge_adjacent_spans();
    extractor.spans.iter().map(|s| s.text.clone()).collect()
}

/// The geometries the removed split-box rule joined with a `.`: an amount
/// split into integer and cents boxes, a small amount, a gap just under
/// the rule's 1.3 em ceiling, and single digits 0.8 em apart. Each keeps
/// both numbers and gains no point, which no glyph draws.
#[test]
fn test_no_decimal_point_is_invented_between_digit_runs() {
    for (runs, size) in [
        (vec![("123456", 382.3, 39.6), ("72", 432.7, 13.2)], 12.0),
        (vec![("50", 400.0, 13.2), ("00", 423.2, 13.2)], 12.0),
        (vec![("7", 100.0, 6.6), ("5", 122.2, 6.6)], 12.0),
        (vec![("8", 100.0, 3.54), ("7", 109.18, 3.54)], 7.0),
    ] {
        let merged = merged_digit_runs(&runs, size);
        let joined = merged.join(" ");
        assert!(!joined.contains('.'), "no point is drawn: {merged:?}");
        let words: Vec<&str> = joined.split_whitespace().collect();
        let expected: Vec<&str> = runs.iter().map(|r| r.0).collect();
        assert_eq!(words, expected, "both runs survive, apart");
    }
}

/// A drawn decimal point is text like any other and stays.
#[test]
fn test_a_drawn_decimal_point_stays() {
    let merged = merged_digit_runs(&[("12", 100.0, 13.2), (".5", 113.2, 9.9)], 12.0);
    assert_eq!(merged.concat(), "12.5");
}

#[test]
fn test_cross_font_word_glue_single_letter_prefix() {
    // A single-letter span in one font, tight-kerned against a
    // multi-letter span in another font, is the drop-cap pattern.
    // These must merge into one word with the longer run's font
    // metadata — emitting per-letter emphasis runs corrupts proper
    // nouns.
    let mut extractor = TextExtractor::new();
    extractor.merging_config = SpanMergingConfig::default();

    extractor.spans = vec![
        TextSpan {
            text: "S".to_string(),
            bbox: Rect::new(72.0, 700.0, 10.0, 12.0),
            font_name: "Helvetica-Bold".to_string(),
            font_weight: FontWeight::Bold,
            font_size: 12.0,
            ..TextSpan::default()
        },
        TextSpan {
            text: "ales".to_string(),
            bbox: Rect::new(82.0, 700.0, 30.0, 12.0),
            font_name: "Helvetica".to_string(),
            font_weight: FontWeight::Normal,
            font_size: 12.0,
            ..TextSpan::default()
        },
    ];

    extractor.merge_adjacent_spans();

    assert_eq!(
        extractor.spans.len(),
        1,
        "cross_font_word_glue should merge 'S' + 'ales' into 'Sales'"
    );
    assert_eq!(extractor.spans[0].text, "Sales");
    // Dominant-font swap: the longer run (regular weight) should win.
    assert_eq!(extractor.spans[0].font_weight, FontWeight::Normal);
}

/// A drop cap three lines tall, its baseline on its third line and lines
/// of text beside it, is not glued to the word on that baseline: its word
/// opens the first line. A raised initial as large, nothing beside it,
/// and the same letter at the text's size still glue.
#[test]
fn test_a_drop_cap_spanning_lines_is_not_glued_to_its_baselines_word() {
    let run = |cap_size: f32| {
        let mut extractor = TextExtractor::new();
        extractor.merging_config = SpanMergingConfig::default();
        extractor.spans = vec![
            TextSpan {
                text: "A".to_string(),
                bbox: Rect::new(72.0, 676.0, 0.7 * cap_size, cap_size),
                font_name: "Times-Bold".to_string(),
                font_weight: FontWeight::Bold,
                font_size: cap_size,
                ..TextSpan::default()
            },
            TextSpan {
                text: "lamp".to_string(),
                bbox: Rect::new(72.0 + 0.7 * cap_size, 676.0, 22.0, 10.0),
                font_name: "Times-Roman".to_string(),
                font_weight: FontWeight::Normal,
                font_size: 10.0,
                ..TextSpan::default()
            },
        ];
        extractor.merge_adjacent_spans();
        extractor
            .spans
            .iter()
            .map(|s| s.text.clone())
            .collect::<Vec<_>>()
    };
    let texts = run(34.0);
    assert!(
        texts.iter().any(|t| t == "Alamp"),
        "a raised initial, nothing beside it: {texts:?}"
    );
    // A raised initial whose line goes on a little raised (a rise of
    // 2 pt) has no line beside it either.
    let mut extractor = TextExtractor::new();
    extractor.merging_config = SpanMergingConfig::default();
    extractor.spans = vec![
        TextSpan {
            text: "A".to_string(),
            bbox: Rect::new(72.0, 676.0, 23.8, 34.0),
            font_name: "Times-Bold".to_string(),
            font_weight: FontWeight::Bold,
            font_size: 34.0,
            ..TextSpan::default()
        },
        TextSpan {
            text: "lamp".to_string(),
            bbox: Rect::new(95.8, 676.0, 22.0, 10.0),
            font_name: "Times-Roman".to_string(),
            font_size: 10.0,
            ..TextSpan::default()
        },
        TextSpan {
            text: "and its rest".to_string(),
            bbox: Rect::new(121.0, 678.0, 60.0, 10.0),
            font_name: "Times-Roman".to_string(),
            font_size: 10.0,
            ..TextSpan::default()
        },
    ];
    extractor.merge_adjacent_spans();
    let raised: Vec<String> = extractor.spans.iter().map(|s| s.text.clone()).collect();
    assert!(raised.iter().any(|t| t.starts_with("Alamp")), "{raised:?}");
    // The same cap with two lines of text beside it above its baseline.
    let mut extractor = TextExtractor::new();
    extractor.merging_config = SpanMergingConfig::default();
    let line = |text: &str, y: f32| TextSpan {
        text: text.to_string(),
        bbox: Rect::new(97.0, y, 200.0, 10.0),
        font_name: "Times-Roman".to_string(),
        font_size: 10.0,
        ..TextSpan::default()
    };
    extractor.spans = vec![
        line("first line of the paragraph", 700.0),
        line("second line of the paragraph", 688.0),
        TextSpan {
            text: "A".to_string(),
            bbox: Rect::new(72.0, 676.0, 23.8, 34.0),
            font_name: "Times-Bold".to_string(),
            font_weight: FontWeight::Bold,
            font_size: 34.0,
            ..TextSpan::default()
        },
        TextSpan {
            text: "lamp".to_string(),
            bbox: Rect::new(95.8, 676.0, 22.0, 10.0),
            font_name: "Times-Roman".to_string(),
            ..TextSpan::default()
        },
    ];
    extractor.spans[3].font_size = 10.0;
    extractor.merge_adjacent_spans();
    let texts: Vec<String> = extractor.spans.iter().map(|s| s.text.clone()).collect();
    assert!(!texts.iter().any(|t| t == "Alamp"), "a three-line cap: {texts:?}");
    let texts = run(10.0);
    assert!(texts.iter().any(|t| t == "Alamp"), "an initial at the text's size: {texts:?}");
}

/// A run that takes back the character spacing after each glyph with a
/// `TJ` adjustment ends at its last glyph: the spacing after it is no
/// part of what it draws. A run whose spacing stands keeps its advance.
#[test]
fn test_a_run_taking_back_its_spacing_ends_at_its_last_glyph() {
    let extractor = TextExtractor::new();
    let font = Arc::new(super::tests::create_test_font());
    let tc = 3.36f32;
    // Each glyph 0.556 wide plus `tc`; `back` after a glyph is the folded
    // adjustment that moves the pen back.
    let make = |back: &[f32]| {
        let mut b = TjBuffer::new(extractor.state_stack.current(), None, Some(font.clone()));
        for (i, c) in "4,532".chars().enumerate() {
            b.unicode.push(c);
            b.char_widths.push(0.556 + tc);
            b.char_extras.push(tc);
            if let Some(&adv) = back.get(i) {
                *b.char_widths.last_mut().unwrap() += adv;
                *b.char_extras.last_mut().unwrap() += adv;
                b.folded_offsets.push((i, adv));
            }
        }
        b.accumulated_width = b.char_widths.iter().sum();
        b
    };
    let mut taken = make(&[-3.375, -3.348, -3.375, -3.375]);
    let before = taken.accumulated_width;
    taken.trim_taken_back_trailing_spacing();
    assert!((before - taken.accumulated_width - tc).abs() < 1e-4);
    assert!((taken.char_widths[4] - 0.556).abs() < 1e-4);
    assert_eq!(taken.char_extras[4], 0.0);
    assert!((taken.accumulated_width - taken.char_widths.iter().sum::<f32>()).abs() < 1e-4);
    // Spacing that stands: tracking keeps its advance.
    let mut spread = make(&[]);
    let width = spread.accumulated_width;
    spread.trim_taken_back_trailing_spacing();
    assert_eq!(spread.accumulated_width, width);
    // One glyph's spacing left standing: the run is spread there.
    let mut partly = make(&[-3.375, 0.0, -3.375, -3.375]);
    let width = partly.accumulated_width;
    partly.trim_taken_back_trailing_spacing();
    assert_eq!(partly.accumulated_width, width);
    // An adjustment after the last glyph already moved the pen back.
    let mut closed = make(&[-3.375, -3.348, -3.375, -3.375, -3.375]);
    let width = closed.accumulated_width;
    closed.trim_taken_back_trailing_spacing();
    assert_eq!(closed.accumulated_width, width);
}

/// A run whose character spacing leaves a gap of at least one space
/// glyph after a glyph, while other pairs are kept tight, is cut at the
/// gaps; each piece ends at its last glyph and the next starts where the
/// pen lands. Uniform spacing (tracking), however wide, and spacing
/// cancelled by a folded `TJ` offset, cut nothing.
#[test]
fn test_split_at_wide_gaps() {
    let mut extractor = TextExtractor::new();
    {
        let st = extractor.state_stack.current_mut();
        st.font_size = 10.0;
        st.horizontal_scaling = 100.0;
        st.char_space = 5.0; // Times space is 2.5 in text space at 10 pt
    }
    let font = Arc::new(super::tests::create_test_font());
    // Each glyph 6.0 wide plus Tc; a pair listed in `tight` (ascending) has the
    // spacing after its first glyph cancelled by a folded offset.
    let make = |text: &str, tight: &[usize], extractor: &TextExtractor| {
        let tc = extractor.state_stack.current().char_space;
        let mut b = TjBuffer::new(extractor.state_stack.current(), None, Some(font.clone()));
        for (i, c) in text.chars().enumerate() {
            b.unicode.push(c);
            b.char_widths.push(6.0 + tc);
            b.char_extras.push(tc);
            if tight.binary_search(&i).is_ok() {
                *b.char_widths.last_mut().unwrap() -= tc;
                *b.char_extras.last_mut().unwrap() -= tc;
                b.folded_offsets.push((i, -tc));
            }
        }
        b.accumulated_width = b.char_widths.iter().sum();
        b
    };

    // `2.3V`-shaped: `AB` tight, wide gap before `C`.
    let parts = make("ABC", &[0], &extractor)
        .split_at_wide_gaps()
        .expect("a cut");
    assert_eq!(parts.len(), 2);
    assert_eq!((parts[0].unicode.as_str(), parts[1].unicode.as_str()), ("AB", "C"));
    assert!((parts[0].accumulated_width - 12.0).abs() < 1e-4, "ends at its glyph");
    let start = parts[0].user_pos_x + 17.0 * parts[0].user_h_scale;
    assert!((parts[1].user_pos_x - start).abs() < 1e-3, "starts where the pen lands");
    assert_eq!(parts[0].folded_offsets, vec![(0, -5.0)]);

    // A move before a piece's first glyph places the piece; one inside it
    // is part of its advance, and counts from the piece's own first glyph.
    let mut moved = make("ABCD", &[0, 2], &extractor);
    moved.moves = vec![(1, 1.0), (2, 3.0), (3, 0.5)];
    let parts = moved.split_at_wide_gaps().expect("a cut");
    assert_eq!(parts.len(), 2);
    assert_eq!((&parts[0].moves, &parts[1].moves), (&vec![(1, 1.0)], &vec![(1, 0.5)]));
    assert!((parts[0].accumulated_width - 13.0).abs() < 1e-4);
    assert!(
        (parts[1].accumulated_width - 17.5).abs() < 1e-4,
        "the last glyph keeps its spacing"
    );
    let start = parts[0].user_pos_x + 21.0 * parts[0].user_h_scale;
    assert!((parts[1].user_pos_x - start).abs() < 1e-3, "17 of advance, 1 and 3 moved");
    // Each piece starts where the ones before it end.
    let parts = make("ABCDE", &[0, 2], &extractor)
        .split_at_wide_gaps()
        .expect("two cuts");
    let starts: Vec<f32> = parts
        .iter()
        .map(|p| (p.user_pos_x - parts[0].user_pos_x) / parts[0].user_h_scale)
        .collect();
    assert_eq!(starts.len(), 3, "{starts:?}");
    assert!((starts[2] - 34.0).abs() < 1e-3, "{starts:?}");

    // A `TJ` offset widening a pair is judged where the offset is read;
    // folded in, it cannot make a gap when the spacing is zero.
    extractor.state_stack.current_mut().char_space = 0.0;
    let mut kerned = make("AVA", &[], &extractor);
    kerned.char_widths[0] += 3.0;
    kerned.char_extras[0] += 3.0;
    kerned.folded_offsets.push((0, 3.0));
    assert!(kerned.split_at_wide_gaps().is_none());
    extractor.state_stack.current_mut().char_space = 5.0;

    // Uniform spacing after every glyph is tracking.
    assert!(make("ABCD", &[], &extractor).split_at_wide_gaps().is_none());
    // Every gap cancelled: one word.
    assert!(make("ABC", &[0, 1], &extractor)
        .split_at_wide_gaps()
        .is_none());
    // A gap a rounding hair short of the space's advance (2.4 against
    // 2.5) is still a space; one well short of it (2.2) is not.
    extractor.state_stack.current_mut().char_space = 2.4;
    let parts = make("ABC", &[0], &extractor)
        .split_at_wide_gaps()
        .expect("a gap within rounding of a space is cut");
    assert_eq!((parts[0].unicode.as_str(), parts[1].unicode.as_str()), ("AB", "C"));
    extractor.state_stack.current_mut().char_space = 2.2;
    assert!(make("ABC", &[0], &extractor).split_at_wide_gaps().is_none());
    // Uniform tracking within rounding of a space (2.43 against 2.5) is
    // still tracking: no pair is tight, nothing is cut.
    extractor.state_stack.current_mut().char_space = 2.43;
    assert!(make("ABCD", &[], &extractor).split_at_wide_gaps().is_none());
    extractor.state_stack.current_mut().char_space = 5.0;

    extractor.state_stack.current_mut().char_space = 0.3; // tracking
    assert!(make("ABC", &[0], &extractor).split_at_wide_gaps().is_none());

    // Cutting a long run at every other glyph stays linear: each piece
    // holds its own glyphs, not a copy of the whole run.
    extractor.state_stack.current_mut().char_space = 5.0;
    let long: String = "AB".repeat(10_000);
    let tight: Vec<usize> = (0..20_000).step_by(2).collect();
    let start = crate::test_clock::thread_cpu();
    let parts = make(&long, &tight, &extractor)
        .split_at_wide_gaps()
        .expect("cuts");
    assert_eq!(parts.len(), 10_000);
    assert!(parts
        .iter()
        .all(|p| p.unicode == "AB" && p.char_widths.len() == 2));
    assert!(
        crate::test_clock::thread_cpu().saturating_sub(start) < std::time::Duration::from_secs(10),
        "{:?}",
        crate::test_clock::thread_cpu().saturating_sub(start)
    );
}

/// A gap of a run is a cut candidate only where the spacing in it — `Tc`,
/// `Tw`, a `Tm` skip — reaches the word bar, and it is cut only where a
/// glyph centre of another run stands in it; a piece ends at its glyph's
/// ink, and the whitespace of the gap goes.
#[test]
fn test_a_spread_run_is_cut_only_where_another_runs_glyph_stands_in_its_gap() {
    // `()` spread by 7 pt of spacing, a word bar of 3.5 pt.
    let blank = [false, false];
    let extras = [7.0, 7.0];
    let gaps = spread_gaps(&blank, &extras, 3.5);
    assert_eq!(
        gaps,
        vec![
            SpreadGap {
                end: 0,
                next: Some(1)
            },
            SpreadGap { end: 1, next: None }
        ]
    );
    let starts = [104.0, 115.7];
    let widths = [11.7, 11.7];
    let between = |at: f32| move |lo: f32, hi: f32| lo < at && at < hi;
    // A glyph centre at 112.2 stands in the first gap (108.7..115.7).
    let cuts = spread_cuts(&gaps, &starts, &widths, &extras, 127.4, between(112.2));
    assert_eq!(
        cuts,
        vec![SpreadGap {
            end: 0,
            next: Some(1)
        }]
    );
    // A centre over a glyph's own ink is in no gap.
    assert!(spread_cuts(&gaps, &starts, &widths, &extras, 127.4, between(106.0)).is_empty());
    // Spacing under the bar makes no candidate, whatever stands there.
    assert!(spread_gaps(&blank, &[2.0, 2.0], 3.5).is_empty());
    // A real space with no spacing in it is no candidate; the space for a
    // `Tm` skip is all spacing.
    assert!(spread_gaps(&[false, true, false], &[0.0, 0.0, 0.0], 3.5).is_empty());
    assert_eq!(
        spread_gaps(&[false, true, false], &[0.0, 7.0, 0.0], 3.5),
        vec![SpreadGap {
            end: 0,
            next: Some(2)
        }]
    );
    // A space glyph the run draws closes its gap: a word space, read
    // already. A space standing for a skip is all spacing and does not.
    assert!(run_spread_gaps("a c", &[5.0, 32.8, 5.0], &[0.0, 30.0, 0.0], 3.5).is_empty());
    assert!(!run_has_spread_gap("a c", &[5.0, 32.8, 5.0], &[0.0, 30.0, 0.0], 3.5));
    assert_eq!(
        run_spread_gaps("a c", &[5.0, 30.0, 5.0], &[0.0, 30.0, 0.0], 3.5),
        vec![SpreadGap {
            end: 0,
            next: Some(2)
        }]
    );
    assert!(run_has_spread_gap("a c", &[5.0, 30.0, 5.0], &[0.0, 30.0, 0.0], 3.5));

    let span = TextSpan {
        text: "( )".to_string(),
        bbox: Rect::new(104.0, 700.0, 16.362, 14.0),
        char_widths: vec![4.662, 7.038, 4.662],
        sequence: 3,
        ..TextSpan::default()
    };
    let extras = [0.0, 7.038, 0.0];
    let pieces = cut_span_at(
        &span,
        &extras,
        &[SpreadGap {
            end: 0,
            next: Some(2),
        }],
        true,
    );
    let texts: Vec<&str> = pieces.iter().map(|p| p.text.as_str()).collect();
    assert_eq!(texts, vec!["(", ")"]);
    assert!((pieces[0].bbox.width - 4.662).abs() < 1e-3);
    assert!((pieces[1].bbox.x - 115.7).abs() < 1e-3);
    assert!((pieces[1].bbox.width - 4.662).abs() < 1e-3);
    assert!(pieces.iter().all(|p| p.sequence == 3));
    assert!(pieces
        .iter()
        .all(|p| p.char_widths.len() == p.text.chars().count()));
    // A cut after the last glyph trims the trailing spacing only.
    let trailing = TextSpan {
        text: "b".to_string(),
        bbox: Rect::new(148.7, 700.0, 40.0, 14.0),
        char_widths: vec![40.0],
        ..TextSpan::default()
    };
    let trimmed = cut_span_at(&trailing, &[33.0], &[SpreadGap { end: 0, next: None }], false);
    assert_eq!(trimmed.len(), 1);
    assert!((trimmed[0].bbox.width - 7.0).abs() < 1e-3);
    // The last piece of a run cut inside ends at its ink when the
    // caller finds its trailing spacing over another run's box, and
    // keeps the spacing otherwise.
    let spread = TextSpan {
        text: "()".to_string(),
        bbox: Rect::new(104.0, 700.0, 23.4, 14.0),
        char_widths: vec![11.7, 11.7],
        ..TextSpan::default()
    };
    let gap = [SpreadGap {
        end: 0,
        next: Some(1),
    }];
    let pieces = cut_span_at(&spread, &[7.038, 7.038], &gap, true);
    let texts: Vec<&str> = pieces.iter().map(|p| p.text.as_str()).collect();
    assert_eq!(texts, vec!["(", ")"]);
    assert!((pieces[1].bbox.x - 115.7).abs() < 1e-3);
    assert!((pieces[1].bbox.width - 4.662).abs() < 1e-3, "{:?}", pieces[1].bbox);
    assert!((pieces[1].char_widths[0] - 4.662).abs() < 1e-3);
    let pieces = cut_span_at(&spread, &[7.038, 7.038], &gap, false);
    assert!((pieces[1].bbox.width - 11.7).abs() < 1e-3, "{:?}", pieces[1].bbox);
}

/// The work a gap query does is bounded by the glyph centres on the
/// page, however far the band it asks about reaches: a run whose box
/// spans an extreme height looks at the filled rows, not every row
/// between its ends.
#[test]
fn test_a_gap_query_over_a_tall_band_looks_only_at_filled_rows() {
    let centres: Vec<GlyphPoint> = (0..8)
        .map(|k| GlyphPoint::centre(100.0 + k as f32, 700.0 - 40.0 * k as f32, k))
        .collect();
    let index = GlyphPoints::new(centres);
    let budget = WorkBudget::new(u64::MAX);
    let bound = 4 * 8 + 4;
    for reach in [1.0e9f32, 1.0e30, f32::MAX, f32::INFINITY] {
        spread_cut_probe::take_steps();
        let found = index.run_between(200.0, 300.0, -reach, reach, &[99], &budget);
        assert_eq!(found, Some(None));
        let steps = spread_cut_probe::take_steps();
        assert!(steps <= bound, "{steps} steps for a band of ±{reach}");
        let found = index.run_between(99.0, 102.0, -reach, reach, &[99], &budget);
        assert_eq!(found, Some(Some(1)));
        let steps = spread_cut_probe::take_steps();
        assert!(steps <= bound, "{steps} steps for a band of ±{reach}");
    }
    spread_cut_probe::take_steps();
    let nan = f32::NAN;
    assert_eq!(index.run_between(nan, 300.0, 0.0, 800.0, &[99], &budget), Some(None));
    assert_eq!(index.run_between(99.0, 300.0, nan, nan, &[99], &budget), Some(None));
    assert!(spread_cut_probe::take_steps() <= bound);
    // A spent budget stops the query rather than answering it.
    let none = WorkBudget::new(0);
    assert_eq!(index.run_between(99.0, 102.0, 0.0, 800.0, &[99], &none), None);
}

/// The work of the whole pass over a page stays in proportion to the
/// glyph centres it files, however many tall spread runs ask about bands
/// holding many rows of glyphs none of which stands in their gaps.
#[test]
fn test_the_spread_cut_does_work_in_proportion_to_the_glyphs_of_the_page() {
    let n = 5000usize;
    let mut extractor = TextExtractor::new();
    for k in 0..n {
        extractor.spans.push(TextSpan {
            text: "ab".to_string(),
            bbox: Rect::new(100.0, -5.0e5, 40.0, 1.0e6),
            char_widths: vec![20.0, 20.0],
            font_size: 10.0,
            sequence: k,
            ..TextSpan::default()
        });
        extractor.spacing_records.push(SpacingRecord {
            sequence: k,
            extras: vec![15.0, 0.0],
            bar: 3.0,
            candidate: true,
        });
    }
    for k in 0..n {
        // Over the second glyph's ink, in a row of its own: in no gap.
        extractor.spans.push(TextSpan {
            text: "x".to_string(),
            bbox: Rect::new(125.0, 40.0 * k as f32, 5.0, 10.0),
            char_widths: vec![5.0],
            font_size: 10.0,
            sequence: n + k,
            ..TextSpan::default()
        });
    }
    let centres = 3 * n as u64;
    spread_cut_probe::take_steps();
    extractor.cut_spread_runs_at_other_glyphs(&mut Vec::new());
    let steps = spread_cut_probe::take_steps();
    assert!(steps <= 16 * centres + 64, "{steps} steps for {centres} glyph centres");
    assert_eq!(extractor.spans.len(), 2 * n, "nothing stands in a gap: nothing is cut");
}

/// A page set a word at a time, each word placed by its own `Tm`, has a
/// skip between words wide enough to be judged, but no run overlaps
/// another: the pass files no glyph centres there.
#[test]
fn test_a_page_set_word_by_word_files_no_glyph_centres() {
    spread_cut_probe::take_indexed();
    let texts = read_spread_page(
        b"BT /F1 10 Tf 1 0 0 1 72 700 Tm (Hello) Tj 1 0 0 1 100 700 Tm (world) Tj \
              1 0 0 1 72 680 Tm (next) Tj 1 0 0 1 100 680 Tm (line) Tj ET",
    );
    assert_eq!(texts.join(" "), "Hello world next line", "{texts:?}");
    assert_eq!(spread_cut_probe::take_indexed(), 0);
    // A spread run with a glyph drawn in its gap still files them.
    read_spread_page(
        b"BT /F1 10 Tf 20 Tc 1 0 0 1 72 700 Tm (AB) Tj \
              /F2 10 Tf 0 Tc 1 0 0 1 85 700 Tm (x) Tj ET",
    );
    assert_eq!(spread_cut_probe::take_indexed(), 1);
}

/// Runs overlapping each other away from every spread run, a word
/// overprinted a point apart, can stand in no spread run's gap: the pass
/// files the glyphs of the runs over a spread run only, and a spread run's
/// own glyphs only when it lies over another spread run.
#[test]
fn test_runs_overlapping_away_from_a_spread_run_file_no_glyph_centres() {
    spread_cut_probe::take_filed();
    let texts = read_spread_page(
        b"BT /F1 10 Tf 20 Tc 1 0 0 1 72 700 Tm (AB) Tj \
              /F2 10 Tf 0 Tc 1 0 0 1 85 700 Tm (x) Tj \
              /F1 10 Tf 0 Tc 1 0 0 1 72 500 Tm (Shadow) Tj \
              /F2 10 Tf 1 0 0 1 73 500 Tm (Shadow) Tj ET",
    );
    assert!(texts.iter().all(|t| !(t.contains('A') && t.contains('B'))), "{texts:?}");
    // The `x` in the gap; not `A` or `B`, and neither copy of the word.
    assert_eq!(spread_cut_probe::take_filed(), 1, "{texts:?}");
}

fn read_spread_page(stream: &[u8]) -> Vec<String> {
    let mut extractor = TextExtractor::new();
    let mut font = super::tests::create_test_font();
    font.base_font = "Helvetica".to_string();
    extractor.add_font("F1".to_string(), font.clone());
    font.base_font = "Helvetica-Oblique".to_string();
    extractor.add_font("F2".to_string(), font);
    let spans = extractor.extract_text_spans(stream).unwrap();
    spans.iter().map(|s| s.text.clone()).collect()
}

/// A run spread by `Tc` is cut where another run's glyph is drawn in its
/// gap, and only there: with nothing between them its glyphs stay one
/// run, as uniform tracking does.
#[test]
fn test_a_spread_run_reads_around_a_glyph_drawn_in_its_gap() {
    let texts = read_spread_page(
        b"BT /F1 10 Tf 20 Tc 1 0 0 1 72 700 Tm (AB) Tj \
              /F2 10 Tf 0 Tc 1 0 0 1 85 700 Tm (x) Tj ET",
    );
    assert!(texts.iter().all(|t| !(t.contains('A') && t.contains('B'))), "{texts:?}");
    let read: String = texts
        .concat()
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    assert_eq!(read, "AxB", "{texts:?}");
    assert_eq!(
        read_spread_page(b"BT /F1 10 Tf 20 Tc 1 0 0 1 72 700 Tm (AB) Tj ET"),
        vec!["AB".to_string()]
    );
}

/// The pass that cuts spread runs does no work on a page none of whose
/// runs has spacing as wide as a word bar, and runs on one that has.
#[test]
fn test_a_page_without_spread_runs_does_no_spread_cut_work() {
    spread_cut_probe::take();
    read_spread_page(b"BT /F1 10 Tf 0.2 Tc 1 0 0 1 72 700 Tm (Hello world) Tj ET");
    assert_eq!(spread_cut_probe::take(), 0);
    read_spread_page(b"BT /F1 10 Tf 20 Tc 1 0 0 1 72 700 Tm (AB) Tj ET");
    assert_eq!(spread_cut_probe::take(), 1);
}

/// Character spacing set while a run is open spaces only the glyphs shown
/// after it: the run's gaps are judged by the spacing each glyph was
/// shown with, not by the spacing in force when the run began.
#[test]
fn test_a_character_spacing_set_inside_a_run_spaces_only_the_glyphs_after_it() {
    // `ab` tight, then `cd` with 5 pt of spacing: the gap after `c` is
    // nearly two spaces wide, the one after `b` none.
    let texts = read_spread_page(b"BT /F1 10 Tf 0 Tc 72 700 Td (ab) Tj 5 Tc (cd) Tj ET");
    assert_eq!(texts.join(" "), "abc d", "{texts:?}");
    // Spacing in force from the start, every pair alike: tracking.
    let texts = read_spread_page(b"BT /F1 10 Tf 5 Tc 72 700 Td (abcd) Tj ET");
    assert_eq!(texts.join(" "), "abcd", "{texts:?}");
}

/// The advance-fold folds a sub-threshold TJ offset into the run's stored
/// advance using the exact ISO 32000-1 §9.4.4 displacement
/// (`-Tj/1000 * Tfs * Th`), keeping `char_widths.last` and
/// `accumulated_width` in lockstep so the reconstructed geometry equals the
/// text-matrix position. An empty buffer is a no-op (the next glyph
/// re-anchors to the matrix).
#[test]
fn test_fold_offset_into_buffer_matches_spec_displacement() {
    let mut extractor = TextExtractor::new();
    {
        let st = extractor.state_stack.current_mut();
        st.font_size = 10.0;
        st.horizontal_scaling = 100.0; // Th = 1.0
    }
    let mut buffer = TjBuffer::new(extractor.state_stack.current(), None, None);
    buffer.char_widths.push(5.0);
    buffer.accumulated_width = 5.0;

    // -120 TJ units => -(-120)/1000 * 10 * (100/100) = 1.2 (text space).
    extractor.fold_offset_into_buffer(&mut buffer, -120.0);
    let expected = 1.2_f32;
    assert!((buffer.char_widths.last().unwrap() - (5.0 + expected)).abs() < 1e-4);
    assert!((buffer.accumulated_width - (5.0 + expected)).abs() < 1e-4);
    // Invariant: sum(char_widths) == accumulated_width by construction.
    let sum: f32 = buffer.char_widths.iter().sum();
    assert!((sum - buffer.accumulated_width).abs() < 1e-4);

    // Empty buffer: nothing to fold into, must not panic or fabricate width.
    let mut empty = TjBuffer::new(extractor.state_stack.current(), None, None);
    extractor.fold_offset_into_buffer(&mut empty, -120.0);
    assert!(empty.char_widths.is_empty());
    assert_eq!(empty.accumulated_width, 0.0);
}

/// The cross-font glue ceiling (0.12em) must NOT glue a real word followed
/// by a single-letter variable set in a different font run across a
/// word-space gap (roman `solution` -> math-italic `U`, gap ~0.24em). This
/// is the mirror of the drop-cap case above (gap ~0): a word space is a
/// genuine boundary poppler/PDFium keep, so the two spans stay separate.
#[test]
fn test_cross_font_word_variable_not_glued() {
    let mut extractor = TextExtractor::new();
    extractor.merging_config = SpanMergingConfig::default();
    // fs 10; "solution" ends at x=112, "U" starts at x=114.4 => gap 2.4pt = 0.24em.
    extractor.spans = vec![
        TextSpan {
            text: "solution".to_string(),
            bbox: Rect::new(72.0, 700.0, 40.0, 10.0),
            font_name: "NimbusRomNo9L-Regu".to_string(),
            font_size: 10.0,
            ..TextSpan::default()
        },
        TextSpan {
            text: "U".to_string(),
            bbox: Rect::new(114.4, 700.0, 7.0, 10.0),
            font_name: "NimbusRomNo9L-Ital".to_string(),
            font_size: 10.0,
            ..TextSpan::default()
        },
    ];
    extractor.merge_adjacent_spans();
    assert_eq!(
        extractor.spans.len(),
        2,
        "a 0.24em word-space gap across a font change must NOT glue (drop-cap glue is for ~0 gaps)"
    );
}

/// A line draws white space when any run on its baseline holds a drawn
/// space; a space made for a `TJ` offset is none. Lines are told apart by
/// baseline.
#[test]
fn test_a_line_draws_white_space_when_any_run_on_it_holds_one() {
    let run = |text: &str, y: f32, offset_semantic: bool| TextSpan {
        text: text.to_string(),
        bbox: Rect::new(72.0, y, 10.0, 10.0),
        font_size: 10.0,
        offset_semantic,
        ..TextSpan::default()
    };
    let spans = vec![
        run("ab", 700.0, false),
        run("c", 700.2, false),
        run("de", 680.0, false),
        run(" ", 680.0, true),
        run("f", 680.0, false),
        run("gh ", 660.0, false),
    ];
    assert_eq!(
        TextExtractor::lines_drawing_white_space(&spans),
        vec![false, false, false, false, false, true]
    );
}

/// The narrow-gap rescue reads a gap the kerning guard suppressed as a
/// word space on one baseline with no ink in the gap; on a line that
/// draws a space glyph, only a gap of half the font's space or more.
#[test]
fn test_the_narrow_gap_rescue_takes_a_narrow_gap_on_a_spaced_line_for_tracking() {
    let applies = |source, draws, narrow, reversed, baseline, ink: bool| {
        TextExtractor::narrow_gap_rescue_applies(source, draws, narrow, reversed, baseline, || ink)
    };
    let kern = SpaceSource::IntraWordKerning;
    assert!(applies(kern, false, false, false, true, false));
    assert!(applies(kern, false, true, false, true, false));
    // A line that draws a space glyph reads a gap of half a space or more,
    // and takes a narrower one for tracking.
    assert!(applies(kern, true, false, false, true, false));
    assert!(!applies(kern, true, true, false, true, false));
    assert!(!applies(kern, false, false, true, true, false));
    assert!(!applies(kern, false, false, false, false, false));
    assert!(!applies(kern, false, false, false, true, true));
    assert!(!applies(SpaceSource::NoSpace, false, false, false, true, false));
    // The ink test is not asked where the line already rules it out.
    assert!(!TextExtractor::narrow_gap_rescue_applies(kern, true, true, false, true, || {
        panic!("asked for the ink in the gap of tracking")
    }));
}
