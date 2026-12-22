use super::*;

/// A table mode is named exactly: `off`, `ruled-only` or `full`. Any
/// other spelling is an error, as the bindings document.
#[test]
fn test_a_table_mode_is_named_exactly() {
    assert_eq!("off".parse::<TableMode>().unwrap(), TableMode::Off);
    assert_eq!("ruled-only".parse::<TableMode>().unwrap(), TableMode::RuledOnly);
    assert_eq!("full".parse::<TableMode>().unwrap(), TableMode::Full);
    for other in ["Full", " full", "ruled_only", "RULED-ONLY", ""] {
        assert!(other.parse::<TableMode>().is_err(), "{other:?} is no table mode");
    }
}

#[test]
fn test_conversion_options_default() {
    let opts = ConversionOptions::default();
    assert!(!opts.preserve_layout);
    assert!(opts.detect_headings);
    assert!(opts.extract_tables);
    assert!(!opts.include_images);
    assert_eq!(opts.image_output_dir, None);
    assert!(opts.embed_images);
    assert_eq!(
        opts.reading_order_mode,
        ReadingOrderMode::StructureTreeFirst { mcid_order: vec![] }
    );
}

#[test]
fn test_conversion_options_embed_images() {
    // Default: embed_images = true
    let opts = ConversionOptions::default();
    assert!(opts.embed_images);

    // Custom: embed_images = false
    let opts = ConversionOptions {
        embed_images: false,
        image_output_dir: Some("images/".to_string()),
        ..Default::default()
    };
    assert!(!opts.embed_images);
    assert_eq!(opts.image_output_dir, Some("images/".to_string()));
}

#[test]
fn test_conversion_options_custom() {
    let opts = ConversionOptions {
        preserve_layout: true,
        detect_headings: false,
        extract_tables: false,
        include_images: false,
        image_output_dir: Some("output/".to_string()),
        reading_order_mode: ReadingOrderMode::ColumnAware,
        bold_marker_behavior: BoldMarkerBehavior::Aggressive,
        table_detection_config: None,
        ..Default::default()
    };

    assert!(opts.preserve_layout);
    assert!(!opts.detect_headings);
    assert!(!opts.include_images);
    assert_eq!(opts.image_output_dir, Some("output/".to_string()));
    assert_eq!(opts.reading_order_mode, ReadingOrderMode::ColumnAware);
    assert_eq!(opts.bold_marker_behavior, BoldMarkerBehavior::Aggressive);
    assert!(opts.table_detection_config.is_none());
}

#[test]
fn test_reading_order_mode_equality() {
    assert_eq!(
        ReadingOrderMode::TopToBottomLeftToRight,
        ReadingOrderMode::TopToBottomLeftToRight
    );
    assert_ne!(ReadingOrderMode::TopToBottomLeftToRight, ReadingOrderMode::ColumnAware);
}

#[test]
fn test_conversion_options_clone() {
    let opts1 = ConversionOptions::default();
    let opts2 = opts1.clone();
    assert_eq!(opts1, opts2);
}

#[test]
fn test_conversion_options_debug() {
    let opts = ConversionOptions::default();
    let debug_str = format!("{:?}", opts);
    assert!(debug_str.contains("ConversionOptions"));
}

#[test]
fn test_bold_marker_behavior_default() {
    assert_eq!(BoldMarkerBehavior::default(), BoldMarkerBehavior::Conservative);
}

#[test]
fn test_bold_marker_behavior_equality() {
    assert_eq!(BoldMarkerBehavior::Conservative, BoldMarkerBehavior::Conservative);
    assert_eq!(BoldMarkerBehavior::Aggressive, BoldMarkerBehavior::Aggressive);
    assert_ne!(BoldMarkerBehavior::Conservative, BoldMarkerBehavior::Aggressive);
}

#[test]
fn test_bold_marker_behavior_copy_clone() {
    let behavior = BoldMarkerBehavior::Aggressive;
    let copied = behavior;
    assert_eq!(behavior, copied);
}

#[test]
fn test_with_default_table_detection() {
    let opts = ConversionOptions::default().with_default_table_detection();
    assert!(opts.extract_tables);
    assert!(opts.table_detection_config.is_none());
}

#[test]
fn test_with_table_detection() {
    let config = crate::structure::TableDetectionConfig::strict();
    let opts = ConversionOptions::default().with_table_detection(config);
    assert!(opts.extract_tables);
    assert!(opts.table_detection_config.is_some());
    let cfg = opts.table_detection_config.unwrap();
    assert_eq!(cfg.min_table_columns, 3);
    assert_eq!(cfg.column_tolerance, 2.0);
}

#[test]
fn test_conversion_options_default_table_config() {
    let opts = ConversionOptions::default();
    // In v0.3.16, table extraction is enabled by default
    assert!(opts.extract_tables);
    // But detection config remains None (uses internal defaults) unless customized
    assert!(opts.table_detection_config.is_none());
}

#[test]
fn test_include_images_default_false() {
    // Default should NOT include images to avoid output bloat from base64 embedding.
    // Users must explicitly opt in with include_images: true.
    let opts = ConversionOptions::default();
    assert!(
        !opts.include_images,
        "include_images should default to false to prevent bloated output"
    );
}

#[cfg(feature = "office")]
#[test]
fn test_include_images_opt_in() {
    // When explicitly enabled, include_images should be true.
    let opts = ConversionOptions {
        include_images: true,
        ..Default::default()
    };
    assert!(opts.include_images);
    // embed_images should still default to true (base64 when images are included)
    assert!(opts.embed_images);
}

fn span(text: &str, x: f32, y: f32, w: f32, size: f32) -> crate::layout::text_block::TextSpan {
    crate::layout::text_block::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, y, w, size),
        font_size: size,
        ..Default::default()
    }
}

#[cfg(feature = "office")]
fn merged(mut spans: Vec<crate::layout::text_block::TextSpan>) -> Vec<String> {
    merge_hyphenated_spans(&mut spans);
    spans.into_iter().map(|s| s.text).collect()
}

#[cfg(feature = "office")]
#[test]
fn test_a_word_wrapped_over_two_lines_is_one_span_with_the_union_box() {
    let mut spans = vec![
        span("a word captur-", 72.0, 700.0, 100.0, 10.0),
        span("ing the idea", 72.0, 688.0, 60.0, 10.0),
    ];
    merge_hyphenated_spans(&mut spans);
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].text, "a word capturing the idea");
    let b = spans[0].bbox;
    assert_eq!((b.x, b.y, b.width, b.height), (72.0, 688.0, 100.0, 22.0));
}

#[cfg(feature = "office")]
#[test]
fn test_a_word_wrapped_over_three_lines_is_one_span() {
    let spans = vec![
        span("inter-", 72.0, 700.0, 30.0, 10.0),
        span("nation-", 72.0, 688.0, 36.0, 10.0),
        span("alise", 72.0, 676.0, 28.0, 10.0),
    ];
    assert_eq!(merged(spans), vec!["internationalise".to_string()]);
}

#[cfg(feature = "office")]
#[test]
fn test_two_spans_on_one_line_are_not_a_wrapped_word() {
    // Two cells side by side: the second does not wrap from the first.
    let spans = vec![
        span("x-", 72.0, 700.0, 10.0, 10.0),
        span("y", 90.0, 700.0, 6.0, 10.0),
    ];
    assert_eq!(merged(spans), vec!["x-".to_string(), "y".to_string()]);
}

#[cfg(feature = "office")]
#[test]
fn test_a_hyphen_that_is_content_is_kept() {
    // After a digit or a hyphen, and a lone hyphen: nothing was hyphenated.
    for first in ["1-", "--", "-"] {
        let spans = vec![
            span(first, 72.0, 700.0, 20.0, 10.0),
            span("ing", 72.0, 688.0, 20.0, 10.0),
        ];
        assert_eq!(merged(spans).len(), 2, "{first:?} is not a word division");
    }
}

#[cfg(feature = "office")]
#[test]
fn test_a_capital_after_the_hyphen_keeps_the_break() {
    let spans = vec![
        span("Jean-", 72.0, 700.0, 30.0, 10.0),
        span("Pierre", 72.0, 688.0, 30.0, 10.0),
    ];
    assert_eq!(merged(spans), vec!["Jean-".to_string(), "Pierre".to_string()]);
}

#[cfg(feature = "office")]
#[test]
fn test_a_different_size_keeps_the_break() {
    let spans = vec![
        span("Heading-", 72.0, 700.0, 60.0, 24.0),
        span("body text follows", 72.0, 680.0, 90.0, 10.0),
    ];
    assert_eq!(merged(spans).len(), 2);
}

#[cfg(feature = "office")]
#[test]
fn test_a_prefix_in_another_script_keeps_its_hyphen() {
    let spans = vec![
        span("\u{3b1}-", 72.0, 700.0, 12.0, 10.0),
        span("synuclein", 72.0, 688.0, 40.0, 10.0),
    ];
    assert_eq!(merged(spans).len(), 2);
}

#[cfg(feature = "office")]
#[test]
fn test_one_or_no_span_is_returned_unchanged() {
    assert_eq!(merged(vec![]).len(), 0);
    assert_eq!(merged(vec![span("only-", 0.0, 0.0, 10.0, 10.0)]), vec!["only-".to_string()]);
}
