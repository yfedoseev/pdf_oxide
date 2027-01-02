use super::*;
use crate::geometry::Rect;
use crate::layout::Color;

fn make_span(text: &str, bold: bool) -> TextSpan {
    TextSpan {
        provenance: None,
        snap_shift: 0.0,
        drawn_parts: Vec::new(),
        past_pen: Vec::new(),
        text_rise: 0.0,
        artifact_type: None,
        text: text.to_string(),
        bbox: Rect::new(0.0, 0.0, 10.0, 10.0),
        font_name: "Helvetica".to_string(),
        font_size: 12.0,
        font_weight: if bold {
            FontWeight::Bold
        } else {
            FontWeight::Normal
        },
        is_italic: false,
        is_monospace: false,
        color: Color::black(),
        mcid: Some(0),
        mcid_scope: None,
        sequence: 0,
        bdc_seq: 0,
        split_boundary_before: false,
        offset_semantic: false,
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
    }
}

#[test]
fn test_span_type_classification() {
    let word = make_span("hello", false);
    assert_eq!(SpanType::from_span(&word), SpanType::Word);

    let space = make_span(" ", false);
    assert_eq!(SpanType::from_span(&space), SpanType::Space);

    let mixed = make_span("hello ", false);
    assert_eq!(SpanType::from_span(&mixed), SpanType::Mixed);

    let empty = make_span("", false);
    assert_eq!(SpanType::from_span(&empty), SpanType::Space);
}

#[test]
fn test_space_never_bold() {
    let space = make_span(" ", true); // Try to make space bold
    let normalized = NormalizedSpan::from_span(&space);

    assert_eq!(normalized.effective_font_weight, FontWeight::Normal);
    assert!(!normalized.can_be_bold());
}

#[test]
fn test_word_can_be_bold() {
    let word = make_span("hello", true);
    let normalized = NormalizedSpan::from_span(&word);

    assert_eq!(normalized.effective_font_weight, FontWeight::Bold);
    assert!(normalized.can_be_bold());
}

#[test]
fn test_normalization_prevents_space_bold() {
    // A space span marked bold in the PDF is normalized to Normal weight
    // by `from_span`, so `validate_space_formatting` always passes after
    // normalization -- this is by design (defense-in-depth).
    let spans = vec![
        make_span("hello", true),
        make_span(" ", true), // Bold in source PDF
        make_span("world", true),
    ];

    let normalized = FontWeightNormalizer::normalize_spans(&spans);
    // Normalization strips bold from space spans:
    assert_eq!(normalized[1].effective_font_weight, FontWeight::Normal);
    // So validation always succeeds:
    let result = FontWeightNormalizer::validate_space_formatting(&normalized);
    assert!(result.is_ok());
}
