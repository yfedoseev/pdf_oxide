use super::*;

#[test]
fn test_text_content_creation() {
    let text = TextContent::new(
        "Hello",
        Rect::new(0.0, 0.0, 50.0, 12.0),
        FontSpec::default(),
        TextStyle::default(),
    );

    assert_eq!(text.text, "Hello");
    assert_eq!(text.font_size(), 12.0);
    assert!(!text.is_bold());
    assert!(!text.is_italic());
}

#[test]
fn test_text_span_conversion() {
    let span = TextSpan {
        provenance: None,
        snap_shift: 0.0,
        drawn_parts: Vec::new(),
        past_pen: Vec::new(),
        text_rise: 0.0,
        artifact_type: None,
        text: "Test".to_string(),
        bbox: Rect::new(10.0, 20.0, 40.0, 12.0),
        font_name: "Times".to_string(),
        font_size: 12.0,
        font_weight: FontWeight::Bold,
        is_italic: false,
        is_monospace: false,
        color: Color::black(),
        mcid: None,
        mcid_scope: None,
        sequence: 3,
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
    };

    let content: TextContent = span.into();

    assert_eq!(content.text, "Test");
    assert_eq!(content.font.name, "Times");
    assert_eq!(content.font.size, 12.0);
    assert!(content.is_bold());
    assert_eq!(content.reading_order, Some(3));
}
