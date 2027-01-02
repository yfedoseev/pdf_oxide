use super::*;
use crate::geometry::Rect;
use crate::layout::{Color, FontWeight};

fn make_span(text: &str, x: f32, y: f32) -> TextSpan {
    TextSpan {
        provenance: None,
        snap_shift: 0.0,
        drawn_parts: Vec::new(),
        past_pen: Vec::new(),
        text_rise: 0.0,
        artifact_type: None,
        text: text.to_string(),
        bbox: Rect::new(x, y, 50.0, 12.0),
        font_name: "Test".to_string(),
        font_size: 12.0,
        font_weight: FontWeight::Normal,
        is_italic: false,
        is_monospace: false,
        color: Color::black(),
        mcid: None,
        mcid_scope: None,
        sequence: 0,
        bdc_seq: 0,
        offset_semantic: false,
        split_boundary_before: false,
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
fn test_simple_ordering() {
    let spans = vec![
        make_span("Bottom", 0.0, 50.0), // y=50 is lower on page
        make_span("Top", 0.0, 100.0),   // y=100 is higher on page
        make_span("Middle", 0.0, 75.0), // y=75 is in between
    ];

    let strategy = SimpleStrategy;
    let context = ReadingOrderContext::new();
    let ordered = strategy.apply(spans, &context).unwrap();

    assert_eq!(ordered[0].span.text, "Top");
    assert_eq!(ordered[1].span.text, "Middle");
    assert_eq!(ordered[2].span.text, "Bottom");
}

#[test]
fn test_left_to_right_on_same_line() {
    let spans = vec![
        make_span("Right", 100.0, 100.0),
        make_span("Left", 0.0, 100.0),
        make_span("Center", 50.0, 100.0),
    ];

    let strategy = SimpleStrategy;
    let context = ReadingOrderContext::new();
    let ordered = strategy.apply(spans, &context).unwrap();

    assert_eq!(ordered[0].span.text, "Left");
    assert_eq!(ordered[1].span.text, "Center");
    assert_eq!(ordered[2].span.text, "Right");
}
