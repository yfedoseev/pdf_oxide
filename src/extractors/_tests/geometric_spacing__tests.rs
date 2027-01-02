use super::*;
use crate::geometry::Rect;
use crate::model::{Color, FontWeight};

fn make_span(text: &str, x: f32, width: f32) -> TextSpan {
    TextSpan {
        provenance: None,
        snap_shift: 0.0,
        drawn_parts: Vec::new(),
        past_pen: Vec::new(),
        text_rise: 0.0,
        artifact_type: None,
        text: text.to_string(),
        bbox: Rect::new(x, 0.0, width, 12.0),
        font_name: "Arial".to_string(),
        font_size: 12.0,
        font_weight: FontWeight::Normal,
        is_italic: false,
        is_monospace: false,
        color: Color::new(0.0, 0.0, 0.0),
        mcid: None,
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
fn test_clear_word_gap() {
    let prev = make_span("Hello", 0.0, 30.0);
    let next = make_span("World", 40.0, 30.0); // 10pt gap
    let config = SpacingConfig::default(); // margin = 0.1*30 = 3pt

    // gap (10pt) > margin (3pt) -> insert
    assert_eq!(should_insert_space(&prev, &next, &config), SpaceInsertion::yes());
}

#[test]
fn test_tight_kerning() {
    let prev = make_span("Hel", 0.0, 20.0);
    let next = make_span("lo", 21.0, 10.0); // 1pt gap
    let config = SpacingConfig::default(); // margin = 0.1*20 = 2pt

    // gap (1pt) < margin (2pt) -> no insert
    assert_eq!(should_insert_space(&prev, &next, &config), SpaceInsertion::no());
}

#[test]
fn test_existing_boundary_space() {
    let prev = make_span("Hello ", 0.0, 30.0); // trailing space
    let next = make_span("World", 35.0, 30.0);
    let config = SpacingConfig::default();

    // Already has space, don't insert another
    assert_eq!(should_insert_space(&prev, &next, &config), SpaceInsertion::no());
}

#[test]
fn test_word_margin_variations() {
    let tight = SpacingConfig { word_margin: 0.05 };
    let loose = SpacingConfig { word_margin: 0.15 };

    // Same 3pt gap, 30pt char width
    let prev = make_span("Hello", 0.0, 30.0);
    let next = make_span("World", 33.0, 30.0); // 3pt gap

    // tight: margin = 0.05*30 = 1.5pt, gap > margin -> insert
    assert_eq!(should_insert_space(&prev, &next, &tight), SpaceInsertion::yes());

    // loose: margin = 0.15*30 = 4.5pt, gap < margin -> no insert
    assert_eq!(should_insert_space(&prev, &next, &loose), SpaceInsertion::no());
}

#[test]
fn test_exactly_at_margin() {
    let prev = make_span("Hello", 0.0, 20.0);
    let config = SpacingConfig::default(); // margin = 0.1*20 = 2pt

    // gap = margin (exactly 2.0) -> no insert (must be strictly greater)
    let next = make_span("World", 22.0, 20.0);
    assert_eq!(should_insert_space(&prev, &next, &config), SpaceInsertion::no());

    // gap > margin (2.1 > 2.0) -> insert
    let next = make_span("World", 22.1, 20.0);
    assert_eq!(should_insert_space(&prev, &next, &config), SpaceInsertion::yes());
}

#[test]
fn test_leading_space_in_next() {
    let prev = make_span("Hello", 0.0, 30.0);
    let next = make_span(" World", 40.0, 30.0); // leading space
    let config = SpacingConfig::default();

    // Already has space, don't insert another
    assert_eq!(should_insert_space(&prev, &next, &config), SpaceInsertion::no());
}
