use super::*;
use crate::geometry::Rect;
use crate::layout::text_block::{Color, FontWeight, TextBlock, TextChar};

fn create_test_block(x: f32, y: f32, text: &str) -> TextBlock {
    let bbox = Rect {
        x,
        y,
        width: 10.0,
        height: 10.0,
    };
    let char_data = TextChar {
        synthetic: false,
        sequence: 0,
        char: 'A',
        bbox,
        font_name: "Arial".to_string(),
        font_size: 12.0,
        font_weight: FontWeight::Normal,
        is_italic: false,
        is_monospace: false,
        color: Color::black(),
        stroke_color: None,
        render_mode: 0,
        mcid: None,
        origin_x: bbox.x,
        origin_y: bbox.y,
        rotation_degrees: 0.0,
        advance_width: bbox.width,
        rendered_advance: bbox.width,
        ascent: crate::layout::text_block::DEFAULT_ASCENT_EM * 12.0,
        font_ascent: None,
        font_descent: None,
        descent: crate::layout::text_block::DEFAULT_DESCENT_EM * 12.0,
        matrix: None,
        clipped: false,
    };

    TextBlock {
        chars: vec![char_data],
        bbox: Rect {
            x,
            y,
            width: 100.0,
            height: 20.0,
        },
        text: text.to_string(),
        avg_font_size: 12.0,
        dominant_font: "Arial".to_string(),
        is_bold: false,
        is_italic: false,
        mcid: None,
        sequence: 0,
        bdc_seq: 0,
        rotation_degrees: 0.0,
        page_rotation_applied: 0,
    }
}

#[test]
fn test_create_analyzer() {
    let analyzer = SmartLayoutAnalyzer::new();
    let caps = analyzer.capabilities();

    // Should always have classical capabilities
    assert!(!caps.description().is_empty());
}

#[test]
fn test_reading_order() {
    let analyzer = SmartLayoutAnalyzer::new();

    let blocks = vec![
        create_test_block(100.0, 200.0, "third"),
        create_test_block(100.0, 100.0, "first"),
        create_test_block(100.0, 150.0, "second"),
    ];

    let order = analyzer
        .determine_reading_order(&blocks, 612.0, 792.0)
        .unwrap();

    // Should be sorted by Y position
    assert_eq!(order, vec![1, 2, 0]);
}

#[test]
fn test_heading_detection() {
    let analyzer = SmartLayoutAnalyzer::new();

    let blocks = vec![
        create_test_block(100.0, 100.0, "Test"),
        create_test_block(100.0, 130.0, "More text"),
    ];

    let headings = analyzer.detect_headings(&blocks).unwrap();

    // Should return a heading level for each block
    assert_eq!(headings.len(), 2);
}

#[test]
fn test_empty_blocks() {
    let analyzer = SmartLayoutAnalyzer::new();

    let order = analyzer.determine_reading_order(&[], 612.0, 792.0).unwrap();
    assert_eq!(order.len(), 0);

    let headings = analyzer.detect_headings(&[]).unwrap();
    assert_eq!(headings.len(), 0);
}

#[test]
fn test_with_threshold() {
    let analyzer = SmartLayoutAnalyzer::with_threshold(Complexity::Complex);
    let caps = analyzer.capabilities();

    assert_eq!(caps.complexity_threshold, Complexity::Complex);
}

#[test]
fn test_capabilities() {
    let analyzer = SmartLayoutAnalyzer::new();
    let caps = analyzer.capabilities();

    // ML module removed - should always be false
    assert!(!caps.has_ml_reading_order);
    assert!(!caps.has_ml_heading_detection);
    assert!(!caps.ml_models_loaded);
}

#[test]
fn test_classical_reading_order() {
    let analyzer = SmartLayoutAnalyzer::new();

    // Multi-column-like layout
    let blocks = vec![
        create_test_block(50.0, 100.0, "top-left"),
        create_test_block(400.0, 100.0, "top-right"),
        create_test_block(50.0, 200.0, "bottom-left"),
        create_test_block(400.0, 200.0, "bottom-right"),
    ];

    let order = analyzer.classical_reading_order(&blocks);

    // Classical: top-to-bottom, left-to-right
    // Should read: top-left, top-right, bottom-left, bottom-right
    assert_eq!(order[0], 0); // top-left
    assert_eq!(order[1], 1); // top-right
    assert_eq!(order[2], 2); // bottom-left
    assert_eq!(order[3], 3); // bottom-right
}
