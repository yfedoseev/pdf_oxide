use super::*;
use crate::geometry::Rect;
use crate::layout::text_block::{Color, FontWeight, TextBlock, TextChar};

fn create_test_block(
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    font_size: f32,
    font: &str,
) -> TextBlock {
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
        font_name: font.to_string(),
        font_size,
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
        ascent: crate::layout::text_block::DEFAULT_ASCENT_EM * font_size,
        font_ascent: None,
        font_descent: None,
        descent: crate::layout::text_block::DEFAULT_DESCENT_EM * font_size,
        matrix: None,
        clipped: false,
    };

    TextBlock {
        chars: vec![char_data],
        bbox: Rect {
            x,
            y,
            width,
            height,
        },
        text: "Test".to_string(),
        avg_font_size: font_size,
        dominant_font: font.to_string(),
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
fn test_simple_layout() {
    // Single column, uniform font, regular spacing
    let blocks = vec![
        create_test_block(50.0, 100.0, 500.0, 20.0, 12.0, "Arial"),
        create_test_block(50.0, 130.0, 500.0, 20.0, 12.0, "Arial"),
        create_test_block(50.0, 160.0, 500.0, 20.0, 12.0, "Arial"),
    ];

    let complexity = ComplexityEstimator::estimate_page_complexity(&blocks, 612.0, 792.0);
    assert_eq!(complexity, Complexity::Simple);
}

#[test]
fn test_multi_column_layout() {
    // Two columns
    let blocks = vec![
        create_test_block(50.0, 100.0, 200.0, 20.0, 12.0, "Arial"),
        create_test_block(350.0, 100.0, 200.0, 20.0, 12.0, "Arial"),
        create_test_block(50.0, 130.0, 200.0, 20.0, 12.0, "Arial"),
        create_test_block(350.0, 130.0, 200.0, 20.0, 12.0, "Arial"),
    ];

    let complexity = ComplexityEstimator::estimate_page_complexity(&blocks, 612.0, 792.0);
    assert!(complexity >= Complexity::Moderate);
}

#[test]
fn test_mixed_fonts() {
    // Multiple fonts
    let blocks = vec![
        create_test_block(50.0, 100.0, 500.0, 20.0, 12.0, "Arial"),
        create_test_block(50.0, 130.0, 500.0, 20.0, 14.0, "Times"),
        create_test_block(50.0, 160.0, 500.0, 20.0, 10.0, "Courier"),
        create_test_block(50.0, 190.0, 500.0, 20.0, 16.0, "Helvetica"),
    ];

    let complexity = ComplexityEstimator::estimate_page_complexity(&blocks, 612.0, 792.0);
    assert!(complexity >= Complexity::Moderate);
}

#[test]
fn test_irregular_layout() {
    // Irregular Y positions and varied sizes
    let blocks = vec![
        create_test_block(50.0, 100.0, 500.0, 20.0, 24.0, "Arial"),
        create_test_block(100.0, 300.0, 400.0, 15.0, 12.0, "Times"), // Different font
        create_test_block(50.0, 600.0, 300.0, 10.0, 8.0, "Courier"), // Different font
    ];

    let complexity = ComplexityEstimator::estimate_page_complexity(&blocks, 612.0, 792.0);
    // Should be at least Moderate due to irregular layout and font diversity
    assert!(complexity >= Complexity::Moderate);
}

#[test]
fn test_empty_page() {
    let blocks: Vec<TextBlock> = vec![];
    let complexity = ComplexityEstimator::estimate_page_complexity(&blocks, 612.0, 792.0);
    assert_eq!(complexity, Complexity::Simple);
}

#[test]
fn test_estimate_columns() {
    // Single column
    let single_col = vec![
        create_test_block(50.0, 100.0, 500.0, 20.0, 12.0, "Arial"),
        create_test_block(50.0, 130.0, 500.0, 20.0, 12.0, "Arial"),
    ];
    assert_eq!(ComplexityEstimator::estimate_columns(&single_col, 612.0), 1);

    // Two columns (gap > 20% of page width = 122.4pt)
    let two_col = vec![
        create_test_block(50.0, 100.0, 200.0, 20.0, 12.0, "Arial"),
        create_test_block(350.0, 100.0, 200.0, 20.0, 12.0, "Arial"),
    ];
    assert_eq!(ComplexityEstimator::estimate_columns(&two_col, 612.0), 2);
}

#[test]
fn test_count_unique_fonts() {
    let blocks = vec![
        create_test_block(0.0, 0.0, 100.0, 20.0, 12.0, "Arial"),
        create_test_block(0.0, 0.0, 100.0, 20.0, 12.0, "Arial"),
        create_test_block(0.0, 0.0, 100.0, 20.0, 12.0, "Times"),
        create_test_block(0.0, 0.0, 100.0, 20.0, 12.0, "Courier"),
    ];

    assert_eq!(ComplexityEstimator::count_unique_fonts(&blocks), 3);
}

#[test]
fn test_density_calculation() {
    // Sparse layout
    let sparse = vec![create_test_block(0.0, 0.0, 50.0, 20.0, 12.0, "Arial")];
    let density = ComplexityEstimator::calculate_density(&sparse, 612.0, 792.0);
    assert!(density < 0.01); // Very low density

    // Dense layout
    let dense = vec![create_test_block(0.0, 0.0, 600.0, 700.0, 12.0, "Arial")];
    let density = ComplexityEstimator::calculate_density(&dense, 612.0, 792.0);
    assert!(density > 0.8); // High density
}

#[test]
fn test_complexity_ordering() {
    assert!(Complexity::Simple < Complexity::Moderate);
    assert!(Complexity::Moderate < Complexity::Complex);
    assert!(Complexity::Simple < Complexity::Complex);
}

#[test]
fn test_complexity_score_range() {
    let blocks = vec![
        create_test_block(0.0, 0.0, 100.0, 20.0, 12.0, "Arial"),
        create_test_block(0.0, 30.0, 100.0, 20.0, 12.0, "Arial"),
    ];

    let score = ComplexityEstimator::calculate_complexity_score(&blocks, 612.0, 792.0);

    // Score should always be in [0, 1]
    assert!(score >= 0.0);
    assert!(score <= 1.0);
}
