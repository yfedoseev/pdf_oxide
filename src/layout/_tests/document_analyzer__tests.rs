/// The dense profile over every bin of the page, as it was counted
/// before the profile was kept sparse: the reference for equivalence.
fn dense_column_count(chars: &[TextChar], page_width: f32) -> usize {
    if chars.is_empty() {
        return 1;
    }
    let bin_count = (page_width / 10.0).ceil() as usize;
    let mut bins = vec![0usize; bin_count];
    for ch in chars {
        let bin = (ch.bbox.x / 10.0).floor() as usize;
        if bin < bin_count {
            bins[bin] += 1;
        }
    }
    let max_density = *bins.iter().max().unwrap_or(&1);
    let gap_threshold = (max_density as f32 * 0.1) as usize;
    let (mut gaps, mut in_gap, mut width, mut content) = (0, false, 0, false);
    for &d in &bins {
        if d <= gap_threshold {
            width = if in_gap { width + 1 } else { 1 };
            in_gap = true;
        } else {
            if in_gap && width >= 3 && content {
                gaps += 1;
            }
            in_gap = false;
            width = 0;
            content = true;
        }
    }
    (gaps + 1).min(4)
}

fn char_at(x: f32) -> TextChar {
    mock_char(x, 700.0, 10.0)
}

#[test]
fn test_the_sparse_column_profile_counts_as_the_dense_one() {
    let layouts: Vec<Vec<f32>> = vec![
        (0..40).map(|i| 72.0 + i as f32 * 5.0).collect(),
        (0..40)
            .map(|i| {
                if i < 20 {
                    72.0 + i as f32 * 5.0
                } else {
                    350.0 + i as f32 * 5.0
                }
            })
            .collect(),
        vec![
            -30.0,
            5.0,
            8.0,
            200.0,
            205.0,
            400.0,
            410.0,
            600.0,
            f32::NAN,
            611.0,
        ],
        // Dense columns and one stray character inside a gap (low density).
        (0..60)
            .map(|i| 50.0 + (i % 20) as f32 * 3.0)
            .chain([180.0])
            .chain((0..60).map(|i| 300.0 + (i % 20) as f32 * 3.0))
            .collect(),
    ];
    for xs in &layouts {
        let chars: Vec<TextChar> = xs.iter().map(|&x| char_at(x)).collect();
        assert_eq!(
            DocumentProperties::detect_column_count(&chars, 612.0),
            dense_column_count(&chars, 612.0),
            "{xs:?}"
        );
    }
}

/// A page as wide as the implementation limits allow costs only the bins
/// its characters fall in.
#[test]
fn test_a_very_wide_page_counts_its_columns_without_a_bin_per_unit() {
    let chars: Vec<TextChar> = (0..20)
        .map(|i| char_at(72.0 + i as f32 * 5.0))
        .chain((0..20).map(|i| char_at(1.0e6 + i as f32 * 5.0)))
        .collect();
    assert_eq!(DocumentProperties::detect_column_count(&chars, 1.0e9), 2);
}

use super::*;
use crate::layout::{Color, FontWeight};

fn mock_char(x: f32, y: f32, font_size: f32) -> TextChar {
    let bbox = Rect::new(x, y, 6.0, font_size);
    TextChar {
        synthetic: false,
        sequence: 0,
        char: 'x',
        bbox,
        font_name: "Times".to_string(),
        font_size,
        font_weight: FontWeight::Normal,
        color: Color::black(),
        stroke_color: None,
        render_mode: 0,
        mcid: None,
        is_italic: false,
        is_monospace: false,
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
    }
}

/// The body size is the size most glyphs are set in, as the page
/// statistics give it, not the median glyph.
#[test]
fn test_the_body_size_is_the_size_most_glyphs_are_set_in() {
    let mut chars = Vec::new();
    for (k, size) in [10.0, 10.0, 10.0, 12.0, 12.0, 14.0, 16.0]
        .into_iter()
        .enumerate()
    {
        chars.push(mock_char(k as f32 * 10.0, 100.0, size));
    }

    let page = Rect::new(0.0, 0.0, 612.0, 792.0);
    let props = DocumentProperties::analyze(&chars, page).unwrap();
    // The median glyph is 12 pt; most glyphs are set at 10.
    assert_eq!(props.median_font_size, 10.0);
}

#[test]
fn test_column_detection_single() {
    // Single column: characters evenly distributed
    let mut chars = Vec::new();
    for i in 0..100 {
        chars.push(mock_char(100.0 + (i % 10) as f32 * 10.0, 100.0, 12.0));
    }

    let columns = DocumentProperties::detect_column_count(&chars, 612.0);
    assert_eq!(columns, 1);
}

#[test]
fn test_column_detection_double() {
    // Two columns: characters in two groups with gap
    let mut chars = Vec::new();

    // Left column (x: 50-200)
    for i in 0..50 {
        chars.push(mock_char(50.0 + (i % 15) as f32 * 10.0, 100.0, 12.0));
    }

    // Right column (x: 350-500)
    for i in 0..50 {
        chars.push(mock_char(350.0 + (i % 15) as f32 * 10.0, 100.0, 12.0));
    }

    let columns = DocumentProperties::detect_column_count(&chars, 612.0);
    assert_eq!(columns, 2);
}

#[test]
fn test_adaptive_params_from_properties() {
    let chars = vec![
        mock_char(0.0, 100.0, 12.0),
        mock_char(10.0, 100.0, 12.0),
        mock_char(20.0, 85.0, 12.0),
        mock_char(30.0, 85.0, 12.0),
    ];

    let page_bbox = Rect::new(0.0, 0.0, 612.0, 792.0);
    let props = DocumentProperties::analyze(&chars, page_bbox).unwrap();
    let params = AdaptiveLayoutParams::from_properties(&props);

    // Verify parameters are computed as ratios
    assert!(params.word_gap_threshold > 0.0);
    assert!(params.line_gap_threshold > 0.0);
    assert!(params.column_gap_threshold > 0.0);

    // Word gap should be smaller than column gap
    assert!(params.word_gap_threshold < params.column_gap_threshold);
}
