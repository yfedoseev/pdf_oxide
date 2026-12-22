use super::*;

#[test]
fn test_default_config() {
    let config = OcrConfig::default();
    assert!((config.det_threshold - 0.3).abs() < f32::EPSILON);
    assert!((config.box_threshold - 0.6).abs() < f32::EPSILON);
    assert_eq!(config.num_threads, 4);
    assert!(config.detect_styles);
    assert_eq!(config.det_resize_strategy, DetResizeStrategy::MaxSide { max_side: 960 });
}

/// Automatic OCR's sizing reads an image at its own size: only a side
/// under 64 px is enlarged, and the longest side is capped at 4000 px.
#[test]
fn test_document_scan_enlarges_only_a_side_under_64_px() {
    let config = OcrConfig::document_scan();
    assert!(matches!(
        config.det_resize_strategy,
        DetResizeStrategy::MinSide {
            min_side: 64,
            max_side_limit: 4000
        }
    ));
    let default = OcrConfig::default();
    assert_eq!(config.det_threshold, default.det_threshold);
    assert_eq!(config.box_threshold, default.box_threshold);
}

#[test]
fn test_v5_config() {
    let config = OcrConfig::v5();
    assert!(matches!(
        config.det_resize_strategy,
        DetResizeStrategy::MinSide {
            min_side: 64,
            max_side_limit: 4000
        }
    ));
}

#[test]
fn test_builder() {
    let config = OcrConfig::builder()
        .det_threshold(0.5)
        .num_threads(8)
        .detect_styles(false)
        .build();

    assert!((config.det_threshold - 0.5).abs() < f32::EPSILON);
    assert_eq!(config.num_threads, 8);
    assert!(!config.detect_styles);
}

#[test]
fn test_builder_clamping() {
    let config = OcrConfig::builder()
        .det_threshold(1.5) // Should clamp to 1.0
        .num_threads(0) // Should clamp to 1
        .build();

    assert!((config.det_threshold - 1.0).abs() < f32::EPSILON);
    assert_eq!(config.num_threads, 1);
}
