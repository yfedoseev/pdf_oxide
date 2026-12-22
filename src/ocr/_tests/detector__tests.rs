use super::*;

#[test]
fn test_detector_config() {
    // Test that config is properly stored
    let config = OcrConfig::builder()
        .det_threshold(0.4)
        .box_threshold(0.6)
        .build();

    assert!((config.det_threshold - 0.4).abs() < f32::EPSILON);
    assert!((config.box_threshold - 0.6).abs() < f32::EPSILON);
}

// Note: Integration tests with actual models will be in tests/ocr/
// These require model files to be present
