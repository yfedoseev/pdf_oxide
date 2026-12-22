use super::*;

#[test]
fn test_left_justified_detection() {
    let mode = JustificationDetector::detect(
        5.0,   // avg_word_spacing
        0.1,   // low variance
        0.0,   // start_x at left edge
        250.0, // end_x (ragged right)
        500.0, // page_width
        0.0,   // page_margin_left
    );
    assert_eq!(mode, JustificationMode::LeftJustified);
}

#[test]
fn test_right_justified_detection() {
    let mode = JustificationDetector::detect(
        5.0,   // avg_word_spacing
        0.1,   // low variance
        250.0, // start_x (ragged left)
        500.0, // end_x at right edge
        500.0, // page_width
        0.0,   // page_margin_left
    );
    assert_eq!(mode, JustificationMode::RightJustified);
}

#[test]
fn test_center_justified_detection() {
    let mode = JustificationDetector::detect(
        5.0,   // avg_word_spacing
        0.1,   // low variance
        200.0, // start_x (centered)
        300.0, // end_x (centered)
        500.0, // page_width
        0.0,   // page_margin_left
    );
    assert_eq!(mode, JustificationMode::CenterJustified);
}

#[test]
fn test_fully_justified_detection() {
    let mode = JustificationDetector::detect(
        5.0,   // avg_word_spacing
        2.0,   // high variance
        0.0,   // start_x at left edge
        500.0, // end_x at right edge
        500.0, // page_width
        0.0,   // page_margin_left
    );
    assert_eq!(mode, JustificationMode::FullyJustified);
}

#[test]
fn test_unjustified_detection() {
    let mode = JustificationDetector::detect(
        5.0,   // avg_word_spacing
        0.1,   // low variance
        100.0, // start_x (not aligned)
        350.0, // end_x (not aligned)
        500.0, // page_width
        0.0,   // page_margin_left
    );
    assert_eq!(mode, JustificationMode::Unjustified);
}

#[test]
fn test_spacing_variance_calculation() {
    let spacings = vec![5.0, 5.0, 5.0, 5.0]; // Uniform spacing
    let variance = JustificationDetector::calculate_word_spacing_variance(&spacings);
    assert!(variance < 0.1, "Uniform spacing should have low variance");
}

#[test]
fn test_spacing_variance_variable() {
    let spacings = vec![3.0, 5.0, 7.0, 4.0]; // Variable spacing
    let variance = JustificationDetector::calculate_word_spacing_variance(&spacings);
    assert!(variance > 1.0, "Variable spacing should have higher variance");
}
