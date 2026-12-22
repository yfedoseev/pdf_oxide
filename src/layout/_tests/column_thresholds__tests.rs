use super::*;

/// The hinge the report is about: below 10 pt the multiplier is inert and
/// the floor answers, above it the multiplier does.
#[test]
fn test_the_floor_binds_below_ten_point_type() {
    assert_eq!(line_break_gap_pt(8.0), 30.0, "3 x 8 = 24, under the floor");
    assert_eq!(line_break_gap_pt(10.0), 30.0, "3 x 10 = 30, the hinge");
    assert_eq!(line_break_gap_pt(12.0), 36.0, "3 x 12 = 36, over the floor");
}

/// A zero or absent font size must not make every gap a line break.
#[test]
fn test_a_zero_font_size_does_not_break_every_gap() {
    assert_eq!(line_break_gap_pt(0.0), 30.0);
    assert_eq!(line_break_gap_pt(-3.0), 30.0);
}
