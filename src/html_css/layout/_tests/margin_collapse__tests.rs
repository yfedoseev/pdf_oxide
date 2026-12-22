use super::*;

#[test]
fn two_positive_take_max() {
    assert_eq!(collapse_margins(&[10.0, 20.0]), 20.0);
    assert_eq!(collapse_margins(&[20.0, 10.0]), 20.0);
}

#[test]
fn equal_positives_collapse_to_one() {
    assert_eq!(collapse_margins(&[15.0, 15.0]), 15.0);
}

#[test]
fn two_negative_take_most_negative() {
    assert_eq!(collapse_margins(&[-5.0, -10.0]), -10.0);
}

#[test]
fn mixed_signs_sum_max_positive_and_min_negative() {
    // Per spec: max positive (20) + min negative (-5) = 15.
    assert_eq!(collapse_margins(&[20.0, -5.0]), 15.0);
    assert_eq!(collapse_margins(&[10.0, -15.0]), -5.0);
}

#[test]
fn empty_input_zero() {
    assert_eq!(collapse_margins(&[]), 0.0);
}

#[test]
fn sibling_gap_collapses_to_max_positive() {
    assert_eq!(sibling_gap(20.0, 10.0), 20.0);
    assert_eq!(sibling_gap(0.0, 30.0), 30.0);
}

#[test]
fn parent_child_top_collapses() {
    // Parent top 10, first child top 25 → 25.
    assert_eq!(parent_child_top(10.0, 25.0), 25.0);
}

#[test]
fn three_way_collapse_via_collapse_margins() {
    // Parent 10, first-child 5, grand-child 15 → 15.
    assert_eq!(collapse_margins(&[10.0, 5.0, 15.0]), 15.0);
}
