use super::{ends_in_a_leader, TrailingSpacing};

#[test]
fn test_a_run_set_back_inside_the_spacing_is_measured_from_the_glyph() {
    let spacing = TrailingSpacing::of(")", &[10.0], 12.0);
    assert_eq!(spacing.gap_from_the_glyph(-3.0, 12.0), Some(7.0));
}

#[test]
fn test_a_run_at_the_pen_continues_the_spaced_text() {
    let spacing = TrailingSpacing::of("H", &[3.0], 12.0);
    assert_eq!(spacing.gap_from_the_glyph(0.0, 12.0), None);
    assert_eq!(spacing.gap_from_the_glyph(-0.5, 12.0), None);
    assert_eq!(spacing.gap_from_the_glyph(4.0, 12.0), None);
}

#[test]
fn test_a_run_no_further_off_than_the_tracking_continues_the_word() {
    let spacing = TrailingSpacing::of("HEAD", &[4.0, 4.0, 4.0, 4.0], 12.0);
    assert_eq!(spacing.gap_from_the_glyph(-1.0, 12.0), None);
}

#[test]
fn test_only_positive_spacing_after_a_glyph_counts() {
    assert!(TrailingSpacing::of("a ", &[0.0, 5.0], 12.0).is_none());
    assert!(TrailingSpacing::of("a", &[-1.0], 12.0).is_none());
    assert!(TrailingSpacing::of("a", &[f32::NAN], 12.0).is_none());
    assert!(TrailingSpacing::of("", &[], 12.0).is_none());
    assert!(TrailingSpacing::of("a", &[-1.0], f32::NAN).is_none());
    // A kern at the end of a string is a hair of spacing: nothing fits in it.
    assert!(TrailingSpacing::of("a", &[0.6], 12.0).is_none());
    assert_eq!(TrailingSpacing::of("a", &[0.7], 12.0).after_last, 0.7);
}

/// A leader fills the line up to its number, the spacing after its last dot
/// included. An ellipsis ends at its last dot, and a rating at its last mark.
#[test]
fn test_what_ends_in_a_leader() {
    for (text, leader) in [
        ("Preface .....", true),
        ("Preface . . . . .", true),
        ("Preface ……………", true),
        (".....", true),
        ("and so on...", false),
        ("and so on....", false),
        ("Quality •••••", false),
        ("..... Preface", false),
        ("", false),
    ] {
        assert_eq!(ends_in_a_leader(text), leader, "{text:?}");
    }
}
