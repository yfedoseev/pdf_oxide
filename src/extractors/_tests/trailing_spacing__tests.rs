use super::{ends_in_a_leader, ends_in_dots, NotedSpacing, TrailingSpacing};
use crate::layout::TextSpan;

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

/// Glyphs spread wider than words: a run set back by more than a kern has its
/// gap, unless that is no wider than a word space or the glyphs are a leader.
#[test]
fn test_a_run_placed_apart_among_widely_spread_glyphs_is_measured_from_the_glyph() {
    let brackets = TrailingSpacing::of("()", &[8.0, 8.0], 10.0);
    assert_eq!(brackets.gap_from_the_glyph(-1.0, 10.0), None);
    assert_eq!(brackets.gap_from_the_glyph(-2.0, 10.0), Some(6.0));
    assert_eq!(brackets.gap_from_the_glyph(-5.0, 10.0), None);
    for dots in ["..", "....."] {
        let leader = TrailingSpacing::of(dots, &[8.0; 5][..dots.len()], 10.0);
        assert_eq!(leader.gap_from_the_glyph(-2.0, 10.0), None, "{dots:?}");
    }
}

/// The dots are looked for among the last characters only: the question is
/// asked at each `Tm` of a run, and a run of blanks can be any length.
#[test]
fn test_dots_are_looked_for_no_further_back_than_a_few_characters() {
    for (text, dots) in [
        ("..", true),
        ("Preface . .", true),
        (".", false),
        ("••", false),
        ("a.", false),
    ] {
        assert_eq!(ends_in_dots(text), dots, "{text:?}");
    }
    assert!(ends_in_dots(&format!(".{}.", " ".repeat(14))));
    assert!(!ends_in_dots(&format!(".{}.", " ".repeat(15))));
}

/// Pieces of one run share its sequence number and may be of one length; the
/// note of the last is not that of another.
#[test]
fn test_a_note_of_a_last_piece_is_of_no_other_piece() {
    let piece = |x: f32| {
        let mut span = TextSpan {
            text: ")".to_string(),
            char_widths: vec![8.0],
            ..TextSpan::default()
        };
        span.bbox.x = x;
        span
    };
    let spacing = TrailingSpacing::of(")", &[5.0], 10.0);
    let note = NotedSpacing::of_a_last_piece(&piece(30.0), spacing);
    assert_eq!(note.after(&piece(30.0)).after_last, 5.0);
    assert!(note.after(&piece(10.0)).is_none());
    let whole = NotedSpacing::of_a_run(1, spacing);
    assert_eq!(whole.after(&piece(10.0)).after_last, 5.0);
}

/// The last piece of a cut run ends at its glyph where a run is placed inside
/// its spacing, and else keeps its extent; a whole run ends there always.
#[test]
fn test_a_last_piece_is_trimmed_only_for_a_run_placed_in_its_spacing() {
    let mut span = TextSpan {
        text: "]".to_string(),
        char_widths: vec![8.0],
        ..TextSpan::default()
    };
    span.bbox.width = 8.0;
    let spacing = TrailingSpacing::of("]", &[5.0], 10.0);
    let piece = NotedSpacing::of_a_last_piece(&span, spacing).after(&span);
    piece.trim_finished(&mut span);
    assert_eq!((span.bbox.width, span.char_widths[0]), (8.0, 8.0));
    assert_eq!(piece.gap_from_the_glyph(-2.0, 10.0), Some(3.0));
    piece.trim(&mut span);
    assert_eq!((span.bbox.width, span.char_widths[0]), (3.0, 3.0));
    span.bbox.width = 8.0;
    span.char_widths[0] = 8.0;
    spacing.trim_finished(&mut span);
    assert_eq!((span.bbox.width, span.char_widths[0]), (3.0, 3.0));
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
