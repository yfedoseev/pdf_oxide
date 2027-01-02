use super::*;

/// What moves one after the other come to, in both precisions.
fn moved(moves: &[(f32, f32)]) -> f64 {
    let (mut known, mut found) = (KnownMatrix::identity(), Matrix::identity());
    for &(x, y) in moves {
        known = KnownMatrix::of_move(
            Known::given(x, Wholes::Written),
            Known::given(y, Wholes::Written),
        )
        .multiply(&known);
        found = Matrix::translation(x, y).multiply(&found);
    }
    known.strays_from(&found, 12.0)
}

#[test]
fn test_a_move_far_away_and_back_loses_the_place() {
    assert!(!is_close(moved(&[(1e10, 0.0), (200.0, 0.0), (-1e10, 0.0)])));
    assert!(!is_close(moved(&[(0.0, 1e10), (0.0, -1e10)])));
    assert!(!is_close(moved(&[(1e38, 0.0), (1e38, 0.0), (1e38, 0.0), (1e38, 0.0)])));
}

#[test]
fn test_what_single_precision_holds_is_close() {
    assert_eq!(
        moved(&[(2_097_152.0, 0.0), (200.0, 0.0), (-2_097_152.0, 0.0)]),
        200.0 * 4.0 * ROUNDED_BY
    );
    assert!(is_close(moved(&[(0.24, 1.2); 600])));
    assert!(is_close(moved(&[])));
}

#[test]
fn test_small_moves_are_lost_far_away() {
    let mut moves = vec![(1e6, 0.0)];
    moves.extend([(0.03, 0.0); 5_000]);
    moves.push((-1e6, 0.0));
    assert!(!is_close(moved(&moves)));
}

#[test]
fn test_a_number_is_off_by_what_it_was_rounded_by() {
    let off = |value, wholes| Known::given(value, wholes).off;
    assert_eq!(off(16_777_215.0, Wholes::Written), 0.0);
    assert!(off(16_777_216.0, Wholes::Written) >= 1.0);
    assert!(off(10_000_000.0, Wholes::Rounded) >= 0.5);
    assert!(off(0.0, Wholes::Rounded) > 0.0);
    assert!(Known::given(0.1, Wholes::Written).from(0.1) < 2e-8);
    assert!(!is_close(off(f32::NAN, Wholes::Written)));
    assert!(!is_close(Known::given(f32::INFINITY, Wholes::Written).from(f32::INFINITY)));
}

#[test]
fn test_fractions_that_are_lost_are_told() {
    for content in [
        "1 0 0 1 10000000.4 0 cm",
        "1.00000005 0 0 1 0 0 cm",
        "-.99999999 0 Td",
        "--10000000.4 0 Td",
        "9.5 0.00000000000000000000000000000000000000000000000001 Td",
    ] {
        assert_eq!(Wholes::of(content.as_bytes()), Wholes::Rounded, "{content}");
    }
    for content in [
        "",
        ".",
        "1. 0.0 -.5 m 72.25 700.125 l 10000000 0 Td 4.000 Tc",
        "1.5.5 (...) Tj",
        "4.-3 Td",
    ] {
        assert_eq!(Wholes::of(content.as_bytes()), Wholes::Written, "{content}");
    }
}

#[test]
fn test_what_may_be_anywhere_has_no_surroundings() {
    let found = Rect::new(1.0, 2.0, 3.0, 4.0);
    assert_eq!(surroundings(&found, 2.0), Some(Rect::new(-1.0, 0.0, 7.0, 8.0)));
    for stray in [f64::INFINITY, f64::NAN, 9e53] {
        assert_eq!(surroundings(&found, stray), None);
    }
}
