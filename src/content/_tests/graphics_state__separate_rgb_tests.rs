use super::{separate_rgb, ToneTable};

fn identity() -> ToneTable {
    ToneTable((0..=255).map(|i| i as f32 / 255.0).collect())
}

#[test]
fn test_full_black_generation_and_removal_turn_grey_to_black() {
    let (c, m, y, k) = separate_rgb((0.25, 0.25, 0.25), Some(&identity()), Some(&identity()));
    assert_eq!((c, m, y), (0.0, 0.0, 0.0));
    assert!((k - 0.75).abs() < 1e-5);
}

#[test]
fn test_removal_comes_off_each_colour_and_is_clamped() {
    // k = min(0.8, 0.5, 0.2) = 0.2.
    let (c, m, y, k) = separate_rgb((0.2, 0.5, 0.8), Some(&identity()), Some(&identity()));
    assert!((c - 0.6).abs() < 1e-5 && (m - 0.3).abs() < 1e-5 && y.abs() < 1e-5);
    assert!((k - 0.2).abs() < 1e-5);
    // A negative removal adds colour, clamped at 1.
    let add = ToneTable(vec![-1.0, -1.0]);
    let (c, ..) = separate_rgb((0.0, 0.0, 0.0), None, Some(&add));
    assert_eq!(c, 1.0);
}

#[test]
fn test_absent_functions_take_full_black_generation_and_removal() {
    assert_eq!(separate_rgb((0.5, 0.5, 0.5), None, None), (0.0, 0.0, 0.0, 0.5));
}

#[test]
fn test_undercolour_removal_alone_keeps_a_black_fill_inked() {
    // Identity UCR takes all of c, m and y off a black fill; the default
    // black generation puts the nominal k back as black.
    let (c, m, y, k) = separate_rgb((0.0, 0.0, 0.0), None, Some(&identity()));
    assert_eq!((c, m, y), (0.0, 0.0, 0.0));
    assert_eq!(k, 1.0);
}

#[test]
fn test_black_generation_alone_keeps_the_default_full_removal() {
    // k = min(0.8, 0.5, 0.2) = 0.2, removed from each colour by the
    // default UCR(k) = k and put back as black by the given BG.
    let (c, m, y, k) = separate_rgb((0.2, 0.5, 0.8), Some(&identity()), None);
    assert!((c - 0.6).abs() < 1e-5 && (m - 0.3).abs() < 1e-5 && y.abs() < 1e-5);
    assert!((k - 0.2).abs() < 1e-5);
    // A half-strength black generation with the default removal.
    let half = ToneTable(vec![0.0, 0.5]);
    let (c, _, _, k) = separate_rgb((0.0, 0.0, 0.0), Some(&half), None);
    assert_eq!((c, k), (0.0, 0.5));
}
