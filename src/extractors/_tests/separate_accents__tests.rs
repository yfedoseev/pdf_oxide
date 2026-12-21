use super::*;
use crate::geometry::Rect;

fn span(text: &str, x: f32, y: f32, widths: &[f32], fs: f32) -> TextSpan {
    TextSpan {
        text: text.to_string(),
        bbox: Rect::new(x, y, widths.iter().sum(), fs),
        font_size: fs,
        char_widths: widths.to_vec(),
        ..Default::default()
    }
}

/// A zero-width dot below drawn at the right edge of its base, where the
/// next letter begins, is the base's: a mark follows its base.
#[test]
fn test_a_zero_width_mark_at_a_glyph_boundary_goes_on_the_glyph_before_it() {
    let mut spans = vec![
        span("Man", 78.0, 700.0, &[8.0, 4.76, 5.5], 11.0),
        span("\u{0323}", 96.26, 700.5, &[0.0], 11.0),
        span("d", 96.26, 700.0, &[5.36], 11.0),
        span("\u{0323}", 101.62, 700.5, &[0.0], 11.0),
        span("ala", 101.62, 700.0, &[4.8, 2.7, 4.8], 11.0),
    ];
    attach_separately_drawn_accents(&mut spans);
    assert_eq!(spans.len(), 3);
    assert_eq!(spans[0].text, "Ma\u{1E47}");
    assert_eq!(spans[1].text, "\u{1E0D}");
    assert_eq!(spans[2].text, "ala");
}

#[test]
fn test_accent_drawn_before_its_letter_goes_on_the_letter() {
    let mut spans = vec![
        span("Let ", 100.0, 700.0, &[8.0, 6.7, 3.3, 3.3], 12.0),
        span("\u{02C6}", 123.7, 703.0, &[4.0], 12.0),
        span("D", 121.3, 700.0, &[8.7], 12.0),
    ];
    let raised_end = attach_separately_drawn_accents(&mut spans);
    assert_eq!(spans.len(), 2);
    assert_eq!(spans[1].text, "D\u{0302}");
    assert_eq!(spans[1].char_widths, vec![8.7, 0.0]);
    assert_eq!(raised_end, vec![false, true], "the D ends its run, hat on it");
}

/// An accent set on a letter it has no precomposed form with stays beside
/// it as a combining mark, and the letter's run then carries no origins;
/// one folded into its letter keeps the letter's origin. Given the
/// letter's, the kept mark's box opened before the letter's and the text
/// put the mark first.
#[test]
fn test_an_accent_kept_beside_its_letter_leaves_its_run_without_origins() {
    for (letter, folded) in [("D", None), ("e", Some("\u{00EA}"))] {
        let mut base = span(letter, 121.3, 700.0, &[8.7], 12.0);
        base.char_x_offsets = vec![121.3];
        let mut spans = vec![
            span("Let ", 100.0, 700.0, &[8.0, 6.7, 3.3, 3.3], 12.0),
            span("\u{02C6}", 123.7, 703.0, &[4.0], 12.0),
            base,
        ];
        attach_separately_drawn_accents(&mut spans);
        let run = &spans[1];
        match folded {
            Some(text) => {
                assert_eq!(run.text, text);
                assert_eq!(run.char_x_offsets, vec![121.3]);
            },
            None => {
                assert_eq!(run.text, "D\u{0302}");
                assert!(run.char_x_offsets.is_empty(), "{:?}", run.char_x_offsets);
            },
        }
    }
}

#[test]
fn test_accent_drawn_after_its_letter_goes_on_the_letter() {
    let mut spans = vec![
        span("Ul", 100.0, 700.0, &[8.7, 2.7], 12.0),
        span("\u{00B4}", 99.0, 703.0, &[4.0], 12.0),
    ];
    // The acute is over the `l`'s neighbour, not the `l`: no pair.
    attach_separately_drawn_accents(&mut spans);
    assert_eq!(spans.len(), 2);
    let mut spans = vec![
        span("U", 100.0, 700.0, &[8.7], 12.0),
        span("\u{00B4}", 102.3, 703.0, &[4.0], 12.0),
    ];
    attach_separately_drawn_accents(&mut spans);
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].text, "\u{00DA}");
    assert_eq!(spans[0].char_widths, vec![8.7]);
}

#[test]
fn test_an_accent_on_a_runs_first_letter_does_not_raise_its_end() {
    // `´` then `Ulfar`: the run ends in `r`, which carries nothing.
    let mut spans = vec![
        span("\u{00B4}", 102.3, 703.0, &[4.0], 12.0),
        span("Ulfar", 100.0, 700.0, &[8.7, 2.7, 3.3, 6.7, 4.0], 12.0),
    ];
    let raised_end = attach_separately_drawn_accents(&mut spans);
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].text, "\u{00DA}lfar");
    assert_eq!(raised_end, vec![false]);
}

#[test]
fn test_an_accent_ending_a_run_goes_on_the_next_runs_letter() {
    // `(\hat\tau`: the hat glued to the `(` before it, the `τ` next.
    let mut spans = vec![
        span("(\u{02C6}", 410.9, 434.6, &[3.9, 5.0], 10.0),
        span("\u{03C4},", 414.7, 434.6, &[4.4, 2.8], 10.0),
    ];
    attach_separately_drawn_accents(&mut spans);
    assert_eq!(spans.len(), 2);
    assert_eq!(spans[0].text, "(");
    assert_eq!(spans[0].char_widths, vec![3.9]);
    assert!((spans[0].bbox.width - 3.9).abs() < 1e-4);
    assert_eq!(spans[1].text, "\u{03C4}\u{0302},");
}

#[test]
fn test_a_mark_already_on_its_letter_stays_there() {
    // The hat goes on the `D`; the `D̂` run then ends in a combining
    // mark, which is on the `D` and not an accent of the `m` after it.
    let mut spans = vec![
        span("\u{02C6}", 102.3, 703.0, &[4.0], 12.0),
        span("D", 100.0, 700.0, &[8.7], 12.0),
        span("ments", 108.7, 700.0, &[10.0, 6.7, 6.7, 3.3, 6.0], 12.0),
    ];
    attach_separately_drawn_accents(&mut spans);
    assert_eq!(spans.len(), 2);
    assert_eq!(spans[0].text, "D\u{0302}");
    assert_eq!(spans[1].text, "ments");
}

#[test]
fn test_ascii_caret_and_minus_are_never_accents() {
    for c in ["^", "~", "\u{2212}", "2"] {
        let mut spans = vec![
            span(c, 102.3, 703.0, &[4.0], 12.0),
            span("y", 100.0, 700.0, &[8.7], 12.0),
        ];
        attach_separately_drawn_accents(&mut spans);
        assert_eq!(spans.len(), 2, "{c:?} is no accent");
    }
}

#[test]
fn test_a_backtick_in_a_monospaced_font_is_no_grave() {
    let mut spans = vec![
        span("`", 102.3, 703.0, &[4.0], 12.0),
        span("y", 100.0, 700.0, &[8.7], 12.0),
    ];
    spans[0].is_monospace = true;
    attach_separately_drawn_accents(&mut spans);
    assert_eq!(spans.len(), 2);
    spans[0].is_monospace = false;
    attach_separately_drawn_accents(&mut spans);
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].text, "\u{1EF3}");
}

#[test]
fn test_an_invisible_accent_is_not_attached() {
    let mut spans = vec![
        span("\u{02C6}", 102.3, 703.0, &[4.0], 12.0),
        span("D", 100.0, 700.0, &[8.7], 12.0),
    ];
    spans[0].render_mode = 3;
    attach_separately_drawn_accents(&mut spans);
    assert_eq!(spans.len(), 2);
}

#[test]
fn test_two_accents_on_one_letter_both_attach() {
    // Vietnamese `ế` drawn as `e`, then a circumflex, then an acute.
    let mut spans = vec![
        span("e", 100.0, 700.0, &[6.7], 12.0),
        span("\u{02C6}", 101.4, 700.0, &[4.0], 12.0),
        span("\u{00B4}", 101.4, 702.0, &[4.0], 12.0),
    ];
    attach_separately_drawn_accents(&mut spans);
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].text, "\u{1EBF}");
    assert_eq!(spans[0].char_widths, vec![6.7]);
}
