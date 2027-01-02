use super::*;

fn span(text: &str, past_pen: &[f32]) -> TextSpan {
    TextSpan {
        text: text.to_string(),
        past_pen: past_pen.iter().map(|&x| glyph(x)).collect(),
        ..TextSpan::default()
    }
}

fn glyph(x: f32) -> Rect {
    Rect::new(x, 100.0, 7.0, 12.0)
}

/// Each box goes to the character that begins where it does.
#[test]
fn test_a_box_past_the_pen_is_the_character_s_that_begins_there() {
    let origins = [10.0, 17.0, 24.0, 24.0];
    let of = |text: &str, past_pen: &[f32]| span(text, past_pen).past_pen_of(&origins);
    assert_eq!(of("abcd", &[]), []);
    assert_eq!(of("abcd", &[17.0, 10.01]), [(0, glyph(10.01)), (1, glyph(17.0))]);
    // Two that begin in one place: the first, then the other.
    assert_eq!(of("abcd", &[24.0]), [(2, glyph(24.0))]);
    assert_eq!(of("abcd", &[24.0, 24.0]), [(2, glyph(24.0)), (3, glyph(24.0))]);
    // A mark without a width stands before the letter that has the box.
    assert_eq!(of("ab\u{0E48}d", &[24.0]), [(3, glyph(24.0))]);
    // None begins there: the nearest.
    assert_eq!(of("abcd", &[19.0, 90.0]), [(1, glyph(19.0)), (3, glyph(90.0))]);
    assert_eq!(of("abcd", &[f32::NAN]).len(), 1);
}

/// Each piece of a run takes its own boxes without a look at those of the others.
#[test]
fn test_the_boxes_of_many_pieces_are_given_out_in_proportion() {
    let boxes: Vec<_> = (0..200_000).map(|of| (of, glyph(of as f32))).collect();
    assert_eq!(of_glyphs(&boxes[..9], 2..4), [glyph(2.0), glyph(3.0)]);
    let began = crate::test_clock::thread_cpu();
    let given: usize = (0..boxes.len())
        .map(|of| of_glyphs(&boxes, of..of + 1).len())
        .sum();
    assert_eq!(given, boxes.len());
    assert!(crate::test_clock::thread_cpu() - began < std::time::Duration::from_secs(5));
}

/// The boxes a run already covers are not told again, whichever way it goes.
#[test]
fn test_only_boxes_outside_the_run_are_past_its_end() {
    let past = |bbox: Rect, angle: f32, wmode: u8, glyphs: &[Rect]| {
        let run = TextSpan {
            bbox,
            rotation_degrees: angle,
            wmode,
            past_pen: glyphs.to_vec(),
            ..TextSpan::default()
        };
        run.boxes_past_the_end()
    };
    let (inner, last) = (glyph(103.0), glyph(117.0));
    assert_eq!(past(Rect::new(100.0, 100.0, 20.0, 12.0), 0.0, 0, &[inner, last]), [last]);
    // Set with a negative size: the box goes back from where it begins.
    let back = |x: f32| Rect::new(x, 112.0, -7.0, -12.0);
    let glyphs = [back(117.0), back(103.0)];
    assert_eq!(past(Rect::new(120.0, 112.0, -20.0, -12.0), 0.0, 0, &glyphs), [back(103.0)]);
    // Up the page: the box lies along the line from where the run begins.
    let (inner, last) = (Rect::new(100.0, 103.0, 7.0, 12.0), Rect::new(100.0, 117.0, 7.0, 12.0));
    assert_eq!(past(Rect::new(100.0, 100.0, 20.0, 12.0), 90.0, 0, &[inner, last]), [last]);
    // Vertical writing is not laid along the line, turned or not.
    let (inner, last) = (Rect::new(100.0, 110.0, 12.0, 7.0), Rect::new(100.0, 95.0, 12.0, 7.0));
    let run = Rect::new(100.0, 100.0, 12.0, 20.0);
    assert_eq!(past(run, 0.0, 1, &[inner, last]), [last]);
    assert_eq!(past(run, 180.0, 1, &[inner, last]), [last]);
}
