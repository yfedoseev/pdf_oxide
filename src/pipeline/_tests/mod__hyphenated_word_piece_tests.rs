use super::*;
use crate::geometry::Rect;

fn at(text: &str, x: f32, w: f32, y: f32, size: f32) -> TextSpan {
    TextSpan {
        text: text.to_string(),
        bbox: Rect::new(x, y, w, size),
        font_size: size,
        ..TextSpan::default()
    }
}

/// A subscript drawn inside the extent of a wide run that ends by
/// hyphenating a word is read before the run, on every surface: the
/// pipeline orders the spans the markdown and HTML converters read.
#[test]
fn test_a_contained_script_is_not_read_between_the_halves_of_a_hyphenated_word() {
    let spans = vec![
        at("above", 108.0, 389.1, 477.1, 10.0),
        at("lineA-", 108.0, 368.5, 466.2, 10.0),
        at("scriptB", 410.5, 4.3, 464.6, 7.0),
        at("lineB", 108.0, 404.1, 455.3, 10.0),
    ];
    let ordered = TextPipeline::new()
        .process(spans, ReadingOrderContext::new())
        .unwrap();
    let order: Vec<&str> = ordered.iter().map(|o| o.span.text.as_str()).collect();
    let at_text = |t: &str| order.iter().position(|s| *s == t).unwrap();
    let (end, script, rest) = (at_text("lineA-"), at_text("scriptB"), at_text("lineB"));
    assert!(
        !(end < script && script < rest),
        "the script is not between the halves of the word: {order:?}"
    );
    let numbers: Vec<usize> = ordered.iter().map(|o| o.reading_order).collect();
    assert_eq!(numbers, (0..ordered.len()).collect::<Vec<_>>());
}

/// A note set small in the margin beside the line that ends a hyphenated
/// word is read after that line, not between the halves of the word.
#[test]
fn test_a_margin_note_between_a_hyphen_and_its_word_is_read_after_the_line() {
    let mut spans = vec![
        at("and its normal form includes sen-", 100.0, 300.0, 500.0, 10.0),
        at("phrase", 30.0, 30.0, 492.0, 7.0),
        at("tence breaking into units", 100.0, 200.0, 488.0, 10.0),
        at("splitting", 30.0, 40.0, 484.0, 7.0),
        at("using cues like stops", 100.0, 180.0, 476.0, 10.0),
    ];
    assert!(read_a_wrapped_words_end_before_notes(&mut spans, |s| s));
    let order: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(order[1], "tence breaking into units", "{order:?}");
    assert_eq!(order[2], "phrase", "{order:?}");
}

/// A run of the hyphen's size starting with a capital, or no run of
/// another size between, moves nothing.
#[test]
fn test_a_wrap_with_nothing_between_or_a_capital_next_moves_nothing() {
    let mut spans = vec![
        at("a word cut by a line end-", 100.0, 300.0, 500.0, 10.0),
        at("note", 30.0, 30.0, 492.0, 7.0),
        at("Next sentence opens", 100.0, 200.0, 488.0, 10.0),
    ];
    assert!(!read_a_wrapped_words_end_before_notes(&mut spans, |s| s));
    let mut spans = vec![
        at("a word cut by a line end-", 100.0, 300.0, 500.0, 10.0),
        at("ing goes on here", 100.0, 200.0, 488.0, 10.0),
    ];
    assert!(!read_a_wrapped_words_end_before_notes(&mut spans, |s| s));
}

/// A ruled line drawn as a run of dashes is not a word cut at a line end:
/// a small piece inside it keeps its place.
#[test]
fn test_a_run_of_dashes_is_not_taken_for_a_hyphenated_word() {
    let mut spans = vec![
        at("--------", 108.0, 200.0, 466.2, 10.0),
        at("scriptB", 150.0, 4.3, 464.6, 7.0),
    ];
    let moved = keep_contained_scripts_out_of_hyphenated_words(&mut spans, |s| s);
    assert!(!moved);
    assert_eq!(spans[0].text, "--------");
}

/// A line set beside a drop cap shares a span with the initial, whose size is
/// the run's. It is a whole line, not a script of that run, so the lines keep
/// their order.
#[test]
fn test_lines_beside_a_drop_cap_are_not_taken_for_scripts_of_its_run() {
    let mut spans = vec![
        at("The quiet art of slow read-", 42.0, 130.2, 377.0, 60.0),
        at("ing and calm study lets us", 82.0, 93.2, 366.0, 9.0),
        at("see a little further into", 82.0, 79.5, 355.0, 9.0),
        at("the minds of others", 82.0, 69.2, 344.0, 9.0),
    ];
    let moved = keep_contained_scripts_out_of_hyphenated_words(&mut spans, |s| s);
    assert!(!moved);
    let order: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(order[2], "see a little further into", "{order:?}");
}
