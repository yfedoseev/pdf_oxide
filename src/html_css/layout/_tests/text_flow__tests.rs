use super::*;

/// Every character is 10 px wide, a space 4 px: unlike the old
/// fixed-width formatter, widths differ by character.
fn measure(_: BoxId, text: &str, _: f32) -> f32 {
    text.chars()
        .map(|c| if c == ' ' { 4.0 } else { 10.0 })
        .sum()
}

fn run(text: &str) -> FlowItem {
    FlowItem::Run(FlowRun::new(7, text, 10.0, 12.0))
}

fn texts(lines: &[FlowLine]) -> Vec<String> {
    lines
        .iter()
        .map(|l| l.pieces.iter().map(|p| p.text.as_str()).collect::<String>())
        .collect()
}

#[test]
fn a_paragraph_wraps_at_the_width_with_the_widths_it_is_given() {
    // "aaa bbb ccc": words of 30 px and spaces of 4 px. Two fit in 70 px.
    let lines = flow_text(
        &[run("aaa bbb ccc")],
        70.0,
        TextAlign::Left,
        WhiteSpace::Normal,
        false,
        &measure,
    );
    assert_eq!(texts(&lines), vec!["aaa bbb", "ccc"]);
    assert_eq!(lines[1].y, 12.0);
}

#[test]
fn trailing_spaces_neither_count_nor_show() {
    let lines = flow_text(
        &[run("aaa   bbb ")],
        1000.0,
        TextAlign::Right,
        WhiteSpace::Normal,
        false,
        &measure,
    );
    assert_eq!(texts(&lines), vec!["aaa bbb"]);
    // Right aligned: the line ends at the content box's right edge, not
    // a space beyond it.
    let piece = &lines[0].pieces[0];
    assert!((piece.x + piece.width - 1000.0).abs() < 1e-3, "{piece:?}");
}

#[test]
fn the_last_line_and_a_line_ended_by_a_break_are_not_justified() {
    let items = [
        run("aa bb cc dd"),
        FlowItem::line_break(7, 10.0, 12.0),
        run("ee ff"),
    ];
    let lines = flow_text(&items, 50.0, TextAlign::Justify, WhiteSpace::Normal, false, &measure);
    let last = lines.last().unwrap();
    assert_eq!(texts(std::slice::from_ref(last)), vec!["ee ff"]);
    assert!(last.width < 50.0, "the last line keeps its natural width");
    // The first line wrapped (not ended by a break), so it fills the width.
    assert_eq!(lines[0].width, 50.0);
    let line_ending_in_break = lines
        .iter()
        .find(|l| l.pieces.iter().any(|p| p.text.starts_with("cc")))
        .unwrap();
    assert!(line_ending_in_break.width < 50.0);
}

#[test]
fn white_space_pre_keeps_spaces_and_newlines_and_does_not_wrap() {
    let lines =
        flow_text(&[run("a  b\n  c")], 10.0, TextAlign::Left, WhiteSpace::Pre, false, &measure);
    assert_eq!(texts(&lines), vec!["a  b", "  c"]);
}

#[test]
fn nowrap_collapses_but_stays_on_one_line() {
    let lines = flow_text(
        &[run("one   two three")],
        5.0,
        TextAlign::Left,
        WhiteSpace::Nowrap,
        false,
        &measure,
    );
    assert_eq!(texts(&lines), vec!["one two three"]);
}

#[test]
fn min_content_puts_each_word_on_its_own_line() {
    let lines = flow_text(
        &[run("aaa bbbbb cc")],
        0.0,
        TextAlign::Left,
        WhiteSpace::Normal,
        false,
        &measure,
    );
    assert_eq!(texts(&lines), vec!["aaa", "bbbbb", "cc"]);
    assert_eq!(widest(&lines), 50.0);
}

#[test]
fn centre_and_start_in_a_right_to_left_paragraph() {
    let centred =
        flow_text(&[run("ab")], 100.0, TextAlign::Center, WhiteSpace::Normal, false, &measure);
    assert!((centred[0].pieces[0].x - 40.0).abs() < 1e-3);
    let start_rtl =
        flow_text(&[run("ab")], 100.0, TextAlign::Start, WhiteSpace::Normal, true, &measure);
    assert!((start_rtl[0].pieces[0].x - 80.0).abs() < 1e-3);
}

#[test]
fn a_break_makes_an_empty_line_and_a_space_before_it_is_dropped() {
    let items = [
        run("a "),
        FlowItem::line_break(7, 10.0, 12.0),
        FlowItem::line_break(7, 10.0, 12.0),
        run("b"),
    ];
    let lines = flow_text(&items, 100.0, TextAlign::Left, WhiteSpace::Normal, false, &measure);
    assert_eq!(texts(&lines), vec!["a", "", "b"]);
}

#[test]
fn pieces_of_two_runs_keep_their_sources() {
    let items = [
        run("hello "),
        FlowItem::Run(FlowRun::new(9, "world", 20.0, 24.0)),
    ];
    let lines = flow_text(&items, 1000.0, TextAlign::Left, WhiteSpace::Normal, false, &measure);
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0].pieces.len(), 2);
    assert_eq!(lines[0].pieces[1].source, 9);
    assert_eq!(lines[0].height, 24.0);
}

fn piece_of(text: String) -> FlowPiece {
    FlowPiece {
        source: 7,
        text,
        x: 0.0,
        width: 0.0,
        font_size_px: 10.0,
        item: 0,
    }
}

#[test]
fn a_phrase_in_the_other_direction_is_a_piece_of_its_own() {
    let parts = split_by_direction(vec![piece_of("\u{5d0}\u{5d1} red green \u{5d2}".into())]);
    let texts: Vec<&str> = parts.iter().map(|p| p.text.as_str()).collect();
    assert_eq!(texts, vec!["\u{5d0}\u{5d1} ", "red green ", "\u{5d2}"]);
    // A line of one direction is not split.
    assert_eq!(split_by_direction(vec![piece_of("red green".into())]).len(), 1);
}

#[test]
fn a_line_alternating_direction_at_every_character_is_split_in_linear_time() {
    let alternating = |n: usize| -> String {
        (0..n)
            .map(|i| if i % 2 == 0 { '\u{5d0}' } else { 'a' })
            .collect()
    };
    let time = |n: usize| {
        let started = crate::test_clock::thread_cpu();
        let parts = split_by_direction(vec![piece_of(alternating(n))]);
        assert!(parts.len() <= MAX_DIRECTION_PIECES);
        // Nothing is lost.
        assert_eq!(parts.iter().map(|p| p.text.chars().count()).sum::<usize>(), n);
        crate::test_clock::thread_cpu().saturating_sub(started)
    };
    let small = time(25_000).min(time(25_000));
    let large = time(100_000);
    assert!(large.as_secs_f64() < small.as_secs_f64() * 9.0 + 0.5, "{small:?} {large:?}");
}

#[test]
fn a_line_with_only_a_break_is_one_line_tall() {
    let lines = flow_text(
        &[FlowItem::line_break(7, 10.0, 12.0)],
        100.0,
        TextAlign::Left,
        WhiteSpace::Normal,
        false,
        &measure,
    );
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0].height, 12.0);
}

#[test]
fn only_spaces_tabs_and_segment_breaks_collapse() {
    // U+3000 and U+202F are characters: they are kept, not folded into one
    // breakable space.
    let lines = flow_text(
        &[run("a\u{3000}\u{3000}b\u{202f}c  d")],
        1000.0,
        TextAlign::Left,
        WhiteSpace::Normal,
        false,
        &measure,
    );
    assert_eq!(texts(&lines), vec!["a\u{3000}\u{3000}b\u{202f}c d"]);
}

#[test]
fn a_soft_hyphen_has_no_width_and_shows_only_where_the_line_breaks() {
    // "ab\u{ad}cd" at 40 px: the word is 40 px, so it fits whole with no
    // hyphen painted; at 25 px it breaks at the soft hyphen and ends with one.
    let whole =
        flow_text(&[run("ab\u{ad}cd")], 40.0, TextAlign::Left, WhiteSpace::Normal, false, &measure);
    assert_eq!(texts(&whole), vec!["abcd"]);
    assert_eq!(widest(&whole), 40.0);
    let broken =
        flow_text(&[run("ab\u{ad}cd")], 25.0, TextAlign::Left, WhiteSpace::Normal, false, &measure);
    assert_eq!(texts(&broken), vec!["ab-", "cd"]);
}

#[test]
fn an_english_phrase_in_a_justified_right_to_left_line_keeps_its_order() {
    // Hebrew words, an English phrase, a Hebrew word; wide enough to justify
    // across two lines.
    let text = "\u{5d0}\u{5d1} red green blue \u{5d2}\u{5d3} \u{5d4}\u{5d5} \u{5d6}\u{5d7}";
    let lines =
        flow_text(&[run(text)], 90.0, TextAlign::Justify, WhiteSpace::Normal, true, &measure);
    for line in &lines {
        let shown: String = line.pieces.iter().map(|p| p.text.as_str()).collect();
        if let Some(at) = shown.find("red") {
            let phrase = &shown[at..];
            let order = ["red", "green", "blue"];
            let found: Vec<usize> = order.iter().filter_map(|w| phrase.find(w)).collect();
            assert!(found.windows(2).all(|w| w[0] < w[1]), "{shown:?}");
        }
    }
}

#[test]
fn a_long_text_flows_in_linear_time() {
    let words = vec!["word"; 50_000].join(" ");
    let started = crate::test_clock::thread_cpu();
    let lines =
        flow_text(&[run(&words)], 300.0, TextAlign::Justify, WhiteSpace::Normal, false, &measure);
    assert!(lines.len() > 1000);
    assert!(
        crate::test_clock::thread_cpu()
            .saturating_sub(started)
            .as_secs()
            < 10
    );
}

#[test]
fn test_a_soft_hyphen_whose_hyphen_does_not_fit_breaks_the_line_before_the_word() {
    // "xx aaaa" is 64 px; at 70 px "xx aaaa-" (74 px) does not fit, so the
    // line breaks after "xx" and the word breaks at its soft hyphen on the
    // next line.
    let lines = flow_text(
        &[run("xx aaaa\u{ad}bbbbbbb")],
        70.0,
        TextAlign::Left,
        WhiteSpace::Normal,
        false,
        &measure,
    );
    assert_eq!(texts(&lines), vec!["xx", "aaaa-", "bbbbbbb"]);
    assert!(lines.iter().all(|l| l.width <= 70.0 + 1e-3), "{lines:?}");
}

#[test]
fn test_a_soft_hyphen_whose_hyphen_fits_breaks_there() {
    let lines = flow_text(
        &[run("xx aaaa\u{ad}bbbbbbb")],
        90.0,
        TextAlign::Left,
        WhiteSpace::Normal,
        false,
        &measure,
    );
    assert_eq!(texts(&lines), vec!["xx aaaa-", "bbbbbbb"]);
}

#[test]
fn test_an_atomic_inline_takes_its_width_and_sits_on_the_baseline() {
    let items = [
        run("ab "),
        FlowItem::atomic(3, 30.0, 40.0, 40.0),
        run(" cd"),
    ];
    let lines = flow_text(&items, 1000.0, TextAlign::Left, WhiteSpace::Normal, false, &measure);
    assert_eq!(lines.len(), 1);
    let line = &lines[0];
    let boxed = line
        .pieces
        .iter()
        .find(|p| p.source == 3)
        .expect("the box is a piece");
    assert_eq!(boxed.x, 24.0);
    assert_eq!(boxed.width, 30.0);
    let after = line.pieces.iter().find(|p| p.text.contains("cd")).unwrap();
    assert_eq!(after.x, 54.0);
    // Text: ascent 9, descent 3; the box: ascent 40, descent 0.
    assert_eq!(line.baseline, 40.0);
    assert_eq!(line.height, 43.0);
}

#[test]
fn test_a_line_may_break_before_and_after_an_atomic_inline() {
    let items = [
        run("aaa"),
        FlowItem::atomic(3, 30.0, 10.0, 10.0),
        run("bbb"),
    ];
    let lines = flow_text(&items, 40.0, TextAlign::Left, WhiteSpace::Normal, false, &measure);
    assert_eq!(lines.len(), 3, "{lines:?}");
}

#[test]
fn test_the_edges_of_an_inline_box_take_room_but_are_no_break() {
    let items = [
        run("aa "),
        FlowItem::edge(4, 6.0, true),
        FlowItem::Run(FlowRun::new(5, "bb", 10.0, 12.0)),
        FlowItem::edge(4, 6.0, false),
        run(" cc"),
    ];
    let lines = flow_text(&items, 1000.0, TextAlign::Left, WhiteSpace::Normal, false, &measure);
    let bb = lines[0].pieces.iter().find(|p| p.text == "bb").unwrap();
    assert_eq!(bb.x, 24.0 + 6.0);
    let cc = lines[0]
        .pieces
        .iter()
        .find(|p| p.text.contains("cc"))
        .unwrap();
    assert_eq!(cc.x, 24.0 + 6.0 + 20.0 + 6.0);
    // At 30 px the line breaks after "aa ", and the start edge goes with "bb".
    let narrow = flow_text(&items, 30.0, TextAlign::Left, WhiteSpace::Normal, false, &measure);
    let first: Vec<usize> = narrow[0].pieces.iter().map(|p| p.item).collect();
    assert_eq!(first, vec![0], "{narrow:?}");
    assert_eq!(narrow[1].pieces[0].item, 1, "{narrow:?}");
}

#[test]
fn test_lines_beside_a_float_are_shortened_and_return_to_full_width_below_it() {
    let float = [Exclusion {
        top: 0.0,
        bottom: 24.0,
        left: 50.0,
        right: 0.0,
    }];
    let lines = flow_text_with(
        &[run("aaa bbb ccc ddd eee fff")],
        100.0,
        TextAlign::Left,
        WhiteSpace::Normal,
        false,
        &measure,
        FlowOptions {
            strut: None,
            exclusions: &float,
        },
    );
    assert_eq!(lines[0].pieces[0].x, 50.0, "beside the float: {lines:?}");
    assert_eq!(texts(&lines[..2]), vec!["aaa", "bbb"]);
    assert_eq!(lines[2].y, 24.0);
    assert_eq!(lines[2].pieces[0].x, 0.0, "below it: {lines:?}");
    assert_eq!(texts(&lines[2..]), vec!["ccc ddd eee", "fff"]);
}

#[test]
fn test_a_word_too_wide_beside_a_float_moves_down_below_it() {
    let float = [Exclusion {
        top: 0.0,
        bottom: 30.0,
        left: 0.0,
        right: 80.0,
    }];
    let lines = flow_text_with(
        &[run("aaaaa")],
        100.0,
        TextAlign::Left,
        WhiteSpace::Normal,
        false,
        &measure,
        FlowOptions {
            strut: None,
            exclusions: &float,
        },
    );
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0].y, 30.0);
}

#[test]
fn test_the_strut_makes_a_line_of_smaller_text_as_tall_as_the_block() {
    let lines = flow_text_with(
        &[run("ab")],
        100.0,
        TextAlign::Left,
        WhiteSpace::Normal,
        false,
        &measure,
        FlowOptions {
            strut: Some((20.0, 24.0)),
            exclusions: &[],
        },
    );
    assert_eq!(lines[0].height, 24.0);
    assert_eq!(lines[0].baseline, 18.0);
}

#[test]
fn test_a_space_at_the_end_of_an_inline_box_hangs_at_the_end_of_a_justified_line() {
    // "aaaa <b>bbbb </b>cccc": the line breaks after "bbbb ", whose space
    // is inside the box; it hangs, so the justified line ends flush at the
    // width and the space before the break is not widened.
    let items = [
        run("aaaa "),
        FlowItem::edge(4, 0.0, true),
        FlowItem::Run(FlowRun::new(5, "bbbb ", 10.0, 12.0)),
        FlowItem::edge(4, 0.0, false),
        run("cccc dddd"),
    ];
    let lines = flow_text(&items, 90.0, TextAlign::Justify, WhiteSpace::Normal, false, &measure);
    assert_eq!(texts(&lines[..1]), vec!["aaaa bbbb"], "{lines:?}");
    let last = lines[0]
        .pieces
        .iter()
        .rev()
        .find(|p| !p.text.is_empty())
        .unwrap();
    assert!((last.x + last.width - 90.0).abs() < 1e-3, "{lines:?}");
    // Right aligned, the line ends at the edge, not a space before it.
    let right = flow_text(&items, 90.0, TextAlign::Right, WhiteSpace::Normal, false, &measure);
    let last = right[0]
        .pieces
        .iter()
        .rev()
        .find(|p| !p.text.is_empty())
        .unwrap();
    assert!((last.x + last.width - 90.0).abs() < 1e-3, "{right:?}");
}

#[test]
fn test_a_soft_hyphen_at_the_end_of_an_inline_box_shows_where_the_line_breaks() {
    let items = [
        run("xx "),
        FlowItem::edge(4, 0.0, true),
        FlowItem::Run(FlowRun::new(5, "aaaa\u{ad}", 10.0, 12.0)),
        FlowItem::edge(4, 0.0, false),
        run("bbbbbbb"),
    ];
    let lines = flow_text(&items, 70.0, TextAlign::Left, WhiteSpace::Normal, false, &measure);
    assert_eq!(texts(&lines), vec!["xx", "aaaa-", "bbbbbbb"], "{lines:?}");
}
