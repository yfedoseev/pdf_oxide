use super::*;
use crate::html_css::css::Color;

fn text(s: &str) -> InlineItem {
    InlineItem::Text {
        text: s.to_string(),
        char_width_px: 10.0,
        line_height_px: 16.0,
        color: Color::BLACK,
        font_size_px: 12.0,
    }
}

fn count_glyph_runs(line: &LineBox) -> usize {
    line.fragments
        .iter()
        .filter(|f| matches!(f, LineFragment::GlyphRun { .. }))
        .count()
}

fn line_text(line: &LineBox) -> String {
    line.fragments
        .iter()
        .filter_map(|f| match f {
            LineFragment::GlyphRun { text, .. } => Some(text.clone()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("")
}

#[test]
fn single_line_fits() {
    // "hello world" at 10px/char = 110px — fits in 300.
    let lines =
        layout_paragraph(&[text("hello world")], 300.0, TextAlign::Left, WhiteSpace::Normal);
    assert_eq!(lines.len(), 1);
    assert!(line_text(&lines[0]).contains("hello"));
}

#[test]
fn wraps_to_multiple_lines() {
    // Long text in a narrow box.
    let lines = layout_paragraph(
        &[text("the quick brown fox jumps over the lazy dog")],
        100.0, // 10 chars per line max
        TextAlign::Left,
        WhiteSpace::Normal,
    );
    assert!(lines.len() > 1);
}

#[test]
fn whitespace_collapsed_in_normal_mode() {
    let lines = layout_paragraph(
        &[text("   hello\t\nworld   ")],
        300.0,
        TextAlign::Left,
        WhiteSpace::Normal,
    );
    let s = line_text(&lines[0]);
    // Multiple whitespace collapses to single spaces; leading/
    // trailing remain in the source string per CSS (collapsed by
    // the parent block).
    assert!(s.contains("hello world"));
}

#[test]
fn pre_preserves_newlines() {
    let lines =
        layout_paragraph(&[text("line one\nline two")], 300.0, TextAlign::Left, WhiteSpace::Pre);
    assert!(lines.len() >= 2);
}

#[test]
fn nowrap_keeps_one_line() {
    let lines = layout_paragraph(
        &[text("one two three four five six seven eight")],
        50.0, // narrower than even one word
        TextAlign::Left,
        WhiteSpace::Nowrap,
    );
    assert_eq!(lines.len(), 1);
}

#[test]
fn hard_break_starts_new_line() {
    let lines = layout_paragraph(
        &[text("before"), InlineItem::HardBreak, text("after")],
        300.0,
        TextAlign::Left,
        WhiteSpace::Normal,
    );
    assert!(lines.len() >= 2);
    assert!(line_text(&lines[0]).contains("before"));
    assert!(line_text(&lines[1]).contains("after"));
}

#[test]
fn align_right_shifts_fragments() {
    let lines = layout_paragraph(&[text("hi")], 300.0, TextAlign::Right, WhiteSpace::Normal);
    let f = &lines[0].fragments[0];
    if let LineFragment::GlyphRun { x, .. } = f {
        assert!(*x > 250.0, "expected right-aligned x near 280, got {x}");
    } else {
        panic!()
    }
}

#[test]
fn align_center_shifts_to_middle() {
    let lines = layout_paragraph(&[text("hi")], 300.0, TextAlign::Center, WhiteSpace::Normal);
    let f = &lines[0].fragments[0];
    if let LineFragment::GlyphRun { x, .. } = f {
        // 300 - 20 = 280; center / 2 = 140
        assert!((x - 140.0).abs() < 1.0, "got {x}");
    } else {
        panic!()
    }
}

#[test]
fn justify_distributes_extra_across_spaces() {
    // 4 words → 3 spaces. Extra = 300 - 4*10*4 - 3*10 = 110 (or
    // similar). Each space grows by ~36.
    let lines = layout_paragraph(&[text("a b c d")], 300.0, TextAlign::Justify, WhiteSpace::Normal);
    // The line should consume the full available width (or close).
    assert!((lines[0].content_width - 300.0).abs() < 1.0);
}

#[test]
fn atom_inline_block_in_text_run() {
    let items = vec![
        text("before "),
        InlineItem::Atom {
            width: 50.0,
            height: 50.0,
            baseline: Some(45.0),
        },
        text(" after"),
    ];
    let lines = layout_paragraph(&items, 400.0, TextAlign::Left, WhiteSpace::Normal);
    assert_eq!(lines.len(), 1);
    let atoms: Vec<_> = lines[0]
        .fragments
        .iter()
        .filter(|f| matches!(f, LineFragment::Atom { .. }))
        .collect();
    assert_eq!(atoms.len(), 1);
}

#[test]
fn line_height_takes_max_of_items() {
    let mut big = text("BIG");
    if let InlineItem::Text { line_height_px, .. } = &mut big {
        *line_height_px = 32.0;
    }
    let lines = layout_paragraph(&[big, text("small")], 300.0, TextAlign::Left, WhiteSpace::Normal);
    assert_eq!(lines[0].height, 32.0);
}
