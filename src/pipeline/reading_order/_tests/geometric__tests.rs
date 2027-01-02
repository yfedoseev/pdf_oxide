use super::*;

use crate::geometry::Rect;
use crate::layout::{Color, FontWeight};

fn make_span(text: &str, x: f32, y: f32) -> TextSpan {
    TextSpan {
        provenance: None,
        snap_shift: 0.0,
        drawn_parts: Vec::new(),
        past_pen: Vec::new(),
        text_rise: 0.0,
        artifact_type: None,
        text: text.to_string(),
        bbox: Rect::new(x, y, 50.0, 12.0),
        font_name: "Test".to_string(),
        font_size: 12.0,
        font_weight: FontWeight::Normal,
        is_italic: false,
        is_monospace: false,
        color: Color::black(),
        mcid: None,
        mcid_scope: None,
        sequence: 0,
        bdc_seq: 0,
        offset_semantic: false,
        split_boundary_before: false,
        char_spacing: 0.0,
        word_spacing: 0.0,
        horizontal_scaling: 100.0,
        primary_detected: false,
        char_widths: vec![],
        char_x_offsets: Vec::new(),
        heading_level: None,
        rotation_degrees: 0.0,
        bidi_settled: false,
        wmode: 0,
        rtl_draw_logical: false,
        visual_order: false,
        mirrored: false,
        page_rotation_applied: 0,
        render_mode: 0,
        replacement_text: false,
        caps: Default::default(),
        clipped: false,
        font_key: 0,
    }
}

#[test]
fn test_single_column() {
    let spans = vec![
        make_span("Line 3", 50.0, 50.0),
        make_span("Line 1", 50.0, 100.0),
        make_span("Line 2", 50.0, 75.0),
    ];

    let strategy = GeometricStrategy::new();
    let context = ReadingOrderContext::new();
    let ordered = strategy.apply(spans, &context).unwrap();

    assert_eq!(ordered[0].span.text, "Line 1");
    assert_eq!(ordered[1].span.text, "Line 2");
    assert_eq!(ordered[2].span.text, "Line 3");
}

/// Two columns of two lines each, the lines four ems apart: no paragraph
/// is set so loose, so they are rows (a form's labels and values), read
/// row by row: same-y items together left to right, then the next row.
#[test]
fn test_two_columns_of_lines_far_apart_are_read_row_by_row() {
    let spans = vec![
        make_span("Left 1", 50.0, 100.0),
        make_span("Left 2", 50.0, 50.0),
        make_span("Right 1", 200.0, 100.0),
        make_span("Right 2", 200.0, 50.0),
    ];

    let strategy = GeometricStrategy::new();
    let context = ReadingOrderContext::new();
    let ordered = strategy.apply(spans, &context).unwrap();

    // Top row first (y=100, x=50 then x=200), then bottom row (y=50).
    assert_eq!(ordered[0].span.text, "Left 1");
    assert_eq!(ordered[1].span.text, "Right 1");
    assert_eq!(ordered[2].span.text, "Left 2");
    assert_eq!(ordered[3].span.text, "Right 2");
}

/// The number of pieces a page is read in.
fn pieces(spans: &[TextSpan]) -> usize {
    GeometricStrategy::new().pieces(spans).len()
}

#[test]
fn test_two_and_four_columns_at_a_paragraphs_pitch_are_columns() {
    // Two columns of three lines 1.7 em apart, each line ten ems wide.
    let col = |x: f32, rows: &[f32]| -> Vec<TextSpan> {
        rows.iter()
            .map(|&y| span_at("a column line", x, 110.0, y))
            .collect()
    };
    let mut two_col = col(50.0, &[100.0, 80.0, 60.0]);
    two_col.extend(col(200.0, &[100.0, 80.0, 60.0]));
    assert_eq!(pieces(&two_col), 2, "two columns are read column by column");

    let mut four_col = Vec::new();
    for x in [50.0, 200.0, 350.0, 500.0] {
        four_col.extend(col(x, &[100.0, 80.0]));
    }
    assert_eq!(pieces(&four_col), 4);

    // One row of four runs: no band is a column.
    let mut one_row = Vec::new();
    for x in [50.0, 200.0, 350.0, 500.0] {
        one_row.extend(col(x, &[100.0]));
    }
    assert_eq!(pieces(&one_row), 1, "one row is no columns");
}

/// A list whose markers are runs of their own, and a table of labels and
/// figures, set at a paragraph's pitch: the markers' band and the
/// figures' band are a few ems wide, the labels ragged, so neither is a
/// column and each item is read with its marker, each label with its
/// figure.
#[test]
fn test_a_list_of_markers_and_a_table_of_labels_are_read_row_by_row() {
    let mut list = Vec::new();
    for (k, width) in [300.0, 240.0, 320.0, 280.0].into_iter().enumerate() {
        let y = 700.0 - 15.0 * k as f32;
        list.push(span_at(&format!("{}.", k + 1), 72.0, 10.0, y));
        list.push(span_at(&format!("item {k}"), 96.0, width, y));
    }
    assert_eq!(pieces(&list), 1, "a list is no columns");

    let mut table = Vec::new();
    for (k, width) in [140.0, 60.0, 200.0, 90.0, 120.0].into_iter().enumerate() {
        let y = 700.0 - 15.0 * k as f32;
        table.push(span_at(&format!("label {k}"), 72.0, width, y));
        table.push(span_at(&format!("{k}0.5"), 320.0, 40.0, y));
    }
    assert_eq!(pieces(&table), 1, "a table of labels and figures is no columns");
}

/// A gutter narrower than one em is no gutter; a caller's own gutter
/// width decides instead when given.
#[test]
fn test_a_gutter_is_one_em_wide_unless_the_caller_says_otherwise() {
    let mut spans = Vec::new();
    for i in 0..4 {
        let y = 700.0 - 14.0 * i as f32;
        spans.push(span_at("left", 50.0, 100.0, y));
        spans.push(span_at("right", 158.0, 100.0, y));
    }
    // Eight points apart at 12 pt: one column.
    assert_eq!(pieces(&spans), 1);
    assert_eq!(GeometricStrategy::with_column_gap(6.0).pieces(&spans).len(), 2);
}

/// A right-to-left page's columns are read from its right edge.
#[test]
fn test_a_right_to_left_page_reads_its_rightmost_column_first() {
    let word = |k: u32| -> String {
        (0..3)
            .map(|i| char::from_u32(0x05D0 + (k * 3 + i) % 22).unwrap())
            .collect()
    };
    let mut spans = Vec::new();
    for (col, x) in [50.0, 200.0, 350.0, 500.0].into_iter().enumerate() {
        for row in 0..6 {
            // Each column's first line is indented, as a paragraph's is.
            let indent = if row == 0 { 10.0 } else { 0.0 };
            let y = 300.0 - 14.0 * row as f32;
            spans.push(span_at(&word((col * 6 + row) as u32), x + indent, 100.0, y));
        }
    }
    let ordered = GeometricStrategy::new()
        .apply(spans, &ReadingOrderContext::new())
        .unwrap();
    // The rightmost column's lines come first, the leftmost's last.
    assert_eq!(ordered[0].span.text, word(18));
    assert_eq!(ordered[23].span.text, word(5));
}

#[test]
fn test_single_column_y_gap_does_not_split_under_strict_criterion() {
    // A single x-band with a large y-gap is not partitioned into
    // separate "groups" by the geometric strategy. The
    // strategy is now responsible only for ordering — paragraph / section
    // breaks are derived elsewhere (struct tree on tagged docs, line
    // clustering on untagged). Output is simple top-to-bottom.
    let spans = vec![
        make_span("Header1", 50.0, 700.0),
        make_span("Header2", 50.0, 690.0),
        make_span("Header3", 50.0, 680.0),
        make_span("Content1", 50.0, 280.0),
        make_span("Content2", 50.0, 270.0),
        make_span("Content3", 50.0, 260.0),
    ];

    let strategy = GeometricStrategy::new();
    let context = ReadingOrderContext::new();
    let ordered = strategy.apply(spans, &context).unwrap();

    // Headers come first (higher y), content second.
    assert_eq!(ordered.len(), 6);
    assert_eq!(ordered[0].span.text, "Header1");
    assert_eq!(ordered[5].span.text, "Content3");
}

#[test]
fn test_two_column_form_does_not_trigger_column_aware() {
    // Form-style 2-column label/value layout: 1 gutter, narrower than
    // a column's measure and four ems apart. Must read row by row, each
    // label with its value.
    let spans = vec![
        make_span("Word1", 50.0, 100.0),
        make_span("Word2", 55.0, 100.0),
        make_span("Word3", 60.0, 100.0),
        make_span("Word4", 50.0, 50.0),
        make_span("Word5", 55.0, 50.0),
        // "Right column" — but only 140pt away with a single gutter.
        make_span("RightWord1", 200.0, 100.0),
        make_span("RightWord2", 200.0, 50.0),
    ];

    let strategy = GeometricStrategy::new();
    let context = ReadingOrderContext::new();
    let ordered = strategy.apply(spans, &context).unwrap();

    // Same-y items must be adjacent (row-aware), so RightWord1 (y=100)
    // appears immediately after Word1..Word3 in the y=100 row, not at
    // the very end of the list.
    let pos = |t: &str| ordered.iter().position(|s| s.span.text == t).unwrap();
    assert!(
        pos("RightWord1") < pos("Word4"),
        "RightWord1 (y=100) must precede Word4 (y=50) in row-aware order"
    );
}

// ========================================================================
// A line's continuation point is not a column
// ========================================================================

/// A span at an explicit left edge, width and baseline.
fn span_at(text: &str, x: f32, w: f32, y: f32) -> TextSpan {
    let mut s = make_span(text, x, y);
    s.bbox.width = w;
    s
}

/// A full-measure title drawn as two fragments laid end to end, above two
/// columns of body text.
///
/// The geometry is the one a two-column paper's title page carries and is reproduced in
/// `tests/test_differential_text_surfaces.rs`: the title's second fragment
/// begins at x=253.89, which is where the first fragment's advance ended —
/// a continuation point, not the start of anything.
fn title_above_two_columns() -> Vec<TextSpan> {
    let mut spans = vec![
        span_at("Graph based Path in Tree ", 60.0, 193.89, 700.0),
        span_at("Form Representation for Dynamic", 253.89, 239.25, 700.0),
        span_at("Languages", 60.0, 81.84, 678.0),
    ];
    for (i, (left, right)) in [
        ("Aldenor Bex and Corvath Dume", "Elvarine Fennimore"),
        ("Gord Hallem and Imrie Jarnvick", "Kenth Lorbeq and Mivrent"),
        ("Imrie Norvalle and Oskin", "Pelna and Quell Rendvik"),
    ]
    .iter()
    .enumerate()
    {
        let y = 640.0 - i as f32 * 15.0;
        spans.push(span_at(left, 60.0, 140.0, y));
        spans.push(span_at(right, 330.0, 120.0, y));
    }
    spans
}

/// A column is a place where *lines begin*. One span starting mid-line, at
/// the point where the previous fragment's advance ended, is a
/// continuation — and taking it for a column boundary put the two halves
/// of one title in two different columns, so the converters emitted them
/// far apart and `Representation for Dynamic` was separated from the
/// heading it belongs to.
#[test]
fn test_line_continuation_point_is_not_a_column_boundary() {
    let spans = title_above_two_columns();
    let got = GeometricStrategy::new().pieces(&spans);
    let piece_of = |t: &str| {
        got.iter()
            .position(|p| p.iter().any(|&i| spans[i].text == t))
            .unwrap()
    };
    assert_eq!(
        piece_of("Graph based Path in Tree "),
        piece_of("Form Representation for Dynamic"),
        "253.89 is where the title's first fragment ended, not a column: {got:?}"
    );
    assert_ne!(
        piece_of("Aldenor Bex and Corvath Dume"),
        piece_of("Elvarine Fennimore"),
        "the page has two columns under its title: {got:?}"
    );
}

/// The consequence, on the reading order itself: the title's two fragments
/// must stay adjacent, ahead of the body.
#[test]
fn test_fragmented_title_is_not_split_across_the_columns() {
    let strategy = GeometricStrategy::new();
    let ordered = strategy
        .apply(title_above_two_columns(), &ReadingOrderContext::new())
        .expect("apply");
    let pos = |t: &str| {
        ordered
            .iter()
            .position(|s| s.span.text == t)
            .unwrap_or_else(|| panic!("{t} missing from the reading order"))
    };
    let first = pos("Graph based Path in Tree ");
    let second = pos("Form Representation for Dynamic");
    assert_eq!(
        second,
        first + 1,
        "the title's halves must stay adjacent, got {first} and {second}"
    );
    assert!(
        second < pos("Aldenor Bex and Corvath Dume"),
        "the whole title must precede the body"
    );
    assert_eq!(
        ordered[first].group_id, ordered[second].group_id,
        "the title's halves must share a reading-order group"
    );
}

/// The control that keeps the rule from erasing genuine columns: two
/// columns whose lines each begin at their own left edge still produce two
/// boundaries. Without this, "ignore a lone left edge" could degenerate
/// into "never split a page".
#[test]
fn test_two_real_columns_are_read_in_two_pieces() {
    let mut spans = Vec::new();
    for i in 0..4 {
        let y = 700.0 - i as f32 * 15.0;
        spans.push(span_at("left column line", 60.0, 200.0, y));
        spans.push(span_at("right column line", 330.0, 200.0, y));
    }
    let got = GeometricStrategy::new().pieces(&spans);
    assert_eq!(got.len(), 2, "two real columns: {got:?}");
    assert!(got[0].iter().all(|&i| spans[i].bbox.x < 100.0), "left column first");
}

/// A banner headline across the measure bridges the gutters between four
/// columns beneath it; the page is still columnar.
#[test]
fn test_a_banner_over_four_columns_does_not_hide_their_gutters() {
    let mut spans = vec![span_at(
        "A banner headline across all of the columns",
        40.0,
        520.0,
        740.0,
    )];
    for c in 0..4 {
        for i in 0..6 {
            let y = 700.0 - i as f32 * 12.0;
            spans.push(span_at(&format!("c{c} line {i}"), 40.0 + 135.0 * c as f32, 110.0, y));
        }
    }
    assert_eq!(pieces(&spans), 5, "the banner, then each of the four columns");
}

/// A banner headline over four columns, the last of them a single line
/// (the end of an article): that line fills a column's measure, so it is
/// a column and its gutter counts, as the others' do.
#[test]
fn test_a_one_line_column_under_a_banner_still_counts_as_a_column() {
    let mut spans = vec![span_at(
        "A banner headline across all of the columns",
        40.0,
        520.0,
        740.0,
    )];
    for (c, lines) in [6usize, 6, 6, 1].into_iter().enumerate() {
        for i in 0..lines {
            let y = 700.0 - i as f32 * 12.0;
            spans.push(span_at(&format!("c{c} line {i}"), 40.0 + 135.0 * c as f32, 110.0, y));
        }
    }
    assert_eq!(pieces(&spans), 5, "a one-line column fills its measure");
}

/// A banner over three columns, and a date set half a column wide beyond
/// the last of them: the date is no column, and is read with the last
/// column beside it.
#[test]
fn test_a_date_half_a_column_wide_under_a_banner_is_no_column() {
    let mut spans = vec![span_at(
        "A banner headline across all of the columns",
        40.0,
        520.0,
        740.0,
    )];
    for c in 0..3 {
        for i in 0..6 {
            let y = 700.0 - i as f32 * 12.0;
            spans.push(span_at(&format!("c{c} line {i}"), 40.0 + 135.0 * c as f32, 110.0, y));
        }
    }
    spans.push(span_at("12 March 2026", 445.0, 60.0, 700.0));
    assert_eq!(pieces(&spans), 4, "the banner and three columns; the date is no column");
}

/// A letter whose body lines all run wider than the banner share of the
/// page's text extent, with a few short lines standing in the margins (a
/// heading, a page number, a date, a signature): the short lines are no
/// columns and the page reads top to bottom.
#[test]
fn test_a_letter_with_wide_body_lines_and_short_stray_lines_is_one_column() {
    let mut spans = vec![
        span_at("12 March", 480.0, 60.0, 745.0),
        span_at("Dear Sir", 72.0, 60.0, 730.0),
        span_at("Re: your note", 180.0, 40.0, 715.0),
    ];
    for i in 0..20 {
        let y = 690.0 - i as f32 * 14.0;
        spans.push(span_at(&format!("body line {i}"), 72.0, 468.0, y));
    }
    spans.push(span_at("Yours faithfully", 360.0, 100.0, 380.0));
    spans.push(span_at("3", 290.0, 20.0, 60.0));
    assert_eq!(pieces(&spans), 1, "stray short lines beside wide body lines are not columns");
    let mut expected: Vec<(f32, String)> =
        spans.iter().map(|s| (s.bbox.y, s.text.clone())).collect();
    expected.sort_by(|a, b| b.0.total_cmp(&a.0));
    let ordered = GeometricStrategy::new()
        .apply(spans, &ReadingOrderContext::new())
        .unwrap();
    let got: Vec<&str> = ordered.iter().map(|o| o.span.text.as_str()).collect();
    let want: Vec<&str> = expected.iter().map(|(_, t)| t.as_str()).collect();
    assert_eq!(got, want);
}

/// The other control: a single-column page stays one column, whatever
/// fragments its lines are drawn in.
#[test]
fn test_single_column_of_fragmented_lines_stays_one_column() {
    let mut spans = Vec::new();
    for i in 0..4 {
        let y = 700.0 - i as f32 * 15.0;
        spans.push(span_at("the first fragment of ", 60.0, 120.0, y));
        spans.push(span_at("the second fragment", 180.0, 110.0, y));
    }
    assert_eq!(pieces(&spans), 1, "one column drawn in fragments is still one column");
}

/// Three columns of `lines` lines each under nothing, 12 pt type at a
/// 14 pt pitch from `top`, 110 pt wide, 135 pt apart from `x0`.
fn columns(tag: &str, x0: f32, top: f32, count: usize, lines: usize) -> Vec<TextSpan> {
    let mut spans = Vec::new();
    for c in 0..count {
        for i in 0..lines {
            let y = top - 14.0 * i as f32;
            spans.push(span_at(&format!("{tag}{c}-{i}"), x0 + 135.0 * c as f32, 110.0, y));
        }
    }
    spans
}

fn order_of(spans: Vec<TextSpan>) -> Vec<String> {
    GeometricStrategy::new()
        .apply(spans, &ReadingOrderContext::new())
        .unwrap()
        .into_iter()
        .map(|o| o.span.text)
        .collect()
}

/// A headline over the first two of three columns is read with them,
/// and the third column's own story after.
#[test]
fn test_a_headline_over_two_of_three_columns_is_read_with_those_two() {
    let mut spans = vec![span_at("headline", 40.0, 240.0, 740.0)];
    spans.extend(columns("a", 40.0, 710.0, 2, 8));
    spans.push(span_at("second", 310.0, 80.0, 740.0));
    spans.extend(columns("b", 310.0, 720.0, 1, 10));
    let got = order_of(spans);
    let at = |t: &str| got.iter().position(|s| s == t).unwrap();
    assert_eq!(at("headline"), 0, "{got:?}");
    assert!(at("a0-7") < at("a1-0"), "the first column whole first: {got:?}");
    assert!(at("a1-7") < at("second"), "the lead story before the second: {got:?}");
    assert!(at("second") < at("b0-0"), "{got:?}");
}

/// A banner across the page between two stories: the columns above it,
/// then the banner, then the columns under it.
#[test]
fn test_a_banner_between_two_stories_parts_the_columns() {
    let mut spans = columns("u", 40.0, 740.0, 3, 6);
    spans.push(span_at("banner", 40.0, 380.0, 640.0));
    spans.extend(columns("d", 40.0, 610.0, 3, 6));
    let got = order_of(spans);
    let at = |t: &str| got.iter().position(|s| s == t).unwrap();
    assert!(at("u0-5") < at("u1-0") && at("u2-5") < at("banner"), "{got:?}");
    assert!(at("banner") < at("d0-0") && at("d0-5") < at("d1-0"), "{got:?}");
}
