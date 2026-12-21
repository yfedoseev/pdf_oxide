use super::*;
use crate::elements::PathContent;
use crate::structure::{Table, TableCell, TableRow};

/// A table of four rows and three columns at x 300, 400 and 480, its
/// rows' text 10 high at y 700, 680, 660 and 640: 300..540 across,
/// 640..710 up.
fn table() -> Table {
    let mut t = Table::new();
    for (r, y) in [700.0f32, 680.0, 660.0, 640.0].iter().enumerate() {
        let mut row = TableRow::new(r == 0);
        for x in [300.0f32, 400.0, 480.0] {
            let mut cell = TableCell::new("text".into(), r == 0);
            cell.spans.push(crate::model::TextSpan {
                text: "text".into(),
                font_size: 10.0,
                bbox: crate::geometry::Rect::new(x, *y, 60.0, 10.0),
                ..Default::default()
            });
            row.add_cell(cell);
        }
        t.add_row(row);
    }
    t.bbox = Some(crate::geometry::Rect::new(300.0, 640.0, 240.0, 70.0));
    t
}

/// A rule across the table in the space between two rows, or down it
/// between two columns, stands among its rows.
#[test]
fn test_a_rule_between_rows_or_columns_running_the_table_stands_among_its_rows() {
    let t = table();
    assert!(rules_stand_among_rows(&t, &[PathContent::line(296.0, 695.0, 544.0, 695.0)]));
    assert!(rules_stand_among_rows(&t, &[PathContent::line(380.0, 637.0, 380.0, 713.0)]));
}

/// A rule drawn a stroke beside each row is one rule where its strokes
/// meet: a column rule of row strokes stands among the rows though no
/// stroke runs most of the table's height, and its header rule is cut
/// short.
#[test]
fn test_a_column_rule_drawn_a_stroke_per_row_stands_among_the_rows() {
    let t = table();
    let mut rules: Vec<PathContent> = [637.0f32, 655.5, 675.5, 695.5]
        .iter()
        .map(|&y| PathContent::line(380.0, y, 380.0, y + 18.0))
        .collect();
    rules.push(PathContent::line(296.0, 695.0, 420.0, 695.0));
    assert!(rules_stand_among_rows(&t, &rules));
    assert!(!rules_stand_among_rows(&t, &rules[..1]));
}

/// Rules that do not stand among the rows: around the table, short of
/// its width, through its text, along its side, or running on past it
/// by more than an em — a rule across a page under an abstract, a
/// gutter rule taller than the grid.
#[test]
fn test_a_rule_around_through_or_past_the_table_stands_among_no_rows() {
    let t = table();
    for rule in [
        PathContent::line(300.0, 730.0, 540.0, 730.0),
        PathContent::line(300.0, 630.0, 540.0, 630.0),
        PathContent::line(310.0, 695.0, 360.0, 695.0),
        PathContent::line(300.0, 705.0, 540.0, 705.0),
        PathContent::line(296.0, 640.0, 296.0, 710.0),
        PathContent::line(50.0, 695.0, 560.0, 695.0),
        PathContent::line(380.0, 400.0, 380.0, 760.0),
    ] {
        assert!(!rules_stand_among_rows(&t, &[rule]));
    }
    assert!(!rules_stand_among_rows(&t, &[]));
    assert!(!rules_stand_among_rows(
        &Table::new(),
        &[PathContent::line(305.0, 695.0, 535.0, 695.0)]
    ));
}

/// Two regions of prose read as a grid of two columns, lines 110 wide at
/// x 300 and 430, their text 10 high at y 700, 680, 660 and 640:
/// 300..540 across, 640..710 up.
fn prose_grid() -> Table {
    let mut t = Table::new();
    for (r, y) in [700.0f32, 680.0, 660.0, 640.0].iter().enumerate() {
        let mut row = TableRow::new(false);
        for x in [300.0f32, 430.0] {
            let mut cell = TableCell::new("a line of prose".into(), false);
            cell.spans.push(crate::model::TextSpan {
                text: "a line of prose".into(),
                font_size: 10.0,
                bbox: crate::geometry::Rect::new(x, *y, 110.0, 10.0),
                ..Default::default()
            });
            row.add_cell(cell);
        }
        t.add_row(row);
    }
    t
}

/// One rule of prose set exactly to the grid — a gutter rule as tall as
/// its columns, a rule under an abstract as wide as its text — is no
/// table's: a grid of two columns takes a second rule.
#[test]
fn test_a_lone_rule_the_size_of_a_two_column_prose_grid_stands_among_no_rows() {
    let t = prose_grid();
    assert!(!rules_stand_among_rows(&t, &[PathContent::line(420.0, 640.0, 420.0, 710.0)]));
    assert!(!rules_stand_among_rows(&t, &[PathContent::line(300.0, 695.0, 540.0, 695.0)]));
}

/// A two-column table ruled as booktabs sets it: a rule over its rows,
/// one under its header and one under its last row, all with the same
/// ends, past a ragged last column by more than an em. The rules match,
/// and stand among the rows; the middle rule alone does not.
#[test]
fn test_booktabs_rules_sharing_their_ends_past_a_ragged_column_stand_among_the_rows() {
    let t = prose_grid();
    let rules = [
        PathContent::line(296.0, 714.0, 560.0, 714.0),
        PathContent::line(296.0, 695.0, 560.0, 695.0),
        PathContent::line(296.0, 636.0, 560.0, 636.0),
    ];
    assert!(rules_stand_among_rows(&t, &rules));
    assert!(!rules_stand_among_rows(&t, &rules[1..2]));
}

/// Strokes of one column rule set a fraction of a point apart, as a
/// producer rounds them, are one rule.
#[test]
fn test_strokes_of_one_rule_jittered_across_a_point_are_one_rule() {
    let t = table();
    let rules: Vec<PathContent> = [
        (380.0f32, 637.0f32),
        (380.3, 655.5),
        (380.1, 675.5),
        (380.0, 695.5),
    ]
    .iter()
    .map(|&(x, y)| PathContent::line(x, y, x, y + 18.0))
    .collect();
    assert!(rules_stand_among_rows(&t, &rules));
}

/// A header cell spanning the first two columns: the rule between the
/// second column and the third stands between them, the header's
/// second cell being the third column's.
#[test]
fn test_a_rule_beside_a_spanning_header_cell_stands_between_its_columns() {
    let mut t = Table::new();
    let cell = |x: f32, y: f32, w: f32, span: u32| {
        let mut c = TableCell::new("text".into(), false);
        c.colspan = span;
        c.spans.push(crate::model::TextSpan {
            text: "text".into(),
            font_size: 10.0,
            bbox: crate::geometry::Rect::new(x, y, w, 10.0),
            ..Default::default()
        });
        c
    };
    let mut head = TableRow::new(true);
    head.add_cell(cell(300.0, 700.0, 150.0, 2));
    head.add_cell(cell(480.0, 700.0, 60.0, 1));
    t.add_row(head);
    for y in [680.0f32, 660.0, 640.0] {
        let mut row = TableRow::new(false);
        for x in [300.0f32, 400.0, 480.0] {
            row.add_cell(cell(x, y, 60.0, 1));
        }
        t.add_row(row);
    }
    assert!(rules_stand_among_rows(&t, &[PathContent::line(470.0, 637.0, 470.0, 713.0)]));
}

/// The text fallback of a page: off where the converters ask for no
/// word-level search or one gutter runs the page's height, held to
/// ruled tables on a page read as regions of prose, on elsewhere.
#[test]
fn test_the_text_fallback_is_off_on_a_gutter_page_and_ruled_on_a_region_page() {
    assert_eq!(text_fallback_of(true, Some(300.0), true), TextFallback::Off);
    assert_eq!(text_fallback_of(true, Some(300.0), false), TextFallback::Off);
    assert_eq!(text_fallback_of(false, None, false), TextFallback::Off);
    assert_eq!(text_fallback_of(true, None, true), TextFallback::Ruled);
    assert_eq!(text_fallback_of(true, None, false), TextFallback::On);
}
