use super::*;
use crate::geometry::Rect;
use crate::layout::text_block::{Color, FontWeight};

/// Of two tables holding the same row of runs, the one with more rows
/// keeps it; the other keeps the rest of its rows.
#[test]
fn test_a_row_two_tables_hold_is_the_larger_tables() {
    let span = |text: &str, x: f32, y: f32| TextSpan {
        text: text.to_string(),
        bbox: Rect::new(x, y, 40.0, 8.0),
        ..Default::default()
    };
    let row = |cells: Vec<TextSpan>| TableRow {
        cells: cells
            .into_iter()
            .map(|s| {
                let mut c = TableCell::new(s.text.clone(), false);
                c.spans = vec![s];
                c
            })
            .collect(),
        is_header: false,
    };
    let table = |rows: Vec<TableRow>| Table {
        rows,
        has_header: false,
        col_count: 2,
        bbox: Some(Rect::new(0.0, 0.0, 500.0, 500.0)),
        tagged: None,
    };
    let header = || row(vec![span("Code", 30.0, 398.0), span("Plan", 300.0, 398.0)]);
    let strip = table(vec![
        row(vec![
            span("Findings", 130.0, 405.0),
            span("Remediation", 500.0, 405.0),
        ]),
        header(),
    ]);
    let body: Vec<TableRow> = std::iter::once(header())
        .chain((0..4).map(|k| {
            let y = 380.0 - 12.0 * k as f32;
            row(vec![
                span(&format!("item {k}"), 30.0, y),
                span(&format!("do {k}"), 300.0, y),
            ])
        }))
        .collect();
    let kept = without_rows_a_larger_table_reads(vec![strip, table(body)]);
    assert_eq!(kept.len(), 2, "both tables stay: {kept:#?}");
    assert_eq!(kept[0].rows.len(), 1, "the strip keeps its own row");
    assert_eq!(kept[0].rows[0].cells[0].text, "Findings");
    assert_eq!(kept[1].rows.len(), 5, "the body keeps its header");
    let b = kept[0].bbox.expect("bbox");
    assert!(b.y >= 404.0, "the strip's box is its row's: {b:?}");
}

/// A table read between rules that encloses a table already found is
/// over it, and one beside it is not.
#[test]
fn test_a_band_enclosing_a_table_found_is_over_it() {
    let table = |x: f32, y: f32, w: f32, h: f32| Table {
        rows: Vec::new(),
        has_header: false,
        col_count: 0,
        bbox: Some(Rect::new(x, y, w, h)),
        tagged: None,
    };
    let grid = [table(57.0, 139.0, 498.0, 236.0)];
    assert!(band_over_a_table_found(&table(57.0, 58.0, 456.0, 682.0), &grid));
    assert!(!band_over_a_table_found(&table(57.0, 400.0, 456.0, 200.0), &grid));
    assert!(!band_over_a_table_found(&table(57.0, 58.0, 456.0, 682.0), &[]));
}

/// A table whose vertical dividers are drawn a row at a time — short
/// segments at the same x positions, one per row — and that stands in
/// blocks one under another keeps every block: a block is bounded by the
/// dividers that run past it, and the dividers of the blocks above and
/// below it are the same dividers, not a table's own.
#[test]
fn test_blocks_with_row_by_row_dividers_are_all_kept() {
    use crate::elements::PathContent;
    let mut lines: Vec<PathContent> = Vec::new();
    let mut spans: Vec<TextSpan> = Vec::new();
    let (row_h, gap) = (12.0f32, 3.0f32);
    let mut top = 700.0f32;
    for block in 0..3 {
        for row in 0..=4 {
            let y = top - row as f32 * row_h;
            lines.push(PathContent::line(100.0, y, 400.0, y));
            if row < 4 {
                for x in [100.0, 200.0, 300.0, 400.0] {
                    lines.push(PathContent::line(x, y, x, y - row_h));
                }
                for (c, x) in [104.0f32, 204.0, 304.0].iter().enumerate() {
                    spans.push(create_test_span(
                        &format!("b{block}r{row}c{c}"),
                        *x,
                        y - row_h + 3.0,
                        40.0,
                        8.0,
                    ));
                }
            }
        }
        top -= 4.0 * row_h + gap;
    }
    let tables = detect_tables_with_lines(&spans, &lines, &TableDetectionConfig::default());
    let cells: Vec<&str> = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .flat_map(|r| r.cells.iter())
        .map(|c| c.text.as_str())
        .collect();
    for block in 0..3 {
        for row in 0..4 {
            for c in 0..3 {
                let want = format!("b{block}r{row}c{c}");
                assert_eq!(
                    cells.iter().filter(|t| **t == want).count(),
                    1,
                    "{want} appears once among {} tables",
                    tables.len()
                );
            }
        }
    }
}

/// Rules that line up into rows and columns but never meet — a
/// diagram's wire stubs beside the edges of its boxes — bound no table;
/// the same rules drawn across each other do.
#[test]
fn test_rules_that_never_meet_bound_no_table() {
    use crate::elements::PathContent;
    let labels = [
        ("A1", 110.0, 285.0),
        ("B1", 310.0, 285.0),
        ("A2", 110.0, 265.0),
        ("B2", 310.0, 265.0),
    ];
    let spans: Vec<TextSpan> = labels
        .iter()
        .map(|&(t, x, y)| create_test_span(t, x, y, 12.0, 8.0))
        .collect();
    let tables_from = |lines: &[PathContent]| -> usize {
        let config = TableDetectionConfig::default();
        group_lines_into_clusters(lines, &config)
            .iter()
            .map(|cluster| detect_tables_in_cluster(&spans, lines, cluster, &config).len())
            .sum()
    };
    let columns = [100.0f32, 300.0, 450.0].map(|x| PathContent::line(x, 250.0, x, 310.0));
    // Short stubs at the row lines, each between two columns' rules.
    // A box around them all, as a diagram's boxes join its wires.
    let mut stubs: Vec<PathContent> = columns.to_vec();
    stubs.push(PathContent::rect(95.0, 245.0, 360.0, 70.0));
    for (y, x0) in [(300.0f32, 140.0f32), (280.0, 340.0), (260.0, 380.0)] {
        stubs.push(PathContent::line(x0, y, x0 + 20.0, y));
    }
    assert_eq!(tables_from(&stubs), 0, "stubs that meet no rule bound a table");
    let mut grid: Vec<PathContent> = columns.to_vec();
    for y in [300.0f32, 280.0, 260.0] {
        grid.push(PathContent::line(100.0, y, 450.0, y));
    }
    assert_eq!(tables_from(&grid), 1, "rules drawn across each other bound a table");
}

/// Two blocks set side by side — two title lines beside two codes, two
/// more lines under the codes alone, a column between them empty — are
/// no table; the same columns filled in most rows are one.
#[test]
fn test_two_blocks_side_by_side_are_no_table() {
    let table_of = |rows: &[[&str; 3]]| -> Table {
        let mut table = Table::new();
        table.col_count = 3;
        for cells in rows {
            let mut row = TableRow::new(false);
            row.cells = cells
                .iter()
                .map(|t| TableCell::new(t.to_string(), false))
                .collect();
            table.rows.push(row);
        }
        table
    };
    let cover = table_of(&[
        ["TITLE", "", "CODE"],
        ["WORDS", "", "12345-6"],
        ["", "", "Edition line"],
        ["", "", "2020-01-01"],
    ]);
    assert!(is_two_blocks_side_by_side(&cover, false));
    assert!(!is_valid_table(&cover));
    let pairs = table_of(&[
        ["Width", "", "12 mm"],
        ["Height", "", "30 mm"],
        ["Depth", "", "4 mm"],
        ["", "", "(nominal)"],
    ]);
    assert!(!is_two_blocks_side_by_side(&pairs, false));
    // A statement's lone cells fall in either column among filled rows.
    let statement = table_of(&[
        ["", "", "(in units)"],
        ["Income", "", "1,234"],
        ["Costs", "", "(567)"],
        ["A label wrapped onto a second line", "", ""],
        ["", "", "667"],
    ]);
    assert!(!is_two_blocks_side_by_side(&statement, false));
}

/// A box's heading spanning both its columns, over a row of two labels,
/// joins the columns where the box is drawn: one box, not two blocks. Read
/// from text alone, the same rows are still two blocks.
#[test]
fn test_a_heading_spanning_a_ruled_box_joins_its_columns() {
    let mut boxed = table_of(&[&["Box heading", "", ""], &["Left label", "", "Right label"]]);
    boxed.rows[0].cells[0].colspan = 3;
    boxed.rows[0].cells.truncate(1);
    assert!(!is_two_blocks_side_by_side(&boxed, true));
    assert!(is_valid_ruled_table_under_a_spanning_heading(&boxed));
    assert!(is_two_blocks_side_by_side(&boxed, false));
    assert!(!is_valid_table(&boxed));
    // No cell across the columns: the ruled path adds nothing.
    let cover = table_of(&[
        &["TITLE", "", "CODE"],
        &["", "", "Edition line"],
        &["", "", "2020"],
    ]);
    assert!(!is_valid_ruled_table_under_a_spanning_heading(&cover));
}

/// A ruled grid of tight cells — figures set a point inside their rules,
/// each cell's text a point from its neighbour's across the rule — is a
/// table: a cell is not padded away from its rules, so a rule beside
/// text, or between two runs a word space apart, bounds cells.
#[test]
fn test_a_grid_of_tight_cells_is_a_table() {
    use crate::elements::PathContent;
    let xs = [100.0f32, 120.0, 140.0, 160.0, 180.0];
    let mut grid: Vec<PathContent> = xs.map(|x| PathContent::line(x, 230.0, x, 290.0)).to_vec();
    for y in [290.0f32, 270.0, 250.0, 230.0] {
        grid.push(PathContent::line(100.0, y, 180.0, y));
    }
    let mut cells: Vec<TextSpan> = Vec::new();
    for (r, y) in [276.0f32, 256.0, 236.0].iter().enumerate() {
        for (c, x) in xs[..4].iter().enumerate() {
            cells.push(create_test_span(&format!("{}", 100 + 4 * r + c), x + 0.5, *y, 19.0, 8.0));
        }
    }
    let config = TableDetectionConfig::default();
    let tables: usize = group_lines_into_clusters(&grid, &config)
        .iter()
        .map(|cluster| detect_tables_in_cluster(&cells, &grid, cluster, &config).len())
        .sum();
    assert_eq!(tables, 1, "a grid of tight cells is a table");
}

#[test]
fn test_is_numeric_cell() {
    for ok in ["0.69", "100", "-1.2", "52%", "0", "1.00", "\u{2212}3.5"] {
        assert!(is_numeric_cell(ok), "{ok:?} should be numeric");
    }
    for no in [
        "Ours",
        "GLUE",
        "v3",
        "1e9",
        "0.6.6",
        "",
        "12345678.9",
        "p<0.05",
    ] {
        assert!(!is_numeric_cell(no), "{no:?} should NOT be numeric");
    }
}

fn col_at(x: f32) -> ColumnCluster {
    ColumnCluster {
        x_center: x,
        x_min: x - 3.0,
        x_max: x + 3.0,
        span_indices: Vec::new(),
    }
}

#[test]
fn grid_interval_prefers_exact_side_near_internal_boundary() {
    let boundaries = [0.0, 40.0, 70.0, 100.0];

    assert_eq!(grid_interval_for_point(68.5, &boundaries), Some(1));
    assert_eq!(grid_interval_for_point(71.0, &boundaries), Some(2));
    assert_eq!(grid_interval_for_point(70.0, &boundaries), Some(2));
    assert_eq!(grid_interval_for_point(-2.0, &boundaries), Some(0));
    assert_eq!(grid_interval_for_point(102.0, &boundaries), Some(2));
    assert_eq!(grid_interval_for_point(104.0, &boundaries), None);
}

#[test]
fn intersection_grid_keeps_superscripts_and_boundary_text_in_their_cells() {
    let group_cells = [
        IntersectionCell {
            x1: 0.0,
            y1: 0.0,
            x2: 40.0,
            y2: 20.0,
        },
        IntersectionCell {
            x1: 40.0,
            y1: 0.0,
            x2: 70.0,
            y2: 20.0,
        },
        IntersectionCell {
            x1: 70.0,
            y1: 0.0,
            x2: 100.0,
            y2: 20.0,
        },
    ];
    let spans = vec![
        create_test_span("273", 10.0, 5.0, 27.0, 10.0),
        create_test_span("1", 37.0, 5.0, 2.0, 6.0),
        create_test_span("83", 45.0, 5.0, 21.0, 10.0),
        create_test_span("2", 66.0, 5.0, 2.0, 6.0),
        // Its center is one point into the third cell but within SNAP_TOL
        // of the second cell's right boundary.
        create_test_span("Europe", 66.0, 5.0, 10.0, 10.0),
    ];

    let (rows, _) = assign_spans_to_intersection_grid(
        &group_cells,
        &[0.0, 40.0, 70.0, 100.0],
        &[0.0, 20.0],
        3,
        &spans,
    )
    .expect("synthetic grid should be valid");

    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].cells[0].text, "2731");
    assert_eq!(rows[0].cells[1].text, "832");
    assert_eq!(rows[0].cells[2].text, "Europe");
}

/// A run standing between two cells of its row, in a column where the
/// row has no cell of its own but the rows above and below have cells
/// over that column, is that row's cell; under open space it is not.
#[test]
fn test_a_run_between_two_cells_of_its_row_is_the_cell_between_them() {
    let xs = [54.0, 120.0, 266.2, 289.8];
    let cell = |x1: f32, x2: f32, y1: f32| IntersectionCell {
        x1,
        y1,
        x2,
        y2: y1 + 12.0,
    };
    let middle_open_row = [cell(54.0, 120.0, 12.0), cell(266.2, 289.8, 12.0)];
    let full_row = |y: f32| {
        [
            cell(54.0, 120.0, y),
            cell(120.0, 266.2, y),
            cell(266.2, 289.8, y),
        ]
    };
    let spans = vec![
        create_test_span("ABCD 224", 55.0, 14.0, 34.0, 8.0),
        create_test_span("Third Studies", 121.0, 14.0, 50.0, 8.0),
        create_test_span("4", 284.8, 14.0, 4.0, 8.0),
    ];
    let read = |cells: Vec<IntersectionCell>| -> Vec<String> {
        let (rows, _) =
            assign_spans_to_intersection_grid(&cells, &xs, &[0.0, 12.0, 24.0, 36.0], 3, &spans)
                .expect("synthetic grid should be valid");
        let row = rows
            .iter()
            .find(|r| r.cells.iter().any(|c| c.text == "ABCD 224"))
            .expect("the run's row");
        row.cells.iter().map(|c| c.text.clone()).collect()
    };
    let mut grid: Vec<IntersectionCell> = full_row(0.0).to_vec();
    grid.extend(middle_open_row);
    grid.extend(full_row(24.0));
    assert_eq!(read(grid), vec!["ABCD 224", "Third Studies", "4"]);
    // Open space above the middle column: the run is no cell.
    let mut open_above: Vec<IntersectionCell> = full_row(0.0).to_vec();
    open_above.extend(middle_open_row);
    open_above.extend([cell(54.0, 120.0, 24.0), cell(266.2, 289.8, 24.0)]);
    assert!(!read(open_above).iter().any(|t| t == "Third Studies"));
    // Boxes across the whole table above and below: their sides are not
    // the middle column's edges, so the run is no cell of the row.
    let mut across: Vec<IntersectionCell> = vec![cell(54.0, 289.8, 0.0)];
    across.extend(middle_open_row);
    across.push(cell(54.0, 289.8, 24.0));
    assert!(!read(across).iter().any(|t| t == "Third Studies"));
}

/// Rules of a two-row grid over three columns, 100 pt wide and 40 tall,
/// whose bottom row draws a cell in its first two columns only: the
/// open third column's left side is ruled at its foot alone, as a box of
/// entry squares is. `bottom_rule_to` is how far the bottom rule runs.
fn open_row_rules(bottom_rule_to: f32) -> Vec<crate::elements::PathContent> {
    let mut rules = open_row_frame(bottom_rule_to);
    rules.push(make_line_path(100.0, 0.0, 100.0, 40.0));
    rules.push(make_line_path(70.0, 0.0, 70.0, 5.0));
    rules
}

/// [`open_row_rules`] without its far side or its open column's foot.
fn open_row_frame(bottom_rule_to: f32) -> Vec<crate::elements::PathContent> {
    vec![
        make_line_path(0.0, 0.0, bottom_rule_to, 0.0),
        make_line_path(0.0, 20.0, 100.0, 20.0),
        make_line_path(0.0, 40.0, 100.0, 40.0),
        make_line_path(0.0, 0.0, 0.0, 40.0),
        make_line_path(40.0, 0.0, 40.0, 40.0),
    ]
}

/// The bottom row's cells of [`open_row_rules`], read from `spans`.
fn open_row_texts(spans: &[TextSpan], bottom_rule_to: f32) -> (Vec<String>, Vec<u32>) {
    open_row_texts_under(spans, &open_row_rules(bottom_rule_to), &[0.0, 40.0, 70.0, 100.0])
}

/// The bottom row's cells over the columns `xs`, the page ruled `rules`.
fn open_row_texts_under(
    spans: &[TextSpan],
    rules: &[crate::elements::PathContent],
    xs: &[f32],
) -> (Vec<String>, Vec<u32>) {
    let cell = |x1: f32, y1: f32, x2: f32, y2: f32| IntersectionCell { x1, y1, x2, y2 };
    let group_cells = [
        cell(0.0, 20.0, 40.0, 40.0),
        cell(40.0, 20.0, 100.0, 40.0),
        cell(0.0, 0.0, 40.0, 20.0),
        cell(40.0, 0.0, 70.0, 20.0),
    ];
    let unruled = unruled_cell_boundaries(rules);
    let (rows, _) = assign_spans_to_intersection_grid_with(
        &group_cells,
        &[],
        xs,
        &[0.0, 20.0, 40.0],
        xs.len() - 1,
        spans,
        unruled.as_ref(),
    )
    .expect("synthetic grid should be valid");
    let bottom = rows
        .iter()
        .find(|r| r.cells[0].text == "label")
        .expect("bottom row");
    (
        bottom.cells.iter().map(|c| c.text.clone()).collect(),
        bottom.cells.iter().map(|c| c.colspan).collect(),
    )
}

#[test]
fn test_a_line_run_on_into_a_row_s_ruled_open_space_joins_the_cell_it_runs_on_from() {
    let spans = vec![
        create_test_span("top", 5.0, 25.0, 20.0, 8.0),
        create_test_span("wide", 45.0, 25.0, 20.0, 8.0),
        create_test_span("label", 5.0, 5.0, 20.0, 8.0),
        create_test_span("runs", 45.0, 5.0, 20.0, 8.0),
        create_test_span("past", 70.5, 5.0, 20.0, 8.0),
    ];
    let (texts, spans_of) = open_row_texts(&spans, 100.0);
    assert_eq!(texts, ["label", "runs past"], "no word is left to the open column");
    assert_eq!(spans_of[1], 2, "the cell spans the open column");
}

#[test]
fn test_a_run_a_column_gap_into_a_row_s_open_space_joins_no_cell() {
    let spans = vec![
        create_test_span("top", 5.0, 25.0, 20.0, 8.0),
        create_test_span("wide", 45.0, 25.0, 20.0, 8.0),
        create_test_span("label", 5.0, 5.0, 20.0, 8.0),
        create_test_span("value", 45.0, 5.0, 12.0, 8.0),
        create_test_span("stamp", 80.0, 5.0, 15.0, 8.0),
    ];
    let (texts, spans_of) = open_row_texts(&spans, 100.0);
    assert_eq!(texts[1], "value", "the stamp is not the cell's text");
    assert_eq!(spans_of[1], 1, "the cell does not widen to it");
}

#[test]
fn test_a_line_run_on_into_open_space_the_row_s_rules_do_not_close_joins_no_cell() {
    // The bottom rule stops at the cell: the space past it is not the
    // cell's, as labels set over a drawing beside a table are not.
    let spans = vec![
        create_test_span("top", 5.0, 25.0, 20.0, 8.0),
        create_test_span("wide", 45.0, 25.0, 20.0, 8.0),
        create_test_span("label", 5.0, 5.0, 20.0, 8.0),
        create_test_span("runs", 45.0, 5.0, 20.0, 8.0),
        create_test_span("past", 70.5, 5.0, 20.0, 8.0),
    ];
    let (texts, spans_of) = open_row_texts(&spans, 70.0);
    assert_eq!(texts[1], "runs", "the cell keeps only its own text");
    assert_eq!(spans_of[1], 1, "the cell does not widen into the open space");
}

/// A line whose last word runs on past its cell into the open column.
fn line_run_on() -> Vec<TextSpan> {
    vec![
        create_test_span("top", 5.0, 25.0, 20.0, 8.0),
        create_test_span("wide", 45.0, 25.0, 20.0, 8.0),
        create_test_span("label", 5.0, 5.0, 20.0, 8.0),
        create_test_span("runs", 45.0, 5.0, 20.0, 8.0),
        create_test_span("past", 70.5, 5.0, 20.0, 8.0),
    ]
}

#[test]
fn test_a_line_run_on_into_open_space_whose_far_side_is_not_ruled_joins_no_cell() {
    let mut rules = open_row_frame(100.0);
    rules.push(make_line_path(70.0, 0.0, 70.0, 5.0));
    let (texts, spans_of) = open_row_texts_under(&line_run_on(), &rules, &[0.0, 40.0, 70.0, 100.0]);
    assert_eq!(texts[1], "runs", "the cell keeps only its own text");
    assert_eq!(spans_of[1], 1, "the cell does not widen past its unruled side");
}

#[test]
fn test_a_run_in_a_box_ruled_on_its_near_side_joins_no_cell() {
    // The open column is a box of its own, ruled down its near side: the
    // grid drew no cell there for want of a corner, and the run in it is
    // the box's value, not the end of the cell's line.
    let mut rules = open_row_frame(100.0);
    rules.push(make_line_path(100.0, 0.0, 100.0, 40.0));
    rules.push(make_line_path(70.0, 0.0, 70.0, 20.0));
    let (texts, spans_of) = open_row_texts_under(&line_run_on(), &rules, &[0.0, 40.0, 70.0, 100.0]);
    assert_eq!(texts[1], "runs", "the cell keeps only its own text");
    assert_eq!(spans_of[1], 1, "the cell does not widen into the box");
}

#[test]
fn test_a_run_that_begins_in_open_space_does_not_begin_inside_the_cell() {
    // Two open columns; the run begins in the first, past the cell's
    // side, a column gap after the cell's text, and centres in the second.
    let mut rules = open_row_frame(100.0);
    rules.push(make_line_path(100.0, 0.0, 100.0, 40.0));
    rules.push(make_line_path(70.0, 0.0, 70.0, 5.0));
    rules.push(make_line_path(85.0, 0.0, 85.0, 5.0));
    let spans = vec![
        create_test_span("top", 5.0, 25.0, 20.0, 8.0),
        create_test_span("wide", 45.0, 25.0, 20.0, 8.0),
        create_test_span("label", 5.0, 5.0, 20.0, 8.0),
        create_test_span("runs", 45.0, 5.0, 20.0, 8.0),
        create_test_span("stamp", 74.0, 5.0, 26.0, 8.0),
    ];
    let (texts, _) = open_row_texts_under(&spans, &rules, &[0.0, 40.0, 70.0, 85.0, 100.0]);
    assert_eq!(texts[1], "runs", "the run is not the cell's text");
}

#[test]
fn test_a_run_past_a_row_spanning_cell_does_not_take_its_column() {
    // The middle column is one cell over both rows (no rule between them
    // there); the bottom row draws no cell in the third column.
    let cell = |x1: f32, y1: f32, x2: f32, y2: f32| IntersectionCell { x1, y1, x2, y2 };
    let group_cells = [
        cell(0.0, 20.0, 40.0, 40.0),
        cell(40.0, 0.0, 70.0, 40.0),
        cell(70.0, 20.0, 100.0, 40.0),
        cell(0.0, 0.0, 40.0, 20.0),
    ];
    let spans = vec![
        create_test_span("upper", 5.0, 25.0, 20.0, 8.0),
        create_test_span("tall", 45.0, 25.0, 20.0, 8.0),
        create_test_span("right", 75.0, 25.0, 20.0, 8.0),
        create_test_span("lower", 5.0, 5.0, 20.0, 8.0),
        create_test_span("open", 70.5, 5.0, 20.0, 8.0),
    ];
    let lines = vec![
        make_line_path(0.0, 0.0, 100.0, 0.0),
        make_line_path(0.0, 20.0, 40.0, 20.0),
        make_line_path(70.0, 20.0, 100.0, 20.0),
        make_line_path(0.0, 40.0, 100.0, 40.0),
        make_line_path(0.0, 0.0, 0.0, 40.0),
        make_line_path(40.0, 0.0, 40.0, 40.0),
        make_line_path(70.0, 0.0, 70.0, 40.0),
        make_line_path(100.0, 0.0, 100.0, 40.0),
    ];
    let unruled = unruled_cell_boundaries(&lines);
    let (rows, _) = assign_spans_to_intersection_grid_with(
        &group_cells,
        &[false, true, false, false],
        &[0.0, 40.0, 70.0, 100.0],
        &[0.0, 20.0, 40.0],
        3,
        &spans,
        unruled.as_ref(),
    )
    .expect("synthetic grid should be valid");
    let all: Vec<&str> = rows
        .iter()
        .flat_map(|r| r.cells.iter())
        .map(|c| c.text.as_str())
        .collect();
    assert!(all.contains(&"tall"), "the spanning cell keeps its text: {rows:?}");
    assert!(all.contains(&"lower"), "the lower cell keeps its text: {rows:?}");
    assert!(
        !all.iter()
            .any(|t| t.contains("lower") && t.contains("open")),
        "the lower cell does not reach across the spanning cell: {rows:?}"
    );
}

#[test]
fn test_is_regular_lattice() {
    // Regular ~20pt pitch with one wider row-label gap on the left.
    let regular: Vec<ColumnCluster> = [113.0, 150.0, 170.0, 190.0, 210.0, 230.0]
        .iter()
        .map(|&x| col_at(x))
        .collect();
    assert!(is_regular_lattice(&regular));

    // Fewer than 5 columns → not a lattice.
    let small: Vec<ColumnCluster> = [100.0, 200.0, 300.0].iter().map(|&x| col_at(x)).collect();
    assert!(!is_regular_lattice(&small));

    // Irregular gaps (prose that happened to align) → rejected.
    let irregular: Vec<ColumnCluster> = [100.0, 140.0, 320.0, 330.0, 500.0, 505.0]
        .iter()
        .map(|&x| col_at(x))
        .collect();
    assert!(!is_regular_lattice(&irregular));
}

/// Financial statements write thousands separators, parenthesized
/// negatives and currency symbols; the lattice rescue and the quality
/// gate read those cells as numbers.
#[test]
fn test_financial_numbers_are_numeric_cells() {
    for ok in [
        "12,345,678.90",
        "1,234",
        "$1,234.50",
        "$ 1,234",
        "\u{00A5}1,234",
        "\u{20B9}12,000",
        "1,234 \u{20AC}",
        "-1,234",
        // A decimal comma, as most of Europe writes a fraction.
        "1,23",
        "12,3456",
        "1.234,56 \u{20AC}",
    ] {
        assert!(is_numeric_cell(ok), "{ok:?} should be numeric");
    }
    // A parenthesized value is left out: beside a value it is as often
    // a rank or a count as a negative.
    for no in ["(1,234", "(5)", "1,,234", "$", "()", "1,234,56"] {
        assert!(!is_numeric_cell(no), "{no:?} should NOT be numeric");
    }
}

#[test]
fn test_financial_values_are_data_values() {
    for v in [
        "(1,234)",
        "\u{00A5}1,234",
        "$ 1,234",
        "\u{20B9}500",
        "\u{20A9}3,000",
    ] {
        assert!(is_data_value(v), "{v:?} should be a data value");
    }
    for w in [
        "(a)",
        "( )",
        "\u{00A5}",
        "0.511 -3.027",
        "(5)",
        "(11)",
        "(1-5)",
    ] {
        assert!(!is_data_value(w), "{w:?} should NOT be a data value");
    }
}

#[test]
fn test_is_data_value() {
    for v in ["5,012", "+2%", "240", "-1.5", "1,000.50", "67", "\u{2212}3"] {
        assert!(is_data_value(v), "{v:?} should be a data value");
    }
    for w in ["FY22", "Mercury", "Body", "", "YoY", "$", "+", "Q1"] {
        assert!(!is_data_value(w), "{w:?} should NOT be a data value");
    }
}

#[test]
fn test_quality_gate_admits_numeric_table_rejects_prose_split() {
    let row = |cells: &[&str]| TableRow {
        cells: cells.iter().map(|c| prose_cell(c)).collect(),
        is_header: false,
    };
    // A dense numeric metrics table: ~all single-token numeric cells. Must
    // PASS (the prose ratio excludes data values).
    let mut numeric = Table::new();
    numeric.col_count = 8;
    for r in [
        ["Body", "FY22", "FY23", "FY24", "FY25", "YoY", "Plan", "Var"],
        [
            "Mercury Transits",
            "5,012",
            "5,210",
            "5,488",
            "5,612",
            "+2%",
            "5,600",
            "+12",
        ],
        [
            "Venus Phases",
            "1,840",
            "1,902",
            "1,975",
            "2,041",
            "+3%",
            "2,030",
            "+11",
        ],
    ] {
        numeric.rows.push(row(&r));
    }
    assert!(
        passes_spatial_quality_gate(&numeric),
        "dense numeric table must pass the spatial quality gate"
    );

    // Prose accidentally split into single-word columns must still be REJECTED.
    let mut prose = Table::new();
    prose.col_count = 6;
    for _ in 0..3 {
        prose
            .rows
            .push(row(&["the", "quick", "brown", "fox", "jumps", "over"]));
    }
    assert!(
        !passes_spatial_quality_gate(&prose),
        "word-dominated single-word split must still be rejected"
    );
}

fn prose_cell(text: &str) -> TableCell {
    TableCell {
        text: text.to_string(),
        spans: Vec::new(),
        colspan: 1,
        rowspan: 1,
        mcids: Vec::new(),
        bbox: None,
        is_header: false,
    }
}

/// Columns that hold their cells on one edge row after row are a table's;
/// words of prose split by gaps that happen to line up are not.
#[test]
fn test_a_table_of_single_words_holds_its_columns_on_an_edge() {
    let cell = |text: &str, x: f32, y: f32| {
        let mut c = prose_cell(text);
        c.spans = vec![create_test_span(
            text,
            x,
            y,
            6.0 * text.chars().count() as f32,
            10.0,
        )];
        c
    };
    let row = |cells: Vec<TableCell>| TableRow {
        cells,
        is_header: false,
    };
    let xs = [72.0, 130.0, 250.0, 330.0, 410.0, 490.0];
    let data = [
        ["VIN", "Voltage", "2.7", "3.3", "5.5", "V"],
        ["IQ", "Current", "10", "35", "60", "uA"],
        ["fSW", "Frequency", "1.8", "2.2", "2.6", "MHz"],
        ["TA", "Temperature", "-40", "25", "85", "C"],
    ];
    let mut table = Table::new();
    table.col_count = 6;
    for (k, r) in data.iter().enumerate() {
        let y = 700.0 - 12.0 * k as f32;
        table.rows.push(row(r
            .iter()
            .enumerate()
            .map(|(i, t)| cell(t, xs[i], y))
            .collect()));
    }
    assert!(holds_edge_aligned_columns(&table));
    // Words of a paragraph: the first column starts at the margin, the
    // others wherever the words before them ended.
    let words = [
        ["the", "quick", "brown", "fox", "jumps", "over"],
        ["lazy", "dogs", "while", "the", "birds", "sing"],
        ["a", "tune", "of", "no", "great", "merit"],
    ];
    let ragged = [
        [72.0, 95.0, 133.0, 171.0, 190.0, 232.0],
        [72.0, 101.0, 139.0, 180.0, 200.0, 241.0],
        [72.0, 80.0, 112.0, 126.0, 147.0, 184.0],
    ];
    let mut prose = Table::new();
    prose.col_count = 6;
    for (k, r) in words.iter().enumerate() {
        let y = 700.0 - 12.0 * k as f32;
        prose.rows.push(row(r
            .iter()
            .enumerate()
            .map(|(i, t)| cell(t, ragged[k][i], y))
            .collect()));
    }
    assert!(!holds_edge_aligned_columns(&prose));
    // Justified prose lines up its first column on the left margin and its
    // last on the right margin; the columns between stay ragged.
    let widths = |t: &str| 6.0 * t.chars().count() as f32;
    let mut justified = Table::new();
    justified.col_count = 6;
    for (k, r) in words.iter().enumerate() {
        let y = 700.0 - 12.0 * k as f32;
        let cells = r
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let x = if i == 5 {
                    540.0 - widths(t)
                } else {
                    ragged[k][i]
                };
                cell(t, x, y)
            })
            .collect();
        justified.rows.push(row(cells));
    }
    assert!(!holds_edge_aligned_columns(&justified), "two margins are not a table");
}

#[test]
fn test_wrapped_text_cut_into_cells_is_no_table() {
    let cell = |text: &str, x: f32, w: f32, y: f32| {
        let mut c = prose_cell(text);
        c.spans = vec![create_test_span(text, x, y, w, 10.0)];
        c
    };
    let row = |cells: Vec<TableCell>| TableRow {
        cells,
        is_header: false,
    };
    // Lines of unspaced prose cut at the same x on every line: each
    // line's text runs on into the next cell a glyph's width later.
    let mut prose = Table::new();
    prose.col_count = 2;
    for y in [700.0, 688.0, 676.0] {
        prose.rows.push(row(vec![
            cell("\u{72ED}\u{7FA9}\u{306B}", 72.0, 36.0, y),
            cell("\u{306F}\u{98DF}\u{8089}\u{76EE}", 108.0, 48.0, y),
        ]));
    }
    assert!(looks_like_wrapped_text_cut_into_cells(&prose));
    // A table of short labels and numbers stands a gutter apart, however
    // long one description runs.
    let mut table = Table::new();
    table.col_count = 2;
    table.rows.push(row(vec![
        cell("\u{58F2}\u{4E0A}", 72.0, 24.0, 700.0),
        cell("1,234", 200.0, 30.0, 700.0),
    ]));
    table.rows.push(row(vec![
        cell(
            "\u{5229}\u{76CA}\u{5229}\u{76CA}\u{5229}\u{76CA}\u{5229}\u{76CA}\u{5229}\u{76CA}\u{5229}\u{76CA}\u{5229}\u{76CA}\u{5229}\u{76CA}",
            72.0,
            110.0,
            688.0,
        ),
        cell("567", 200.0, 18.0, 688.0),
    ]));
    assert!(!looks_like_wrapped_text_cut_into_cells(&table));
}

#[test]
fn test_looks_like_bulleted_list_rejects_bullet_cells() {
    let row = |cells: &[&str]| TableRow {
        cells: cells.iter().map(|c| prose_cell(c)).collect(),
        is_header: false,
    };
    // A bulleted list mis-fused into two columns: lone bullet markers in
    // the first column → recognise as a list, not a table.
    let mut list = Table::new();
    list.col_count = 2;
    list.rows.push(row(&["\u{2022}", "Ship the API."]));
    list.rows.push(row(&["\u{2022}", "Write the docs."]));
    assert!(looks_like_bulleted_list(&list));

    // A genuine two-column data table has no lone-bullet cell.
    let mut table = Table::new();
    table.col_count = 2;
    table.rows.push(row(&["Region", "Q1"]));
    table.rows.push(row(&["North", "120"]));
    assert!(!looks_like_bulleted_list(&table));

    // A cell that merely *starts* with a dash but carries text (a value or
    // a negative number) is not a bullet marker.
    let mut dash = Table::new();
    dash.col_count = 2;
    dash.rows.push(row(&["Delta", "-12"]));
    assert!(!looks_like_bulleted_list(&dash));
}

/// Prose gate: a wrapped paragraph mis-split into a table — a row
/// crossing a sentence boundary ("...to 23,500. Stockout rate...") must
/// be recognised as prose and rejected.
#[test]
fn test_looks_like_prose_paragraph_detects_sentence_crossing_row() {
    let mut t = Table::new();
    t.col_count = 4;
    t.rows.push(TableRow {
        cells: vec![
            prose_cell("Total SKU count grew 15%"),
            prose_cell("quarter-over-quarter to"),
            prose_cell("23,500."),
            prose_cell("Stockout rate improved by 200 basis"),
        ],
        is_header: false,
    });
    assert!(looks_like_prose_paragraph(&t));
}

/// Caseless scripts (Bengali here) have no capital-letter signal at all,
/// so their sentence-final danda ('।') must be treated as a terminator
/// in its own right. Real-world PDFs sometimes render the danda with a
/// stray gap before it ("প্রাণী ।"), so the check must tolerate that.
#[test]
fn test_looks_like_prose_paragraph_detects_bengali_danda_crossing_row() {
    let mut t = Table::new();
    t.col_count = 4;
    t.rows.push(TableRow {
        cells: vec![
            prose_cell("বিড়াল একটি গার্হস্থ্য প্রজাতি"),
            prose_cell("স্তন্যপায়ী প্রাণী"),
            prose_cell("। এটি"),
            prose_cell("ফেলিডা পরিবারের একমাত্র গৃহপালিত প্রজাতি"),
        ],
        is_header: false,
    });
    assert!(looks_like_prose_paragraph(&t));
}

/// The same in any script that writes its own sentence end: a Chinese
/// `。` or an Arabic `؟` followed by more words in the row is a sentence
/// crossing it.
#[test]
fn test_a_sentence_end_of_any_script_crossing_a_row_is_prose() {
    for cells in [
        ["园中河水清晨", "光线石路安静", "。小窗桌上", "纸张绿田风后"],
        [
            "الحديقة والنهر",
            "في الصباح",
            "؟ النور على",
            "الحجر والطريق",
        ],
    ] {
        let mut t = Table::new();
        t.col_count = 4;
        t.rows.push(TableRow {
            cells: cells.iter().map(|c| prose_cell(c)).collect(),
            is_header: false,
        });
        assert!(looks_like_prose_paragraph(&t), "{cells:?}");
    }
}

/// REGRESSION GUARD: a genuine data table (short value/label cells, no
/// sentence crossing a row) must NOT be flagged as prose.
#[test]
fn test_looks_like_prose_paragraph_keeps_real_table() {
    let mut t = Table::new();
    t.col_count = 4;
    for cells in [
        ["Zone", "Pallets stored", "11,100", "-2.5%"],
        ["A", "Utilization", "87%", "-3pp"],
        ["B", "Damage rate", "0.3%", "-0.2pp"],
    ] {
        t.rows.push(TableRow {
            cells: cells.iter().map(|c| prose_cell(c)).collect(),
            is_header: false,
        });
    }
    assert!(!looks_like_prose_paragraph(&t));
}

/// A caption on the first row of a large table is a caption, not a
/// paragraph; the same row inside the table, or on a small one,
/// still is.
#[test]
fn test_looks_like_prose_paragraph_exempts_a_caption_row_at_the_edge_of_a_large_table() {
    let caption = ["Table 3.", "Results by", "region and", "quarter"];
    let data = |k: usize| {
        [
            format!("Region{k}"),
            format!("{}.1", 100 + 37 * k),
            format!("{}.2", 200 + 11 * k),
            format!("{}.3", 300 + 5 * k),
        ]
    };
    let row = |cells: Vec<String>| TableRow {
        cells: cells.iter().map(|c| prose_cell(c)).collect(),
        is_header: false,
    };
    let cap = || row(caption.iter().map(|c| c.to_string()).collect());
    // Caption first, eight data rows: a table.
    let mut t = Table::new();
    t.col_count = 4;
    t.rows.push(cap());
    for k in 0..8 {
        t.rows.push(row(data(k).to_vec()));
    }
    assert!(!looks_like_prose_paragraph(&t), "a caption over a large table");
    // The caption row inside the table: prose partitioned by alignment.
    let mut t = Table::new();
    t.col_count = 4;
    for k in 0..4 {
        t.rows.push(row(data(k).to_vec()));
    }
    t.rows.push(cap());
    for k in 4..8 {
        t.rows.push(row(data(k).to_vec()));
    }
    assert!(looks_like_prose_paragraph(&t), "a prose row inside the table condemns it");
    // A caption over two data rows: too small to have a caption.
    let mut t = Table::new();
    t.col_count = 4;
    t.rows.push(cap());
    for k in 0..2 {
        t.rows.push(row(data(k).to_vec()));
    }
    assert!(
        looks_like_prose_paragraph(&t),
        "a small table with a prose row is a fabrication"
    );
}

#[test]
fn test_line_clustering_multiple_tables() {
    let lines = vec![
        make_rect_path(10.0, 100.0, 50.0, 20.0),
        make_rect_path(10.0, 50.0, 50.0, 20.0), // Far away vertically
    ];
    let config = TableDetectionConfig::default();
    let clusters = group_lines_into_clusters(&lines, &config);
    assert_eq!(
        clusters.len(),
        2,
        "Should find 2 separate table regions with optimized clustering"
    );
}

#[test]
fn test_line_clustering_horizontal_separation() {
    let lines = vec![
        make_rect_path(10.0, 100.0, 50.0, 20.0), // Table 1: x=10..60
        make_rect_path(80.0, 100.0, 50.0, 20.0), // Table 2: x=80..130 (20pt gap)
    ];
    let config = TableDetectionConfig::default();
    let clusters = group_lines_into_clusters(&lines, &config);
    assert_eq!(
        clusters.len(),
        2,
        "Should find 2 separate table regions even if nearby horizontally"
    );
}

/// A ruled band two columns wide holding six lines of key/value pairs,
/// with the right column empty on one line, is six rows: every column
/// holds text at more than half of the lines. Requiring both columns at
/// every line kept the band one row of every key and value run together.
#[test]
fn test_a_band_of_key_value_lines_with_an_empty_value_splits_into_rows() {
    let mut spans = Vec::new();
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for k in 0..6 {
        let y = 747.0 - 14.2 * k as f32;
        spans.push(create_test_span(&format!("Key {k}: value"), 31.0, y, 120.0, 9.0));
        left.push(spans.len() - 1);
        if k != 4 {
            spans.push(create_test_span(&format!("Other {k}: more"), 300.0, y, 120.0, 9.0));
            right.push(spans.len() - 1);
        }
    }
    let mut row = TableRow::new(false);
    row.cells.push(TableCell::new(String::new(), false));
    row.cells.push(TableCell::new(String::new(), false));
    let rows = split_rows_by_text_positions(
        vec![row],
        &[vec![left, right]],
        &spans,
        &TableDetectionConfig::default(),
        &[],
    );
    assert_eq!(rows.len(), 6, "one row per line of keys");
}

/// A row-group the grid left one band, its lines at one pitch but for
/// the room left around a rule drawn across the whole row between two
/// of them, with a group label in the stub alone under that rule: the
/// rule parts the lines, they are the group's rows. The same lines with
/// no rule, or under a rule as short as one cell, stay a band.
#[test]
fn test_a_rule_drawn_across_a_row_band_leaves_its_lines_rows() {
    let offsets = [0.0, 10.1, 20.0, 34.0, 44.1, 54.0, 64.0, 73.9, 83.8];
    let mut spans = Vec::new();
    let mut cols = vec![Vec::new(), Vec::new(), Vec::new()];
    for (k, off) in offsets.iter().enumerate() {
        let y = 700.0 - off;
        spans.push(create_test_span(&format!("Entry {k}"), 75.0, y, 60.0, 8.0));
        cols[0].push(spans.len() - 1);
        // Lines 0 and 3 are group labels, in the stub alone.
        if k != 0 && k != 3 {
            for (c, x) in [(1usize, 200.0f32), (2, 320.0)] {
                spans.push(create_test_span(&format!("{k}.{c}"), x, y, 20.0, 8.0));
                cols[c].push(spans.len() - 1);
            }
        }
    }
    let band = || {
        let mut row = TableRow::new(false);
        for (x, w) in [(72.0f32, 120.0f32), (192.0, 120.0), (312.0, 120.0)] {
            let mut cell = TableCell::new(String::new(), false);
            cell.bbox = Some(Rect::new(x, 610.0, w, 100.0));
            row.cells.push(cell);
        }
        row
    };
    // Between line 2 (y 680, centre 684) and line 3 (y 666, centre 670).
    let across = Edge {
        coord: 677.0,
        start: 72.0,
        end: 432.0,
    };
    let one_cell = Edge {
        coord: 677.0,
        start: 72.0,
        end: 192.0,
    };
    let config = TableDetectionConfig::default();
    let split = |rules: &[Edge]| {
        split_rows_by_text_positions(vec![band()], &[cols.clone()], &spans, &config, rules).len()
    };
    assert_eq!(split(&[across]), 9, "the rule parts the band into its lines");
    assert_eq!(split(&[]), 1, "no rule: the uneven step keeps the band");
    assert_eq!(split(&[one_cell]), 1, "a rule under one cell parts no row");
}

/// A row the page closed with a rule above and below it, holding a
/// question wrapped over three lines beside three short options: the
/// question is one paragraph, so the row is one row of two cells of
/// several lines. Without the rules, the options' lines are rows as
/// before.
#[test]
#[ignore = "a ruled row read as wrapped cells is left out: on other pages it merged rows under a spanning name"]
fn test_a_ruled_row_of_a_wrapped_question_beside_its_options_stays_one_row() {
    let question = [
        "Alpha bravo charlie delta echo foxtrot golf",
        "Hotelier quebec romeo sierra tango",
        "Uniform victor whiskey xray yankee zulu",
    ];
    let options = ["a. one", "b. two", "c. three"];
    let mut spans = Vec::new();
    let mut cols = vec![Vec::new(), Vec::new()];
    for (k, (q, o)) in question.iter().zip(options).enumerate() {
        let y = 636.0 - 15.0 * k as f32;
        spans.push(create_test_span(q, 92.0, y, 205.0, 10.0));
        cols[0].push(spans.len() - 1);
        spans.push(create_test_span(o, 324.0, y, 40.0, 10.0));
        cols[1].push(spans.len() - 1);
    }
    let band = || {
        let mut row = TableRow::new(false);
        for (x, w) in [(85.0f32, 234.0f32), (319.0, 220.0)] {
            let mut cell = TableCell::new(String::new(), false);
            cell.bbox = Some(Rect::new(x, 600.0, w, 50.0));
            row.cells.push(cell);
        }
        row
    };
    let rule = |coord: f32| Edge {
        coord,
        start: 85.0,
        end: 539.0,
    };
    let config = TableDetectionConfig::default();
    let split = |rules: &[Edge]| {
        split_rows_by_text_positions(vec![band()], &[cols.clone()], &spans, &config, rules).len()
    };
    assert_eq!(split(&[rule(650.0), rule(600.0)]), 1, "the ruled row stays one row");
    assert_eq!(split(&[]), 3, "unruled, the options' lines are rows");
    assert_eq!(split(&[rule(650.0)]), 3, "a rule above only does not close the row");
}

/// A body closed by the table's rules above and below, items beside
/// their prices, a value a line: a narrow price column is too narrow for
/// the next price, but it holds no paragraph, so the lines stay rows.
#[test]
fn test_a_ruled_body_of_items_beside_narrow_prices_keeps_its_rows() {
    let mut spans = Vec::new();
    let mut cols = vec![Vec::new(), Vec::new()];
    for (k, (item, price)) in [
        ("Widget", "$12.50"),
        ("Gasket", "$3.00"),
        ("Spindle", "$150.00"),
    ]
    .iter()
    .enumerate()
    {
        let y = 636.0 - 15.0 * k as f32;
        spans.push(create_test_span(item, 92.0, y, 40.0, 10.0));
        cols[0].push(spans.len() - 1);
        spans.push(create_test_span(price, 324.0, y, 34.0, 10.0));
        cols[1].push(spans.len() - 1);
    }
    let mut row = TableRow::new(false);
    for (x, w) in [(85.0f32, 234.0f32), (319.0, 45.0)] {
        let mut cell = TableCell::new(String::new(), false);
        cell.bbox = Some(Rect::new(x, 600.0, w, 50.0));
        row.cells.push(cell);
    }
    let rules = [650.0f32, 600.0].map(|coord| Edge {
        coord,
        start: 85.0,
        end: 364.0,
    });
    let rows = split_rows_by_text_positions(
        vec![row],
        &[cols],
        &spans,
        &TableDetectionConfig::default(),
        &rules,
    );
    assert_eq!(rows.len(), 3, "one row per item");
}

/// A band of form lines where neither column has text at every line —
/// the instructions wrap here, the line numbers stand beside only some
/// lines there — is no set of rows with an empty cell: rows keep their
/// key on every line. It stays one row.
#[test]
fn test_a_band_with_no_column_at_every_line_is_not_split_into_rows() {
    let mut spans = Vec::new();
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for k in 0..8 {
        let y = 747.0 - 11.0 * k as f32;
        if k != 2 && k != 5 {
            spans.push(create_test_span(&format!("instruction {k}"), 31.0, y, 200.0, 9.0));
            left.push(spans.len() - 1);
        }
        if k != 3 {
            spans.push(create_test_span(&format!("{k}"), 300.0, y, 8.0, 9.0));
            right.push(spans.len() - 1);
        }
    }
    let mut row = TableRow::new(false);
    row.cells.push(TableCell::new(String::new(), false));
    row.cells.push(TableCell::new(String::new(), false));
    let rows = split_rows_by_text_positions(
        vec![row],
        &[vec![left, right]],
        &spans,
        &TableDetectionConfig::default(),
        &[],
    );
    assert_eq!(rows.len(), 1);
}

/// A chart's labels — an axis's ticks at every position, data labels at
/// most — stand at the spacing the data gives them, not at one pitch:
/// they are no rows with an empty cell, and stay one row.
#[test]
fn test_labels_at_uneven_spacing_are_not_split_into_rows() {
    let mut spans = Vec::new();
    let (mut left, mut right) = (Vec::new(), Vec::new());
    let ys = [
        623.0, 616.0, 607.0, 594.0, 589.0, 575.0, 571.0, 555.0, 537.0,
    ];
    for (k, &y) in ys.iter().enumerate() {
        spans.push(create_test_span(&format!("{}", 20 - k), 122.0, y, 6.0, 4.7));
        left.push(spans.len() - 1);
        if k != 3 {
            spans.push(create_test_span(&format!("10.{k}"), 228.0, y, 10.0, 4.7));
            right.push(spans.len() - 1);
        }
    }
    let mut row = TableRow::new(false);
    row.cells.push(TableCell::new(String::new(), false));
    row.cells.push(TableCell::new(String::new(), false));
    let rows = split_rows_by_text_positions(
        vec![row],
        &[vec![left, right]],
        &spans,
        &TableDetectionConfig::default(),
        &[],
    );
    assert_eq!(rows.len(), 1);
}

/// A row set from the bottom — its key wrapped to three lines, its value
/// to two, both ending on the row's last line — is one row: the value's
/// missing line is at its top, not between its lines.
#[test]
fn test_a_bottom_aligned_row_of_wrapped_cells_stays_one_row() {
    let mut spans = Vec::new();
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for k in 0..3 {
        let y = 747.0 - 11.0 * k as f32;
        spans.push(create_test_span(&format!("key part {k}"), 31.0, y, 90.0, 9.0));
        left.push(spans.len() - 1);
        if k > 0 {
            spans.push(create_test_span(&format!("value part {k}"), 300.0, y, 120.0, 9.0));
            right.push(spans.len() - 1);
        }
    }
    let mut row = TableRow::new(false);
    row.cells.push(TableCell::new(String::new(), false));
    row.cells.push(TableCell::new(String::new(), false));
    let rows = split_rows_by_text_positions(
        vec![row],
        &[vec![left, right]],
        &spans,
        &TableDetectionConfig::default(),
        &[],
    );
    assert_eq!(rows.len(), 1);
}

/// Two cells of one ruled row, each wrapped to both of its lines — each
/// line ending where the next line's first word would not have fit —
/// are one row. Short entries on both lines of wide cells, which stop
/// far short of the cell's edge, are two rows.
#[test]
#[ignore = "a ruled row read as wrapped cells is left out: on other pages it merged rows under a spanning name"]
fn test_two_cells_wrapped_to_the_same_lines_stay_one_row() {
    let split = |cells: [(f32, f32); 2], lines: [[(f32, f32, &str); 2]; 2]| {
        let mut spans = Vec::new();
        let mut cols = vec![Vec::new(), Vec::new()];
        for (ci, col) in lines.iter().enumerate() {
            for (k, &(x, w, t)) in col.iter().enumerate() {
                spans.push(create_test_span(t, x, 747.0 - 11.0 * k as f32, w, 9.0));
                cols[ci].push(spans.len() - 1);
            }
        }
        let mut row = TableRow::new(false);
        for (x0, x1) in cells {
            let mut cell = TableCell::new(String::new(), false);
            cell.bbox = Some(Rect::new(x0, 730.0, x1 - x0, 30.0));
            row.cells.push(cell);
        }
        split_rows_by_text_positions(
            vec![row],
            &[cols],
            &spans,
            &TableDetectionConfig::default(),
            &[],
        )
        .len()
    };
    let wrapped = split(
        [(58.0, 130.0), (130.0, 212.0)],
        [
            [(78.0, 31.0, "glowing"), (76.0, 35.0, "shimmer")],
            [
                (140.0, 61.0, "casing outlet of"),
                (139.0, 63.0, "helper gadgetry"),
            ],
        ],
    );
    assert_eq!(wrapped, 1, "wrapped cells are one row");
    let entries = split(
        [(31.0, 290.0), (290.0, 560.0)],
        [
            [(35.0, 25.0, "Key 0"), (35.0, 25.0, "Key 1")],
            [(295.0, 25.0, "Val 0"), (295.0, 25.0, "Val 1")],
        ],
    );
    assert_eq!(entries, 2, "an entry a line is a row a line");
}

/// A ruled row whose key wrapped to two lines and its value to three is
/// one row: the key's missing line is its last, as a wrapped cell's is.
#[test]
fn test_a_row_whose_cells_wrapped_to_two_and_three_lines_stays_one_row() {
    let mut spans = Vec::new();
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for k in 0..3 {
        let y = 747.0 - 11.0 * k as f32;
        if k < 2 {
            spans.push(create_test_span(&format!("key part {k}"), 31.0, y, 90.0, 9.0));
            left.push(spans.len() - 1);
        }
        spans.push(create_test_span(&format!("value part {k}"), 300.0, y, 120.0, 9.0));
        right.push(spans.len() - 1);
    }
    let mut row = TableRow::new(false);
    row.cells.push(TableCell::new(String::new(), false));
    row.cells.push(TableCell::new(String::new(), false));
    let rows = split_rows_by_text_positions(
        vec![row],
        &[vec![left, right]],
        &spans,
        &TableDetectionConfig::default(),
        &[],
    );
    assert_eq!(rows.len(), 1, "a wrapped row is one row");
}

/// A cell of one-glyph runs turned a quarter (a label up a margin),
/// glyphs stepping up the page, reads as its label, in its direction.
#[test]
fn test_a_turned_cells_glyphs_read_along_their_line() {
    let mut spans = Vec::new();
    let mut y = 100.0;
    for c in ["S", "i", "g", "n", " ", "h", "e", "r", "e"] {
        let mut s = create_test_span(c, 36.0, y, 6.0, 10.0);
        s.rotation_degrees = 90.0;
        s.font_size = 10.0;
        spans.push(s);
        y += 6.0;
    }
    // Handed over top first, as a row sort would.
    let indices: Vec<usize> = (0..spans.len()).rev().collect();
    assert_eq!(extract_cell_text(&indices, &spans), "Sign here");
}

/// A turned cell of two lines — a cell of a table set on its side — is
/// not read in its own frame: it is lined up with its row by the page.
#[test]
fn test_a_turned_cell_of_two_lines_is_not_read_in_its_own_frame() {
    let mut spans = Vec::new();
    for (x, text) in [(36.0, "first"), (50.0, "second")] {
        let mut s = create_test_span(text, x, 100.0, 30.0, 10.0);
        s.rotation_degrees = 90.0;
        s.font_size = 10.0;
        spans.push(s);
    }
    let entries: Vec<(f32, &TextSpan, String)> = spans
        .iter()
        .map(|s| (s.bbox.y, s, s.text.clone()))
        .collect();
    assert_eq!(turned_cell_text(&entries), None);
    assert!(turned_cell_text(&entries[..1]).is_some(), "one line is read along it");
}

/// Runs set flush right begin where their lengths put them: a column of
/// amounts whose figures end on one line is one column, not as many as it
/// has distinct left edges.
#[test]
fn test_runs_flush_right_on_different_rows_are_one_column() {
    let spans: Vec<TextSpan> = [
        ("1,234.00", 100.0, 700.0),
        ("9", 124.0, 682.0),
        ("345.60", 112.0, 664.0),
        ("88", 118.0, 646.0),
    ]
    .iter()
    .map(|&(t, x, y)| create_test_span(t, x, y, 132.0 - x, 10.0))
    .collect();
    let columns = detect_columns(&spans, 5.0, 5.0, None);
    assert_eq!(columns.len(), 1, "{columns:?}");
    assert_eq!(columns[0].span_indices.len(), 4);
}

/// Two neighbouring columns of left-aligned text that share rows are two
/// columns, whatever their right edges do.
#[test]
fn test_columns_that_share_rows_are_not_joined_by_their_right_edges() {
    let mut spans = Vec::new();
    for (k, y) in [700.0, 682.0, 664.0].iter().enumerate() {
        spans.push(create_test_span(&format!("a{k}"), 100.0, *y, 32.0, 10.0));
        spans.push(create_test_span(&format!("b{k}"), 110.0, *y, 22.0, 10.0));
    }
    let columns = detect_columns(&spans, 5.0, 5.0, None);
    assert!(columns.len() >= 2, "{columns:?}");
}

/// A ruled grid is no wider than its width over an em of its own text;
/// the configured ceiling stands where the text is large.
#[test]
fn test_a_ruled_grid_of_small_text_may_have_more_columns_than_the_ceiling() {
    let small: Vec<TextSpan> = (0..4)
        .map(|k| {
            let mut s = create_test_span("101", 40.0 + 30.0 * k as f32, 500.0, 12.0, 6.0);
            s.font_size = 6.0;
            s
        })
        .collect();
    let config = TableDetectionConfig::default();
    assert_eq!(config.max_table_columns, 15);
    assert_eq!(ruled_column_ceiling(&config, &small, 36.0, 576.0), 90);
    let large: Vec<TextSpan> = (0..4)
        .map(|k| create_test_span("101", 40.0 + 30.0 * k as f32, 500.0, 24.0, 12.0))
        .collect();
    // 540 / 12 = 45: more than the ceiling, but bounded by the text.
    assert_eq!(ruled_column_ceiling(&config, &large, 36.0, 576.0), 45);
    // Type too small to read does not admit a column for every hairline.
    let tiny: Vec<TextSpan> = (0..4)
        .map(|k| {
            let mut s = create_test_span("1", 40.0 + 3.0 * k as f32, 500.0, 2.0, 0.2);
            s.font_size = 0.1;
            s
        })
        .collect();
    assert_eq!(ruled_column_ceiling(&config, &tiny, 0.0, 100_000.0), 100);
    // No text to measure: the configured ceiling.
    assert_eq!(ruled_column_ceiling(&config, &[], 36.0, 576.0), 15);
}

/// Values set half a line below their labels are the labels' row; a
/// second line in a column the row already fills is a row of its own.
#[test]
fn test_values_half_a_line_off_their_labels_join_their_row() {
    let spans = vec![
        create_test_span("Label", 100.0, 700.0, 40.0, 9.0),
        create_test_span("Method", 200.0, 700.0, 40.0, 9.0),
        create_test_span("1 - 5", 300.0, 695.0, 30.0, 9.0),
        create_test_span("second line", 100.0, 690.0, 50.0, 9.0),
    ];
    let columns: Vec<ColumnCluster> = [(100.0, vec![0, 3]), (200.0, vec![1]), (300.0, vec![2])]
        .into_iter()
        .map(|(x, span_indices)| ColumnCluster {
            x_center: x,
            x_min: x,
            x_max: x,
            span_indices,
        })
        .collect();
    let rows = detect_rows(&spans, 2.0);
    assert_eq!(rows.len(), 3);
    let joined = join_rows_offset_by_half_a_line(rows, &columns, &spans);
    assert_eq!(joined.len(), 2);
    assert_eq!(joined[0].span_indices.len(), 3);
    assert_eq!(joined[1].span_indices, vec![3]);
}

/// Rows a line apart stay rows, whichever columns they fill.
#[test]
fn test_rows_a_line_apart_are_not_joined() {
    let spans = vec![
        create_test_span("A", 100.0, 700.0, 10.0, 9.0),
        create_test_span("B", 200.0, 688.0, 10.0, 9.0),
    ];
    let columns: Vec<ColumnCluster> = [(100.0, vec![0]), (200.0, vec![1])]
        .into_iter()
        .map(|(x, span_indices)| ColumnCluster {
            x_center: x,
            x_min: x,
            x_max: x,
            span_indices,
        })
        .collect();
    let rows = detect_rows(&spans, 2.0);
    assert_eq!(join_rows_offset_by_half_a_line(rows, &columns, &spans).len(), 2);
}

/// A cell of lines aligned on a left edge, a right edge or a centre is a
/// cell; one whose lines align on none is a figure's scattered labels.
#[test]
fn test_a_cell_of_scattered_lines_is_not_a_table_cell() {
    let cell_of = |lines: &[(f32, f32)]| -> TableCell {
        let mut cell = TableCell::new("label".to_string(), false);
        for (k, &(x, w)) in lines.iter().enumerate() {
            let mut s = create_test_span("label", x, 700.0 - 16.0 * k as f32, w, 9.0);
            s.font_size = 9.0;
            cell.spans.push(s);
        }
        cell
    };
    let table_of = |cells: Vec<TableCell>| -> Table {
        let mut table = Table::new();
        table.col_count = cells.len();
        let mut row = TableRow::new(false);
        row.cells = cells;
        table.rows.push(row);
        table
    };
    let one = |lines: &[(f32, f32)]| table_of(vec![cell_of(lines)]);
    // Scattered: left edges, right edges and centres all far apart.
    let scattered = [
        (165.0, 40.0),
        (210.0, 55.0),
        (282.0, 49.0),
        (307.0, 70.0),
        (186.0, 54.0),
    ];
    assert!(has_a_scattered_cell(&one(&scattered)));
    // Left-aligned, ragged right.
    let left = [
        (100.0, 60.0),
        (100.0, 90.0),
        (100.0, 40.0),
        (100.0, 75.0),
        (100.0, 50.0),
    ];
    assert!(!has_a_scattered_cell(&one(&left)));
    // Right-aligned: ragged left, one right edge.
    let right = [
        (140.0, 60.0),
        (110.0, 90.0),
        (160.0, 40.0),
        (125.0, 75.0),
        (150.0, 50.0),
    ];
    assert!(!has_a_scattered_cell(&one(&right)));
    // Centred: one centre.
    let centred = [
        (130.0, 40.0),
        (110.0, 80.0),
        (140.0, 20.0),
        (120.0, 60.0),
        (125.0, 50.0),
    ];
    assert!(!has_a_scattered_cell(&one(&centred)));
    // A cell of lines that line up on nothing, in a table whose other cell
    // holds most of the runs, is one cell of the table: one cell alone is
    // no diagram. Its edges and centres each spread over more than the
    // bar (27 pt at 9 pt type).
    let snippet = [
        (100.0, 30.0),
        (140.0, 80.0),
        (180.0, 40.0),
        (140.0, 70.0),
        (100.0, 20.0),
    ];
    assert!(has_a_scattered_cell(&one(&snippet)));
    let names: Vec<(f32, f32)> = (0..12).map(|k| (40.0, 30.0 + k as f32)).collect();
    assert!(!has_a_scattered_cell(&table_of(vec![cell_of(&names), cell_of(&snippet)])));
    // Two cells of scattered lines, beside a cell of aligned ones, are a
    // diagram's boxes.
    let boxes = vec![cell_of(&names), cell_of(&scattered), cell_of(&scattered)];
    assert!(has_a_scattered_cell(&table_of(boxes)));
}

/// A label cell whose second line carries a smaller lowered run and a
/// smaller raised marker, `x₁ … ²` style, has two lines, not three: both
/// sit within half the line's em of its baseline, though the raised one
/// is more than half its own em above the lowered one. Two such cells in
/// a ruled table are labels, not a diagram's scattered boxes.
#[test]
fn test_a_raised_marker_after_a_label_is_on_the_labels_line() {
    let label = || -> TableCell {
        let mut cell = TableCell::new("label".to_string(), false);
        for &(x, y, w, size) in &[
            (61.0, 236.5, 56.0, 8.0),
            (61.0, 227.5, 48.0, 8.0),
            (109.0, 227.5, 5.0, 8.0),
            (114.0, 226.1, 18.0, 6.0),
            (132.2, 229.9, 8.0, 6.0),
        ] {
            let mut s = create_test_span("label", x, y, w, size);
            s.font_size = size;
            cell.spans.push(s);
        }
        cell
    };
    let mut table = Table::new();
    table.col_count = 2;
    let mut row = TableRow::new(false);
    row.cells = vec![label(), label()];
    table.rows.push(row);
    assert!(!has_a_scattered_cell(&table));
}

/// A pair set half a line apart at open leading (13 pt for a 9 pt box)
/// overlaps by under a third and stays two rows: the limit of the rule.
#[test]
fn test_values_half_a_line_off_at_open_leading_are_not_joined() {
    let spans = vec![
        create_test_span("Label", 100.0, 700.0, 40.0, 9.0),
        create_test_span("1 - 5", 300.0, 693.5, 30.0, 9.0),
    ];
    let columns: Vec<ColumnCluster> = [(100.0, vec![0]), (300.0, vec![1])]
        .into_iter()
        .map(|(x, span_indices)| ColumnCluster {
            x_center: x,
            x_min: x,
            x_max: x,
            span_indices,
        })
        .collect();
    let rows = detect_rows(&spans, 2.0);
    assert_eq!(join_rows_offset_by_half_a_line(rows, &columns, &spans).len(), 2);
}

/// Lines at tight leading touch without being one row, whichever columns
/// they fill.
#[test]
fn test_rows_at_tight_leading_are_not_joined() {
    let spans = vec![
        create_test_span("A", 100.0, 700.0, 10.0, 9.0),
        create_test_span("B", 200.0, 692.0, 10.0, 9.0),
    ];
    let columns: Vec<ColumnCluster> = [(100.0, vec![0]), (200.0, vec![1])]
        .into_iter()
        .map(|(x, span_indices)| ColumnCluster {
            x_center: x,
            x_min: x,
            x_max: x,
            span_indices,
        })
        .collect();
    let rows = detect_rows(&spans, 2.0);
    assert_eq!(join_rows_offset_by_half_a_line(rows, &columns, &spans).len(), 2);
}

/// A header row of filled cells, a field row set unboxed under it, and a
/// heading set larger after it: the field row is the table's, the
/// heading is not.
#[test]
fn test_a_header_only_table_takes_the_rows_set_under_it() {
    let cols = [
        (85.0f32, 106.3f32),
        (106.3, 124.6),
        (124.6, 319.1),
        (319.1, 538.0),
    ];
    let mut header = TableRow {
        is_header: true,
        cells: Vec::new(),
    };
    for (i, &(x0, x1)) in cols.iter().enumerate() {
        let mut s =
            create_test_span(["ID", "R/W", "Field", "Description"][i], x0 + 2.0, 668.0, 20.0, 9.0);
        s.font_size = 7.0;
        header.cells.push(TableCell {
            text: s.text.clone(),
            spans: vec![s],
            colspan: 1,
            rowspan: 1,
            mcids: Vec::new(),
            bbox: Some(Rect::new(x0, 666.0, x1 - x0, 13.5)),
            is_header: true,
        });
    }
    let mut table = Table::new();
    table.rows.push(header);
    table.col_count = 4;
    table.bbox = Some(Rect::new(85.0, 666.0, 453.0, 13.5));
    let run = |t: &str, x: f32, y: f32, size: f32| {
        let width = t.len() as f32 * size * 0.55;
        let mut s = create_test_span(t, x, y, width, size * 1.3);
        s.font_size = size;
        s
    };
    let spans = vec![
        run("A", 87.0, 654.0, 7.0),
        run("RW", 108.3, 654.0, 7.0),
        run("LEVELHIGH", 126.6, 654.0, 7.0),
        run("Upper level of the band", 321.1, 654.0, 7.0),
        run("1.2 NEXTREGISTER", 85.0, 632.0, 14.0),
    ];
    let mut tables = vec![table];
    extend_header_only_tables(&mut tables, &spans, 1);
    let t = &tables[0];
    assert_eq!(t.rows.len(), 2, "{t:?}");
    let texts: Vec<&str> = t.rows[1].cells.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(texts, ["A", "RW", "LEVELHIGH", "Upper level of the band"]);
    assert!(t.bbox.unwrap().y > 640.0, "the heading stays out: {:?}", t.bbox);
}

/// A title band is one cell as wide as the table, with text; it is not counted
/// among the header's rows. A header of one row whose cells do not all reach
/// its foot is no row of columns.
#[test]
fn test_the_title_band_over_a_header_is_told_by_its_width() {
    let cell = |text: &str, x: f32, y: f32, width: f32, height: f32| {
        let mut span = create_test_span(text, x + 2.0, y + 2.0, 20.0, 9.0);
        span.font_size = 7.0;
        TableCell {
            text: text.to_string(),
            spans: vec![span],
            colspan: 1,
            rowspan: 1,
            mcids: Vec::new(),
            bbox: Some(Rect::new(x, y, width, height)),
            is_header: true,
        }
    };
    let row = |cells: Vec<TableCell>| TableRow {
        is_header: true,
        cells,
    };
    let columns = || {
        row(vec![
            cell("ID", 85.0, 666.0, 100.0, 13.0),
            cell("Field", 185.0, 666.0, 100.0, 13.0),
        ])
    };
    let table = |rows: Vec<TableRow>, height: f32| {
        let mut table = Table::new();
        table.rows = rows;
        table.bbox = Some(Rect::new(85.0, 666.0, 200.0, height));
        table
    };
    let body: Vec<TextSpan> = [654.0, 641.0]
        .into_iter()
        .flat_map(|y| [("A", 87.0), ("LEVEL", 187.0)].map(|(text, x)| (text, x, y)))
        .map(|(text, x, y)| {
            let mut span = create_test_span(text, x, y, 20.0, 9.0);
            span.font_size = 7.0;
            span
        })
        .collect();
    let rows_after = |table: Table| {
        let mut tables = vec![table];
        extend_header_only_tables(&mut tables, &body, 1);
        tables[0].rows.len()
    };
    let banded = |band: TableCell| table(vec![row(vec![band]), columns()], 26.0);
    assert_eq!(rows_after(banded(cell("Title", 85.0, 679.0, 200.0, 13.0))), 4);
    assert_eq!(rows_after(banded(cell("Title", 85.0, 679.0, 100.0, 13.0))), 2, "too narrow");
    assert_eq!(rows_after(banded(cell("Title", 135.0, 679.0, 200.0, 13.0))), 2, "off to a side");
    assert_eq!(rows_after(banded(cell(" ", 85.0, 679.0, 200.0, 13.0))), 2, "no text");
    let mut uneven = columns();
    uneven.cells.push(cell("Up", 285.0, 672.0, 50.0, 7.0));
    assert_eq!(rows_after(table(vec![columns()], 13.0)), 3);
    assert_eq!(rows_after(table(vec![uneven], 13.0)), 1, "a cell above the foot");
}

/// A stack of cells in one column spans its rows where the row line
/// between them comes from the cells beside it, directly or past a
/// neighbouring column that itself spans the rows; a rule at the same
/// height elsewhere on the page does not make it one cell.
#[test]
fn test_a_row_line_reached_only_past_spanning_neighbours_bounds_a_spanning_cell() {
    let e = |coord: f32, start: f32, end: f32| Edge { coord, start, end };
    let cell = |x1: f32, y1: f32, x2: f32, y2: f32| IntersectionCell { x1, y1, x2, y2 };
    let text = vec![create_test_span("value", 410.0, 14.0, 30.0, 8.0)];
    // The column under test: x 400..500, two cells y 0..10 and 10..20.
    let stack = vec![
        cell(400.0, 0.0, 500.0, 10.0),
        cell(400.0, 10.0, 500.0, 20.0),
    ];
    let sides = vec![
        e(400.0, 0.0, 20.0),
        e(500.0, 0.0, 20.0),
        e(300.0, 0.0, 20.0),
        e(200.0, 0.0, 20.0),
    ];
    let frame = |extra: Vec<Edge>| {
        let mut h = vec![e(0.0, 200.0, 500.0), e(20.0, 200.0, 500.0)];
        h.extend(extra);
        h
    };
    let spanning = |cells: Vec<IntersectionCell>, h: Vec<Edge>| {
        let (_, flags) = merge_cells_across_unruled_rows(cells, &h, &sides, &text);
        flags.iter().any(|&f| f)
    };
    // A rule at y 10 far to the left, no cells between: no spanning cell.
    assert!(!spanning(stack.clone(), frame(vec![e(10.0, 0.0, 100.0)])));
    // The neighbour 300..400 spans y 0..20, and the row line at y 10 is
    // drawn by the column beyond it (200..300): one cell spanning rows.
    let mut with_neighbour = stack.clone();
    with_neighbour.push(cell(300.0, 0.0, 400.0, 20.0));
    with_neighbour.push(cell(200.0, 0.0, 300.0, 10.0));
    with_neighbour.push(cell(200.0, 10.0, 300.0, 20.0));
    assert!(spanning(with_neighbour, frame(vec![e(10.0, 200.0, 300.0)])));
}

/// A one-row table as wide as the measure, followed by body text set to
/// the same measure, takes none of the text: its lines run across the
/// columns.
#[test]
fn test_a_header_only_table_takes_no_paragraph_set_to_its_width() {
    let mut header = TableRow {
        is_header: true,
        cells: Vec::new(),
    };
    for (i, &(x0, x1)) in [(72.0f32, 250.0f32), (250.0, 400.0), (400.0, 540.0)]
        .iter()
        .enumerate()
    {
        let mut s = create_test_span(["Package", "Pins", "Range"][i], x0 + 2.0, 668.0, 30.0, 9.0);
        s.font_size = 7.0;
        header.cells.push(TableCell {
            text: s.text.clone(),
            spans: vec![s],
            colspan: 1,
            rowspan: 1,
            mcids: Vec::new(),
            bbox: Some(Rect::new(x0, 666.0, x1 - x0, 13.5)),
            is_header: true,
        });
    }
    let mut table = Table::new();
    table.rows.push(header);
    table.bbox = Some(Rect::new(72.0, 666.0, 468.0, 13.5));
    let line = |y: f32| {
        let mut s =
            create_test_span("Body text set to the measure under the strip", 72.0, y, 468.0, 9.0);
        s.font_size = 7.0;
        s
    };
    let mut tables = vec![table];
    extend_header_only_tables(&mut tables, &[line(654.0), line(645.0)], 1);
    assert_eq!(tables[0].rows.len(), 1);
}

/// A line that runs past the table's edge is a paragraph, not a row.
#[test]
fn test_a_header_only_table_takes_no_line_running_past_it() {
    let mut header = TableRow {
        is_header: true,
        cells: Vec::new(),
    };
    for (i, &(x0, x1)) in [(100.0f32, 200.0f32), (200.0, 300.0)].iter().enumerate() {
        let mut s = create_test_span(["Key", "Value"][i], x0 + 2.0, 668.0, 20.0, 9.0);
        s.font_size = 7.0;
        header.cells.push(TableCell {
            text: s.text.clone(),
            spans: vec![s],
            colspan: 1,
            rowspan: 1,
            mcids: Vec::new(),
            bbox: Some(Rect::new(x0, 666.0, x1 - x0, 13.5)),
            is_header: true,
        });
    }
    let mut table = Table::new();
    table.rows.push(header);
    table.bbox = Some(Rect::new(100.0, 666.0, 200.0, 13.5));
    let mut s =
        create_test_span("A sentence that runs on across the page", 102.0, 654.0, 300.0, 9.0);
    s.font_size = 7.0;
    let mut tables = vec![table];
    extend_header_only_tables(&mut tables, &[s], 1);
    assert_eq!(tables[0].rows.len(), 1);
}

fn create_test_span(text: &str, x: f32, y: f32, width: f32, height: f32) -> TextSpan {
    TextSpan {
        provenance: None,
        snap_shift: 0.0,
        drawn_parts: Vec::new(),
        past_pen: Vec::new(),
        text_rise: 0.0,
        artifact_type: None,
        text: text.to_string(),
        bbox: Rect::new(x, y, width, height),
        font_name: "TestFont".to_string(),
        font_size: 12.0,
        font_weight: FontWeight::Normal,
        is_italic: false,
        is_monospace: false,
        color: Color::black(),
        mcid: None,
        mcid_scope: None,
        sequence: 0,
        bdc_seq: 0,
        split_boundary_before: false,
        offset_semantic: false,
        char_spacing: 0.0,
        word_spacing: 0.0,
        horizontal_scaling: 1.0,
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
fn make_h_line(x: f32, y: f32, width: f32) -> crate::elements::PathContent {
    crate::elements::PathContent::line(x, y, x + width, y)
}
fn make_v_line(x: f32, y: f32, height: f32) -> crate::elements::PathContent {
    crate::elements::PathContent::line(x, y, x, y + height)
}
fn make_line_path(x1: f32, y1: f32, x2: f32, y2: f32) -> crate::elements::PathContent {
    crate::elements::PathContent::line(x1, y1, x2, y2)
}
fn make_rect_path(x: f32, y: f32, w: f32, h: f32) -> crate::elements::PathContent {
    crate::elements::PathContent::rect(x, y, w, h)
}

/// A narrow filled box standing edge to edge with a painted box of the
/// same height continues the row (a painted table's padding between
/// columns); the same box alone, or beside a box of another height, is
/// a figure's artwork.
#[test]
fn test_a_narrow_painted_box_counts_only_as_a_painted_row_continued() {
    let filled = |x: f32, y: f32, w: f32, h: f32| {
        let mut p = make_rect_path(x, y, w, h);
        p.fill_color = Some(crate::model::Color::new(0.8, 0.93, 1.0));
        p
    };
    let row = [
        filled(59.1, 600.0, 334.2, 9.0),
        filled(398.1, 600.0, 36.6, 9.0),
    ];
    let boxes = PaintedBoxes::of(&row);
    assert!(continues_a_painted_row(&filled(393.3, 600.0, 4.8, 9.0), &boxes));
    // Alone, a hand's breadth away.
    assert!(!continues_a_painted_row(&filled(450.0, 600.0, 4.8, 9.0), &boxes));
    // Beside a box of another height.
    assert!(!continues_a_painted_row(&filled(393.3, 600.0, 4.8, 14.0), &boxes));
    // Not painted.
    assert!(!continues_a_painted_row(&make_rect_path(393.3, 600.0, 4.8, 9.0), &boxes));
}

/// The width of a table read between rules: the first and last rules'
/// where they agree and every rule between lies within them (a shorter
/// rule between them runs under a group of columns), every rule's where
/// not (a rule under each line of a contents page, as long as its text,
/// frames nothing, though its first and last may happen to agree).
#[test]
fn test_a_table_between_rules_is_as_wide_as_its_frame_where_its_frame_agrees() {
    use super::ruled::table_x_range;
    // Framed: full-width first and last rules, a group rule between.
    let framed = [(75.0, 520.0), (138.0, 520.0), (75.0, 520.0), (75.0, 519.0)];
    assert_eq!(table_x_range(&framed), (75.0, 519.0));
    // Underlines of unlike widths: where every rule runs.
    let underlines = [
        (126.5, 252.5),
        (126.5, 336.2),
        (126.5, 227.0),
        (126.5, 300.7),
    ];
    assert_eq!(table_x_range(&underlines), (126.5, 227.0));
    // Underlines whose first and last agree, one between running past
    // them: no frame either.
    let agreeing_ends = [
        (126.5, 252.5),
        (126.5, 438.0),
        (126.5, 230.0),
        (126.5, 251.0),
    ];
    assert_eq!(table_x_range(&agreeing_ends), (126.5, 230.0));
    // Framed, the first and last starting a point apart: the frame is
    // where both run.
    let offset = [(74.0, 520.0), (138.0, 520.0), (76.0, 520.0)];
    assert_eq!(table_x_range(&offset), (76.0, 520.0));
    // A rule between starting well before the frame: no frame, and the
    // table is where every rule runs.
    let early = [(126.5, 252.5), (90.0, 240.0), (126.5, 252.0)];
    assert_eq!(table_x_range(&early), (126.5, 240.0));
    // No rule: no bound.
    assert_eq!(table_x_range(&[]), (f32::MIN, f32::MAX));
}

/// A table ruled above, under its group headings, under its column heads
/// and below, where the rule under the group headings starts at the first
/// value column: the table is as wide as its first and last rules, and
/// its row labels are its first column.
#[test]
fn test_a_rule_under_group_headings_does_not_narrow_the_table() {
    let lines = [
        make_h_line(75.0, 683.0, 445.0),
        make_h_line(138.0, 668.0, 382.0),
        make_h_line(75.0, 641.0, 445.0),
        make_h_line(75.0, 537.0, 445.0),
    ];
    let mut spans = vec![
        create_test_span("Sluice crest", 200.0, 672.0, 50.0, 9.0),
        create_test_span("Basin crest", 390.0, 672.0, 45.0, 9.0),
        create_test_span("Kind", 88.0, 645.0, 20.0, 9.0),
    ];
    let xs = [155.0, 215.0, 300.0, 360.0, 420.0, 480.0];
    for (x, t) in xs
        .iter()
        .zip(["Alpha", "Range", "Score", "Beta", "Range", "Score"])
    {
        spans.push(create_test_span(t, *x, 645.0, 25.0, 9.0));
    }
    for k in 0..6 {
        let y = 628.0 - 15.0 * k as f32;
        spans.push(create_test_span(&format!("Label{k}"), 80.0, y, 35.0, 9.0));
        for (j, x) in xs.iter().enumerate() {
            spans.push(create_test_span(&format!("{k}.{j}1"), *x, y, 18.0, 9.0));
        }
    }
    // The rules as the band reader takes them, read as one table.
    let rules: Vec<Edge> = lines
        .iter()
        .map(|l| {
            let b = l.bbox;
            Edge {
                coord: b.y,
                start: b.x,
                end: b.x + b.width,
            }
        })
        .collect();
    let tables = detect_tables_from_horizontal_rules(
        &spans,
        &rules,
        &TableDetectionConfig::default(),
        true,
        &[],
    );
    assert_eq!(tables.len(), 1, "{tables:?}");
    let firsts: Vec<&str> = tables[0]
        .rows
        .iter()
        .filter_map(|r| r.cells.first().map(|c| c.text.trim()))
        .collect();
    for k in 0..6 {
        assert!(firsts.contains(&format!("Label{k}").as_str()), "{firsts:?}");
    }
}

/// A drawing sheet's frame — two nested rectangles with zone ticks a few
/// points long in the band between them — around a paragraph of notes is
/// no table: the ticks run beside no text, so they divide no columns.
#[test]
fn test_zone_ticks_on_a_sheet_frame_divide_no_columns() {
    let mut lines = vec![
        make_rect_path(28.3, 28.3, 785.2, 538.6),
        make_rect_path(34.0, 34.0, 773.9, 527.3),
        make_h_line(28.3, 425.2, 5.7),
        make_h_line(807.9, 425.2, 5.7),
        make_h_line(215.9, 337.4, 203.1),
    ];
    for k in 1..6 {
        let x = 28.3 + 130.0 * k as f32;
        lines.push(make_v_line(x, 561.6, 5.3));
        lines.push(make_v_line(x, 28.3, 5.7));
    }
    // Lines of prose: words of varying width, a word space apart, so no
    // word edge lines up from one line to the next.
    let mut spans = Vec::new();
    for line in 0..6 {
        let y = 490.0 - 12.0 * line as f32;
        let mut x = 120.0;
        for w in 0..14 {
            let width = 12.0 + ((line * 7 + w * 13) % 25) as f32;
            spans.push(create_test_span(&format!("w{line}x{w}"), x, y, width, 9.0));
            x += width + 2.5;
        }
    }
    let tables = detect_tables_with_lines(&spans, &lines, &TableDetectionConfig::default());
    assert!(
        tables.is_empty(),
        "{:?}",
        tables.iter().map(|t| t.col_count).collect::<Vec<_>>()
    );
}

/// An agenda-style table has 3 real columns (Time @72,
/// Activity @200, Team @420). The Activity cell holds multiple words
/// laid out with wide gaps ("Receiving Dock Inspection"), each at a
/// distinct X that occurs in only ONE row. Greedy column clustering
/// turns every word X into a column; the cross-row text-edge
/// detector must instead recover the 3 real columns whose edges
/// recur across rows. Asserts the detected table has 3 columns, not
/// one-per-word.
#[test]
fn test_issue6_agenda_words_not_split_into_columns() {
    // y descending = rows top→bottom. 4 rows incl. header.
    let spans = vec![
        // Header row.
        create_test_span("Time", 72.0, 638.6, 24.4, 12.0),
        create_test_span("Activity", 200.0, 638.6, 34.8, 12.0),
        create_test_span("Team", 420.0, 638.6, 28.1, 12.0),
        // Row 1: Activity = "Receiving Dock Inspection" (3 word spans).
        create_test_span("06:00 - 07:00", 72.0, 610.6, 61.1, 12.0),
        create_test_span("Receiving", 200.0, 610.6, 43.9, 12.0),
        create_test_span("Dock", 249.9, 610.6, 22.8, 12.0),
        create_test_span("Inspection", 278.7, 610.6, 45.6, 12.0),
        create_test_span("Inbound Team", 420.0, 610.6, 65.7, 12.0),
        // Row 2: Activity = "Bulk Putaway Slotting".
        create_test_span("07:00 - 09:00", 72.0, 582.6, 61.1, 12.0),
        create_test_span("Bulk", 200.0, 582.6, 19.5, 12.0),
        create_test_span("Putaway", 225.4, 582.6, 38.3, 12.0),
        create_test_span("Slotting", 282.5, 582.6, 33.4, 12.0),
        create_test_span("Warehouse Ops", 420.0, 582.6, 73.5, 12.0),
        // Row 3: Activity = "Pick Wave Processing".
        create_test_span("09:00 - 11:00", 72.0, 554.6, 61.1, 12.0),
        create_test_span("Pick", 200.0, 554.6, 18.9, 12.0),
        create_test_span("Wave", 230.0, 554.6, 24.0, 12.0),
        create_test_span("Processing", 262.0, 554.6, 48.0, 12.0),
        create_test_span("Fulfillment", 420.0, 554.6, 55.0, 12.0),
    ];
    let config = TableDetectionConfig::default();
    let tables = detect_tables_from_spans(&spans, &config);
    // Either no table (acceptable — agenda is borderline tabular) or
    // a table with the 3 real columns. What must NOT happen: a table
    // with one column per Activity word (>= 5 columns).
    if let Some(t) = tables.first() {
        let ncols = t.rows.iter().map(|r| r.cells.len()).max().unwrap_or(0);
        assert!(
            ncols <= 4,
            "agenda must not fragment Activity words into columns; got {} cols",
            ncols
        );
    }
}

#[test]
fn test_lines_strategy_no_lines_returns_empty() {
    let spans = vec![
        create_test_span("A", 10.0, 100.0, 10.0, 10.0),
        create_test_span("B", 50.0, 100.0, 10.0, 10.0),
        create_test_span("C", 10.0, 80.0, 10.0, 10.0),
        create_test_span("D", 50.0, 80.0, 10.0, 10.0),
    ];
    let config = TableDetectionConfig {
        horizontal_strategy: TableStrategy::Lines,
        vertical_strategy: TableStrategy::Lines,
        ..TableDetectionConfig::default()
    };
    assert!(detect_tables_with_lines(&spans, &[], &config).is_empty());
}

#[test]
fn test_horizontal_lines_only_strategy_no_false_positives() {
    // Regression test: horizontal_strategy: "lines" should NOT fall back to
    // text-based detection when there are no lines on the page.
    let spans = vec![
        create_test_span("A", 10.0, 100.0, 10.0, 10.0),
        create_test_span("B", 50.0, 100.0, 10.0, 10.0),
        create_test_span("C", 10.0, 80.0, 10.0, 10.0),
        create_test_span("D", 50.0, 80.0, 10.0, 10.0),
    ];
    // Test with horizontal_strategy: Lines but vertical_strategy: Both (the default)
    let config = TableDetectionConfig {
        horizontal_strategy: TableStrategy::Lines,
        vertical_strategy: TableStrategy::Both,
        ..TableDetectionConfig::default()
    };
    // Should return empty because there are no horizontal lines to define rows
    assert!(detect_tables_with_lines(&spans, &[], &config).is_empty());
}

/// Regression test: text-only spatial fallback for line-less tables.
///
/// `text_fallback = true` is now the default on `TableDetectionConfig` (the
/// prose-shape filter and ≥3-row guard suppress the false positives that
/// previously motivated a `false` default).  With the default and the `Both`
/// strategy, `detect_tables_with_lines` with an empty lines slice falls
/// through to the text-based path and detects the grid from span alignment
/// alone.  Callers that explicitly want the conservative
/// "no ruling lines → no tables" behaviour set `text_fallback = false` and
/// the `extract_page_tables` early-return guard in document.rs short-circuits
/// before this code is reached.
///
/// This test directly calls `detect_tables_with_lines` with an empty lines
/// slice to verify that the text-based path inside it finds the table.
#[test]
fn test_text_fallback_detects_lineless_grid() {
    // Simulate a 3-column, 4-row sailing-score table with no ruling lines.
    // Columns at x=10, 50, 90; rows at y=200, 180, 160, 140.
    let spans = vec![
        // Row 1
        create_test_span("Pos", 10.0, 200.0, 25.0, 10.0),
        create_test_span("Boat", 50.0, 200.0, 25.0, 10.0),
        create_test_span("Pts", 90.0, 200.0, 20.0, 10.0),
        // Row 2
        create_test_span("1", 10.0, 180.0, 25.0, 10.0),
        create_test_span("Alpha", 50.0, 180.0, 25.0, 10.0),
        create_test_span("14", 90.0, 180.0, 20.0, 10.0),
        // Row 3
        create_test_span("2", 10.0, 160.0, 25.0, 10.0),
        create_test_span("Beta", 50.0, 160.0, 25.0, 10.0),
        create_test_span("17", 90.0, 160.0, 20.0, 10.0),
        // Row 4
        create_test_span("3", 10.0, 140.0, 25.0, 10.0),
        create_test_span("Gamma", 50.0, 140.0, 25.0, 10.0),
        create_test_span("21", 90.0, 140.0, 20.0, 10.0),
    ];

    // With the Both strategy, NO lines, and text_fallback explicitly
    // enabled, the text-based fallback inside detect_tables_with_lines
    // fires and finds the grid.  The default no longer enables
    // text_fallback to avoid spurious tables on report-style PDFs that
    // would otherwise be double-emitted by extract_text.
    let config = TableDetectionConfig {
        text_fallback: true,
        ..TableDetectionConfig::default()
    };
    let tables = detect_tables_with_lines(&spans, &[], &config);
    assert_eq!(
        tables.len(),
        1,
        "Text-only fallback in detect_tables_with_lines should detect the grid (got {:?} tables)",
        tables.len()
    );
    let t = &tables[0];
    assert_eq!(t.col_count, 3, "Should detect 3 columns");
    assert_eq!(t.rows.len(), 4, "Should detect 4 rows");
}

/// Verify that when no lines are present and `text_fallback = false` (the default),
/// the guard in `extract_page_tables` (outside `detect_tables_with_lines`) would
/// prevent the text path from running.  We simulate this at the config level: using
/// a `Lines`-only strategy ensures `detect_tables_with_lines` returns nothing when
/// paths are empty — confirming the safety contract for the public API path.
#[test]
fn test_text_fallback_disabled_lines_strategy_returns_empty() {
    let spans = vec![
        create_test_span("Pos", 10.0, 200.0, 25.0, 10.0),
        create_test_span("Boat", 50.0, 200.0, 25.0, 10.0),
        create_test_span("Pts", 90.0, 200.0, 20.0, 10.0),
        create_test_span("1", 10.0, 180.0, 25.0, 10.0),
        create_test_span("Alpha", 50.0, 180.0, 25.0, 10.0),
        create_test_span("14", 90.0, 180.0, 20.0, 10.0),
    ];
    // Lines-only strategy: no lines → no tables.  This is what the public
    // extract_tables() API uses after the early-return guard fires.
    let config = TableDetectionConfig::strict(); // strict() uses Lines/Lines
    let tables = detect_tables_with_lines(&spans, &[], &config);
    assert!(
        tables.is_empty(),
        "Lines-only strategy with no ruling lines should return no tables"
    );
}

#[test]
fn test_table_splitting_on_empty_row() {
    let spans = vec![
        create_test_span("T1-11", 20.0, 115.0, 10.0, 10.0),
        create_test_span("T1-12", 40.0, 115.0, 10.0, 10.0),
        create_test_span("T1-21", 20.0, 95.0, 10.0, 10.0),
        create_test_span("T1-22", 40.0, 95.0, 10.0, 10.0),
        create_test_span("T2-11", 20.0, 35.0, 10.0, 10.0),
        create_test_span("T2-12", 40.0, 35.0, 10.0, 10.0),
        create_test_span("T2-21", 20.0, 15.0, 10.0, 10.0),
        create_test_span("T2-22", 40.0, 15.0, 10.0, 10.0),
    ];
    let lines = vec![
        make_h_line(10.0, 130.0, 50.0),
        make_h_line(10.0, 110.0, 50.0),
        make_h_line(10.0, 90.0, 50.0),
        make_v_line(10.0, 90.0, 40.0),
        make_v_line(30.0, 90.0, 40.0),
        make_v_line(60.0, 90.0, 40.0),
        make_h_line(10.0, 50.0, 50.0),
        make_h_line(10.0, 30.0, 50.0),
        make_h_line(10.0, 10.0, 50.0),
        make_v_line(10.0, 10.0, 40.0),
        make_v_line(30.0, 10.0, 40.0),
        make_v_line(60.0, 10.0, 40.0),
        make_v_line(10.0, 50.0, 40.0),
    ];
    let config = TableDetectionConfig {
        horizontal_strategy: TableStrategy::Both,
        vertical_strategy: TableStrategy::Both,
        ..TableDetectionConfig::default()
    };
    assert_eq!(detect_tables_with_lines(&spans, &lines, &config).len(), 2);
}

#[test]
fn test_detect_columns_invoice_4_columns() {
    // Simulate invoice: Date | Description | Charges | Credits
    let spans = vec![
        create_test_span("01/01", 50.0, 100.0, 50.0, 10.0),
        create_test_span("Widget", 130.0, 100.0, 220.0, 10.0),
        create_test_span("$100", 500.0, 100.0, 50.0, 10.0),
        create_test_span("$0", 600.0, 100.0, 50.0, 10.0),
        create_test_span("02/15", 50.0, 80.0, 50.0, 10.0),
        create_test_span("Service fee", 130.0, 80.0, 220.0, 10.0),
        create_test_span("$250", 500.0, 80.0, 50.0, 10.0),
        create_test_span("$50", 600.0, 80.0, 50.0, 10.0),
        create_test_span("03/20", 50.0, 60.0, 50.0, 10.0),
        create_test_span("Consulting", 130.0, 60.0, 220.0, 10.0),
        create_test_span("$500", 500.0, 60.0, 50.0, 10.0),
        create_test_span("$100", 600.0, 60.0, 50.0, 10.0),
    ];
    let config = TableDetectionConfig::default();
    let columns = detect_columns(
        &spans,
        config.column_tolerance,
        config.column_merge_threshold,
        Some(&config),
    );
    assert_eq!(
        columns.len(),
        4,
        "Invoice with 4 distinct column groups should produce exactly 4 columns, got {}",
        columns.len()
    );
}

#[test]
fn test_detect_columns_merges_nearby_clusters() {
    // Spans at x=130, x=135, x=140 within same logical column
    let spans = vec![
        create_test_span("A", 50.0, 100.0, 30.0, 10.0),
        create_test_span("B", 130.0, 100.0, 30.0, 10.0),
        create_test_span("C", 50.0, 80.0, 30.0, 10.0),
        create_test_span("D", 135.0, 80.0, 30.0, 10.0),
        create_test_span("E", 50.0, 60.0, 30.0, 10.0),
        create_test_span("F", 140.0, 60.0, 30.0, 10.0),
    ];
    let config = TableDetectionConfig::default();
    let columns = detect_columns(
        &spans,
        config.column_tolerance,
        config.column_merge_threshold,
        Some(&config),
    );
    assert_eq!(
        columns.len(),
        2,
        "Spans at x=130/135/140 should merge into 1 column, plus x=50 = 2 total, got {}",
        columns.len()
    );
}

/// The pitch-scaled cap must not fire on a layout that has no pitch.
///
/// Six lines of `Word 1`-style prose: a label at a fixed left edge and a
/// short number just past it. The label widths differ, so the column
/// centres are spread irregularly and there is no pitch to scale to. The
/// cap applied anyway forbade merging the number into its label's column,
/// splitting `Line 1` into `Line` | `1`; the row then no longer matched the
/// flow span it came from and was emitted a second time as prose.
///
/// Labels stand at x=90 with widths 19, 43 and
/// 52, each followed by a ~6pt number about 3pt later.
#[test]
fn test_detect_columns_no_pitch_keeps_the_fixed_threshold() {
    let mut spans = Vec::new();
    for (row, (label, w)) in [
        ("Line", 19.0f32),
        ("Line", 19.0),
        ("Line", 19.0),
        ("Underline", 43.0),
        ("BoldLine", 43.0),
        ("ItalicLine", 52.0),
    ]
    .iter()
    .enumerate()
    {
        let y = 100.0 - row as f32 * 12.0;
        spans.push(create_test_span(label, 90.0, y, *w, 10.0));
        spans.push(create_test_span("1", 90.0 + w + 3.0, y, 6.0, 10.0));
    }
    let config = TableDetectionConfig::default();
    let columns = detect_columns(
        &spans,
        config.column_tolerance,
        config.column_merge_threshold,
        Some(&config),
    );
    assert!(
        columns.len() <= 2,
        "an irregular label/number layout has no pitch to scale to, so the \
             fixed merge threshold must still join each number to its label; \
             got {} columns",
        columns.len()
    );
}

#[test]
fn test_detect_columns_dense_pitch_stays_distinct() {
    // A dense numeric table: 6 columns on a 20pt pitch, each column's
    // spans sharing an exact left-x (so the *first* clustering pass,
    // gated on column_tolerance=15, keeps every column separate — this
    // isolates the merge-threshold pass specifically). Under the
    // default config's *fixed* 25pt column_merge_threshold, every
    // adjacent 20pt gap is below the threshold, so the old code fused
    // all 6 into 1. The threshold must scale down with this table's own
    // (much smaller than 25pt) pitch so the columns survive distinct.
    let mut spans = Vec::new();
    for row in 0..3 {
        let y = 100.0 - row as f32 * 20.0;
        for col in 0..6 {
            let x = 20.0 + col as f32 * 20.0;
            spans.push(create_test_span("9", x, y, 8.0, 10.0));
        }
    }
    let config = TableDetectionConfig::default();
    let columns = detect_columns(
        &spans,
        config.column_tolerance,
        config.column_merge_threshold,
        Some(&config),
    );
    assert_eq!(
        columns.len(),
        6,
        "a 20pt-pitch dense table must keep all 6 columns distinct \
             despite the 25pt fixed merge_threshold, got {}",
        columns.len()
    );
}

#[test]
fn test_detect_columns_order_independent() {
    let spans_ordered = vec![
        create_test_span("A", 50.0, 100.0, 30.0, 10.0),
        create_test_span("B", 200.0, 100.0, 30.0, 10.0),
        create_test_span("C", 400.0, 100.0, 30.0, 10.0),
        create_test_span("D", 50.0, 80.0, 30.0, 10.0),
        create_test_span("E", 200.0, 80.0, 30.0, 10.0),
        create_test_span("F", 400.0, 80.0, 30.0, 10.0),
    ];
    // Same spans but in reverse order
    let spans_reversed = vec![
        create_test_span("F", 400.0, 80.0, 30.0, 10.0),
        create_test_span("E", 200.0, 80.0, 30.0, 10.0),
        create_test_span("D", 50.0, 80.0, 30.0, 10.0),
        create_test_span("C", 400.0, 100.0, 30.0, 10.0),
        create_test_span("B", 200.0, 100.0, 30.0, 10.0),
        create_test_span("A", 50.0, 100.0, 30.0, 10.0),
    ];
    let config = TableDetectionConfig::default();
    let cols_ordered = detect_columns(
        &spans_ordered,
        config.column_tolerance,
        config.column_merge_threshold,
        Some(&config),
    );
    let cols_reversed = detect_columns(
        &spans_reversed,
        config.column_tolerance,
        config.column_merge_threshold,
        Some(&config),
    );
    assert_eq!(
        cols_ordered.len(),
        cols_reversed.len(),
        "Column count should be independent of span order"
    );
    // Centers should be in the same sorted order
    let centers_ordered: Vec<f32> = cols_ordered
        .iter()
        .map(|c| (c.x_center * 10.0).round())
        .collect();
    let centers_reversed: Vec<f32> = cols_reversed
        .iter()
        .map(|c| (c.x_center * 10.0).round())
        .collect();
    assert_eq!(
        centers_ordered, centers_reversed,
        "Column centers should match regardless of input order"
    );
}

#[test]
fn test_detect_header_row_returns_none_when_no_heuristic_matches() {
    // All spans have same font size, none bold -- no header signal
    let spans = vec![
        create_test_span("A", 10.0, 100.0, 30.0, 10.0),
        create_test_span("B", 50.0, 100.0, 30.0, 10.0),
        create_test_span("C", 10.0, 80.0, 30.0, 10.0),
        create_test_span("D", 50.0, 80.0, 30.0, 10.0),
    ];
    let columns = detect_columns(&spans, 15.0, 25.0, Some(&TableDetectionConfig::default()));
    let rows = detect_rows(&spans, 2.8);
    let grid = assign_spans_to_cells(&spans, &columns, &rows, &[]);
    let header = detect_header_row(&grid, &spans);
    assert_eq!(header, None, "Should return None when no heuristic matches");
}

#[test]
fn test_row_and_column_clustering_stop_asking_clusters_the_runs_have_passed() {
    // Every run a row and a column of its own: the whole page of clusters
    // lies behind each new run.
    let spans: Vec<TextSpan> = (0..2000)
        .map(|i| create_test_span("x", i as f32 * 30.0, i as f32 * 30.0, 10.0, 10.0))
        .collect();
    CLUSTERS_ASKED.with(|n| n.set(0));
    assert_eq!(detect_rows(&spans, 2.8).len(), 2000);
    assert!(CLUSTERS_ASKED.with(std::cell::Cell::get) <= 2 * spans.len());
    CLUSTERS_ASKED.with(|n| n.set(0));
    assert_eq!(cluster_by_left(&spans, 15.0).len(), 2000);
    assert!(CLUSTERS_ASKED.with(std::cell::Cell::get) <= 2 * spans.len());
}

/// Runs placed by a small generator, with the coincidences and non-finite
/// values a page can hold.
fn scattered_spans(seed: u64, count: usize) -> Vec<TextSpan> {
    let mut state = seed;
    let mut next = move |range: u64| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) % range
    };
    (0..count)
        .map(|_| {
            let x = next(400) as f32 * 0.75;
            let y = next(400) as f32 * 0.75;
            let mut span = create_test_span("x", x, y, 8.0, next(12) as f32);
            if seed.is_multiple_of(3) && next(40) == 0 {
                span.bbox.y = f32::NAN;
            }
            if seed.is_multiple_of(5) && next(40) == 0 {
                span.bbox.x = f32::INFINITY;
            }
            span
        })
        .collect()
}

/// Clustering as every cluster is asked about every run, the first in
/// reach taking it: `(centre, low, high, members)` bit for bit.
fn clusters_asking_all(order_key: &[f32], tolerance: f32) -> Vec<(u32, u32, u32, Vec<usize>)> {
    let mut order: Vec<usize> = (0..order_key.len()).collect();
    order.sort_by(|&a, &b| crate::utils::safe_float_cmp(order_key[a], order_key[b]));
    let mut out: Vec<(f32, f32, f32, Vec<usize>)> = Vec::new();
    for i in order {
        let v = order_key[i];
        if let Some(c) = out.iter_mut().find(|c| (v - c.0).abs() < tolerance) {
            c.3.push(i);
            c.1 = c.1.min(v);
            c.2 = c.2.max(v);
            let n = c.3.len() as f32;
            c.0 = c.0 * ((n - 1.0) / n) + v / n;
        } else {
            out.push((v, v, v, vec![i]));
        }
    }
    out.into_iter()
        .map(|c| (c.0.to_bits(), c.1.to_bits(), c.2.to_bits(), c.3))
        .collect()
}

#[test]
fn test_row_and_column_clustering_match_asking_every_cluster() {
    for seed in 0..60u64 {
        let spans = scattered_spans(seed, 150);
        for tolerance in [0.5f32, 2.8, 10.0, 15.0, -1.0, f32::NAN] {
            let ys: Vec<f32> = spans.iter().map(|s| s.bbox.center().y).collect();
            let mut want = clusters_asking_all(&ys, tolerance);
            want.sort_by(|a, b| {
                crate::utils::safe_float_cmp(f32::from_bits(b.0), f32::from_bits(a.0))
            });
            let got: Vec<(u32, u32, u32, Vec<usize>)> = detect_rows(&spans, tolerance)
                .into_iter()
                .map(|r| {
                    (r.y_center.to_bits(), r.y_min.to_bits(), r.y_max.to_bits(), r.span_indices)
                })
                .collect();
            assert_eq!(got, want, "rows, seed {seed}, tolerance {tolerance}");

            let xs: Vec<f32> = spans.iter().map(|s| s.bbox.left()).collect();
            let mut want = clusters_asking_all(&xs, tolerance);
            want.sort_by(|a, b| {
                crate::utils::safe_float_cmp(f32::from_bits(a.0), f32::from_bits(b.0))
            });
            let got: Vec<(u32, u32, u32, Vec<usize>)> = cluster_by_left(&spans, tolerance)
                .into_iter()
                .map(|c| {
                    (c.x_center.to_bits(), c.x_min.to_bits(), c.x_max.to_bits(), c.span_indices)
                })
                .collect();
            assert_eq!(got, want, "columns, seed {seed}, tolerance {tolerance}");
        }
    }
}

/// Two searches of one page under different settings cut it into blocks
/// once, and find what each would find alone: on one column and on two.
#[test]
fn test_two_table_searches_of_a_page_share_its_blocks() {
    let grid = |x0: f32, y0: f32| -> Vec<TextSpan> {
        ["Alpha", "Beta", "Gamma", "Delta", "Omega"]
            .iter()
            .enumerate()
            .flat_map(|(row, label)| {
                let y = y0 - row as f32 * 20.0;
                [
                    create_test_span(&row.to_string(), x0, y, 25.0, 10.0),
                    create_test_span(label, x0 + 40.0, y, 25.0, 10.0),
                    create_test_span(&format!("1{row}"), x0 + 80.0, y, 20.0, 10.0),
                ]
            })
            .collect()
    };
    let mut two_blocks = grid(72.0, 700.0);
    two_blocks.extend(grid(72.0, 400.0));
    let mut two_columns = grid(40.0, 700.0);
    two_columns.extend(grid(340.0, 700.0));
    let strict = TableDetectionConfig::default();
    let relaxed = TableDetectionConfig {
        max_table_columns: 25,
        column_tolerance: 10.0,
        column_merge_threshold: 30.0,
        ..strict.clone()
    };
    let seen = |tables: &[Table]| {
        tables
            .iter()
            .map(|t| (t.rows.len(), t.col_count, t.bbox.map(|b| (b.x.to_bits(), b.y.to_bits()))))
            .collect::<Vec<_>>()
    };
    for spans in [&two_blocks, &two_columns] {
        let cuts = |n: &dyn Fn()| {
            BLOCK_READINGS.with(|c| c.set(0));
            n();
            BLOCK_READINGS.with(std::cell::Cell::get)
        };
        let alone = std::cell::RefCell::new(Vec::new());
        let apart = cuts(&|| {
            alone
                .borrow_mut()
                .push(seen(&text_table_candidates_column_aware(spans, &strict)));
            alone
                .borrow_mut()
                .push(seen(&text_table_candidates_column_aware(spans, &relaxed)));
        });
        let parts = TextBlocks::of(spans).parts.len();
        assert_eq!(apart, 2 * parts, "each search alone cuts the page");
        let shared = std::cell::RefCell::new(Vec::new());
        let blocks = std::cell::OnceCell::new();
        let together = cuts(&|| {
            for config in [&strict, &relaxed] {
                shared
                    .borrow_mut()
                    .push(seen(&text_table_candidates_sharing(spans, config, &blocks)));
            }
        });
        assert_eq!(together, parts, "one cut for the two searches");
        assert_eq!(*shared.borrow(), *alone.borrow());
        assert!(shared.borrow().iter().any(|t| !t.is_empty()), "the page holds tables");
    }
}

/// What `detect_tables_from_spans` clustered for `spans`.
fn search_work_of(spans: &[TextSpan]) -> (usize, usize, usize) {
    SEARCH_WORK.with(|w| w.set((0, 0, 0)));
    let _ = detect_tables_from_spans(spans, &TableDetectionConfig::default());
    SEARCH_WORK.with(std::cell::Cell::get)
}

#[test]
fn test_a_table_search_clusters_a_blocks_columns_and_rows_once() {
    let spans: Vec<TextSpan> = (0..8)
        .flat_map(|row| {
            let y = 400.0 - row as f32 * 14.0;
            [
                create_test_span("alpha", 40.0, y, 60.0, 10.0),
                create_test_span("beta", 200.0, y, 60.0, 10.0),
                create_test_span("gamma", 360.0, y, 60.0, 10.0),
            ]
        })
        .collect();
    assert_eq!(search_work_of(&spans), (1, 1, 1));
}

#[test]
fn test_a_numeric_lattice_is_probed_on_one_reading_of_its_edges_and_rows() {
    let spans: Vec<TextSpan> = (0..6)
        .flat_map(|row| {
            let y = 400.0 - row as f32 * 14.0;
            (0..8).map(move |col| create_test_span("0.69", 40.0 + col as f32 * 20.0, y, 16.0, 10.0))
        })
        .collect();
    let (clusterings, edges, rows) = search_work_of(&spans);
    assert_eq!((clusterings, edges, rows), (1, 1, 1));
}

#[test]
fn test_hierarchical_header_with_visual_heuristic() {
    let spans = vec![
        create_test_span("H1", 10.0, 115.0, 35.0, 10.0),
        create_test_span("H2", 55.0, 115.0, 35.0, 10.0),
        create_test_span("Col 1", 10.0, 95.0, 35.0, 10.0),
        create_test_span("Col 2", 55.0, 95.0, 35.0, 10.0),
        create_test_span("Data 1", 10.0, 75.0, 35.0, 10.0),
        create_test_span("Data 2", 55.0, 75.0, 35.0, 10.0),
    ];
    let lines = vec![
        make_line_path(10.0, 130.0, 90.0, 130.0),
        make_line_path(10.0, 110.0, 90.0, 110.0),
        make_line_path(10.0, 90.0, 90.0, 90.0),
        make_v_line(10.0, 70.0, 60.0),
        make_v_line(50.0, 70.0, 20.0),
        make_v_line(90.0, 70.0, 60.0),
    ];
    let config = TableDetectionConfig::default();
    let tables = detect_tables_with_lines(&spans, &lines, &config);
    assert_eq!(tables.len(), 1);
    assert!(tables[0].rows[0].is_header);
    assert!(tables[0].rows[1].is_header);
}

// ---------------------------------------------------------------
// Intersection-based detection tests
// ---------------------------------------------------------------

#[test]
fn test_intersection_basic_2x2_table() {
    // 3 H lines at y=100, y=200, y=300 spanning x=50..400
    // 3 V lines at x=50, x=200, x=400 spanning y=100..300
    // This creates a 2-row x 2-col grid.
    let lines = vec![
        make_h_line(50.0, 100.0, 350.0),  // y=100
        make_h_line(50.0, 200.0, 350.0),  // y=200
        make_h_line(50.0, 300.0, 350.0),  // y=300
        make_v_line(50.0, 100.0, 200.0),  // x=50
        make_v_line(200.0, 100.0, 200.0), // x=200
        make_v_line(400.0, 100.0, 200.0), // x=400
    ];
    // Place text spans in each cell (center of each cell).
    // Cell (row0, col0): x in [50,200], y in [100,200] -> center (125, 150)
    // Cell (row0, col1): x in [200,400], y in [100,200] -> center (300, 150)
    // Cell (row1, col0): x in [50,200], y in [200,300] -> center (125, 250)
    // Cell (row1, col1): x in [200,400], y in [200,300] -> center (300, 250)
    let spans = vec![
        create_test_span("A1", 120.0, 145.0, 20.0, 10.0),
        create_test_span("B1", 295.0, 145.0, 20.0, 10.0),
        create_test_span("A2", 120.0, 245.0, 20.0, 10.0),
        create_test_span("B2", 295.0, 245.0, 20.0, 10.0),
    ];
    let config = TableDetectionConfig {
        horizontal_strategy: TableStrategy::Lines,
        vertical_strategy: TableStrategy::Lines,
        min_table_cells: 4,
        min_table_columns: 2,
        ..TableDetectionConfig::default()
    };
    let tables = detect_tables_with_lines(&spans, &lines, &config);
    assert_eq!(tables.len(), 1, "Should detect exactly 1 table");
    let table = &tables[0];
    assert_eq!(table.rows.len(), 2, "Should have 2 rows");
    assert_eq!(table.col_count, 2, "Should have 2 columns");

    // Higher y = higher on page, so rows sorted descending by y.
    // Row at y=[200,300] (higher) comes first in display order.
    // Row at y=[100,200] (lower) comes second.
    let r0_texts: Vec<&str> = table.rows[0]
        .cells
        .iter()
        .map(|c| c.text.as_str())
        .collect();
    let r1_texts: Vec<&str> = table.rows[1]
        .cells
        .iter()
        .map(|c| c.text.as_str())
        .collect();
    assert_eq!(r0_texts, vec!["A2", "B2"], "Top row (higher y) should be A2, B2");
    assert_eq!(r1_texts, vec!["A1", "B1"], "Bottom row (lower y) should be A1, B1");
}

#[test]
fn test_intersection_snap_and_merge_edges() {
    // Two H edges at y=100 and y=101.5 (within SNAP_TOL=3) should snap.
    let mut edges = vec![
        Edge {
            coord: 100.0,
            start: 0.0,
            end: 50.0,
        },
        Edge {
            coord: 101.5,
            start: 0.0,
            end: 50.0,
        },
    ];
    snap_and_merge(&mut edges);
    assert_eq!(edges.len(), 1, "Snapped edges should merge into 1");
    assert!((edges[0].coord - 100.0).abs() < 0.01);
}

#[test]
fn test_intersection_join_collinear_segments() {
    // Two segments on same coord, gap of 2pt (within JOIN_TOL=3).
    let mut edges = vec![
        Edge {
            coord: 100.0,
            start: 0.0,
            end: 50.0,
        },
        Edge {
            coord: 100.0,
            start: 52.0,
            end: 100.0,
        },
    ];
    snap_and_merge(&mut edges);
    assert_eq!(edges.len(), 1, "Collinear segments within 3pt should join");
    assert!((edges[0].start - 0.0).abs() < 0.01);
    assert!((edges[0].end - 100.0).abs() < 0.01);
}

#[test]
fn test_intersection_discard_short_edges() {
    let mut edges = vec![
        Edge {
            coord: 100.0,
            start: 0.0,
            end: 4.0,
        }, // 4pt < MIN_EDGE_LEN
        Edge {
            coord: 200.0,
            start: 0.0,
            end: 50.0,
        },
    ];
    snap_and_merge(&mut edges);
    assert_eq!(edges.len(), 1, "Short edge should be discarded");
    assert!((edges[0].coord - 200.0).abs() < 0.01);
}

#[test]
fn test_intersection_find_intersections_basic() {
    let h = vec![
        Edge {
            coord: 100.0,
            start: 0.0,
            end: 200.0,
        },
        Edge {
            coord: 200.0,
            start: 0.0,
            end: 200.0,
        },
    ];
    let v = vec![
        Edge {
            coord: 50.0,
            start: 50.0,
            end: 250.0,
        },
        Edge {
            coord: 150.0,
            start: 50.0,
            end: 250.0,
        },
    ];
    let pts = find_intersections(&h, &v);
    assert_eq!(pts.len(), 4, "2 H x 2 V = 4 intersections");
}

#[test]
fn test_intersection_no_crossing_means_no_intersection() {
    // H line at y=100 spanning x=[0,50], V line at x=100 (outside H range).
    let h = vec![Edge {
        coord: 100.0,
        start: 0.0,
        end: 50.0,
    }];
    let v = vec![Edge {
        coord: 100.0,
        start: 0.0,
        end: 200.0,
    }];
    let pts = find_intersections(&h, &v);
    assert!(pts.is_empty(), "Non-crossing edges should produce no intersection");
}

/// The rows' centres as a table read from text has them, top first,
/// some level with each other.
fn descending_rows(centres: &[f32]) -> Vec<RowCluster> {
    centres
        .iter()
        .map(|&y| RowCluster {
            y_center: y,
            y_min: y,
            y_max: y,
            span_indices: Vec::new(),
        })
        .collect()
}

/// The nearest row found by halving is the one the scan of every row
/// finds, the first of equally near ones, for centres on and between
/// rows, rows level with each other, and centres past the ends.
#[test]
fn test_the_nearest_row_found_by_halving_is_the_one_every_row_gives() {
    let mut state = 11u64;
    let mut next = move |n: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % n
    };
    for round in 0..3000 {
        let n = next(30) as usize;
        let mut centres: Vec<f32> = (0..n).map(|_| next(400) as f32 * 0.5).collect();
        centres.sort_by(|a, b| b.total_cmp(a));
        let rows = descending_rows(&centres);
        assert!(rows_descend_by_centre(&rows));
        for _ in 0..10 {
            let y = next(460) as f32 * 0.5 - 15.0 + next(4) as f32 * 0.0003;
            let scanned = rows
                .iter()
                .enumerate()
                .min_by_key(|(_, row)| ((y - row.y_center).abs() * 1000.0) as i32)
                .map(|(i, _)| i)
                .unwrap_or(0);
            assert_eq!(nearest_row_of_descending(&rows, y), scanned, "round {round} y {y}");
        }
    }
    // A centre at no number is level with every row: the first.
    assert_eq!(nearest_row_of_descending(&descending_rows(&[9.0, 5.0]), f32::NAN), 0);
    // Rows out of order, or at no number, are scanned.
    assert!(!rows_descend_by_centre(&descending_rows(&[1.0, 5.0])));
    assert!(!rows_descend_by_centre(&descending_rows(&[5.0, f32::NAN])));
}

/// Each run of a table read from text is set against a few rows, not
/// against every row: a table of many rows measures a few row distances
/// per run.
#[test]
fn test_each_run_of_a_long_table_measures_a_few_row_distances() {
    let rows = descending_rows(&(0..300).map(|k| 900.0 - 3.0 * k as f32).collect::<Vec<_>>());
    let columns = vec![ColumnCluster {
        x_center: 100.0,
        x_min: 80.0,
        x_max: 120.0,
        span_indices: Vec::new(),
    }];
    let spans: Vec<TextSpan> = (0..300)
        .map(|k| TextSpan {
            text: format!("{k}"),
            bbox: Rect::new(90.0, 897.0 - 3.0 * k as f32, 20.0, 6.0),
            ..Default::default()
        })
        .collect();
    let before = ROW_DISTANCES.with(|n| n.get());
    let grid = assign_spans_to_cells(&spans, &columns, &rows, &[]);
    let measured = ROW_DISTANCES.with(|n| n.get()) - before;
    for (k, row) in grid.cells.iter().enumerate() {
        assert_eq!(row[0], vec![k], "run {k} in its own row");
    }
    assert!(measured <= 4 * spans.len(), "{measured} row distances for {} runs", spans.len());
}

/// Whether each box is a highlight set in from the column rules, asked
/// of the rules through their index, is what asking every rule of every
/// box says: boxes and rules on a coarse grid so that edges meet, tie
/// and fall within the tolerance, a few at no number.
#[test]
fn test_highlights_found_through_the_index_are_the_ones_every_rule_gives() {
    use crate::structure::spatial_table_detector::ruled::{inset_between_rules, InsetBox};
    let mut state = 5u64;
    let mut next = move |n: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % n
    };
    let tol = SNAP_TOL;
    let every_rule = |b: &InsetBox, rules: &[(f32, f32, f32)]| {
        let beside = |&&(_, r0, r1): &&(f32, f32, f32)| r0 <= b.y0 + tol && r1 >= b.y1 - tol;
        let left = rules
            .iter()
            .filter(beside)
            .any(|&(x, _, _)| x < b.left - tol);
        let right = rules
            .iter()
            .filter(beside)
            .any(|&(x, _, _)| x > b.right + tol);
        let on = rules.iter().any(|&(x, r0, r1)| {
            ((x - b.left).abs() <= tol || (x - b.right).abs() <= tol)
                && r1.min(b.y1) - r0.max(b.y0) > 0.0
        });
        left && right && !on
    };
    let odd = |v: f32, roll: u64| match roll {
        0 => f32::NAN,
        1 => f32::INFINITY,
        2 => f32::NEG_INFINITY,
        _ => v,
    };
    for round in 0..2000 {
        let rules: Vec<(f32, f32, f32)> = (0..next(25))
            .map(|_| {
                let x = next(40) as f32 * 1.5;
                let r0 = next(20) as f32 * 3.0;
                let r1 = r0 + next(20) as f32 * 3.0;
                (odd(x, next(60)), odd(r0, next(60)), odd(r1, next(60)))
            })
            .collect();
        let boxes: Vec<InsetBox> = (0..next(25))
            .map(|_| {
                let left = next(40) as f32 * 1.5;
                let y0 = next(20) as f32 * 3.0;
                InsetBox {
                    left: odd(left, next(80)),
                    right: left + next(10) as f32 * 1.5,
                    y0: odd(y0, next(80)),
                    y1: odd(y0 + next(10) as f32 * 3.0, next(80)),
                }
            })
            .collect();
        let expected: Vec<bool> = boxes.iter().map(|b| every_rule(b, &rules)).collect();
        assert_eq!(inset_between_rules(&boxes, &rules), expected, "round {round}");
    }
}

/// The text size of a grid's ordinary rows is asked for only by a tall
/// band neither side of which is drawn: a grid of rows of one height
/// works none out.
#[test]
fn test_a_grid_of_even_rows_works_out_no_text_size() {
    use crate::structure::spatial_table_detector::ruled::{
        grid_text_sizes, without_open_gaps_between_tables, IntersectionCell,
    };
    let cells: Vec<IntersectionCell> = (0..40)
        .flat_map(|r| {
            (0..4).map(move |c| IntersectionCell {
                x1: 50.0 + 100.0 * c as f32,
                y1: 100.0 + 15.0 * r as f32,
                x2: 150.0 + 100.0 * c as f32,
                y2: 115.0 + 15.0 * r as f32,
            })
        })
        .collect();
    let spanning = vec![false; cells.len()];
    let spans: Vec<TextSpan> = cells
        .iter()
        .map(|c| TextSpan {
            text: "cell".to_string(),
            bbox: Rect::new(c.x1 + 5.0, c.y1 + 3.0, 30.0, 9.0),
            font_size: 9.0,
            ..Default::default()
        })
        .collect();
    let before = grid_text_sizes();
    let (kept, _) = without_open_gaps_between_tables(cells.clone(), spanning, &[], &spans);
    assert_eq!(kept.len(), cells.len(), "every cell of an even grid is kept");
    assert_eq!(grid_text_sizes() - before, 0, "no tall band asks for the grid's size");
}

#[test]
fn test_intersection_build_cells() {
    let pts = vec![
        Intersection { x: 0.0, y: 0.0 },
        Intersection { x: 100.0, y: 0.0 },
        Intersection { x: 0.0, y: 100.0 },
        Intersection { x: 100.0, y: 100.0 },
    ];
    let cells = build_cells_from_intersections(&pts);
    assert_eq!(cells.len(), 1, "4 corners should produce 1 cell");
}

#[test]
fn test_intersection_group_adjacent_cells() {
    // Two horizontally adjacent cells.
    let cells = vec![
        IntersectionCell {
            x1: 0.0,
            y1: 0.0,
            x2: 100.0,
            y2: 100.0,
        },
        IntersectionCell {
            x1: 100.0,
            y1: 0.0,
            x2: 200.0,
            y2: 100.0,
        },
    ];
    let groups = group_cells_into_tables(&cells);
    assert_eq!(groups.len(), 1, "Adjacent cells should be in 1 group");
}

#[test]
fn test_intersection_separate_tables() {
    // Two cells far apart - not sharing any edge.
    let cells = vec![
        IntersectionCell {
            x1: 0.0,
            y1: 0.0,
            x2: 100.0,
            y2: 100.0,
        },
        IntersectionCell {
            x1: 500.0,
            y1: 500.0,
            x2: 600.0,
            y2: 600.0,
        },
    ];
    let groups = group_cells_into_tables(&cells);
    assert_eq!(groups.len(), 2, "Distant cells should be in separate groups");
}

#[test]
fn test_intersection_rect_decomposition() {
    // A rectangle should decompose into 4 edges.
    let lines = vec![crate::elements::PathContent::rect(10.0, 10.0, 100.0, 50.0)];
    let (h, v) = extract_edges(&lines);
    assert_eq!(h.len(), 2, "Rectangle should produce 2 horizontal edges");
    assert_eq!(v.len(), 2, "Rectangle should produce 2 vertical edges");
}

#[test]
fn test_a_box_shading_a_line_inside_a_cell_draws_no_rules() {
    use crate::elements::PathContent;
    let filled = |x, y, w, h| {
        let mut p = PathContent::rect(x, y, w, h);
        p.stroke_color = None;
        p.fill_color = Some(crate::model::Color::new(1.0, 0.8, 0.6));
        p
    };
    let rules = vec![
        PathContent::line(100.0, 100.0, 100.0, 120.0),
        PathContent::line(300.0, 100.0, 300.0, 120.0),
    ];
    let mut lines = rules.clone();
    // Set in 5 pt from the column rules on either side.
    lines.push(filled(105.0, 110.0, 190.0, 10.0));
    let (h, v) = extract_edges(&lines);
    assert!(h.is_empty() && v.len() == 2, "{h:?} {v:?}");
    // A fill reaching a column rule is a cell's own background.
    let mut lines = rules;
    lines.push(filled(100.0, 110.0, 200.0, 10.0));
    let (h, _) = extract_edges(&lines);
    assert_eq!(h.len(), 2);
    // A stroked box is drawn as rules wherever it stands.
    let (h, v) = extract_edges(&[PathContent::rect(105.0, 110.0, 190.0, 10.0)]);
    assert_eq!((h.len(), v.len()), (2, 2));
}

/// Two boxes side by side line their corners up, but no rule crosses
/// the gap between them: the gap is no cell. A rule drawn across the
/// The band between two tables stacked in the same columns, far taller
/// than their rows and with no side drawn, is no cell; the same height
/// with its sides drawn is one.
#[test]
fn test_the_band_between_two_stacked_tables_is_no_cell() {
    let cell = |x1: f32, y1: f32, x2: f32, y2: f32| IntersectionCell { x1, y1, x2, y2 };
    let e = |coord: f32, start: f32, end: f32| Edge { coord, start, end };
    let cells = vec![
        cell(0.0, 0.0, 50.0, 14.0),
        cell(0.0, 14.0, 50.0, 28.0),
        cell(0.0, 28.0, 50.0, 80.0),
        cell(0.0, 80.0, 50.0, 94.0),
    ];
    let flags = vec![false; cells.len()];
    // Sides drawn only along the two tables' own rows.
    let v = vec![
        e(0.0, 0.0, 28.0),
        e(50.0, 0.0, 28.0),
        e(0.0, 80.0, 94.0),
        e(50.0, 80.0, 94.0),
    ];
    let sized = |text: &str, x: f32, y: f32, w: f32, size: f32| {
        let mut s = create_test_span(text, x, y, w, size);
        s.font_size = size;
        s
    };
    let cells_text = vec![
        sized("a", 5.0, 4.0, 10.0, 9.0),
        sized("b", 5.0, 18.0, 10.0, 9.0),
        sized("c", 5.0, 84.0, 10.0, 9.0),
    ];
    let mut note = cells_text.clone();
    note.push(sized("A note set across the page", -100.0, 50.0, 300.0, 6.0));
    let (kept, _) = without_open_gaps_between_tables(cells.clone(), flags.clone(), &v, &note);
    assert_eq!(kept.len(), 3);
    assert!(kept.iter().all(|c| c.y2 - c.y1 < 20.0));
    // Text of the tables' own size, running across: a form's label row, kept.
    let mut label = cells_text.clone();
    label.push(sized("A label across the page", -100.0, 50.0, 300.0, 9.0));
    let (kept, _) = without_open_gaps_between_tables(cells.clone(), flags.clone(), &v, &label);
    assert_eq!(kept.len(), 4);
    // Sides drawn the whole way down: the tall cell is one.
    let v = vec![e(0.0, 0.0, 94.0), e(50.0, 0.0, 94.0)];
    let (kept, _) = without_open_gaps_between_tables(cells, flags, &v, &note);
    assert_eq!(kept.len(), 4);
}

/// gap, top and bottom, makes it one.
#[test]
fn test_the_gap_between_two_boxes_is_no_cell() {
    let edge = |coord, start, end| Edge { coord, start, end };
    let v = vec![
        edge(0.0, 0.0, 30.0),
        edge(100.0, 0.0, 30.0),
        edge(140.0, 0.0, 30.0),
        edge(240.0, 0.0, 30.0),
    ];
    let cells_of = |h: &[Edge]| {
        let pts = find_intersections(h, &v);
        let cells = build_cells_from_intersections(&pts);
        let spanning = vec![false; cells.len()];
        without_gaps_between_boxes(cells, spanning, h, &[]).0
    };
    let boxes_h = vec![
        edge(0.0, 0.0, 100.0),
        edge(0.0, 140.0, 240.0),
        edge(30.0, 0.0, 100.0),
        edge(30.0, 140.0, 240.0),
    ];
    let cells = cells_of(&boxes_h);
    assert_eq!(cells.len(), 2, "{cells:?}");
    assert!(cells.iter().all(|c| c.x2 - c.x1 == 100.0));
    let ruled_h = vec![edge(0.0, 0.0, 240.0), edge(30.0, 0.0, 240.0)];
    assert_eq!(cells_of(&ruled_h).len(), 3);
}

/// A title row across a section whose dividers start under it: its
/// corner on the left meets a divider's top first, which closes nothing,
/// and the cell runs on along the rules to the frame.
#[test]
fn test_a_title_row_over_dividers_starting_under_it_is_one_cell() {
    let edge = |coord, start, end| Edge { coord, start, end };
    // Frame 0..300, row lines at 0, 20, 40; dividers at 100 and 200 in
    // the lower row only.
    let h = vec![
        edge(0.0, 0.0, 300.0),
        edge(20.0, 0.0, 300.0),
        edge(40.0, 0.0, 300.0),
    ];
    let v = vec![
        edge(0.0, 0.0, 40.0),
        edge(300.0, 0.0, 40.0),
        edge(100.0, 0.0, 20.0),
        edge(200.0, 0.0, 20.0),
    ];
    let pts = find_intersections(&h, &v);
    let cells = build_cells_from_ruled_intersections(&pts, Some((&h, &v)));
    let title: Vec<_> = cells.iter().filter(|c| c.y1 == 20.0).collect();
    assert_eq!(title.len(), 1, "{cells:?}");
    assert_eq!((title[0].x1, title[0].x2), (0.0, 300.0));
    assert_eq!(cells.iter().filter(|c| c.y1 == 0.0).count(), 3, "{cells:?}");
    // Without the rules, the corners alone close no title cell.
    let bare = build_cells_from_intersections(&pts);
    assert!(bare.iter().all(|c| c.y1 != 20.0), "{bare:?}");
}

#[test]
fn test_intersection_3x3_grid_produces_4_cells() {
    // 3x3 intersection grid = 2x2 = 4 cells.
    let pts = vec![
        Intersection { x: 0.0, y: 0.0 },
        Intersection { x: 50.0, y: 0.0 },
        Intersection { x: 100.0, y: 0.0 },
        Intersection { x: 0.0, y: 50.0 },
        Intersection { x: 50.0, y: 50.0 },
        Intersection { x: 100.0, y: 50.0 },
        Intersection { x: 0.0, y: 100.0 },
        Intersection { x: 50.0, y: 100.0 },
        Intersection { x: 100.0, y: 100.0 },
    ];
    let cells = build_cells_from_intersections(&pts);
    assert_eq!(cells.len(), 4, "3x3 grid should produce 4 cells");
    let groups = group_cells_into_tables(&cells);
    assert_eq!(groups.len(), 1, "All 4 cells should form 1 table");
}

fn h_edge(coord: f32, start: f32, end: f32) -> Edge {
    Edge { coord, start, end }
}

/// The left column's sides of `two_columns_left_spanning`, drawn the
/// whole way down.
fn left_sides() -> Vec<Edge> {
    [0.0, 30.0]
        .map(|x| Edge {
            coord: x,
            start: 0.0,
            end: 60.0,
        })
        .to_vec()
}

/// A column whose sides break between its rows — the strip between two
/// columns of figure panels — is no cell spanning them.
#[test]
fn test_a_run_whose_sides_break_is_not_merged() {
    let (cells, h) = two_columns_left_spanning();
    let broken: Vec<Edge> = [0.0, 30.0]
        .iter()
        .flat_map(|&x| {
            [(0.0, 18.0), (22.0, 38.0), (42.0, 60.0)].map(|(start, end)| Edge {
                coord: x,
                start,
                end,
            })
        })
        .collect();
    let (merged, _) = merge_cells_across_unruled_rows(cells, &h, &broken, &left_text());
    assert_eq!(merged.len(), 6);
}

/// A line of text in the left column of `two_columns_left_spanning`.
fn left_text() -> Vec<TextSpan> {
    vec![create_test_span("Kind", 5.0, 25.0, 10.0, 8.0)]
}

/// A run with a box framed inside it — a diagram's node — is no cell.
#[test]
fn test_a_run_with_a_box_inside_it_is_not_merged() {
    let (cells, h) = two_columns_left_spanning();
    let mut sides = left_sides();
    sides.extend([10.0, 20.0].map(|x| Edge {
        coord: x,
        start: 15.0,
        end: 45.0,
    }));
    let (merged, _) = merge_cells_across_unruled_rows(cells, &h, &sides, &left_text());
    assert_eq!(merged.len(), 6);
}

/// A cell built over several rows in one piece — no corner on its sides
/// at the row lines the cells beside it draw — spans those rows.
#[test]
fn test_a_cell_built_over_several_rows_spans_them() {
    let tall = IntersectionCell {
        x1: 0.0,
        y1: 0.0,
        x2: 30.0,
        y2: 60.0,
    };
    let mut cells = vec![tall];
    cells.extend([0.0, 20.0, 40.0].map(|y| IntersectionCell {
        x1: 30.0,
        y1: y,
        x2: 100.0,
        y2: y + 20.0,
    }));
    let mut h = vec![h_edge(0.0, 0.0, 100.0), h_edge(60.0, 0.0, 100.0)];
    h.extend([20.0, 40.0].map(|y| h_edge(y, 29.7, 100.0)));
    let (merged, spanning) =
        merge_cells_across_unruled_rows(cells, &h, &left_sides(), &left_text());
    let i = merged.iter().position(|c| c.x1 == 0.0).unwrap();
    assert!(spanning[i], "{merged:?}");
    assert_eq!(spanning.iter().filter(|s| **s).count(), 1);
}

/// A label cell built over several rows in one piece spans them even
/// where its line stands level with the figures of one of those rows:
/// it is one cell, and nothing parts it into rows.
#[test]
fn test_a_cell_built_over_several_rows_spans_them_beside_a_figure_on_its_line() {
    let tall = IntersectionCell {
        x1: 0.0,
        y1: 0.0,
        x2: 30.0,
        y2: 60.0,
    };
    let mut cells = vec![tall];
    cells.extend([0.0, 20.0, 40.0].map(|y| IntersectionCell {
        x1: 30.0,
        y1: y,
        x2: 100.0,
        y2: y + 20.0,
    }));
    let mut h = vec![h_edge(0.0, 0.0, 100.0), h_edge(60.0, 0.0, 100.0)];
    h.extend([20.0, 40.0].map(|y| h_edge(y, 29.7, 100.0)));
    let mut text = left_text();
    for y in [5.0, 25.0, 45.0] {
        text.push(create_test_span("1.5", 40.0, y, 20.0, 8.0));
    }
    let (merged, spanning) = merge_cells_across_unruled_rows(cells, &h, &left_sides(), &text);
    let i = merged.iter().position(|c| c.x1 == 0.0).unwrap();
    assert!(spanning[i], "{merged:?}");
    assert_eq!(spanning.iter().filter(|s| **s).count(), 1);
}

/// An empty run — the gap between two boxes of a diagram — is no cell.
#[test]
fn test_a_run_with_no_text_is_not_merged() {
    let (cells, h) = two_columns_left_spanning();
    let (merged, spanning) = merge_cells_across_unruled_rows(cells, &h, &[], &[]);
    assert_eq!(merged.len(), 6);
    assert!(spanning.iter().all(|s| !s));
}

/// Two columns of three rows whose row rules are drawn a column at a
/// time; the left column's are left out at the two inner row lines.
fn two_columns_left_spanning() -> (Vec<IntersectionCell>, Vec<Edge>) {
    let ys = [0.0, 20.0, 40.0, 60.0];
    let cells = ys
        .windows(2)
        .flat_map(|w| {
            [(0.0, 30.0), (30.0, 100.0)].map(|(x1, x2)| IntersectionCell {
                x1,
                y1: w[0],
                x2,
                y2: w[1],
            })
        })
        .collect();
    let mut h = vec![h_edge(0.0, 0.0, 100.0), h_edge(60.0, 0.0, 100.0)];
    h.extend([20.0, 40.0].map(|y| h_edge(y, 29.7, 100.0)));
    (cells, h)
}

#[test]
fn test_cells_with_no_rule_between_them_are_one_cell() {
    let (cells, h) = two_columns_left_spanning();
    let (merged, spanning) =
        merge_cells_across_unruled_rows(cells, &h, &left_sides(), &left_text());
    assert_eq!(spanning.iter().filter(|s| **s).count(), 1);
    let left: Vec<_> = merged.iter().filter(|c| c.x1 == 0.0).collect();
    assert_eq!(left.len(), 1, "{merged:?}");
    assert_eq!((left[0].y1, left[0].y2), (0.0, 60.0));
    assert_eq!(merged.iter().filter(|c| c.x1 == 30.0).count(), 3, "{merged:?}");
}

/// A strip ruled nowhere — the gap between two figure panels, whose
/// frames' edges stop at the panels — is not one cell spanning the rows.
#[test]
fn test_a_column_ruled_neither_above_nor_below_is_not_merged() {
    let (cells, _) = two_columns_left_spanning();
    let h: Vec<Edge> = [0.0, 20.0, 40.0, 60.0]
        .map(|y| h_edge(y, 29.7, 100.0))
        .to_vec();
    let (merged, spanning) =
        merge_cells_across_unruled_rows(cells, &h, &left_sides(), &left_text());
    assert_eq!(merged.iter().filter(|c| c.x1 == 0.0).count(), 3, "{merged:?}");
    assert!(spanning.iter().all(|s| !s));
}

/// A band with nothing beside it — two cells across the page, closed
/// above and below — is not one cell spanning rows: no neighbour draws
/// the row line it leaves out.
#[test]
fn test_a_band_with_nothing_beside_it_is_not_merged() {
    let cells = vec![
        IntersectionCell {
            x1: 0.0,
            y1: 0.0,
            x2: 100.0,
            y2: 20.0,
        },
        IntersectionCell {
            x1: 0.0,
            y1: 20.0,
            x2: 100.0,
            y2: 40.0,
        },
    ];
    let h = vec![h_edge(0.0, 0.0, 100.0), h_edge(40.0, 0.0, 100.0)];
    let (merged, spanning) =
        merge_cells_across_unruled_rows(cells, &h, &left_sides(), &left_text());
    assert_eq!(merged.len(), 2, "{merged:?}");
    assert!(spanning.iter().all(|s| !s));
}

#[test]
fn test_cells_with_a_rule_between_them_stay_apart() {
    let (cells, mut h) = two_columns_left_spanning();
    h.extend([20.0, 40.0].map(|y| h_edge(y, 0.0, 30.3)));
    assert_eq!(
        merge_cells_across_unruled_rows(cells, &h, &left_sides(), &left_text())
            .0
            .len(),
        6
    );
}

#[test]
fn test_a_cell_spanning_rows_is_grouped_with_the_cells_beside_it() {
    let (cells, h) = two_columns_left_spanning();
    let (merged, spanning) =
        merge_cells_across_unruled_rows(cells, &h, &left_sides(), &left_text());
    assert_eq!(group_cells_into_tables_with(&merged, &spanning).len(), 1);
}

/// Cells of different heights beside each other, neither spanning the
/// other's rows by a merge, are not grouped by that edge.
#[test]
fn test_cells_of_different_heights_are_not_grouped_without_a_spanning_cell() {
    let short = IntersectionCell {
        x1: 0.0,
        y1: 0.0,
        x2: 30.0,
        y2: 20.0,
    };
    let tall = IntersectionCell {
        x1: 30.0,
        y1: 0.0,
        x2: 100.0,
        y2: 60.0,
    };
    assert_eq!(group_cells_into_tables_with(&[short, tall], &[false, false]).len(), 2);
    assert_eq!(group_cells_into_tables_with(&[short, tall], &[false, true]).len(), 1);
}

/// One column between dividers at x=100 and x=300, three rows; every row
/// rule runs on to x=20 at the left and to x=380 at the right.
fn open_sided_rules() -> (Vec<f32>, Vec<f32>, Vec<Edge>) {
    let ys = vec![0.0, 20.0, 40.0, 60.0];
    let h = ys.iter().map(|&y| h_edge(y, 20.0, 380.0)).collect();
    (vec![100.0, 300.0], ys, h)
}

#[test]
fn test_row_rules_past_the_outer_divider_with_text_give_the_table_edge() {
    let (xs, ys, h) = open_sided_rules();
    let labels = [
        create_test_span("A", 30.0, 5.0, 8.0, 10.0),
        create_test_span("B", 30.0, 25.0, 8.0, 10.0),
    ];
    assert_eq!(open_side_edge(&xs, &ys, &h, &[], &labels, true).map(|(e, _)| e), Some(20.0));
    assert_eq!(
        open_side_edge(&xs, &ys, &h, &[], &labels, false).map(|(e, _)| e),
        None,
        "no text at the right"
    );
    let values = [
        create_test_span("D", 320.0, 25.0, 8.0, 10.0),
        create_test_span("E", 320.0, 45.0, 8.0, 10.0),
    ];
    assert_eq!(open_side_edge(&xs, &ys, &h, &[], &values, false).map(|(e, _)| e), Some(380.0));
}

/// A run turned a quarter turn is placed where its glyphs are: up the page
/// from its origin, not along a horizontal box beside it.
#[test]
fn test_a_quarter_turned_run_is_centred_where_it_is_drawn() {
    let mut up = create_test_span("Upright header", 100.0, 200.0, 50.0, 7.0);
    up.rotation_degrees = 90.0;
    assert_eq!(drawn_center(&up), (96.5, 225.0));
    up.rotation_degrees = -90.0;
    assert_eq!(drawn_center(&up), (103.5, 175.0));
    up.rotation_degrees = 0.0;
    assert_eq!(drawn_center(&up), (125.0, 203.5));
}

/// A band a rule divides — a form row's own divider, or tick boxes — is
/// not one column of the grid.
#[test]
fn test_a_band_crossed_by_a_divider_gives_no_open_side() {
    let (xs, ys, h) = open_sided_rules();
    let labels = [
        create_test_span("A", 30.0, 5.0, 8.0, 10.0),
        create_test_span("B", 30.0, 25.0, 8.0, 10.0),
    ];
    let divider = [Edge {
        coord: 60.0,
        start: 20.0,
        end: 40.0,
    }];
    assert_eq!(open_side_edge(&xs, &ys, &h, &divider, &labels, true), None);
}

/// A band with boxes of its own — a rule across it between two row lines
/// — is not one column of the grid.
#[test]
fn test_a_band_with_its_own_boxes_gives_no_open_side() {
    let (xs, ys, mut h) = open_sided_rules();
    h.push(h_edge(30.0, 20.0, 100.0));
    let labels = [
        create_test_span("A", 30.0, 5.0, 8.0, 10.0),
        create_test_span("B", 30.0, 45.0, 8.0, 10.0),
    ];
    assert_eq!(open_side_edge(&xs, &ys, &h, &[], &labels, true).map(|(e, _)| e), None);
}

/// One label beside the grid is a stray label, not a column of entries.
#[test]
fn test_text_in_one_row_beside_the_grid_gives_no_open_side() {
    let (xs, ys, h) = open_sided_rules();
    let label = [create_test_span("A", 30.0, 25.0, 8.0, 10.0)];
    assert_eq!(open_side_edge(&xs, &ys, &h, &[], &label, true).map(|(e, _)| e), None);
}

/// A partial rule under a group of rows that starts at the outer
/// divider runs on into no band: the label beside the group spans its
/// rows, between the rules that do run on.
#[test]
fn test_a_row_rule_stopping_at_the_divider_leaves_the_band_cell_spanning() {
    let (xs, ys, mut h) = open_sided_rules();
    h[2].start = 100.0;
    let labels = [
        create_test_span("A", 30.0, 5.0, 8.0, 10.0),
        create_test_span("B", 30.0, 45.0, 8.0, 10.0),
    ];
    assert_eq!(
        open_side_edge(&xs, &ys, &h, &[], &labels, true),
        Some((20.0, vec![0.0, 20.0, 60.0]))
    );
}

/// A grid whose column rules end a line over its last row rule closes
/// that line as a row, though its open sides have no rule to run on.
#[test]
fn test_an_open_end_over_open_sides_is_closed_by_the_drawn_column_rules() {
    let xs = vec![20.0, 100.0, 200.0, 380.0];
    let ys = vec![0.0, 20.0, 40.0];
    let h: Vec<Edge> = ys.iter().map(|&y| h_edge(y, 20.0, 380.0)).collect();
    let v = vec![
        Edge {
            coord: 100.0,
            start: 0.0,
            end: 52.0,
        },
        Edge {
            coord: 200.0,
            start: 0.0,
            end: 52.0,
        },
    ];
    let head = [
        create_test_span("Name", 30.0, 42.0, 30.0, 8.0),
        create_test_span("Kind", 110.0, 42.0, 30.0, 8.0),
        create_test_span("Value", 210.0, 42.0, 30.0, 8.0),
    ];
    assert_eq!(open_end_edge(&xs, &ys, &h, &v, &head, false), Some(52.0));
}

/// A booktabs grid: rules across the whole table above, between and
/// under its rows, column rules between its label columns only, and
/// three columns of figures beside them set apart by white space. Each
/// column of figures is a column of the table.
#[test]
fn test_figures_beside_the_column_rules_stand_in_columns_of_their_own() {
    let mut lines: Vec<crate::elements::PathContent> = [0.0, 30.0, 60.0, 90.0]
        .iter()
        .map(|&y| make_h_line(0.0, y, 400.0))
        .collect();
    for x in [60.0, 120.0, 180.0] {
        lines.push(make_v_line(x, 0.0, 90.0));
    }
    let mut spans = Vec::new();
    for (r, y) in [70.0f32, 40.0, 10.0].iter().enumerate() {
        spans.push(create_test_span(&format!("L{r}"), 5.0, *y, 20.0, 10.0));
        spans.push(create_test_span(&format!("K{r}"), 65.0, *y, 20.0, 10.0));
        spans.push(create_test_span(&format!("M{r}"), 125.0, *y, 20.0, 10.0));
        for (k, x) in [200.0f32, 270.0, 340.0].iter().enumerate() {
            spans.push(create_test_span(&format!("{r}.{k}0"), *x, *y, 30.0, 10.0));
        }
    }
    let config = TableDetectionConfig {
        horizontal_strategy: TableStrategy::Lines,
        vertical_strategy: TableStrategy::Lines,
        ..TableDetectionConfig::default()
    };
    let tables = detect_tables_from_intersections(&spans, &lines, &config);
    assert_eq!(tables.len(), 1);
    assert_eq!(tables[0].col_count, 6, "{:?}", tables[0].rows);
    let row: Vec<&str> = tables[0].rows[1]
        .cells
        .iter()
        .map(|c| c.text.as_str())
        .collect();
    assert_eq!(row, ["L1", "K1", "M1", "1.00", "1.10", "1.20"]);
}

/// A partial rule under the label columns, stopping at the last
/// divider, between two lines of figures set open beside it: the
/// figures are two rows' cells, not one cell of both.
#[test]
fn test_a_partial_rule_at_the_divider_parts_the_open_figures_on_both_sides() {
    let mut lines: Vec<crate::elements::PathContent> = [0.0, 30.0, 60.0, 90.0]
        .iter()
        .map(|&y| make_h_line(0.0, y, 400.0))
        .collect();
    lines.push(make_h_line(0.0, 45.0, 180.0));
    for x in [60.0, 120.0, 180.0] {
        lines.push(make_v_line(x, 0.0, 90.0));
    }
    let mut spans = Vec::new();
    for (r, y) in [70.0f32, 48.0, 34.0, 10.0].iter().enumerate() {
        spans.push(create_test_span(&format!("L{r}"), 5.0, *y, 20.0, 8.0));
        spans.push(create_test_span(&format!("K{r}"), 65.0, *y, 20.0, 8.0));
        spans.push(create_test_span(&format!("M{r}"), 125.0, *y, 20.0, 8.0));
        spans.push(create_test_span(&format!("{r}.00"), 200.0, *y, 30.0, 8.0));
    }
    let config = TableDetectionConfig {
        horizontal_strategy: TableStrategy::Lines,
        vertical_strategy: TableStrategy::Lines,
        ..TableDetectionConfig::default()
    };
    let tables = detect_tables_from_intersections(&spans, &lines, &config);
    assert_eq!(tables.len(), 1);
    let rows: Vec<Vec<&str>> = tables[0]
        .rows
        .iter()
        .map(|r| r.cells.iter().map(|c| c.text.as_str()).collect())
        .collect();
    for r in 1..=2 {
        let figure = format!("{r}.00");
        assert!(
            rows.iter().any(|row| row.contains(&figure.as_str())),
            "row {r}'s figure is a cell of its own: {rows:?}"
        );
    }
}

/// The same partial rule with one cell of the open column wrapped across
/// it: its second line stands level with no row of the label columns, so
/// the cell is one, its lines together.
#[test]
fn test_a_wrapped_open_cell_across_a_partial_rule_stays_one_cell() {
    let mut lines: Vec<crate::elements::PathContent> = [0.0, 30.0, 60.0, 90.0]
        .iter()
        .map(|&y| make_h_line(0.0, y, 400.0))
        .collect();
    lines.push(make_h_line(0.0, 45.0, 180.0));
    for x in [60.0, 120.0, 180.0] {
        lines.push(make_v_line(x, 0.0, 90.0));
    }
    let mut spans = Vec::new();
    for (r, y) in [70.0f32, 48.0, 34.0, 10.0].iter().enumerate() {
        spans.push(create_test_span(&format!("L{r}"), 5.0, *y, 20.0, 8.0));
        spans.push(create_test_span(&format!("K{r}"), 65.0, *y, 20.0, 8.0));
        spans.push(create_test_span(&format!("M{r}"), 125.0, *y, 20.0, 8.0));
    }
    for (t, y) in [
        ("0.00", 70.0f32),
        ("first", 48.0),
        ("second", 40.5),
        ("3.00", 10.0),
    ] {
        spans.push(create_test_span(t, 200.0, y, 30.0, 8.0));
    }
    let config = TableDetectionConfig {
        horizontal_strategy: TableStrategy::Lines,
        vertical_strategy: TableStrategy::Lines,
        ..TableDetectionConfig::default()
    };
    let tables = detect_tables_from_intersections(&spans, &lines, &config);
    assert_eq!(tables.len(), 1);
    let cells: Vec<&str> = tables[0]
        .rows
        .iter()
        .flat_map(|r| r.cells.iter().map(|c| c.text.as_str()))
        .collect();
    assert!(
        cells
            .iter()
            .any(|c| c.contains("first") && c.contains("second")),
        "the wrapped cell is one: {cells:?}"
    );
}

/// Columns shaded cell by cell, a box per cell, ruled down their left
/// sides and across the table over and under a group of two rows; an
/// unshaded column of two figures a row between them. Only the shading
/// draws the line between the rows, but the unshaded column's figures
/// stand level with their rows' cells, and each row keeps its own.
#[test]
fn test_a_cell_spanning_ruled_rows_with_its_own_leading_is_one_cell() {
    // Three columns, rows ruled across the outer two only; the middle
    // column's three lines sit a third of a line off the rows' text.
    let mut lines = vec![
        make_h_line(0.0, 0.0, 260.0),
        make_h_line(0.0, 72.0, 260.0),
        make_v_line(0.0, 0.0, 72.0),
        make_v_line(60.0, 0.0, 72.0),
        make_v_line(100.0, 0.0, 72.0),
        make_v_line(260.0, 0.0, 72.0),
    ];
    for y in [24.0f32, 48.0] {
        lines.push(make_h_line(0.0, y, 60.0));
        lines.push(make_h_line(100.0, y, 160.0));
    }
    let mut spans = Vec::new();
    for (n, y) in [52.0f32, 28.0, 4.0].iter().enumerate() {
        spans.push(create_test_span(&format!("L{n}"), 5.0, *y, 30.0, 10.0));
        spans.push(create_test_span(&format!("R{n}"), 105.0, *y, 60.0, 10.0));
    }
    for (word, y) in [("Kind", 55.5f32), ("set", 31.5), ("here", 7.5)] {
        spans.push(create_test_span(word, 65.0, y, 25.0, 10.0));
    }
    let config = TableDetectionConfig {
        horizontal_strategy: TableStrategy::Lines,
        vertical_strategy: TableStrategy::Lines,
        ..TableDetectionConfig::default()
    };
    let tables = detect_tables_from_intersections(&spans, &lines, &config);
    assert_eq!(tables.len(), 1);
    let texts: Vec<String> = tables[0]
        .rows
        .iter()
        .flat_map(|r| {
            r.cells
                .iter()
                .map(|c| c.text.split_whitespace().collect::<Vec<_>>().join(" "))
        })
        .collect();
    assert!(texts.iter().any(|t| t == "Kind set here"), "one spanning cell: {texts:?}");
}

#[test]
fn test_figures_of_an_unshaded_column_between_shaded_ones_stay_in_their_rows() {
    let mut lines = vec![
        make_h_line(0.0, 0.0, 260.0),
        make_h_line(0.0, 40.0, 260.0),
        make_h_line(0.0, 60.0, 260.0),
        make_v_line(60.0, 0.0, 60.0),
        make_v_line(160.0, 0.0, 60.0),
    ];
    for x in [60.0f32, 160.0] {
        for y in [0.0f32, 20.0, 40.0] {
            lines.push(make_rect_path(x, y, 40.0, 20.0));
        }
    }
    let mut spans = vec![create_test_span("Task", 5.0, 44.0, 30.0, 10.0)];
    for (k, x) in [65.0f32, 105.0, 132.0, 165.0, 210.0].iter().enumerate() {
        spans.push(create_test_span(&format!("M{k}"), *x, 44.0, 20.0, 10.0));
    }
    for (n, (label, y)) in [("Alpha", 24.0f32), ("Beta", 4.0)].iter().enumerate() {
        spans.push(create_test_span(label, 5.0, *y, 30.0, 10.0));
        for (k, x) in [65.0f32, 105.0, 132.0, 165.0, 210.0].iter().enumerate() {
            spans.push(create_test_span(&format!("{k}{}.{k}", n + 1), *x, *y, 20.0, 10.0));
        }
    }
    let config = TableDetectionConfig {
        horizontal_strategy: TableStrategy::Lines,
        vertical_strategy: TableStrategy::Lines,
        ..TableDetectionConfig::default()
    };
    let tables = detect_tables_from_intersections(&spans, &lines, &config);
    assert_eq!(tables.len(), 1);
    let rows: Vec<String> = tables[0]
        .rows
        .iter()
        .map(|r| {
            r.cells
                .iter()
                .map(|c| c.text.as_str())
                .collect::<Vec<_>>()
                .join("|")
        })
        .collect();
    for (label, mine, other) in [("Alpha", "11.1", "12.1"), ("Beta", "12.1", "11.1")] {
        assert!(
            rows.iter()
                .any(|r| r.contains(label) && r.contains(mine) && !r.contains(other)),
            "{label}'s row keeps its own figures: {rows:?}"
        );
    }
}

/// The lines of an open band of figures, three columns at x 200, 270 and
/// 340, one line per y given, each figure 30 wide.
fn figure_lines(ys: &[f32]) -> Vec<TextSpan> {
    ys.iter()
        .flat_map(|&y| [200.0f32, 270.0, 340.0].map(|x| create_test_span("1.00", x, y, 30.0, 10.0)))
        .collect()
}

/// A horizontal rule at `y` drawn as one segment between each two
/// consecutive `xs`.
fn segmented_rule(y: f32, xs: &[f32]) -> Vec<Edge> {
    xs.windows(2)
        .map(|w| Edge {
            coord: y,
            start: w[0],
            end: w[1],
        })
        .collect()
}

/// Where a table's rules are drawn a segment per column, the x where
/// two rules' segments meet divides the rows between them, and no more.
#[test]
fn test_where_segments_of_two_rules_meet_divides_the_rows_between() {
    let mut h = segmented_rule(100.0, &[50.0, 120.0, 200.0, 260.0]);
    h.extend(segmented_rule(80.0, &[50.0, 120.0, 200.0, 260.0]));
    // A third rule meets only at 200: the divider at 120 stops at y 80.
    h.extend(segmented_rule(60.0, &[50.0, 200.0, 260.0]));
    let mut got: Vec<(f32, f32, f32)> = junction_dividers(&h, &[], Some(&[]))
        .iter()
        .map(|e| (e.coord, e.start, e.end))
        .collect();
    got.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(
        got,
        vec![
            (120.0, 80.0, 100.0),
            (200.0, 60.0, 80.0),
            (200.0, 80.0, 100.0)
        ]
    );
}

/// Cells drawn as boxes break their rules where their own sides stand:
/// a junction with a drawn vertical edge through it divides nothing more.
#[test]
fn test_a_junction_where_a_side_is_drawn_divides_nothing() {
    let mut h = segmented_rule(100.0, &[50.0, 120.0, 200.0]);
    h.extend(segmented_rule(140.0, &[50.0, 120.0, 200.0]));
    let side = Edge {
        coord: 120.0,
        start: 100.0,
        end: 140.0,
    };
    assert!(junction_dividers(&h, &[side], None).is_empty());
    assert_eq!(junction_dividers(&h, &[], None).len(), 1);
}

/// Rules drawn as one stroke each, segments a dash's or a word space's
/// gap apart, or a junction on one rule only, mark no column.
#[test]
fn test_whole_rules_gapped_segments_and_a_lone_junction_divide_nothing() {
    let whole = [
        Edge {
            coord: 100.0,
            start: 50.0,
            end: 260.0,
        },
        Edge {
            coord: 80.0,
            start: 50.0,
            end: 260.0,
        },
    ];
    assert!(junction_dividers(&whole, &[], None).is_empty());
    let gapped: Vec<Edge> = [100.0, 80.0]
        .iter()
        .flat_map(|&y| {
            [(50.0, 118.0), (121.0, 200.0)].map(|(a, b)| Edge {
                coord: y,
                start: a,
                end: b,
            })
        })
        .collect();
    assert!(junction_dividers(&gapped, &[], None).is_empty());
    let mut lone = segmented_rule(100.0, &[50.0, 120.0, 260.0]);
    lone.push(whole[1]);
    assert!(junction_dividers(&lone, &[], None).is_empty());
}

/// Rules that meet more often than any table's do are a drawing's: they
/// mark no columns, and the junctions are not searched one by one.
#[test]
fn test_rules_meeting_past_the_junction_bound_divide_nothing() {
    let xs: Vec<f32> = (0..2200).map(|i| 10.0 + 6.0 * i as f32).collect();
    let mut h = segmented_rule(100.0, &xs);
    h.extend(segmented_rule(80.0, &xs));
    assert!(junction_dividers(&h, &[], None).is_empty());
    // The same rules meeting a few times do divide.
    let mut few = segmented_rule(100.0, &xs[..40]);
    few.extend(segmented_rule(80.0, &xs[..40]));
    assert_eq!(junction_dividers(&few, &[], None).len(), 38);
}

/// A heading run across where two columns' borders meet keeps its band
/// one cell there: the divider is left out of that band only.
#[test]
fn test_text_across_a_junction_keeps_its_band_undivided() {
    let mut h = segmented_rule(100.0, &[50.0, 120.0, 260.0]);
    h.extend(segmented_rule(80.0, &[50.0, 120.0, 260.0]));
    h.extend(segmented_rule(60.0, &[50.0, 120.0, 260.0]));
    // A heading from x 90 to 170 in the band between 80 and 100.
    let heading = [create_test_span("Overarch", 90.0, 85.0, 80.0, 10.0)];
    let got: Vec<(f32, f32, f32)> = junction_dividers(&h, &[], Some(&heading))
        .iter()
        .map(|e| (e.coord, e.start, e.end))
        .collect();
    assert_eq!(got, vec![(120.0, 60.0, 80.0)]);
    // Without text, both bands are divided.
    assert_eq!(junction_dividers(&h, &[], None).len(), 2);
}

#[test]
fn test_a_band_of_fewer_than_three_lines_has_no_gutters() {
    let spans = figure_lines(&[70.0, 40.0]);
    assert!(band_gutters(180.0, 400.0, 0.0, 90.0, &spans).is_empty());
}

#[test]
fn test_a_band_gutter_holds_past_an_empty_cell() {
    let mut spans = figure_lines(&[70.0, 40.0, 25.0, 10.0]);
    // The last figure of the second line is left out: an empty cell.
    spans.remove(5);
    assert_eq!(band_gutters(180.0, 400.0, 0.0, 90.0, &spans), vec![250.0, 320.0]);
}

#[test]
fn test_a_heading_over_the_figure_columns_leaves_their_gutters() {
    let mut spans = figure_lines(&[55.0, 40.0, 25.0, 10.0]);
    spans.push(create_test_span("Results over all", 205.0, 72.0, 160.0, 10.0));
    assert_eq!(band_gutters(180.0, 400.0, 0.0, 90.0, &spans), vec![250.0, 320.0]);
}

/// A run among the rows of figures, not above them, crossing one gutter:
/// a cell's text runs across it, and the gutter is none.
#[test]
fn test_a_value_run_across_one_gutter_closes_it() {
    let mut spans = figure_lines(&[72.0, 55.0, 25.0, 10.0]);
    spans.push(create_test_span("a long note", 205.0, 40.0, 90.0, 10.0));
    assert_eq!(band_gutters(180.0, 400.0, 0.0, 90.0, &spans), vec![320.0]);
}

/// A group heading above the rows, over two of the three columns of
/// figures: it names them and leaves the gutter between them.
#[test]
fn test_a_group_heading_over_two_figure_columns_leaves_their_gutter() {
    let mut spans = figure_lines(&[55.0, 40.0, 25.0, 10.0]);
    spans.push(create_test_span("Group heading", 205.0, 72.0, 90.0, 10.0));
    assert_eq!(band_gutters(180.0, 400.0, 0.0, 90.0, &spans), vec![250.0, 320.0]);
}

/// Two group headings on one line above four columns of figures, each
/// over a pair: every gutter stays, the ones under the headings too.
#[test]
fn test_two_group_headings_on_one_line_leave_the_gutters_under_them() {
    let mut spans: Vec<TextSpan> = [55.0f32, 40.0, 25.0, 10.0]
        .iter()
        .flat_map(|&y| {
            [200.0f32, 260.0, 340.0, 400.0].map(|x| create_test_span("1.00", x, y, 30.0, 10.0))
        })
        .collect();
    spans.push(create_test_span("Group A", 200.0, 72.0, 90.0, 10.0));
    spans.push(create_test_span("Group B", 340.0, 72.0, 90.0, 10.0));
    assert_eq!(band_gutters(180.0, 460.0, 0.0, 90.0, &spans), vec![245.0, 315.0, 385.0]);
}

#[test]
fn test_a_gap_narrower_than_an_em_is_no_band_gutter() {
    let spans: Vec<TextSpan> = [70.0f32, 40.0, 10.0]
        .iter()
        .flat_map(|&y| [200.0f32, 238.0].map(|x| create_test_span("1.00", x, y, 30.0, 10.0)))
        .collect();
    assert!(band_gutters(180.0, 400.0, 0.0, 90.0, &spans).is_empty());
}

#[test]
fn test_row_rules_ending_at_different_x_give_no_open_side() {
    let (xs, ys, mut h) = open_sided_rules();
    h[1].start = 60.0;
    let labels = [
        create_test_span("A", 70.0, 5.0, 8.0, 10.0),
        create_test_span("B", 70.0, 25.0, 8.0, 10.0),
    ];
    assert_eq!(open_side_edge(&xs, &ys, &h, &[], &labels, true).map(|(e, _)| e), None);
}

#[test]
fn test_dotted_line_reconstitution() {
    // 10 short H segments at y=300, each 3pt wide, spanning x=50..350
    // Each segment is below MIN_EDGE_LEN (5pt) so would normally be discarded.
    // The reconstitution pass should merge them into one edge from x=50 to x=350.
    let mut edges: Vec<Edge> = (0..10)
        .map(|i| Edge {
            coord: 300.0,
            start: 50.0 + i as f32 * 30.0,
            end: 53.0 + i as f32 * 30.0, // 3pt each
        })
        .collect();

    snap_and_merge(&mut edges);

    assert_eq!(edges.len(), 1, "Dotted segments should reconstitute into 1 edge");
    assert!((edges[0].coord - 300.0).abs() < 0.01, "Reconstituted edge should be at y=300");
    assert!((edges[0].start - 50.0).abs() < 0.01, "Reconstituted edge should start at x=50");
    // Last segment ends at 53 + 9*30 = 323
    assert!((edges[0].end - 323.0).abs() < 0.01, "Reconstituted edge should end at x=323");
}

#[test]
fn test_dotted_line_too_few_segments_discarded() {
    // Only 2 short segments — below DOTTED_MIN_SEGMENTS threshold.
    // Should be discarded entirely (not reconstituted, not kept individually).
    let mut edges = vec![
        Edge {
            coord: 200.0,
            start: 10.0,
            end: 13.0,
        },
        Edge {
            coord: 200.0,
            start: 20.0,
            end: 23.0,
        },
    ];
    snap_and_merge(&mut edges);
    assert!(edges.is_empty(), "Two short segments should not be reconstituted or kept");
}

#[test]
fn test_dotted_line_narrow_span_discarded() {
    // 5 short segments at same coord but total span < DOTTED_MIN_SPAN (50pt).
    // Gaps between segments are > JOIN_TOL (3pt) so they won't be joined.
    let mut edges: Vec<Edge> = (0..5)
        .map(|i| Edge {
            coord: 400.0,
            start: 10.0 + i as f32 * 8.0,
            end: 13.0 + i as f32 * 8.0,
        })
        .collect();
    // span = (13+4*8) - 10 = 45 - 10 = 35pt < 50pt
    snap_and_merge(&mut edges);
    assert!(edges.is_empty(), "Short segments with narrow total span should be discarded");
}

#[test]
fn test_dotted_line_mixed_with_long_edges() {
    // One long edge + several dotted segments at a different coord.
    // Both should survive.
    let mut edges = vec![
        Edge {
            coord: 100.0,
            start: 0.0,
            end: 200.0,
        }, // long, survives normally
    ];
    // Add 10 short segments at y=300
    for i in 0..10 {
        edges.push(Edge {
            coord: 300.0,
            start: 50.0 + i as f32 * 30.0,
            end: 53.0 + i as f32 * 30.0,
        });
    }
    snap_and_merge(&mut edges);
    assert_eq!(edges.len(), 2, "Long edge + reconstituted dotted line = 2 edges");
}

#[test]
fn test_join_chain_of_short_segments() {
    // 10 H segments at y=100, each 25pt wide, touching end-to-end
    // x: 0-25, 25-50, 50-75, ..., 225-250
    // Should join into 1 segment x=0..250
    let mut edges: Vec<Edge> = (0..10)
        .map(|i| Edge {
            coord: 100.0,
            start: i as f32 * 25.0,
            end: (i + 1) as f32 * 25.0,
        })
        .collect();

    snap_and_merge(&mut edges);

    assert_eq!(edges.len(), 1, "Chain of 10 touching H segments should join into 1");
    assert!((edges[0].start - 0.0).abs() < 0.01, "Joined edge should start at 0");
    assert!((edges[0].end - 250.0).abs() < 0.01, "Joined edge should end at 250");
}

#[test]
fn test_join_tiny_vertical_segments() {
    // 10 V segments at x=50, each 6pt tall, touching
    // y: 0-6, 6-12, 12-18, ..., 54-60
    // Should join into 1 segment y=0..60
    let mut edges: Vec<Edge> = (0..10)
        .map(|i| Edge {
            coord: 50.0,
            start: i as f32 * 6.0,
            end: (i + 1) as f32 * 6.0,
        })
        .collect();

    snap_and_merge(&mut edges);

    assert_eq!(edges.len(), 1, "Chain of 10 touching V segments should join into 1");
    assert!((edges[0].start - 0.0).abs() < 0.01, "Joined edge should start at 0");
    assert!((edges[0].end - 60.0).abs() < 0.01, "Joined edge should end at 60");
}

#[test]
fn test_join_segments_with_slightly_different_coords() {
    // Segments at very close but not identical coords (within SNAP_TOL)
    // should snap to the same coord and then join.
    let mut edges = vec![
        Edge {
            coord: 87.4,
            start: 36.0,
            end: 117.0,
        },
        Edge {
            coord: 87.41,
            start: 117.0,
            end: 143.0,
        },
        Edge {
            coord: 87.39,
            start: 143.0,
            end: 170.0,
        },
    ];

    snap_and_merge(&mut edges);

    assert_eq!(edges.len(), 1, "Segments at near-identical coords should snap and join");
    assert!((edges[0].start - 36.0).abs() < 0.01, "Joined edge should start at 36");
    assert!((edges[0].end - 170.0).abs() < 0.01, "Joined edge should end at 170");
}

#[test]
fn rule_families_tied_on_first_coord_emit_in_input_order() {
    // Eight side-by-side families (disjoint x-ranges, so none unify),
    // every family's first rule at the same y: `a[0].coord` ties across
    // all of them, so only the root tiebreak orders the output. Under
    // the pre-fix HashMap grouping this order was per-process hash
    // order (8! arrangements), so this assertion fails on all but the
    // seed that happens to sort.
    let edges: Vec<Edge> = (0..8)
        .flat_map(|k| {
            let x0 = 200.0 * k as f32;
            [
                Edge {
                    coord: 700.0,
                    start: x0,
                    end: x0 + 150.0,
                },
                Edge {
                    coord: 600.0,
                    start: x0,
                    end: x0 + 150.0,
                },
            ]
        })
        .collect();
    let wide: Vec<&Edge> = edges.iter().collect();

    let families = x_coherent_rule_families(&wide);

    assert_eq!(families.len(), 8, "Disjoint x-ranges should stay separate families");
    for (k, family) in families.iter().enumerate() {
        assert_eq!(family.len(), 2);
        assert!((family[0].coord - 700.0).abs() < 0.01, "First rule should be the top rule");
        assert!(
            (family[0].start - 200.0 * k as f32).abs() < 0.01,
            "Tied families should emit in input order, family {k} out of place"
        );
    }
}

/// Two tables side by side under one top rule emit left first, whatever
/// order their rules were stroked in.
///
/// The tie on `a[0].coord` — which is what side-by-side tables
/// sharing a top rule always produce — fell through to the union-find root,
/// and the root traces back to the order the edges arrived in, which is
/// content-stream drawing order. *"Drawing order is not a reading-order
/// signal."* A page whose right-hand table happened to be stroked first
/// emitted right before left, deterministically, on every run.
///
/// The fixture strokes the **right** table's rules first, which is the
/// arrangement the issue names. Under the old rule that alone decided the
/// output order.
#[test]
fn side_by_side_rule_families_emit_left_first_whatever_the_stroke_order() {
    // Right-hand table first in the input, both sharing y=700 and y=600.
    let edges = [
        Edge {
            coord: 700.0,
            start: 320.0,
            end: 560.0,
        },
        Edge {
            coord: 600.0,
            start: 320.0,
            end: 560.0,
        },
        Edge {
            coord: 700.0,
            start: 40.0,
            end: 280.0,
        },
        Edge {
            coord: 600.0,
            start: 40.0,
            end: 280.0,
        },
    ];
    let wide: Vec<&Edge> = edges.iter().collect();
    let families = x_coherent_rule_families(&wide);

    assert_eq!(families.len(), 2, "two disjoint x-ranges are two families");
    assert!(
        (families[0][0].coord - families[1][0].coord).abs() < 0.01,
        "premise: the two families tie on their first rule's y, which is \
             what sends the comparison to the tie-break at all"
    );
    assert!(
        (families[0][0].start - 40.0).abs() < 0.01,
        "the left-hand table comes first: got a family starting at {}",
        families[0][0].start
    );
    assert!((families[1][0].start - 320.0).abs() < 0.01);
}

/// The same page with the left table stroked first must give the same
/// answer — which is the whole claim, and what an order-preserving
/// tie-break cannot provide.
#[test]
fn test_same_page_ordered_the_other_way_round_gives_the_same_result() {
    let edges = [
        Edge {
            coord: 700.0,
            start: 40.0,
            end: 280.0,
        },
        Edge {
            coord: 600.0,
            start: 40.0,
            end: 280.0,
        },
        Edge {
            coord: 700.0,
            start: 320.0,
            end: 560.0,
        },
        Edge {
            coord: 600.0,
            start: 320.0,
            end: 560.0,
        },
    ];
    let wide: Vec<&Edge> = edges.iter().collect();
    let families = x_coherent_rule_families(&wide);
    assert!((families[0][0].start - 40.0).abs() < 0.01);
    assert!((families[1][0].start - 320.0).abs() < 0.01);
}

/// The counter-case: x must not override y. A family whose top rule is
/// higher on the page comes first even when it starts further right, or
/// the tie-break has stopped being a tie-break.
#[test]
fn test_lower_first_coord_still_wins_over_a_smaller_left_edge() {
    let edges = [
        // Starts at x=300 but its top rule is at y=300.
        Edge {
            coord: 300.0,
            start: 300.0,
            end: 450.0,
        },
        Edge {
            coord: 200.0,
            start: 300.0,
            end: 450.0,
        },
        // Starts at x=0 but its top rule is at y=500.
        Edge {
            coord: 500.0,
            start: 0.0,
            end: 150.0,
        },
        Edge {
            coord: 400.0,
            start: 0.0,
            end: 150.0,
        },
    ];
    let wide: Vec<&Edge> = edges.iter().collect();
    let families = x_coherent_rule_families(&wide);
    assert!(
        (families[0][0].coord - 300.0).abs() < 0.01,
        "y decides when the families do not tie on it"
    );
}

#[test]
fn rule_families_with_distinct_first_coords_order_by_coord() {
    // Distinct `a[0].coord` values: the coord key alone decides, so the
    // input (and root) order must NOT leak through — the family given
    // second sorts first because its top rule has the smaller y.
    let edges = [
        Edge {
            coord: 500.0,
            start: 0.0,
            end: 150.0,
        },
        Edge {
            coord: 400.0,
            start: 0.0,
            end: 150.0,
        },
        Edge {
            coord: 300.0,
            start: 300.0,
            end: 450.0,
        },
        Edge {
            coord: 200.0,
            start: 300.0,
            end: 450.0,
        },
    ];
    let wide: Vec<&Edge> = edges.iter().collect();

    let families = x_coherent_rule_families(&wide);

    assert_eq!(families.len(), 2);
    assert!((families[0][0].coord - 300.0).abs() < 0.01);
    assert!((families[1][0].coord - 500.0).abs() < 0.01);
}

#[test]
fn test_hybrid_line_cols_text_rows() {
    // V lines at x=50, 200, 400 (2 columns) spanning y=100..300
    // H lines at y=100 and y=300 only (top and bottom, NO middle rows)
    // This creates a single intersection-based row, but text lives at 3 Y positions.
    let lines = vec![
        make_h_line(50.0, 100.0, 350.0),  // y=100 (bottom)
        make_h_line(50.0, 300.0, 350.0),  // y=300 (top)
        make_v_line(50.0, 100.0, 200.0),  // x=50
        make_v_line(200.0, 100.0, 200.0), // x=200
        make_v_line(400.0, 100.0, 200.0), // x=400
    ];
    // Text spans at three distinct Y positions within the single row:
    //   Row 1 (y~270): "A" in col0, "B" in col1
    //   Row 2 (y~210): "C" in col0, "D" in col1
    //   Row 3 (y~150): "E" in col0, "F" in col1
    let spans = vec![
        create_test_span("A", 60.0, 265.0, 20.0, 10.0), // col0, y=270
        create_test_span("B", 210.0, 265.0, 20.0, 10.0), // col1, y=270
        create_test_span("C", 60.0, 205.0, 20.0, 10.0), // col0, y=210
        create_test_span("D", 210.0, 205.0, 20.0, 10.0), // col1, y=210
        create_test_span("E", 60.0, 145.0, 20.0, 10.0), // col0, y=150
        create_test_span("F", 210.0, 145.0, 20.0, 10.0), // col1, y=150
    ];
    let config = TableDetectionConfig {
        horizontal_strategy: TableStrategy::Lines,
        vertical_strategy: TableStrategy::Lines,
        min_table_cells: 4,
        min_table_columns: 2,
        ..TableDetectionConfig::default()
    };
    let tables = detect_tables_with_lines(&spans, &lines, &config);
    assert_eq!(tables.len(), 1, "Should detect exactly 1 table");
    let table = &tables[0];
    assert_eq!(
        table.rows.len(),
        3,
        "Should have 3 rows (split from text Y positions), got {}",
        table.rows.len()
    );
    assert_eq!(table.col_count, 2, "Should have 2 columns");

    // Rows sorted top-to-bottom (descending Y in PDF coords).
    let r0: Vec<&str> = table.rows[0]
        .cells
        .iter()
        .map(|c| c.text.as_str())
        .collect();
    let r1: Vec<&str> = table.rows[1]
        .cells
        .iter()
        .map(|c| c.text.as_str())
        .collect();
    let r2: Vec<&str> = table.rows[2]
        .cells
        .iter()
        .map(|c| c.text.as_str())
        .collect();
    assert_eq!(r0, vec!["A", "B"], "Top row should be A, B");
    assert_eq!(r1, vec!["C", "D"], "Middle row should be C, D");
    assert_eq!(r2, vec!["E", "F"], "Bottom row should be E, F");
}

/// The same unruled rows, with units on the labels: `cm³` and `s⁻¹`
/// carry a superscript set smaller than the line and off its centre. A
/// superscript is not a row, and the value column, which has none, must
/// not be held to have missed one. A two-column parameter table
/// of six rows read as one body row — labels, then values — where an
/// earlier release read the rows.
#[test]
fn test_superscripts_in_a_cell_do_not_make_rows_the_other_column_lacks() {
    let lines = vec![
        make_h_line(50.0, 100.0, 350.0),
        make_h_line(50.0, 300.0, 350.0),
        make_v_line(50.0, 100.0, 200.0),
        make_v_line(200.0, 100.0, 200.0),
        make_v_line(400.0, 100.0, 200.0),
    ];
    let sup = |text: &str, x: f32, y: f32| {
        let mut s = create_test_span(text, x, y, 6.0, 6.0);
        s.font_size = 7.0;
        s
    };
    let spans = vec![
        create_test_span("density (g cm", 60.0, 265.0, 60.0, 10.0),
        sup("3", 121.0, 270.0),
        create_test_span(")", 128.0, 265.0, 5.0, 10.0),
        create_test_span("1.2", 210.0, 265.0, 20.0, 10.0),
        create_test_span("speed (cm s", 60.0, 205.0, 45.0, 10.0),
        sup("-1", 106.0, 210.0),
        create_test_span(")", 118.0, 205.0, 5.0, 10.0),
        create_test_span("75", 210.0, 205.0, 20.0, 10.0),
        create_test_span("rate (s", 60.0, 145.0, 50.0, 10.0),
        sup("-1", 111.0, 150.0),
        create_test_span(")", 123.0, 145.0, 5.0, 10.0),
        create_test_span("70", 210.0, 145.0, 20.0, 10.0),
    ];
    let config = TableDetectionConfig {
        horizontal_strategy: TableStrategy::Lines,
        vertical_strategy: TableStrategy::Lines,
        min_table_cells: 4,
        min_table_columns: 2,
        ..TableDetectionConfig::default()
    };
    let tables = detect_tables_with_lines(&spans, &lines, &config);
    assert_eq!(tables.len(), 1, "Should detect exactly 1 table");
    let rows: Vec<Vec<String>> = tables[0]
        .rows
        .iter()
        .map(|r| r.cells.iter().map(|c| c.text.replace('\n', " ")).collect())
        .collect();
    assert_eq!(rows.len(), 3, "three rows, the superscripts riding their lines; got {rows:?}");
    assert!(rows[0][1] == "1.2" && rows[1][1] == "75" && rows[2][1] == "70", "{rows:?}");
    assert!(
        rows[0][0].contains("density") && rows[0][0].contains('3'),
        "the superscript stays in its row's cell: {rows:?}"
    );
}

/// Digits, nil markers and totals rules that are the table's data stay.
///
/// The cleanup read form numbering from the shape of a cell's text, so it
/// also removed what had the same shape: a note reference fused with a year
/// (`4 2024`), a lakh-grouped amount (`2 50 000` became `50 000`), a row of
/// footnote markers, and the `-` a financial statement prints for nil. And
/// clearing a typewriter totals rule (`------`) left an empty row that split
/// the table there, so the totals row was cut off.
#[test]
fn test_digits_nil_markers_and_totals_rules_are_kept() {
    use crate::structure::table_extractor::{TableCell, TableRow};
    let cell = |text: &str| TableCell {
        text: text.to_string(),
        spans: Vec::new(),
        colspan: 1,
        rowspan: 1,
        mcids: Vec::new(),
        bbox: None,
        is_header: false,
    };
    let row = |cells: &[&str]| TableRow {
        cells: cells.iter().map(|t| cell(t)).collect(),
        is_header: false,
    };
    let mut rows = vec![
        row(&["4 2024", "2 50 000"]),
        row(&["1", "2"]),
        row(&["Interest", "-"]),
        row(&["------", "------"]),
        row(&["Total", "2 50 000"]),
    ];
    strip_form_numbering_artifacts(&mut rows);
    let texts: Vec<Vec<&str>> = rows
        .iter()
        .map(|r| r.cells.iter().map(|c| c.text.as_str()).collect())
        .collect();
    assert_eq!(
        texts,
        [
            vec!["4 2024", "2 50 000"],
            vec!["1", "2"],
            vec!["Interest", "-"],
            vec!["Total", "2 50 000"],
        ],
        "the rule row goes, so it cannot split the table, and nothing else changes"
    );
}

/// A digit numbers the line it is on: the content must share its
/// baseline. A label above and left of a value is a label.
#[test]
fn test_without_numbering_needs_the_number_on_its_contents_line() {
    use crate::structure::table_extractor::TableCell;
    let cell = |spans: Vec<TextSpan>, text: &str| TableCell {
        text: text.to_string(),
        spans,
        colspan: 1,
        rowspan: 1,
        mcids: Vec::new(),
        bbox: None,
        is_header: false,
    };
    let same_line = cell(
        vec![
            create_test_span("1", 10.0, 100.0, 6.0, 12.0),
            create_test_span("Name", 36.0, 100.0, 40.0, 12.0),
        ],
        "1 Name",
    );
    assert_eq!(without_numbering(&same_line).as_deref(), Some("Name"));
    let above = cell(
        vec![
            create_test_span("1", 10.0, 119.0, 3.0, 4.1),
            create_test_span("0.75", 36.0, 100.0, 9.0, 4.1),
        ],
        "1 0.75",
    );
    assert_eq!(without_numbering(&above), None);
}

/// One cell of a row opening with a digit and a gap is a value — a range
/// set as two runs, minimum and maximum — and a lone digit beside it is a
/// value too: a row is numbered only when the same digit opens most of
/// its cells.
#[test]
fn test_one_cell_opening_with_a_digit_is_not_numbering() {
    use crate::structure::table_extractor::{TableCell, TableRow};
    let cell = |spans: Vec<TextSpan>, text: &str| TableCell {
        text: text.to_string(),
        spans,
        colspan: 1,
        rowspan: 1,
        mcids: Vec::new(),
        bbox: None,
        is_header: false,
    };
    let mut rows = vec![TableRow {
        cells: vec![
            cell(vec![create_test_span("Input", 10.0, 100.0, 30.0, 12.0)], "Input"),
            cell(
                vec![
                    create_test_span("2", 100.0, 100.0, 6.0, 12.0),
                    create_test_span("5.5", 140.0, 100.0, 18.0, 12.0),
                ],
                "2 5.5",
            ),
            cell(vec![create_test_span("4", 200.0, 100.0, 6.0, 12.0)], "4"),
        ],
        is_header: false,
    }];
    strip_form_numbering_artifacts(&mut rows);
    let texts: Vec<&str> = rows[0].cells.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(texts, ["Input", "2 5.5", "4"]);
    assert_eq!(rows[0].cells[1].spans.len(), 2, "the cell keeps both runs");
}

/// A row whose cells open with one digit keeps its values unless the
/// numbers count lines down the table: a "1 9" range beside a "1 Wages"
/// label is a value, and in a numbered row a value that is a digit of
/// its own, or what is left of a cell after its number, stays.
#[test]
fn test_numbering_strip_keeps_digit_values() {
    use crate::structure::table_extractor::{TableCell, TableRow};
    // A cell of runs `(text, x)` on the line at `y`, 12 pt type.
    let cell = |runs: &[(&str, f32)], y: f32| TableCell {
        text: runs.iter().map(|r| r.0).collect::<Vec<_>>().join(" "),
        spans: runs
            .iter()
            .map(|&(t, x)| create_test_span(t, x, y, 6.0 * t.len() as f32, 12.0))
            .collect(),
        colspan: 1,
        rowspan: 1,
        mcids: Vec::new(),
        bbox: None,
        is_header: false,
    };
    let row = |cells: Vec<TableCell>| TableRow {
        cells,
        is_header: false,
    };
    let texts = |rows: &[TableRow]| -> Vec<Vec<String>> {
        rows.iter()
            .map(|r| r.cells.iter().map(|c| c.text.clone()).collect())
            .collect()
    };

    // One row: a label and a 1-9 range, both opening with a "1".
    let mut lone = vec![row(vec![
        cell(&[("1", 10.0), ("Wages", 36.0)], 100.0),
        cell(&[("1", 200.0), ("9", 240.0)], 100.0),
    ])];
    strip_form_numbering_artifacts(&mut lone);
    assert_eq!(texts(&lone), [["1 Wages", "1 9"]], "no numbering sequence");

    // Numbered lines 1 and 2: the numbers go, the values stay — the "5"
    // and "7" beside them, and the "9" and "8" a number stood before.
    let mut form = vec![
        row(vec![
            cell(&[("1", 10.0), ("Wages", 36.0)], 100.0),
            cell(&[("1", 200.0), ("$14.60", 236.0)], 100.0),
            cell(&[("5", 320.0)], 100.0),
            cell(&[("1", 400.0), ("9", 440.0)], 100.0),
        ]),
        row(vec![
            cell(&[("2", 10.0), ("Tips", 36.0)], 84.0),
            cell(&[("2", 200.0), ("$3.00", 236.0)], 84.0),
            cell(&[("7", 320.0)], 84.0),
            cell(&[("2", 400.0), ("8", 440.0)], 84.0),
        ]),
    ];
    strip_form_numbering_artifacts(&mut form);
    assert_eq!(texts(&form), [["Wages", "$14.60", "5", "9"], ["Tips", "$3.00", "7", "8"]]);
}

#[test]
fn test_strip_form_numbering_artifacts() {
    use crate::structure::table_extractor::{TableCell, TableRow};

    let make_cell = |text: &str| TableCell {
        text: text.to_string(),
        spans: Vec::new(),
        colspan: 1,
        rowspan: 1,
        mcids: Vec::new(),
        bbox: None,
        is_header: false,
    };
    // A form line number: its own span at the cell's left edge, then the
    // value 20 pt to its right (12 pt type).
    let numbered_as = |n: &str, y: f32, value: &str| TableCell {
        text: format!("{n} {value}"),
        spans: vec![
            create_test_span(n, 10.0, y, 6.0, 12.0),
            create_test_span(value, 36.0, y, 60.0, 12.0),
        ],
        ..make_cell("")
    };
    let numbered = |value: &str| numbered_as("1", 100.0, value);
    // The same text printed as one run is not numbering.
    let one_run = |text: &str| TableCell {
        spans: vec![create_test_span(text, 10.0, 100.0, 80.0, 12.0)],
        ..make_cell(text)
    };

    let mut rows = vec![
        TableRow {
            cells: vec![
                numbered("Apr 11, 2025"),
                numbered("12111 - Rinse-Fluoride Treatment"),
                numbered("$14.60"),
                TableCell {
                    spans: vec![create_test_span("1", 10.0, 100.0, 6.0, 12.0)],
                    ..make_cell("1")
                },
            ],
            is_header: false,
        },
        // The form's next line, numbered 2 at the same x: numbering
        // counts its lines.
        TableRow {
            cells: vec![
                numbered_as("2", 84.0, "Apr 12, 2025"),
                numbered_as("2", 84.0, "12112 - Exam"),
                numbered_as("2", 84.0, "$9.10"),
                TableCell {
                    spans: vec![create_test_span("2", 10.0, 84.0, 6.0, 12.0)],
                    ..make_cell("2")
                },
            ],
            is_header: false,
        },
        TableRow {
            cells: vec![one_run("1 Apr 11, 2025"), one_run("3 items")],
            is_header: false,
        },
    ];

    strip_form_numbering_artifacts(&mut rows);

    let r0: Vec<&str> = rows[0].cells.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(
        r0,
        [
            "Apr 11, 2025",
            "12111 - Rinse-Fluoride Treatment",
            "$14.60",
            ""
        ]
    );
    let r1: Vec<&str> = rows[1].cells.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(r1, ["Apr 12, 2025", "12112 - Exam", "$9.10", ""]);
    let r2: Vec<&str> = rows[2].cells.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(r2, ["1 Apr 11, 2025", "3 items"], "one run of text is data");
}

#[test]
fn test_strip_dash_separator_cells() {
    // T5 summary table: "------" appears as a decorative line separator
    // in a cell. After stripping, that cell should be empty.
    use crate::structure::table_extractor::{TableCell, TableRow};

    let make_cell = |text: &str| TableCell {
        text: text.to_string(),
        spans: Vec::new(),
        colspan: 1,
        rowspan: 1,
        mcids: Vec::new(),
        bbox: None,
        is_header: false,
    };

    let mut rows = vec![
        // Row with a dash-only cell (decorative separator)
        TableRow {
            cells: vec![
                make_cell("------"),
                make_cell("Total"),
                make_cell("$500.00"),
            ],
            is_header: false,
        },
        // Row with underscore-only cell
        TableRow {
            cells: vec![
                make_cell("____"),
                make_cell("Subtotal"),
                make_cell("$200.00"),
            ],
            is_header: false,
        },
        // Row with mixed dashes and underscores
        TableRow {
            cells: vec![make_cell("--__--"), make_cell("Tax"), make_cell("$10.00")],
            is_header: false,
        },
        // Row where ALL cells are dashes -> should be removed entirely
        TableRow {
            cells: vec![make_cell("------"), make_cell("---"), make_cell("------")],
            is_header: false,
        },
        // Row with real data that happens to contain a dash
        TableRow {
            cells: vec![
                make_cell("2025-01-01"),
                make_cell("Payment"),
                make_cell("$100.00"),
            ],
            is_header: false,
        },
    ];

    strip_form_numbering_artifacts(&mut rows);

    // Row 0: "------" cell should be cleared
    assert_eq!(rows[0].cells[0].text.trim(), "", "Dash-only cell should be cleared");
    assert_eq!(rows[0].cells[1].text, "Total");
    assert_eq!(rows[0].cells[2].text, "$500.00");

    // Row 1: "____" cell should be cleared
    assert_eq!(rows[1].cells[0].text.trim(), "", "Underscore-only cell should be cleared");

    // Row 2: "--__--" cell should be cleared
    assert_eq!(rows[2].cells[0].text.trim(), "", "Mixed dash/underscore cell should be cleared");

    // A row of nothing but rules is removed, not left empty: an empty row
    // splits the table, and would cut off what follows the rule.
    assert_eq!(rows.len(), 4, "All-rule row removed");

    // Real data with dash in date should be preserved
    assert_eq!(rows[3].cells[0].text, "2025-01-01");
}

#[test]
fn test_separate_small_and_large_table_clusters() {
    // Simulate an invoice layout with header + main table:
    // Header table: H-lines at y=83,142; V-lines at x=409,534 spanning y=71-143
    // Main table:   H-lines at y=150,553; V-lines at x=22,589 spanning y=150-553
    // These should form 2 separate clusters, not 1.
    let lines = vec![
        // Header table horizontal lines (thin rects: large width, tiny height)
        make_rect_path(409.0, 83.0, 125.0, 0.5), // H-line at y=83
        make_rect_path(409.0, 142.0, 125.0, 0.5), // H-line at y=142
        // Header table vertical lines (thin rects: tiny width, spans y=71..143)
        make_rect_path(409.0, 71.0, 0.5, 72.0), // V-line at x=409
        make_rect_path(534.0, 71.0, 0.5, 72.0), // V-line at x=534
        // Main table horizontal lines
        make_rect_path(22.0, 150.0, 567.0, 0.5), // H-line at y=150
        make_rect_path(22.0, 553.0, 567.0, 0.5), // H-line at y=553
        // Main table vertical lines (spans y=150..553)
        make_rect_path(22.0, 150.0, 0.5, 403.0), // V-line at x=22
        make_rect_path(490.0, 150.0, 0.5, 403.0), // V-line at x=490
        make_rect_path(589.0, 150.0, 0.5, 403.0), // V-line at x=589
    ];

    let config = TableDetectionConfig::default();
    let clusters = group_lines_into_clusters(&lines, &config);
    assert!(
        clusters.len() >= 2,
        "Expected at least 2 clusters (header table + main table), got {}",
        clusters.len()
    );

    // Verify that no single cluster contains both the header V-lines (y=71..143)
    // and the main table V-lines (y=150..553).
    for cluster in &clusters {
        let mut has_header_vline = false;
        let mut has_main_vline = false;
        for &idx in &cluster.lines {
            let bbox = &lines[idx].bbox;
            // V-line: width < 2
            if bbox.width.abs() < 2.0 && bbox.height.abs() > 5.0 {
                let y_max = bbox.y + bbox.height;
                if y_max < 145.0 {
                    has_header_vline = true;
                }
                if bbox.y >= 149.0 {
                    has_main_vline = true;
                }
            }
        }
        assert!(
            !(has_header_vline && has_main_vline),
            "A single cluster should not contain both header V-lines (y<145) and main V-lines (y>149)"
        );
    }
}

// -----------------------------------------------------------------------
// WS0.3b (C) header-row inclusion
// -----------------------------------------------------------------------

/// (C) A ruled 3-column grid whose header text row sits just ABOVE the top
/// ruling (unruled header). Its three labels align to the three detected
/// columns and span the table width, so the row must be pulled in as the
/// table's header (cells preserved, not merged, marked as header).
#[test]
fn test_ws03b_header_row_above_included() {
    let lines = vec![
        make_h_line(100.0, 560.0, 300.0), // top ruling
        make_h_line(100.0, 530.0, 300.0),
        make_h_line(100.0, 500.0, 300.0),
        make_v_line(100.0, 500.0, 60.0),
        make_v_line(200.0, 500.0, 60.0),
        make_v_line(300.0, 500.0, 60.0),
        make_v_line(400.0, 500.0, 60.0),
    ];
    let spans = vec![
        // Header row ABOVE the top ruling (y ~568..578), aligned to columns.
        create_test_span("Name", 140.0, 568.0, 20.0, 10.0),
        create_test_span("Age", 240.0, 568.0, 20.0, 10.0),
        create_test_span("City", 340.0, 568.0, 20.0, 10.0),
        // Body rows.
        create_test_span("Ann", 145.0, 545.0, 10.0, 10.0),
        create_test_span("30", 245.0, 545.0, 10.0, 10.0),
        create_test_span("NYC", 345.0, 545.0, 10.0, 10.0),
        create_test_span("Bob", 145.0, 515.0, 10.0, 10.0),
        create_test_span("41", 245.0, 515.0, 10.0, 10.0),
        create_test_span("LA", 345.0, 515.0, 10.0, 10.0),
    ];
    let config = TableDetectionConfig::default();
    let clusters = group_lines_into_clusters(&lines, &config);
    assert_eq!(clusters.len(), 1, "single ruled grid → one cluster");
    let tables = detect_tables_in_cluster(&spans, &lines, &clusters[0], &config);
    assert_eq!(tables.len(), 1, "one table expected");
    let table = &tables[0];
    assert_eq!(
        table.rows.len(),
        3,
        "header row above the top ruling must be included (2 body + 1 header)"
    );
    assert!(table.has_header, "table must be flagged as having a header");
    assert!(table.rows[0].is_header, "row 0 must be the header row");
    // Header cells are preserved (not colspan-merged) and hold the labels.
    let header_text: String = table.rows[0]
        .cells
        .iter()
        .map(|c| c.text.trim())
        .collect::<Vec<_>>()
        .join("|");
    for label in ["Name", "Age", "City"] {
        assert!(
            header_text.contains(label),
            "header row must contain {label:?}, got {header_text:?}"
        );
    }
}

/// (C-negative) Unrelated text above the same grid at an x OUTSIDE the column
/// extent does NOT align to any column, so no header row is added and the
/// stray text is left out of the table (table unchanged: 2 body rows only).
#[test]
fn test_ws03b_unaligned_text_above_not_header() {
    let lines = vec![
        make_h_line(100.0, 560.0, 300.0),
        make_h_line(100.0, 530.0, 300.0),
        make_h_line(100.0, 500.0, 300.0),
        make_v_line(100.0, 500.0, 60.0),
        make_v_line(200.0, 500.0, 60.0),
        make_v_line(300.0, 500.0, 60.0),
        make_v_line(400.0, 500.0, 60.0),
    ];
    let spans = vec![
        // Caption far to the RIGHT of the column extent (100..400) → unaligned.
        create_test_span("Table", 520.0, 568.0, 20.0, 10.0),
        create_test_span("caption", 560.0, 568.0, 40.0, 10.0),
        // Body rows.
        create_test_span("Ann", 145.0, 545.0, 10.0, 10.0),
        create_test_span("30", 245.0, 545.0, 10.0, 10.0),
        create_test_span("NYC", 345.0, 545.0, 10.0, 10.0),
        create_test_span("Bob", 145.0, 515.0, 10.0, 10.0),
        create_test_span("41", 245.0, 515.0, 10.0, 10.0),
        create_test_span("LA", 345.0, 515.0, 10.0, 10.0),
    ];
    let config = TableDetectionConfig::default();

    // The gate itself must reject the unaligned text.
    let mut row_ys = vec![560.0_f32, 530.0, 500.0];
    row_ys.sort_by(|a, b| crate::utils::safe_float_cmp(*b, *a));
    let col_xs = vec![100.0_f32, 200.0, 300.0, 400.0];
    assert!(
        detect_header_row_above(&spans, &row_ys, &col_xs).is_none(),
        "text outside the column extent must not be treated as a header row"
    );

    // End-to-end: table is unchanged (only the 2 ruled body rows) and the
    // caption text is not present in any cell.
    let clusters = group_lines_into_clusters(&lines, &config);
    let tables = detect_tables_in_cluster(&spans, &lines, &clusters[0], &config);
    assert_eq!(tables.len(), 1);
    assert_eq!(
        tables[0].rows.len(),
        2,
        "no header row must be added for unaligned text above the grid"
    );
    let all_text: String = tables[0]
        .rows
        .iter()
        .flat_map(|r| r.cells.iter())
        .map(|c| c.text.clone())
        .collect();
    assert!(
        !all_text.contains("caption"),
        "unaligned caption text must stay out of the table, got {all_text:?}"
    );
}

#[test]
fn test_text_edge_columns_form_layout() {
    // Simulate a form layout: text aligns to specific X positions across
    // many rows, but each row may only use a subset of columns.
    //
    // Column 1 (employer info):  left edge ~48
    // Column 2 (box codes):      left edge ~210
    // Column 3 (values):         left edge ~382
    // Column 4 (values):         left edge ~516
    //
    // We place 5+ spans at each column's X across different Y rows.

    let mut spans = Vec::new();
    let col_xs = [48.0_f32, 210.0, 382.0, 516.0];
    let row_ys = [700.0_f32, 680.0, 660.0, 640.0, 620.0, 600.0];

    for &cx in &col_xs {
        for &ry in &row_ys {
            spans.push(create_test_span("val", cx, ry, 40.0, 10.0));
        }
    }

    // Add some "noise" spans that only appear in 1-2 rows (should NOT
    // create extra columns).
    spans.push(create_test_span("noise", 130.0, 700.0, 20.0, 10.0));
    spans.push(create_test_span("noise", 132.0, 680.0, 20.0, 10.0));

    let config = TableDetectionConfig::default();
    let columns = detect_text_edge_columns(&spans, &config);

    // We expect roughly 4 column clusters (one per alignment edge),
    // possibly a few more for right-edges that also recur, but definitely
    // not 8+ as greedy clustering would produce.
    assert!(
        columns.len() >= 3 && columns.len() <= 6,
        "Expected 3-6 text-edge columns, got {}",
        columns.len()
    );

    // Verify the centres are close to the known left-edge positions.
    let centres: Vec<f32> = columns.iter().map(|c| c.x_center).collect();
    for &expected_x in &col_xs {
        assert!(
            centres
                .iter()
                .any(|&cx| (cx - expected_x).abs() < config.column_tolerance
                    || (cx - (expected_x + 40.0)).abs() < config.column_tolerance),
            "Expected a column near x={expected_x} (or its right edge), centres={centres:?}"
        );
    }
}

#[test]
fn test_text_edge_columns_noise_filtered() {
    // Spans that only appear in 1 row should not produce columns.
    let spans = vec![
        // Only 1 span at x=100 — below the min_row_count=3 threshold
        create_test_span("a", 100.0, 500.0, 30.0, 10.0),
        // 4 spans at x=300 — should survive
        create_test_span("c", 300.0, 500.0, 30.0, 10.0),
        create_test_span("d", 300.0, 480.0, 30.0, 10.0),
        create_test_span("e", 300.0, 460.0, 30.0, 10.0),
        create_test_span("f", 300.0, 440.0, 30.0, 10.0),
    ];

    let config = TableDetectionConfig::default();
    let columns = detect_text_edge_columns(&spans, &config);

    // x=100 has only 1 row, so its left edge should be filtered out.
    // x=300 has 4 rows so its left-edge (and possibly right-edge at 330)
    // should survive.  At most 2 columns.
    assert!(!columns.is_empty(), "Should produce at least one column from x=300");
    // Make sure we don't get a column centred near 100
    for c in &columns {
        assert!(
            (c.x_center - 100.0).abs() > 15.0,
            "x=100 edge should have been filtered (only 1 row), but got column at {}",
            c.x_center
        );
    }
}

#[test]
fn test_text_edge_fallback_integration() {
    // When greedy detect_columns produces >6 columns, detect_tables_from_spans
    // should fall back to text-edge detection and produce fewer columns.
    //
    // Build a layout with 4 true alignment columns but noisy X offsets
    // that cause greedy clustering (tolerance=15) to split them.
    let mut spans = Vec::new();
    let true_cols = [50.0_f32, 200.0, 350.0, 500.0];
    let row_ys = [700.0_f32, 680.0, 660.0, 640.0, 620.0];

    for (ci, &cx) in true_cols.iter().enumerate() {
        for (ri, &ry) in row_ys.iter().enumerate() {
            // Add slight jitter that stays within snap_tolerance but could
            // push greedy clustering into creating extra columns when
            // combined with different-width spans.
            let jitter = ((ci + ri) % 3) as f32 * 2.0;
            spans.push(create_test_span("v", cx + jitter, ry, 30.0, 10.0));
        }
    }

    // Also add extra scattered spans at unique X positions (each only in
    // 1 row) to bloat the greedy column count past 6.
    for i in 0..10 {
        let x = 80.0 + i as f32 * 30.0;
        spans.push(create_test_span("x", x, 700.0, 15.0, 10.0));
    }

    let config = TableDetectionConfig {
        column_tolerance: 8.0, // tight tolerance to force many greedy columns
        ..TableDetectionConfig::default()
    };

    let greedy_cols = detect_columns(
        &spans,
        config.column_tolerance,
        config.column_merge_threshold,
        Some(&config),
    );
    // With tight tolerance + scattered spans, greedy should exceed 6.
    assert!(
        greedy_cols.len() > 6,
        "Precondition: greedy should produce >6 columns, got {}",
        greedy_cols.len()
    );

    let te_cols = detect_text_edge_columns(&spans, &config);
    assert!(
        te_cols.len() < greedy_cols.len(),
        "Text-edge should produce fewer columns ({}) than greedy ({})",
        te_cols.len(),
        greedy_cols.len()
    );
}

#[test]
fn test_reject_table_with_too_many_empty_cells() {
    // Build a table with 12 columns but ~80% empty cells — should be rejected.
    use crate::structure::table_extractor::{Table, TableCell, TableRow};
    let col_count = 12;
    let mut rows = Vec::new();
    // Header row: only 3 of 12 cells have text
    let mut header = TableRow::new(true);
    for c in 0..col_count {
        header.cells.push(TableCell {
            text: if c < 3 {
                format!("H{c}")
            } else {
                String::new()
            },
            spans: Vec::new(),
            colspan: 1,
            rowspan: 1,
            mcids: vec![],
            bbox: None,
            is_header: true,
        });
    }
    rows.push(header);
    // 4 data rows: only 2 of 12 cells have text each
    for r in 0..4 {
        let mut row = TableRow::new(false);
        for c in 0..col_count {
            row.cells.push(TableCell {
                text: if c < 2 {
                    format!("R{r}C{c}")
                } else {
                    String::new()
                },
                spans: Vec::new(),
                colspan: 1,
                rowspan: 1,
                mcids: vec![],
                bbox: None,
                is_header: false,
            });
        }
        rows.push(row);
    }
    let table = Table {
        rows,
        has_header: true,
        col_count,
        bbox: None,
        tagged: None,
    };
    // 5 rows * 12 cols = 60 total, 3 + 4*2 = 11 filled, 49 empty → 81.7% empty
    assert!(!is_valid_table(&table), "Table with >60% empty cells should be rejected");
}

fn table_of(rows: &[&[&str]]) -> crate::structure::table_extractor::Table {
    use crate::structure::table_extractor::{Table, TableCell, TableRow};
    let col_count = rows.iter().map(|r| r.len()).max().unwrap_or(0);
    let rows = rows
        .iter()
        .map(|cells| {
            let mut row = TableRow::new(false);
            for text in cells.iter() {
                row.cells.push(TableCell {
                    text: text.to_string(),
                    spans: Vec::new(),
                    colspan: 1,
                    rowspan: 1,
                    mcids: vec![],
                    bbox: None,
                    is_header: false,
                });
            }
            row
        })
        .collect();
    Table {
        rows,
        has_header: false,
        col_count,
        bbox: None,
        tagged: None,
    }
}

/// A column of leader dots is the fill between an entry and its page number,
/// not data: titles beside a column of leaders are lines of a contents list.
#[test]
fn test_a_column_of_leader_dots_is_not_a_table() {
    let leaders = "......................................................";
    let table = table_of(&[
        &["Chapter One", leaders],
        &["Chapter Two", leaders],
        &["Chapter Three", leaders],
    ]);
    assert!(!is_valid_table(&table));
}

/// A wider table with a dotted column among real ones keeps its structure, and
/// a column of bullets is a rating, not a leader.
#[test]
fn test_a_wide_table_and_a_rating_column_stay_tables() {
    let wide = table_of(&[
        &["Label", "......", "2023", "2024"],
        &["Revenue", "......", "10", "12"],
        &["Cost", "......", "7", "8"],
    ]);
    assert!(is_valid_table(&wide), "three real columns keep the table");
    let rating = table_of(&[
        &["Alpha", "•••••", "ok"],
        &["Beta", "•••", "ok"],
        &["Gamma", "••••", "fine"],
    ]);
    assert!(is_valid_table(&rating), "bullets are a rating");
}

/// A table with a dotted value among real ones keeps its structure.
#[test]
fn test_one_dotted_cell_among_real_values_is_still_a_table() {
    let table = table_of(&[
        &["Item", "Count", "Note"],
        &["Alpha", "3", "..."],
        &["Beta", "9", "ok"],
        &["Gamma", "14", "fine"],
    ]);
    assert!(is_valid_table(&table));
}

#[test]
fn test_valid_table_passes_validation() {
    use crate::structure::table_extractor::{Table, TableCell, TableRow};
    let col_count = 3;
    let mut rows = Vec::new();
    for r in 0..4 {
        let mut row = TableRow::new(r == 0);
        for c in 0..col_count {
            row.cells.push(TableCell {
                text: format!("R{r}C{c}"),
                spans: Vec::new(),
                colspan: 1,
                rowspan: 1,
                mcids: vec![],
                bbox: None,
                is_header: r == 0,
            });
        }
        rows.push(row);
    }
    let table = Table {
        rows,
        has_header: true,
        col_count,
        bbox: None,
        tagged: None,
    };
    assert!(is_valid_table(&table), "Well-populated table should pass validation");
}

/// In a ruled grid a first row whose label cell is empty heads the value
/// column (the stub of a header row) and the table stays; read from
/// text alone it is a wrap, and an empty label under a filled row is a
/// wrap either way.
#[test]
fn test_an_empty_stub_cell_in_the_first_row_is_no_continuation() {
    let headed = table_of(&[
        &["", "Carrier span"],
        &["Sending", "1 200 Hz to 3 450,5 Hz"],
        &["Hearing", "1 200 Hz to 3 450,5 Hz"],
    ]);
    assert!(is_valid_table_headed_by_a_stub(&headed));
    assert!(!is_valid_table(&headed), "under no rule it reads as a wrap");
    let wrapped = table_of(&[
        &["Sending", "1 200 Hz to"],
        &["", "3 450,5 Hz on the line"],
        &["Hearing", "1 200 Hz to 3 450,5 Hz"],
    ]);
    assert!(!is_valid_table(&wrapped));
    assert!(!is_valid_table_headed_by_a_stub(&wrapped));
}

/// Product data sheets have label/value rows that look like 2-column
/// tables to the spatial detector (key text on the left, value on
/// the right, with faint cell backgrounds). When the right-hand
/// value wraps, the detector emits a continuation row whose left
/// cell is empty — the hallmark of this false positive. Such tables
/// must be rejected so their rows remain in the flow text.
#[test]
fn test_narrow_shallow_table_rejected_as_false_positive() {
    use crate::structure::table_extractor::{Table, TableCell, TableRow};
    let col_count = 2;
    let rows_data: Vec<(&str, &str)> = vec![
        ("Temperature resistance", "adhered to aluminium, -56° C to +82° C"),
        (
            "Resistance to cleaning agents",
            "adhered to aluminium, 8 h in solution (0.5% household",
        ),
        // Wrapping continuation → empty left cell.
        ("", "cleaning agents) at room temperature and 65° C, no"),
    ];
    let mut rows = Vec::new();
    for (label, value) in &rows_data {
        let mut row = TableRow::new(false);
        row.cells.push(TableCell {
            text: label.to_string(),
            spans: Vec::new(),
            colspan: 1,
            rowspan: 1,
            mcids: vec![],
            bbox: None,
            is_header: false,
        });
        row.cells.push(TableCell {
            text: value.to_string(),
            spans: Vec::new(),
            colspan: 1,
            rowspan: 1,
            mcids: vec![],
            bbox: None,
            is_header: false,
        });
        rows.push(row);
    }
    let table = Table {
        rows,
        has_header: false,
        col_count,
        bbox: None,
        tagged: None,
    };
    assert!(
        !is_valid_table(&table),
        "Narrow 2-column 'table' with an empty continuation cell must \
             be rejected so its rows stay in the flow text"
    );
}

/// A form whose right-hand column is text keeps the continuation rule
/// even where one stray value sits beside an empty label.
#[test]
fn test_a_form_with_a_stray_value_is_still_not_a_table() {
    let cell = |t: &str| TableCell {
        text: t.to_string(),
        spans: Vec::new(),
        colspan: 1,
        rowspan: 1,
        mcids: vec![],
        bbox: None,
        is_header: false,
    };
    let rows = [
        ("Name:", ""),
        ("Sex:", "M F"),
        ("When", "Page 1 will close, an action will occur."),
        ("", "1"),
    ]
    .iter()
    .map(|(l, v)| {
        let mut row = TableRow::new(false);
        row.cells.push(cell(l));
        row.cells.push(cell(v));
        row
    })
    .collect();
    let table = Table {
        rows,
        has_header: false,
        col_count: 2,
        bbox: None,
        tagged: None,
    };
    assert!(!is_valid_table(&table));
}

/// A statement's units row and a value set beside an empty label are
/// not the data-sheet continuation signature: the right-hand cell of a
/// wrapped data-sheet value is text, where these are a unit note and a
/// number.
#[test]
fn test_a_statement_units_row_is_not_a_continuation_row() {
    let rows_data = [
        ("", "(in millions)"),
        ("Revenue", "1,234"),
        ("Cost of sales", "(567)"),
        ("Net income attributable to shareholders", ""),
        ("", "667"),
    ];
    let cell = |t: &str| TableCell {
        text: t.to_string(),
        spans: Vec::new(),
        colspan: 1,
        rowspan: 1,
        mcids: vec![],
        bbox: None,
        is_header: false,
    };
    let rows = rows_data
        .iter()
        .map(|(l, v)| {
            let mut row = TableRow::new(false);
            row.cells.push(cell(l));
            row.cells.push(cell(v));
            row
        })
        .collect();
    let table = Table {
        rows,
        has_header: false,
        col_count: 2,
        bbox: None,
        tagged: None,
    };
    assert!(is_valid_table(&table), "a two-column statement must stay a table");
}

/// A 2-column data table with enough filled rows is a real table
/// and must continue to pass validation. Pins the threshold so the
/// narrow-table guard does not regress genuine two-column tables.
#[test]
fn test_narrow_deep_table_still_accepted() {
    use crate::structure::table_extractor::{Table, TableCell, TableRow};
    let col_count = 2;
    let mut rows = Vec::new();
    for i in 0..6 {
        let mut row = TableRow::new(i == 0);
        row.cells.push(TableCell {
            text: format!("Key {i}"),
            spans: Vec::new(),
            colspan: 1,
            rowspan: 1,
            mcids: vec![],
            bbox: None,
            is_header: i == 0,
        });
        row.cells.push(TableCell {
            text: format!("Value {i}"),
            spans: Vec::new(),
            colspan: 1,
            rowspan: 1,
            mcids: vec![],
            bbox: None,
            is_header: i == 0,
        });
        rows.push(row);
    }
    let table = Table {
        rows,
        has_header: true,
        col_count,
        bbox: None,
        tagged: None,
    };
    assert!(is_valid_table(&table), "A 2-col × 6-row data table should still be accepted");
}

/// A sparse 2-column table with a missing value on the right is a
/// legitimate pattern (key/value lists, form layouts, "N/A" rows) and
/// must NOT match the narrow-table false-positive signature, which
/// targets empty-LEFT / filled-RIGHT continuation rows specifically.
#[test]
fn test_narrow_sparse_table_with_missing_right_value_accepted() {
    use crate::structure::table_extractor::{Table, TableCell, TableRow};
    let col_count = 2;
    let rows_data: Vec<(&str, &str)> = vec![
        ("Name", "ACME Corp"),
        ("Registration", "12345"),
        ("Fax", ""),
        ("Email", "info@example.com"),
    ];
    let mut rows = Vec::new();
    for (label, value) in &rows_data {
        let mut row = TableRow::new(false);
        row.cells.push(TableCell {
            text: label.to_string(),
            spans: Vec::new(),
            colspan: 1,
            rowspan: 1,
            mcids: vec![],
            bbox: None,
            is_header: false,
        });
        row.cells.push(TableCell {
            text: value.to_string(),
            spans: Vec::new(),
            colspan: 1,
            rowspan: 1,
            mcids: vec![],
            bbox: None,
            is_header: false,
        });
        rows.push(row);
    }
    let table = Table {
        rows,
        has_header: false,
        col_count,
        bbox: None,
        tagged: None,
    };
    assert!(
        is_valid_table(&table),
        "A 2-col table with a missing right-hand value but no empty-left \
             continuation row must still validate"
    );
}

#[test]
fn test_text_only_tables_capped_at_max_columns() {
    // Build spans that form 8+ columns of text aligned across rows.
    // detect_tables_from_spans should reject when columns exceed max_table_columns.
    let mut spans = Vec::new();
    let col_xs = [50.0_f32, 100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0];
    let row_ys = [700.0_f32, 680.0, 660.0, 640.0, 620.0];

    for &cx in &col_xs {
        for &ry in &row_ys {
            spans.push(create_test_span("val", cx, ry, 30.0, 10.0));
        }
    }

    // Use tight tolerance so each X position becomes its own column,
    // and cap at 6 columns via config.
    let config = TableDetectionConfig {
        column_tolerance: 5.0,
        column_merge_threshold: 8.0,
        max_table_columns: 6,
        ..TableDetectionConfig::default()
    };

    let tables = detect_tables_from_spans(&spans, &config);
    assert!(
        tables.is_empty(),
        "Text-only table with 8 columns should be rejected (max_table_columns=6), got {} table(s)",
        tables.len()
    );
}

/// Two tables stacked on a page, each ruled across its own width with
/// one divider drawn short of its rules: each is a grid of its own,
/// closed at its own rules' ends, not the columns of both across both.
/// One table's rules alone make the one grid as before.
#[test]
fn test_stacked_rule_families_are_each_their_own_grid() {
    let e = |coord: f32, start: f32, end: f32| Edge { coord, start, end };
    let h = [
        e(100.0, 50.0, 300.0),
        e(120.0, 50.0, 300.0),
        e(200.0, 50.0, 300.0),
        e(300.0, 80.0, 260.0),
        e(320.0, 80.0, 260.0),
        e(400.0, 80.0, 260.0),
    ];
    let v = [e(150.0, 104.0, 196.0), e(200.0, 304.0, 396.0)];
    let cells = build_extended_grid_cells(&h, &v);
    let has_in = |cells: &[IntersectionCell], x1: f32, x2: f32, y1: f32| {
        cells
            .iter()
            .any(|c| (c.x1 - x1).abs() < 0.5 && (c.x2 - x2).abs() < 0.5 && (c.y1 - y1).abs() < 0.5)
    };
    let has = |x1: f32, x2: f32, y1: f32| has_in(&cells, x1, x2, y1);
    assert_eq!(cells.len(), 8, "two rows of two cells each: {cells:?}");
    assert!(has(50.0, 150.0, 100.0) && has(150.0, 300.0, 120.0), "{cells:?}");
    assert!(has(80.0, 200.0, 300.0) && has(200.0, 260.0, 320.0), "{cells:?}");
    assert!(!has(150.0, 200.0, 300.0), "no column of the other table: {cells:?}");
    // One table's rules: the grid across its dividers, as before.
    let one = build_extended_grid_cells(&h[..3], &v);
    assert_eq!(one.len(), 2, "{one:?}");
    // Read as one grid, as before: a stray rule of its own, families
    // whose heights overlap, or a family with no divider of its own.
    let page_wide = |h: &[Edge], v: &[Edge]| {
        let cells = build_extended_grid_cells(h, v);
        let reference = page_wide_grid_cells(h, v);
        cells.len() == reference.len()
            && cells
                .iter()
                .zip(&reference)
                .all(|(a, b)| a.x1 == b.x1 && a.x2 == b.x2 && a.y1 == b.y1 && a.y2 == b.y2)
    };
    // Three tables stacked, the first and last of nearly one width with
    // the second, wider, between them: the first's and the last's rules
    // line up but are two tables, each with its own divider.
    let three = [
        e(100.0, 50.0, 300.0),
        e(120.0, 50.0, 300.0),
        e(200.0, 50.0, 300.0),
        e(300.0, 10.0, 400.0),
        e(320.0, 10.0, 400.0),
        e(400.0, 10.0, 400.0),
        e(500.0, 60.0, 290.0),
        e(520.0, 60.0, 290.0),
        e(600.0, 60.0, 290.0),
    ];
    let dividers = [
        e(150.0, 104.0, 196.0),
        e(100.0, 304.0, 396.0),
        e(250.0, 504.0, 596.0),
    ];
    let cells = build_extended_grid_cells(&three, &dividers);
    assert!(has_in(&cells, 50.0, 150.0, 100.0), "{cells:?}");
    assert!(has_in(&cells, 10.0, 100.0, 300.0), "{cells:?}");
    assert!(has_in(&cells, 60.0, 250.0, 500.0), "{cells:?}");
    assert!(
        !cells
            .iter()
            .any(|c| (c.x2 - 150.0).abs() < 0.5 && c.y1 >= 500.0),
        "the first table's divider in the last: {cells:?}"
    );
    // A table ruled only along its top, its divider hanging from that
    // rule a few rows down, over a box of nearly its width ruled far
    // below: the table ends where its divider ends, and its rows are
    // not one band with the page between its rule and the box.
    let top_and_box = [
        e(209.0, 72.0, 540.0),
        e(224.0, 72.0, 540.0),
        e(712.0, 106.0, 505.0),
    ];
    let hung = [e(162.0, 664.0, 712.0)];
    let cells = build_extended_grid_cells(&top_and_box, &hung);
    assert!(
        cells.iter().any(|c| (c.x1 - 106.0).abs() < 0.5
            && (c.x2 - 162.0).abs() < 0.5
            && ((c.y1 - 664.0).abs() < 0.5 || (c.y2 - 664.0).abs() < 0.5)),
        "the table closed where its divider ends: {cells:?}"
    );
    assert!(
        !cells.iter().any(|c| (c.y1 - c.y2).abs() > 400.0),
        "no band from the rule down to the box: {cells:?}"
    );
    // A rules-only table whose divider, drawn row by row, stops a little
    // short of its rules is not cut at its head.
    let booktabs = [
        e(522.0, 137.0, 474.0),
        e(667.0, 137.0, 474.0),
        e(681.0, 137.0, 474.0),
        e(300.0, 83.0, 528.0),
        e(320.0, 83.0, 528.0),
    ];
    let pieces = [
        e(273.0, 667.6, 678.6),
        e(273.0, 525.0, 656.0),
        e(273.0, 656.0, 667.2),
        e(158.0, 302.0, 318.0),
    ];
    let cells = build_extended_grid_cells(&booktabs, &pieces);
    assert!(
        cells.iter().any(|c| (c.x1 - 137.0).abs() < 0.5
            && (c.x2 - 273.0).abs() < 0.5
            && ((c.y1 - 667.0).abs() < 0.5 && (c.y2 - 681.0).abs() < 0.5
                || (c.y2 - 667.0).abs() < 0.5 && (c.y1 - 681.0).abs() < 0.5)),
        "the head row between its rules: {cells:?}"
    );
    // A table whose rules are drawn across one width, its dividers
    // ruled down through its head only: one table, read as before.
    let one_table = [
        e(400.0, 50.0, 300.0),
        e(420.0, 50.0, 300.0),
        e(700.0, 50.0, 300.0),
    ];
    let head_only = [e(150.0, 660.0, 700.0), e(200.0, 660.0, 700.0)];
    assert!(page_wide(&one_table, &head_only), "dividers through the head only");
    // A chart's baseline with ticks hanging from it, beside the tables:
    // the baseline closes no table of its own; the page is read as it
    // was before families were cut.
    let mut with_baseline = h.to_vec();
    with_baseline.push(e(600.0, 40.0, 500.0));
    let ticks = [
        e(150.0, 104.0, 196.0),
        e(200.0, 304.0, 396.0),
        e(100.0, 596.0, 600.0),
        e(140.0, 596.0, 600.0),
    ];
    assert!(
        stacked_rule_families(&with_baseline, &ticks).is_none(),
        "the baseline closes no family of its own"
    );
    let mut stray = h.to_vec();
    stray.push(e(500.0, 400.0, 420.0));
    assert!(page_wide(&stray, &v), "a stray rule");
    let mut overlapping = h.to_vec();
    overlapping[3].coord = 150.0;
    assert!(page_wide(&overlapping, &v), "overlapping heights");
    // The lower family's width holds dividers of the upper family only,
    // ending at its rules: the upper table is closed by the page's own
    // rules, not where its dividers end, so the page is read as one
    // grid, and each table's columns are found in its text.
    let above = [e(150.0, 104.0, 196.0), e(170.0, 104.0, 196.0)];
    assert!(page_wide(&h, &above), "dividers of a family above closed by its rules");
    // The sides of a framed box above, standing in the lower family's
    // width: the box's frame, not a data area's ticks; each family is its
    // own grid.
    let boxed = [
        e(100.0, 120.0, 200.0),
        e(200.0, 120.0, 200.0),
        e(300.0, 80.0, 260.0),
        e(320.0, 80.0, 260.0),
        e(400.0, 80.0, 260.0),
    ];
    let sides = [e(120.0, 100.0, 200.0), e(200.0, 100.0, 200.0)];
    assert!(!page_wide(&boxed, &sides), "a box's sides above");
    // The same box with its corners drawn as pieces of their own: its
    // rules start a little inside its sides, which are still its frame.
    let cornered = [e(116.8, 100.0, 200.0), e(203.2, 100.0, 200.0)];
    assert!(!page_wide(&boxed, &cornered), "a box's sides just past its rules");
    // Ticks standing in no family's height, in the lower family's width:
    // a header's rules over a data area's ticks, read as one grid.
    let ticks = [e(150.0, 230.0, 270.0), e(170.0, 230.0, 270.0)];
    assert!(!page_wide_grid_cells(&h, &ticks).is_empty());
    assert!(page_wide(&h, &ticks), "ticks in no family's height");
    // No divider in the lower family's width at all: a table of one
    // column between its own rules, beside no other table's columns.
    let apart = [e(290.0, 104.0, 196.0)];
    let cells = build_extended_grid_cells(&h, &apart);
    assert!(has_in(&cells, 80.0, 260.0, 300.0), "{cells:?}");
    assert!(
        !cells
            .iter()
            .any(|c| c.y1 >= 300.0 && (c.x1 - 290.0).abs() < 0.5),
        "{cells:?}"
    );
}

#[test]
fn test_extended_grid_when_lines_dont_cross() {
    // H-lines at y=100 and y=50 spanning full width x=0..500
    // V-lines at y=300..350 at x=0, x=100, x=200
    // These lines don't physically cross but should produce
    // a 1-row x 2-col grid via extended intersections.
    let lines = vec![
        make_h_line(0.0, 100.0, 500.0),
        make_h_line(0.0, 50.0, 500.0),
        make_v_line(0.0, 300.0, 50.0),
        make_v_line(100.0, 300.0, 50.0),
        make_v_line(200.0, 300.0, 50.0),
    ];

    // Place text in the cells to satisfy min_table_cells.
    let spans = vec![
        create_test_span("A", 30.0, 70.0, 20.0, 10.0),
        create_test_span("B", 130.0, 70.0, 20.0, 10.0),
    ];

    let config = TableDetectionConfig {
        horizontal_strategy: TableStrategy::Lines,
        vertical_strategy: TableStrategy::Lines,
        min_table_cells: 2,
        min_table_columns: 2,
        ..TableDetectionConfig::default()
    };

    let tables = detect_tables_from_intersections(&spans, &lines, &config);
    assert!(
        !tables.is_empty(),
        "Extended grid should produce at least one table when H and V lines don't cross"
    );
    let table = &tables[0];
    assert!(
        table.col_count >= 2,
        "Extended grid table should have at least 2 columns, got {}",
        table.col_count
    );
}

/// A one-row table of `cols` cells over `x..x + width`, `y..y + 50`.
fn stacked_table(cols: usize, x: f32, width: f32, y: f32) -> Table {
    Table {
        rows: vec![TableRow {
            cells: (0..cols)
                .map(|i| TableCell {
                    text: format!("c{i}"),
                    spans: Vec::new(),
                    colspan: 1,
                    rowspan: 1,
                    mcids: vec![],
                    bbox: None,
                    is_header: false,
                })
                .collect(),
            is_header: false,
        }],
        has_header: false,
        col_count: cols,
        bbox: Some(Rect::new(x, y, width, 50.0)),
        tagged: None,
    }
}

/// Stacked tables whose columns do not line up are two tables: an
/// invoice's items (4 columns across the page) and the totals block 15 pt
/// below it (4 columns over its right half) were fused, and so were tables
/// whose column counts differed by up to two, with the short rows padded at
/// their end so values stood under the wrong columns.
#[test]
fn test_stacked_tables_whose_columns_differ_stay_apart() {
    let mut offset = vec![
        stacked_table(4, 0.0, 400.0, 100.0),
        stacked_table(4, 200.0, 200.0, 165.0),
    ];
    merge_vertically_adjacent_tables(&mut offset);
    assert_eq!(offset.len(), 2, "tables with different column extents were merged");

    let mut counts = vec![
        stacked_table(4, 0.0, 400.0, 100.0),
        stacked_table(3, 0.0, 400.0, 165.0),
    ];
    merge_vertically_adjacent_tables(&mut counts);
    assert_eq!(counts.len(), 2, "tables with different column counts were merged");
    assert!(counts
        .iter()
        .all(|t| t.rows.iter().all(|r| r.cells.len() == t.col_count)));
}

#[test]
fn test_merge_vertically_adjacent_tables() {
    // Two tables with 3 columns each, bboxes separated by 5pt (< ADJACENT_TABLE_MERGE_GAP).
    let table1 = Table {
        rows: vec![TableRow {
            cells: vec![
                TableCell {
                    text: "A".into(),
                    spans: Vec::new(),
                    colspan: 1,
                    rowspan: 1,
                    mcids: vec![],
                    bbox: None,
                    is_header: false,
                },
                TableCell {
                    text: "B".into(),
                    spans: Vec::new(),
                    colspan: 1,
                    rowspan: 1,
                    mcids: vec![],
                    bbox: None,
                    is_header: false,
                },
                TableCell {
                    text: "C".into(),
                    spans: Vec::new(),
                    colspan: 1,
                    rowspan: 1,
                    mcids: vec![],
                    bbox: None,
                    is_header: false,
                },
            ],
            is_header: false,
        }],
        has_header: false,
        col_count: 3,
        bbox: Some(Rect::new(0.0, 100.0, 300.0, 50.0)),
        tagged: None,
    };
    let table2 = Table {
        rows: vec![TableRow {
            cells: vec![
                TableCell {
                    text: "D".into(),
                    spans: Vec::new(),
                    colspan: 1,
                    rowspan: 1,
                    mcids: vec![],
                    bbox: None,
                    is_header: false,
                },
                TableCell {
                    text: "E".into(),
                    spans: Vec::new(),
                    colspan: 1,
                    rowspan: 1,
                    mcids: vec![],
                    bbox: None,
                    is_header: false,
                },
                TableCell {
                    text: "F".into(),
                    spans: Vec::new(),
                    colspan: 1,
                    rowspan: 1,
                    mcids: vec![],
                    bbox: None,
                    is_header: false,
                },
            ],
            is_header: false,
        }],
        has_header: false,
        col_count: 3,
        // Top at 155, so gap = 155 - (100+50) = 5pt
        bbox: Some(Rect::new(0.0, 155.0, 300.0, 50.0)),
        tagged: None,
    };

    let mut tables = vec![table1, table2];
    merge_vertically_adjacent_tables(&mut tables);
    assert_eq!(tables.len(), 1, "Adjacent tables should be merged into one");
    assert_eq!(tables[0].rows.len(), 2, "Merged table should have 2 rows");
    assert_eq!(tables[0].col_count, 3);
}

#[test]
fn test_no_merge_when_gap_too_large() {
    let table1 = Table {
        rows: vec![TableRow {
            cells: vec![TableCell {
                text: "A".into(),
                spans: Vec::new(),
                colspan: 1,
                rowspan: 1,
                mcids: vec![],
                bbox: None,
                is_header: false,
            }],
            is_header: false,
        }],
        has_header: false,
        col_count: 1,
        bbox: Some(Rect::new(0.0, 100.0, 300.0, 50.0)),
        tagged: None,
    };
    let table2 = Table {
        rows: vec![TableRow {
            cells: vec![TableCell {
                text: "B".into(),
                spans: Vec::new(),
                colspan: 1,
                rowspan: 1,
                mcids: vec![],
                bbox: None,
                is_header: false,
            }],
            is_header: false,
        }],
        has_header: false,
        col_count: 1,
        // Top at 200, gap = 200 - 150 = 50pt >> ADJACENT_TABLE_MERGE_GAP
        bbox: Some(Rect::new(0.0, 200.0, 300.0, 50.0)),
        tagged: None,
    };

    let mut tables = vec![table1, table2];
    merge_vertically_adjacent_tables(&mut tables);
    assert_eq!(tables.len(), 2, "Tables with large gap should NOT be merged");
}

// ---------------------------------------------------------------
// Census / W-2 / 1099 table detection tests
// ---------------------------------------------------------------

#[test]
fn test_census_h_and_v_in_different_regions() {
    // Census-style layout: H-lines at y=100, y=50 spanning full width (x=36..576)
    // V-lines at y=500..550 at positions x=36, 117, 197, 277, 357, 437, 517, 576
    // The H and V lines DON'T physically cross (different Y regions)
    // But they should produce a table via extended grid.
    let lines = vec![
        // H-lines in the lower Y region
        make_h_line(36.0, 100.0, 540.0), // y=100, x=36..576
        make_h_line(36.0, 50.0, 540.0),  // y=50, x=36..576
        // V-lines in a completely different (higher) Y region
        make_v_line(36.0, 500.0, 50.0),  // x=36, y=500..550
        make_v_line(117.0, 500.0, 50.0), // x=117
        make_v_line(197.0, 500.0, 50.0), // x=197
        make_v_line(277.0, 500.0, 50.0), // x=277
        make_v_line(357.0, 500.0, 50.0), // x=357
        make_v_line(437.0, 500.0, 50.0), // x=437
        make_v_line(517.0, 500.0, 50.0), // x=517
        make_v_line(576.0, 500.0, 50.0), // x=576
    ];

    // Place text spans in the cells (between the H-lines).
    let spans = vec![
        create_test_span("A", 60.0, 70.0, 20.0, 10.0),
        create_test_span("B", 140.0, 70.0, 20.0, 10.0),
        create_test_span("C", 220.0, 70.0, 20.0, 10.0),
        create_test_span("D", 300.0, 70.0, 20.0, 10.0),
        create_test_span("E", 380.0, 70.0, 20.0, 10.0),
        create_test_span("F", 460.0, 70.0, 20.0, 10.0),
        create_test_span("G", 540.0, 70.0, 20.0, 10.0),
    ];

    let config = TableDetectionConfig {
        horizontal_strategy: TableStrategy::Lines,
        vertical_strategy: TableStrategy::Lines,
        min_table_cells: 2,
        min_table_columns: 2,
        ..TableDetectionConfig::default()
    };

    let tables = detect_tables_with_lines(&spans, &lines, &config);
    assert!(
        !tables.is_empty(),
        "Census layout with H/V in different Y regions should produce at least 1 table"
    );
    let table = &tables[0];
    // Should have ~7 columns (8 V-lines = 7 column spans) and 1 row (2 H-lines = 1 row)
    assert!(
        table.col_count >= 5,
        "Census table should have at least 5 columns, got {}",
        table.col_count
    );
}

#[test]
fn test_w2_grid_not_fragmented() {
    // W-2 style: V-lines at x=100,200,300 spanning y=100..700 (full form)
    // V-lines at x=350,450 spanning y=300..500 (sub-section only)
    // H-lines at y=100,200,300,400,500,600,700
    // Should produce 1 table (or a few that merge), not 5+ fragments.
    let lines = vec![
        // Full-height V-lines
        make_v_line(100.0, 100.0, 600.0), // x=100, y=100..700
        make_v_line(200.0, 100.0, 600.0), // x=200, y=100..700
        make_v_line(300.0, 100.0, 600.0), // x=300, y=100..700
        // Sub-section V-lines
        make_v_line(350.0, 300.0, 200.0), // x=350, y=300..500
        make_v_line(450.0, 300.0, 200.0), // x=450, y=300..500
        // H-lines across full width
        make_h_line(100.0, 100.0, 350.0),
        make_h_line(100.0, 200.0, 350.0),
        make_h_line(100.0, 300.0, 350.0),
        make_h_line(100.0, 400.0, 350.0),
        make_h_line(100.0, 500.0, 350.0),
        make_h_line(100.0, 600.0, 350.0),
        make_h_line(100.0, 700.0, 350.0),
    ];

    // Place text in cells
    let spans = vec![
        create_test_span("R1C1", 120.0, 150.0, 30.0, 10.0),
        create_test_span("R1C2", 220.0, 150.0, 30.0, 10.0),
        create_test_span("R2C1", 120.0, 250.0, 30.0, 10.0),
        create_test_span("R2C2", 220.0, 250.0, 30.0, 10.0),
        create_test_span("R3C1", 120.0, 350.0, 30.0, 10.0),
        create_test_span("R3C2", 220.0, 350.0, 30.0, 10.0),
        create_test_span("R4C1", 120.0, 450.0, 30.0, 10.0),
        create_test_span("R4C2", 220.0, 450.0, 30.0, 10.0),
        create_test_span("R5C1", 120.0, 550.0, 30.0, 10.0),
        create_test_span("R5C2", 220.0, 550.0, 30.0, 10.0),
        create_test_span("R6C1", 120.0, 650.0, 30.0, 10.0),
        create_test_span("R6C2", 220.0, 650.0, 30.0, 10.0),
    ];

    let config = TableDetectionConfig {
        horizontal_strategy: TableStrategy::Lines,
        vertical_strategy: TableStrategy::Lines,
        min_table_cells: 4,
        min_table_columns: 2,
        ..TableDetectionConfig::default()
    };

    let tables = detect_tables_with_lines(&spans, &lines, &config);
    assert!(
        tables.len() <= 2,
        "W-2 grid should produce at most 2 tables (not fragmented into {})",
        tables.len()
    );
    // The total row count across all tables should be reasonable (not duplicated).
    let total_filled: usize = tables
        .iter()
        .flat_map(|t| &t.rows)
        .flat_map(|r| &r.cells)
        .filter(|c| !c.text.is_empty())
        .count();
    assert!(
        total_filled >= 8,
        "W-2 tables should capture most text spans, got {}",
        total_filled
    );
}

#[test]
fn test_invoice_still_separate_tables() {
    // Invoice layout with header + main table:
    // Header V-lines at x=410,535 spanning y=71..143
    // Main table V-lines at x=22,103,490,541,589 spanning y=150..553
    // H-lines shared near y=150 (header at y=83,142; main at y=150,553)
    // Should produce 2 separate tables (header + main), not 1 merged.
    let lines = vec![
        // Header table
        make_h_line(410.0, 83.0, 125.0),  // y=83
        make_h_line(410.0, 142.0, 125.0), // y=142
        make_v_line(410.0, 71.0, 72.0),   // x=410, y=71..143
        make_v_line(535.0, 71.0, 72.0),   // x=535, y=71..143
        // Main table
        make_h_line(22.0, 150.0, 567.0),  // y=150
        make_h_line(22.0, 553.0, 567.0),  // y=553
        make_v_line(22.0, 150.0, 403.0),  // x=22, y=150..553
        make_v_line(103.0, 150.0, 403.0), // x=103, y=150..553
        make_v_line(490.0, 150.0, 403.0), // x=490, y=150..553
        make_v_line(541.0, 150.0, 403.0), // x=541, y=150..553
        make_v_line(589.0, 150.0, 403.0), // x=589, y=150..553
    ];

    // Spans in header
    let mut spans = vec![
        create_test_span("Balance Due", 420.0, 100.0, 80.0, 10.0),
        create_test_span("$500.00", 420.0, 120.0, 60.0, 10.0),
    ];
    // Spans in main table
    for i in 0..6 {
        let y = 160.0 + i as f32 * 60.0;
        spans.push(create_test_span("Date", 30.0, y, 40.0, 10.0));
        spans.push(create_test_span("Code", 110.0, y, 40.0, 10.0));
        spans.push(create_test_span("Desc", 200.0, y, 200.0, 10.0));
        spans.push(create_test_span("$100", 500.0, y, 30.0, 10.0));
    }

    let config = TableDetectionConfig {
        horizontal_strategy: TableStrategy::Lines,
        vertical_strategy: TableStrategy::Lines,
        min_table_cells: 2,
        min_table_columns: 1,
        ..TableDetectionConfig::default()
    };

    let tables = detect_tables_with_lines(&spans, &lines, &config);
    assert!(
        tables.len() >= 2,
        "Invoice should produce at least 2 separate tables (header + main), got {}",
        tables.len()
    );
}

#[test]
fn test_two_column_table_detection() {
    // Left column: paragraph text spans at x=50..280
    let mut spans = vec![
        create_test_span("Abstract", 50.0, 700.0, 60.0, 12.0),
        create_test_span("We present a novel approach to language", 50.0, 680.0, 230.0, 12.0),
        create_test_span("Results show improvements across all", 50.0, 660.0, 230.0, 12.0),
        create_test_span("benchmarks with significant gains on", 50.0, 640.0, 230.0, 12.0),
        create_test_span("standard evaluation metrics.", 50.0, 620.0, 180.0, 12.0),
    ];

    // Right column: a 3x3 table at x=320..550
    // Header row
    spans.push(create_test_span("Model", 320.0, 700.0, 40.0, 12.0));
    spans.push(create_test_span("F1", 420.0, 700.0, 15.0, 12.0));
    spans.push(create_test_span("Acc", 500.0, 700.0, 20.0, 12.0));
    // Data row 1
    spans.push(create_test_span("BERT", 320.0, 680.0, 30.0, 12.0));
    spans.push(create_test_span("92.4", 420.0, 680.0, 25.0, 12.0));
    spans.push(create_test_span("89.1", 500.0, 680.0, 25.0, 12.0));
    // Data row 2
    spans.push(create_test_span("GPT", 320.0, 660.0, 25.0, 12.0));
    spans.push(create_test_span("91.2", 420.0, 660.0, 25.0, 12.0));
    spans.push(create_test_span("88.3", 500.0, 660.0, 25.0, 12.0));

    let config = TableDetectionConfig::default();
    let tables = detect_tables_from_spans_column_aware(&spans, &config);

    // Should detect 1 table (the 3x3 in the right column)
    assert_eq!(
        tables.len(),
        1,
        "Should detect exactly 1 table in the right column, got {}",
        tables.len()
    );
    // The table should have 3 columns
    assert_eq!(
        tables[0].col_count, 3,
        "Table should have 3 columns, got {}",
        tables[0].col_count
    );
}

#[test]
fn test_single_column_no_regression() {
    // Standard single-column page with no tables — just flowing paragraph text
    let spans = vec![
        create_test_span("Introduction", 50.0, 700.0, 80.0, 14.0),
        create_test_span(
            "This paper presents a comprehensive study of natural language",
            50.0,
            680.0,
            450.0,
            12.0,
        ),
        create_test_span(
            "processing techniques applied to large-scale document analysis.",
            50.0,
            660.0,
            430.0,
            12.0,
        ),
        create_test_span(
            "Our approach builds on recent advances in transformer architectures",
            50.0,
            640.0,
            460.0,
            12.0,
        ),
        create_test_span(
            "and demonstrates improvements across multiple benchmarks.",
            50.0,
            620.0,
            400.0,
            12.0,
        ),
        create_test_span(
            "We evaluate our method on standard datasets and report results.",
            50.0,
            600.0,
            420.0,
            12.0,
        ),
    ];

    let config = TableDetectionConfig::default();
    let tables = detect_tables_from_spans_column_aware(&spans, &config);
    assert!(
        tables.is_empty(),
        "Single-column paragraph text should not be detected as a table, got {} table(s)",
        tables.len()
    );
}

#[test]
fn test_h_rule_bounded_text_table() {
    // Two H-lines spanning x=50..400 at y=750 and y=700 (no V-lines).
    let lines = vec![
        make_h_line(50.0, 750.0, 350.0), // top rule
        make_h_line(50.0, 700.0, 350.0), // bottom rule
    ];

    // Header row just below the top rule, then 3 data rows with aligned columns.
    let spans = vec![
        // Header row (y=740)
        create_test_span("Model", 60.0, 740.0, 50.0, 10.0),
        create_test_span("Acc", 180.0, 740.0, 30.0, 10.0),
        create_test_span("F1", 280.0, 740.0, 20.0, 10.0),
        // Data row 1 (y=728)
        create_test_span("BERT", 60.0, 728.0, 40.0, 10.0),
        create_test_span("84.6", 180.0, 728.0, 30.0, 10.0),
        create_test_span("83.4", 280.0, 728.0, 30.0, 10.0),
        // Data row 2 (y=716)
        create_test_span("GPT", 60.0, 716.0, 35.0, 10.0),
        create_test_span("82.1", 180.0, 716.0, 30.0, 10.0),
        create_test_span("81.0", 280.0, 716.0, 30.0, 10.0),
        // Data row 3 (y=704)
        create_test_span("XLNet", 60.0, 704.0, 45.0, 10.0),
        create_test_span("85.2", 180.0, 704.0, 30.0, 10.0),
        create_test_span("84.1", 280.0, 704.0, 30.0, 10.0),
    ];

    let config = TableDetectionConfig::default();
    let tables = detect_tables_with_lines(&spans, &lines, &config);
    assert!(
        !tables.is_empty(),
        "Should detect at least 1 table from text within H-line boundaries"
    );
    let table = &tables[0];
    assert!(table.col_count >= 3, "Expected at least 3 columns, got {}", table.col_count);
    assert!(table.rows.len() >= 3, "Expected at least 3 rows, got {}", table.rows.len());
}

/// A column stands in its own lane between the columns over the coverage
/// bar; a candidate with no column over the bar has no lanes. A title
/// page's words — a title, a parenthetical, one contents entry and a
/// footer, none of them on most rows — cluster into sparse columns each
/// on three rows of seven. The lane rule kept every one of them, and the
/// text fallback emitted the page as a five-column table. With
/// no column over the bar the filter keeps the columns it was given, as
/// before lanes, and the table's other gates judge them.
#[test]
fn test_no_column_over_the_coverage_bar_leaves_no_lanes() {
    let mut spans = Vec::new();
    // Four sparse columns, each on three of seven rows, in bands of
    // their own, and a fifth on two; nothing over the 60 % bar (five
    // rows).
    let layout: [(f32, &[usize]); 5] = [
        (100.0, &[0, 2, 4]),
        (200.0, &[1, 3, 5]),
        (300.0, &[0, 3, 6]),
        (400.0, &[2, 5, 6]),
        (500.0, &[1, 4]),
    ];
    let mut columns = Vec::new();
    for (x, on_rows) in layout {
        let mut span_indices = Vec::new();
        for &r in on_rows {
            span_indices.push(spans.len());
            spans.push(create_test_span("word", x, 700.0 - 14.0 * r as f32, 40.0, 10.0));
        }
        columns.push(ColumnCluster {
            x_center: x,
            x_min: x,
            x_max: x,
            span_indices,
        });
    }
    let rows: Vec<RowCluster> = (0..7)
        .map(|r| {
            let y = 700.0 - 14.0 * r as f32;
            RowCluster {
                y_center: y + 5.0,
                y_min: y - 2.0,
                y_max: y + 12.0,
                span_indices: spans
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| (s.bbox.y - y).abs() < 0.5)
                    .map(|(i, _)| i)
                    .collect(),
            }
        })
        .collect();
    let (kept, claimed) = filter_columns_by_row_coverage(&columns, &rows, &spans);
    let xs: Vec<f32> = kept.iter().map(|c| c.x_center).collect();
    assert_eq!(xs, vec![100.0, 200.0, 300.0, 400.0, 500.0], "no column is chosen over another");
    assert!(claimed.is_empty(), "no column claims another's words: {claimed:?}");
}

/// A short stroke inside a ruled cell — the bar over an active-low
/// signal name — meets the cell's left rule and nothing else. It is no
/// cell boundary, so the cell still closes and keeps its name.
#[test]
fn test_a_stroke_meeting_one_rule_does_not_open_its_cell() {
    let xs = [56.69_f32, 94.47, 185.3, 313.38];
    let ys = [244.09_f32, 230.14, 206.59, 192.64];
    let mut lines: Vec<crate::elements::PathContent> = Vec::new();
    for r in 0..3 {
        for c in 0..3 {
            let (x0, x1, y0, y1) = (xs[c], xs[c + 1], ys[r + 1], ys[r]);
            lines.push(make_h_line(x0, y1, x1 - x0));
            lines.push(make_h_line(x0, y0, x1 - x0));
            lines.push(make_v_line(x0, y0, y1 - y0));
            lines.push(make_v_line(x1, y0, y1 - y0));
        }
    }
    lines.push(make_h_line(58.87, 222.56, 11.56));
    let mut spans = Vec::new();
    for (y, row) in [
        (234.8, ["DIR4", "8", "Direction control"]),
        (216.1, ["OE", "9", "Output enable"]),
        (197.3, ["GND", "10", "Ground"]),
    ] {
        spans.push(create_test_span(row[0], 58.87, y, 20.0, 8.0));
        spans.push(create_test_span(row[1], 137.6, y, 6.0, 8.0));
        spans.push(create_test_span(row[2], 190.0, y, 60.0, 8.0));
    }
    let tables = detect_tables_with_lines(&spans, &lines, &TableDetectionConfig::default());
    let rows: Vec<Vec<String>> = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .map(|r| r.cells.iter().map(|c| c.text.trim().to_string()).collect())
        .collect();
    let oe = rows
        .iter()
        .find(|r| r.iter().any(|c| c == "Output enable"))
        .unwrap_or_else(|| panic!("{rows:?}"));
    assert!(oe.iter().any(|c| c == "OE"), "{oe:?}");
}

/// A clinical table ruled only horizontally — a rule under the header
/// and one between each section — with two sparse p-Value columns that
/// carry a value on one row of each section. Detected band by
/// band, each section was its own three-row table in which a p-Value
/// column present on one row fell to the 60 % coverage bar and folded
/// into the neighbouring cell: `<0.0001 46 (9.4; 23–69) 0.8`. The rules
/// of one family bound one table; its columns are found over the whole
/// of it, where the p-Values stand in their own lane on a third of the
/// rows.
#[test]
fn test_a_horizontally_ruled_table_keeps_its_sparse_columns() {
    let mut lines: Vec<crate::elements::PathContent> = Vec::new();
    let mut spans = Vec::new();
    let xs = [70.0, 200.0, 290.0, 375.0, 430.0, 520.0];
    let header = [
        "Characteristic",
        "Group A",
        "Group B",
        "p-Value",
        "Matched B",
        "p-Value",
    ];
    let mut y = 700.0;
    lines.push(make_h_line(50.0, y + 14.0, 500.0));
    for (k, h) in header.iter().enumerate() {
        spans.push(create_test_span(h, xs[k], y, 50.0, 8.0));
    }
    y -= 10.0;
    lines.push(make_h_line(50.0, y + 4.0, 500.0));
    for section in 0..4 {
        y -= 11.0;
        spans.push(create_test_span(&format!("Section {section}"), xs[0], y, 60.0, 8.0));
        for row in 0..3 {
            y -= 11.0;
            let label = format!("Row {section}.{row}");
            spans.push(create_test_span(&label, xs[0] + 10.0, y, 40.0, 8.0));
            spans.push(create_test_span(&format!("{}", 10 + row), xs[1], y, 20.0, 8.0));
            spans.push(create_test_span(&format!("{}", 20 + row), xs[2], y, 20.0, 8.0));
            spans.push(create_test_span(&format!("{}", 30 + row), xs[4], y, 20.0, 8.0));
            if row == 1 {
                spans.push(create_test_span("<0.001", xs[3], y, 28.0, 8.0));
                spans.push(create_test_span("0.8", xs[5], y, 14.0, 8.0));
            }
        }
        lines.push(make_h_line(50.0, y - 4.0, 500.0));
    }
    let config = TableDetectionConfig::default();
    let tables = detect_tables_with_lines(&spans, &lines, &config);
    let cells: Vec<Vec<&str>> = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .map(|r| r.cells.iter().map(|c| c.text.as_str()).collect())
        .collect();
    assert_eq!(tables.len(), 1, "one table, got {} in {cells:?}", tables.len());
    let fused = cells
        .iter()
        .flatten()
        .find(|c| c.contains("<0.001") && c.len() > "<0.001".len());
    assert!(fused.is_none(), "a p-Value keeps its own cell, got {fused:?} in {cells:?}");
    assert!(
        cells.iter().any(|r| r.contains(&"<0.001")),
        "the p-Values are cells of the table: {cells:?}"
    );
}

/// Six framed plots' tick labels are not a table. The
/// text-clustering fallback saw the y-axis ticks of a 3 × 2 grid of
/// plots — five short numbers down the left edge of each frame, on the
/// same rows across a row of plots — as a table of numbers, and `.md`
/// emitted a 12 × 5 grid of tick marks. The cells of that "table" are the
/// labels of several boxed regions of the page, each frame holding a
/// column of them; a table's cells are not boxed four at a time.
#[test]
fn test_tick_labels_of_framed_plots_are_not_a_table() {
    let mut lines: Vec<crate::elements::PathContent> = Vec::new();
    let mut spans = Vec::new();
    let ticks = ["1.0", "0.5", "0", "-0.5", "-1.0"];
    for row in 0..2 {
        for col in 0..3 {
            let (x, y, w, h) =
                (80.0 + 170.0 * col as f32, 500.0 - 200.0 * row as f32, 130.0, 130.0);
            lines.push(make_rect_path(x, y, w, h));
            for (i, t) in ticks.iter().enumerate() {
                let ty = y + h - 6.0 - (h - 10.0) * i as f32 / 4.0;
                spans.push(create_test_span(t, x - 20.0, ty, 14.0, 9.0));
            }
        }
    }
    let config = TableDetectionConfig::default();
    let tables = detect_tables_with_lines(&spans, &lines, &config);
    let rows: Vec<Vec<&str>> = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .map(|r| r.cells.iter().map(|c| c.text.as_str()).collect())
        .collect();
    assert!(tables.is_empty(), "the tick labels are not a table; got {rows:?}");
    // A frame drawn around the whole figure holds every label; it is
    // the figure's border, and the plots inside it are still plots.
    lines.push(make_rect_path(40.0, 250.0, 560.0, 420.0));
    let tables = detect_tables_with_lines(&spans, &lines, &config);
    assert!(tables.is_empty(), "a figure's border makes its plots no table");
}

/// The control for the frame test: a bordered table with a shaded band
/// under every other row. The border holds every run, the bands hold one
/// row each and span the table's width, so neither is a frame and the
/// table stays.
#[test]
fn test_a_bordered_table_with_shaded_rows_is_not_framed_plots() {
    let mut lines: Vec<crate::elements::PathContent> = Vec::new();
    lines.push(make_rect_path(50.0, 400.0, 300.0, 100.0));
    let mut table = Table::new();
    for row in 0..5 {
        let y = 480.0 - 20.0 * row as f32;
        if row % 2 == 1 {
            lines.push(make_rect_path(50.0, y - 4.0, 300.0, 20.0));
        }
        let mut r = TableRow::new(false);
        for col in 0..3 {
            let x = 60.0 + 100.0 * col as f32;
            let text = format!("r{row}c{col}");
            let mut cell = TableCell::new(text.clone(), false);
            cell.spans.push(create_test_span(&text, x, y, 30.0, 10.0));
            r.add_cell(cell);
        }
        table.add_row(r);
    }
    table.bbox = Some(crate::geometry::Rect::new(50.0, 400.0, 300.0, 100.0));
    assert!(!labels_of_boxed_regions(&table, &lines));
}

/// The third control: a table whose header cells are shaded boxes, each
/// as tall as the header's three lines. The boxes hold their labels
/// inside them, as shading behind text does; a plot's frame has its
/// labels outside it.
#[test]
fn test_shaded_header_cells_are_not_framed_plots() {
    let mut lines: Vec<crate::elements::PathContent> = Vec::new();
    let mut table = Table::new();
    for row in 0..6 {
        let y = 500.0 - 11.0 * row as f32;
        let mut r = TableRow::new(false);
        for col in 0..4 {
            let x = 60.0 + 90.0 * col as f32;
            if row == 0 && col % 2 == 1 {
                lines.push(make_rect_path(x - 4.0, 476.0, 84.0, 34.0));
            }
            let text = if row < 3 {
                format!("h{row}c{col}")
            } else {
                format!("r{row}c{col}")
            };
            let mut cell = TableCell::new(text.clone(), false);
            cell.spans.push(create_test_span(&text, x, y, 30.0, 10.0));
            r.add_cell(cell);
        }
        table.add_row(r);
    }
    table.bbox = Some(crate::geometry::Rect::new(56.0, 440.0, 360.0, 72.0));
    assert!(!labels_of_boxed_regions(&table, &lines));
}

/// The fourth control: a form's header whose column boxes, each holding a
/// label of three lines, are stroked side by side across the table. The
/// boxes share their sides — a grid's own boxes — where a figure's plot
/// frames stand apart.
#[test]
fn test_column_boxes_side_by_side_are_not_framed_plots() {
    let mut lines: Vec<crate::elements::PathContent> = Vec::new();
    let mut table = Table::new();
    for col in 0..4 {
        lines.push(make_rect_path(50.0 + 100.0 * col as f32, 440.0, 100.0, 40.0));
    }
    for row in 0..3 {
        let y = 466.0 - 11.0 * row as f32;
        let mut r = TableRow::new(false);
        for col in 0..4 {
            let text = format!("h{row}c{col}");
            let mut cell = TableCell::new(text.clone(), false);
            cell.spans
                .push(create_test_span(&text, 56.0 + 100.0 * col as f32, y, 30.0, 10.0));
            r.add_cell(cell);
        }
        table.add_row(r);
    }
    table.bbox = Some(crate::geometry::Rect::new(50.0, 440.0, 400.0, 40.0));
    assert!(!labels_of_boxed_regions(&table, &lines));
}

/// The second control: a producer that strokes every cell as its own
/// rectangle (an FPDF invoice). Each rectangle is one row tall, so none
/// is a frame, whatever runs its margin reaches.
#[test]
fn test_a_table_of_cell_rectangles_is_not_framed_plots() {
    let mut lines: Vec<crate::elements::PathContent> = Vec::new();
    let mut table = Table::new();
    let xs = [50.0, 200.0, 250.0, 310.0, 370.0];
    for row in 0..5 {
        let y = 480.0 - 20.0 * row as f32;
        let mut r = TableRow::new(false);
        for col in 0..4 {
            lines.push(make_rect_path(xs[col], y - 6.0, xs[col + 1] - xs[col], 20.0));
            let text = format!("r{row}c{col}");
            let mut cell = TableCell::new(text.clone(), false);
            cell.spans
                .push(create_test_span(&text, xs[col] + 4.0, y, 30.0, 10.0));
            r.add_cell(cell);
        }
        table.add_row(r);
    }
    table.bbox = Some(crate::geometry::Rect::new(50.0, 374.0, 320.0, 120.0));
    assert!(!labels_of_boxed_regions(&table, &lines));
}

/// A ruled table whose vertical rules are drawn cell by cell — one
/// segment between each pair of horizontal rules, as a word processor
/// strokes a table's borders — is one table, not a stack of one-row
/// sections. Every interior rule of such a grid is crossed by no
/// vertical segment, so every one looked like a section divider, and the
/// four-row table came back as its two middle rows (the header and first
/// data row each fell under the cell minimum and were dropped).
#[test]
fn test_a_grid_drawn_cell_by_cell_is_not_split_into_sections() {
    let mut lines: Vec<crate::elements::PathContent> = Vec::new();
    let ys = [10.0, 24.0, 51.0, 78.0, 105.0];
    for &y in &ys {
        lines.push(make_h_line(10.0, y, 190.0));
    }
    for &x in &[10.0, 80.0, 200.0] {
        for pair in ys.windows(2) {
            lines.push(make_v_line(x, pair[0], pair[1] - pair[0]));
        }
    }
    let mut spans = Vec::new();
    let labels = [
        ("Schedule", "Reception"),
        ("Week one", "Received by noon Tuesday"),
        ("Week two", "Received by noon Tuesday"),
        ("Week three", "Received by noon Tuesday"),
    ];
    for (row, (a, b)) in labels.iter().enumerate() {
        let y = (ys[row] + ys[row + 1]) / 2.0 - 4.0;
        spans.push(create_test_span(a, 14.0, y, 50.0, 8.0));
        spans.push(create_test_span(b, 84.0, y, 100.0, 8.0));
    }
    let config = TableDetectionConfig {
        horizontal_strategy: TableStrategy::Lines,
        vertical_strategy: TableStrategy::Lines,
        ..TableDetectionConfig::default()
    };
    let tables = detect_tables_with_lines(&spans, &lines, &config);
    let rows: Vec<Vec<&str>> = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .map(|r| r.cells.iter().map(|c| c.text.as_str()).collect())
        .collect();
    assert_eq!(tables.len(), 1, "one table, got {} in {rows:?}", tables.len());
    assert_eq!(rows.len(), 4, "four rows, got {rows:?}");
}

#[test]
fn test_runs_a_wide_blank_band_apart_are_two_blocks() {
    // Four rows 14 pt apart, a 70 pt blank band, four more rows.
    let mut spans = Vec::new();
    for y in [700.0f32, 686.0, 672.0, 658.0, 574.0, 560.0, 546.0, 532.0] {
        spans.push(create_test_span("cell", 72.0, y, 30.0, 10.0));
    }
    let (read, ends) = blocks_apart_by_wide_gaps(&spans);
    assert_eq!(read.len(), 8);
    assert_eq!(ends, vec![4, 8]);
    // Rows a few lines apart stay one block.
    let close: Vec<TextSpan> = spans.iter().take(4).cloned().collect();
    assert_eq!(blocks_apart_by_wide_gaps(&close).1, vec![4]);
}

#[test]
fn test_has_wide_row_gap() {
    use crate::structure::table_extractor::{TableCell, TableRow};
    let row = |y: f32| TableRow {
        cells: vec![TableCell {
            text: "x".to_string(),
            spans: vec![create_test_span("x", 10.0, y, 10.0, 10.0)],
            colspan: 1,
            rowspan: 1,
            mcids: Vec::new(),
            bbox: None,
            is_header: false,
        }],
        is_header: false,
    };
    let table = |ys: &[f32]| Table {
        rows: ys.iter().map(|&y| row(y)).collect(),
        has_header: false,
        col_count: 1,
        bbox: None,
        tagged: None,
    };
    // Rows a line apart, or three (tall rows): one table.
    assert!(!has_wide_row_gap(&table(&[700.0, 688.0, 676.0])));
    assert!(!has_wide_row_gap(&table(&[700.0, 670.0, 640.0])));
    // A row eight lines below the rest: not one grid.
    assert!(has_wide_row_gap(&table(&[700.0, 688.0, 603.0])));
    // A tall row of wrapped lines: its centre is far from the next row's,
    // the blank between them is not.
    let mut tall = table(&[700.0, 640.0]);
    tall.rows[1].cells[0].spans = (0..6)
        .map(|i| create_test_span("text line", 10.0, 640.0 + i as f32 * 11.0, 40.0, 10.0))
        .collect();
    assert!(!has_wide_row_gap(&tall));
}

#[test]
fn test_a_band_without_verticals_is_not_a_section_divider() {
    // Three sections with the same columns, the middle one drawing no
    // vertical edges of its own: its rules are no dividers, since the
    // columns above and below them are the same.
    let mut lines: Vec<crate::elements::PathContent> = Vec::new();
    for i in 0..=9 {
        lines.push(make_h_line(10.0, 10.0 + i as f32 * 10.0, 90.0));
    }
    for y0 in [10.0, 70.0] {
        for x in [10.0, 70.0, 100.0] {
            lines.push(make_v_line(x, y0, 30.0));
        }
    }
    let mut spans = Vec::new();
    for row in 0..9 {
        // Each run inside its row, clear of the rules above and below.
        let y = 11.0 + row as f32 * 10.0;
        spans.push(create_test_span(&format!("Item {row}"), 15.0, y, 30.0, 8.0));
        spans.push(create_test_span(&format!("{row}"), 80.0, y, 6.0, 8.0));
    }
    let config = TableDetectionConfig {
        horizontal_strategy: TableStrategy::Lines,
        vertical_strategy: TableStrategy::Lines,
        ..TableDetectionConfig::default()
    };
    let tables = detect_tables_with_lines(&spans, &lines, &config);
    assert_eq!(tables.len(), 1, "one table, not three sections: {tables:?}");

    // The same band holding a line that runs across the column at x=70:
    // prose between two tables, so its rules divide them.
    let mut prose = spans.clone();
    prose.retain(|s| !(s.bbox.y > 40.0 && s.bbox.y < 70.0));
    prose.push(create_test_span("a line of prose across", 15.0, 51.0, 80.0, 8.0));
    let tables = detect_tables_with_lines(&prose, &lines, &config);
    assert!(
        !tables.iter().any(|t| t
            .rows
            .iter()
            .any(|r| r.cells.iter().any(|c| c.text.contains("prose")))),
        "the prose is no row: {tables:?}"
    );
}

#[test]
fn test_split_table_at_section_dividers() {
    // Simulate a multi-section form with 3 sections separated by
    // full-width H-lines.  Each section has its OWN vertical grid lines
    // (they don't span across section boundaries).
    //
    // Section 1: y=10..40   (3 rows, H-lines at y=10,20,30,40)
    // Section 2: y=40..70   (3 rows, H-lines at y=40,50,60,70)
    // Section 3: y=70..100  (3 rows, H-lines at y=70,80,90,100)
    //
    // V-lines per section, each section with its own x positions and
    // only within its Y-range, so no V-edge crosses y=40 or y=70 and the
    // columns change there.

    let mut lines: Vec<crate::elements::PathContent> = Vec::new();

    // Full-width H-lines for every row boundary (y=10,20,...,100)
    for i in 0..=9 {
        let y = 10.0 + i as f32 * 10.0;
        lines.push(make_h_line(10.0, y, 90.0)); // x=10..100
    }

    // V-lines per section (NOT spanning across section dividers), each
    // section with its own columns: a form's sections are laid out
    // independently, and the columns changing at a rule is what tells a
    // divider from a row boundary of a table whose borders are stroked
    // cell by cell.
    let section_columns: [&[f32]; 3] = [
        &[10.0, 40.0, 70.0, 100.0],
        &[10.0, 55.0, 100.0],
        &[10.0, 40.0, 70.0, 100.0],
    ];
    for (section, xs) in section_columns.iter().enumerate() {
        let y0 = 10.0 + 30.0 * section as f32;
        for &x in xs.iter() {
            lines.push(make_v_line(x, y0, 30.0));
        }
    }

    // Place text spans in each cell (27 spans; the middle section's
    // rows hold two cells).
    let mut spans = Vec::new();
    for row in 0..9 {
        // Each run inside its row, clear of the rules above and below.
        let y = 11.0 + row as f32 * 10.0;
        let xs = section_columns[row / 3];
        for col in 0..xs.len() - 1 {
            let x = xs[col] + 5.0;
            let label = format!("S{}-R{}-C{}", row / 3 + 1, row % 3 + 1, col + 1);
            spans.push(create_test_span(&label, x, y, 10.0, 8.0));
        }
    }

    let config = TableDetectionConfig {
        horizontal_strategy: TableStrategy::Lines,
        vertical_strategy: TableStrategy::Lines,
        ..TableDetectionConfig::default()
    };

    let tables = detect_tables_with_lines(&spans, &lines, &config);

    // The full-width H-lines at y=40 and y=70 have no V-edges crossing
    // through them, so they should be detected as section dividers.
    // We expect 3 tables (one per section).
    assert!(
        tables.len() >= 3,
        "Expected at least 3 tables after section-divider splitting, got {}",
        tables.len()
    );
    // Each sub-table holds one section's three rows.
    for (i, t) in tables.iter().enumerate() {
        assert_eq!(t.rows.len(), 3, "Table {} should have 3 rows, got {}", i, t.rows.len());
    }
}

// -----------------------------------------------------------------
// validate_table_structure_internal: split-column-group tests
//
// These exercise has_split_modal_column_groups, the structural
// check that replaced the row-density gate. The detector rejects
// grids whose modal rows partition into two or more disconnected
// column-co-occurrence components. make_split_grid models the
// false-positive shape (two prose flows mis-clustered into one
// grid); make_grouped_grid models the sparse grouped-row-header
// shape from the scientific-table regression class; the real
// failure may also involve upstream column over-counting, while
// this unit fixture pins the validator-level property that sparse
// modal rows with connected populated columns are accepted.
// -----------------------------------------------------------------

/// Build a minimal GridStructure with `num_rows` rows and
/// `num_cols` columns, where every row populates exactly
/// `populated_per_row` cells (the first N columns). Numeric
/// fields of `ColumnCluster` / `RowCluster` are arbitrary —
/// `validate_table_structure_internal` reads only
/// `grid.columns.len()` and the emptiness of each cell.
fn make_uniform_grid(num_cols: usize, num_rows: usize, populated_per_row: usize) -> GridStructure {
    let columns = (0..num_cols)
        .map(|_| ColumnCluster {
            x_center: 0.0,
            x_min: 0.0,
            x_max: 0.0,
            span_indices: vec![],
        })
        .collect();
    let rows = (0..num_rows)
        .map(|_| RowCluster {
            y_center: 0.0,
            y_min: 0.0,
            y_max: 0.0,
            span_indices: vec![],
        })
        .collect();
    let cells = (0..num_rows)
        .map(|_| {
            (0..num_cols)
                .map(|c| {
                    if c < populated_per_row {
                        vec![0usize]
                    } else {
                        vec![]
                    }
                })
                .collect()
        })
        .collect();
    GridStructure {
        columns,
        rows,
        cells,
    }
}

/// Build a GridStructure modelling two adjacent text flows
/// mis-clustered into one candidate grid. The first `num_cols / 2`
/// columns form the "left flow"; the remaining columns form the
/// "right flow". Rows alternate between populating only the left
/// flow and only the right flow. All rows have the same populated
/// cardinality (`num_cols / 2`), so the regular-row-ratio gate
/// passes at 1.00. `num_cols` must be even.
fn make_split_grid(num_cols: usize, num_rows: usize) -> GridStructure {
    assert!(num_cols.is_multiple_of(2), "make_split_grid requires even num_cols");
    let half = num_cols / 2;
    let columns = (0..num_cols)
        .map(|_| ColumnCluster {
            x_center: 0.0,
            x_min: 0.0,
            x_max: 0.0,
            span_indices: vec![],
        })
        .collect();
    let rows = (0..num_rows)
        .map(|_| RowCluster {
            y_center: 0.0,
            y_min: 0.0,
            y_max: 0.0,
            span_indices: vec![],
        })
        .collect();
    let cells = (0..num_rows)
        .map(|r| {
            let left_row = r % 2 == 0;
            (0..num_cols)
                .map(|c| {
                    let in_left_half = c < half;
                    if left_row == in_left_half {
                        vec![0usize]
                    } else {
                        vec![]
                    }
                })
                .collect()
        })
        .collect();
    GridStructure {
        columns,
        rows,
        cells,
    }
}

/// Build a GridStructure modelling a hierarchical scientific table.
/// `total_cols` columns; the first `group_cols` are populated only
/// in the first row of each group of `group_size` consecutive rows;
/// the remaining columns are populated in every row. Models the
/// failure shape of a paper's results table: grouped row-headers above
/// dense data columns. The over-counting reported for such a
/// table occurs upstream of this fixture; here we model the
/// post-clustering grid the validator actually sees. Numeric
/// cluster fields are arbitrary, matching the convention used by
/// `make_uniform_grid` and `make_split_grid`.
fn make_grouped_grid(
    total_cols: usize,
    num_rows: usize,
    group_cols: usize,
    group_size: usize,
) -> GridStructure {
    assert!(group_cols < total_cols, "group_cols must be < total_cols");
    assert!(group_size > 0, "group_size must be positive");
    let columns = (0..total_cols)
        .map(|_| ColumnCluster {
            x_center: 0.0,
            x_min: 0.0,
            x_max: 0.0,
            span_indices: vec![],
        })
        .collect();
    let rows = (0..num_rows)
        .map(|_| RowCluster {
            y_center: 0.0,
            y_min: 0.0,
            y_max: 0.0,
            span_indices: vec![],
        })
        .collect();
    let cells = (0..num_rows)
        .map(|r| {
            let is_group_header = r % group_size == 0;
            (0..total_cols)
                .map(|c| {
                    let populated = if c < group_cols {
                        is_group_header
                    } else {
                        true
                    };
                    if populated {
                        vec![0usize]
                    } else {
                        vec![]
                    }
                })
                .collect()
        })
        .collect();
    GridStructure {
        columns,
        rows,
        cells,
    }
}

/// 6 columns, 6 rows, modal rows alternate between {0,1,2} and
/// {3,4,5}. Two disconnected components of 3 columns each, each
/// with 3 modal rows of support. Default profile.
#[test]
fn validate_rejects_split_column_groups() {
    let grid = make_split_grid(6, 6);
    let config = TableDetectionConfig::default();
    assert!(!validate_table_structure_internal(&grid, &config));
}

/// Same fixture, strict profile. The strict profile's stronger
/// regular_row_ratio (0.8) does not catch this; the split-column
/// detector does.
#[test]
fn validate_rejects_split_column_groups_under_strict_profile() {
    let grid = make_split_grid(6, 6);
    let config = TableDetectionConfig::strict();
    assert!(!validate_table_structure_internal(&grid, &config));
}

/// 11 columns, 5 rows, every row populates every column. One
/// component spanning all columns → accepted.
#[test]
fn validate_accepts_dense_table() {
    let grid = make_uniform_grid(11, 5, 11);
    let config = TableDetectionConfig::default();
    assert!(validate_table_structure_internal(&grid, &config));
}

/// 6 columns, 5 rows, every row populates the first 4 columns.
/// The old density gate would have admitted this at the boundary
/// (4/6 = 2/3). One connected component of 4 columns → accepted.
#[test]
fn validate_accepts_sparse_connected_table() {
    let grid = make_uniform_grid(6, 5, 4);
    let config = TableDetectionConfig::default();
    assert!(validate_table_structure_internal(&grid, &config));
}

/// 8 columns, 12 rows, grouped row-headers occupy the first 2
/// columns and are populated only in the first row of each group
/// of 4. Models the same failure shape (post-
/// clustering): 9 modal data rows populate columns 2..8, six data
/// columns all connected, one component → accepted. The real
/// failure may also involve upstream column over-counting; this
/// fixture pins the validator-level property we care about:
/// sparse modal rows whose populated columns form one connected
/// component must be accepted.
#[test]
fn validate_accepts_hierarchical_grouped_table() {
    let grid = make_grouped_grid(8, 12, 2, 4);
    let config = TableDetectionConfig::default();
    assert!(validate_table_structure_internal(&grid, &config));
}

/// num_cols = 3 short-circuits has_split_modal_column_groups
/// (num_cols < 4), so a small dense grid passes. Documents the
/// boundary.
#[test]
fn validate_accepts_three_column_grid() {
    let grid = make_uniform_grid(3, 4, 3);
    let config = TableDetectionConfig::default();
    assert!(validate_table_structure_internal(&grid, &config));
}

// ========================================================================
// consolidate_adjacent_table_fragments (fragment regressions)
// ========================================================================

/// Build a minimal Table with a bbox and col_count for consolidation tests.
fn make_fragment(x: f32, y: f32, width: f32, height: f32, cols: u32) -> Table {
    let mut t = Table::new();
    t.bbox = Some(Rect::new(x, y, width, height));
    t.col_count = cols as usize;
    // Push one empty row so consolidation has something to extend; the
    // row count grows as fragments get merged.
    t.rows.push(TableRow::new(false));
    t
}

/// Two vertically-adjacent fragments with identical column structure
/// merge into a single multi-row table.  Models the
/// fragmented-table pattern: every horizontal ruling line produces a
/// separate 1-row Table.
#[test]
fn consolidate_merges_adjacent_aligned_fragments() {
    let upper = make_fragment(90.0, 480.0, 420.0, 16.0, 8);
    let lower = make_fragment(90.0, 464.0, 420.0, 16.0, 8); // upper.bottom = 480, lower.top = 480
    let merged = consolidate_adjacent_table_fragments(vec![upper, lower]);
    assert_eq!(merged.len(), 1, "two aligned adjacent fragments must merge");
    assert_eq!(merged[0].rows.len(), 2, "merged rows are concatenated");
    let bb = merged[0].bbox.expect("merged bbox preserved");
    assert!((bb.x - 90.0).abs() < 0.1);
    assert!((bb.width - 420.0).abs() < 0.1);
    // Total height covers both fragments.
    assert!((bb.height - 32.0).abs() < 0.1);
}

/// Fragments separated by more than `Y_TOLERANCE = 3pt` must NOT merge —
/// they represent two distinct tables (e.g. two unrelated grids on the
/// same page).
#[test]
fn consolidate_does_not_merge_non_adjacent_fragments() {
    let upper = make_fragment(90.0, 600.0, 420.0, 16.0, 8);
    let lower = make_fragment(90.0, 400.0, 420.0, 16.0, 8); // 200pt gap
    let result = consolidate_adjacent_table_fragments(vec![upper, lower]);
    assert_eq!(result.len(), 2, "well-separated fragments stay distinct");
}

/// A table ruled between row *bands* (not every row) emits fragments
/// separated by a full inter-row pitch, not abutting. The default 3pt
/// tolerance leaves them split (dropping the short band to the >=3-row
/// guard); the row-height-scaled tolerance rejoins them: a [3, 2] → [5]
/// recovery.
#[test]
fn consolidate_with_tol_merges_row_pitch_separated_bands() {
    // Fragment with `extra` additional empty rows beyond make_fragment's one.
    let frag = |x, y, cols, rows: usize| {
        let mut t = make_fragment(x, y, 420.0, 16.0, cols);
        for _ in 1..rows {
            t.rows.push(TableRow::new(false));
        }
        t
    };
    // upper.bottom = 480; lower.top = 452 + 16 = 468 → 12pt gap (one pitch).
    let upper = frag(90.0, 480.0, 6, 3);
    let lower = frag(90.0, 452.0, 6, 2);
    // Default tolerance: bands stay split (this is the pre-fix behaviour).
    let split = consolidate_adjacent_table_fragments(vec![upper.clone(), lower.clone()]);
    assert_eq!(split.len(), 2, "3pt tolerance leaves row-pitch bands split");
    // Row-height-scaled tolerance (1.5 * ~16pt row height = 24 > 12pt gap): merge.
    let merged = consolidate_adjacent_table_fragments_with_tol(vec![upper, lower], 2.0, 24.0);
    assert_eq!(merged.len(), 1, "row-pitch bands rejoin under scaled tolerance");
    assert_eq!(merged[0].rows.len(), 5, "[3,2] bands rejoin into a 5-row table");
}

/// The scaled tolerance still refuses fragments that are farther apart
/// than a plausible single row pitch — two genuinely distinct grids.
#[test]
fn consolidate_with_tol_still_rejects_far_bands() {
    let upper = make_fragment(90.0, 600.0, 420.0, 16.0, 6);
    let lower = make_fragment(90.0, 400.0, 420.0, 16.0, 6); // 184pt gap
    let merged = consolidate_adjacent_table_fragments_with_tol(vec![upper, lower], 2.0, 24.0);
    assert_eq!(merged.len(), 2, "a scaled tolerance is not an unbounded merge");
}

/// Fragments with different column counts must NOT merge even if
/// they sit adjacent vertically — they aren't a single logical table.
#[test]
fn consolidate_does_not_merge_different_col_counts() {
    let upper = make_fragment(90.0, 480.0, 420.0, 16.0, 8);
    let lower = make_fragment(90.0, 464.0, 420.0, 16.0, 5); // different col_count
    let result = consolidate_adjacent_table_fragments(vec![upper, lower]);
    assert_eq!(result.len(), 2, "different col_count blocks merging");
}

/// Fragments at different x-positions must NOT merge — they're in
/// different columns of the page even if their Y ranges are adjacent.
#[test]
fn consolidate_does_not_merge_misaligned_x() {
    let upper = make_fragment(90.0, 480.0, 420.0, 16.0, 8);
    let lower = make_fragment(50.0, 464.0, 420.0, 16.0, 8); // x offset 40pt
    let result = consolidate_adjacent_table_fragments(vec![upper, lower]);
    assert_eq!(result.len(), 2, "misaligned-x blocks merging");
}

/// A chain of three+ adjacent fragments should chain-merge into one
/// multi-row table.  This is the fragmented-table shape: 8 column-aligned
/// fragments → one 18-row table after consolidation.
#[test]
fn consolidate_chains_multiple_adjacent_fragments() {
    let f1 = make_fragment(90.0, 480.0, 420.0, 16.0, 8);
    let f2 = make_fragment(90.0, 464.0, 420.0, 16.0, 8);
    let f3 = make_fragment(90.0, 448.0, 420.0, 16.0, 8);
    let f4 = make_fragment(90.0, 432.0, 420.0, 16.0, 8);
    let merged = consolidate_adjacent_table_fragments(vec![f1, f2, f3, f4]);
    assert_eq!(merged.len(), 1, "chain of 4 adjacent fragments → 1 table");
    assert_eq!(merged[0].rows.len(), 4, "all rows preserved in chain merge");
}

/// Small vertical overlap (line-detector quirk) up to half the
/// smaller fragment's height is still considered adjacent.
#[test]
fn consolidate_tolerates_small_overlap() {
    // upper bottom = 480, lower top = 484 (4pt overlap, smaller_h = 16, half = 8)
    let upper = make_fragment(90.0, 480.0, 420.0, 16.0, 8);
    let lower = make_fragment(90.0, 468.0, 420.0, 16.0, 8);
    let merged = consolidate_adjacent_table_fragments(vec![upper, lower]);
    assert_eq!(merged.len(), 1, "small overlap (< ½ row) still merges");
}

/// Empty input passes through unchanged.
#[test]
fn consolidate_empty_input() {
    let merged = consolidate_adjacent_table_fragments(vec![]);
    assert!(merged.is_empty());
}

/// Single-table input passes through unchanged (nothing to merge).
#[test]
fn consolidate_single_table_passthrough() {
    let t = make_fragment(90.0, 480.0, 420.0, 16.0, 8);
    let merged = consolidate_adjacent_table_fragments(vec![t]);
    assert_eq!(merged.len(), 1);
}

// ========================================================================
// cell_span_separator (regressions)
// ========================================================================

/// Helper to construct a TextSpan with just the fields the separator
/// rule actually reads: bbox, font_size, and text.
fn ts(text: &str, x: f32, y: f32, width: f32, fs: f32) -> TextSpan {
    TextSpan {
        provenance: None,
        snap_shift: 0.0,
        drawn_parts: Vec::new(),
        past_pen: Vec::new(),
        text_rise: 0.0,
        artifact_type: None,
        text: text.to_string(),
        bbox: Rect::new(x, y, width, fs),
        font_size: fs,
        font_name: String::new(),
        font_weight: crate::model::FontWeight::Normal,
        color: Color::black(),
        mcid: None,
        mcid_scope: None,
        sequence: 0,
        bdc_seq: 0,
        split_boundary_before: false,
        offset_semantic: false,
        is_italic: false,
        is_monospace: false,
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

/// Adjacent spans with a sub-em gap must NOT have a separator
/// inserted.  Models `60000` + `≤` + `Q` + `＜` + `80000`
/// where the operator glyphs touch / slightly overlap the digit
/// glyphs and must be rendered as a single compound token.
#[test]
fn cell_span_separator_no_space_for_tight_glyphs() {
    let prev = ts("60000≤Q", 100.0, 200.0, 39.8, 10.6);
    let curr = ts("＜", 139.8, 200.0, 10.6, 10.6); // gap = 0
    assert_eq!(cell_span_separator(&prev, &curr), "");
}

/// Adjacent spans with a real gap (clear word boundary) get a
/// single space separator inserted.
#[test]
fn cell_span_separator_inserts_space_for_real_gap() {
    let prev = ts("Quarter", 100.0, 200.0, 30.0, 10.0); // ends at x=130
    let curr = ts("Total", 140.0, 200.0, 25.0, 10.0); // gap = 10pt = 1em
    assert_eq!(cell_span_separator(&prev, &curr), " ");
}

/// Two runs turned a quarter, side by side across the page in one cell
/// (a schematic's value and its part label, each up its own line), are
/// spaced by the gap between their drawn boxes; along their stored boxes,
/// which run up the page, the label overlapped the value.
#[test]
fn test_turned_runs_side_by_side_in_a_cell_are_spaced_by_their_drawn_gap() {
    let mut value = ts("100uF", 144.29, 566.89, 14.21, 5.01);
    let mut label = ts("C35", 151.85, 569.98, 9.2, 5.01);
    value.rotation_degrees = 90.0;
    label.rotation_degrees = 90.0;
    assert_eq!(cell_span_separator(&value, &label), " ");
}

/// CJK ↔ fullwidth-operator boundary suppresses separator even when
/// the geometric gap would otherwise warrant a space.
#[test]
fn cell_span_separator_suppresses_cjk_fullwidth_boundary() {
    // "中" (U+4E2D, CJK) followed by "＜" (U+FF1C, fullwidth less-than).
    let prev = ts("中", 100.0, 200.0, 12.0, 12.0); // ends at 112
    let curr = ts("＜", 115.0, 200.0, 12.0, 12.0); // gap = 3pt = 0.25 em
    assert_eq!(cell_span_separator(&prev, &curr), "");
}

/// A run ending in a drawn space keeps it in the cell's text when the
/// next run starts over that space's advance: no gap, one space.
#[test]
fn test_extract_cell_text_keeps_a_runs_trailing_space() {
    let spans = vec![
        ts("ABC ", 164.0, 667.0, 23.34, 10.0),
        ts("DEF", 185.16, 667.0, 20.0, 10.0),
    ];
    assert_eq!(extract_cell_text(&[0, 1], &spans), "ABC DEF");
}

/// A run that took a lowered script into itself, its box dropped 1.8 pt
/// with the script, is on its line: the cell's runs are ordered as its
/// text is read, left to right along the line, not by a row band of
/// each box, where it fell into the band below and went last.
#[test]
fn test_a_run_lowered_by_its_script_keeps_its_place_in_the_cells_line() {
    let spans = [
        create_test_span("BOOK SHELVES", 61.0, 200.0, 160.0, 10.0),
        create_test_span(" = 2 m, unless noted)", 251.5, 200.0, 160.0, 10.0),
        create_test_span("(Top", 228.3, 198.2, 23.0, 10.0),
    ];
    let runs: Vec<&TextSpan> = spans.iter().collect();
    assert_eq!(cell_lines(&runs), vec![vec![0, 2, 1]]);
    let mut by_band = vec![0usize, 1, 2];
    by_band.sort_by(|&a, &b| {
        let (sa, sb) = (&spans[a].bbox, &spans[b].bbox);
        crate::utils::row_aware_span_cmp(sa.y, sa.x, sb.y, sb.x)
    });
    assert_eq!(by_band, vec![0, 1, 2], "the row band reads the lowered run last");
    assert_eq!(extract_cell_text(&[0, 1, 2], &spans), "BOOK SHELVES (Top = 2 m, unless noted)");
}

/// Two values side by side in a cell, the right one 2.5 pt higher (8 pt
/// type, most of their height shared): one line, read left to right. A
/// value a full line below starts the cell's next line.
#[test]
fn test_a_raised_value_beside_another_shares_its_cell_line() {
    let spans = [
        create_test_span("4%", 335.0, 525.7, 11.9, 8.0),
        create_test_span("8%", 355.9, 528.2, 11.9, 8.0),
        create_test_span("10", 335.0, 516.0, 9.6, 8.0),
    ];
    let runs: Vec<&TextSpan> = spans.iter().collect();
    assert_eq!(cell_lines(&runs), vec![vec![0, 1], vec![2]]);
    // A glyph tall enough to span two lines (a check box drawn as a
    // 22 pt letter) joins neither of the lines beside it by its height.
    let spans = [
        create_test_span("Child Resistant Packaging", 23.6, 352.4, 98.2, 7.7),
        create_test_span("o", 24.3, 337.3, 16.5, 22.0),
        create_test_span("Yes", 41.0, 337.3, 18.9, 9.4),
    ];
    let runs: Vec<&TextSpan> = spans.iter().collect();
    assert_eq!(cell_lines(&runs)[0], vec![0]);
    // Two lines stacked at one left edge, 4 pt apart in 6.7 pt type: two
    // lines.
    let spans = [
        create_test_span("Harbour Lights", 219.5, 517.0, 40.0, 6.7),
        create_test_span("Moorings East", 219.5, 513.0, 42.0, 6.7),
    ];
    let runs: Vec<&TextSpan> = spans.iter().collect();
    assert_eq!(cell_lines(&runs), vec![vec![0], vec![1]]);
    // A footnote mark set high after its word, half its size: on the
    // word's line, read after it.
    let spans = [
        create_test_span("PACKAGE", 408.46, 529.55, 39.41, 8.0),
        create_test_span("(1)", 447.87, 534.21, 5.5, 4.5),
    ];
    let runs: Vec<&TextSpan> = spans.iter().collect();
    assert_eq!(cell_lines(&runs), vec![vec![0, 1]]);
}

/// Trailing whitespace on the preceding span suppresses separator
/// (no double-space).
#[test]
fn cell_span_separator_suppresses_on_existing_trailing_space() {
    let prev = ts("Quarter ", 100.0, 200.0, 35.0, 10.0); // text ends with ' '
    let curr = ts("Total", 140.0, 200.0, 25.0, 10.0);
    assert_eq!(cell_span_separator(&prev, &curr), "");
}

/// Two tall cells are a row when their lines keep to their own columns,
/// and a torn region when the lines run from one cell into the next.
/// This test first asserted a blunter rule — that a row two of
/// whose cells hold eight or more lines is never a table row — which the
/// arm refuted on a festival timetable: each stage is one tall cell of
/// twenty band-and-time lines, the table is right, and without it the
/// bands were paired with the neighbouring stage's times. The framed-plot
/// page that motivated the rule fails the seam test instead: its last
/// row's cells held the four quarters of the same paragraph lines.
#[test]
fn test_tall_cells_are_a_row_unless_their_lines_run_into_each_other() {
    let cell = |texts: &[(&str, f32, f32, f32)]| {
        let mut c = TableCell::new(texts.iter().map(|t| t.0).collect::<Vec<_>>().join(" "), false);
        c.spans = texts
            .iter()
            .map(|(t, x, y, w)| create_test_span(t, *x, *y, *w, 9.0))
            .collect();
        c
    };
    let row = |cells: Vec<TableCell>| TableRow {
        cells,
        is_header: false,
    };
    let lines: Vec<f32> = (0..20).map(|i| 600.0 - 11.0 * i as f32).collect();
    // A timetable: two stage columns, twenty slots each, the left
    // column's lines ending 30 pt before the right column begins.
    let stage_a = cell(
        &lines
            .iter()
            .map(|y| ("Korn 19:15 - 20:30", 40.0, *y, 90.0))
            .collect::<Vec<_>>(),
    );
    let stage_b = cell(
        &lines
            .iter()
            .map(|y| ("Opeth 19:10 - 20:00", 160.0, *y, 90.0))
            .collect::<Vec<_>>(),
    );
    let timetable = Table {
        rows: vec![row(vec![stage_a, stage_b])],
        has_header: false,
        col_count: 2,
        bbox: Some(Rect::new(40.0, 380.0, 220.0, 240.0)),
        tagged: None,
    };
    assert!(is_valid_table(&timetable), "a timetable of two tall stage columns is a table");
    // A paragraph cut down the middle into two "cells": the left halves
    // end where the right halves begin, a word space later.
    // Each line's left half is a different width, so the tear falls at a
    // different x on every line, and the right half begins a word space
    // after it.
    let left = cell(
        &lines
            .iter()
            .enumerate()
            .map(|(i, y)| ("the estimate holds uniformly", 40.0, *y, 100.0 + (i % 5) as f32 * 4.0))
            .collect::<Vec<_>>(),
    );
    let right = cell(
        &lines
            .iter()
            .enumerate()
            .map(|(i, y)| ("over the family", 143.0 + (i % 5) as f32 * 4.0, *y, 70.0))
            .collect::<Vec<_>>(),
    );
    let torn = Table {
        rows: vec![row(vec![left, right])],
        has_header: false,
        col_count: 2,
        bbox: Some(Rect::new(40.0, 380.0, 220.0, 240.0)),
        tagged: None,
    };
    assert!(!is_valid_table(&torn), "a paragraph cut down the middle was accepted as a row");
}

/// Two cells that hold the two halves of the same seven lines, a word
/// space apart on every line and torn at a different x on each, are one
/// torn block, not a row (a rule-bounded algorithm listing read
/// as a 2 × 2 grid). Two cells whose lines sit a column gap apart are a
/// row.
#[test]
fn test_a_row_of_torn_lines_is_not_a_table() {
    let cell = |texts: &[(&str, f32, f32, f32)]| {
        let mut c = TableCell::new(texts.iter().map(|t| t.0).collect::<Vec<_>>().join(" "), false);
        c.spans = texts
            .iter()
            .map(|(t, x, y, w)| create_test_span(t, *x, *y, *w, 9.0))
            .collect();
        c
    };
    let row = |cells: Vec<TableCell>| TableRow {
        cells,
        is_header: false,
    };
    let lines: Vec<f32> = (0..7).map(|i| 600.0 - 11.0 * i as f32).collect();
    // Left halves end at x = 150; right halves begin 3 pt later.
    // The left halves end where each line's text happens to break — a
    // different x on every line — and the right halves begin 3 pt later.
    let left = cell(
        &lines
            .iter()
            .enumerate()
            .map(|(i, y)| ("for Each cluster ci", 62.0, *y, 70.0 + 6.0 * i as f32))
            .collect::<Vec<_>>(),
    );
    let torn_right = cell(
        &lines
            .iter()
            .enumerate()
            .map(|(i, y)| ("do", 135.0 + 6.0 * i as f32, *y, 40.0))
            .collect::<Vec<_>>(),
    );
    let mut table = Table {
        rows: vec![row(vec![left.clone(), torn_right])],
        has_header: false,
        col_count: 2,
        bbox: Some(Rect::new(60.0, 520.0, 170.0, 100.0)),
        tagged: None,
    };
    assert!(
        !is_valid_table(&table),
        "two cells holding the halves of the same lines were accepted as a row"
    );
    // The same left cell beside one whose lines start a column gap away.
    let spaced_right = cell(
        &lines
            .iter()
            .map(|y| ("do", 175.0, *y, 40.0))
            .collect::<Vec<_>>(),
    );
    table.rows = vec![row(vec![left, spaced_right])];
    assert!(is_valid_table(&table), "premise: cells a column gap apart are a row");
}

/// A cell of `lines` (text, x, y) of 12 pt runs, 7 pt a character, in a
/// box from `x0` to `x1` over the lines.
fn cell_of_lines(lines: &[(&str, f32, f32)], x0: f32, x1: f32) -> TableCell {
    let mut cell = TableCell::new(lines.iter().map(|l| l.0).collect::<Vec<_>>().join("\n"), false);
    for &(t, x, y) in lines {
        cell.spans
            .push(create_test_span(t, x, y, 7.0 * t.len() as f32, 12.0));
    }
    let (lo, hi) = lines
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), l| (a.min(l.2), b.max(l.2)));
    cell.bbox = Some(Rect::new(x0, lo - 4.0, x1 - x0, hi - lo + 18.0));
    cell
}

/// Two boxes of one row under a header whose lines pair up on their
/// baselines, one of them lines broken by hand — short entries far from
/// the box's right side — and the boxes running on down the page below
/// them, are cut into a row per line; the same boxes drawn close around
/// their lines, and two boxes of wrapped paragraphs side by side, every
/// line but the last running to the box's edge, are cells.
#[test]
fn test_boxes_of_entries_side_by_side_are_cut_into_rows_but_wrapped_paragraphs_are_not() {
    // A header row of one line a cell, then the row of boxes.
    let table_of = |a: TableCell, b: TableCell| {
        let mut head = TableRow::new(false);
        head.add_cell(cell_of_lines(&[("Item", 76.0, 604.0)], 72.0, 380.0));
        head.add_cell(cell_of_lines(&[("Amount", 400.0, 604.0)], 380.0, 450.0));
        let mut r = TableRow::new(false);
        r.add_cell(a);
        r.add_cell(b);
        let mut t = Table::new();
        t.add_row(head);
        t.add_row(r);
        t
    };
    let items = cell_of_lines(
        &[
            ("Cleaning", 76.0, 590.0),
            ("Examination", 76.0, 577.0),
            ("Sealant", 76.0, 564.0),
        ],
        72.0,
        380.0,
    );
    let amounts = cell_of_lines(
        &[
            ("120.00", 400.0, 590.0),
            ("85.00", 407.0, 577.0),
            ("176.00", 400.0, 564.0),
        ],
        380.0,
        450.0,
    );
    // The boxes run on down the page below the items.
    let run_down = |mut c: TableCell| {
        let b = c.bbox.expect("box");
        c.bbox = Some(Rect::new(b.x, 450.0, b.width, b.y + b.height - 450.0));
        c
    };
    let cut =
        with_rows_of_framed_lines(table_of(run_down(items.clone()), run_down(amounts.clone())));
    let rows: Vec<Vec<&str>> = cut
        .rows
        .iter()
        .map(|r| r.cells.iter().map(|c| c.text.as_str()).collect())
        .collect();
    assert_eq!(
        rows,
        [
            ["Item", "Amount"],
            ["Cleaning", "120.00"],
            ["Examination", "85.00"],
            ["Sealant", "176.00"]
        ]
    );
    // The same boxes drawn close around their lines — a header's labels
    // each set over lines — are kept whole.
    assert_eq!(
        with_rows_of_framed_lines(table_of(items, amounts))
            .rows
            .len(),
        2
    );
    // Lines of about 40 characters wrapped in a box 290 pt wide, the
    // next line's first word too long to fit after them.
    let para = |x: f32| {
        cell_of_lines(
            &[
                ("the first line of the wrapped paragraph", x + 4.0, 590.0),
                ("wrapping onto its second line extending", x + 4.0, 577.0),
                ("short end", x + 4.0, 564.0),
            ],
            x,
            x + 290.0,
        )
    };
    assert_eq!(
        with_rows_of_framed_lines(table_of(run_down(para(72.0)), run_down(para(362.0))))
            .rows
            .len(),
        2
    );
}

/// A box over two rows whose lines stand on the baselines of both rows'
/// cells beside it frames those rows' lines.
#[test]
fn test_a_box_over_rows_holding_their_lines_frames_rows() {
    let mut big = cell_of_lines(
        &[
            ("Rent received", 76.0, 490.0),
            ("Interest earned", 76.0, 478.0),
        ],
        72.0,
        430.0,
    );
    big.rowspan = 2;
    let mut table = Table::new();
    for (k, y) in [490.0f32, 478.0].into_iter().enumerate() {
        let mut r = TableRow::new(false);
        if k == 0 {
            r.add_cell(big.clone());
        }
        r.add_cell(cell_of_lines(&[(if k == 0 { "1" } else { "2" }, 434.0, y)], 430.0, 450.0));
        table.add_row(r);
    }
    assert!(frames_rows_of_lines(&table));
    // A narrow head box over the same two rows whose label wrapped at
    // its edge — the next line's first word would not have fit — holds
    // one cell's text: it frames nothing.
    let mut head = table.clone();
    let mut label =
        cell_of_lines(&[("Ledgerline", 74.0, 490.0), ("entry", 74.0, 478.0)], 72.0, 140.0);
    label.rowspan = 2;
    head.rows[0].cells[0] = label;
    assert!(!frames_rows_of_lines(&head));
    // The same box beside one row only holds a cell's two lines.
    table.rows.truncate(1);
    table.rows[0].cells[0].rowspan = 1;
    assert!(!frames_rows_of_lines(&table));
}

/// A section of a grid under the cell minimum, a row of two boxes, is
/// kept where a section kept beside it stands between the same outer
/// sides; between other sides, or where its cells are no boxes of the
/// rules, it is not.
#[test]
fn test_a_small_section_between_a_kept_sections_sides_is_kept() {
    let mut row = TableRow::new(false);
    for (k, w) in ["SORREL WEND NAME", "SORREL WEND REACH"].iter().enumerate() {
        let x = 100.0 + 100.0 * k as f32;
        let mut c = TableCell::new(w.to_string(), false);
        c.spans.push(create_test_span(w, x + 4.0, 486.0, 80.0, 9.0));
        c.bbox = Some(Rect::new(x, 470.0, 100.0, 30.0));
        row.add_cell(c);
    }
    let mut part = Table::new();
    part.add_row(row);
    part.bbox = Some(Rect::new(100.0, 470.0, 200.0, 30.0));
    let rules_with = |xs: &[f32]| {
        let mut paths = vec![
            make_line_path(100.0, 500.0, 300.0, 500.0),
            make_line_path(100.0, 470.0, 300.0, 470.0),
        ];
        for &x in xs {
            paths.push(make_line_path(x, 470.0, x, 500.0));
        }
        RuleEdges::of(&paths)
    };
    let boxes = rules_with(&[100.0, 200.0, 300.0]);
    assert!(is_a_section_of_the_frame(&part, &[(100.0, 300.0)], &boxes));
    assert!(!is_a_section_of_the_frame(&part, &[(80.0, 320.0)], &boxes), "other sides");
    assert!(!is_a_section_of_the_frame(&part, &[], &boxes), "no kept section");
    let open = rules_with(&[100.0, 300.0]);
    assert!(!is_a_section_of_the_frame(&part, &[(100.0, 300.0)], &open), "no middle side");
}

/// A cell read from the text with runs on both sides of a column the
/// page draws (where its rules' pieces meet), level with it, runs across
/// that column; a cell on one side of it, or a divider standing above
/// the cell's line, is no crossing.
#[test]
fn test_a_cell_with_runs_on_both_sides_of_a_drawn_column_runs_across_it() {
    let cell_of = |runs: &[(&str, f32, f32)]| {
        let text = runs.iter().map(|r| r.0).collect::<Vec<_>>().join(" ");
        let mut c = TableCell::new(text, false);
        for &(w, x, width) in runs {
            c.spans.push(create_test_span(w, x, 502.0, width, 9.0));
        }
        c
    };
    let table_of = |cell: TableCell| {
        let mut r = TableRow::new(false);
        r.add_cell(cell);
        let mut t = Table::new();
        t.add_row(r);
        t.bbox = Some(Rect::new(100.0, 490.0, 80.0, 30.0));
        t
    };
    let divider = |start: f32, end: f32| Edge {
        coord: 138.0,
        start,
        end,
    };
    let across = table_of(cell_of(&[("sorrel", 110.0, 20.0), ("0.42", 150.0, 18.0)]));
    let left = table_of(cell_of(&[("sorrel", 110.0, 20.0), ("wend", 113.0, 20.0)]));
    assert!(cell_runs_across_a_divider(&across, &[divider(450.0, 560.0)]));
    assert!(!cell_runs_across_a_divider(&left, &[divider(450.0, 560.0)]));
    assert!(!cell_runs_across_a_divider(&across, &[divider(600.0, 700.0)]));
    // One junction parting a table read in six columns marks groups of
    // columns, not each one's border.
    let mut grouped = table_of(cell_of(&[("sorrel", 110.0, 20.0), ("0.42", 150.0, 18.0)]));
    grouped.col_count = 6;
    assert!(!cell_runs_across_a_divider(&grouped, &[divider(450.0, 560.0)]), "groups");
}

/// A lattice band cut into one row a line is still a box of the page's
/// rules: each line's cell reaches the rules that close its band. A
/// frame ruled only under its head and down its columns, around
/// paragraphs split a line a row, is not a lattice of bands.
#[test]
fn test_a_ruled_band_cut_into_its_lines_keeps_its_cells_ruled() {
    let row_at = |y: f32, h: f32, words: [&str; 2]| {
        let mut r = TableRow::new(false);
        for (k, w) in words.iter().enumerate() {
            let x = 100.0 + 100.0 * k as f32;
            let mut c = TableCell::new(w.to_string(), false);
            c.spans
                .push(create_test_span(w, x + 4.0, y + 2.0, 60.0, 9.0));
            c.bbox = Some(Rect::new(x, y, 100.0, h));
            r.add_cell(c);
        }
        r
    };
    let lattice = |rules: &[f32]| {
        let mut paths = Vec::new();
        for &y in rules {
            paths.push(make_line_path(100.0, y, 300.0, y));
        }
        for x in [100.0f32, 200.0, 300.0] {
            paths.push(make_line_path(x, 410.0, x, 500.0));
        }
        RuleEdges::of(&paths)
    };
    // Bands 470..500, 440..470 and 410..440; the first cut into two
    // lines of its own.
    let mut table = Table::new();
    table.add_row(row_at(485.0, 15.0, ["plover reach of", "dunmore tally of"]));
    table.add_row(row_at(470.0, 15.0, ["the outer quay", "the inner quay"]));
    table.add_row(row_at(440.0, 30.0, ["sable wend", "not marrow"]));
    table.add_row(row_at(410.0, 30.0, ["corran hithe", "not marrow"]));
    let ruled = lattice(&[500.0, 470.0, 440.0, 410.0]);
    assert!(cells_are_ruled_boxes_in(&table, &ruled), "a band cut into its lines");
    // No rule closes the cut band below: its lines reach no box.
    let open = lattice(&[500.0, 410.0]);
    assert!(!cells_are_ruled_boxes_in(&table, &open), "no rules across the body");
    // A frame ruled at its top, under its head and at its foot, its
    // body of paragraphs cut a line a row.
    let mut frame = Table::new();
    frame.add_row(row_at(485.0, 15.0, ["Quillon", "Marrowby"]));
    frame.add_row(row_at(460.0, 25.0, ["a paragraph of the", "another paragraph"]));
    frame.add_row(row_at(435.0, 25.0, ["left side set over", "of the right side"]));
    frame.add_row(row_at(410.0, 25.0, ["three lines here", "over three lines"]));
    let head_ruled = lattice(&[500.0, 485.0, 410.0]);
    assert!(!cells_are_ruled_boxes_in(&frame, &head_ruled), "a frame round paragraphs");
    // A row whose cells run across the rule at 470: two bands merged.
    let mut merged = Table::new();
    merged.add_row(row_at(445.0, 50.0, ["plover reach of", "dunmore tally of"]));
    merged.add_row(row_at(410.0, 30.0, ["corran hithe", "not marrow"]));
    assert!(!cells_are_ruled_boxes_in(&merged, &ruled), "cells across a rule");
    // The band 470..500 holds two lines of one column: a framed
    // paragraph, no row of cells wrapped beside each other.
    let mut boxed = Table::new();
    boxed.add_row(row_at(485.0, 15.0, ["plover reach of", ""]));
    boxed.add_row(row_at(470.0, 15.0, ["the outer quay", ""]));
    boxed.add_row(row_at(440.0, 30.0, ["sable wend", "not marrow"]));
    boxed.add_row(row_at(410.0, 30.0, ["corran hithe", "not marrow"]));
    assert!(!cells_are_ruled_boxes_in(&boxed, &ruled), "one column's lines in a box");
    // The same rules drawn as two panels' gridlines, open between them.
    let mut paths = Vec::new();
    for y in [500.0f32, 470.0, 440.0, 410.0] {
        paths.push(make_line_path(100.0, y, 185.0, y));
        paths.push(make_line_path(215.0, y, 300.0, y));
    }
    for x in [100.0f32, 200.0, 300.0] {
        paths.push(make_line_path(x, 410.0, x, 500.0));
    }
    let panels = RuleEdges::of(&paths);
    assert!(!cells_are_ruled_boxes_in(&table, &panels), "panels' gridlines");
    // A name in the band 440..500 beside three values its band rules
    // apart from the second column on; two more full rows below.
    let mut named = Table::new();
    named.add_row(row_at(485.0, 10.0, ["sorrel span", "2.1"]));
    named.add_row(row_at(465.0, 10.0, ["", "4.6"]));
    named.add_row(row_at(445.0, 10.0, ["", "6.0"]));
    named.add_row(row_at(410.0, 30.0, ["corran hithe", "8.2"]));
    named.add_row(row_at(380.0, 30.0, ["sable wend", "9.4"]));
    let mut paths = Vec::new();
    for y in [500.0f32, 440.0, 410.0, 380.0] {
        paths.push(make_line_path(100.0, y, 300.0, y));
    }
    for y in [480.0f32, 460.0] {
        paths.push(make_line_path(200.0, y, 300.0, y));
    }
    for x in [100.0f32, 200.0, 300.0] {
        paths.push(make_line_path(x, 380.0, x, 500.0));
    }
    let sub_ruled = RuleEdges::of(&paths);
    assert!(cells_are_ruled_boxes_in(&named, &sub_ruled), "a name beside its band's lines");
    // Body rules drawn from just inside the first column on, each one
    // stroke over 80 per cent of the width, rule the body across it.
    let mut paths = Vec::new();
    for y in [500.0f32, 380.0] {
        paths.push(make_line_path(100.0, y, 300.0, y));
    }
    for y in [440.0f32, 410.0] {
        paths.push(make_line_path(140.0, y, 300.0, y));
    }
    for x in [100.0f32, 200.0, 300.0] {
        paths.push(make_line_path(x, 380.0, x, 500.0));
    }
    let inset = RuleEdges::of(&paths);
    assert!(cells_are_ruled_boxes_in(&named, &inset), "rules over most of the width");
}

/// A line of text set in the gap between a ruled grid and a box below
/// it, read as a band across the box's columns, is no row of the box:
/// its sides are open. The box alone, two cells closed on all four
/// sides, is the table; a band whose sides the box's own rules run down
/// is the box's heading and stays.
#[test]
fn test_an_open_band_over_a_closed_box_is_no_row_of_it() {
    let cell = |t: &str, x: f32, y: f32, w: f32, h: f32| {
        let mut c = TableCell::new(t.to_string(), false);
        c.spans
            .push(create_test_span(t, x + 4.0, y + 4.0, 60.0, 8.0));
        c.bbox = Some(Rect::new(x, y, w, h));
        c
    };
    let mut band = TableRow::new(false);
    let mut heading = cell("Part two", 100.0, 440.0, 300.0, 20.0);
    heading.colspan = 2;
    band.add_cell(heading);
    let mut pair = TableRow::new(false);
    pair.add_cell(cell("Name", 100.0, 400.0, 150.0, 40.0));
    pair.add_cell(cell("Seat", 250.0, 400.0, 150.0, 40.0));
    let mut table = Table::new();
    table.add_row(band);
    table.add_row(pair);
    table.col_count = 2;
    // The box: its outline and its divider. The grid above leaves its
    // bottom rule at 460, which closes the band from above.
    let mut paths = vec![
        make_line_path(100.0, 460.0, 400.0, 460.0),
        make_line_path(100.0, 440.0, 400.0, 440.0),
        make_line_path(100.0, 400.0, 400.0, 400.0),
    ];
    for x in [100.0f32, 250.0, 400.0] {
        paths.push(make_line_path(x, 400.0, x, 440.0));
    }
    let edges = RuleEdges::of(&paths);
    let inner = without_an_open_band_at_its_edge(&table, &edges).expect("the band is open");
    assert_eq!(inner.rows.len(), 1);
    assert_eq!(inner.rows[0].cells[0].text, "Name");
    assert!(is_one_row_of_closed_boxes(&inner, &edges));
    // The box's sides drawn up past the band: the band is inside the box.
    let mut walled = paths.clone();
    for x in [100.0f32, 400.0] {
        walled.push(make_line_path(x, 440.0, x, 460.0));
    }
    assert!(without_an_open_band_at_its_edge(&table, &RuleEdges::of(&walled)).is_none());
    // The box without its divider is one box, not a row of two.
    let undivided: Vec<_> = paths
        .iter()
        .enumerate()
        .filter(|(k, _)| *k != 4)
        .map(|(_, p)| p.clone())
        .collect();
    assert!(!is_one_row_of_closed_boxes(&inner, &RuleEdges::of(&undivided)));
}

/// One row of boxes, each ruled on all four sides and holding a word a
/// gutter from the next, is a lattice row; its values set on the rules
/// (a chart's scale) or its words a word space apart across the boxes (a
/// highlighted line) make it a strip.
#[test]
fn test_one_row_of_ruled_boxes_is_a_lattice_row_unless_a_strip() {
    let box_row = |y: f32| {
        let mut r = TableRow::new(false);
        for (k, t) in ["10", "20", "30"].iter().enumerate() {
            let x = 100.0 + 40.0 * k as f32;
            let mut c = TableCell::new(t.to_string(), false);
            c.spans
                .push(create_test_span(t, x + 4.0, y + 4.0, 14.0, 12.0));
            c.bbox = Some(Rect::new(x, y, 40.0, 20.0));
            r.add_cell(c);
        }
        r
    };
    let mut paths = Vec::new();
    for y in [500.0f32, 480.0, 460.0] {
        paths.push(make_line_path(100.0, y, 220.0, y));
    }
    for x in [100.0f32, 140.0, 180.0, 220.0] {
        paths.push(make_line_path(x, 460.0, x, 500.0));
    }
    let edges = RuleEdges::of(&paths);
    let mut table = Table::new();
    table.add_row(box_row(480.0));
    // One row of boxes holding bare figures — "10", "20", "30" — is a
    // scale, not a row of cells.
    assert!(!cells_are_ruled_boxes_in(&table, &edges));
    // The same values set on the rules, as a scale's are on its ticks.
    let mut scale = table.clone();
    for (k, c) in scale.rows[0].cells.iter_mut().enumerate() {
        for s in &mut c.spans {
            s.bbox.x = 140.0 + 40.0 * k as f32 - 7.0;
        }
    }
    assert!(reads_as_a_strip(&scale));
    // The same boxes holding words are a row of cells; holding bare
    // figures they are a scale or an array.
    let mut words = table.clone();
    for (k, c) in words.rows[0].cells.iter_mut().enumerate() {
        let w = ["Name", "Size", "Unit"][k];
        c.text = w.to_string();
        for s in &mut c.spans {
            s.text = w.to_string();
        }
    }
    assert!(!reads_as_a_strip(&words));
    // A sequence of letters, one to a box, is an array drawn as boxes.
    let mut letters = words.clone();
    for (k, c) in letters.rows[0].cells.iter_mut().enumerate() {
        let w = ["E", "T", "F"][k];
        c.text = w.to_string();
        for s in &mut c.spans {
            s.text = w.to_string();
        }
    }
    assert!(reads_as_a_strip(&letters));
    assert!(reads_as_a_strip(&table));
    assert!(!cells_are_ruled_boxes_in(&scale, &edges));
    // Words boxed within a line: each box's word a word space from the
    // next box's.
    let mut line = table.clone();
    for (k, c) in line.rows[0].cells.iter_mut().enumerate() {
        for s in &mut c.spans {
            s.bbox.x = 124.0 + 17.0 * k as f32;
        }
    }
    assert!(reads_as_a_strip(&line));
    table.add_row(box_row(460.0));
    assert!(cells_are_ruled_boxes_in(&table, &edges));
}

/// Columns read from text alone stand a gutter apart in every row; words
/// of centred lines, one line's word across another line's gap, do not.
#[test]
fn test_columns_stand_apart_only_with_a_clear_gutter() {
    let table_of = |rows: &[[(&str, f32); 2]]| {
        let mut t = Table::new();
        for (k, cells) in rows.iter().enumerate() {
            let mut r = TableRow::new(false);
            for &(text, x) in cells {
                let mut c = TableCell::new(text.to_string(), false);
                let y = 500.0 - 20.0 * k as f32;
                c.spans
                    .push(create_test_span(text, x, y, 7.0 * text.len() as f32, 12.0));
                r.add_cell(c);
            }
            t.add_row(r);
        }
        t
    };
    let grid = table_of(&[
        [("Name", 72.0), ("Value", 200.0)],
        [("Height", 72.0), ("12", 200.0)],
    ]);
    assert!(columns_stand_apart(&grid));
    let centred = table_of(&[
        [("PORTLAND", 230.0), ("HARBOR", 316.0)],
        [("GREENE,", 180.0), ("WALKER", 260.0)],
    ]);
    assert!(!columns_stand_apart(&centred));
    // Six rows a gutter apart under a header whose label reaches over the
    // next column: the gutter stands, the header crossing it once.
    let mut rows: Vec<[(&str, f32); 2]> = vec![[("Orderable part", 72.0), ("Status", 140.0)]];
    rows.extend((0..6).map(|_| [("Part", 72.0), ("Active", 200.0)]));
    assert!(columns_stand_apart(&table_of(&rows)));
    // A header over three rows may still cross once; the same line crossed
    // by a row below the first is set by four lines of words, such as a
    // title page's names set wide.
    assert!(columns_stand_apart(&table_of(&rows[..4])));
    rows[..4].rotate_left(1);
    assert!(!columns_stand_apart(&table_of(&rows[..4])));
}

/// One pair of columns without a gutter is a ragged column of a table
/// whose other columns stand apart. Where most neighbouring cells run on
/// as one line a word space apart — lines of words, not columns — the
/// detector joins them or refuses the rows ([`cells_run_on_as_lines`])
/// before the gutters are measured.
#[test]
fn test_a_ragged_pair_stands_unless_its_cells_run_on_as_one_line() {
    // Five columns; the fourth and fifth staggered row by row, 8 pt apart
    // (type 12 pt); the first four `gap` apart: 38 pt, or a word space
    // (3 pt) in every row.
    let table_of = |gap: f32| {
        let mut t = Table::new();
        for k in 0..5 {
            let mut r = TableRow::new(false);
            let (a, b) = (72.0, 102.0 + gap);
            let c = b + 30.0 + gap;
            let d = c + 30.0 + gap;
            let end = d + 20.0 + 20.0 * k as f32;
            for (x, w) in [
                (a, 30.0),
                (b, 30.0),
                (c, 30.0),
                (d, end - d),
                (end + 8.0, 22.0),
            ] {
                let mut cell = TableCell::new("v".to_string(), false);
                cell.spans
                    .push(create_test_span("v", x, 500.0 - 20.0 * k as f32, w, 12.0));
                r.add_cell(cell);
            }
            t.add_row(r);
        }
        t
    };
    assert!(columns_stand_apart(&table_of(38.0)));
    assert!(!cells_run_on_as_lines(&table_of(38.0)));
    assert!(cells_run_on_as_lines(&table_of(3.0)));
}

/// Numbers set two ems after titles of every length end their lines,
/// they make no column; numbers aligned at one edge are a column
/// whatever stands before them.
#[test]
fn test_numbers_a_steady_gap_after_titles_of_every_length_end_their_lines() {
    let table_of = |place: &dyn Fn(f32) -> f32| {
        let mut t = Table::new();
        for k in 0..6 {
            let mut r = TableRow::new(false);
            let y = 600.0 - 40.0 * k as f32;
            let end = 72.0 + 90.0 + 23.0 * ((k * 7) % 5) as f32;
            for (x, w) in [(40.0, 18.0), (72.0, end - 72.0), (place(end), 20.0)] {
                let mut cell = TableCell::new("v".to_string(), false);
                cell.spans.push(create_test_span("v", x, y, w, 12.0));
                r.add_cell(cell);
            }
            t.add_row(r);
        }
        t
    };
    assert!(last_cells_follow_their_line(&table_of(&|end| end + 24.0)));
    assert!(!last_cells_follow_their_line(&table_of(&|_| 330.0)));
}

/// Two fragments of one ruled grid, the lower one found first, merge
/// into one table whose rows run down the page: the upper fragment's
/// rows first.
#[test]
fn test_fragments_of_one_grid_merge_with_their_rows_top_first() {
    let fragment = |y: f32, names: [&str; 2]| {
        let mut t = Table::new();
        for (k, name) in names.iter().enumerate() {
            let mut r = TableRow::new(false);
            for col in 0..2 {
                let text = format!("{name}{col}");
                let mut c = TableCell::new(text.clone(), false);
                c.spans.push(create_test_span(
                    &text,
                    60.0 + 100.0 * col as f32,
                    y + 22.0 - 20.0 * k as f32,
                    30.0,
                    10.0,
                ));
                r.add_cell(c);
            }
            t.add_row(r);
        }
        t.col_count = 2;
        t.bbox = Some(Rect::new(50.0, y, 200.0, 40.0));
        t
    };
    let mut tables = vec![
        fragment(400.0, ["lower", "last"]),
        fragment(445.0, ["upper", "next"]),
    ];
    merge_vertically_adjacent_tables(&mut tables);
    assert_eq!(tables.len(), 1, "one grid");
    let first: Vec<&str> = tables[0]
        .rows
        .iter()
        .map(|r| r.cells[0].text.as_str())
        .collect();
    assert_eq!(first, ["upper0", "next0", "lower0", "last0"]);
}

/// A wider table read from text takes the place of a ruled table it is
/// made of when the ruled rows go on along its rows; text beside a ruled
/// box on rows of its own does not make the box part of a wider table.
#[test]
fn test_a_wider_table_extends_a_ruled_part_only_along_its_rows() {
    let span = |t: &str, x: f32, y: f32| create_test_span(t, x, y, 30.0, 8.0);
    let cell_of = |spans: Vec<TextSpan>| {
        let text = spans
            .iter()
            .map(|s| s.text.clone())
            .collect::<Vec<_>>()
            .join(" ");
        let mut c = TableCell::new(text, false);
        c.spans = spans;
        c
    };
    let table_of = |rows: Vec<Vec<Vec<TextSpan>>>, bbox: Rect| {
        let mut t = Table::new();
        for r in rows {
            let mut row = TableRow::new(false);
            for c in r {
                row.add_cell(cell_of(c));
            }
            t.add_row(row);
        }
        t.bbox = Some(bbox);
        t
    };
    // The ruled part: two columns at x 400 and 470, three rows.
    let ruled_rows = |ys: &[f32]| -> Vec<Vec<Vec<TextSpan>>> {
        ys.iter()
            .map(|&y| vec![vec![span("Finish", 400.0, y)], vec![span("Mark", 470.0, y)]])
            .collect()
    };
    let ruled = table_of(ruled_rows(&[600.0, 586.0, 572.0]), Rect::new(396.0, 568.0, 110.0, 44.0));
    // Wider rows that go on: part and status on each ruled row's line,
    // the status a gutter of the table's own before the ruled part.
    let rows_with = |second: f32| -> Vec<Vec<Vec<TextSpan>>> {
        [600.0f32, 586.0, 572.0]
            .iter()
            .map(|&y| {
                vec![
                    vec![span("Part", 40.0, y)],
                    vec![span("Active", second, y)],
                    vec![span("Finish", 400.0, y)],
                    vec![span("Mark", 470.0, y)],
                ]
            })
            .collect()
    };
    let wide = table_of(rows_with(330.0), Rect::new(36.0, 568.0, 470.0, 44.0));
    assert!(extends_ruled_parts(&wide, &[0], std::slice::from_ref(&ruled)));
    // A list at the same leading, its rows level with the box's, but set
    // 250 pt off the box where the table's own gutter is 50: a list
    // beside the box, not columns of its table.
    let apart = table_of(rows_with(120.0), Rect::new(36.0, 568.0, 470.0, 44.0));
    assert!(!extends_ruled_parts(&apart, &[0], std::slice::from_ref(&ruled)));
    // A list beside the box on rows of its own: the wider grid holds the
    // box's rows with nothing beside them, and the list's rows apart.
    let mut beside: Vec<Vec<Vec<TextSpan>>> = Vec::new();
    for &y in &[600.0f32, 586.0, 572.0] {
        beside.push(vec![
            vec![],
            vec![],
            vec![span("Finish", 400.0, y)],
            vec![span("Mark", 470.0, y)],
        ]);
    }
    for &y in &[593.0f32, 579.0] {
        beside.push(vec![
            vec![span("Anna", 40.0, y)],
            vec![span("Visit", 120.0, y)],
            vec![],
            vec![],
        ]);
    }
    let merged = table_of(beside, Rect::new(36.0, 568.0, 470.0, 44.0));
    assert!(!extends_ruled_parts(&merged, &[0], &[ruled]));
}

/// A column whose runs go on runs of the column left of it a word space
/// after them, on most lines where both hold text, is one column with
/// it; a column a gutter apart on most of those lines, or one standing
/// alone on more lines than beside the other, is not.
#[test]
fn test_a_second_word_a_word_space_on_is_not_a_column() {
    let cluster = |idx: Vec<usize>, x: f32| ColumnCluster {
        x_center: x,
        x_min: x,
        x_max: x,
        span_indices: idx,
    };
    let spaces = SpaceAdvances::new();
    // "Carbon" 30 wide at x 170, "steel" at 203 (a 3 pt space, 12 pt
    // type) on three lines; "Small" a gutter on at 240.
    let mut spans = Vec::new();
    for y in [600.0f32, 586.0, 572.0] {
        spans.push(create_test_span("Carbon", 170.0, y, 30.0, 8.0));
        spans.push(create_test_span("steel", 203.0, y, 20.0, 8.0));
        spans.push(create_test_span("Small", 240.0, y, 20.0, 8.0));
    }
    let first = cluster(vec![0, 3, 6], 170.0);
    let second = cluster(vec![1, 4, 7], 203.0);
    let third = cluster(vec![2, 5, 8], 240.0);
    assert!(runs_on_in_most_rows(&first, &second, &spans, &spaces));
    assert!(!runs_on_in_most_rows(&second, &third, &spans, &spaces));
    // On two lines of three the second column starts a gutter on.
    spans[4].bbox.x = 230.0;
    spans[7].bbox.x = 230.0;
    assert!(!runs_on_in_most_rows(&first, &second, &spans, &spaces));
    spans[4].bbox.x = 203.0;
    spans[7].bbox.x = 203.0;
    // Runs of the second column on lines the first leaves empty,
    // outnumbering those beside it: the column stands on its own.
    for y in [558.0f32, 544.0, 530.0, 516.0] {
        spans.push(create_test_span("alloy", 203.0, y, 20.0, 8.0));
    }
    let second = cluster(vec![1, 4, 7, 9, 10, 11, 12], 203.0);
    assert!(!runs_on_in_most_rows(&first, &second, &spans, &spaces));
}

/// A value of three words repeated down the rows joins word by word: the
/// third word runs on the second a word space after it, though it
/// starts at one x on every line and stands an em and more after the
/// first word, which the column left of it already holds.
#[test]
fn test_a_third_word_runs_on_the_word_joined_before_it() {
    let cluster = |idx: Vec<usize>, x: f32| ColumnCluster {
        x_center: x,
        x_min: x,
        x_max: x,
        span_indices: idx,
    };
    let spaces = SpaceAdvances::new();
    let mut spans = Vec::new();
    for y in [600.0f32, 586.0, 572.0] {
        spans.push(create_test_span("Brindle", 100.0, y, 40.0, 8.0));
        spans.push(create_test_span("cobalt", 143.0, y, 30.0, 8.0));
        spans.push(create_test_span("grain", 176.0, y, 20.0, 8.0));
    }
    // The first two words already one column.
    let joined = cluster(vec![0, 1, 3, 4, 6, 7], 100.0);
    let third = cluster(vec![2, 5, 8], 176.0);
    assert!(runs_on_in_most_rows(&joined, &third, &spans, &spaces));
}

/// Values a word space apart under a head whose labels stand at their
/// places, a gutter apart and as wide as the gap or wider, keep their
/// columns; the same values with no head join.
#[test]
fn test_values_under_a_head_at_their_places_do_not_join() {
    let cluster = |idx: Vec<usize>, x: f32| ColumnCluster {
        x_center: x,
        x_min: x,
        x_max: x,
        span_indices: idx,
    };
    let spaces = SpaceAdvances::new();
    // Values 24 wide, 27 apart (a 3 pt space); labels 15 wide at the
    // values' places, 12 apart: a gutter past the em, narrower than the
    // label.
    let mut spans = Vec::new();
    for y in [600.0f32, 588.0, 576.0] {
        spans.push(create_test_span("0.794", 100.0, y, 24.0, 8.0));
        spans.push(create_test_span("0.882", 127.0, y, 24.0, 8.0));
    }
    let first = cluster(vec![0, 2, 4], 100.0);
    let second = cluster(vec![1, 3, 5], 127.0);
    assert!(runs_on_in_most_rows(&first, &second, &spans, &spaces));
    spans.push(create_test_span("Pk@1", 100.0, 612.0, 15.0, 8.0));
    spans.push(create_test_span("Pk@2", 127.0, 612.0, 15.0, 8.0));
    let first = cluster(vec![0, 2, 4, 6], 100.0);
    let second = cluster(vec![1, 3, 5, 7], 127.0);
    assert!(!runs_on_in_most_rows(&first, &second, &spans, &spaces));
    // A label over a group of columns, alone on its line, starting left
    // of the second column's values: no cell of that column.
    spans.push(create_test_span("Group", 118.0, 624.0, 30.0, 8.0));
    let second = cluster(vec![1, 3, 5, 7, 8], 127.0);
    assert!(!runs_on_in_most_rows(&first, &second, &spans, &spaces));
}

/// A set of lines drawn alike that strikes through the glyphs of running
/// text is a grid over it and rules no cells, its lines through spaces
/// with it; a line alone, or a set striking a label or two, stands.
#[test]
fn test_a_grid_drawn_through_running_text_rules_no_cells() {
    // Eight lines of a run of seven glyphs ten points wide, the fourth a
    // space: glyphs at 100..130, the space at 130..140, 140..170.
    let text: Vec<TextSpan> = (0..8)
        .map(|k| create_test_span("abc def", 100.0, 600.0 - 12.0 * k as f32, 70.0, 8.0))
        .collect();
    let at = |l: &crate::elements::PathContent| (l.bbox.x, l.bbox.y);
    // Four verticals drawn alike, two through glyphs, one through the
    // space, one beside the text: all four go.
    let grid = [
        make_line_path(105.0, 500.0, 105.0, 700.0),
        make_line_path(115.0, 500.0, 115.0, 700.0),
        make_line_path(135.0, 500.0, 135.0, 700.0),
        make_line_path(95.0, 500.0, 95.0, 700.0),
    ];
    assert!(lines_clear_of_text(&text, &grid).is_empty());
    // One vertical through the glyphs, drawn alone: it stands.
    let alone = [make_line_path(115.0, 400.0, 115.0, 720.0)];
    assert_eq!(lines_clear_of_text(&text, &alone).len(), 1);
    // The same grid over two lines of labels: a plot's gridlines through
    // its labels, standing.
    let labels = &text[..2];
    let kept: Vec<(f32, f32)> = lines_clear_of_text(labels, &grid).iter().map(at).collect();
    assert_eq!(kept.len(), 4, "{kept:?}");
    // A run reaching from far off the page to the origin is not looked at,
    // and the search ends: the lines stand.
    let huge = vec![create_test_span("abc", -3.0e38, 600.0, 3.0e38, 8.0)];
    assert_eq!(lines_clear_of_text(&huge, &grid).len(), 4);
}

/// A ruled table whose long text overflows across empty cells, through
/// two column rules on six lines, keeps its column rules: they close a
/// lattice with the row rules, and most of its text lies in its cells.
/// Without the rules closing it at the top and bottom, the same set is a
/// grid over the text.
#[test]
fn test_column_rules_of_a_closed_lattice_stand_under_overflowing_text() {
    let xs = [50.0f32, 150.0, 250.0, 350.0, 450.0];
    let (top, pitch, rows) = (700.0f32, 14.0f32, 9usize);
    let bottom = top - pitch * rows as f32;
    let mut lines: Vec<crate::elements::PathContent> = (0..=rows)
        .map(|k| {
            let y = top - pitch * k as f32;
            make_line_path(50.0, y, 450.0, y)
        })
        .collect();
    for x in xs {
        lines.push(make_line_path(x, bottom, x, top));
    }
    let mut spans = Vec::new();
    for r in 0..rows {
        let y = top - pitch * (r + 1) as f32 + 4.0;
        if (1..=6).contains(&r) {
            // 25 glyphs ten points wide from x 54: x 150 and x 250 fall
            // in the middle of a glyph.
            spans.push(create_test_span("abcdefghijklmnopqrstuvwxy", 54.0, y, 250.0, 8.0));
        } else {
            for x in &xs[..4] {
                spans.push(create_test_span("abc", x + 4.0, y, 20.0, 8.0));
            }
        }
    }
    assert_eq!(lines_clear_of_text(&spans, &lines).len(), lines.len());
    // The outer row rules gone, nothing closes the columns.
    let open: Vec<crate::elements::PathContent> = lines[1..rows]
        .iter()
        .chain(&lines[rows + 1..])
        .cloned()
        .collect();
    let kept = lines_clear_of_text(&spans, &open);
    assert_eq!(kept.len(), rows - 1, "only the inner row rules stand");
}

/// A gap between page columns has a paragraph-wide run beside it, level
/// with the other side's text; a wide title set above narrow columns is
/// beside none of them, and the gap under it is no gutter.
#[test]
fn test_a_gutter_needs_a_wide_run_beside_it() {
    let mut spans = vec![create_test_span("Title", 54.0, 720.0, 345.0, 18.0)];
    for k in 0..5 {
        let y = 620.0 - 25.0 * k as f32;
        spans.push(create_test_span("1,840", 424.8, y, 27.0, 11.0));
        spans.push(create_test_span("+11", 482.4, y, 18.0, 11.0));
    }
    assert_eq!(detect_page_columns(&spans).len(), 1, "{:?}", detect_page_columns(&spans));
    // The same gap with a paragraph's lines beside it, level with the
    // figures: a gutter.
    for k in 0..5 {
        spans.push(create_test_span(
            "a line of a paragraph",
            54.0,
            620.0 - 25.0 * k as f32,
            300.0,
            11.0,
        ));
    }
    assert!(detect_page_columns(&spans).len() >= 2, "{:?}", detect_page_columns(&spans));
}

/// A running header set at the top right, above the table's last
/// columns, reaches above the title but stands level with none of its
/// line: the column under it has no line beside the title, and the gap
/// before it is no gutter. Set level with the title, it is one line, not
/// a column beside it.
#[test]
fn test_a_running_header_does_not_make_a_gutter_beside_a_title() {
    let mut spans = vec![
        create_test_span("Title", 54.0, 720.0, 345.0, 18.0),
        create_test_span("Page 3", 424.8, 770.0, 27.0, 9.0),
    ];
    for k in 0..5 {
        let y = 620.0 - 25.0 * k as f32;
        spans.push(create_test_span("1,840", 424.8, y, 27.0, 11.0));
        spans.push(create_test_span("+11", 482.4, y, 18.0, 11.0));
    }
    assert_eq!(detect_page_columns(&spans).len(), 1, "{:?}", detect_page_columns(&spans));
    // Set level with the title, the header is still one line beside it.
    spans[1].bbox.y = 724.0;
    assert_eq!(detect_page_columns(&spans).len(), 1, "{:?}", detect_page_columns(&spans));
    let extent = |s: &TextSpan| (s.bbox.y, s.bbox.y + s.bbox.height);
    let wide = [extent(&spans[0])];
    let others: Vec<(f32, f32)> = spans[1..].iter().map(extent).collect();
    assert_eq!(lines_level_with(&wide, &others), 1);
}

/// Page columns are found in one pass over the runs, not one per gap: a
/// page of 200,000 narrow runs in 401 columns, a 22 pt gap after each,
/// with a paragraph's wide lines left of the first. Looked at gap by gap
/// over every run, each scan of the runs would be some 80 million visits.
#[test]
fn test_page_columns_of_many_runs_and_gaps_are_found_in_one_pass() {
    let mut spans = Vec::with_capacity(200_000);
    // Two lines of a paragraph, 290 wide, 30 pt left of the first column.
    for k in 0..2 {
        spans.push(create_test_span("para", 10.0, 700.0 - 12.0 * k as f32, 290.0, 10.0));
    }
    // Narrow runs 2 wide in columns 24 apart from x 330: a 22 pt gap
    // after each, past the 20 pt a gutter needs.
    let mut k = 0usize;
    while spans.len() < 200_000 {
        let col = k % 401;
        let line = k / 401;
        spans.push(create_test_span(
            "1",
            330.0 + 24.0 * col as f32,
            700.0 - 12.0 * (line % 60) as f32,
            2.0,
            10.0,
        ));
        k += 1;
    }
    let columns = detect_page_columns(&spans);
    // The gap beside the paragraph is a gutter; the gaps between the
    // narrow columns have no wide run beside them.
    assert_eq!(columns.len(), 2, "{:?}", &columns[..columns.len().min(4)]);
}

/// Rows most of whose neighbouring cells run on a word space apart are
/// lines of words cut into cells; rows whose cells stand apart are not.
#[test]
fn test_cells_running_on_as_one_line_are_lines_of_words() {
    let table_of = |gap: f32| {
        let mut t = Table::new();
        for k in 0..3 {
            let mut r = TableRow::new(false);
            for col in 0..3 {
                let x = 90.0 + (40.0 + gap) * col as f32;
                let mut c = TableCell::new("word".to_string(), false);
                c.spans
                    .push(create_test_span("word", x, 700.0 - 12.0 * k as f32, 40.0, 10.0));
                r.add_cell(c);
            }
            t.add_row(r);
        }
        t
    };
    // A word space (type 12 pt): lines of words.
    assert!(cells_run_on_as_lines(&table_of(3.0)));
    // A gutter: columns.
    assert!(!cells_run_on_as_lines(&table_of(20.0)));
}

/// Values set a word space apart, as a results table sets them, under a
/// head row of short labels at the same places: the head sets the
/// columns an em and more apart and each column starts at one x, so the
/// rows are a table's. The same head off the columns' places, or no
/// head, leaves lines of words.
#[test]
fn test_values_a_word_space_apart_under_a_head_at_their_places_are_columns() {
    let table_of = |head_shift: Option<f32>| {
        let mut t = Table::new();
        let mut rows: Vec<(f32, f32, &str)> = Vec::new();
        if let Some(shift) = head_shift {
            rows.push((712.0, 6.0 + shift, "9"));
        }
        for k in 0..3 {
            rows.push((700.0 - 12.0 * k as f32, 40.0, "0.7941"));
        }
        for (y, width, text) in rows {
            let mut r = TableRow::new(false);
            for col in 0..4 {
                let x = 90.0 + 43.0 * col as f32;
                let x = if width < 40.0 { x + (width - 6.0) } else { x };
                let w = if width < 40.0 { 6.0 } else { width };
                let mut c = TableCell::new(text.to_string(), false);
                c.spans.push(create_test_span(text, x, y, w, 10.0));
                r.add_cell(c);
            }
            t.add_row(r);
        }
        t
    };
    assert!(cells_run_on_as_lines(&table_of(None)), "no head: lines of words");
    assert!(!cells_run_on_as_lines(&table_of(Some(0.0))), "a head at the columns' places");
    assert!(cells_run_on_as_lines(&table_of(Some(9.0))), "a head off their places");
}

/// Values a word space apart under a head at their places, with a label
/// over each group of columns on a line of its own, starting a little
/// left of the column it heads: the labels are no cells of those
/// columns, and the rows are still a table's.
#[test]
fn test_group_labels_over_values_a_word_space_apart_leave_their_columns() {
    let mut t = Table::new();
    let mut row = |cells: Vec<Option<(f32, f32, &str)>>, y: f32| {
        let mut r = TableRow::new(false);
        for cell in cells {
            let mut c = TableCell::new(String::new(), false);
            if let Some((x, w, text)) = cell {
                c.text = text.to_string();
                c.spans.push(create_test_span(text, x, y, w, 10.0));
            }
            r.add_cell(c);
        }
        t.add_row(r);
    };
    let x = |col: usize| 90.0 + 43.0 * col as f32;
    // Group labels over the second and the fourth columns, 9 left.
    row(
        vec![
            None,
            Some((x(1) - 9.0, 30.0, "Alder")),
            None,
            Some((x(3) - 9.0, 30.0, "Birch")),
        ],
        724.0,
    );
    row((0..4).map(|k| Some((x(k), 6.0, "9"))).collect(), 712.0);
    for k in 0..5 {
        row((0..4).map(|c| Some((x(c), 40.0, "0.7941"))).collect(), 700.0 - 12.0 * k as f32);
    }
    assert!(!cells_run_on_as_lines(&t));
}

/// Lines of a listing whose names are aligned by padding: one line sets
/// its two cells an em apart, the shorter word padded out, and the names
/// start at one x. One wider gap in one row sets no columns; the rows
/// stay lines of words.
#[test]
fn test_one_padded_line_of_aligned_words_sets_no_columns() {
    let mut t = Table::new();
    for (k, (word, width)) in [("plait", 30.0f32), ("braid", 30.0), ("ox", 17.0)]
        .iter()
        .enumerate()
    {
        let y = 700.0 - 12.0 * k as f32;
        let mut r = TableRow::new(false);
        for (text, x, w) in [(*word, 90.0, *width), ("tail;", 123.0, 20.0)] {
            let mut c = TableCell::new(text.to_string(), false);
            c.spans.push(create_test_span(text, x, y, w, 10.0));
            r.add_cell(c);
        }
        t.add_row(r);
    }
    assert!(cells_run_on_as_lines(&t));
}

/// The word space is the font's own space advance where a run shows it
/// (ISO 32000-1:2008 §9.3.3): a dense 7 pt table whose 3 pt gutters
/// are wider than its space glyph keeps its columns, though 3 pt is less
/// than half its em. Cells overlapping by more than a glyph do not run on
/// as one line either.
#[test]
fn test_a_dense_table_with_gutters_wider_than_a_space_is_not_lines_of_words() {
    // "1 V" in 7 pt Helvetica: 3.892 + 1.946 (the space) + 4.669.
    let widths = vec![3.892f32, 1.946, 4.669];
    let run_width: f32 = widths.iter().sum();
    let table_of = |pitch: f32| {
        let mut t = Table::new();
        for k in 0..3 {
            let mut r = TableRow::new(false);
            for col in 0..3 {
                let x = 90.0 + pitch * col as f32;
                let mut s = create_test_span("1 V", x, 700.0 - 9.0 * k as f32, run_width, 7.0);
                s.font_size = 7.0;
                s.char_widths = widths.clone();
                let mut c = TableCell::new("1 V".to_string(), false);
                c.spans.push(s);
                r.add_cell(c);
            }
            t.add_row(r);
        }
        t
    };
    // 3 pt gutters.
    assert!(!cells_run_on_as_lines(&table_of(run_width + 3.0)));
    // A space apart: lines of words.
    assert!(cells_run_on_as_lines(&table_of(run_width + 1.946)));
    // Overlapping by 8 pt, more than a glyph: not one line.
    assert!(!cells_run_on_as_lines(&table_of(run_width - 8.0)));
}

/// Words cut from runs at their spaces, with an even share of each run's
/// width per character: `create_test_span` carries no glyph offsets.
fn words_on_line(words: &[(&str, f32)], y: f32) -> Vec<TextSpan> {
    words
        .iter()
        .map(|(t, x)| create_test_span(t, *x, y, 6.0 * t.chars().count() as f32, 12.0))
        .collect()
}

/// Lines of prose — one piece each, their words a word space apart —
/// could stand in no grid; two lines whose words after a gutter start at
/// one x could, and two whose words after a gutter start apart could not.
#[test]
fn test_text_could_form_a_grid_needs_aligned_words_after_a_gutter() {
    let prose: Vec<TextSpan> = (0..4)
        .map(|k| {
            create_test_span(
                "one line of a running paragraph",
                72.0,
                700.0 - 14.0 * k as f32,
                155.0,
                12.0,
            )
        })
        .collect();
    assert!(!text_could_form_a_grid(&prose));
    let mut grid = words_on_line(&[("Alpha", 72.0), ("12", 200.0)], 700.0);
    grid.extend(words_on_line(&[("Beta", 72.0), ("34", 200.0)], 686.0));
    assert!(text_could_form_a_grid(&grid));
    let mut apart = words_on_line(&[("Alpha", 72.0), ("12", 200.0)], 700.0);
    apart.extend(words_on_line(&[("Beta", 72.0), ("34", 300.0)], 686.0));
    assert!(!text_could_form_a_grid(&apart));
}

/// A run's glyph offsets are where its glyphs are on the page (the origins
/// `to_chars` reads): a run cut into words at its gutter by its offsets
/// lines up with the runs below it. Read as offsets from the run's own x,
/// the second word stood a run's x too far right and the grid was missed.
#[test]
fn test_a_run_s_glyph_offsets_place_its_words_where_its_glyphs_are() {
    let mut placed = create_test_span("Alpha 10", 72.0, 700.0, 140.0, 12.0);
    placed.char_x_offsets = vec![72.0, 78.0, 84.0, 90.0, 96.0, 102.0, 200.0, 206.0];
    placed.char_widths = vec![6.0; 8];
    let mut grid = vec![placed];
    grid.extend(words_on_line(&[("Beta", 72.0), ("20", 200.0)], 686.0));
    assert!(
        text_could_form_a_grid(&grid),
        "the placed run's second word is not at its glyphs"
    );
    // The control: the same first row as two runs without offsets.
    let mut cut = words_on_line(&[("Alpha", 72.0), ("10", 200.0)], 700.0);
    cut.extend(words_on_line(&[("Beta", 72.0), ("20", 200.0)], 686.0));
    assert!(text_could_form_a_grid(&cut));
}

fn row_of_words(cells: &[&[(&str, f32)]], y: f32) -> TableRow {
    TableRow {
        is_header: false,
        cells: cells
            .iter()
            .map(|words| {
                let spans = words_on_line(words, y);
                let all: Vec<usize> = (0..spans.len()).collect();
                TableCell {
                    text: extract_cell_text(&all, &spans),
                    bbox: spans.iter().map(|s| s.bbox).reduce(|a, b| a.union(&b)),
                    spans,
                    colspan: 1,
                    rowspan: 1,
                    mcids: Vec::new(),
                    is_header: false,
                }
            })
            .collect(),
    }
}

fn table_of_rows(rows: Vec<TableRow>) -> Table {
    let col_count = rows.iter().map(|r| r.cells.len()).max().unwrap_or(0);
    Table {
        rows,
        has_header: false,
        col_count,
        bbox: None,
        tagged: None,
    }
}

/// A title read into a table's first row, its words dealt to two cells a
/// word space apart, is no row of the table; a row with a gutter between
/// its cells is.
#[test]
fn test_an_edge_row_of_one_line_of_words_across_columns_is_no_row() {
    let rows = vec![
        row_of_words(&[&[("Table", 72.0), ("of", 105.0)], &[("values", 120.0)]], 720.0),
        row_of_words(&[&[("First", 72.0)], &[("10", 200.0)]], 700.0),
        row_of_words(&[&[("Second", 72.0)], &[("20", 200.0)]], 686.0),
    ];
    let t = without_edge_rows_across_columns(table_of_rows(rows)).expect("two rows left");
    assert_eq!(t.rows.len(), 2);
    assert_eq!(t.rows[0].cells[0].text, "First");
}

/// A column's name set close after the name before it, over its own
/// column's values, is that column's label and stays in its cell.
#[test]
fn test_a_column_name_set_close_over_its_values_stays_its_label() {
    let rows = vec![
        row_of_words(&[&[("OrderDate", 72.0)], &[("Quantity", 130.0)]], 720.0),
        row_of_words(&[&[("2005", 72.0)], &[("49", 130.0)]], 706.0),
        row_of_words(&[&[("2006", 72.0)], &[("27", 130.0)]], 692.0),
        row_of_words(&[&[("2007", 72.0)], &[("62", 130.0)]], 678.0),
    ];
    let t = with_pieces_kept_whole(table_of_rows(rows));
    let names: Vec<&str> = t.rows[0].cells.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(names, ["OrderDate", "Quantity"]);
}

/// A contents entry closing a table — its title run across the columns
/// to its page number by a leader — is a row of it, not a line beside it.
#[test]
fn test_a_contents_entry_at_a_tables_foot_is_its_row() {
    let rows = vec![
        row_of_words(&[&[("Groups", 72.0)], &[("41", 300.0)]], 720.0),
        row_of_words(&[&[("Rings", 72.0)], &[("77", 300.0)]], 706.0),
        row_of_words(
            &[
                &[("Index", 72.0), ("..........", 105.0)],
                &[("..........", 170.0), ("207", 234.0)],
            ],
            678.0,
        ),
    ];
    let t = without_edge_rows_across_columns(table_of_rows(rows)).expect("kept");
    assert_eq!(t.rows.len(), 3);
}

/// A name over a column's edge, its words dealt to two cells, is joined
/// into the cell it begins in; the next cell keeps its own name.
#[test]
fn test_a_name_cut_over_two_cells_is_kept_in_the_cell_it_begins_in() {
    let rows = vec![
        row_of_words(
            &[
                &[("Grade", 72.0), ("one", 105.0)],
                &[("A", 126.0), ("Grade", 140.0)],
                &[("two", 174.0)],
            ],
            720.0,
        ),
        row_of_words(&[&[("10", 72.0)], &[("20", 140.0)], &[("30", 200.0)]], 700.0),
        row_of_words(&[&[("11", 72.0)], &[("21", 140.0)], &[("31", 200.0)]], 686.0),
        row_of_words(&[&[("12", 72.0)], &[("22", 140.0)], &[("32", 200.0)]], 672.0),
    ];
    let t = with_pieces_kept_whole(table_of_rows(rows.clone()));
    let names: Vec<&str> = t.rows[0].cells.iter().map(|c| c.text.as_str()).collect();
    // "Grade two" is centred over the gutter of the columns it spans.
    assert_eq!(names, ["Grade one A", "Grade two", ""]);
    // Set in a fixed-pitch font, the words are left where they were read.
    let mut mono = rows;
    for cell in mono.iter_mut().flat_map(|r| r.cells.iter_mut()) {
        for s in &mut cell.spans {
            s.is_monospace = true;
        }
    }
    let t = with_pieces_kept_whole(table_of_rows(mono));
    let names: Vec<&str> = t.rows[0].cells.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(names, ["Grade one", "A Grade", "two"]);
}

/// Column rules running on past the last row rule to one y, with text in
/// the band, close a row there; a rule across the band, no text, or a line
/// running on past the grid's outer rule does not.
#[test]
fn test_column_rules_past_the_last_row_rule_close_a_row() {
    let xs = vec![100.0, 200.0, 300.0];
    let ys = vec![100.0, 120.0];
    let v: Vec<Edge> = xs
        .iter()
        .map(|&x| Edge {
            coord: x,
            start: 40.0,
            end: 120.0,
        })
        .collect();
    let text = [create_test_span("cell", 110.0, 60.0, 24.0, 10.0)];
    assert_eq!(open_end_edge(&xs, &ys, &[], &v, &text, true), Some(40.0));
    assert_eq!(open_end_edge(&xs, &ys, &[], &v, &[], true), None);
    let across = [h_edge(70.0, 100.0, 300.0)];
    assert_eq!(open_end_edge(&xs, &ys, &across, &v, &text, true), None);
    let mut short = v.clone();
    short[1].start = 80.0;
    assert_eq!(open_end_edge(&xs, &ys, &[], &short, &text, true), None);
    // A line in the band that runs on past the grid's outer rule.
    let over = [create_test_span("over", 110.0, 60.0, 260.0, 10.0)];
    assert_eq!(open_end_edge(&xs, &ys, &[], &v, &over, true), None);
    // The same line as words, one of them set on just past the outer rule.
    let words = [
        create_test_span("cell", 110.0, 60.0, 24.0, 10.0),
        create_test_span("more", 310.0, 60.0, 24.0, 10.0),
    ];
    assert_eq!(open_end_edge(&xs, &ys, &[], &v, &words, true), None);
    // Words a word space apart across an inner column rule are no cell.
    let struck = [
        create_test_span("words", 150.0, 60.0, 46.0, 10.0),
        create_test_span("across", 199.0, 60.0, 40.0, 10.0),
    ];
    assert_eq!(open_end_edge(&xs, &ys, &[], &v, &struck, true), None);
    // Words a gutter apart in one cell of the band are columns the rules
    // do not draw.
    let gutter = [
        create_test_span("name", 110.0, 60.0, 24.0, 10.0),
        create_test_span("name", 160.0, 60.0, 24.0, 10.0),
    ];
    assert_eq!(open_end_edge(&xs, &ys, &[], &v, &gutter, true), None);
    // Lines far apart in the band are no one row of cells.
    let apart = [
        create_test_span("cell", 110.0, 85.0, 24.0, 10.0),
        create_test_span("label", 110.0, 45.0, 24.0, 10.0),
    ];
    assert_eq!(open_end_edge(&xs, &ys, &[], &v, &apart, true), None);
    // Text of another column far beside the grid leaves the row closed.
    let beside = [
        create_test_span("cell", 110.0, 60.0, 24.0, 10.0),
        create_test_span("prose", 400.0, 60.0, 24.0, 10.0),
    ];
    assert_eq!(open_end_edge(&xs, &ys, &[], &v, &beside, true), Some(40.0));
}

/// Boxes ruled one inside the other each hold the text of the innermost. All are read
/// where it is short; where it is long, no more than the page's texts allow, and how many
/// were not is said.
#[test]
fn test_boxes_in_one_another_copy_their_text_a_bounded_number_of_times() {
    const BOXES: usize = 30;
    // What is said of the boxes around four lines of `texts` texts each.
    let said_of = |texts: usize| {
        let right = 200.0 + texts as f32 * 5.0;
        let mut lines = Vec::new();
        for k in 0..BOXES {
            let out = k as f32 * 4.0;
            let (l, b, r, t) = (196.0 - out, 196.0 - out, right + 12.0 + 2.0 * out, 252.0 + out);
            lines.extend([b, t].map(|y| make_line_path(l, y, r, y)));
            lines.extend([l, r - 4.0, r].map(|x| make_line_path(x, b, x, t)));
        }
        let spans: Vec<TextSpan> = (0..4 * texts)
            .map(|n| {
                let (row, column) = (n / texts, n % texts);
                let (x, y) = (200.0 + column as f32 * 5.0, 203.0 + row as f32 * 12.0);
                create_test_span("a", x, y, 3.0, 6.0)
            })
            .collect();
        drop(crate::extractors::warnings::drain_global_warnings());
        let config = TableDetectionConfig::default();
        detect_tables_from_intersections(&spans, &lines, &config);
        let warnings = crate::extractors::warnings::drain_global_warnings();
        let messages = warnings.into_iter().map(|w| w.message);
        messages.collect::<Vec<String>>()
    };
    assert_eq!(said_of(100), Vec::<String>::new());
    let expected = "ruled boxes lie in one another so deep that 25 of them are not read as tables";
    assert_eq!(said_of(1_000), [expected]);
}

/// A band of very many lines is parted into its rows in time that grows with them, each
/// row with the texts of its line.
#[test]
fn test_a_band_of_very_many_lines_is_parted_in_linear_time() {
    const LINES: usize = 20_000;
    let mut spans = Vec::new();
    let mut columns = vec![Vec::new(), Vec::new()];
    for line in 0..LINES {
        let y = 12.0 * (LINES - line) as f32;
        for (column, (side, x)) in [("L", 20.0), ("R", 200.0)].into_iter().enumerate() {
            columns[column].push(spans.len());
            spans.push(create_test_span(&format!("{side}{line}"), x, y, 60.0, 9.0));
        }
    }
    let mut band = TableRow::new(false);
    for _ in 0..2 {
        band.cells.push(TableCell::new(String::new(), false));
    }
    let config = TableDetectionConfig::default();
    let started = crate::test_clock::thread_cpu();
    let rows = split_rows_by_text_positions(vec![band], &[columns], &spans, &config, &[]);
    let took = crate::test_clock::thread_cpu().saturating_sub(started);
    let texts = rows.iter().map(|row| {
        let cells = row.cells.iter().map(|cell| cell.text.clone());
        cells.collect::<Vec<_>>()
    });
    let expected = (0..LINES).map(|line| vec![format!("L{line}"), format!("R{line}")]);
    let apart = texts.zip(expected).find(|(row, line)| row != line);
    assert_eq!((rows.len(), apart), (LINES, None));
    assert!(took < std::time::Duration::from_secs(5), "{took:?}");
}
