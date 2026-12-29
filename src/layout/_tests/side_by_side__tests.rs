use super::*;
use crate::geometry::Rect;

/// A run of `width` points at (`x`, `y`) in 10 pt type.
fn run(text: &str, x: f32, y: f32, width: f32) -> TextSpan {
    TextSpan {
        text: text.to_string(),
        bbox: Rect::new(x, y, width, 10.0),
        font_size: 10.0,
        ..TextSpan::default()
    }
}

/// Lines of the given widths in two columns, a line of each in turn.
fn woven(left: &[f32], right: &[f32]) -> Vec<TextSpan> {
    let mut spans = Vec::new();
    for k in 0..left.len().max(right.len()) {
        let y = 500.0 - 12.0 * k as f32;
        if let Some(&w) = left.get(k) {
            spans.push(run(&format!("a{k}"), 50.0, y, w));
        }
        if let Some(&w) = right.get(k) {
            spans.push(run(&format!("b{k}"), 300.0, y, w));
        }
    }
    spans
}

fn texts(spans: &[TextSpan]) -> Vec<&str> {
    spans.iter().map(|s| s.text.as_str()).collect()
}

/// The texts of `spans` in the order the columns are read in.
fn read(spans: &[TextSpan], tables: &[Rect]) -> Vec<String> {
    let runs: Vec<&TextSpan> = spans.iter().collect();
    let order =
        columns_read_down(&runs, tables).unwrap_or_else(|| (0..spans.len()).collect::<Vec<_>>());
    order.iter().map(|&k| spans[k].text.clone()).collect()
}

fn assert_unchanged(spans: Vec<TextSpan>) {
    assert_eq!(read(&spans, &[]), texts(&spans));
}

#[test]
fn test_woven_columns_are_read_one_after_the_other() {
    let mut spans = vec![run("head", 50.0, 560.0, 480.0)];
    spans.extend(woven(&[230.0, 228.0, 231.0, 90.0], &[229.0, 40.0, 230.0, 230.0, 231.0]));
    spans.push(run("foot", 50.0, 400.0, 480.0));
    let want = [
        "head", "a0", "a1", "a2", "a3", "b0", "b1", "b2", "b3", "b4", "foot",
    ];
    assert_eq!(read(&spans, &[]), want);
    // Not where a table has them, whose rows are read across.
    let table = Rect::new(40.0, 440.0, 500.0, 80.0);
    assert_eq!(read(&spans, &[table]), texts(&spans));
}

#[test]
fn test_a_right_to_left_page_has_its_right_column_first() {
    let mut spans = woven(&[230.0; 4], &[230.0; 4]);
    for s in &mut spans {
        s.text = s.text.replace('a', "\u{05D0}").replace('b', "\u{05D1}");
    }
    let want: Vec<String> = ["\u{05D1}", "\u{05D0}"]
        .iter()
        .flat_map(|c| (0..4).map(move |k| format!("{c}{k}")))
        .collect();
    assert_eq!(read(&spans, &[]), want);
}

#[test]
fn test_rows_whose_cells_fill_no_measure_keep_their_order() {
    // Cells end where they end, however long they are.
    assert_unchanged(woven(
        &[110.0, 190.0, 125.0, 60.0, 230.0, 140.0],
        &[210.0, 105.0, 150.0, 120.0, 90.0, 180.0],
    ));
    // A column of labels beside prose.
    assert_unchanged(woven(&[50.0, 45.0, 60.0, 55.0], &[230.0, 229.0, 231.0, 230.0]));
}

#[test]
fn test_a_forms_values_stay_with_their_labels() {
    let mut spans = Vec::new();
    for k in 0..5 {
        let y = 500.0 - 20.0 * k as f32;
        spans.push(run(&format!("label{k}"), 50.0, y, [125.0, 118.0, 122.0, 120.0, 30.0][k]));
        let mut value = run(&format!("value{k}"), 250.0, y, 200.0);
        value.sequence = crate::document::WIDGET_SPAN_SEQUENCE_BASE + k;
        spans.push(value);
    }
    assert_unchanged(spans);
}

#[test]
fn test_rows_with_a_cell_beyond_the_columns_keep_their_order() {
    for x in [20.0, 560.0] {
        let mut spans = Vec::new();
        for (k, pair) in woven(&[230.0; 6], &[230.0; 6]).chunks(2).enumerate() {
            spans.extend_from_slice(pair);
            spans.push(run(&format!("n{k}"), x, pair[0].bbox.y, 12.0));
        }
        assert_unchanged(spans);
    }
}

#[test]
fn test_what_stands_over_a_space_across_the_columns_is_read_before_what_is_under_it() {
    // Two rows of blocks, each block read whole, with and without a heading
    // between them.
    for heading in [false, true] {
        let mut spans = Vec::new();
        for (row, top) in [(0, 500.0), (1, 412.0)] {
            if row == 1 && heading {
                spans.push(run("heading", 50.0, 432.0, 60.0));
            }
            for (column, x) in [("a", 50.0), ("b", 300.0)] {
                for k in 0..5 {
                    let text = format!("{column}{row}{k}");
                    spans.push(run(&text, x, top - 12.0 * k as f32, 230.0));
                }
            }
        }
        assert_unchanged(spans);
    }
}

#[test]
fn test_a_large_initial_does_not_hide_the_gutter() {
    let mut spans = woven(&[230.0; 6], &[230.0; 6]);
    spans[4].bbox = Rect::new(75.0, 476.0, 205.0, 10.0);
    let mut initial = run("T", 50.0, 476.0, 22.0);
    initial.font_size = 30.0;
    spans.insert(4, initial);
    let want = [
        "a0", "a1", "T", "a2", "a3", "a4", "a5", "b0", "b1", "b2", "b3", "b4", "b5",
    ];
    assert_eq!(read(&spans, &[]), want);
}

#[test]
fn test_a_run_across_the_columns_keeps_the_order() {
    let mut spans = woven(&[230.0; 5], &[230.0; 5]);
    spans.insert(4, run("across", 240.0, 476.0, 100.0));
    assert_unchanged(spans);
}

#[test]
fn test_columns_too_short_to_tell_keep_their_order() {
    assert_unchanged(woven(&[230.0; 3], &[230.0; 3]));
}

/// Rows of a table without rules: two cells of wrapped text each, `space`
/// under every row.
fn rows_of_prose(space: f32) -> Vec<TextSpan> {
    let mut spans = Vec::new();
    let mut y = 500.0;
    for (row, (left, right)) in [(3, 3), (2, 2), (3, 3)].into_iter().enumerate() {
        for k in 0..left.max(right) {
            for (column, x, lines) in [("a", 50.0, left), ("b", 300.0, right)] {
                if k < lines {
                    spans.push(run(&format!("{column}{row}{k}"), x, y - 12.0 * k as f32, 230.0));
                }
            }
        }
        y -= 12.0 * (left.max(right) - 1) as f32 + 12.0 * space;
    }
    spans
}

#[test]
fn test_rows_a_little_apart_are_read_cell_by_cell() {
    let want = [
        "a00", "a01", "a02", "b00", "b01", "b02", "a10", "a11", "b10", "b11", "a20", "a21", "a22",
        "b20", "b21", "b22",
    ];
    assert_eq!(read(&rows_of_prose(1.4), &[]), want);
}

#[test]
fn test_paragraphs_of_columns_do_not_part_the_columns() {
    // Each column opens its paragraphs at heights of its own.
    let mut spans = Vec::new();
    for (column, x, opens) in [("a", 50.0, [2, 5]), ("b", 300.0, [3, 6])] {
        let mut y = 500.0;
        for k in 0..8 {
            y -= if opens.contains(&k) { 16.0 } else { 12.0 };
            spans.push(run(&format!("{column}{k}"), x, y, 230.0));
        }
    }
    spans.sort_by(|a, b| b.bbox.y.total_cmp(&a.bbox.y));
    let want: Vec<String> = ["a", "b"]
        .iter()
        .flat_map(|c| (0..8).map(move |k| format!("{c}{k}")))
        .collect();
    assert_eq!(read(&spans, &[]), want);
}

/// A space every column has at one height parts nothing where the first
/// column is already read on past it: the rest of that column goes before the
/// second one, not into it.
#[test]
fn test_a_space_read_past_already_does_not_part_the_columns() {
    let line = |column: &str, k: usize| {
        let y = 500.0 - 12.0 * k as f32 - if k < 4 { 0.0 } else { 10.0 };
        run(&format!("{column}{k}"), if column == "a" { 50.0 } else { 300.0 }, y, 230.0)
    };
    let mut spans = Vec::new();
    for lines in [0..8, 8..12] {
        for column in ["a", "b"] {
            spans.extend(lines.clone().map(|k| line(column, k)));
        }
    }
    let want: Vec<String> = ["a", "b"]
        .iter()
        .flat_map(|c| (0..12).map(move |k| format!("{c}{k}")))
        .collect();
    assert_eq!(read(&spans, &[]), want);
}

/// The end of a list that begins above the columns stands level with the
/// note beside it: it is no part of the column under it, and is not parted
/// from its beginning.
#[test]
fn test_text_begun_above_the_columns_is_not_cut() {
    let down = |name: &str, x: f32, y: f32, widths: &[f32]| -> Vec<TextSpan> {
        let line = |(k, &w): (usize, &f32)| run(&format!("{name}{k}"), x, y - 12.0 * k as f32, w);
        widths.iter().enumerate().map(line).collect()
    };
    let spans = [
        down("note", 50.0, 524.0, &[110.0; 8]),
        down("list", 200.0, 560.0, &[230.0, 90.0, 120.0, 330.0, 80.0, 100.0]),
        down("dates", 50.0, 404.0, &[110.0; 4]),
        down("body", 200.0, 470.0, &[330.0; 9]),
    ]
    .concat();
    assert_unchanged(spans);
}

/// Labels over the columns with a turned one drawn between them are not
/// parted by what is moved under them.
#[test]
fn test_a_turned_label_over_the_columns_does_not_stop_them() {
    let mut turned = run("turned", 40.0, 560.0, 60.0);
    turned.rotation_degrees = 90.0;
    let mut spans = vec![
        run("tick", 60.0, 570.0, 10.0),
        turned,
        run("tock", 60.0, 560.0, 10.0),
    ];
    spans.extend(woven(&[230.0; 5], &[230.0; 5]));
    let want = [
        "tick", "turned", "tock", "a0", "a1", "a2", "a3", "a4", "b0", "b1", "b2", "b3", "b4",
    ];
    assert_eq!(read(&spans, &[]), want);
}

/// Lines beside a picture at the column's left are short, and end at its right
/// edge: the column is prose by its other lines. The same lines set from the
/// left edge are counted.
#[test]
fn test_a_column_set_around_a_picture_is_read_to_its_end() {
    let page = |to_the_edge: bool| {
        let mut spans = woven(&[230.0; 12], &[230.0; 5]);
        for (k, width) in [90.0, 80.0, 70.0, 60.0, 70.0, 80.0, 90.0]
            .into_iter()
            .enumerate()
        {
            let x = if to_the_edge { 530.0 - width } else { 300.0 };
            let line = run(&format!("b{}", k + 5), x, 440.0 - 12.0 * k as f32, width);
            spans.insert(11 + 2 * k, line);
        }
        spans
    };
    let want: Vec<String> = ["a", "b"]
        .iter()
        .flat_map(|c| (0..12).map(move |k| format!("{c}{k}")))
        .collect();
    assert_eq!(read(&page(true), &[]), want);
    assert_unchanged(page(false));
}

/// Cells set to the right edge are read by their rows, short and long: in a
/// right-to-left script, beside prose, and as the labels of it.
#[test]
fn test_cells_set_to_the_right_edge_keep_their_rows() {
    let to_the_edge = |mut spans: Vec<TextSpan>, columns: &[(char, f32)]| {
        for s in &mut spans {
            let column = columns.iter().find(|c| s.text.starts_with(c.0));
            if let Some((_, edge)) = column {
                s.bbox.x = edge - s.bbox.width;
            }
        }
        spans
    };
    let cells = [230.0, 110.0, 190.0, 125.0, 140.0, 60.0];
    let labels = [200.0, 125.0, 130.0, 115.0, 90.0, 60.0];
    let others = [210.0, 105.0, 180.0, 120.0, 90.0, 150.0];

    let mut hebrew = to_the_edge(woven(&cells, &others), &[('a', 280.0), ('b', 530.0)]);
    for s in &mut hebrew {
        s.text = s.text.replace('a', "\u{05D0}").replace('b', "\u{05D1}");
    }
    assert_unchanged(hebrew);
    assert_unchanged(to_the_edge(woven(&labels, &[230.0; 6]), &[('a', 250.0)]));
    assert_unchanged(to_the_edge(woven(&[230.0; 6], &labels), &[('b', 530.0)]));
}
