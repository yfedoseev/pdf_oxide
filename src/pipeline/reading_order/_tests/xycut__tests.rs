/// The columns a run takes, with the ASCII shortcut, as the filters that
/// preceded it counted them, for every character.
#[test]
fn test_display_columns_with_the_ascii_shortcut_match_the_unshortened_count() {
    for cp in 0..=0x10FFFFu32 {
        let Some(c) = char::from_u32(cp) else {
            continue;
        };
        let text = c.to_string();
        for with_spaces in [false, true] {
            let expected: usize = text
                .chars()
                .filter(|&c| with_spaces || !c.is_whitespace())
                .filter(|&c| !unicode_normalization::char::is_combining_mark(c))
                .map(|c| {
                    if crate::text::script_class::is_wide(c) {
                        2
                    } else {
                        1
                    }
                })
                .sum();
            assert_eq!(display_columns_of(&text, with_spaces), expected, "{cp:#x}");
        }
    }
}

/// A line's label in any script's digits is a label, as `14:` is.
#[test]
fn test_a_line_label_in_any_scripts_digits_is_a_label() {
    for t in ["14:", "(3)", "IV.", "١٤:", "(٣)", "१४."] {
        assert!(looks_like_label(t), "{t}");
    }
    for t in ["word", "河水:", "x+y"] {
        assert!(!looks_like_label(t), "{t}");
    }
}

/// A reference list's keys, of any width, in a column of their own with
/// each entry starting at that column's far side, label their entries:
/// the entry beside a short key stands more than two line heights off it.
#[test]
fn test_reference_keys_in_a_column_label_their_entries() {
    for t in ["[AB09]", "[QRST13]", "[Σχ12]", "[ABC+09a]"] {
        assert!(is_bracketed_key(t), "{t}");
    }
    for t in ["[a b]", "[]", "[+]", "AB09"] {
        assert!(!is_bracketed_key(t), "{t}");
    }
    let keys = [
        ("[Ab09]", 30.2),
        ("[Cdef10]", 41.6),
        ("[Gh97]", 33.0),
        ("[Ijkl13]", 47.3),
    ];
    let mut spans = Vec::new();
    for (k, (key, width)) in keys.iter().enumerate() {
        let y = 700.0 - 40.0 * k as f32;
        spans.push(make_span_text(72.0, y, *width, 10.0, key, 10.0));
        spans.push(make_span_text(129.5, y, 410.0, 10.0, "the entry's first line", 10.0));
        spans.push(make_span_text(129.5, y - 14.0, 300.0, 10.0, "its second line", 10.0));
    }
    let labels = line_labels(&spans);
    let expected: Vec<(usize, usize)> = (0..keys.len()).map(|k| (3 * k, 3 * k + 1)).collect();
    let mut found = labels.clone();
    found.sort();
    assert_eq!(found, expected);
    // The column of keys is a strip of labels, not a column to cut.
    let all: Vec<usize> = (0..spans.len()).collect();
    assert!(is_line_label_strip(&spans, &all, 125.0));
    // A blank run between a key and its line goes with the key, not
    // left behind in the key column's group as an empty line.
    let mut with_blank = spans.clone();
    with_blank.push(make_span_text(103.0, 700.0, 2.5, 10.0, " ", 10.0));
    let blank = with_blank.len() - 1;
    let keys_group: Vec<usize> = (0..keys.len()).map(|k| 3 * k).chain([blank]).collect();
    let lines_group: Vec<usize> = (0..with_blank.len())
        .filter(|i| !keys_group.contains(i))
        .collect();
    let groups = place_line_labels(&with_blank, vec![keys_group, lines_group]);
    let flat: Vec<usize> = groups.iter().flatten().copied().collect();
    let at = |i: usize| flat.iter().position(|&k| k == i).unwrap();
    assert_eq!(at(blank), at(0) + 1, "{groups:?}");
    assert_eq!(at(1), at(0) + 2, "{groups:?}");
    // Text set from the margin below the list (the section after it) is
    // not on the strip's side of the corridor: the keys are still a strip.
    let mut with_section = spans.clone();
    for k in 0..3 {
        let y = 520.0 - 14.0 * k as f32;
        with_section.push(make_span_text(72.0, y, 468.0, 10.0, "a paragraph after the list", 10.0));
    }
    let all_section: Vec<usize> = (0..with_section.len()).collect();
    assert!(is_line_label_strip(&with_section, &all_section, 125.0));
    // A bracketed run wider than a few ems is text, not a key: no strip
    // of labels, and no labels.
    let mut wide = Vec::new();
    for k in 0..4 {
        let y = 700.0 - 40.0 * k as f32;
        wide.push(make_span_text(72.0, y, 80.0, 10.0, "[Ab09]", 10.0));
        wide.push(make_span_text(160.0, y, 380.0, 10.0, "the entry's first line", 10.0));
    }
    let all_wide: Vec<usize> = (0..wide.len()).collect();
    assert!(!is_line_label_strip(&wide, &all_wide, 156.0));
    assert!(line_labels(&wide).is_empty());
    // Keys whose lines start at different edges, further off than an
    // ordinary label stands, are no column of keys.
    let mut ragged = spans.clone();
    for (k, s) in ragged.iter_mut().enumerate() {
        if k % 3 == 1 {
            s.bbox.x += 12.0 * (k / 3) as f32;
        }
    }
    assert!(line_labels(&ragged).is_empty());
}

use super::*;
use crate::geometry::Rect;

/// A cut between terms and their descriptions, each description the
/// same gap after its term on its line, runs through lines; the same
/// right side starting on one edge is a column.
#[test]
fn test_a_cut_through_terms_each_one_gap_before_their_description_is_refused() {
    let terms = [55.6, 54.4, 59.3, 51.9];
    let mut spans = Vec::new();
    for (row, w) in terms.iter().enumerate() {
        let y = 665.6 - 22.0 * row as f32;
        spans.push(make_span_text(90.0, y, *w, 11.0, "term", 11.0));
        spans.push(make_span_text(90.0 + w + 20.0, y, 97.2, 11.0, "a description", 11.0));
    }
    let left: Vec<usize> = (0..8).step_by(2).collect();
    let right: Vec<usize> = (1..8).step_by(2).collect();
    assert!(rows_each_one_line_with_a_wide_space(&spans, &left, &right));
    for k in (1..8).step_by(2) {
        spans[k].bbox.x = 170.0;
    }
    assert!(!rows_each_one_line_with_a_wide_space(&spans, &left, &right));
}

fn make_span(x: f32, y: f32, width: f32, height: f32) -> TextSpan {
    make_span_text(x, y, width, height, "test", 12.0)
}

/// A page of four columns is cut into columns three times; its letters
/// are counted for the page's direction once per partition, not once
/// per cut, and the order is the columns read one after another.
#[test]
fn test_a_page_of_four_columns_counts_its_direction_once() {
    let mut spans = Vec::new();
    for column in 0..4 {
        for line in 0..30 {
            let (x, y) = (40.0 + 140.0 * column as f32, 720.0 - 14.0 * line as f32);
            spans.push(make_span_text(x, y, 110.0, 10.0, "words of a column line", 10.0));
        }
    }
    let indices: Vec<usize> = (0..spans.len()).collect();
    let strategy = XYCutStrategy::new();
    let partitions_before = PARTITIONS.with(|n| n.get());
    let counts_before = PAGE_DIRECTION_COUNTS.with(|n| n.get());
    let groups = strategy.partition_indexed(&spans, &indices);
    let partitions = PARTITIONS.with(|n| n.get()) - partitions_before;
    let counts = PAGE_DIRECTION_COUNTS.with(|n| n.get()) - counts_before;
    let order: Vec<usize> = groups.into_iter().flatten().collect();
    assert_eq!(order.len(), spans.len());
    let column_of = |i: usize| ((spans[i].bbox.x - 40.0) / 140.0).round() as usize;
    assert!(
        order.windows(2).all(|w| column_of(w[0]) <= column_of(w[1])),
        "read column by column"
    );
    assert_eq!(partitions, 1);
    assert!(counts <= partitions, "{counts} direction counts in {partitions} partition");
}

/// Outside a partition nothing is kept: two pages asked one after the
/// other each get their own direction.
#[test]
fn test_the_direction_is_not_kept_past_its_partition() {
    let ltr = vec![make_span_text(0.0, 0.0, 10.0, 10.0, "left to right", 10.0)];
    let rtl = vec![make_span_text(
        0.0,
        0.0,
        10.0,
        10.0,
        "\u{5e9}\u{5dc}\u{5d5}\u{5dd}",
        10.0,
    )];
    assert!(!page_is_rtl_dominant(&ltr));
    assert!(page_is_rtl_dominant(&rtl));
    {
        let _scope = PageDirectionScope::enter();
        assert!(!page_is_rtl_dominant(&ltr));
        {
            let _inner = PageDirectionScope::enter();
            assert!(page_is_rtl_dominant(&rtl), "an inner partition has its own");
        }
        assert!(!page_is_rtl_dominant(&rtl), "the outer partition's direction is back");
    }
    assert!(page_is_rtl_dominant(&rtl));
}

/// The four rows of a two-sided page: labels from x = 72 on the left,
/// and on the right the `right` texts, each `width` wide and ending at
/// `end`, on the labels' baselines, at 10 pt.
fn two_sides(right: &[(&str, f32)], end: f32) -> (Vec<TextSpan>, Vec<usize>, Vec<usize>) {
    let mut spans = Vec::new();
    for k in 0..right.len() {
        let y = 700.0 - 16.0 * k as f32;
        // Labels as long as their text: they end where their widths do.
        let width = 90.0 + 25.0 * (k % 3) as f32;
        spans.push(make_span_text(72.0, y, width, 10.0, "a label of the row", 10.0));
    }
    for (k, (text, width)) in right.iter().enumerate() {
        let y = 700.0 - 16.0 * k as f32;
        spans.push(make_span_text(end - width, y, *width, 10.0, text, 10.0));
    }
    let n = right.len();
    ((spans), (0..n).collect(), (n..2 * n).collect())
}

/// Form field values on their labels' rows, each in a field 14 ems wide,
/// are a column of values: the field's box is not its value's width. A
/// `$` printed just before each field keeps it so; a label set close
/// before the field makes the stretch a line, no value.
#[test]
fn test_field_values_wider_than_a_value_are_a_column_of_values() {
    let field = |x: f32, y: f32, k: usize| {
        let mut s = make_span_text(x, y, 140.0, 10.0, "1,250", 10.0);
        s.sequence = crate::document::WIDGET_SPAN_SEQUENCE_BASE + k;
        s
    };
    let labels = ["Xxxx xx xxx xxxxxx", "Xxxxxx xxx", "Xxxxxxxxx xx xxx xxxxx"];
    let build = |before: Option<(&str, f32)>| {
        let mut spans = Vec::new();
        let mut right = Vec::new();
        for (k, l) in labels.iter().enumerate() {
            let y = 700.0 - 24.0 * k as f32;
            spans.push(make_span_text(72.0, y, 6.0 * l.len() as f32, 10.0, l, 10.0));
            if let Some((t, w)) = before {
                right.push(spans.len());
                spans.push(make_span_text(400.0 - w - 2.0, y, w, 10.0, t, 10.0));
            }
            right.push(spans.len());
            spans.push(field(400.0, y, k));
        }
        let left: Vec<usize> = (0..spans.len()).filter(|i| !right.contains(i)).collect();
        (spans, left, right)
    };
    let (spans, left, right) = build(None);
    assert!(is_a_column_of_values(&spans, &left, &right));
    let (spans, left, right) = build(Some(("$", 6.0)));
    assert!(is_a_column_of_values(&spans, &left, &right), "a `$` before each field");
    let (spans, left, right) = build(Some(("Xxxxxx xxxx:", 70.0)));
    assert!(!is_a_column_of_values(&spans, &left, &right), "a label close before");
}

/// Values of one width, right-aligned on the labels' rows, are a column of
/// values.
#[test]
fn test_right_aligned_values_on_the_labels_rows_are_a_column_of_values() {
    let (spans, left, right) =
        two_sides(&[("4,318.75", 39.0), ("4,402.10", 39.0), ("5,512.00", 39.0)], 540.0);
    assert!(is_a_column_of_values(&spans, &left, &right));
}

/// Two blocks of one width side by side, on one baseline grid, begin and
/// end at their edges on both sides: they are columns, not labels and
/// values.
#[test]
fn test_two_blocks_of_one_width_side_by_side_are_no_column_of_values() {
    let mut spans = Vec::new();
    for k in 0..3 {
        let y = 700.0 - 20.0 * k as f32;
        spans.push(make_span_text(10.0, y, 80.0, 12.0, "left", 12.0));
        spans.push(make_span_text(200.0, y, 80.0, 12.0, "right", 12.0));
    }
    assert!(!is_a_column_of_values(&spans, &[0, 2, 4], &[1, 3, 5]));
}

/// Labels of several widths set flush right before a colon, each with
/// its value across the cut on its baseline (one value wrapping onto a
/// line of its own), are a column of labels: the rows are read across.
/// Labels a gutter beside lines that begin at one edge, or lines of
/// prose a measure wide set flush right, are not; nor are labels most of
/// which have no value beside them.
/// A table's header band, each column's heading wrapped over lines of
/// its own column, is read heading by heading: a heading hyphenated at
/// its line end is followed by its own next line, not the next column's.
/// A band of one line of cells, or of lines across, is no stack of cells.
#[test]
fn test_a_tables_header_band_is_read_heading_by_heading() {
    let cell = |x: f32, y: f32, w: f32, t: &str| make_span_text(x, y, w, 8.0, t, 8.0);
    let spans = vec![
        cell(112.0, 666.7, 48.0, "Xxxxx Xxxxxx"),
        cell(183.0, 666.7, 48.0, "Xxxxx Xxxxxx"),
        cell(337.5, 666.7, 21.0, "Xxxxx"),
        cell(112.0, 656.7, 48.0, "Xxxxx Xxxxxxx"),
        cell(195.0, 656.7, 23.0, "Xxxxxx"),
        cell(334.0, 656.7, 27.0, "Xxxxxx"),
        cell(399.0, 656.7, 40.0, "Wrapped-"),
        cell(120.0, 646.7, 31.0, "Xxxxxxxx"),
        cell(192.0, 646.7, 30.0, "Xxxxxxx"),
        cell(331.0, 646.7, 34.0, "Xxxxxxxxxxx"),
        cell(409.0, 646.7, 19.0, "tail"),
        cell(124.0, 636.7, 23.0, "(1111)"),
        cell(195.0, 636.7, 23.0, "(1111)"),
        cell(336.0, 636.7, 23.0, "(1111)"),
        cell(407.0, 636.7, 23.0, "(1111)"),
    ];
    let band: Vec<usize> = (0..spans.len()).collect();
    let stacks = stacks_of_cells(&spans, &band).expect("stacks of cells");
    let order: Vec<&str> = stacks
        .iter()
        .flatten()
        .map(|&i| spans[i].text.as_str())
        .collect();
    let at = |t: &str| order.iter().position(|s| *s == t).unwrap();
    assert_eq!(at("Wrapped-") + 1, at("tail"), "{order:?}");
    assert!(at("Xxxxx") < at("Wrapped-"), "{order:?}");

    let one_line: Vec<TextSpan> = (0..6)
        .map(|k| cell(100.0 + 70.0 * k as f32, 666.7, 40.0, "Xxxxx"))
        .collect();
    let band: Vec<usize> = (0..one_line.len()).collect();
    assert!(stacks_of_cells(&one_line, &band).is_none(), "one line of cells");

    let lines: Vec<TextSpan> = (0..4)
        .map(|k| cell(72.0, 700.0 - 10.0 * k as f32, 400.0, "xxx xxxx xx xxxxx xx"))
        .collect();
    let band: Vec<usize> = (0..lines.len()).collect();
    assert!(stacks_of_cells(&lines, &band).is_none(), "lines across");
}

/// A header set to its foot — one-line headings on its last line,
/// wrapped ones reaching above — is read heading by heading left to
/// right, a title over it first.
#[test]
fn test_a_header_set_to_its_foot_is_read_left_to_right() {
    let cell = |x: f32, y: f32, w: f32, t: &str| make_span_text(x, y, w, 8.0, t, 8.0);
    let spans = vec![
        cell(150.0, 700.0, 200.0, "Title"),
        cell(200.0, 666.7, 40.0, "B1"),
        cell(200.0, 656.7, 40.0, "B2"),
        cell(400.0, 656.7, 40.0, "D1"),
        cell(100.0, 646.7, 40.0, "A1"),
        cell(200.0, 646.7, 40.0, "B3"),
        cell(300.0, 646.7, 40.0, "C1"),
        cell(400.0, 646.7, 40.0, "D2"),
        cell(100.0, 636.7, 40.0, "(1)"),
        cell(200.0, 636.7, 40.0, "(2)"),
        cell(300.0, 636.7, 40.0, "(3)"),
        cell(400.0, 636.7, 40.0, "(4)"),
    ];
    let band: Vec<usize> = (0..spans.len()).collect();
    let stacks = stacks_of_cells(&spans, &band).expect("stacks of cells");
    let order: Vec<&str> = stacks
        .iter()
        .flatten()
        .map(|&i| spans[i].text.as_str())
        .collect();
    assert_eq!(
        order,
        ["Title", "A1", "(1)", "B1", "B2", "B3", "(2)", "C1", "(3)", "D1", "D2", "(4)"]
    );
}

/// Telling a header band's stacks of cells pairs each run only with the
/// runs on the lines within reach below it, and a band past the most a
/// header holds is not paired at all: the pairs are counted, not timed.
#[test]
fn test_telling_stacks_of_cells_is_not_quadratic() {
    let run = |lines: usize, per_line: usize| {
        let mut spans = Vec::new();
        for k in 0..lines * per_line {
            let (line, cell) = (k / per_line, k % per_line);
            let x = 40.0 + 60.0 * cell as f32;
            spans.push(make_span_text(x, 700.0 - 10.0 * line as f32, 40.0, 8.0, "Xxx", 8.0));
        }
        let band: Vec<usize> = (0..spans.len()).collect();
        STACK_PAIRS.with(|c| c.set(0));
        let stacks = stacks_of_cells(&spans, &band);
        (STACK_PAIRS.with(|c| c.get()), stacks.is_some())
    };
    let (small, read) = run(40, 6);
    assert!(read, "six stacks of forty lines");
    let (large, _) = run(80, 6);
    // At most 2.4 times the work for twice the lines: linear growth
    // stays under it, quadratic (4 times) does not.
    assert!(5 * large <= 12 * small.max(1), "240 runs: {small} pairs, 480: {large}");
    let (huge, read) = run(2_000, 10);
    assert!(!read && huge == 0, "a band of 20k runs is no header: {huge} pairs");
}

#[test]
fn test_flush_right_labels_with_values_on_their_rows_are_a_column_of_labels() {
    let build = |labels: &[(&str, f32)], valued: usize| {
        let mut spans = Vec::new();
        let mut left = Vec::new();
        let mut right = Vec::new();
        for (k, &(l, w)) in labels.iter().enumerate() {
            let y = 700.0 - 26.0 * k as f32;
            left.push(spans.len());
            spans.push(make_span_text(189.0 - w, y, w, 12.0, l, 12.0));
            left.push(spans.len());
            spans.push(make_span_text(199.0, y, 4.0, 12.0, ":", 12.0));
            if k < valued {
                right.push(spans.len());
                spans.push(make_span_text(225.0, y, 80.0, 12.0, "Xxxx 12", 12.0));
            }
        }
        right.push(spans.len());
        spans.push(make_span_text(225.0, 700.0 - 13.0, 140.0, 12.0, "Xxxx xx 3", 12.0));
        (spans, left, right)
    };
    let labels = [
        ("Xxxxxxxx", 55.0),
        ("Xxxxx", 35.0),
        ("XX", 12.0),
        ("XXX Xxxxxxxxx", 94.0),
    ];
    let (spans, left, right) = build(&labels, 4);
    assert!(is_a_column_of_labels(&spans, &left, &right));
    let (spans, left, right) = build(&labels, 1);
    assert!(!is_a_column_of_labels(&spans, &left, &right), "labels with no values");
    let same = [("Xxxxxxxx", 55.0), ("Xxxxxxxx", 55.0), ("Xxxxxxxx", 55.0)];
    let (spans, left, right) = build(&same, 3);
    assert!(!is_a_column_of_labels(&spans, &left, &right), "lines begin at one edge");
    let prose = [
        ("a line of prose set flush right in the left column", 170.0),
        ("and another as long as the first one is set", 150.0),
        ("ending at the same right edge as the rest", 160.0),
    ];
    let (spans, left, right) = build(&prose, 3);
    assert!(!is_a_column_of_labels(&spans, &left, &right), "prose a measure wide");
    // Notes set smaller on the body's baselines are no values of it.
    let (mut spans, left, right) = build(&labels, 4);
    for &r in &right {
        spans[r].font_size = 7.0;
    }
    assert!(!is_a_column_of_labels(&spans, &left, &right), "smaller notes beside");
    // A form's labels set smaller than the values beside them.
    let (mut spans, left, right) = build(&labels, 4);
    for &l in &left {
        spans[l].font_size = 7.0;
    }
    assert!(is_a_column_of_labels(&spans, &left, &right), "smaller labels");
    // Notes set smaller in the margin, flush right against larger lines
    // of prose: no labels.
    let (mut spans, left, right) = build(&labels, 4);
    for &l in &left {
        spans[l].font_size = 7.0;
    }
    for &r in &right {
        spans[r].bbox.width = 300.0;
    }
    assert!(!is_a_column_of_labels(&spans, &left, &right), "sidenotes");
    // The same lines of prose set a word to a run.
    let (mut spans, left, mut right) = build(&labels, 4);
    for &l in &left {
        spans[l].font_size = 7.0;
    }
    for r in right.clone() {
        let (x, y) = (spans[r].bbox.x, spans[r].bbox.y);
        spans[r].bbox.width = 30.0;
        for w in 1..8 {
            right.push(spans.len());
            spans.push(make_span_text(x + 38.0 * w as f32, y, 30.0, 12.0, "xxxx", 12.0));
        }
    }
    assert!(!is_a_column_of_labels(&spans, &left, &right), "sidenotes, a word to a run");
}

/// Two columns of figures, each set flush right, are a table's columns: the
/// right one is no column of values to the left one's labels, though its
/// figures stand on the left one's rows.
#[test]
fn test_two_columns_of_figures_set_flush_right_are_no_labels_and_values() {
    let widths = [4.8, 14.4, 4.8, 14.4, 4.8, 9.6];
    let mut spans = Vec::new();
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for (k, &w) in widths.iter().enumerate() {
        let y = 500.0 - 17.0 * k as f32;
        left.push(spans.len());
        spans.push(make_span_text(287.4 - w, y, w, 8.0, "0", 8.0));
        let w2 = widths[(k + 1) % widths.len()];
        right.push(spans.len());
        spans.push(make_span_text(347.4 - w2, y, w2, 8.0, "0", 8.0));
    }
    // Text of the page's next column beside the table.
    for k in 0..8 {
        right.push(spans.len());
        spans.push(make_span_text(374.0, 501.0 - 12.0 * k as f32, 180.0, 9.0, "xxxx", 9.0));
    }
    assert!(!is_a_column_of_labels(&spans, &left, &right));
    // The same rows with values beginning at one edge after them: labels.
    for &r in &right[..widths.len()] {
        spans[r].bbox.x = 300.0;
    }
    assert!(is_a_column_of_labels(&spans, &left, &right));
    // Labels set flush right with amounts set flush right beside them,
    // the labels wider than the amounts: a form's labels and values.
    let mut spans = Vec::new();
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for (k, &(lw, vw)) in [(50.0, 39.0), (20.0, 25.0), (45.0, 25.0), (28.0, 39.0)]
        .iter()
        .enumerate()
    {
        let y = 500.0 - 14.0 * k as f32;
        left.push(spans.len());
        spans.push(make_span_text(200.0 - lw, y, lw, 10.0, "Xxxx:", 10.0));
        right.push(spans.len());
        spans.push(make_span_text(400.0 - vw, y, vw, 10.0, "1,234.00", 10.0));
    }
    assert!(is_a_column_of_labels(&spans, &left, &right), "amounts set flush right");
}

/// Flush-right lines of prose, a measure wide, are a column of their own.
#[test]
fn test_flush_right_lines_of_prose_are_no_column_of_values() {
    let (spans, left, right) = two_sides(
        &[
            ("a long line of the right column", 200.0),
            ("and another as long as the first", 190.0),
            ("ending at the same right edge", 180.0),
        ],
        540.0,
    );
    assert!(!is_a_column_of_values(&spans, &left, &right));
}

/// A page written right to left ends its lines at their right edges because
/// they begin there: its columns are cut as columns.
#[test]
fn test_a_right_to_left_pages_short_lines_are_no_column_of_values() {
    let (mut spans, left, right) = two_sides(
        &[
            ("\u{5e9}\u{5dc}\u{5d5}\u{5dd}", 30.0),
            ("\u{5e2}\u{5d5}\u{5dc}\u{5dd}", 28.0),
        ],
        540.0,
    );
    for s in &mut spans[..left.len()] {
        s.text = "\u{5d1}\u{5e8}\u{5d5}\u{5da} \u{5d4}\u{5d1}\u{5d0}".to_string();
    }
    assert!(!is_a_column_of_values(&spans, &left, &right));
}

/// Short items set from one left edge end wherever their width puts them:
/// they are no column of values.
#[test]
fn test_short_items_from_one_left_edge_are_no_column_of_values() {
    let mut spans = Vec::new();
    for (k, w) in [20.0f32, 45.0, 31.0].iter().enumerate() {
        let y = 700.0 - 16.0 * k as f32;
        spans.push(make_span_text(72.0, y, 120.0, 10.0, "a label of the row", 10.0));
        spans.push(make_span_text(400.0, y, *w, 10.0, "item", 10.0));
    }
    assert!(!is_a_column_of_values(&spans, &[0, 2, 4], &[1, 3, 5]));
}

/// Two columns of prose: the text right of the gutter is lines of
/// words, none of which a rail of flush-right entries can hold, so no
/// cut asks for a rail.
#[test]
fn test_a_column_cut_through_prose_looks_for_no_rail() {
    use crate::pipeline::reading_order::{ReadingOrderContext, ReadingOrderStrategy};
    let mut spans: Vec<TextSpan> = Vec::new();
    for k in 0..30 {
        let y = 700.0 - 14.0 * k as f32;
        spans.push(make_span_text(72.0, y, 220.0, 10.0, "words of the left column line", 10.0));
        spans.push(make_span_text(320.0, y, 220.0, 10.0, "words of the right column line", 10.0));
    }
    let n = spans.len();
    crate::work::reset();
    let ordered = XYCutStrategy::new()
        .apply(spans, &ReadingOrderContext::new())
        .expect("order");
    assert_eq!(ordered.len(), n);
    assert_eq!(
        crate::work::count(crate::work::Work::RailSearches),
        0,
        "rails looked for beside a column of prose"
    );
}

/// Two columns of prose lines in one size.
fn two_column_prose(lines: usize) -> Vec<TextSpan> {
    let mut spans = Vec::new();
    for k in 0..lines {
        let y = 720.0 - 13.0 * k as f32;
        spans.push(make_span_text(60.0, y, 200.0, 10.0, &format!("left column words {k}"), 10.0));
        spans.push(make_span_text(320.0, y, 200.0, 10.0, &format!("right column words {k}"), 10.0));
    }
    spans
}

/// A node's column tests read its runs by line: the table is built once
/// for the node, not once by each test.
#[test]
fn test_each_node_builds_its_table_of_lines_once() {
    use crate::pipeline::reading_order::{ReadingOrderContext, ReadingOrderStrategy};
    crate::work::reset();
    let _ = XYCutStrategy::new().apply(two_column_prose(40), &ReadingOrderContext::new());
    let nodes = crate::work::count(crate::work::Work::PartitionNodes);
    let tables = crate::work::count(crate::work::Work::LineTablesBuilt);
    assert!(nodes > 0);
    assert!(tables <= nodes, "{tables} tables of lines for {nodes} nodes");
}

/// A run's precomputed row key orders as the row comparison does, for
/// every rotation and baseline: right angles and just past them, angles
/// that are no number, baselines on a band's edge, and baselines that are
/// no number or endless.
#[test]
fn test_precomputed_row_keys_order_as_the_row_comparison() {
    use crate::foundation::helpers::RowBandKey;
    let rots = [
        0.0f32,
        0.4,
        89.6,
        90.0,
        180.0,
        270.4,
        359.8,
        -90.0,
        45.0,
        f32::NAN,
    ];
    let ys = [
        0.0f32,
        -0.0,
        1.5,
        4.5,
        -1.5,
        3.0,
        700.0,
        700.4,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let xs = [0.0f32, 10.0, f32::NAN];
    let mut keys = Vec::new();
    for &r in &rots {
        for &y in &ys {
            for &x in &xs {
                keys.push((r, y, x));
            }
        }
    }
    for &(ar, ay, ax) in &keys {
        for &(br, by, bx) in &keys {
            assert_eq!(
                RowBandKey::of(ar, ay, ax).cmp(&RowBandKey::of(br, by, bx)),
                crate::utils::row_band_then_x_axis(ar, ay, ax, br, by, bx),
                "({ar}, {ay}, {ax}) against ({br}, {by}, {bx})"
            );
        }
    }
}

/// Runs ordered through the XY-cut's groups of positions, moved into the
/// order each first appears in, come out as `apply` orders them: pages
/// with headings (ordered through runs standing for each heading), runs
/// at one place, and columns.
#[test]
fn test_runs_ordered_by_their_index_groups_come_out_as_apply_orders_them() {
    use crate::pipeline::reading_order::{ReadingOrderContext, ReadingOrderStrategy};
    let mut seed = 0x2f3c_9e7a_51d4_b086u64;
    let mut next = move |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    for page in 0..150 {
        let mut spans: Vec<TextSpan> = Vec::new();
        for line in 0..(8 + next(25) as usize) {
            let y = 720.0 - 13.0 * line as f32;
            for c in 0..(1 + next(2) as usize) {
                let x = 60.0 + 260.0 * c as f32;
                match next(8) {
                    // A heading of two lines, in a larger size.
                    0 => {
                        spans.push(make_span_text(x, y, 180.0, 16.0, "A Heading Over", 16.0));
                        spans.push(make_span_text(
                            x,
                            y - 18.0,
                            150.0,
                            16.0,
                            "Two Lines Here",
                            16.0,
                        ));
                    },
                    // A run drawn twice at one place.
                    1 => {
                        spans.push(make_span_text(x, y, 120.0, 10.0, "drawn twice", 10.0));
                        spans.push(make_span_text(x, y, 120.0, 10.0, "drawn twice", 10.0));
                    },
                    _ => spans.push(make_span_text(
                        x,
                        y,
                        200.0,
                        10.0,
                        &format!("words of line {line}"),
                        10.0,
                    )),
                }
            }
        }
        let applied: Vec<String> = XYCutStrategy::new()
            .apply(spans.clone(), &ReadingOrderContext::new())
            .expect("order")
            .iter()
            .map(|o| format!("{:?}|{}|{}", o.span.text, o.span.bbox.x, o.span.bbox.y))
            .collect();
        let groups = XYCutStrategy::new().order_index_groups(&spans, true);
        let mut placed = vec![false; spans.len()];
        let mut grouped: Vec<String> = Vec::new();
        for &i in groups.iter().flatten() {
            if !placed[i] {
                placed[i] = true;
                let s = &spans[i];
                grouped.push(format!("{:?}|{}|{}", s.text, s.bbox.x, s.bbox.y));
            }
        }
        assert_eq!(grouped, applied, "page {page}: the orders differ");
    }
}

/// A leaf's sort works out each run's writing-axis quadrant once, not
/// once in every comparison.
#[test]
fn test_a_leaf_sort_works_out_each_quadrant_once() {
    let spans = two_column_prose(60);
    let idx: Vec<usize> = (0..spans.len()).collect();
    crate::work::reset();
    let _ = XYCutStrategy::new().sort_indices(&spans, &idx);
    let keys = crate::work::count(crate::work::Work::QuadrantKeys);
    assert!(keys <= spans.len(), "{keys} quadrants worked out for {} runs", spans.len());
}

/// A column cut measures the body size of its node once.
#[test]
fn test_a_column_cut_measures_the_body_size_once() {
    use crate::pipeline::reading_order::{ReadingOrderContext, ReadingOrderStrategy};
    crate::work::reset();
    let _ = XYCutStrategy::new().apply(two_column_prose(40), &ReadingOrderContext::new());
    let cuts = crate::work::count(crate::work::Work::ColumnCuts);
    let scans = crate::work::count(crate::work::Work::BodySizeScans);
    assert!(cuts > 0, "the page is cut into columns");
    assert!(scans <= cuts, "{scans} body-size scans for {cuts} column cuts");
}

/// Pages of prose columns, contents lists (titles, leaders of dots and
/// page numbers set flush right) and short labels, ordered with the rail
/// looked for once per node behind a precheck, are ordered as with a
/// search at every cut.
#[test]
fn test_pages_ordered_with_one_rail_search_per_node_are_ordered_as_before() {
    use crate::pipeline::reading_order::{ReadingOrderContext, ReadingOrderStrategy};
    let mut seed = 0x5851_f42d_4c95_7f2du64;
    let mut next = move |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    for page in 0..200 {
        let mut spans: Vec<TextSpan> = Vec::new();
        let lines = 6 + next(30) as usize;
        let columns = 1 + next(3) as usize;
        for line in 0..lines {
            let y = 720.0 - 13.0 * line as f32;
            for c in 0..columns {
                let x0 = 60.0 + 180.0 * c as f32 + [0.0, 0.0, 3.0][next(3) as usize];
                match next(6) {
                    // A contents entry: a title, a leader, a number flush right.
                    0 | 1 => {
                        let right = x0 + 160.0;
                        spans.push(make_span_text(
                            x0,
                            y,
                            100.0 + next(20) as f32,
                            10.0,
                            "a title of the entry",
                            10.0,
                        ));
                        if next(2) == 0 {
                            spans.push(make_span_text(x0 + 125.0, y, 20.0, 10.0, ". . . .", 10.0));
                        }
                        let w = [8.0, 12.0, 16.0][next(3) as usize];
                        spans.push(make_span_text(
                            right - w,
                            y,
                            w,
                            10.0,
                            &format!("{}", 3 + line),
                            10.0,
                        ));
                    },
                    // A short label.
                    2 => spans.push(make_span_text(x0, y, 30.0, 10.0, "label", 10.0)),
                    // A line of prose.
                    _ => spans.push(make_span_text(
                        x0,
                        y,
                        150.0,
                        10.0,
                        "words of a line of prose here",
                        10.0,
                    )),
                }
            }
        }
        let ordered = |spans: Vec<TextSpan>| -> Vec<String> {
            XYCutStrategy::new()
                .apply(spans, &ReadingOrderContext::new())
                .expect("order")
                .iter()
                .map(|s| format!("{:?}|{}|{}", s.span.text, s.span.bbox.x, s.span.bbox.y))
                .collect()
        };
        let with = ordered(spans.clone());
        RAIL_SEARCH_EVERY_CUT.with(|c| c.set(true));
        let without = ordered(spans);
        RAIL_SEARCH_EVERY_CUT.with(|c| c.set(false));
        assert_eq!(with, without, "page {page}: the order differs");
    }
}

/// Ordering a page snaps each set of its runs to rows once. The heading
/// search snaps every run of the page, and the partition, given the same
/// runs, snapped them all again for its sort; the second answer is the
/// first.
#[test]
fn test_ordering_a_page_snaps_its_runs_to_rows_once() {
    let spans: Vec<TextSpan> = (0..12)
        .map(|k| {
            // Set solid, a line's box into the one above: such rows are
            // searched for.
            let y = 700.0 - 9.9 * k as f32;
            make_span_text(72.0, y, 400.0, 10.0, "a line of the body text", 10.0)
        })
        .collect();
    let n = spans.len();
    let context = ReadingOrderContext::new();
    let _ = crate::utils::snap_probe::take_snapped();
    let ordered = XYCutStrategy::new().apply(spans, &context).expect("order");
    assert_eq!(ordered.len(), n);
    let snapped = crate::utils::snap_probe::take_snapped();
    let whole = snapped.iter().filter(|&&k| k == n).count();
    assert_eq!(whole, 1, "the whole page snapped {whole} times: {snapped:?}");
}

/// Pages of body text, bold runs, larger runs and wrapped headings,
/// generated from a seed: the heading search finds the runs reading
/// every row finds.
#[test]
fn test_the_heading_search_finds_the_runs_that_reading_every_row_finds() {
    let mut r: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = move || {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        r
    };
    let mut found = 0;
    for _ in 0..300 {
        let mut spans = Vec::new();
        for _ in 0..(2 + next() % 40) {
            let size = [10.0f32, 10.0, 10.0, 12.0, 14.0, 14.3, 18.0][(next() % 7) as usize];
            let x = 40.0 + (next() % 12) as f32 * 2.5 + 260.0 * (next() % 2) as f32;
            let y = 700.0 - (next() % 30) as f32 * 0.6 * size;
            let w = 30.0 + (next() % 300) as f32;
            let mut s = make_span_text(x, y, w, size, "Heading words", size);
            if next() % 3 == 0 {
                s.font_weight = crate::layout::FontWeight::Bold;
            }
            spans.push(s);
        }
        let strategy = XYCutStrategy::new();
        let quick: Vec<Vec<usize>> = strategy
            .heading_runs(&spans, true)
            .into_iter()
            .map(|h| h.span_indices)
            .collect();
        let every_row: Vec<Vec<usize>> = strategy
            .heading_runs(&spans, false)
            .into_iter()
            .map(|h| h.span_indices)
            .collect();
        assert_eq!(quick, every_row);
        found += every_row.len();
    }
    assert!(found > 20, "the pages hold wrapped headings: {found}");
}

/// The ordered spans are the spans of the XY-cut's order, moved there:
/// each keeps its own text buffer.
#[test]
fn test_ordering_spans_moves_them_into_the_order_apply_gives() {
    for tails in [true, false] {
        let mut spans = Vec::new();
        for line in 0..15 {
            let y = 700.0 - 14.0 * line as f32;
            spans.push(make_span_text(300.0, y, 200.0, 10.0, &format!("right {line}"), 10.0));
            spans.push(make_span_text(72.0, y, 200.0, 10.0, &format!("left {line}"), 10.0));
        }
        let strategy = XYCutStrategy::new();
        let want: Vec<String> = strategy
            .apply_with_tails(spans.clone(), tails)
            .unwrap()
            .into_iter()
            .map(|o| o.span.text)
            .collect();
        let buffers: std::collections::HashSet<usize> =
            spans.iter().map(|s| s.text.as_ptr() as usize).collect();
        let got = strategy.order_spans(spans, tails);
        assert_eq!(got.iter().map(|s| s.text.clone()).collect::<Vec<_>>(), want);
        assert!(want[0].starts_with("left"), "{want:?}");
        assert!(got
            .iter()
            .all(|s| buffers.contains(&(s.text.as_ptr() as usize))));
    }
}

/// A wrapped heading is two heading-like runs of one size and weight,
/// one under the other. On a page with no such pair the search finds no
/// heading without snapping the page's runs to rows.
#[test]
fn test_a_page_without_two_heading_like_runs_in_reach_snaps_no_rows_for_headings() {
    let mut spans = Vec::new();
    for column in 0..2 {
        for line in 0..20 {
            let y = 700.0 - 14.0 * line as f32;
            let x = 72.0 + 260.0 * column as f32;
            spans.push(make_span_text(x, y, 220.0, 10.0, "a line of the body text", 10.0));
        }
    }
    // A one-line bold title over the columns, and a larger run far below.
    let mut title = make_span_text(72.0, 740.0, 300.0, 16.0, "A Title On One Line", 16.0);
    title.font_weight = crate::layout::FontWeight::Bold;
    spans.push(title);
    spans.push(make_span_text(400.0, 300.0, 40.0, 14.0, "Note", 14.0));
    let _ = crate::utils::snap_probe::take_snapped();
    let runs = XYCutStrategy::new().find_heading_runs(&spans);
    assert!(runs.is_empty(), "{} runs", runs.len());
    assert_eq!(crate::utils::snap_probe::take_snapped(), Vec::<usize>::new());
}

/// Whether a blanketing run shares its row asks each run's band once for a
/// cut, not once for each pair of runs.
#[test]
fn test_a_column_cut_finds_each_runs_band_once() {
    let spans = two_columns_with_full_measure_lines(0, 200);
    let indices: Vec<usize> = (0..spans.len()).collect();
    BAND_LOOKUPS.with(|n| n.set(0));
    let cut = XYCutStrategy::new().find_horizontal_split_indexed(&spans, &indices);
    assert!(cut.is_some(), "two columns");
    let lookups = BAND_LOOKUPS.with(std::cell::Cell::get);
    assert!(lookups <= 8 * spans.len(), "{lookups} for {} runs", spans.len());
}

/// Whether a cut lies between lines of one paragraph asks first that no
/// text reach past the paragraph's measure. Runs of one word each mostly
/// do, which takes no rows to see.
#[test]
fn test_a_cut_through_runs_past_any_measure_is_refused_without_snapping_rows() {
    let mut spans = Vec::new();
    for line in 0..8 {
        let y = 700.0 - 14.0 * line as f32;
        for word in 0..6 {
            spans.push(make_span_text(72.0 + 60.0 * word as f32, y, 50.0, 10.0, "word", 10.0));
        }
    }
    let indices: Vec<usize> = (0..spans.len()).collect();
    let (above, below) = indices.split_at(24);
    let _ = crate::utils::snap_probe::take_snapped();
    assert!(!cut_runs_between_lines_of_one_paragraph(&spans, &indices, above, below));
    assert_eq!(crate::utils::snap_probe::take_snapped(), Vec::<usize>::new());
}

/// Lines of one paragraph, set as one run each, still need the rows to
/// say so, and are the lines of one paragraph.
#[test]
fn test_a_cut_between_whole_lines_of_one_paragraph_is_still_recognised() {
    let spans: Vec<TextSpan> = (0..8)
        .map(|line| {
            make_span_text(72.0, 700.0 - 14.0 * line as f32, 400.0, 10.0, "a whole line", 10.0)
        })
        .collect();
    let indices: Vec<usize> = (0..spans.len()).collect();
    let (above, below) = indices.split_at(4);
    assert!(cut_runs_between_lines_of_one_paragraph(&spans, &indices, above, below));
}

/// The sorted count agrees with counting one by one, for values on each
/// other's edge, signed zeros, repeats and values that cannot be ordered.
#[test]
fn test_counts_within_agree_with_counting_one_by_one() {
    let by_hand = |values: &[f32], reach: f32| -> Vec<usize> {
        values
            .iter()
            .map(|&value| {
                values
                    .iter()
                    .filter(|&&v| (v - value).abs() <= reach)
                    .count()
            })
            .collect()
    };
    let mut state = 11u64;
    for case in 0..400 {
        let mut values = Vec::new();
        for _ in 0..40 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let unit = ((state >> 40) as f32) / ((1u64 << 24) as f32);
            values.push(match case % 4 {
                0 => unit * 600.0,
                1 => (unit * 40.0).round() * 2.5,
                2 => -300.0 + unit * 1e-3,
                _ => 1e7 * unit,
            });
        }
        values.push(0.0);
        values.push(-0.0);
        values.extend([f32::MIN_POSITIVE, -f32::MIN_POSITIVE, f32::MAX, -f32::MAX]);
        for reach in [-1.0, 0.0, f32::MIN_POSITIVE, 2.5, 10.0, 12.3456, f32::MAX] {
            assert_eq!(counts_within(&values, reach), by_hand(&values, reach));
        }
    }
    let odd = [1.0, f32::NAN, f32::INFINITY, 2.0];
    assert_eq!(counts_within(&odd, 5.0), by_hand(&odd, 5.0));
    assert_eq!(counts_within(&[1.0, 2.0], f32::NAN), by_hand(&[1.0, 2.0], f32::NAN));
}

/// Runs whose boxes do not overlap are told apart by their boxes; where a
/// run's ink ends is worked out for a line wide enough to ask how much of
/// the region it covers, not for every run.
#[test]
fn test_a_region_of_short_separate_runs_works_out_one_run_core() {
    let spans: Vec<TextSpan> = (0..12)
        .map(|k| {
            let width = if k == 0 { 400.0 } else { 100.0 };
            make_span_text(72.0, 700.0 - 14.0 * k as f32, width, 10.0, "a line", 10.0)
        })
        .collect();
    let indices: Vec<usize> = (0..spans.len()).collect();
    CORE_RIGHTS.with(|n| n.set(0));
    let _ = XYCutStrategy::new().is_single_column_region(&spans, &indices);
    assert_eq!(CORE_RIGHTS.with(std::cell::Cell::get), 1);
}

/// The shortcut for ASCII text counts as the whole rule does, for every
/// ASCII character, with and without its spaces.
#[test]
fn test_display_columns_of_ascii_text_agree_with_the_rule_for_every_character() {
    for byte in 0u8..=127 {
        let text = (byte as char).to_string();
        let glyph = usize::from(!(byte as char).is_whitespace());
        assert_eq!(display_columns_of(&text, false), glyph, "{byte:#x}");
        assert_eq!(display_columns_of(&text, true), 1, "{byte:#x}");
    }
}

/// A right-aligned strip of `14:` labels on the baselines of indented
/// statements is a strip of line labels; without partners on their
/// baselines, or beside prose, it is not.
#[test]
fn test_is_line_label_strip() {
    let label = |t: &str, y: f32| make_span_text(135.5, y, 10.0, 8.0, t, 8.0);
    let line = |t: &str, x: f32, y: f32| make_span_text(x, y, 60.0, 10.0, t, 10.0);
    let algorithm = vec![
        label("14:", 600.0),
        line("end for", 180.6, 600.0),
        label("15:", 588.0),
        line("end for", 165.6, 588.0),
        label("16:", 576.0),
        line("return M", 165.6, 576.0),
        label("17:", 564.0),
        line(" end procedure", 145.7, 564.0),
    ];
    let all: Vec<usize> = (0..algorithm.len()).collect();
    assert!(is_line_label_strip(&algorithm, &all, 155.0));

    // The same numbers with their lines a row off: not labels of lines.
    let mut shifted = algorithm.clone();
    for s in shifted.iter_mut().filter(|s| s.font_size == 10.0) {
        s.bbox.y -= 6.0;
    }
    assert!(!is_line_label_strip(&shifted, &all, 155.0));

    // A column of prose with a few numbered items is a column.
    let mut prose = algorithm.clone();
    prose.push(make_span_text(60.0, 552.0, 90.0, 10.0, "The procedure ends", 10.0));
    prose.push(make_span_text(60.0, 540.0, 90.0, 10.0, "when the loop ends.", 10.0));
    let all: Vec<usize> = (0..prose.len()).collect();
    assert!(!is_line_label_strip(&prose, &all, 155.0));
}

/// Like make_span but with realistic body-text density (~72 non-whitespace chars
/// at 12pt, matching a full Letter-width column). Used when is_single_column_region
/// must correctly identify a wide single-column page as not multi-column.
fn make_body_span(x: f32, y: f32, width: f32, height: f32) -> TextSpan {
    // 72 non-whitespace characters at 12pt → core_width = 72 × 5.4 = 388.8pt
    // which is 83% of a 468pt column — enough to pass the 80% dense check.
    let text = "abcdefghijklmnopqrstuvwxyz".repeat(3); // 78 non-whitespace chars
    make_span_text(x, y, width, height, &text, 12.0)
}

/// A stack of full lines is prose by the length of its lines in em, so
/// lines of twelve ideographs read as prose as lines of the same extent
/// in Latin letters do.
#[test]
fn test_prose_lines_are_measured_in_em_in_every_script() {
    let strategy = XYCutStrategy::default();
    for (text, width) in [
        ("\u{4ECA}\u{5929}\u{5929}\u{6C14}\u{5F88}\u{597D}\u{6211}\u{4EEC}\u{53BB}\u{516C}\u{56ED}\u{73A9}", 120.0),
        ("the line of the paragraph runs on", 120.0),
    ] {
        let spans: Vec<TextSpan> = (0..8)
            .map(|i| make_span_text(50.0, 700.0 - i as f32 * 14.0, width, 10.0, text, 10.0))
            .collect();
        let indices: Vec<usize> = (0..spans.len()).collect();
        assert!(
            matches!(strategy.classify_region_kind(&spans, &indices), RegionKind::Prose),
            "{text:?}"
        );
    }
}

/// The region body size clusters sizes within half a point of a cluster's
/// first size, the earliest cluster winning where two are near, and the
/// most characters winning overall; a page of many distinct sizes is
/// measured too.
#[test]
fn test_the_region_body_size_clusters_sizes_within_half_a_point() {
    let span = |size: f32, text: &str| make_span_text(0.0, 700.0, 50.0, size, text, size);
    // 10.0 anchors; 10.4 joins it; 10.6 is a new cluster (0.6 off 10.0);
    // 10.3 is near both and joins the earlier, 10.0.
    let spans = vec![
        span(10.0, "aaaa"),
        span(10.6, "bbbbbbb"),
        span(10.4, "cc"),
        span(10.3, "dd"),
    ];
    let all: Vec<usize> = (0..spans.len()).collect();
    assert_eq!(body_size(&spans, &all), Some(10.0));
    // Many distinct sizes, all half a point or more apart.
    let many: Vec<TextSpan> = (0..20_000)
        .map(|k| span(6.0 + k as f32 * 0.5, "x"))
        .collect();
    let idx: Vec<usize> = (0..many.len()).collect();
    // Every size is its own cluster of one character; the tie goes to the
    // cluster made last.
    assert_eq!(body_size(&many, &idx), Some(6.0 + 19_999.0 * 0.5));
}

#[test]
fn test_a_run_of_ideographs_is_estimated_by_its_display_columns() {
    // Ten ideographs at 10 pt are twenty columns: 0.45 em a column puts
    // the core 90 pt along, where ten Latin letters' is 45 pt along.
    let cjk = make_span_text(72.0, 700.0, 100.0, 10.0, "一丁丂七丄丅丆万丈三", 10.0);
    assert_eq!(core_right(&cjk, 0.45, false), 162.0);
    let latin = make_span_text(72.0, 700.0, 60.0, 10.0, "abcdefghij", 10.0);
    assert_eq!(core_right(&latin, 0.45, false), 117.0);
    // Never past the box.
    assert_eq!(core_right(&cjk, 1.0, false), 172.0);
}

#[test]
fn test_a_combining_mark_adds_nothing_to_a_runs_core() {
    let plain = make_span_text(0.0, 700.0, 40.0, 10.0, "ne ", 10.0);
    let marked = make_span_text(0.0, 700.0, 40.0, 10.0, "ne\u{301} ", 10.0);
    assert_eq!(core_right(&marked, 0.45, false), core_right(&plain, 0.45, false));
    assert_eq!(core_right(&plain, 0.45, false), 9.0);
    // The trailing space counts only where spaces are asked for.
    assert_eq!(core_right(&plain, 0.45, true), 13.5);
}

/// A listing's comments set at the ends of some of its lines are notes
/// of those lines, not a column; the right column of two prose columns
/// on shared baselines, its left column filling its measure, is not.
#[test]
fn test_comments_at_a_listings_line_ends_are_notes_of_its_lines() {
    let mut spans = Vec::new();
    for (k, w) in [60.0f32, 95.0, 40.0, 80.0, 30.0].iter().enumerate() {
        let y = 662.0 - 8.0 * k as f32;
        spans.push(make_span_text(63.0, y, 6.0, 7.0, &format!("{k}"), 7.0));
        spans.push(make_span_text(77.0, y, *w, 7.0, "let a value = the river;", 7.0));
    }
    let left: Vec<usize> = (0..spans.len()).collect();
    let note = |x: f32, y: f32, w: f32, t: &str| {
        let mut s = make_span_text(x, y, w, 7.0, t, 7.0);
        s.font_name = "NoteFace".to_string();
        s
    };
    spans.push(note(187.4, 662.0, 90.0, "a note on the line"));
    spans.push(note(187.4, 646.0, 70.0, "another note"));
    let right: Vec<usize> = (left.len()..spans.len()).collect();
    // The same notes set in the code's own face are a column.
    let mut same = spans.clone();
    for &i in &right {
        same[i].font_name = spans[0].font_name.clone();
    }
    assert!(!is_notes_at_line_ends(&same, &left, &right));
    assert!(is_notes_at_line_ends(&spans, &left, &right));

    let mut prose = Vec::new();
    for k in 0..6 {
        let y = 700.0 - 12.0 * k as f32;
        prose.push(make_span_text(72.0, y, 220.0, 10.0, "a left column line of prose", 10.0));
        prose.push(make_span_text(310.0, y, 220.0, 10.0, "a right column line of prose", 10.0));
    }
    let (l, r): (Vec<usize>, Vec<usize>) = (0..prose.len()).partition(|i| i % 2 == 0);
    assert!(!is_notes_at_line_ends(&prose, &l, &r));

    // A ragged left column (a list, a listing) beside a right column of
    // prose on its baselines, a row of it left empty at a paragraph's
    // end: the right column stands a gutter from the left one's fullest
    // lines, not past their ends, and is a column.
    let mut two = Vec::new();
    let widths = [220.0f32, 120.0, 200.0, 90.0, 214.0, 60.0, 180.0, 100.0];
    for (k, w) in widths.iter().enumerate() {
        two.push(make_span_text(
            72.0,
            700.0 - 12.0 * k as f32,
            *w,
            10.0,
            "an item of the list",
            10.0,
        ));
    }
    let l: Vec<usize> = (0..two.len()).collect();
    for k in [0usize, 1, 2, 4, 5, 6, 7] {
        two.push(make_span_text(
            310.0,
            700.0 - 12.0 * k as f32,
            220.0,
            10.0,
            "a line of prose",
            10.0,
        ));
    }
    let r: Vec<usize> = (l.len()..two.len()).collect();
    // In a face of its own: only the geometry refuses it.
    for &i in &r {
        two[i].font_name = "NoteFace".to_string();
    }
    assert!(!is_notes_at_line_ends(&two, &l, &r));

    // The same prose column four ems clear of the list's fullest lines:
    // it sets its lines to its measure, and is a column still.
    let mut wide = two[..l.len()].to_vec();
    for k in [0usize, 1, 2, 4, 5, 6, 7] {
        wide.push(make_span_text(
            332.0,
            700.0 - 12.0 * k as f32,
            220.0,
            10.0,
            "a line of prose",
            10.0,
        ));
    }
    let r: Vec<usize> = (l.len()..wide.len()).collect();
    // In a face of its own: only the geometry refuses it.
    for &i in &r {
        wide[i].font_name = "NoteFace".to_string();
    }
    assert!(!is_notes_at_line_ends(&wide, &l, &r));

    // Two ragged lists side by side, the right one a gutter from the
    // left one's fullest lines: the right list ends ragged as notes do,
    // but stands no clearer of the left lines than a gutter, and is a
    // column.
    let mut lists = two[..l.len()].to_vec();
    for (k, w) in [
        (0usize, 150.0f32),
        (1, 90.0),
        (2, 200.0),
        (4, 60.0),
        (5, 120.0),
        (6, 70.0),
        (7, 180.0),
    ] {
        lists.push(make_span_text(310.0, 700.0 - 12.0 * k as f32, w, 10.0, "an item", 10.0));
    }
    let r: Vec<usize> = (l.len()..lists.len()).collect();
    // In a face of its own: only the geometry refuses it.
    for &i in &r {
        lists[i].font_name = "NoteFace".to_string();
    }
    assert!(!is_notes_at_line_ends(&lists, &l, &r));

    // A list of short items, sixteen lines, beside a short block of
    // prose on its first seven baselines, in the page's one face: the
    // prose clears the short items by far more than a gutter, and is a
    // column still.
    let mut list = Vec::new();
    for k in 0..16 {
        let w = 40.0 + 10.0 * (k % 9) as f32;
        list.push(make_span_text(72.0, 700.0 - 12.0 * k as f32, w, 10.0, "an item", 10.0));
    }
    let l: Vec<usize> = (0..list.len()).collect();
    for k in 0..7 {
        list.push(make_span_text(
            310.0,
            700.0 - 12.0 * k as f32,
            220.0,
            10.0,
            "a line of prose",
            10.0,
        ));
    }
    let r: Vec<usize> = (l.len()..list.len()).collect();
    assert!(!is_notes_at_line_ends(&list, &l, &r));
}

/// A column cut that leaves a paragraph's indented first line on one
/// side and its second line, running back across the cut to the same
/// right edge, on the other parts the paragraph; a cut between two
/// columns whose lines end on edges of their own does not.
#[test]
fn test_a_cut_beside_an_indented_first_line_parts_the_paragraph() {
    let spans = vec![
        make_span_text(86.94, 378.91, 453.06, 9.96, "First line runs on", 9.96),
        make_span_text(72.0, 366.95, 468.0, 9.96, "second line runs on", 9.96),
        make_span_text(58.55, 700.0, 8.0, 7.97, "0", 7.97),
        make_span_text(320.0, 360.0, 220.0, 9.96, "a right column line", 9.96),
        make_span_text(72.0, 340.0, 220.0, 9.96, "a left column line", 9.96),
    ];
    // The cut at the first line's start: the second line on the left.
    assert!(splits_an_indented_first_line(&spans, &[1, 2], &[0]));
    // Two columns: the left line ends at 292, the right one at 540.
    assert!(!splits_an_indented_first_line(&spans, &[4, 2], &[3]));
    // A line under the right column's line that crosses the cut: it
    // ends on the same right edge but starts far more than an indent
    // back, so the right line is no indented first line of it; and one
    // that starts an indent back but ends past the right line's edge.
    let crossing = vec![
        make_span_text(320.0, 360.0, 220.0, 9.96, "a right column line", 9.96),
        make_span_text(72.0, 348.0, 468.0, 9.96, "a line across", 9.96),
    ];
    assert!(!splits_an_indented_first_line(&crossing, &[1], &[0]));
    let past = vec![
        crossing[0].clone(),
        make_span_text(300.0, 348.0, 260.0, 9.96, "x", 9.96),
    ];
    assert!(!splits_an_indented_first_line(&past, &[1], &[0]));
    let under = vec![
        crossing[0].clone(),
        make_span_text(300.0, 348.0, 240.0, 9.96, "x", 9.96),
    ];
    assert!(splits_an_indented_first_line(&under, &[1], &[0]));
}

/// A paragraph between two code listings, its first line indented
/// past the listings' line-number strip: the strip and the code beside it
/// leave a corridor down the page, and the paragraph's second and third
/// lines cross it. The indented first line ends where the second ends
/// and starts an em and a half in: it is the paragraph's first line, and
/// the paragraph is read whole, first line first.
#[test]
fn test_a_paragraphs_indented_first_line_is_read_before_its_second() {
    let mut spans = Vec::new();
    for k in 0..12 {
        let y = 700.0 - 10.0 * k as f32;
        if k % 2 == 0 {
            spans.push(make_span_text(58.55, y, 8.0, 7.97, &format!("{k}"), 7.97));
        }
        spans.push(make_span_text(92.0, y, 180.0, 7.97, "let a value = the river;", 7.97));
    }
    spans.push(make_span_text(
        86.94,
        378.91,
        453.06,
        9.96,
        "First line of the paragraph runs on to the right edge",
        9.96,
    ));
    spans.push(make_span_text(
        72.0,
        366.95,
        468.0,
        9.96,
        "second line of the paragraph runs on to the right edge",
        9.96,
    ));
    spans.push(make_span_text(72.0, 355.0, 68.9, 9.96, "third line.", 9.96));
    for k in 0..12 {
        let y = 320.0 - 10.0 * k as f32;
        if k % 2 == 0 {
            spans.push(make_span_text(62.79, y, 8.0, 7.97, &format!("{k}"), 7.97));
        }
        spans.push(make_span_text(93.0, y, 160.0, 7.97, "c a l l the field", 7.97));
    }
    let ordered = XYCutStrategy::new()
        .apply(spans, &ReadingOrderContext::new())
        .unwrap();
    let got: Vec<&str> = ordered.iter().map(|o| o.span.text.as_str()).collect();
    let at = |t: &str| got.iter().position(|g| g.starts_with(t)).unwrap();
    assert_eq!(at("second line"), at("First line") + 1, "{got:?}");
    assert_eq!(at("third line"), at("second line") + 1, "{got:?}");
}

/// Guard: a banner over two columns, its right column's first line
/// starting a column's width in, leaves the columns their cut.
#[test]
fn test_a_banner_over_two_columns_is_no_indented_first_line() {
    let mut spans = Vec::new();
    spans.push(make_span_text(
        72.0,
        720.0,
        468.0,
        12.0,
        "A banner across both columns of the page",
        12.0,
    ));
    for k in 0..20 {
        let y = 700.0 - 12.0 * k as f32;
        spans.push(make_span_text(72.0, y, 220.0, 10.0, &format!("left {k} the river runs"), 10.0));
        spans.push(make_span_text(
            320.0,
            y,
            220.0,
            10.0,
            &format!("right {k} the field lies"),
            10.0,
        ));
    }
    let ordered = XYCutStrategy::new()
        .apply(spans, &ReadingOrderContext::new())
        .unwrap();
    let got: Vec<&str> = ordered.iter().map(|o| o.span.text.as_str()).collect();
    let last_left = got.iter().rposition(|t| t.starts_with("left")).unwrap();
    let first_right = got.iter().position(|t| t.starts_with("right")).unwrap();
    assert!(last_left < first_right, "the columns are read one after the other: {got:?}");
}

fn make_span_text(x: f32, y: f32, width: f32, height: f32, text: &str, font_size: f32) -> TextSpan {
    use crate::layout::{Color, FontWeight};

    TextSpan {
        provenance: None,
        snap_shift: 0.0,
        drawn_parts: Vec::new(),
        past_pen: Vec::new(),
        text_rise: 0.0,
        artifact_type: None,
        text: text.to_string(),
        bbox: Rect::new(x, y, width, height),
        font_size,
        font_name: "Arial".to_string(),
        font_weight: FontWeight::Normal,
        is_italic: false,
        is_monospace: false,
        color: Color {
            r: 0.0,
            g: 0.0,
            b: 0.0,
        },
        mcid: None,
        mcid_scope: None,
        sequence: 0,
        bdc_seq: 0,
        split_boundary_before: false,
        offset_semantic: false,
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
fn test_single_column_no_split() {
    let strategy = XYCutStrategy::new();
    let spans = vec![
        make_span(10.0, 100.0, 50.0, 10.0), // Line 1
        make_span(10.0, 85.0, 50.0, 10.0),  // Line 2
        make_span(10.0, 70.0, 50.0, 10.0),  // Line 3
    ];

    let groups = strategy.partition_region(&spans);
    assert_eq!(groups.len(), 1); // No split for single column
    assert_eq!(groups[0].len(), 3);
}

/// Realistic A4/Letter single-column page: 60 lines of body text,
/// 14pt leading, one paragraph gap (30pt) mid-page. Only one body
/// column exists, so XY-Cut must return exactly one group and
/// preserve top-to-bottom reading order. A density-dip split at the
/// paragraph gap would fragment the page and non-monotonically
/// interleave paragraph contents.
#[test]
fn test_single_column_body_text_no_fragmentation() {
    let strategy = XYCutStrategy::new();
    // Simulate 60 lines of body text at x=72..540 (letter page, 1" margins).
    // Each line is a single span; line height 12pt, leading 14pt.
    let mut spans = Vec::new();
    let line_height = 12.0;
    let leading = 14.0;
    let left = 72.0;
    let right = 540.0;
    let width = right - left;
    let mut y = 720.0; // start near top of letter page
    for i in 0..60 {
        // Insert a paragraph gap in the middle (30pt, larger than min_valley_width=15pt)
        if i == 30 {
            y -= 30.0;
        }
        // Use realistic body text density (78 non-whitespace chars at 12pt) so
        // is_single_column_region correctly classifies the region as single-column.
        spans.push(make_body_span(left, y, width, line_height));
        y -= leading;
    }

    let groups = strategy.partition_region(&spans);
    assert_eq!(
        groups.len(),
        1,
        "single-column body text must not be split by XY-Cut (got {} groups)",
        groups.len()
    );
    assert_eq!(groups[0].len(), 60, "all 60 spans must be preserved");

    // Verify the group preserves monotonic top-to-bottom reading order
    // (each subsequent span's Y should be <= previous Y).
    let mut last_y = f32::MAX;
    for s in &groups[0] {
        assert!(
            s.bbox.top() <= last_y + 0.01,
            "reading order must be top-to-bottom: {} > {}",
            s.bbox.top(),
            last_y
        );
        last_y = s.bbox.top();
    }
}

/// After a vertical (row) split, the partition at higher Y (top of
/// page in PDF coords) must be processed first in reading order so
/// that header content appears before body content.
#[test]
fn test_vertical_split_preserves_top_to_bottom_order() {
    use crate::pipeline::reading_order::{ReadingOrderContext, ReadingOrderStrategy};

    let mut strategy = XYCutStrategy::new();
    strategy.min_spans_for_split = 2;

    // Header line at high Y (top of page in PDF coords).
    // Body block at lower Y values. Gap between them > min_valley_width.
    let make = |text: &str, x: f32, y: f32, w: f32| {
        let mut s = make_span(x, y, w, 12.0);
        s.text = text.to_string();
        s
    };
    // Two columns at y ∈ {200, 180, 160} (body), header at y=400.
    // Horizontal split will find the column gutter first; within each
    // column the header must still come out first in reading order.
    let spans = vec![
        make("HEADER LEFT", 50.0, 400.0, 200.0),
        make("HEADER RIGHT", 300.0, 400.0, 200.0),
        make("body-L1", 50.0, 200.0, 150.0),
        make("body-R1", 300.0, 200.0, 150.0),
        make("body-L2", 50.0, 180.0, 150.0),
        make("body-R2", 300.0, 180.0, 150.0),
    ];
    let context = ReadingOrderContext::new();
    let ordered = strategy.apply(spans, &context).unwrap();

    let texts: Vec<&str> = ordered.iter().map(|o| o.span.text.as_str()).collect();
    // First output must be from y=400 (header), not y=180 (body bottom).
    assert!(texts[0].contains("HEADER"), "expected HEADER first, got sequence {:?}", texts);
}

/// Build the span set that exposes the full-measure-line guard.
///
/// The region runs x 72..523 (451 pt wide). `include_body` adds
/// eleven justified body lines that span the whole measure; the short
/// fragments are present either way and are what create the density
/// valley, since the projection discards anything wider than 55% of the
/// region — which on a single-column page is every real body line.
fn full_measure_page(include_body: bool) -> Vec<TextSpan> {
    const LEFT: f32 = 72.0;
    const RIGHT: f32 = 523.0;
    const FS: f32 = 11.0;
    let mut spans = Vec::new();

    if include_body {
        // "word " × 18 + "end" = 93 characters, 18 of them spaces.
        // At 0.45 em the full count reaches the right margin
        // (72 + 93 × 4.95 = 532 pt, capped at the bbox) while the
        // non-whitespace count alone reaches only 443 pt — short of the
        // 512 pt bar. That difference is the whole defect.
        let prose = format!("{}end", "word ".repeat(18));
        let mut y = 600.0;
        for _ in 0..11 {
            spans.push(make_span_text(LEFT, y, RIGHT - LEFT, FS, &prose, FS));
            y -= 14.0;
        }
    }

    // Two clusters of short fragments with a 108 pt channel between them
    // at x 222..330. This is the relative density dip the valley test
    // accepts; it is not an empty corridor on a real page either.
    let mut y = 440.0;
    for _ in 0..6 {
        spans.push(make_span_text(LEFT, y, 150.0, FS, "left frag", FS));
        spans.push(make_span_text(330.0, y, RIGHT - 330.0, FS, "right frag", FS));
        y -= 14.0;
    }
    spans
}

/// A column gutter is a corridor the lines do not cross. When full-measure
/// body lines carry ink across the candidate cut, there is no gutter there
/// whatever the projection says, and the cut must be refused.
///
/// The guard for this already existed but estimated a span's ink width from
/// its *non-whitespace* character count. Inter-word spaces consume an
/// advance too, so justified prose measured about a ninth short and lines
/// that genuinely reached the right margin went uncounted.
#[test]
fn test_cut_crossed_by_full_measure_lines_is_refused() {
    let strategy = XYCutStrategy::new();
    let spans = full_measure_page(true);
    let indices: Vec<usize> = (0..spans.len()).collect();

    assert!(
        strategy
            .find_horizontal_split_indexed(&spans, &indices)
            .is_none(),
        "eleven body lines span the whole measure, so no column cut is legal"
    );
}

/// Counter-case, and the reason the test above is not vacuous: with the
/// full-measure lines removed the fragment geometry is unchanged, the same
/// valley is found, and the cut IS taken. So the assertion above turns on
/// the guard rather than on the valley never being detected at all.
#[test]
fn test_same_fragment_geometry_alone_is_still_cut() {
    let strategy = XYCutStrategy::new();
    let spans = full_measure_page(false);
    let indices: Vec<usize> = (0..spans.len()).collect();

    let split = strategy.find_horizontal_split_indexed(&spans, &indices);
    assert!(
        split.is_some(),
        "without the body lines this geometry is a genuine two-column split"
    );
    let (left, right) = split.unwrap();
    assert_eq!(left.len(), 6, "six fragments belong to the left column");
    assert_eq!(right.len(), 6, "six fragments belong to the right column");
}

/// A single column of mathematics: three rows of prose set one run per
/// word from x = 61 to about x = 530, and `equations` display equations
/// beneath them, each a body from x = 150 to 280, a condition whose start is
/// given by `condition_starts` (cycled), and a numeric label at x = 510.
/// Nothing but the prose's words lies between x = 300 and x = 350, so the
/// horizontal projection has a valley there — a word gap on the prose
/// rows, a tab on the equation rows.
/// A row of `n` word runs from `x0`, a 3 pt word space apart, the word
/// lengths cycling through 2..8 letters from `seed` so that no two rows
/// with different seeds put a word's start at the same x.
fn word_row(spans: &mut Vec<TextSpan>, x0: f32, y: f32, fs: f32, seed: usize, n: usize) {
    let mut x = x0;
    for i in 0..n {
        let len = 2 + (seed + i * 3) % 7;
        let word = "x".repeat(len);
        let width = len as f32 * 0.5 * fs;
        spans.push(make_span_text(x, y, width, fs, &word, fs));
        x += width + 3.0;
    }
}

fn maths_page(equations: usize, condition_starts: &[f32]) -> Vec<TextSpan> {
    const FS: f32 = 10.0;
    let mut spans = Vec::new();
    let mut y = 700.0;
    // Two rows of prose above the equations and one beneath, as a display
    // sits in its paragraph; twenty words each, 61 to about 530.
    for row in 0..2 {
        word_row(&mut spans, 61.0, y, FS, row, 20);
        y -= 12.0;
    }
    for i in 0..equations {
        spans.push(make_span_text(150.0, y, 130.0, FS, "f(z) = bz + d for all z in C", FS));
        let start = condition_starts[i % condition_starts.len()];
        spans.push(make_span_text(start, y, 60.0, FS, "for all d in D", FS));
        spans.push(make_span_text(510.0, y, 12.0, FS, "(1)", FS));
        y -= 12.0;
    }
    word_row(&mut spans, 61.0, y, FS, 2, 20);
    spans
}

/// The equation rows outvote the prose rows, but no quarter of the
/// divided rows begin their right-hand letters at one x — the
/// conditions are right-aligned to their labels and start wherever their
/// lengths put them — so there is no right column, and the prose across
/// the corridor refuses the cut.
#[test]
fn test_prose_across_a_corridor_no_column_begins_at_refuses_the_cut() {
    let strategy = XYCutStrategy::new();
    let spans = maths_page(
        9,
        &[
            352.0, 361.0, 370.0, 379.0, 388.0, 397.0, 406.0, 415.0, 424.0,
        ],
    );
    let indices: Vec<usize> = (0..spans.len()).collect();
    assert!(
        strategy
            .find_horizontal_split_indexed(&spans, &indices)
            .is_none(),
        "nine display equations do not make a second column of a single-column page"
    );
}

/// Counter-case, and why the test above turns on the edge: the same page
/// with every condition beginning at one x has a right column, the
/// prose rows are outvoted, and the cut is taken.
#[test]
fn test_conditions_that_begin_at_one_x_are_a_column() {
    let strategy = XYCutStrategy::new();
    let spans = maths_page(9, &[380.0]);
    let indices: Vec<usize> = (0..spans.len()).collect();
    assert!(
        strategy
            .find_horizontal_split_indexed(&spans, &indices)
            .is_some(),
        "nine conditions beginning at x = 380 are a column's edge"
    );
}

/// Three coincident starts among seventeen divided rows are chance, not
/// an edge: a column's lines begin at one x on a quarter of the rows at
/// least.
#[test]
fn test_three_coincident_starts_among_seventeen_rows_are_not_an_edge() {
    let strategy = XYCutStrategy::new();
    // Fourteen equations; the first three conditions share x = 380, the
    // other eleven start 9 pt apart.
    let starts = [
        380.0, 380.0, 380.0, 352.0, 361.0, 370.0, 389.0, 398.0, 407.0, 416.0, 425.0, 356.5, 365.5,
        374.5,
    ];
    let spans = maths_page(14, &starts);
    let indices: Vec<usize> = (0..spans.len()).collect();
    assert!(
        strategy
            .find_horizontal_split_indexed(&spans, &indices)
            .is_none(),
        "three of seventeen rows beginning at one x are not a column"
    );
}

/// Single-column page with a tall header band ("Title" or "Chapter
/// heading") at the top. XY-Cut may validly split the header from
/// the body (vertical Y-split) but must not further split the body
/// into per-paragraph chunks.
#[test]
fn test_single_column_with_header_at_most_two_groups() {
    let strategy = XYCutStrategy::new();
    let mut spans = Vec::new();

    // Tall header band
    spans.push(make_span(72.0, 750.0, 468.0, 24.0));

    // 40 lines of body text below, separated by a ~50pt gap
    let mut y = 670.0;
    for _ in 0..40 {
        spans.push(make_span(72.0, y, 468.0, 12.0));
        y -= 14.0;
    }

    let groups = strategy.partition_region(&spans);
    assert!(
        groups.len() <= 2,
        "single-column with header should produce at most 2 groups, got {}",
        groups.len()
    );
    let total: usize = groups.iter().map(|g| g.len()).sum();
    assert_eq!(total, 41);
}

#[test]
fn test_two_column_split() {
    let mut strategy = XYCutStrategy::new();
    strategy.min_spans_for_split = 2; // Lower threshold for testing

    let spans = vec![
        // Left column (x: 10-60)
        make_span(10.0, 100.0, 50.0, 10.0),
        make_span(10.0, 85.0, 50.0, 10.0),
        // Right column (x: 100-150) - wide gap of 40 points
        make_span(100.0, 100.0, 50.0, 10.0),
        make_span(100.0, 85.0, 50.0, 10.0),
    ];

    let groups = strategy.partition_region(&spans);
    // With wide gap and lower threshold, should split into 2 columns or keep as 1 group
    assert!(!groups.is_empty(), "Expected at least 1 group");
    // Verify all spans are preserved
    let total_spans: usize = groups.iter().map(|g| g.len()).sum();
    assert_eq!(total_spans, 4, "Expected all 4 spans to be preserved");
}

#[test]
fn test_three_column_layout() {
    let strategy = XYCutStrategy::new();
    // Realistic column widths (≥ 60 pt per column, ≥ 6 body chars at
    // 10 pt — find_horizontal_split rejects narrower splits since
    // body columns are never sliver-wide).
    let spans = vec![
        // Column 1 (x: 10-110, 100pt wide)
        make_span(10.0, 100.0, 100.0, 10.0),
        make_span(10.0, 85.0, 100.0, 10.0),
        // Column 2 (x: 180-280, 100pt wide; 70pt gutter)
        make_span(180.0, 100.0, 100.0, 10.0),
        make_span(180.0, 85.0, 100.0, 10.0),
        // Column 3 (x: 350-450, 100pt wide; 70pt gutter)
        make_span(350.0, 100.0, 100.0, 10.0),
        make_span(350.0, 85.0, 100.0, 10.0),
    ];

    let groups = strategy.partition_region(&spans);
    // Should recursively split into at least 2 groups
    assert!(groups.len() >= 2, "Expected at least 2 groups, got {}", groups.len());
}

#[test]
fn test_small_region_no_split() {
    let strategy = XYCutStrategy::new();
    let spans = vec![make_span(10.0, 100.0, 50.0, 10.0)];

    let groups = strategy.partition_region(&spans);
    assert_eq!(groups.len(), 1); // Single span region
    assert_eq!(groups[0].len(), 1);
}

#[test]
fn test_sort_order() {
    let strategy = XYCutStrategy::new();
    let spans = vec![
        make_span(100.0, 70.0, 50.0, 10.0),  // Lower right
        make_span(10.0, 100.0, 50.0, 10.0),  // Upper left
        make_span(100.0, 100.0, 50.0, 10.0), // Upper right
        make_span(10.0, 70.0, 50.0, 10.0),   // Lower left
    ];

    let sorted = strategy.sort_spans(&spans);

    // Expect: upper left, upper right, lower left, lower right
    assert_eq!(sorted[0].bbox.top(), 100.0); // Upper
    assert_eq!(sorted[0].bbox.left(), 10.0); // Left
    assert_eq!(sorted[1].bbox.top(), 100.0); // Upper
    assert_eq!(sorted[1].bbox.left(), 100.0); // Right
}

#[test]
fn test_horizontal_projection() {
    let strategy = XYCutStrategy::new();
    let spans = vec![
        make_span(10.0, 100.0, 30.0, 10.0),  // x: 10-40
        make_span(100.0, 100.0, 30.0, 10.0), // x: 100-130
    ];

    if let Some(profile) = strategy.horizontal_projection(&spans) {
        // Should have density peaks around x=25 and x=115
        assert!(!profile.density.is_empty());
        assert!(profile.density.len() >= 120); // Total width from 10 to 130 = 120

        // Gap is between local x=30 and x=90 (relative to x_min=10)
        // So in density array indices [30..90]
        let gap_start = 30;
        let gap_end = 90;
        if gap_end <= profile.density.len() {
            let gap_region = &profile.density[gap_start..gap_end];
            let gap_density: f32 = gap_region.iter().sum();
            assert!(gap_density < 1.0); // Gap should be mostly empty
        }
    }
}

#[test]
fn test_vertical_projection() {
    let strategy = XYCutStrategy::new();
    let spans = vec![
        make_span(10.0, 100.0, 50.0, 20.0), // y: 100-120
        make_span(10.0, 50.0, 50.0, 20.0),  // y: 50-70
    ];

    if let Some(profile) = strategy.vertical_projection(&spans) {
        // Should have density peaks around y=110 and y=60
        assert!(!profile.density.is_empty());
        // Large gap between 70 and 100
        assert!(profile.density.len() > 50);
    }
}

#[test]
fn test_narrow_gap_rejected() {
    let strategy = XYCutStrategy::new();
    let spans = vec![
        make_span(10.0, 100.0, 30.0, 10.0), // x: 10-40
        make_span(45.0, 100.0, 30.0, 10.0), // x: 45-75, gap: 5 points
    ];

    let groups = strategy.partition_region(&spans);
    // Gap is too narrow (< 15 points), should not split
    assert_eq!(groups.len(), 1);
}

/// Regression test for Bug 2: degenerate CTM places spans at ~100 trillion PDF points.
/// horizontal_projection_indexed must return None instead of attempting a
/// ~100-trillion-element vec allocation (which triggers handle_alloc_error → abort).
#[test]
fn test_degenerate_ctm_horizontal_projection_returns_none() {
    let strategy = XYCutStrategy::new();
    // Observed crash coordinate: 99_992_777_785_344 PDF points on a ~3968-point page.
    let degenerate_x: f32 = 99_992_777_785_344.0;
    let spans = vec![
        make_span(10.0, 100.0, 30.0, 10.0),
        make_span(degenerate_x, 100.0, 30.0, 10.0),
    ];

    // Must not panic or abort — projection should return None for oversized region.
    let result = strategy.horizontal_projection(&spans);
    assert!(
        result.is_none(),
        "expected None for projection spanning ~100 trillion points, got Some"
    );
}

/// Vertical projection must also return None for degenerate CTM y-coordinates.
#[test]
fn test_degenerate_ctm_vertical_projection_returns_none() {
    let strategy = XYCutStrategy::new();
    let degenerate_y: f32 = 99_992_777_785_344.0;
    let spans = vec![
        make_span(10.0, 100.0, 30.0, 10.0),
        make_span(10.0, degenerate_y, 30.0, 10.0),
    ];

    let result = strategy.vertical_projection(&spans);
    assert!(
        result.is_none(),
        "expected None for projection spanning ~100 trillion points, got Some"
    );
}

/// A CENTERED title/subtitle/byline block (each line
/// centered, scattered leftmost edges) must NOT be split into
/// per-word "columns". The centered "Quarterly Inventory Review"
/// title (3 large words at the same Y with wide gaps) plus centered
/// subtitle/byline previously aligned accidentally into fake columns,
/// scrambling reading order. The centered-block guard must keep the
/// whole block as ONE group so the title line stays intact.
#[test]
fn test_issue1_centered_title_block_not_split_into_columns() {
    let strat = XYCutStrategy::new();
    // Centered title (y=612, fs=28), subtitle (y=572), byline (y=532).
    // Leftmost edges scattered: 145 / 185 / 210 (centered, not columnar).
    let spans = vec![
        make_span_text(145.0, 612.0, 115.0, 28.0, "Quarterly", 28.0),
        make_span_text(300.0, 612.0, 115.0, 28.0, "Inventory", 28.0),
        make_span_text(430.0, 612.0, 92.0, 28.0, "Review", 28.0),
        make_span_text(185.0, 572.0, 40.0, 14.0, "Spring", 14.0),
        make_span_text(238.0, 572.0, 31.0, 14.0, "2025", 14.0),
        make_span_text(300.0, 572.0, 70.0, 14.0, "Distribution", 14.0),
        make_span_text(210.0, 532.0, 45.0, 10.0, "Northwind", 10.0),
        make_span_text(290.0, 532.0, 34.0, 10.0, "Traders", 10.0),
    ];
    let groups = strat.partition_region(&spans);
    assert_eq!(
        groups.len(),
        1,
        "centered title block must stay one group, got {} groups",
        groups.len()
    );
    // The three title words must appear in document order within the group.
    let g0: Vec<&str> = groups[0].iter().map(|s| s.text.as_str()).collect();
    let qi = g0.iter().position(|t| *t == "Quarterly").unwrap();
    let ii = g0.iter().position(|t| *t == "Inventory").unwrap();
    let ri = g0.iter().position(|t| *t == "Review").unwrap();
    assert!(qi < ii && ii < ri, "title words out of order: {:?}", g0);
}

/// XYCut must assign distinct group_id values to spans in different
/// spatial partitions so that converters can keep each column's content
/// contiguous instead of interleaving by Y-coordinate.
#[test]
fn test_xycut_group_id_two_column_layout() {
    use crate::pipeline::reading_order::{ReadingOrderContext, ReadingOrderStrategy};

    let mut strategy = XYCutStrategy::new();
    strategy.min_spans_for_split = 2; // lower threshold for small test

    // Left column (x=50-200) Right column (x=400-550)
    //   "Description" y=100 "Amount" y=100
    //   "Widget A" y=120 "$150.00" y=120
    //   "Widget B" y=140 "Discount" y=140
    //                                   "$25.00" y=160
    let make = |text: &str, x: f32, y: f32, w: f32| {
        let mut s = make_span(x, y, w, 12.0);
        s.text = text.to_string();
        s
    };
    let spans = vec![
        make("Description", 50.0, 100.0, 150.0),
        make("Amount", 400.0, 100.0, 150.0),
        make("Widget A", 50.0, 120.0, 150.0),
        make("$150.00", 400.0, 120.0, 150.0),
        make("Widget B", 50.0, 140.0, 150.0),
        make("Discount", 400.0, 140.0, 150.0),
        make("$25.00", 400.0, 160.0, 150.0),
    ];

    let context = ReadingOrderContext::new();
    let ordered = strategy.apply(spans, &context).unwrap();

    // Every span must have a group_id assigned.
    assert!(
        ordered.iter().all(|s| s.group_id.is_some()),
        "all spans should have group_id set by XYCut"
    );

    // Left-column spans must share one group_id, right-column another.
    let left_groups: Vec<usize> = ordered
        .iter()
        .filter(|s| s.span.bbox.left() < 300.0)
        .map(|s| s.group_id.unwrap())
        .collect();
    let right_groups: Vec<usize> = ordered
        .iter()
        .filter(|s| s.span.bbox.left() >= 300.0)
        .map(|s| s.group_id.unwrap())
        .collect();

    // Within each column, group_id must be the same.
    assert!(
        left_groups.windows(2).all(|w| w[0] == w[1]),
        "left column spans should share the same group_id: {:?}",
        left_groups
    );
    assert!(
        right_groups.windows(2).all(|w| w[0] == w[1]),
        "right column spans should share the same group_id: {:?}",
        right_groups
    );

    // The two columns must have different group_ids.
    assert_ne!(
        left_groups[0], right_groups[0],
        "left and right columns should have different group_ids"
    );

    // Verify reading order keeps each column contiguous: all left-column
    // spans should appear before (or after) all right-column spans.
    let left_orders: Vec<usize> = ordered
        .iter()
        .filter(|s| s.span.bbox.left() < 300.0)
        .map(|s| s.reading_order)
        .collect();
    let right_orders: Vec<usize> = ordered
        .iter()
        .filter(|s| s.span.bbox.left() >= 300.0)
        .map(|s| s.reading_order)
        .collect();
    let left_max = *left_orders.iter().max().unwrap();
    let right_min = *right_orders.iter().min().unwrap();
    let left_min = *left_orders.iter().min().unwrap();
    let right_max = *right_orders.iter().max().unwrap();
    // Either all left before all right, or all right before all left.
    assert!(
        left_max < right_min || right_max < left_min,
        "columns must be contiguous in reading order: left={:?} right={:?}",
        left_orders,
        right_orders
    );
}

/// Plain-text rendering must keep group_id-separated columns as
/// contiguous blocks, not interleave them by Y-coordinate.
#[test]
fn test_group_id_plain_text_no_interleave() {
    use crate::pipeline::converters::OutputConverter;
    use crate::pipeline::converters::PlainTextConverter;
    use crate::pipeline::reading_order::{ReadingOrderContext, ReadingOrderStrategy};
    use crate::pipeline::TextPipelineConfig;

    let mut strategy = XYCutStrategy::new();
    strategy.min_spans_for_split = 2;

    let make = |text: &str, x: f32, y: f32, w: f32| {
        let mut s = make_span(x, y, w, 12.0);
        s.text = text.to_string();
        s
    };
    let spans = vec![
        make("Description", 50.0, 100.0, 150.0),
        make("Amount", 400.0, 100.0, 150.0),
        make("Widget A", 50.0, 120.0, 150.0),
        make("$150.00", 400.0, 120.0, 150.0),
        make("Widget B", 50.0, 140.0, 150.0),
        make("Discount", 400.0, 140.0, 150.0),
        make("$25.00", 400.0, 160.0, 150.0),
    ];

    let context = ReadingOrderContext::new();
    let ordered = strategy.apply(spans, &context).unwrap();

    let converter = PlainTextConverter::new();
    let config = TextPipelineConfig::default();
    let text = converter.convert(&ordered, &config).unwrap();

    // With Y-position-based merging, same-Y spans from left and right columns
    // are placed on the same line. This produces better label-value pairing:
    // "Description Amount" on one line, "Widget A $150.00" on the next.
    assert!(text.contains("Description"), "missing Description:\n{text}");
    assert!(text.contains("Amount"), "missing Amount:\n{text}");
    assert!(text.contains("Widget A"), "missing Widget A:\n{text}");
    assert!(text.contains("$150.00"), "missing $150.00:\n{text}");

    // Same-Y spans should be on the same line
    for line in text.lines() {
        if line.contains("Description") {
            assert!(
                line.contains("Amount"),
                "Description and Amount should be on same line:\n{text}"
            );
        }
    }
}

/// Builder for a bold heading span at a given font size. Used by the
/// fix-543 tests to construct the "bold/large-font run spanning ≥ 2
/// lines" shape the pre-partition heading lock must catch.
fn make_bold_span(x: f32, y: f32, width: f32, text: &str, font_size: f32) -> TextSpan {
    use crate::layout::FontWeight;
    let mut s = make_span_text(x, y, width, font_size, text, font_size);
    s.font_weight = FontWeight::Bold;
    s
}

/// fix-543 unit: `find_heading_runs` must detect a 2-line bold
/// heading whose wrapped tail line sits below the first line with
/// matching X-extent. Single-line bold spans or paragraph-gap
/// shapes must NOT be returned.
#[test]
fn find_heading_runs_detects_2_line_bold_heading() {
    let strategy = XYCutStrategy::new();

    // Body baseline (12pt regular) — establishes the median.
    let mut spans = Vec::new();
    let body_left = 72.0;
    let body_width = 200.0;
    let mut y = 720.0;
    for _ in 0..10 {
        spans.push(make_body_span(body_left, y, body_width, 12.0));
        y -= 14.0;
    }

    // 2-line bold heading at 14pt, same left margin, adjacent lines.
    spans.push(make_bold_span(body_left, 500.0, 180.0, "2.3 Performance and", 14.0));
    spans.push(make_bold_span(
        body_left,
        484.0,
        180.0,
        "Advantages of Vari-linear Network",
        14.0,
    ));

    let runs = strategy.find_heading_runs(&spans);
    assert_eq!(runs.len(), 1, "expected exactly one heading run, got {runs:?}");
    assert_eq!(runs[0].span_indices.len(), 2, "expected the run to cover both heading lines");

    // A LONE bold span (no second line) must NOT be locked: that
    // case is a single-line heading that XY-cut already handles.
    let mut spans_single = vec![make_body_span(body_left, 720.0, body_width, 12.0); 5];
    spans_single.push(make_bold_span(body_left, 500.0, 180.0, "Lone Heading", 14.0));
    let runs_single = strategy.find_heading_runs(&spans_single);
    assert!(runs_single.is_empty(), "single-line bold runs must not produce a HeadingRun");
}

/// Two segments of one heading line a word space apart are one line of the
/// run; a bold run in the next column on the same row is not gathered
/// with them, however its row sorts.
#[test]
fn test_a_heading_run_does_not_cross_to_the_next_column_on_a_shared_row() {
    let strategy = XYCutStrategy::new();
    let body = |y: f32| make_body_span(72.0, y, 200.0, 11.0);
    let mut spans: Vec<TextSpan> = (0..6).map(|k| body(600.0 - 14.0 * k as f32)).collect();
    // A bold line in two segments a word space apart, then a second line
    // flush with the second segment.
    spans.push(make_bold_span(72.0, 700.0, 80.0, "Part one", 14.0));
    spans.push(make_bold_span(158.0, 700.0, 80.0, "part two", 14.0));
    spans.push(make_bold_span(158.0, 684.0, 120.0, "second line", 14.0));
    let runs = strategy.find_heading_runs(&spans);
    assert_eq!(runs.len(), 1, "{runs:?}");
    assert_eq!(runs[0].span_indices.len(), 3);

    // A bold line of the right column on the left bold line's row, and
    // the right column's second line below it.
    let mut spans: Vec<TextSpan> = (0..6).map(|k| body(600.0 - 14.0 * k as f32)).collect();
    spans.push(make_bold_span(72.0, 700.0, 120.0, "Left head", 14.0));
    spans.push(make_bold_span(340.0, 700.0, 120.0, "Right head", 14.0));
    spans.push(make_bold_span(340.0, 684.0, 120.0, "right second", 14.0));
    let runs = strategy.find_heading_runs(&spans);
    assert_eq!(runs.len(), 1, "{runs:?}");
    assert!(
        runs[0]
            .span_indices
            .iter()
            .all(|&i| spans[i].bbox.left() > 300.0),
        "the left column's heading was gathered with the right's: {runs:?}"
    );
}

/// A section number and its title a quad apart are one heading line.
#[test]
fn test_a_numbered_heading_with_a_quad_between_number_and_title_stays_one_line() {
    let strategy = XYCutStrategy::new();
    let body = |y: f32| make_body_span(72.0, y, 200.0, 11.0);
    let mut spans: Vec<TextSpan> = (0..6).map(|k| body(600.0 - 14.0 * k as f32)).collect();
    // "3.1" 20 pt wide, then 14 pt (one em at 14 pt) before the title.
    spans.push(make_bold_span(72.0, 700.0, 20.0, "3.1", 14.0));
    spans.push(make_bold_span(106.0, 700.0, 150.0, "Heading text", 14.0));
    spans.push(make_bold_span(106.0, 684.0, 120.0, "second line", 14.0));
    let runs = strategy.find_heading_runs(&spans);
    assert_eq!(runs.len(), 1, "{runs:?}");
    assert_eq!(runs[0].span_indices.len(), 3);
}

/// One heading line whose word baselines drift: an OCR layer
/// sets each word of a 20 pt title line on its own fitted baseline,
/// rising 2 pt across six words. Sorted by exact top and folded a
/// word at a time, the six words made one "wrapped" heading run whose
/// tops rounded to three distinct lines, and the run kept the y-descending
/// order it was gathered in — the line came out right to left. A
/// heading run is lines of a row grid, and its words read in row order.
#[test]
fn test_a_heading_line_with_drifting_word_baselines_reads_left_to_right() {
    let strategy = XYCutStrategy::new();
    let mut spans = Vec::new();
    let mut y = 720.0;
    for _ in 0..10 {
        spans.push(make_body_span(72.0, y, 400.0, 12.0));
        y -= 14.0;
    }
    let words = ["Major", "General", "Commanding", "First", "Corps", "Army"];
    let xs = [60.0, 130.0, 220.0, 360.0, 430.0, 510.0];
    let widths = [60.0, 80.0, 130.0, 60.0, 70.0, 70.0];
    for k in 0..6 {
        let y = 300.0 + 0.4 * k as f32;
        spans.push(make_span_text(xs[k], y, widths[k], 20.0, words[k], 20.0));
    }

    let ordered = strategy.apply(spans, &ReadingOrderContext::new()).unwrap();
    let line: Vec<&str> = ordered
        .iter()
        .filter(|o| o.span.font_size == 20.0)
        .map(|o| o.span.text.as_str())
        .collect();
    assert_eq!(line, words, "the title line must read left to right");
}

/// The title block of a two-column paper: a title in two centred lines,
/// three author blocks across the page, and two columns of body that
/// start on the same line beneath them.
fn two_column_paper_with_a_three_author_byline() -> (Vec<TextSpan>, usize) {
    let mut spans = Vec::new();
    // Title line one across the measure, line two centred beneath it.
    spans.push(make_span_text(
        56.0,
        696.0,
        498.0,
        17.0,
        "Title of the paper across the whole measure",
        17.0,
    ));
    spans.push(make_span_text(262.0, 676.0, 87.0, 17.0, "Continued", 17.0));
    // Three author blocks: left, centre, right; the centre one has a
    // second author beneath the first.
    let blocks: [(f32, f32, &str); 4] = [
        (80.0, 654.0, "Left"),
        (263.0, 654.0, "Centre"),
        (407.0, 654.0, "Right"),
        (272.0, 587.0, "Fourth"),
    ];
    for (x, y, who) in blocks {
        spans.push(make_span_text(x, y, 124.0, 12.0, &format!("{who} Author Name"), 12.0));
        spans.push(make_span_text(x + 19.0, y - 12.0, 87.0, 10.0, "Some University", 10.0));
        spans.push(make_span_text(x + 28.0, y - 24.0, 67.0, 10.0, "Some Country", 10.0));
        spans.push(make_span_text(
            x,
            y - 36.0,
            123.0,
            10.0,
            &format!("{}@example.org", who.to_lowercase()),
            10.0,
        ));
    }
    let header_len = spans.len();
    // Two columns of body, both starting on the same line.
    for i in 0..14 {
        let y = 531.0 - 11.0 * i as f32;
        spans.push(make_body_span(54.0, y, 241.0, 9.0));
        spans.push(make_body_span(318.0, y, 241.0, 9.0));
    }
    (spans, header_len)
}

/// Every piece of the title block reads before the body: the columns
/// begin together under it, so the block is a band over them, not
/// pieces of the columns whose left edges they fall in. Unpeeled, the
/// right author read after the left column's fourteen lines.
#[test]
fn test_a_byline_over_two_columns_that_start_together_reads_before_the_body() {
    let (spans, header_len) = two_column_paper_with_a_three_author_byline();
    let strategy = XYCutStrategy::new();
    let ordered = strategy
        .apply(spans.clone(), &ReadingOrderContext::new())
        .unwrap();
    let position = |text: &str| ordered.iter().position(|o| o.span.text == text).unwrap();
    let first_body = ordered
        .iter()
        .position(|o| o.span.text.starts_with("abcdefghijklmnopqrstuvwxyz"))
        .unwrap();
    for s in &spans[..header_len] {
        assert!(
            position(&s.text) < first_body,
            "{:?} must read before the body, got order:\n{:#?}",
            s.text,
            ordered
                .iter()
                .map(|o| o.span.text.chars().take(20).collect::<String>())
                .collect::<Vec<_>>()
        );
    }
}

/// The form page of the ruled-heading tests: two filled columns, two
/// paragraphs side by side, a row of signatures, then two boxes, each
/// opened by a heading across the gap between the columns.
fn form_spans_with_headings_across_the_gap() -> Vec<TextSpan> {
    let mut spans = Vec::new();
    for k in 0..12 {
        let y = 700.0 - 24.0 * k as f32;
        spans.push(make_span_text(40.0, y, 120.0, 8.0, &format!("Field{k}"), 8.0));
    }
    for k in 0..12 {
        let y = 700.0 - 9.0 * k as f32;
        spans.push(make_span_text(322.0, y, 200.0, 8.0, &format!("Direction{k}"), 8.0));
    }
    // Two paragraphs side by side above the signatures, each read whole.
    for k in 0..4 {
        let y = 420.0 - 9.0 * k as f32;
        spans.push(make_span_text(40.0, y, 230.0, 8.0, &format!("CertL{k}"), 8.0));
        if k < 3 {
            spans.push(make_span_text(322.0, y, 230.0, 8.0, &format!("CertR{k}"), 8.0));
        }
    }
    for (x, w, t) in [
        (40.0, 40.0, "SignL"),
        (238.0, 18.0, "DateL"),
        (322.0, 40.0, "SignR"),
        (500.0, 18.0, "DateR"),
    ] {
        spans.push(make_span_text(x, 380.0, w, 8.0, t, 8.0));
    }
    spans.push(make_span_text(133.0, 350.0, 231.0, 8.0, "Heading two", 8.0));
    spans.push(make_span_text(40.0, 338.0, 50.0, 8.0, "NameL", 8.0));
    spans.push(make_span_text(322.0, 338.0, 60.0, 8.0, "AddressR", 8.0));
    spans.push(make_span_text(160.0, 300.0, 200.0, 8.0, "Heading three", 8.0));
    spans.push(make_span_text(40.0, 288.0, 40.0, 8.0, "LedgerL", 8.0));
    spans.push(make_span_text(322.0, 288.0, 60.0, 8.0, "CodeR", 8.0));
    spans
}

/// Rules over and under each heading, reaching across the page.
const RULES_ACROSS_THE_PAGE: [(f32, f32, f32); 4] = [
    (36.0, 577.0, 361.0),
    (36.0, 577.0, 349.0),
    (36.0, 577.0, 311.0),
    (36.0, 577.0, 299.0),
];

/// A column of fields beside a column of directions, then boxes across
/// the page, each opened by a heading that runs across the gap between
/// the columns (narrower than a banner) over a label on each side, under
/// a row of signatures filled on both sides, each heading in a band ruled
/// across the page: the columns stop at the first heading, and each box
/// is read heading first, then its labels.
#[test]
fn test_a_heading_across_the_gap_between_filled_rows_stops_the_column_cut() {
    let spans = form_spans_with_headings_across_the_gap();
    // Each heading in a band ruled across the page.
    let rules = RULES_ACROSS_THE_PAGE.to_vec();
    let ordered = XYCutStrategy::new().order_spans_with_rules(spans, true, Some(|| rules));
    let texts: Vec<&str> = ordered.iter().map(|s| s.text.as_str()).collect();
    let at = |t: &str| texts.iter().position(|s| *s == t).unwrap();
    let order = [
        "Heading two",
        "NameL",
        "AddressR",
        "Heading three",
        "LedgerL",
        "CodeR",
    ];
    for w in order.windows(2) {
        assert!(at(w[0]) < at(w[1]), "{} before {}: {texts:?}", w[0], w[1]);
    }
    for k in 0..3 {
        let (l, r) = (format!("CertL{k}"), format!("CertL{}", k + 1));
        assert_eq!(at(&l) + 1, at(&r), "the left paragraph reads whole: {texts:?}");
    }
}

/// The same page with no rule drawn: nothing sets the headings apart from
/// a caption between two figures, and the column cut stands: the left
/// column, its boxes' left labels with it, reads before the right one.
#[test]
fn test_headings_across_the_gap_with_no_rules_leave_the_column_cut() {
    let spans = form_spans_with_headings_across_the_gap();
    let ordered = XYCutStrategy::new().order_spans_with_rules(spans, true, Some(Vec::new));
    let texts: Vec<&str> = ordered.iter().map(|s| s.text.as_str()).collect();
    let at = |t: &str| texts.iter().position(|s| *s == t).unwrap();
    assert!(at("LedgerL") < at("AddressR"), "the column cut stands: {texts:?}");
}

/// The same page with rules over and under each heading that stop at the
/// gap: they rule no band across the region, and the column cut stands.
#[test]
fn test_headings_across_the_gap_with_rules_short_of_the_region_leave_the_column_cut() {
    let spans = form_spans_with_headings_across_the_gap();
    let rules: Vec<(f32, f32, f32)> = RULES_ACROSS_THE_PAGE
        .iter()
        .map(|&(l, _, y)| (l, 300.0, y))
        .collect();
    let ordered = XYCutStrategy::new().order_spans_with_rules(spans, true, Some(|| rules));
    let texts: Vec<&str> = ordered.iter().map(|s| s.text.as_str()).collect();
    let at = |t: &str| texts.iter().position(|s| *s == t).unwrap();
    assert!(at("LedgerL") < at("AddressR"), "the column cut stands: {texts:?}");
}

/// Four authors, two over each column, names then addresses, over two
/// columns whose lines are each set in three runs (a change of face
/// within the line) and open with an indented first line: run starts
/// fall under every name, but each column's first line runs across the
/// names from the column's edge. The byline is a band over the columns,
/// read before them.
#[test]
fn test_a_byline_of_two_authors_a_side_over_lines_of_several_runs_reads_first() {
    let mut spans = Vec::new();
    spans.push(make_span_text(120.0, 720.0, 372.0, 16.0, "Title across the measure", 16.0));
    let mut header = vec!["Title across the measure".to_string()];
    for (x, who) in [(70.0, "Ama"), (190.0, "Bo"), (330.0, "Cy"), (450.0, "Di")] {
        let name = format!("{who} Lockkeeper");
        let mail = format!("{} at quay", who.to_lowercase());
        spans.push(make_span_text(x, 690.0, 80.0, 11.0, &name, 11.0));
        spans.push(make_span_text(x, 677.0, 70.0, 9.0, &mail, 9.0));
        header.push(name);
        header.push(mail);
    }
    for (side, x0) in [("L", 50.0f32), ("R", 315.0f32)] {
        for k in 0..14 {
            let y = 650.0 - 12.0 * k as f32;
            let indent = if k == 0 { 12.0 } else { 0.0 };
            let x = x0 + indent;
            let w = 247.0 - indent;
            // Three runs to the line: plain, a changed face, plain.
            spans.push(make_span_text(x, y, w * 0.4, 10.0, &format!("{side}{k}a quay"), 10.0));
            spans.push(make_span_text(
                x + w * 0.42,
                y,
                w * 0.2,
                10.0,
                &format!("{side}{k}b"),
                10.0,
            ));
            spans.push(make_span_text(
                x + w * 0.64,
                y,
                w * 0.36,
                10.0,
                &format!("{side}{k}c lock"),
                10.0,
            ));
        }
    }
    let ordered = XYCutStrategy::new()
        .apply(spans, &ReadingOrderContext::new())
        .unwrap();
    let texts: Vec<&str> = ordered.iter().map(|o| o.span.text.as_str()).collect();
    let at = |t: &str| texts.iter().position(|s| *s == t).unwrap();
    let first_body = at("L0a quay").min(at("R0a quay"));
    for h in &header {
        assert!(at(h) < first_body, "{h} reads before the columns: {texts:?}");
    }
    assert!(at("L13c lock") < at("R0a quay"), "the left column reads whole: {texts:?}");
}

/// A byline of two authors a side over columns set a run to the word, a
/// space apart, every line from its column's edge: no single word
/// reaches across a name from before its window, but each column's
/// first line, its words taken as one stretch, runs across the names.
/// The names head no columns.
#[test]
fn test_a_byline_over_lines_set_a_run_to_the_word_heads_no_columns() {
    let mut spans = Vec::new();
    let mut above = Vec::new();
    for (x, who) in [(70.0, "Ama"), (190.0, "Bo"), (330.0, "Cy"), (455.0, "Di")] {
        above.push(spans.len());
        spans.push(make_span_text(x, 690.0, 80.0, 11.0, &format!("{who} Lockkeeper"), 11.0));
        above.push(spans.len());
        spans.push(make_span_text(x, 677.0, 70.0, 9.0, &format!("{who} at quay"), 9.0));
    }
    for x0 in [50.0f32, 320.0] {
        for k in 0..6 {
            let y = 650.0 - 12.0 * k as f32;
            let mut x = x0;
            for w in 0..10 {
                let width = 16.0 + ((k * 5 + w * 3) % 8) as f32;
                spans.push(make_span_text(x, y, width, 10.0, &format!("W{k}x{w}"), 10.0));
                x += width + 2.8;
            }
        }
    }
    let below: Vec<usize> = (0..spans.len()).filter(|i| !above.contains(i)).collect();
    let (left, right): (Vec<usize>, Vec<usize>) =
        (0..spans.len()).partition(|&i| spans[i].bbox.x < 300.0);
    assert!(!band_heads_its_columns(&spans, &above, &below, &left, &right, 10.0));
}

/// An index page in two columns: each entry opens at its column's edge
/// and its continuation lines are indented by more than an em, so the
/// continuation lines are the more numerous and set the column's edge.
/// The right column opens with a heading set left of its entries. The
/// first line of each column then sits above the line taken as that
/// column's top, at the column's own line pitch.
fn two_index_columns_with_indented_continuations() -> Vec<TextSpan> {
    let line = |x: f32, y: f32, w: f32, t: &str| make_span_text(x, y, w, 8.2, t, 8.2);
    vec![
        line(37.9, 745.9, 172.9, "Lorem fields. Sowing, seeding (with distri-"),
        line(287.5, 747.6, 86.1, "Numeric Models"),
        line(48.7, 735.9, 36.8, "bution) II"),
        line(38.1, 722.2, 161.8, "Housing, rural, see Building works"),
        line(38.1, 708.5, 120.9, "Heating, Airing, Cooling"),
        line(49.2, 698.2, 145.2, "Studies of heat pump systems that use"),
        line(48.7, 688.3, 155.6, "the ground as their source of heat over"),
        line(48.9, 678.2, 58.3, "the year"),
        line(38.1, 664.5, 150.0, "Haymaking, see Harvest machines"),
        line(49.0, 654.3, 140.0, "Rain rate of the pulsed sprinkler as"),
        line(48.8, 644.2, 120.0, "measured in the field"),
        line(49.1, 634.1, 130.0, "Measures for rating the tillage tools"),
        line(48.9, 624.0, 110.0, "in comparative trials"),
        line(298.5, 737.7, 145.5, "Estimate of the course over time of"),
        line(298.6, 727.8, 152.0, "contents held in the compartments"),
        line(298.6, 717.9, 60.0, "of the land"),
        line(298.5, 707.9, 151.1, "Numeric models for the transport of"),
        line(298.5, 697.8, 111.7, "solutes held in the soil"),
        line(298.5, 684.1, 140.0, "Grain dryers, the map of a batch"),
        line(298.5, 674.0, 120.0, "Part one: Field trials"),
        line(298.5, 663.9, 140.0, "Part two: A model of the moisture"),
        line(298.5, 653.8, 100.0, "in the grain bed"),
        line(298.5, 640.1, 130.0, "Storage, see Livestock care"),
    ]
}

/// The first entry of the left column is that column's first line, not
/// a header band over both columns: its continuation follows it, and
/// the right column's heading is read with its own column.
#[test]
fn test_the_first_lines_of_two_index_columns_are_no_header_over_them() {
    let spans = two_index_columns_with_indented_continuations();
    let strategy = XYCutStrategy::new();
    let ordered = strategy.apply(spans, &ReadingOrderContext::new()).unwrap();
    let texts: Vec<&str> = ordered.iter().map(|o| o.span.text.as_str()).collect();
    let at = |t: &str| texts.iter().position(|s| *s == t).unwrap();
    assert_eq!(
        at("bution) II"),
        at("Lorem fields. Sowing, seeding (with distri-") + 1,
        "the entry's continuation follows it: {texts:#?}"
    );
    assert_eq!(
        at("Estimate of the course over time of"),
        at("Numeric Models") + 1,
        "the heading opens its own column: {texts:#?}"
    );
}

/// An invoice's address block beside a block of labelled dates, on
/// interleaved baselines, with two lines of notes across the measure
/// under both.
fn address_beside_dates_over_notes() -> Vec<TextSpan> {
    let line = |x: f32, y: f32, w: f32, t: &str| make_span_text(x, y, w, 9.0, t, 9.0);
    let mut spans = vec![
        line(46.0, 452.0, 31.0, "Bill To"),
        line(46.0, 440.0, 84.0, "Lorem Ipsum Works SA"),
        line(46.0, 428.0, 98.0, "Via del Sasso 10"),
        line(46.0, 416.0, 72.0, "AB-123.456.789"),
        line(46.0, 404.0, 31.0, "Lugo"),
        line(46.0, 392.0, 48.0, "1234 Lago"),
        line(46.0, 380.0, 49.0, "Arcadia"),
        line(387.0, 428.0, 63.0, "Issue Date :"),
        line(512.0, 428.0, 48.0, "02/11/2024"),
        line(415.0, 406.0, 35.0, "Terms :"),
        line(462.0, 406.0, 98.0, "Due end of next month"),
        line(401.0, 386.0, 49.0, "Due Date :"),
        line(512.0, 386.0, 48.0, "01/12/2024"),
    ];
    spans.push(line(
        46.0,
        300.0,
        470.0,
        "For payment by transfer please use the following account at the bank",
    ));
    spans.push(line(
        46.0,
        286.0,
        480.0,
        "Please note before making the payment to check the account by telephone",
    ));
    spans
}

/// The address block reads whole, then the dates: the notes under both
/// are a block below the rows the gutter divides, not lines through it.
#[test]
fn test_full_lines_below_two_blocks_beside_each_other_do_not_refuse_their_gutter() {
    let spans = address_beside_dates_over_notes();
    let strategy = XYCutStrategy::new();
    let ordered = strategy.apply(spans, &ReadingOrderContext::new()).unwrap();
    let texts: Vec<&str> = ordered.iter().map(|o| o.span.text.as_str()).collect();
    let at = |t: &str| texts.iter().position(|s| *s == t).unwrap();
    let address = [
        "Bill To",
        "Lorem Ipsum Works SA",
        "Via del Sasso 10",
        "AB-123.456.789",
        "Lugo",
        "1234 Lago",
        "Arcadia",
    ];
    for w in address.windows(2) {
        assert_eq!(at(w[1]), at(w[0]) + 1, "the address reads whole: {texts:#?}");
    }
}

/// A centred title's second line follows its first: a wrapped heading
/// line is aligned with its predecessor by left edge or by centre.
#[test]
fn test_a_centred_title_wraps_as_one_heading() {
    let (spans, _) = two_column_paper_with_a_three_author_byline();
    let strategy = XYCutStrategy::new();
    let ordered = strategy.apply(spans, &ReadingOrderContext::new()).unwrap();
    let position = |text: &str| ordered.iter().position(|o| o.span.text == text).unwrap();
    assert_eq!(
        position("Continued"),
        position("Title of the paper across the whole measure") + 1,
        "the title's second line follows its first, got order:\n{:#?}",
        ordered
            .iter()
            .map(|o| o.span.text.chars().take(20).collect::<String>())
            .collect::<Vec<_>>()
    );
}

/// fix-543 unit: the canonical repro shape — left-column 2-line
/// bold heading whose wrapped tail line Y-overlaps right-column
/// dense content (table caption + rows). Pre-fix, line 2 of the
/// heading was bucketed into the RIGHT block; post-fix the lock
/// keeps both heading lines in the LEFT block, adjacent to the
/// left-column body paragraph.
#[test]
fn partition_keeps_heading_in_left_block() {
    let strategy = XYCutStrategy::new();

    // Geometry: two columns, ~260pt each with a ~30pt gutter.
    // Left col x ∈ [72, 332], right col x ∈ [362, 622].
    let left_col_x = 72.0_f32;
    let right_col_x = 362.0_f32;
    let col_width = 260.0_f32;

    let mut spans = Vec::new();

    // Left column: 2-line bold heading at Y=500/484, then 8 body
    // lines below at Y=460..360 (so the body paragraph anchors the
    // left block in reading order).
    spans.push(make_bold_span(left_col_x, 500.0, 180.0, "2.3 Performance and", 14.0));
    spans.push(make_bold_span(
        left_col_x,
        484.0,
        220.0,
        "Advantages of Vari-linear Network",
        14.0,
    ));
    let mut y = 460.0_f32;
    for _ in 0..8 {
        spans.push(make_body_span(left_col_x, y, col_width, 12.0));
        y -= 14.0;
    }

    // Right column: dense table-caption-style content that
    // Y-overlaps the heading's second line (Y=484). The
    // pre-fix block-assignment step pulled the heading's tail
    // into THIS column because the geometry was alone in
    // deciding bucket membership.
    spans.push(make_body_span(right_col_x, 500.0, col_width, 12.0));
    spans.push(make_body_span(right_col_x, 484.0, col_width, 12.0));
    spans.push(make_body_span(right_col_x, 468.0, col_width, 12.0));
    spans.push(make_body_span(right_col_x, 452.0, col_width, 12.0));
    spans.push(make_body_span(right_col_x, 436.0, col_width, 12.0));
    spans.push(make_body_span(right_col_x, 420.0, col_width, 12.0));
    spans.push(make_body_span(right_col_x, 404.0, col_width, 12.0));

    // Tag the heading lines so we can assert they land together.
    // (Done via the existing text; the bold builder sets distinct
    // strings.)
    let groups = strategy.partition_region(&spans);

    // Find the group holding "2.3 Performance and".
    let heading_first_group = groups
        .iter()
        .position(|g| g.iter().any(|s| s.text.contains("2.3 Performance and")))
        .expect("heading line 1 must land in some group");
    let heading_second_group = groups
        .iter()
        .position(|g| {
            g.iter()
                .any(|s| s.text.contains("Advantages of Vari-linear Network"))
        })
        .expect("heading line 2 must land in some group");

    assert_eq!(
        heading_first_group, heading_second_group,
        "both heading lines must end up in the SAME block — pre-fix \
             they split across left/right column blocks"
    );

    // And that group must also contain left-column body content
    // (not right-column body content). All bbox.left() in the
    // group should be in the left-column band.
    let group = &groups[heading_first_group];
    for s in group {
        assert!(
            s.bbox.left() < right_col_x,
            "heading + body group must stay in the LEFT column; \
                 stray span at x={} (right_col starts at {}): {:?}",
            s.bbox.left(),
            right_col_x,
            s.text
        );
    }
}

/// fix-543 unit: the markdown converter must not promote an orphan
/// heading-tail line to a phantom `### …`. With the pre-partition
/// lock in place, the orphan does not exist in the first place,
/// so the full heading appears as a single block immediately
/// before its body paragraph in the markdown output.
#[test]
fn markdown_emits_single_heading_no_orphan() {
    use crate::pipeline::converters::{MarkdownOutputConverter, OutputConverter};
    use crate::pipeline::reading_order::ReadingOrderContext;
    use crate::pipeline::TextPipelineConfig;

    let strategy = XYCutStrategy::new();

    // Mini repro: left-column heading + body, right-column body,
    // Y-overlap on the wrapped heading's tail line.
    let left_col_x = 72.0_f32;
    let right_col_x = 362.0_f32;
    let col_width = 260.0_f32;

    let mut spans = Vec::new();
    spans.push(make_bold_span(left_col_x, 500.0, 180.0, "Performance and", 14.0));
    spans.push(make_bold_span(
        left_col_x,
        484.0,
        220.0,
        "Advantages of Vari-linear Network",
        14.0,
    ));
    let mut y = 460.0_f32;
    for _ in 0..6 {
        spans.push(make_body_span(left_col_x, y, col_width, 12.0));
        y -= 14.0;
    }
    for ky in [500.0, 484.0, 468.0, 452.0, 436.0, 420.0] {
        spans.push(make_body_span(right_col_x, ky, col_width, 12.0));
    }

    let context = ReadingOrderContext::new();
    let ordered = strategy.apply(spans, &context).expect("apply");
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let md = converter.convert(&ordered, &config).expect("markdown");

    // Both heading halves must appear, and BOTH must precede any
    // right-column content. Pre-fix, the wrapped-heading tail was
    // bucketed into the right-column block and emitted AFTER the
    // right column's body, then promoted to a fresh heading level
    // by `heading_level_ratio` (since it lost its body
    // continuation) — that's the phantom `### …` in the wrong
    // location. Post-fix the lock keeps both heading lines in the
    // left block adjacent to each other.
    let pos_first = md
        .find("Performance and")
        .expect("heading line 1 must appear in markdown");
    let pos_second = md
        .find("Advantages of Vari-linear Network")
        .expect("heading line 2 must appear in markdown");

    assert!(pos_first < pos_second, "heading line 1 must precede line 2:\n{md}");
    // Both heading lines must sit within the FIRST 30% of the
    // emitted markdown — they belong at the very top of the
    // left-column block, not floating somewhere after the
    // right-column body. (Pre-fix: the orphan tail landed deep
    // into the document after the right-column body — easily past
    // the 30 % mark.)
    let cap = (md.len() as f32 * 0.30) as usize;
    assert!(
        pos_second < cap.max(40),
        "heading-line-2 emitted late in the document — likely the \
             pre-fix orphan-in-wrong-column behaviour. pos_second={}, \
             cap={}, md=\n{md}",
        pos_second,
        cap
    );
}

/// A 2-column body where the gutter is narrower than
/// `min_valley_width` AND the line-start cluster shape carries
/// outlier singletons (title / caption / equation labels) so
/// `detect_two_column_prose` bails on `clusters.len() != 2`.
/// The narrow-gutter prose detector should catch this via
/// gap-position clustering.
#[test]
fn test_narrow_gutter_prose_with_outlier_singletons() {
    let strategy = XYCutStrategy::new();
    let make_word = |x: f32, y: f32, text: &str| {
        // 12 pt font, ~5.4 pt/char advance.
        let w = (text.chars().count() as f32 * 5.4).max(3.0);
        make_span_text(x, y, w, 12.0, text, 12.0)
    };

    let mut spans = Vec::new();
    // 14 body lines with a tight gutter at x ≈ 295 (gap is
    // ~10 pt: left column ends at ~285, right column starts at
    // ~305). Each side has multiple per-word spans so the line
    // density is realistic.
    for i in 0..14 {
        let y = 600.0 - (i as f32) * 14.0;
        let left_words = [
            "Dwarf",
            "spheroidal",
            "galaxies",
            "of",
            "the",
            "Local",
            "Group",
            "are",
        ];
        let mut x = 40.0;
        for w in left_words {
            spans.push(make_word(x, y, w));
            x += (w.chars().count() as f32 * 5.4) + 2.5; // word + small space
        }
        let right_words = [
            "The",
            "Schwarzschild",
            "modeling",
            "technique",
            "offers",
            "another",
            "approach",
            "to",
        ];
        let mut x = 305.0;
        for w in right_words {
            spans.push(make_word(x, y, w));
            x += (w.chars().count() as f32 * 5.4) + 2.5;
        }
    }
    // Outlier singletons (title / caption / equation labels)
    // whose left edges don't align with either column. Under
    // detect_two_column_prose these produce extra clusters and
    // block detection — the narrow-gutter detector should still
    // catch the body via gap-position clustering.
    spans.push(make_word(145.0, 700.0, "Title text spanning"));
    spans.push(make_word(214.0, 680.0, "Caption that wraps somewhere"));
    spans.push(make_word(455.0, 670.0, "(1)"));
    spans.push(make_word(505.0, 660.0, "(2)"));

    let groups = strategy.partition_region(&spans);
    assert!(
        groups.len() >= 2,
        "expected at least 2 groups (column split) for narrow-gutter 2-col body \
             with outlier singletons; got {} group(s)",
        groups.len()
    );

    // The left and right body columns must be partitioned into
    // separate groups: no group should contain BOTH a body span
    // at x < 200 AND a body span at x ≥ 305.
    for (gi, g) in groups.iter().enumerate() {
        let has_left = g.iter().any(|s| s.bbox.left() < 200.0);
        let has_right = g.iter().any(|s| s.bbox.left() >= 305.0);
        assert!(
            !(has_left && has_right),
            "group {} contains spans from both columns — the column split did \
                 not separate them: {:?}",
            gi,
            g.iter()
                .map(|s| (s.text.clone(), s.bbox.left()))
                .collect::<Vec<_>>()
        );
    }
}

/// Negative: a list whose bullets hang in their own narrow column shows
/// the same gap at the same x on every line, but what stands left of it
/// is one marker glyph, not a column of prose. No gutter is found.
#[test]
fn test_narrow_gutter_prose_negative_hanging_list_markers() {
    let strategy = XYCutStrategy::new();
    let mut spans = Vec::new();
    spans.push(make_span_text(50.0, 720.0, 170.0, 14.0, "2. Features and benefits", 14.0));
    for i in 0..14 {
        let y = 690.0 - (i as f32) * 14.5;
        spans.push(make_span_text(150.0, y, 7.4, 10.0, "\u{2022}", 10.0));
        spans.push(make_span_text(165.0, y, 240.0, 10.0, "an item of the list, one line", 10.0));
    }
    spans.push(make_span_text(50.0, 60.0, 90.0, 6.0, "Product data sheet", 6.0));
    let indices: Vec<usize> = (0..spans.len()).collect();
    let kind = strategy.classify_region_kind(&spans, &indices);
    assert!(
        strategy
            .detect_narrow_gutter_prose(&spans, &indices, kind)
            .is_none(),
        "a column of list markers is not a column of prose"
    );
}

/// Positive: two columns of prose whose right column ends in a
/// bibliography with hanging `[n]` labels still have their gutter: the
/// labels sit at the gap on the lines where the left column has ended,
/// but the prose lines above fill up to it.
#[test]
fn test_narrow_gutter_prose_with_a_hanging_bibliography() {
    let strategy = XYCutStrategy::new();
    let make_word = |x: f32, y: f32, text: &str| {
        let w = (text.chars().count() as f32 * 5.4).max(3.0);
        make_span_text(x, y, w, 12.0, text, 12.0)
    };
    let mut spans = Vec::new();
    for i in 0..14 {
        let y = 600.0 - (i as f32) * 14.0;
        let mut x = 40.0;
        for w in [
            "Dwarf",
            "spheroidal",
            "galaxies",
            "of",
            "the",
            "Local",
            "Group",
            "are",
        ] {
            spans.push(make_word(x, y, w));
            x += (w.chars().count() as f32 * 5.4) + 2.5;
        }
        let mut x = 305.0;
        for w in [
            "The",
            "Schwarzschild",
            "modeling",
            "technique",
            "offers",
            "another",
        ] {
            spans.push(make_word(x, y, w));
            x += (w.chars().count() as f32 * 5.4) + 2.5;
        }
    }
    for i in 0..16 {
        let y = 390.0 - (i as f32) * 14.0;
        spans.push(make_word(296.0, y, "[1]"));
        spans.push(make_word(316.0, y, "A reference title and venue"));
    }
    let indices: Vec<usize> = (0..spans.len()).collect();
    let kind = strategy.classify_region_kind(&spans, &indices);
    assert!(
        strategy
            .detect_narrow_gutter_prose(&spans, &indices, kind)
            .is_some(),
        "the prose columns keep their gutter"
    );
}

/// Negative: a single-column body with one large figure caption
/// produces a strong within-line gap on the caption row but no
/// recurring gap pattern across body lines. The narrow-gutter
/// detector must NOT fire (would scramble reading order).
#[test]
fn test_narrow_gutter_prose_negative_single_col_with_caption() {
    let strategy = XYCutStrategy::new();
    let make_word = |x: f32, y: f32, text: &str| {
        let w = (text.chars().count() as f32 * 5.4).max(3.0);
        make_span_text(x, y, w, 12.0, text, 12.0)
    };

    let mut spans = Vec::new();
    // 14 single-column body lines (no within-line gutter).
    for i in 0..14 {
        let y = 600.0 - (i as f32) * 14.0;
        let words = [
            "This",
            "is",
            "an",
            "ordinary",
            "single",
            "column",
            "body",
            "paragraph",
            "with",
            "no",
            "interior",
            "gutter",
            "or",
            "wide",
            "gap",
        ];
        let mut x = 40.0;
        for w in words {
            spans.push(make_word(x, y, w));
            x += (w.chars().count() as f32 * 5.4) + 2.5;
        }
    }
    // One row that DOES have a within-line gap (figure caption
    // with a label on the right). This single outlier must not
    // make the page look 2-column.
    spans.push(make_word(40.0, 410.0, "Figure"));
    spans.push(make_word(80.0, 410.0, "caption"));
    spans.push(make_word(300.0, 410.0, "(continued)"));

    let groups = strategy.partition_region(&spans);
    // For a true single-column page, partition_region should
    // return either ONE group or a small number from row/header
    // splits — never a column split that lands left-side spans
    // in one group and right-side spans in another.
    // Count groups that contain at least one body span (x < 100):
    let body_groups = groups
        .iter()
        .filter(|g| {
            g.iter()
                .any(|s| s.bbox.left() < 100.0 && s.text != "Figure")
        })
        .count();
    assert!(
        body_groups <= 1,
        "narrow-gutter detector wrongly column-split a single-column body: \
             body spans landed in {} groups",
        body_groups
    );
}

/// Part 1a (xycut mirror): a short-verse two-column body —
/// short tokens per column-line (`mean_em <= 10`) but a strong
/// balanced central gutter — must classify as `Prose` (so it gets
/// cut) and be accepted by `detect_narrow_gutter_prose`, even though
/// the long-line `mean_em > 10` guard would reject it.
#[test]
fn test_short_verse_two_column_classified_prose_and_cut() {
    let strategy = XYCutStrategy::new();
    let make_word = |x: f32, y: f32, text: &str| {
        let w = (text.chars().count() as f32 * 5.4).max(3.0);
        make_span_text(x, y, w, 12.0, text, 12.0)
    };

    // Two columns: left starts at x=40, right at x=240. Each verse
    // line carries two short, EQUAL-length 4-char tokens per side
    // (8 non-whitespace chars/side → 16 chars/line, so mean_chars
    // ≤ 20 and the long-line prose guard does NOT apply — this
    // exercises the new short-line admission arm). The left column's
    // right edge lands consistently near x≈94 and the gutter gap
    // midpoint is stable at ≈167 every line (region x≈40..≈294,
    // width≈254, gutter offset ≈0.50·width). Stable gap → high
    // corridor concentration; equal token counts → balanced char
    // mass; two tight left-column start X's (40, 72) within one
    // column → ≤ 2 left-edge clusters. Uniform token widths keep the
    // within-line gap midpoint inside the 10 pt clustering radius.
    let left_lines = [
        ["comm", "lalu"],
        ["crea", "ciel"],
        ["terr", "etai"],
        ["info", "vide"],
        ["surf", "labi"],
        ["espr", "leau"],
    ];
    let right_lines = [
        ["EtD1", "ditq"],
        ["lumi", "soit"],
        ["etla", "fut1"],
        ["Dieu", "vitq"],
        ["bonn", "ilse"],
        ["aral", "obsc"],
    ];
    let mut spans = Vec::new();
    // 24 lines total (4 verse-stanzas of 6) so the body clears the
    // ≥12 gap-bearing-line floor in detect_narrow_gutter_prose.
    for rep in 0..4 {
        for i in 0..6 {
            let y = 600.0 - ((rep * 6 + i) as f32) * 14.0;
            // Left column: two 4-char words at x=40 and x=72.
            spans.push(make_word(40.0, y, left_lines[i][0]));
            spans.push(make_word(72.0, y, left_lines[i][1]));
            // Right column: two 4-char words at x=240 and x=272.
            spans.push(make_word(240.0, y, right_lines[i][0]));
            spans.push(make_word(272.0, y, right_lines[i][1]));
        }
    }

    let indices: Vec<usize> = (0..spans.len()).collect();
    assert_eq!(
        strategy.classify_region_kind(&spans, &indices),
        RegionKind::Prose,
        "short-verse two-column body with a strong balanced central \
             corridor must classify as Prose despite mean_em <= 10"
    );
    assert!(
        strategy
            .detect_narrow_gutter_prose(
                &spans,
                &indices,
                strategy.classify_region_kind(&spans, &indices),
            )
            .is_some(),
        "detect_narrow_gutter_prose must accept the routed short-verse \
             body (gutter found) so it is cut at the gutter"
    );
}

/// Part 1a (xycut mirror) — negative: a short-cell multi-column
/// numeric table (four narrow digit columns → short cells with ≥ 3
/// left-edge clusters and scattered within-line gaps) must STILL
/// classify as `Table` and NOT be accepted for cutting.
#[test]
fn test_short_cell_label_table_still_table_not_cut() {
    let strategy = XYCutStrategy::new();
    let make_word = |x: f32, y: f32, text: &str| {
        let w = (text.chars().count() as f32 * 5.4).max(3.0);
        make_span_text(x, y, w, 12.0, text, 12.0)
    };

    // A lopsided label+data table: a tiny numeric label column at
    // x=40 (a single digit, ~1 char) and a wide data column at x=100
    // (~8 chars). The within-line gutter is consistent, so the
    // corridor concentration/coverage/centre guards alone would NOT
    // reject it — but the left/right non-whitespace char balance is
    // grossly lopsided (label side ≈ 11 % of chars, well under the
    // 35 % floor), the length-independent table discriminator. A
    // genuine two-column verse body has balanced sides; this table
    // does not, so the short-line admission must reject it.
    // mean_chars ≈ 9 (≥ 8), so it does NOT fall through the
    // `mean_em < 4 → Table` branch either — the balance check is
    // what keeps it out of Prose.
    let mut spans = Vec::new();
    let labels = ["7", "8", "9", "5", "3", "1"];
    let data = ["12345678", "23456781", "34567812", "45678123"];
    for i in 0..24 {
        let y = 600.0 - (i as f32) * 14.0;
        // Narrow label column (off to the far left, tiny char mass).
        spans.push(make_word(40.0, y, labels[i % labels.len()]));
        // Wide data column.
        spans.push(make_word(100.0, y, data[i % data.len()]));
    }

    let indices: Vec<usize> = (0..spans.len()).collect();
    assert_ne!(
        strategy.classify_region_kind(&spans, &indices),
        RegionKind::Prose,
        "lopsided label+data table must NOT be admitted as Prose \
             (left/right char mass is unbalanced — label column is tiny)"
    );
    assert!(
        strategy
            .detect_narrow_gutter_prose(
                &spans,
                &indices,
                strategy.classify_region_kind(&spans, &indices),
            )
            .is_none(),
        "detect_narrow_gutter_prose must reject the short-cell table \
             (no central-corridor Prose admission) so it is NOT cut"
    );
}

#[test]
fn test_degenerate_ctm_partition_region_does_not_abort() {
    let strategy = XYCutStrategy::new();
    let degenerate_x: f32 = 99_992_777_785_344.0;
    let spans = vec![
        make_span(10.0, 100.0, 30.0, 10.0),
        make_span(10.0, 85.0, 30.0, 10.0),
        make_span(10.0, 70.0, 30.0, 10.0),
        make_span(10.0, 55.0, 30.0, 10.0),
        make_span(10.0, 40.0, 30.0, 10.0),
        make_span(degenerate_x, 100.0, 30.0, 10.0),
    ];

    // Must complete without panicking and preserve all spans.
    let groups = strategy.partition_region(&spans);
    let total: usize = groups.iter().map(|g| g.len()).sum();
    assert_eq!(total, spans.len(), "all spans must be preserved");
}

/// Many distinct-Y single spans is the singleton-peel pathology. With the
/// depth cap, `partition_region` must still terminate and preserve every
/// span (the cap falls back to a flat sort, which keeps all indices).
#[test]
fn test_partition_indexed_depth_guard_preserves_all_spans() {
    let mut strategy = XYCutStrategy::new();
    strategy.min_spans_for_split = 2; // force maximum splitting

    // 300 spans, each on its own Y band — deeper than MAX_PARTITION_DEPTH.
    let spans: Vec<TextSpan> = (0..300)
        .map(|i| make_span(10.0, (i as f32) * 11.0, 30.0, 10.0))
        .collect();

    let groups = strategy.partition_region(&spans);
    let total: usize = groups.iter().map(|g| g.len()).sum();
    assert_eq!(total, spans.len(), "depth guard must not drop spans");
}

/// A news page's columns are not coextensive: a photograph, an
/// advertisement or the end of a story stops one column well above its
/// neighbour. Asking the two sides to end within a fifth of each other
/// refuses the cut on ordinary three-column news pages, and the columns
/// are then read straight across — splicing unrelated sentences and
/// breaking any word hyphenated at the seam.
///
/// The banner is wider than the region's 55% bound, so the density
/// profile leaves it out and the corridor between the columns reads as
/// empty; it still crosses that corridor, which is what brings the guard
/// into play. The two sides here sit at a 0.60 height ratio — inside the
/// span real columns show and below every near-coextensive reading of
/// them.
#[test]
fn uneven_columns_under_a_banner_still_take_the_cut() {
    let strategy = XYCutStrategy::new();
    let line = "abcdefghij klmnopqrst uvwxyzabcd efghijklmn opqrstuvwx";
    let mut spans = vec![make_span_text(
        55.0,
        730.0,
        470.0,
        16.0,
        &"W".repeat(40),
        16.0,
    )];

    let mut y = 100.0;
    while y <= 700.0 {
        spans.push(make_span_text(55.0, y, 200.0, 8.0, line, 8.0));
        y += 12.0;
    }
    // The right-hand column stops early, as it would above a photograph.
    let mut y = 343.0;
    while y <= 694.0 {
        spans.push(make_span_text(325.0, y, 200.0, 8.0, line, 8.0));
        y += 12.0;
    }

    let indices: Vec<usize> = (0..spans.len()).collect();
    let split = strategy.find_horizontal_split_indexed(&spans, &indices);
    assert!(
        split.is_some(),
        "two columns of prose at a 0.60 height ratio are still two \
             columns; refusing the cut leaves them to be read across the page"
    );
}

/// The shape of the page that exposed the populated-corridor defect: a
/// letter-spaced listing whose multi-glyph fragments sit on every row,
/// and beneath it a paragraph set one run per word — three full lines
/// interleaved with three per-word lines whose words after the gap start
/// at x=235. The listing's rows make the left mass dense, so any column
/// covered by a single paragraph row is under the valley threshold.
///
/// `listing_reaches_the_words`: the listing's left fragments end at
/// x≈161, before the paragraph's short words, so the valley runs from
/// there to 235 and holds `is`, `no`, `then` and `like` (the defect); or
/// they run to x≈212, past those words, so the valley is 212..235 and
/// holds nothing — an ordinary corridor beside a dense block.
fn paragraph_split_at_a_word_gap(listing_reaches_the_words: bool) -> Vec<TextSpan> {
    let size = 10.0;
    let gap = 0.81 * size;
    let w = |s: &str| s.chars().count() as f32 * 0.5 * size;
    let mut spans = Vec::new();
    // The listing's left fragments: 24 glyphs reach x≈161 at the
    // profile's 0.45 em per glyph; 39 reach x≈205 (clamped to the box),
    // past the paragraph's short words on all but one row. The boxes
    // stay under 55% of the region's width, or the profile drops them.
    let (text, scale) = if listing_reaches_the_words {
        ("Garden-Records: 482910 items", 0.8)
    } else {
        ("Garden-Records: 482910 items and more still", 0.62)
    };
    for (i, y) in [310.0, 300.0, 290.0, 280.0, 270.0].iter().enumerate() {
        spans.push(make_span_text(72.0, *y, w(text) * scale, 8.0, text, 8.0));
        if i % 2 == 1 {
            spans.push(make_span_text(235.0, *y, 46.0, 8.0, "octet-stream", 8.0));
        }
    }
    let full = "When walking in the old walled garden, the cat,";
    let rows: [(&[&str], &[&str]); 3] = [
        (&["watering", "each", "plant", "is", "no"], &["leaf", "carefully,", "pro-"]),
        (&["checking", "it,", "and", "then", "a"], &["shadow", "it", "was", "cast"]),
        (&["Anything", "that", "looks", "like", "an"], &["image", "at", "all", "is"]),
    ];
    for (i, y) in [260.0, 236.0, 212.0].iter().enumerate() {
        spans.push(make_span_text(72.0, *y, 224.0, size, full, size));
        let (before, after) = rows[i];
        let y = y - 12.0;
        let mut x = 72.0;
        for word in before {
            spans.push(make_span_text(x, y, w(word), size, word, size));
            x += w(word) + gap;
        }
        let mut x = 235.0;
        for word in after {
            spans.push(make_span_text(x, y, w(word), size, word, size));
            x += w(word) + gap;
        }
    }
    spans
}

/// The defect: the corridor the profile found holds the paragraph's own
/// short words on three rows. The cut must be refused, or `pro-` is
/// emitted apart from `ceeds`.
#[test]
fn test_corridor_that_holds_words_is_not_a_gutter() {
    let strategy = XYCutStrategy::new();
    let spans = paragraph_split_at_a_word_gap(true);
    let indices: Vec<usize> = (0..spans.len()).collect();
    assert!(
        strategy
            .find_horizontal_split_indexed(&spans, &indices)
            .is_none(),
        "a valley that holds whole words is a word gap under a dense block, \
             not a gutter; the full lines around it cross it between its rows"
    );
}

/// The same block with the corridor empty on the per-word rows — the
/// listing's fragments run past the paragraph's short words, so the
/// valley is the bare gap before x=235. The paragraph's three full lines
/// still run through it, and a line through a corridor is text across it
/// whether the producer split it at the gap or not: the cut is refused,
/// and `pro-` stays with `ceeds`. This once pinned the opposite — that
/// the refusal was about the split rows only, "whatever crosses" — and
/// three OCR'd single-column pages whose lines merged into one run each
/// were then cut at a word gap and read their line ends as a
/// second column.
#[test]
fn test_full_lines_through_an_empty_corridor_refuse_the_cut() {
    let strategy = XYCutStrategy::new();
    let spans = paragraph_split_at_a_word_gap(false);
    let indices: Vec<usize> = (0..spans.len()).collect();
    assert!(
        strategy
            .find_horizontal_split_indexed(&spans, &indices)
            .is_none(),
        "a paragraph's full lines cross the corridor on three rows; the \
             corridor is a word gap in the paragraph, not a gutter"
    );
}

/// The listing-and-paragraph block of `paragraph_split_at_a_word_gap`,
/// with the paragraph's rows set as a mathematics page sets them: a bold
/// label or a phrase whose ink runs into the corridor (`Note 2.3. Let
/// the old plots`, ending a third of the way in) and its sentence resuming
/// at the far side, or a phrase ending short of the corridor followed by
/// an inline symbol (`dh`) that straddles its far edge. Held to runs
/// wholly inside the corridor, the rows rule credited neither shape and
/// the cut was taken at a font-change seam, reading a phrase ending in a
/// symbol apart from the rest of its sentence. Ink
/// in the corridor is text across it whether or not the run fits.
#[test]
fn test_ink_reaching_into_the_corridor_refuses_the_cut() {
    let strategy = XYCutStrategy::new();
    let size = 10.0;
    let w = |s: &str| s.chars().count() as f32 * 0.5 * size;
    let mut spans = Vec::new();
    // The listing: left fragments ending at x≈161 by the profile's
    // estimate, right fragments at 235, as in the shared fixture.
    let text = "Garden-Records: 482910 items";
    for (i, y) in [310.0, 300.0, 290.0, 280.0, 270.0].iter().enumerate() {
        spans.push(make_span_text(72.0, *y, w(text) * 0.8, 8.0, text, 8.0));
        if i % 2 == 1 {
            spans.push(make_span_text(235.0, *y, 46.0, 8.0, "octet-stream", 8.0));
        }
    }
    // Five paragraph rows whose ink reaches into the corridor: a label
    // ending a third of the way in with its sentence resuming a word
    // space on, or a phrase ending a word space short of a symbol that
    // straddles the far edge.
    for (i, y) in [250.0, 238.0, 226.0, 214.0, 202.0].iter().enumerate() {
        if i % 2 == 0 {
            let label = "Note 2.3. Let the old plots";
            spans.push(make_span_text(72.0, *y, w(label), size, label, size));
            spans.push(make_span_text(211.0, *y, 60.0, size, "be marked as", size));
        } else {
            let phrase = "the number of rows of the old bed";
            spans.push(make_span_text(72.0, *y, w(phrase) * 0.93, size, phrase, size));
            spans.push(make_span_text(230.0, *y, 12.0, size, "dh", size));
            spans.push(make_span_text(246.0, *y, 50.0, size, "is at least", size));
        }
    }
    let indices: Vec<usize> = (0..spans.len()).collect();
    assert!(
        strategy
            .find_horizontal_split_indexed(&spans, &indices)
            .is_none(),
        "ink in the corridor on the paragraph's rows is text across it"
    );
}

/// The counter-case to the reach rule: a three-column page whose middle
/// column's ragged line ends fall inside the valley before the third
/// column — every row reaches in, and the third column begins a gutter
/// away, not a word space. The cut between the second and third columns
/// stands.
#[test]
fn test_ragged_column_ends_in_the_valley_do_not_refuse_the_cut() {
    let strategy = XYCutStrategy::new();
    let size = 9.0;
    let mut spans = Vec::new();
    let mut y = 740.0;
    for row in 0..40 {
        let ragged = 130.0 + ((row * 7) % 5) as f32 * 8.0;
        spans.push(make_span_text(42.0, y, 137.0, size, "xxxxxx xxxx xxxxxxx xxxxx xxx", size));
        spans.push(make_span_text(
            222.0,
            y,
            ragged,
            size,
            "xxxxxx xxxxxxx xxxx xxxxx xxxxxxx xxxx",
            size,
        ));
        spans.push(make_span_text(402.0, y, 160.0, size, "xxxxxxx xxxxx xxxxxx xxxx xxxxx", size));
        y -= 11.0;
    }
    let indices: Vec<usize> = (0..spans.len()).collect();
    assert!(
        strategy
            .find_horizontal_split_indexed(&spans, &indices)
            .is_some(),
        "a column's ragged ends in the valley are not text across the gutter"
    );
}

/// Two columns of an OCR'd newspaper, 8 pt type, the second column's
/// baselines 4.5 pt below the first's, and six rows in the middle that
/// the OCR read as one line from the first column's margin to the
/// second column's measure. The six cross the corridor; but the second
/// column's own lines begin at one x on ten rows, and ten rows hold
/// letters on each side alone, so the corridor stands between columns
/// and the merged lines do not refuse it. Counted as rows of text across
/// it they did, and the second column's lines were read across the
/// first's.
#[test]
fn test_lines_merged_across_a_gutter_between_columns_do_not_refuse_it() {
    let strategy = XYCutStrategy::new();
    let size = 8.0;
    let line = "xxxxx xxxx xxxxxx xxx xxxxxxx x";
    let mut spans = Vec::new();
    for i in 0..16 {
        let y = 600.0 - 9.0 * i as f32;
        if (8..14).contains(&i) {
            let merged = format!("{line}  {line}");
            spans.push(make_span_text(53.0, y, 247.0, size, &merged, size));
        } else {
            spans.push(make_span_text(53.0, y, 120.0, size, line, size));
            spans.push(make_span_text(181.0, y - 4.5, 119.0, size, line, size));
        }
    }
    let indices: Vec<usize> = (0..spans.len()).collect();
    let (left, right) = strategy
        .find_horizontal_split_indexed(&spans, &indices)
        .expect("the corridor between the two columns is a gutter");
    assert!(
        left.iter().all(|&i| spans[i].bbox.left() < 100.0)
            && right.iter().all(|&i| spans[i].bbox.left() > 170.0),
        "the cut is taken at the gutter"
    );
}

/// A headline and a lead sentence across the top of a region whose two
/// bullet columns begin only under them. The columns stand side by side
/// below, each on its own baselines, so the corridor between them has
/// columns on both sides by the rows they hold alone; but the two lines
/// that cross it lie above every line of the right-hand column, not
/// among the columns' lines, and they are rows of text across the
/// corridor as anywhere else. The cut is refused here and the band is
/// peeled off first by the recursion's row split.
#[test]
fn test_lines_crossing_above_the_columns_still_refuse_the_cut() {
    let strategy = XYCutStrategy::new();
    let size = 9.0;
    let line = "xxxxxx xxxx xxxxx xxxxxx xxx xxxxx";
    let mut spans = Vec::new();
    spans.push(make_span_text(40.0, 700.0, 500.0, size, &line.repeat(3), size));
    spans.push(make_span_text(40.0, 686.0, 500.0, size, &line.repeat(3), size));
    for i in 0..8 {
        let y = 660.0 - 14.0 * i as f32;
        spans.push(make_span_text(43.0, y, 150.0, size, line, size));
        spans.push(make_span_text(223.0, y - 6.0, 150.0, size, line, size));
    }
    let indices: Vec<usize> = (0..spans.len()).collect();
    assert!(
        strategy
            .find_horizontal_split_indexed(&spans, &indices)
            .is_none(),
        "two lines of text cross the corridor above the columns"
    );
}

/// A listing indented a pica from the labels and headings at the margin,
/// with paragraphs of prose between its blocks. The labels stand alone
/// on their rows, the code's lines begin at one x and stand alone on
/// theirs, and the prose crosses the corridor between them with code
/// above and below — the shape of two columns run together across a
/// gutter, but for the measure: a label is a word, a line of code is a
/// line. One column with an indent in it, and the prose that crosses the
/// corridor refuses the cut.
#[test]
fn test_an_indented_listing_beside_its_labels_is_not_two_columns() {
    let strategy = XYCutStrategy::new();
    let size = 9.0;
    let mut spans = Vec::new();
    let code = "mov ax , bx mov cx , dx";
    let prose = "The x86 also offers a hardware stack and the instructions use it directly";
    let mut y = 700.0;
    for block in 0..4 {
        spans.push(make_span_text(45.0, y, 48.0, size, "label :", size));
        y -= 12.0;
        for _ in 0..3 {
            spans.push(make_span_text(119.0, y, 125.0, size, code, size));
            y -= 12.0;
        }
        if block < 3 {
            spans.push(make_span_text(45.0, y, 480.0, size, prose, size));
            y -= 12.0;
        }
    }
    let indices: Vec<usize> = (0..spans.len()).collect();
    assert!(
        strategy
            .find_horizontal_split_indexed(&spans, &indices)
            .is_none(),
        "the labels and the code they label are one column"
    );
}

/// Two columns of an OCR'd newspaper set 6 pt apart in 8 pt type, on
/// shared baselines for ten rows and 4.5 pt apart for twelve more. Every
/// shared row's left line runs to the measure, a third of the way into
/// the profile's valley, and the right column's line begins three
/// quarters of an em on — the shape of a label whose sentence resumes
/// across a seam. But the right-hand letters begin at the column's own
/// edge, and twelve rows on each side stand alone: the corridor is a
/// gutter, and the reach is a column's full line beside the next. Read
/// as text across it, the ten rows refused the cut and the two columns
/// were read across each other.
#[test]
fn test_full_column_lines_reaching_into_a_narrow_gutter_do_not_refuse_it() {
    let strategy = XYCutStrategy::new();
    let size = 8.0;
    let line = "xxxxx xxxx xxxxxx xxx xxxxx";
    let mut spans = Vec::new();
    for i in 0..22 {
        let y = 600.0 - 9.0 * i as f32;
        let offset = if i < 10 { 1.0 } else { 4.5 };
        spans.push(make_span_text(306.0, y, 122.0, size, line, size));
        spans.push(make_span_text(434.0, y - offset, 120.0, size, line, size));
    }
    let indices: Vec<usize> = (0..spans.len()).collect();
    let (left, right) = strategy
        .find_horizontal_split_indexed(&spans, &indices)
        .expect("the corridor between the two columns is a gutter");
    assert!(
        left.iter().all(|&i| spans[i].bbox.left() < 400.0)
            && right.iter().all(|&i| spans[i].bbox.left() > 430.0),
        "the cut is taken at the gutter"
    );
}

/// Two plots side by side, each with its axis labels and legend words in
/// its own column and a caption beneath it, sharing three rows of letters
/// across the corridor: the two caption lines and a running head set one
/// run per word, whose words chain across the gap a word space at a
/// time. Three divided rows cannot show a column edge, so the one row
/// with text across refused the cut and the two columns' captions read
/// across the page. Twelve rows of letters
/// on the left alone and twelve on the right alone say the corridor
/// stands between columns, and the one row is outvoted.
#[test]
fn test_one_bridging_row_over_two_columns_of_labels_does_not_refuse_the_cut() {
    let strategy = XYCutStrategy::new();
    let size = 8.0;
    let mut spans = Vec::new();
    // The running head, one run per word across the whole measure.
    let mut x = 60.0;
    for word in [
        "Fibrillin",
        "deposition",
        "in",
        "the",
        "hypertensive",
        "heart",
        "and",
        "aorta",
    ] {
        let w = word.len() as f32 * 0.5 * size;
        spans.push(make_span_text(x, 760.0, w, size, word, size));
        x += w + 0.3 * size;
    }
    // Each column: twelve rows of a legend or axis word, at its own x
    // and on its own rows — the two plots' scales do not align.
    let words = [
        "Control", "Treated", "Vehicle", "Saline", "Cardiac", "Aortic",
    ];
    for row in 0..12 {
        let y = 720.0 - 20.0 * row as f32;
        let left = words[row % 6];
        let right = words[(row + 3) % 6];
        spans.push(make_span_text(70.0, y, left.len() as f32 * 4.0, size, left, size));
        spans.push(make_span_text(330.0, y - 10.0, right.len() as f32 * 4.0, size, right, size));
    }
    // Two caption lines under the plots, one per column, on shared rows.
    for y in [470.0, 458.0] {
        spans.push(make_span_text(
            60.0,
            y,
            200.0,
            size,
            "Fig. 5. Fibrillin in the heart after",
            size,
        ));
        spans.push(make_span_text(
            320.0,
            y,
            200.0,
            size,
            "Fig. 6. Fibronectin in the aorta after",
            size,
        ));
    }
    let indices: Vec<usize> = (0..spans.len()).collect();
    let split = strategy.find_horizontal_split_indexed(&spans, &indices);
    assert!(
        split.is_some(),
        "one bridging row over two columns of labels does not refuse the cut"
    );
}

/// The counter-direction, and the shape the guard exists for: a masthead
/// side carrying only a nameplate and a dateline covers a fraction of the
/// region and is not a column. That cut must still be refused, or the
/// nameplate is emitted after the whole body instead of at the top of the
/// page where it is printed.
#[test]
fn test_masthead_side_under_a_banner_is_still_refused() {
    let strategy = XYCutStrategy::new();
    let line = "abcdefghij klmnopqrst uvwxyzabcd efghijklmn opqrstuvwx";
    let mut spans = vec![make_span_text(
        55.0,
        730.0,
        470.0,
        16.0,
        &"W".repeat(40),
        16.0,
    )];

    let mut y = 100.0;
    while y <= 700.0 {
        spans.push(make_span_text(55.0, y, 200.0, 8.0, line, 8.0));
        y += 12.0;
    }
    // Nameplate and dateline only: about 28% of the region's height.
    let mut y = 530.0;
    while y <= 700.0 {
        spans.push(make_span_text(325.0, y, 200.0, 8.0, line, 8.0));
        y += 12.0;
    }

    let indices: Vec<usize> = (0..spans.len()).collect();
    let split = strategy.find_horizontal_split_indexed(&spans, &indices);
    assert!(
        split.is_none(),
        "a side holding only a nameplate and a dateline is not a column, \
             and the gap beside it is not a gutter"
    );
}

/// Build a two-column region whose left side carries `full_width` lines
/// that reach across the right column, and `plain` that stop at the
/// gutter. The right column always gets a line on every row, so the
/// full-measure lines genuinely share a row with it.
///
/// Left column 72..272, right column 320..520, so the corridor is 48 pt
/// wide and `right_x_max` is 520. A full-measure line is 100% of the
/// region's width, over the 55% bound, so the density profile leaves it
/// out and the corridor is still found.
fn two_columns_with_full_measure_lines(full_width: usize, plain: usize) -> Vec<TextSpan> {
    // 0.45 em per char at 8 pt is 3.6 pt: 56 chars spans 202 pt (the
    // column), 125 chars spans 450 pt (the whole region).
    let short = "a".repeat(56);
    let wide = "a".repeat(125);
    let mut spans = Vec::new();
    let mut y = 700.0_f32;
    for row in 0..(full_width + plain) {
        if row < full_width {
            spans.push(make_span_text(72.0, y, 448.0, 8.0, &wide, 8.0));
        } else {
            spans.push(make_span_text(72.0, y, 200.0, 8.0, &short, 8.0));
        }
        spans.push(make_span_text(320.0, y, 200.0, 8.0, &short, 8.0));
        y -= 12.0;
    }
    spans
}

/// A heading, a footnote and a caption running the full measure over two
/// columns of prose are three full-width rows, and three is what the
/// table-row veto counted. A data table's rows are most of it, so the
/// count only means anything against the side it came from — on a real
/// page, 3 of 100 left rows vetoed the cut and the two columns were then
/// read straight across.
#[test]
fn three_full_measure_lines_over_a_prose_page_do_not_veto_the_cut() {
    let strategy = XYCutStrategy::new();
    let spans = two_columns_with_full_measure_lines(3, 97);
    let indices: Vec<usize> = (0..spans.len()).collect();
    assert!(
        strategy
            .find_horizontal_split_indexed(&spans, &indices)
            .is_some(),
        "three full-measure lines among a hundred are a heading and a \
             caption, not a table; the columns must still be cut apart"
    );
}

/// The counter-direction, and the shape the veto exists for: when the
/// rows that blanket the right column are most of the side, the region is
/// a table and cutting it vertically shreds its rows.
#[test]
fn test_page_whose_rows_are_mostly_full_measure_still_vetoes_the_cut() {
    let strategy = XYCutStrategy::new();
    let spans = two_columns_with_full_measure_lines(30, 6);
    let indices: Vec<usize> = (0..spans.len()).collect();
    assert!(
        strategy
            .find_horizontal_split_indexed(&spans, &indices)
            .is_none(),
        "rows that blanket the right column and are most of the side are \
             a table's rows; a vertical cut through them shreds every row"
    );
}

/// A display equation inside a row valley. The valley is where the
/// projection falls under a fraction of its peak, so a sparse equation
/// line between two paragraphs lies inside it, and its midpoint here falls
/// at y = 238, between the subscript `𝑡,𝑠` (baseline 237.5) and its base
/// `𝐶` (baseline 239). The subscript went below the cut and was read
/// with the paragraph under the equation, the line above it ending `𝐶 )`.
#[test]
fn test_row_cut_through_a_display_line_keeps_a_subscript_with_its_base() {
    let strategy = XYCutStrategy::new();
    let mut spans = Vec::new();
    for y in [186.0, 198.0, 210.0, 256.0, 268.0, 280.0] {
        spans.push(make_span_text(50.0, y, 400.0, 10.0, "a full line of prose", 10.0));
    }
    spans.push(make_span_text(219.0, 239.0, 34.0, 10.0, "and the", 10.0));
    spans.push(make_span_text(254.0, 239.0, 3.5, 10.0, "(", 10.0));
    let base = spans.len();
    spans.push(make_span_text(257.5, 239.0, 6.5, 10.0, "𝐶", 10.0));
    let sub = spans.len();
    spans.push(make_span_text(264.0, 237.5, 9.0, 7.0, "𝑡,𝑠", 7.0));
    spans.push(make_span_text(273.5, 239.0, 3.5, 10.0, ")", 10.0));
    let indices: Vec<usize> = (0..spans.len()).collect();
    let (above, below) = strategy
        .find_vertical_split_indexed(&spans, &indices)
        .expect("the paragraphs above and below the equation are cut apart");
    assert_eq!(
        above.contains(&base),
        above.contains(&sub),
        "a subscript is on its base's line, whichever side the cut puts \
             that line; above={above:?} below={below:?}"
    );
}

/// A line set as base, script, base whose cut falls at the junction of its
/// runs: no run is drawn across the cut, but the script abuts the base and
/// the text after it abuts the script. The line stays on one side.
#[test]
fn test_a_column_cut_at_the_junction_of_a_lines_runs_keeps_the_line_whole() {
    let mut spans = Vec::new();
    let line = spans.len();
    spans.push(make_span_text(72.0, 740.0, 60.0, 9.0, "(A = 1.8V, TWO", 9.0));
    let sub = spans.len();
    spans.push(make_span_text(132.0, 738.5, 3.3, 6.0, "1", 6.0));
    let tail = spans.len();
    spans.push(make_span_text(135.3, 740.0, 140.0, 9.0, " = 1kHz, unless stated.)", 9.0));
    // Table rows whose gaps fall under the line.
    for r in 0..8 {
        let y = 700.0 - 14.0 * r as f32;
        for x in [72.0, 190.0, 270.0, 340.0] {
            spans.push(make_span_text(x, y, 24.0, 8.0, "cell", 8.0));
        }
    }
    let cut = 131.0;
    let mut left: Vec<usize> = (0..spans.len())
        .filter(|&i| spans[i].bbox.x < cut)
        .collect();
    let mut right: Vec<usize> = (0..spans.len())
        .filter(|&i| spans[i].bbox.x >= cut)
        .collect();
    keep_continuations_with_their_line(&spans, cut, &mut left, &mut right);
    assert!(left.contains(&line));
    assert!(left.contains(&sub), "the script stays with its base");
    assert!(left.contains(&tail), "the text after the script stays with the line");
    // Table cells to the right of the cut stay where they are.
    assert!(right.iter().all(|&i| i > tail));
    assert!(!right.is_empty());
}

/// A receipt on a narrow page: labels at the left, values at the right, and
/// one label long enough to run past the start of its value. The long label
/// shares its line with the value beside it, so it is a row carried across
/// the gap and not a banner over two columns; every row reads whole.
#[test]
fn test_a_row_whose_label_runs_up_to_its_value_is_not_cut_into_columns() {
    let rows = [
        ("Coffee large ..........", 68.0, "EUR 3.50", 35.0),
        ("Croissant with butter ....", 84.0, "EUR 2.75", 35.0),
        (
            "Subtotal incl. service and local taxes",
            129.0,
            "EUR 10.35 paid in cash by card",
            112.0,
        ),
    ];
    let mut spans = Vec::new();
    for (i, (label, lw, value, vw)) in rows.iter().enumerate() {
        let y = 300.0 - 14.0 * i as f32;
        spans.push(make_span_text(10.0, y, *lw, 8.0, label, 8.0));
        spans.push(make_span_text(120.0, y, *vw, 8.0, value, 8.0));
    }
    let ordered = XYCutStrategy::new()
        .apply(spans, &ReadingOrderContext::new())
        .unwrap();
    let got: Vec<&str> = ordered.iter().map(|o| o.span.text.as_str()).collect();
    let want: Vec<&str> = rows.iter().flat_map(|r| [r.0, r.2]).collect();
    assert_eq!(got, want);
}

/// The long label and its value stand on one baseline whose height falls
/// on the edge between two of the page's fixed row bands, a fifth of a
/// point apart: they still share a line, and the row reads whole.
#[test]
fn test_a_row_carried_across_on_a_baseline_between_row_bands_reads_whole() {
    let rows = [
        ("Coffee large ..........", 68.0, "EUR 3.50", 35.0, 0.0),
        ("Croissant with butter ....", 84.0, "EUR 2.75", 35.0, 0.0),
        (
            "Subtotal incl. service and local taxes",
            129.0,
            "EUR 10.35 paid in cash by card",
            112.0,
            0.2,
        ),
    ];
    let mut spans = Vec::new();
    for (i, (label, lw, value, vw, shift)) in rows.iter().enumerate() {
        // 271.4 and 271.6 lie either side of a row band's edge.
        let y = 299.4 - 14.0 * i as f32;
        spans.push(make_span_text(10.0, y, *lw, 8.0, label, 8.0));
        spans.push(make_span_text(120.0, y + shift, *vw, 8.0, value, 8.0));
    }
    let ordered = XYCutStrategy::new()
        .apply(spans, &ReadingOrderContext::new())
        .unwrap();
    let got: Vec<&str> = ordered.iter().map(|o| o.span.text.as_str()).collect();
    let want: Vec<&str> = rows.iter().flat_map(|r| [r.0, r.2]).collect();
    assert_eq!(got, want);
}

/// A banner set large across two columns ends in a footnote marker raised
/// a third of its size, past the gutter: the marker is a script of the
/// banner, not a value its row carries across, and the columns under the
/// banner are read one after the other.
#[test]
fn test_a_raised_marker_after_a_banner_does_not_stop_its_column_cut() {
    let mut spans = vec![
        make_span_text(72.0, 740.0, 440.0, 24.0, "Banner headline over both of the columns", 24.0),
        make_span_text(512.0, 748.0, 6.0, 12.0, "1", 12.0),
    ];
    for i in 0..8 {
        let y = 700.0 - 14.0 * i as f32;
        spans.push(make_span_text(72.0, y, 200.0, 10.0, &format!("left {i}"), 10.0));
        spans.push(make_span_text(312.0, y, 200.0, 10.0, &format!("right {i}"), 10.0));
    }
    let ordered = XYCutStrategy::new()
        .apply(spans, &ReadingOrderContext::new())
        .unwrap();
    let got: Vec<&str> = ordered.iter().map(|o| o.span.text.as_str()).collect();
    let last_left = got.iter().rposition(|t| t.starts_with("left")).unwrap();
    let first_right = got.iter().position(|t| t.starts_with("right")).unwrap();
    assert!(last_left < first_right, "the columns are read one after the other: {got:?}");
}

/// A label set at 8 pt runs up to its value set at 10 pt beyond the gap:
/// a value in another size than its label is carried with its row all
/// the same, and every row reads whole.
#[test]
fn test_a_row_whose_label_and_value_differ_in_size_is_carried_across() {
    let rows = [
        ("Coffee large ..........", 68.0, "EUR 3.50", 35.0),
        ("Croissant with butter ....", 84.0, "EUR 2.75", 35.0),
        ("Subtotal incl. service and local taxes", 129.0, "EUR 10.35 paid in cash", 112.0),
    ];
    let mut spans = Vec::new();
    for (i, (label, lw, value, vw)) in rows.iter().enumerate() {
        let y = 300.0 - 14.0 * i as f32;
        spans.push(make_span_text(10.0, y, *lw, 8.0, label, 8.0));
        spans.push(make_span_text(120.0, y, *vw, 10.0, value, 10.0));
    }
    let ordered = XYCutStrategy::new()
        .apply(spans, &ReadingOrderContext::new())
        .unwrap();
    let got: Vec<&str> = ordered.iter().map(|o| o.span.text.as_str()).collect();
    let want: Vec<&str> = rows.iter().flat_map(|r| [r.0, r.2]).collect();
    assert_eq!(got, want);
}

/// A line crossing the gap between two columns ends a run in a term
/// whose subscript stands just past the gap, and goes on after it: the
/// subscript is the line's own, and the line is read whole, not cut into
/// columns through it.
#[test]
fn test_a_line_whose_subscript_stands_at_the_gutter_is_read_whole() {
    let mut spans = vec![
        make_span_text(72.0, 740.0, 230.0, 10.0, "Charging can be paused at T", 10.0),
        make_span_text(302.0, 738.0, 20.0, 7.0, "WARM", 7.0),
        make_span_text(330.0, 740.0, 170.0, 10.0, "instead of the default limit", 10.0),
    ];
    for i in 0..8 {
        let y = 700.0 - 14.0 * i as f32;
        spans.push(make_span_text(72.0, y, 200.0, 10.0, &format!("left {i}"), 10.0));
        spans.push(make_span_text(312.0, y, 200.0, 10.0, &format!("right {i}"), 10.0));
    }
    let ordered = XYCutStrategy::new()
        .apply(spans, &ReadingOrderContext::new())
        .unwrap();
    let got: Vec<&str> = ordered.iter().map(|o| o.span.text.as_str()).collect();
    let at = |t: &str| got.iter().position(|g| *g == t).unwrap();
    let (a, b, c) = (
        at("Charging can be paused at T"),
        at("WARM"),
        at("instead of the default limit"),
    );
    assert!(b == a + 1 && c == b + 1, "the line is read whole: {got:?}");
}

/// A crossing run is carried across the corridor with a neighbour only
/// when it runs up to a value standing beyond the corridor.
#[test]
fn test_only_a_label_running_up_to_a_value_beyond_the_corridor_is_carried_across() {
    let split = 118.0;
    // A label across the corridor, its leader dots reaching into the value.
    let label = Rect::new(10.0, 300.0, 129.0, 8.0);
    let value = Rect::new(120.0, 300.0, 112.0, 8.0);
    assert!(row_is_carried_across(&label, &value, split));
    // The rest of a line drawn as two runs: the crossing run is the second,
    // and its neighbour is the first, on its own side of the corridor.
    let first = Rect::new(230.0, 300.0, 38.75, 8.0);
    let second = Rect::new(268.75, 300.0, 124.66, 8.0);
    assert!(!row_is_carried_across(&second, &first, 389.0));
    // A neighbour a column over, a few points off the end of the run.
    let wide = Rect::new(45.0, 300.0, 349.6, 8.0);
    let next_column = Rect::new(399.0, 300.0, 172.7, 8.0);
    assert!(!row_is_carried_across(&wide, &next_column, 395.0));
}

/// A column that begins a gutter's width after the other ends is not
/// pulled across the cut.
#[test]
fn test_a_column_cut_leaves_a_run_a_gutter_away_where_it_is() {
    let mut spans = Vec::new();
    spans.push(make_span_text(72.0, 740.0, 60.0, 9.0, "left column", 9.0));
    let far = spans.len();
    spans.push(make_span_text(160.0, 740.0, 60.0, 9.0, "right column", 9.0));
    let mut left = vec![0usize];
    let mut right = vec![far];
    keep_continuations_with_their_line(&spans, 146.0, &mut left, &mut right);
    assert_eq!(right, vec![far]);
}

/// A long chain of abutting scripts and base-type runs on one line is
/// walked with work that grows with its length, not with its square: the
/// runs asked about are counted, not timed.
#[test]
fn test_pulling_a_long_chain_of_continuations_is_not_quadratic() {
    let run = |n: usize| {
        let mut spans = Vec::new();
        for k in 0..n {
            let x = 10.0 + 9.0 * k as f32;
            if k % 2 == 0 {
                spans.push(make_span_text(x, 700.0, 9.0, 9.0, "a", 9.0));
            } else {
                spans.push(make_span_text(x, 698.5, 9.0, 6.0, "b", 6.0));
            }
        }
        let mut left = vec![0usize];
        let mut right: Vec<usize> = (1..spans.len()).collect();
        CANDIDATES_EXAMINED.with(|c| c.set(0));
        pull_continuations(&spans, &mut left, &mut right, vec![0]);
        (CANDIDATES_EXAMINED.with(|c| c.get()), left.len())
    };
    let (small, _) = run(5_000);
    let (large, pulled) = run(10_000);
    assert!(pulled > 1, "the chain is followed");
    // Each run asks about at most `NEAR_CANDIDATES` others, and twice the
    // runs ask about no more than about twice as many.
    assert!(large <= NEAR_CANDIDATES * 10_000, "10k asked {large} candidates");
    // At most 2.4 times the work for twice the input: linear or
    // n log n growth stays under it, n^1.5 (2.83 times) does not.
    assert!(5 * large <= 12 * small.max(1), "5k asked {small} candidates, 10k asked {large}");
}

/// The abutment pass of a cut over many runs does not pair every left run
/// with every right run: the runs asked about are counted, not timed.
#[test]
fn test_a_cut_over_many_runs_is_not_quadratic() {
    let run = |n: usize| {
        let mut spans = Vec::new();
        for k in 0..n {
            spans.push(make_span_text(
                10.0 + (k % 50) as f32 * 4.0,
                700.0 - (k / 50) as f32,
                3.0,
                9.0,
                "w",
                9.0,
            ));
        }
        let mut left: Vec<usize> = (0..n / 2).collect();
        let mut right: Vec<usize> = (n / 2..n).collect();
        CANDIDATES_EXAMINED.with(|c| c.set(0));
        keep_continuations_with_their_line(&spans, 100.0, &mut left, &mut right);
        CANDIDATES_EXAMINED.with(|c| c.get())
    };
    let (small, large) = (run(10_000), run(20_000));
    assert!(large <= NEAR_CANDIDATES * 20_000, "20k asked {large} candidates");
    // At most 2.4 times the work for twice the input: linear or
    // n log n growth stays under it, n^1.5 (2.83 times) does not.
    assert!(
        5 * large <= 12 * small.max(1),
        "10k asked {small} candidates, 20k asked {large}"
    );
}

/// A caption under two side-by-side figures, drawn as one run that runs
/// across the gutter and ends in a kerned `V`, and the run `elocity` that
/// begins a point before that `V`'s advance ends. A column cut sorts runs
/// by left edge; it dealt `elocity` to the right column, which read it
/// after every line of that column — a word broken across a page's worth
/// of text.
#[test]
fn test_column_cut_keeps_a_kerned_word_tail_with_the_run_it_continues() {
    let strategy = XYCutStrategy::new();
    let mut spans = Vec::new();
    for k in 0..12 {
        let y = 700.0 - 12.0 * k as f32;
        spans.push(make_span_text(
            72.0,
            y,
            200.0,
            10.0,
            "left column words run along this line",
            10.0,
        ));
        spans.push(make_span_text(
            312.0,
            y,
            200.0,
            10.0,
            "right column words run along this line",
            10.0,
        ));
    }
    let caption = spans.len();
    spans.push(make_span_text(
        72.0,
        558.0,
        419.53,
        11.48,
        "Figure 29: (Left) Reference Darcy Velocity Field. (Right) Perturbed V",
        11.48,
    ));
    let tail = spans.len();
    spans.push(make_span_text(490.32, 558.0, 33.0, 11.48, "elocity", 11.48));
    let order: Vec<String> = strategy
        .partition_region(&spans)
        .into_iter()
        .flatten()
        .map(|s| s.text)
        .collect();
    let at = |text: &str| order.iter().position(|t| t == text).unwrap();
    assert_eq!(
        at(&spans[tail].text),
        at(&spans[caption].text) + 1,
        "the kerned tail of `Velocity` is read right after the run it \
             continues; order = {order:?}"
    );
}

/// A column cut moves a run across only when it continues a line in the
/// same type or as a script of it. An OCR'd newspaper's next column can
/// begin where a line of this one ends, its run a size larger and a
/// couple of points off the baseline; it is the other column's line.
#[test]
fn test_column_cut_leaves_a_larger_abutting_run_in_its_own_column() {
    let spans = vec![
        make_span_text(100.0, 500.0, 120.0, 7.0, "Cayuga, N. Y., resides", 7.0),
        make_span_text(220.0, 502.4, 60.0, 8.0, "as vermillion", 8.0),
        make_span_text(220.0, 500.0, 2.0, 7.0, "x", 7.0),
    ];
    let (mut left, mut right) = (vec![0], vec![1]);
    keep_continuations_with_their_line(&spans, 200.0, &mut left, &mut right);
    assert_eq!(right, vec![1], "a run a size larger is not this line's");
    // The same run in the same type does continue the line.
    let (mut left, mut right) = (vec![0], vec![2]);
    keep_continuations_with_their_line(&spans, 200.0, &mut left, &mut right);
    assert_eq!(left, vec![0, 2], "a run in the same type continues it");
}

/// A run beside a much larger one is no script of it. A calendar sets
/// each day's number at 22 pt and its first entry at 10 pt beside it,
/// 2.5 pt lower; read as the number's subscript, `3:00 Study Session`
/// was drawn across a row cut onto the day number's line.
#[test]
fn test_a_cell_entry_beside_a_large_day_number_is_not_its_script() {
    let spans = vec![
        make_span_text(322.02, 477.64, 17.12, 22.0, "  4", 22.0),
        make_span_text(339.14, 475.17, 94.59, 10.0, "  3:00 Study Session", 10.0),
    ];
    let (mut into, mut from) = (vec![0], vec![1]);
    pull_continuations(&spans, &mut into, &mut from, vec![0]);
    assert_eq!(from, vec![1], "the entry stays where the cut put it");
}

/// A rotated run's box is not laid out along page x, so where one ends
/// and the next begins on page x says nothing about its line. A vertical
/// sidebar set one run per word in two sizes was read as runs continuing
/// each other and broken into `B` / `288:` / `20210355`.
#[test]
fn test_rotated_runs_are_not_continued_across_a_cut() {
    let mut spans = vec![
        make_span_text(100.0, 300.0, 9.0, 9.0, "B", 9.0),
        make_span_text(109.0, 300.0, 9.0, 9.0, "288:", 9.0),
    ];
    for s in &mut spans {
        s.rotation_degrees = 90.0;
    }
    let (mut into, mut from) = (vec![0], vec![1]);
    pull_continuations(&spans, &mut into, &mut from, vec![0]);
    assert_eq!(from, vec![1], "a rotated run is left where the cut put it");
}

/// Consecutive lines of one paragraph in small print, the boxes of
/// eight-point lines on 10.4-point leading overlapping and a short line
/// among them, offer a projection valley; a row cut there split the
/// paragraph into blocks and the markdown converter broke it at each.
/// Lines that follow one another at the paragraph's leading, at one
/// margin and in one size, are not cut apart.
#[test]
fn test_row_cut_is_not_taken_between_lines_of_one_paragraph() {
    let strategy = XYCutStrategy::new();
    let mut spans = Vec::new();
    let lines = [
        ("The seal printed on the cover of this volume is the mark that", 300.0),
        ("the issuing office uses to show the text set out in it is the", 300.0),
        ("official version of the rules made by the office and in force", 300.0),
        ("on the date the volume was printed. Under the terms of part 4", 300.0),
        ("of the rules, the seal", 60.0),
        ("is evidence.", 50.0),
        ("It is not allowed to use the office seal or the printed title", 300.0),
        ("mark of the volume on any later printing of the text of this", 300.0),
        ("volume without the written permission of the issuing office", 300.0),
    ];
    for (k, (text, w)) in lines.iter().enumerate() {
        let y = 600.0 - 10.4 * k as f32;
        spans.push(make_span_text(192.0, y, *w, 11.0, text, 8.0));
    }
    let indices: Vec<usize> = (0..spans.len()).collect();
    if let Some((above, below)) = strategy.find_vertical_split_indexed(&spans, &indices) {
        panic!("a paragraph's lines were cut apart: {above:?} / {below:?}");
    }
}

/// A two-column page whose left column sets a line as several runs: the
/// runs that end the line begin past the midpoint between the columns'
/// starts. The column cut is where the right column's lines begin; cut at
/// the midpoint, the tails were read with the right column, inside its
/// sentences (`… two Sample Listed` / `is counted as an` / …).
#[test]
fn test_column_cut_keeps_a_left_line_tail_in_the_left_column() {
    let strategy = XYCutStrategy::new();
    let mut spans = Vec::new();
    for k in 0..14 {
        let y = 600.0 - 8.25 * k as f32;
        let w = if k == 3 { 204.36 } else { 200.0 };
        spans.push(make_span_text(36.0, y, w, 7.5, "left column words of the line", 7.5));
        spans.push(make_span_text(316.8, y, 230.0, 7.5, "right column words of the line", 7.5));
    }
    let tail = spans.len();
    spans.push(make_span_text(242.45, 600.0 - 8.25 * 3.0, 53.07, 7.5, "is counted as an", 7.5));
    let groups = strategy.partition_region(&spans);
    let tail_group = groups
        .iter()
        .find(|g| g.iter().any(|s| s.text == spans[tail].text))
        .unwrap();
    assert!(
        tail_group.iter().any(|s| (s.bbox.x - 36.0).abs() < 0.1)
            && tail_group.iter().all(|s| (s.bbox.x - 316.8).abs() > 0.1),
        "the tail of a left-column line is read with the left column, not the right"
    );
}

/// The order a tagged page's structure order is weighed against leaves
/// each run in the column its left edge puts it in. A line tail moved
/// back to its line's column there moved its marked-content sequence
/// across the page's widest gap, and a form whose tags read its panels in
/// order was read by geometry instead. The order that is read still
/// takes the tail back to its line.
#[test]
fn test_the_order_a_tag_order_is_weighed_against_keeps_runs_in_their_columns() {
    let strategy = XYCutStrategy::new();
    let mut spans = Vec::new();
    for k in 0..14 {
        let y = 600.0 - 8.25 * k as f32;
        let w = if k == 3 { 204.36 } else { 200.0 };
        spans.push(make_span_text(36.0, y, w, 7.5, "left column words of the line", 7.5));
        spans.push(make_span_text(316.8, y, 230.0, 7.5, "right column words of the line", 7.5));
    }
    spans.push(make_span_text(242.45, 600.0 - 8.25 * 3.0, 53.07, 7.5, "is counted as an", 7.5));
    let position = |ordered: &[TextSpan]| {
        let at = |p: &dyn Fn(&TextSpan) -> bool| ordered.iter().position(p).unwrap();
        let tail = at(&|s| s.text == "is counted as an");
        let first_right = at(&|s| (s.bbox.x - 316.8).abs() < 0.1);
        tail > first_right
    };
    let weighed = strategy.order_spans(spans.clone(), false);
    assert!(position(&weighed), "the tail stays in the column its left edge is in");
    let read: Vec<TextSpan> = strategy
        .apply(spans, &ReadingOrderContext::new())
        .unwrap()
        .into_iter()
        .map(|o| o.span)
        .collect();
    assert!(!position(&read), "the order that is read takes the tail to its line");
}

/// A scanned newspaper page: one column runs from the top while the
/// columns beside it begin lower, under a photograph. The row cut that
/// peels the top of that column off the columns below falls between two
/// lines of its paragraph, at its margin, size and leading; refused there,
/// the region was read row by row across its three columns
/// (`browse or zero in.` glued to the next column's `Such ready access`).
/// A paragraph's lines are kept together only in a region that is that
/// paragraph's column.
#[test]
fn test_row_cut_between_one_columns_lines_beside_other_columns_is_taken() {
    let mut spans = Vec::new();
    for k in 0..14 {
        let y = 600.0 - 8.64 * k as f32;
        spans.push(make_span_text(54.48, y, 88.0, 8.0, "left column line of text", 8.0));
    }
    for k in 0..10 {
        let y = 354.0 - 8.64 * k as f32;
        spans.push(make_span_text(182.6, y, 118.0, 8.0, "middle column line", 8.0));
        spans.push(make_span_text(308.4, y, 120.0, 8.0, "right column line", 8.0));
    }
    let indices: Vec<usize> = (0..spans.len()).collect();
    let (above, below): (Vec<usize>, Vec<usize>) =
        indices.iter().partition(|&&i| spans[i].bbox.y >= 495.0);
    assert!(
        !cut_runs_between_lines_of_one_paragraph(&spans, &indices, &above, &below),
        "a region holding other columns is cut where its bands meet"
    );
}

/// When the widest valley's cut runs between two lines of one paragraph,
/// the next widest is tried. A page set in one column, its running head
/// above it at another margin, had its widest valley between a heading
/// and the line under it; with that cut refused and no other tried, the
/// running head was read in the middle of the page.
#[test]
fn test_a_refused_row_cut_falls_back_to_the_next_valley() {
    let strategy = XYCutStrategy::new();
    let mut spans = vec![make_span_text(
        136.0,
        800.0,
        106.0,
        11.0,
        "Sample Example 008",
        11.0,
    )];
    for y in [765.0, 728.0, 698.0, 668.0, 638.0, 608.0] {
        spans.push(make_span_text(
            45.0,
            y,
            300.0,
            11.0,
            "a line of the page's single column",
            11.0,
        ));
    }
    let indices: Vec<usize> = (0..spans.len()).collect();
    let (above, _) = strategy
        .find_vertical_split_indexed(&spans, &indices)
        .expect("the running head is cut off the page");
    assert_eq!(above, vec![0], "the cut falls under the running head");
}

/// The position of the first run whose text starts with `start`.
fn read_at(order: &[TextSpan], start: &str) -> usize {
    order
        .iter()
        .position(|s| s.text.starts_with(start))
        .unwrap_or_else(|| panic!("{start:?} is read"))
}

/// Two heads on each side of a cut, each over a column of runs that
/// start under it: a row of column heads, read with its columns.
#[test]
fn test_a_row_of_heads_over_their_columns_heads_its_columns() {
    let mut spans = Vec::new();
    for (x, t) in [
        (45.0, "Quay"),
        (90.0, "Lock"),
        (233.0, "Weir"),
        (278.0, "Pier"),
    ] {
        spans.push(make_span_text(x, 795.0, 20.0, 8.0, t, 8.0));
        for k in 0..4 {
            let y = 787.0 - 5.3 * k as f32;
            spans.push(make_span_text(x, y, 30.0, 5.0, &format!("{t}{k}"), 5.0));
        }
    }
    let above = vec![0, 5, 10, 15];
    let below: Vec<usize> = (0..spans.len()).filter(|i| !above.contains(i)).collect();
    let (left, right): (Vec<usize>, Vec<usize>) =
        (0..spans.len()).partition(|&i| spans[i].bbox.x < 200.0);
    assert!(band_heads_its_columns(&spans, &above, &below, &left, &right, 5.0));
}

/// Heads centred over cells wider than they are: each cell starts a
/// little more than the body's em before its head, within the head's own
/// size. The heads still head their columns.
#[test]
fn test_heads_centred_over_wider_cells_head_their_columns() {
    let mut spans = Vec::new();
    for (x, t) in [
        (51.0, "Quay"),
        (96.0, "Lock"),
        (239.0, "Weir"),
        (284.0, "Pier"),
    ] {
        spans.push(make_span_text(x, 795.0, 15.0, 8.0, t, 8.0));
        for k in 0..4 {
            let y = 787.0 - 5.3 * k as f32;
            spans.push(make_span_text(x - 6.0, y, 28.0, 5.0, &format!("{t}{k}"), 5.0));
        }
    }
    let above = vec![0, 5, 10, 15];
    let below: Vec<usize> = (0..spans.len()).filter(|i| !above.contains(i)).collect();
    let (left, right): (Vec<usize>, Vec<usize>) =
        (0..spans.len()).partition(|&i| spans[i].bbox.x < 200.0);
    assert!(band_heads_its_columns(&spans, &above, &below, &left, &right, 5.0));
}

/// Spans of a page of two panels a side of a cut, each panel's heads
/// on one row over its cells, each panel's name over its heads, and
/// `over` set above the names. Returns the spans and the band's indices.
fn panels_under(over: &[(f32, f32, &str)]) -> (Vec<TextSpan>, Vec<usize>) {
    let mut spans = Vec::new();
    let mut band = Vec::new();
    for (x, t) in [
        (40.0, "Quay"),
        (160.0, "Lock"),
        (340.0, "Weir"),
        (460.0, "Pier"),
    ] {
        band.push(spans.len());
        spans.push(make_span_text(x, 790.0, 60.0, 10.0, t, 10.0));
        for k in 0..4 {
            let y = 778.0 - 12.0 * k as f32;
            spans.push(make_span_text(x, y, 50.0, 10.0, &format!("{t}{k}"), 10.0));
        }
    }
    for (x, t) in [(150.0, "Mooring"), (450.0, "Basin")] {
        band.push(spans.len());
        spans.push(make_span_text(x, 805.0, 40.0, 10.0, t, 10.0));
    }
    for &(x, w, t) in over {
        band.push(spans.len());
        spans.push(make_span_text(x, 830.0, w, 10.0, t, 10.0));
    }
    (spans, band)
}

/// A title over the panels' names over their heads: the names and the
/// heads head the panels and are read with them; the title, set to one
/// side of the cut, heads none and is read first.
#[test]
fn test_a_title_over_panel_names_is_no_head_of_the_panels() {
    let (spans, above) = panels_under(&[(200.0, 90.0, "Harbour Timetable")]);
    let below: Vec<usize> = (0..spans.len()).filter(|i| !above.contains(i)).collect();
    let (left, right): (Vec<usize>, Vec<usize>) =
        (0..spans.len()).partition(|&i| spans[i].bbox.x < 300.0);
    let mut heads = column_heads_of_band(&spans, &above, &below, &left, &right, 10.0);
    heads.sort_unstable();
    let mut want: Vec<usize> = above[..6].to_vec();
    want.sort_unstable();
    assert_eq!(heads, want);
}

/// A row with a run on each side of the cut, a line over the panels'
/// names but over none of them: no head of the panels.
#[test]
fn test_a_row_over_no_names_is_no_head_of_the_panels() {
    let (mut spans, mut above) = panels_under(&[]);
    for (x, t) in [(60.0, "Rope"), (520.0, "Tide")] {
        above.push(spans.len());
        spans.push(make_span_text(x, 818.0, 30.0, 10.0, t, 10.0));
    }
    let below: Vec<usize> = (0..spans.len()).filter(|i| !above.contains(i)).collect();
    let (left, right): (Vec<usize>, Vec<usize>) =
        (0..spans.len()).partition(|&i| spans[i].bbox.x < 300.0);
    let heads = column_heads_of_band(&spans, &above, &below, &left, &right, 10.0);
    assert_eq!(heads.len(), 6);
}

/// A running head in two pieces, one each side of the cut and each over
/// a panel's name, set apart above them: no head of the panels.
#[test]
fn test_a_running_head_set_apart_over_the_names_is_no_head_of_the_panels() {
    let (mut spans, mut above) = panels_under(&[]);
    for (x, t) in [(150.0, "Ferry"), (450.0, "17")] {
        above.push(spans.len());
        spans.push(make_span_text(x, 850.0, 30.0, 10.0, t, 10.0));
    }
    let below: Vec<usize> = (0..spans.len()).filter(|i| !above.contains(i)).collect();
    let (left, right): (Vec<usize>, Vec<usize>) =
        (0..spans.len()).partition(|&i| spans[i].bbox.x < 300.0);
    let heads = column_heads_of_band(&spans, &above, &below, &left, &right, 10.0);
    assert_eq!(heads.len(), 6);
}

/// A running head set in pieces on one side over panel labels: the
/// labels head the panels; the running head heads none and is read
/// first, as it is on every other page.
#[test]
fn test_a_running_head_over_panel_labels_is_no_head_of_the_panels() {
    let (spans, above) = panels_under(&[
        (400.0, 8.0, "A"),
        (410.0, 40.0, "PIERWAY"),
        (455.0, 85.0, "- TIDEMARK 3, 2023"),
    ]);
    let below: Vec<usize> = (0..spans.len()).filter(|i| !above.contains(i)).collect();
    let (left, right): (Vec<usize>, Vec<usize>) =
        (0..spans.len()).partition(|&i| spans[i].bbox.x < 300.0);
    let heads = column_heads_of_band(&spans, &above, &below, &left, &right, 10.0);
    assert_eq!(heads.len(), 6);
    assert!(above[6..].iter().all(|i| !heads.contains(i)));
}

/// Two names on each side of a cut, centred over prose whose lines all
/// start at their column's edge: a byline, not heads of columns.
#[test]
fn test_a_byline_over_prose_columns_heads_no_columns() {
    let mut spans = Vec::new();
    for (x, t) in [
        (80.0, "Ama Quay"),
        (170.0, "Bo Lock"),
        (330.0, "Cy Weir"),
        (420.0, "Di Pier"),
    ] {
        spans.push(make_span_text(x, 700.0, 50.0, 10.0, t, 10.0));
    }
    for k in 0..6 {
        let y = 670.0 - 12.0 * k as f32;
        spans.push(make_span_text(50.0, y, 240.0, 10.0, &format!("Lorem ipsum {k}"), 10.0));
        spans.push(make_span_text(310.0, y, 240.0, 10.0, &format!("Dolor sit {k}"), 10.0));
    }
    let above = vec![0, 1, 2, 3];
    let below: Vec<usize> = (4..spans.len()).collect();
    let (left, right): (Vec<usize>, Vec<usize>) =
        (0..spans.len()).partition(|&i| spans[i].bbox.x < 300.0);
    assert!(!band_heads_its_columns(&spans, &above, &below, &left, &right, 10.0));
}

/// One head on a side is no row of heads: a heading over each of two
/// columns may be the band's last line of a title block.
#[test]
fn test_one_head_on_a_side_heads_no_columns() {
    let mut spans = Vec::new();
    for (x, t) in [(50.0, "Quay"), (310.0, "Weir")] {
        spans.push(make_span_text(x, 700.0, 40.0, 10.0, t, 10.0));
        for k in 0..4 {
            let y = 688.0 - 12.0 * k as f32;
            spans.push(make_span_text(x, y, 200.0, 10.0, &format!("{t} line {k}"), 10.0));
        }
    }
    let above = vec![0, 5];
    let below: Vec<usize> = (0..spans.len()).filter(|i| !above.contains(i)).collect();
    let (left, right): (Vec<usize>, Vec<usize>) =
        (0..spans.len()).partition(|&i| spans[i].bbox.x < 300.0);
    assert!(!band_heads_its_columns(&spans, &above, &below, &left, &right, 10.0));
}

/// The texts of `order`, for failure messages.
fn texts_in(order: &[TextSpan]) -> Vec<&str> {
    order.iter().map(|s| s.text.as_str()).collect()
}

/// One run of a hand-built page, its box the size of its type.
fn page_run(x: f32, y: f32, w: f32, size: f32, text: &str) -> TextSpan {
    make_span_text(x, y, w, size, text, size)
}

/// Two columns of prose lines, the left at x 72, the right at x 320,
/// `rows` lines each from y 700 down, 12 pt apart.
fn two_prose_columns(rows: usize) -> Vec<TextSpan> {
    let mut spans = Vec::new();
    for k in 0..rows {
        let y = 700.0 - 12.0 * k as f32;
        spans.push(page_run(72.0, y, 210.0, 10.0, &format!("left garden line {k}")));
        spans.push(page_run(320.0, y, 210.0, 10.0, &format!("right river line {k}")));
    }
    spans
}

/// A display formula of stacked scripts set in small runs between two
/// paragraphs of the left column is read where it stands: after the
/// paragraph before it, before the paragraph after it, and the left
/// column before the right.
#[test]
fn test_a_formula_of_stacked_scripts_in_the_left_column_is_read_where_it_stands() {
    let mut spans = Vec::new();
    for k in 0..3 {
        let y = 700.0 - 12.0 * k as f32;
        spans.push(page_run(72.0, y, 210.0, 10.0, &format!("before line {k}")));
    }
    for (x, y, w, size, t) in [
        (110.0, 652.0, 8.0, 10.0, "R"),
        (120.0, 652.0, 6.0, 10.0, "="),
        (130.0, 650.0, 10.0, 14.0, "S"),
        (131.0, 664.0, 8.0, 7.0, "12"),
        (129.0, 641.0, 12.0, 7.0, "m=1"),
        (144.0, 652.0, 4.0, 10.0, "r"),
        (148.0, 649.0, 5.0, 7.0, "m"),
    ] {
        spans.push(page_run(x, y, w, size, t));
    }
    for k in 0..3 {
        let y = 620.0 - 12.0 * k as f32;
        spans.push(page_run(72.0, y, 210.0, 10.0, &format!("after line {k}")));
    }
    for k in 0..8 {
        let y = 700.0 - 12.0 * k as f32;
        spans.push(page_run(320.0, y, 210.0, 10.0, &format!("right line {k}")));
    }
    let order = XYCutStrategy::new().order_spans(spans, true);
    let formula = read_at(&order, "R");
    assert!(
        read_at(&order, "before line 2") < formula
            && formula < read_at(&order, "after line 0")
            && read_at(&order, "after line 2") < read_at(&order, "right line 0"),
        "the formula is read where it stands: {:?}",
        texts_in(&order)
    );
}

/// Two columns on shared baselines, the left narrow (x 72 to 182) in a
/// smaller type, the right wide (from 230); a right line ends in a word
/// part completed by the right column's next line. The
/// word part is read at its own line's end, before the right column's
/// next line, which completes it.
#[test]
fn test_a_word_part_at_a_wide_columns_line_end_is_read_with_that_column() {
    let mut spans = Vec::new();
    let left = [
        "Wind blows hard on the",
        "ridge in every month",
        "and the walkers lean",
        "into it as they climb",
        "up to the high cairn,",
        "where they rest a while",
        "out of the cold wind",
        "and look at the view",
        "over the lakes below",
        "before the way down.",
    ];
    let right = [
        "Each season brings its own weather to the moun-",
        "tains, and walkers carry warm coats all year.",
        "Clouds gather over the peaks by the afternoon.",
        "Snow lies on the high paths until late spring.",
        "The huts stay open for the summer walkers only.",
        "In the autumn the bracken turns a deep red.",
        "Deer come down to the valley in the winter.",
        "The farmers bring their sheep to the low fields.",
        "Then the first snow closes the mountain roads.",
        "Only the bravest walkers go up in the dark days.",
    ];
    for (k, t) in left.iter().enumerate() {
        spans.push(page_run(72.0, 700.0 - 12.0 * k as f32, 110.0, 9.0, t));
    }
    for (k, t) in right.iter().enumerate() {
        spans.push(page_run(230.0, 700.0 - 12.0 * k as f32, 300.0, 10.0, t));
    }
    let order = XYCutStrategy::new().order_spans(spans, true);
    assert_eq!(
        read_at(&order, "tains"),
        read_at(&order, "Each season") + 1,
        "the word part is completed by its own column: {:?}",
        texts_in(&order)
    );
}

/// Address cards in three columns: each card's lines are read one after
/// another, not row by row across the cards.
#[test]
fn test_address_cards_in_three_columns_are_read_card_by_card() {
    let cards = [
        [
            "Harbour Office",
            "Mary Stone",
            "12 Quay Street",
            "Port Hill",
        ],
        ["Garden Centre", "Tom Reed", "4 Orchard Lane", "Green Vale"],
        ["Railway Museum", "Anna Field", "9 Station Road", "Old Town"],
    ];
    let mut spans = vec![page_run(72.0, 740.0, 120.0, 14.0, "Local Services")];
    for (c, x) in [72.0, 250.0, 428.0].iter().enumerate() {
        for (k, t) in cards[c].iter().enumerate() {
            spans.push(page_run(*x, 700.0 - 14.0 * k as f32, 100.0, 12.0, t));
        }
    }
    let order = XYCutStrategy::new().order_spans(spans, true);
    for card in &cards {
        let at = read_at(&order, card[0]);
        for (k, line) in card.iter().enumerate() {
            assert_eq!(
                read_at(&order, line),
                at + k,
                "a card is read whole: {:?}",
                texts_in(&order)
            );
        }
    }
}

/// A two-column page set a word per run, a small table of figures at
/// the top of the right column, the columns' lines level below it: each
/// column's lines are read one after another.
#[test]
fn test_prose_beside_a_table_at_the_head_of_a_column_is_read_column_by_column() {
    let mut spans = Vec::new();
    for (r, (a, b)) in [("Oats", "14"), ("Barley", "22"), ("Wheat", "31")]
        .iter()
        .enumerate()
    {
        let y = 700.0 - 12.0 * r as f32;
        spans.push(page_run(320.0, y, 30.0, 10.0, a));
        spans.push(page_run(440.0, y, 12.0, 10.0, b));
    }
    let words = ["the", "farm", "grows", "three", "crops", "each", "year"];
    for k in 0..8 {
        let y = 700.0 - 12.0 * k as f32;
        let mut x = 72.0;
        for w in words {
            spans.push(page_run(x, y, 5.0 * w.len() as f32, 10.0, &format!("{w}{k}")));
            x += 5.0 * w.len() as f32 + 3.0;
        }
        if k >= 4 {
            let mut x = 320.0;
            for w in words {
                spans.push(page_run(x, y, 5.0 * w.len() as f32, 10.0, &format!("R{w}{k}")));
                x += 5.0 * w.len() as f32 + 3.0;
            }
        }
    }
    let order = XYCutStrategy::new().order_spans(spans, true);
    assert!(
        read_at(&order, "year7") < read_at(&order, "Rthe4"),
        "the left column is read before the right column's prose: {:?}",
        texts_in(&order)
    );
    assert_eq!(
        read_at(&order, "Rthe5"),
        read_at(&order, "Ryear4") + 1,
        "the right column's lines follow one another: {:?}",
        texts_in(&order)
    );
}

/// A reference on an invisible text layer, set as two runs on one
/// baseline half an em apart in a narrow column beside a column of
/// titles: its numbers are read right after its letters.
#[test]
fn test_a_reference_in_two_runs_on_an_invisible_layer_keeps_them_together() {
    let invisible = |x: f32, y: f32, w: f32, t: &str| {
        let mut s = page_run(x, y, w, 8.0, t);
        s.render_mode = 3;
        s
    };
    let mut spans = Vec::new();
    for k in 0..6 {
        let y = 700.0 - 10.0 * k as f32;
        spans.push(invisible(60.0, y, 160.0, &format!("index entry about boats {k}")));
        spans.push(invisible(310.0, y, 150.0, &format!("title of a chapter {k}")));
    }
    spans.push(invisible(240.0, 650.0, 20.0, "R T."));
    spans.push(invisible(264.0, 650.0, 24.0, "12/18"));
    let order = XYCutStrategy::new().order_spans(spans, true);
    assert_eq!(
        read_at(&order, "12/18"),
        read_at(&order, "R T.") + 1,
        "the reference's numbers follow its letters: {:?}",
        texts_in(&order)
    );
}

/// Figure labels standing over both columns are a band over them; the
/// columns under it are then read one after the other, the left whole.
#[test]
fn test_figure_labels_over_two_columns_leave_the_left_column_whole() {
    let mut spans = vec![
        page_run(170.0, 570.0, 40.0, 7.5, "Pump"),
        page_run(205.0, 556.0, 60.0, 7.5, "Pond inlet 1"),
        page_run(290.0, 540.0, 30.0, 6.5, "Weir 2"),
        page_run(338.0, 526.0, 25.0, 7.5, "Sluice"),
        page_run(286.0, 502.0, 90.0, 7.5, "Mill race outlet"),
    ];
    spans.extend(two_prose_columns(8).into_iter().map(|mut s| {
        s.bbox.y -= 260.0;
        s
    }));
    let order = XYCutStrategy::new().order_spans(spans, true);
    assert!(
        read_at(&order, "left garden line 7") < read_at(&order, "right river line 0"),
        "the left column is read whole before the right: {:?}",
        texts_in(&order)
    );
}

/// Two charts with their captions side by side stand over a paragraph across
/// the measure. The widest gap runs through the charts, their few marks above
/// it; the cut goes between the captions and the paragraph instead.
#[test]
fn test_a_figures_open_middle_does_not_keep_it_with_the_text_below() {
    let mut spans = vec![make_span_text(100.0, 700.0, 20.0, 7.0, "100", 7.0)];
    for line in 0..8 {
        let y = 500.0 - 9.0 * line as f32;
        spans.push(make_span_text(72.0, y, 180.0, 7.0, "caption of the chart on the left", 7.0));
        spans.push(make_span_text(
            320.0,
            y - 4.0,
            180.0,
            7.0,
            "caption of the chart on the right",
            7.0,
        ));
    }
    let figure = spans.len();
    for line in 0..6 {
        let y = 390.0 - 12.0 * line as f32;
        let text = "paragraph lines running across the measure underneath both neighbouring charts";
        spans.push(make_span_text(72.0, y, 428.0, 10.0, text, 10.0));
    }
    let indices: Vec<usize> = (0..spans.len()).collect();
    let strategy = XYCutStrategy::new();
    let (above, below) = strategy
        .row_cut_past_a_lopsided_gap(&spans, &indices)
        .expect("the figure is cut from the paragraph");
    assert_eq!(above, indices[..figure]);
    assert_eq!(below, indices[figure..]);
    // Text of one size throughout is no figure over its paragraph.
    for span in &mut spans {
        span.font_size = 10.0;
    }
    assert!(strategy
        .row_cut_past_a_lopsided_gap(&spans, &indices)
        .is_none());
}

/// Rows of two words that stand very far apart: each of thousands of regions is as wide
/// as the page. The projections of the page are bounded together, and no word is lost.
#[test]
fn test_projections_of_many_wide_regions_are_bounded_together() {
    let page = |reach: f32| -> Vec<TextSpan> {
        (0..4096)
            .flat_map(|row| {
                let y = row as f32 * 14.0;
                [
                    make_span_text(0.0, y, 20.0, 10.0, "word", 10.0),
                    make_span_text(reach, y, 5.0, 10.0, "b", 10.0),
                ]
            })
            .collect()
    };
    let spans = page(95_000.0);
    let start = crate::test_clock::thread_cpu();
    let ordered = XYCutStrategy::new().order_spans(spans.clone(), true);
    let taken = crate::test_clock::thread_cpu().saturating_sub(start);
    assert_eq!(ordered.len(), spans.len());
    assert!(taken < std::time::Duration::from_secs(20), "{taken:?}");
    // The next page has its own.
    assert_eq!(PROJECTION_WORK_LEFT.get(), Some(MAX_PROJECTION_WORK));
}

/// What a partition has left is spent once: then nothing more is projected.
#[test]
fn test_projection_work_is_refused_once_it_is_spent() {
    let _scope = PageDirectionScope::enter();
    assert!(take_projection_work(MAX_PROJECTION_WORK - 1));
    {
        let _inner = PageDirectionScope::enter();
        assert!(!take_projection_work(2));
    }
    assert!(!take_projection_work(1));
}

/// What a look at every pair of runs of a row finds is found for the whole row at once.
#[test]
fn test_runs_that_continue_others_across_a_corridor_are_found() {
    let mut state = 3_u32;
    let mut next = |below: u32| {
        state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        (state >> 16) % below
    };
    let corridor = (40.0, 60.0);
    let mut found = [0; 2];
    for _ in 0..4000 {
        let mut row: Vec<RowRun> = (0..next(7))
            .map(|_| {
                let left = next(100) as f32;
                let ends = left + next(30) as f32 / 2.0;
                (left, ends, next(3) > 0, next(8) as f32 / 2.0, ends)
            })
            .collect();
        row.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
        let expected = row.iter().any(|r| {
            r.2 && r.0 < corridor.1
                && r.1 > corridor.0
                && row
                    .iter()
                    .any(|l| l.1 <= r.0 + 0.5 && r.0 - l.1 <= 1.5 * r.3 && l.0 < r.0)
        });
        let row: Vec<&RowRun> = row.iter().collect();
        assert_eq!(a_run_in_the_corridor_continues_another(&row, corridor), expected, "{row:?}");
        found[usize::from(expected)] += 1;
    }
    assert!(found.iter().all(|&times| times > 100), "{found:?}");
}

/// A position joins the cluster that a look at each of them in turn finds first.
#[test]
fn test_positions_join_the_first_cluster_near_them() {
    let mut state = 9_u32;
    let mut next = |below: u32| {
        state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        (state >> 16) % below
    };
    let mut clusters = Clusters::default();
    let mut expected: Vec<(f32, usize)> = Vec::new();
    for _ in 0..5000 {
        let x = next(30_000) as f32 / 7.0 - 1000.0;
        let held = match expected.iter_mut().find(|(c, _)| (*c - x).abs() <= 30.0) {
            Some(c) => {
                c.0 = (c.0 * c.1 as f32 + x) / (c.1 as f32 + 1.0);
                c.1 += 1;
                c.1
            },
            None => {
                expected.push((x, 1));
                1
            },
        };
        assert_eq!(clusters.add(x, 30.0), held);
    }
    assert_eq!(clusters.clusters, expected);
}

/// A position without end is in a cluster of its own, each time.
#[test]
fn test_a_position_without_end_is_near_no_cluster() {
    let mut clusters = Clusters::default();
    for x in [
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::MAX,
    ] {
        assert_eq!(clusters.add(x, 30.0), 1, "{x}");
    }
    assert_eq!(clusters.add(f32::MAX, 30.0), 2);
    assert_eq!(clusters.add(0.0, 30.0), 1);
    assert_eq!(clusters.add(20.0, 30.0), 2);
}

/// The text on the baseline of each row is found without a walk over the other rows.
#[test]
fn test_the_rows_of_a_long_table_are_compared_in_linear_time() {
    const ROWS: usize = 20_000;
    let mut spans = Vec::new();
    for row in 0..ROWS {
        let y = 15.0 * row as f32;
        // A label, and a value that ends at 400 or begins a fixed gap after the label.
        let label = 50.0 + (row % 5) as f32 * 10.0;
        for (x, width) in [(20.0, label), (380.0, 20.0), (label + 60.0, 30.0)] {
            spans.push(TextSpan {
                text: "7,50".to_string(),
                bbox: Rect::new(x, y, width, 10.0),
                font_size: 10.0,
                ..Default::default()
            });
        }
    }
    let every_third = |from: usize| (from..3 * ROWS).step_by(3).collect::<Vec<usize>>();
    let [labels, values, after] = [0, 1, 2].map(every_third);
    let started = crate::test_clock::thread_cpu();
    assert!(is_a_column_of_values(&spans, &labels, &values));
    assert!(rows_each_one_line_with_a_wide_space(&spans, &labels, &after));
    assert!(!rows_each_one_line_with_a_wide_space(&spans, &labels, &values));
    let took = crate::test_clock::thread_cpu().saturating_sub(started);
    assert!(took < std::time::Duration::from_secs(3), "{took:?}");
}
