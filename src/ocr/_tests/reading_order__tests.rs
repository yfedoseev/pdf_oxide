use super::*;

fn b(left: f32, top: f32, width: f32, height: f32) -> TextBox {
    TextBox {
        left,
        top,
        right: left + width,
        bottom: top + height,
        rtl: false,
    }
}

fn flat(lines: &[Line]) -> Vec<usize> {
    lines
        .iter()
        .flat_map(|l| l.members.iter().copied())
        .collect()
}

/// Every index appears exactly once, whatever the boxes hold.
fn assert_permutation(boxes: &[TextBox]) {
    let mut seen = flat(&arrange(boxes, false));
    seen.sort_unstable();
    assert_eq!(seen, (0..boxes.len()).collect::<Vec<_>>());
}

#[test]
fn test_boxes_on_one_baseline_form_one_line_left_to_right() {
    let boxes = [
        b(300.0, 5.0, 80.0, 20.0),
        b(0.0, 0.0, 80.0, 20.0),
        b(150.0, 2.0, 80.0, 22.0),
    ];
    let lines = arrange(&boxes, false);
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0].members, vec![1, 2, 0]);
}

/// The line test is relative to the boxes' heights, so the same page
/// scanned at twice the resolution groups the same way.
#[test]
fn test_line_grouping_does_not_depend_on_the_resolution() {
    let page = |s: f32| {
        vec![
            b(0.0, 0.0, 200.0 * s, 20.0 * s),
            b(250.0 * s, 4.0 * s, 100.0 * s, 20.0 * s),
            b(0.0, 30.0 * s, 300.0 * s, 20.0 * s),
        ]
    };
    for scale in [0.25, 1.0, 2.0, 8.0] {
        let lines = arrange(&page(scale), false);
        assert_eq!(
            lines.iter().map(|l| l.members.clone()).collect::<Vec<_>>(),
            vec![vec![0, 1], vec![2]],
            "scale {scale}"
        );
    }
}

#[test]
fn test_two_columns_are_read_one_after_the_other() {
    let mut boxes = Vec::new();
    for row in 0..6 {
        boxes.push(b(0.0, row as f32 * 30.0, 200.0, 20.0));
    }
    for row in 0..6 {
        boxes.push(b(260.0, row as f32 * 30.0 + 3.0, 200.0, 20.0));
    }
    let order = flat(&arrange(&boxes, false));
    assert_eq!(order, (0..12).collect::<Vec<_>>());
    // Right to left pages read the right column first.
    let rtl = flat(&arrange(&boxes, true));
    assert_eq!(rtl, (6..12).chain(0..6).collect::<Vec<_>>());
}

#[test]
fn test_a_heading_across_two_columns_is_read_before_them() {
    let mut boxes = vec![b(0.0, 0.0, 460.0, 30.0)];
    for row in 0..4 {
        boxes.push(b(0.0, 60.0 + row as f32 * 30.0, 200.0, 20.0));
    }
    for row in 0..4 {
        boxes.push(b(260.0, 60.0 + row as f32 * 30.0, 200.0, 20.0));
    }
    boxes.push(b(0.0, 260.0, 460.0, 20.0));
    let order = flat(&arrange(&boxes, false));
    assert_eq!(order, (0..10).collect::<Vec<_>>());
}

/// Short cells in rows are a table: the rows stay rows.
#[test]
fn test_a_table_of_short_cells_keeps_its_rows() {
    let mut boxes = Vec::new();
    for row in 0..5 {
        for col in 0..3 {
            boxes.push(b(col as f32 * 120.0, row as f32 * 30.0, 40.0, 20.0));
        }
    }
    let lines = arrange(&boxes, false);
    assert_eq!(lines.len(), 5);
    assert!(lines.iter().all(|l| l.members.len() == 3));
}

#[test]
fn test_a_wide_gap_between_lines_opens_a_paragraph() {
    let boxes = [
        b(0.0, 0.0, 300.0, 20.0),
        b(0.0, 24.0, 300.0, 20.0),
        b(0.0, 48.0, 300.0, 20.0),
        b(0.0, 120.0, 300.0, 20.0),
        b(0.0, 144.0, 300.0, 20.0),
    ];
    let lines = arrange(&boxes, false);
    let breaks: Vec<bool> = lines.iter().map(|l| l.break_before).collect();
    assert_eq!(breaks, vec![false, false, false, true, false]);
}

/// Evenly loose leading is not a paragraph break between every line.
#[test]
fn test_even_leading_does_not_open_paragraphs() {
    let boxes: Vec<TextBox> = (0..6)
        .map(|r| b(0.0, r as f32 * 45.0, 300.0, 20.0))
        .collect();
    assert!(arrange(&boxes, false).iter().all(|l| !l.break_before));
}

/// The old rule compared with a 10-pixel band and was not transitive;
/// this arrangement sorts on keys, so hostile input only has to come
/// out as a permutation, without a panic.
#[test]
fn test_hostile_boxes_are_placed_exactly_once() {
    let nan = f32::NAN;
    let boxes = [
        b(10.0, 0.0, 5.0, 2.0),
        b(5.0, 8.0, 5.0, 2.0),
        b(0.0, 16.0, 5.0, 2.0),
        TextBox {
            left: nan,
            top: 0.0,
            right: 4.0,
            bottom: 4.0,
            rtl: false,
        },
        TextBox {
            left: 0.0,
            top: f32::INFINITY,
            right: 4.0,
            bottom: 4.0,
            rtl: false,
        },
        b(1e30, -1e30, 1e30, 1e30),
        b(7.0, 23.0, 0.0, 0.0),
        b(7.0, 23.0, 0.0, 0.0),
    ];
    assert_permutation(&boxes);
    assert_permutation(&[]);
}

#[test]
fn test_fifty_thousand_boxes_are_arranged_quickly() {
    let boxes: Vec<TextBox> = (0..50_000)
        .map(|i| b((i % 7) as f32 * 90.0, (i / 7) as f32 * 14.0, 80.0, 12.0))
        .collect();
    let start = crate::test_clock::thread_cpu();
    let lines = arrange(&boxes, false);
    assert_eq!(flat(&lines).len(), 50_000);
    assert!(
        crate::test_clock::thread_cpu()
            .saturating_sub(start)
            .as_secs()
            < 5,
        "{:?}",
        crate::test_clock::thread_cpu().saturating_sub(start)
    );
}
