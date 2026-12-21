use crate::layout::whitespace_cover::Bx;
use crate::layout::TextSpan;

fn run(text: &str, x: f32, y: f32, width: f32) -> TextSpan {
    TextSpan {
        text: text.to_string(),
        font_size: 10.0,
        bbox: crate::geometry::Rect::new(x, y, width, 10.0),
        ..TextSpan::default()
    }
}

fn sized(text: &str, x: f32, y: f32, size: f32) -> TextSpan {
    TextSpan {
        text: text.to_string(),
        font_size: size,
        bbox: crate::geometry::Rect::new(x, y, 8.0 * text.len() as f32 * size / 16.0, size),
        ..TextSpan::default()
    }
}

#[test]
fn test_two_lines_of_chrome_are_never_run_together() {
    // The second line of a foot set close under the first and indented:
    // no soft wrap, no word space, and boxes that share no height.
    let first = run("approval of the unit", 72.0, 40.0, 200.0);
    let second = run("Phone line", 100.0, 29.0, 60.0);
    assert_eq!(
        super::PdfDocument::chrome_rows_text(&[first, second]),
        "approval of the unit\nPhone line"
    );
    // One line: a word space, or none, never a line break.
    let left = run("Label", 72.0, 40.0, 30.0);
    let right = run("value", 104.0, 40.5, 30.0);
    assert!(!super::PdfDocument::chrome_rows_text(&[left, right]).contains('\n'));
}

#[test]
fn test_blocks_set_side_by_side_are_each_read_whole() {
    // A large title on the left; three small lines on the right, the
    // first above the title's baseline. In row order.
    let mut runs = vec![
        sized("first small line", 450.0, 826.0, 10.0),
        sized("Title in a large face", 50.0, 822.0, 20.0),
        sized("second small line", 450.0, 817.0, 10.0),
        sized("third small line", 450.0, 808.0, 10.0),
    ];
    super::PdfDocument::read_side_by_side_blocks_whole(&mut runs);
    let order: Vec<&str> = runs.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(
        order,
        [
            "Title in a large face",
            "first small line",
            "second small line",
            "third small line"
        ]
    );
}

#[test]
fn test_two_runs_on_one_line_across_a_gap_keep_their_order() {
    // A running head's two ends on one baseline: no block is stacked.
    let mut runs = vec![
        sized("Right end", 450.0, 760.0, 9.0),
        sized("Left end", 50.0, 760.0, 9.0),
        sized("Middle piece", 250.0, 760.5, 9.0),
    ];
    let before: Vec<String> = runs.iter().map(|s| s.text.clone()).collect();
    super::PdfDocument::read_side_by_side_blocks_whole(&mut runs);
    let after: Vec<String> = runs.iter().map(|s| s.text.clone()).collect();
    assert_eq!(after, before);
}

#[test]
fn test_side_by_side_blocks_of_a_right_to_left_page_read_from_the_right() {
    let mut runs = vec![
        sized("\u{05d0}\u{05d1}\u{05d2} \u{05d3}\u{05d4}", 450.0, 826.0, 10.0),
        sized("\u{05d5}\u{05d6}\u{05d7} \u{05d8}", 50.0, 822.0, 20.0),
        sized("\u{05d9}\u{05da}\u{05db} \u{05dc}", 450.0, 817.0, 10.0),
    ];
    super::PdfDocument::read_side_by_side_blocks_whole(&mut runs);
    assert_eq!(runs[0].bbox.x, 450.0);
    assert_eq!(runs[1].bbox.x, 450.0);
    assert_eq!(runs[2].bbox.x, 50.0);
}

#[test]
fn test_a_gutter_with_the_next_columns_lines_against_it_parts_columns() {
    // The host's run ends at 250, the tail starts at 330; the gutter runs
    // 260..312 down the page, the next column's lines start at 312.
    let spans = vec![
        run("left column line", 50.0, 500.0, 200.0),
        run("y = x", 330.0, 500.0, 30.0),
        run("right column line of words", 312.0, 520.0, 200.0),
    ];
    let gutter = [Bx {
        x0: 260.0,
        y0: 100.0,
        x1: 312.0,
        y1: 700.0,
    }];
    let tail = |k: usize| k == 1;
    assert!(crate::PdfDocument::separator_parts_columns(
        &gutter, &spans, 250.0, 330.0, 500.0, 10.0, &tail
    ));
}

#[test]
fn test_the_blank_over_a_flush_right_number_parts_no_columns() {
    // The column's shorter lines leave a blank above the number at its
    // right edge; past the blank is the number alone, and the next column
    // starts well past it.
    let spans = vec![
        run("x = y + z ,", 50.0, 500.0, 226.0),
        run("(2)", 288.0, 500.0, 12.0),
        run("right column line of words", 312.0, 520.0, 200.0),
    ];
    let blank = [Bx {
        x0: 276.0,
        y0: 470.0,
        x1: 288.0,
        y1: 600.0,
    }];
    let tail = |k: usize| k == 1;
    assert!(!crate::PdfDocument::separator_parts_columns(
        &blank, &spans, 276.0, 288.0, 500.0, 10.0, &tail
    ));
    // Nor do the tail's own runs, however wide, part it from its host.
    let spans = vec![
        run("x =", 50.0, 500.0, 20.0),
        run("a + b + c + d + e + f", 90.0, 500.0, 120.0),
    ];
    let gap = [Bx {
        x0: 70.0,
        y0: 470.0,
        x1: 90.0,
        y1: 600.0,
    }];
    assert!(!crate::PdfDocument::separator_parts_columns(
        &gap, &spans, 70.0, 90.0, 500.0, 10.0, &tail
    ));
}

/// Whether a blank strip parts two columns is asked of the runs that
/// start at its right edge: a page of a thousand runs elsewhere is not
/// read for it, and the answer is the one a scan of every run gives.
#[test]
fn test_a_blank_strip_is_set_only_against_the_runs_at_its_edge() {
    let mut spans: Vec<crate::layout::TextSpan> = (0..1_000)
        .map(|i| run("left column line", 50.0, 100.0 + (i % 500) as f32, 150.0))
        .collect();
    spans.push(run("right column line of words", 312.0, 520.0, 200.0));
    let gutter = [Bx {
        x0: 260.0,
        y0: 100.0,
        x1: 312.0,
        y1: 700.0,
    }];
    crate::work::reset();
    assert!(crate::PdfDocument::separator_parts_columns(
        &gutter,
        &spans,
        250.0,
        330.0,
        500.0,
        10.0,
        &|_| false
    ));
    let read = crate::work::count(crate::work::Work::SeparatorRuns);
    assert!(read <= 50, "{read} runs were read for one blank strip on a page of 1,001");
}

/// A rule or figure is kept as an obstacle only where no text stands on
/// it, and that is asked of the text near it: a thousand rules over a
/// page of two thousand runs are not each set against every run.
#[test]
fn test_a_drawn_rule_is_set_only_against_the_text_near_it() {
    let mut drawn: Vec<Bx> = (0..1_000)
        .map(|i| {
            let y = 10.0 + 2.0 * i as f32;
            Bx {
                x0: 40.0,
                y0: y,
                x1: 560.0,
                y1: y + 0.5,
            }
        })
        .collect();
    // Two thousand centres in the gaps between the rules, and one on the
    // fifth rule.
    let mut centres: Vec<(f32, f32)> = (0..2_000)
        .map(|i| (50.0 + (i % 500) as f32, 11.0 + (i % 999) as f32 * 2.0))
        .collect();
    centres.push((300.0, 18.25));
    crate::work::reset();
    crate::PdfDocument::retain_boxes_over_no_text(&mut drawn, &centres);
    let read = crate::work::count(crate::work::Work::ObstacleCentres);
    assert_eq!(drawn.len(), 999, "the rule under text goes, the others stay");
    assert!(read <= 20 * 1_000, "{read} centres were read for 1,000 rules");
}

/// The indexed test answers as a scan of every run, for boxes, sizes and
/// strips that are not finite numbers too.
#[test]
fn test_the_runs_by_left_edge_answer_as_a_scan_of_every_run() {
    let mut state = 5u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let r = (state >> 33) as u32;
        match r % 31 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            _ => ((r >> 6) % 600) as f32 - 50.0,
        }
    };
    let scan = |separators: &[Bx],
                spans: &[crate::layout::TextSpan],
                l: f32,
                r: f32,
                y: f32,
                h: f32,
                ex: &dyn Fn(usize) -> bool| {
        separators.iter().any(|g| {
            g.x0 >= l - 0.5
                && g.x1 <= r + 0.5
                && g.y0 <= y + h
                && g.y1 >= y
                && spans.iter().enumerate().any(|(k, s)| {
                    let em = s.font_size.max(1.0);
                    !ex(k)
                        && s.bbox.left() >= g.x1 - 0.5
                        && s.bbox.left() <= g.x1 + em
                        && s.bbox.width > 4.0 * em
                        && s.bbox.y.max(g.y0) <= s.bbox.top().min(g.y1)
                })
        })
    };
    for _ in 0..300 {
        let n = 1 + (next().abs() as usize % 30);
        let spans: Vec<crate::layout::TextSpan> = (0..n)
            .map(|_| {
                let mut s = run("w", next(), next(), next().abs());
                s.font_size = next().abs() / 20.0;
                s
            })
            .collect();
        let by_left = super::SpansByLeft::new(&spans);
        for _ in 0..10 {
            let separators: Vec<Bx> = (0..3)
                .map(|_| Bx {
                    x0: next(),
                    y0: next(),
                    x1: next(),
                    y1: next(),
                })
                .collect();
            let (l, r, y, h) = (next(), next(), next(), next().abs());
            let ex = |k: usize| k % 7 == 3;
            assert_eq!(
                crate::PdfDocument::separator_parts_columns_in(
                    &separators,
                    &spans,
                    &by_left,
                    l,
                    r,
                    y,
                    h,
                    &ex
                ),
                scan(&separators, &spans, l, r, y, h, &ex),
            );
        }
    }
}
