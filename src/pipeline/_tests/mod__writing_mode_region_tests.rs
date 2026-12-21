use super::*;
use crate::geometry::Rect;

fn span(text: &str, x: f32, y: f32, wmode: u8) -> TextSpan {
    TextSpan {
        text: text.to_string(),
        bbox: Rect::new(x, y, 10.0, 12.0),
        font_size: 12.0,
        wmode,
        ..TextSpan::default()
    }
}

#[test]
fn test_the_vote_counts_characters_not_runs() {
    // Ten one-glyph vertical runs against two long horizontal ones.
    let mut spans: Vec<TextSpan> = (0..10)
        .map(|i| span("x", 100.0, 700.0 - 12.0 * i as f32, 1))
        .collect();
    spans.push(span("a long horizontal run of the body", 200.0, 700.0, 0));
    spans.push(span("another long horizontal run here", 200.0, 680.0, 0));
    assert!(!is_vertical_majority(&spans));
    // Two long vertical columns against ten one-glyph horizontal runs.
    let mut spans: Vec<TextSpan> = (0..10)
        .map(|i| span("y", 300.0 + 12.0 * i as f32, 40.0, 0))
        .collect();
    spans.push(span("一二三四五六七八九十一二三四五", 520.0, 700.0, 1));
    spans.push(span("甲乙丙丁戊己庚辛壬癸甲乙丙丁戊", 490.0, 700.0, 1));
    assert!(is_vertical_majority(&spans));
}

/// A column of vertical writing `height` tall.
fn column(text: &str, x: f32, y: f32, height: f32) -> TextSpan {
    TextSpan {
        bbox: Rect::new(x, y, 12.0, height),
        ..span(text, x, y, 1)
    }
}

#[test]
fn test_a_page_of_one_mode_does_not_split() {
    let spans = vec![span("abc", 10.0, 10.0, 0), span("def", 10.0, 30.0, 0)];
    assert!(split_writing_regions(&spans).is_none());
}

#[test]
fn test_a_run_among_the_columns_stays_with_them() {
    let spans = vec![
        column("一二三四五六", 100.0, 600.0, 100.0),
        column("七八九十", 112.0, 600.0, 100.0),
        // Upright digits inside the block's extent.
        span("12", 104.0, 650.0, 0),
        // A folio well below it.
        span("Page 3", 100.0, 40.0, 0),
    ];
    let regions = split_writing_regions(&spans).expect("two regions");
    assert_eq!(regions.len(), 2);
    assert!(regions[0].vertical);
    assert_eq!(regions[0].spans.len(), 3);
    assert!(!regions[1].vertical);
    assert_eq!(regions[1].spans[0].text, "Page 3");
}

#[test]
fn test_separate_vertical_blocks_do_not_swallow_the_text_between_them() {
    // A header cell at the top left, another at the foot on the right, and
    // the body between them in horizontal lines: the union of the two
    // cells covers the body, but the body is in neither block.
    let mut spans = vec![
        column("一二三四五六", 40.0, 700.0, 80.0),
        column("甲乙丙丁戊己", 540.0, 60.0, 80.0),
    ];
    for i in 0..6 {
        spans.push(span("a body line of the page text", 120.0, 600.0 - 40.0 * i as f32, 0));
    }
    let regions = split_writing_regions(&spans).expect("three regions");
    assert_eq!(regions.len(), 3);
    // The upper cell first, then the body, then the lower cell.
    assert!(regions[0].vertical && regions[0].spans[0].text.starts_with('一'));
    assert!(!regions[1].vertical);
    assert_eq!(regions[1].spans.len(), 6);
    assert!(regions[2].vertical && regions[2].spans[0].text.starts_with('甲'));
}

/// Runs `f` on a thread and fails the test if it has not finished within
/// `secs` seconds; a hang is a failure, not a stuck test run.
fn within<T: Send + 'static>(secs: u64, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(std::time::Duration::from_secs(secs))
        .unwrap_or_else(|_| panic!("did not finish within {secs} s"))
}

#[test]
fn test_hostile_coordinates_are_clamped_and_every_span_is_placed() {
    let huge = [
        1.0e30_f32,
        -1.0e30,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MAX,
    ];
    let mut spans: Vec<TextSpan> = Vec::new();
    for (i, &v) in huge.iter().enumerate() {
        spans.push(column("一二三", v, 500.0 - 20.0 * i as f32, 40.0));
        spans.push(column("四五六", 100.0 + 20.0 * i as f32, v, 40.0));
        spans.push(TextSpan {
            bbox: Rect::new(v, v, v, v),
            ..span("hostile", 0.0, 0.0, 0)
        });
        spans.push(TextSpan {
            bbox: Rect::new(100.0, 300.0, v, 12.0),
            ..span("wide", 0.0, 0.0, 1)
        });
    }
    spans.push(span("Page 1", 200.0, 20.0, 0));
    let count = spans.len();
    let regions = within(20, move || split_writing_regions(&spans));
    let regions = regions.expect("a page with both modes splits");
    let placed: usize = regions.iter().map(|r| r.spans.len()).sum();
    assert_eq!(placed, count, "every span lands in a region");
}

#[test]
fn test_fifty_thousand_glyphs_on_one_spot_are_joined_in_linear_time() {
    // The box pairs tested are counted, not timed: a quadratic join tests
    // every glyph against every other (1.25e9 pairs), a bounded one at most
    // a fixed number per glyph per cell, and doubling the glyphs about
    // doubles the pairs.
    let run = |n: usize| {
        let mut spans: Vec<TextSpan> = (0..n).map(|_| column("一", 200.0, 400.0, 12.0)).collect();
        spans.push(span("Page 1", 20.0, 20.0, 0));
        crate::utils::work_count::reset();
        let regions = split_writing_regions(&spans).expect("two regions");
        assert_eq!(regions.len(), 2);
        assert_eq!(regions[0].spans.len(), n);
        crate::utils::work_count::steps()
    };
    let (small, large) = (run(25_000), run(50_000));
    // A glyph's box spans a few grid cells, each tested against at most
    // `MAX_ENTRIES_SCANNED_PER_CELL` entries.
    assert!(large <= 50_000 * 9 * MAX_ENTRIES_SCANNED_PER_CELL, "{large} pairs tested");
    // At most 2.4 times the work for twice the input: linear or
    // n log n growth stays under it, n^1.5 (2.83 times) does not.
    assert!(5 * large <= 12 * small.max(1), "25k: {small} pairs, 50k: {large}");
}

#[test]
fn test_twenty_thousand_separate_blocks_and_runs_are_ordered_and_placed_quickly() {
    // A lattice of 20 000 one-glyph vertical items, 100 apart, and 20 000
    // horizontal runs between them.
    let mut spans: Vec<TextSpan> = Vec::new();
    for row in 0..100 {
        for col in 0..200 {
            spans.push(column("一", 100.0 * col as f32, 100.0 * row as f32, 12.0));
            spans.push(span("run", 100.0 * col as f32 + 50.0, 100.0 * row as f32 + 50.0, 0));
        }
    }
    let count = spans.len();
    let regions = within(30, move || split_writing_regions(&spans)).expect("regions");
    assert_eq!(regions.len(), 20_001);
    assert_eq!(regions.iter().map(|r| r.spans.len()).sum::<usize>(), count);
}

#[test]
fn test_a_page_of_twenty_thousand_vertical_glyphs_is_split_with_bounded_work() {
    // Columns of 500 one-glyph runs, and a folio. The box pairs tested are
    // counted, not timed: doubling the columns about doubles them.
    let run = |columns: usize| {
        let mut spans: Vec<TextSpan> = Vec::new();
        for col in 0..columns {
            for row in 0..500 {
                spans.push(span("一", 20.0 + 14.0 * col as f32, 7000.0 - 14.0 * row as f32, 1));
            }
        }
        spans.push(span("Page 1", 300.0, 0.0, 0));
        crate::utils::work_count::reset();
        let regions = split_writing_regions(&spans).expect("two regions");
        assert_eq!(regions.len(), 2);
        crate::utils::work_count::steps()
    };
    let (small, large) = (run(20), run(40));
    assert!(large <= 20_000 * 9 * MAX_ENTRIES_SCANNED_PER_CELL, "{large} pairs tested");
    // At most 2.4 times the work for twice the input: linear or
    // n log n growth stays under it, n^1.5 (2.83 times) does not.
    assert!(5 * large <= 12 * small.max(1), "20 columns: {small} pairs, 40: {large}");
}
