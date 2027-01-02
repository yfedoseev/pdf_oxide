fn sized_at(text: &str, x: f32, w: f32, y: f32, size: f32) -> crate::model::TextSpan {
    crate::model::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, y, w, size),
        font_size: size,
        ..Default::default()
    }
}

/// The pieces of a raised run, the first ones moved onto the line (their
/// drawn baseline kept in `snap_shift`) and the last left where it was
/// drawn: the last continues the one before as drawn and shares its row,
/// and the run under them keeps its own.
#[test]
fn test_the_rest_of_a_raised_run_goes_to_the_row_of_its_moved_pieces() {
    let mut p1 = sized_at("ab", 120.0, 8.0, 500.0, 7.0);
    p1.snap_shift = 4.0;
    let mut p2 = sized_at("c", 128.0, 4.0, 500.0, 7.0);
    p2.snap_shift = 4.0;
    let spans = vec![
        sized_at("the line", 70.0, 40.0, 500.0, 10.0),
        sized_at("x", 112.0, 4.0, 500.0, 10.0),
        p1,
        p2,
        sized_at("de", 132.0, 8.0, 504.0, 7.0),
        sized_at("fg", 120.0, 14.0, 496.0, 7.0),
        sized_at("goes on", 145.0, 30.0, 500.0, 10.0),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let (rows, seeds) = snap_rows(&spans, &idx);
    assert_eq!(seeds[4], seeds[2], "the last piece is left on a row of its own: {rows:?}");
    assert_ne!(seeds[5], seeds[2], "the run under them joined the line: {rows:?}");
}

/// A radical sign raised over its radicand on the line below, drawn
/// from where the line's `/` ends to where its `2` begins, nearer the
/// line above by its baseline: it is read on the line its pen went
/// through.
#[test]
fn test_a_glyph_between_two_pieces_of_a_line_is_on_that_line() {
    let spans = vec![
        sized_at("assemble the rows from the single parts", 316.69, 245.4, 154.12, 9.96),
        sized_at("\u{221a}", 312.97, 8.30, 150.41, 9.96),
        sized_at("of parts. We set out a method to", 54.0, 261.19, 154.12, 9.96),
        sized_at(")", 302.46, 3.87, 142.17, 9.96),
        sized_at("/", 307.99, 4.98, 142.17, 9.96),
        sized_at("2 (up to the small terms) is made by", 321.27, 240.82, 142.17, 9.96),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(rows[1], rows[4], "the sign is on the line below: {rows:?}");
    assert_ne!(rows[1], rows[0], "{rows:?}");
    // A glyph meeting only one piece's end stays where its baseline is.
    let lone = vec![
        sized_at("assemble the rows from the single parts", 316.69, 245.4, 154.12, 9.96),
        sized_at("\u{221a}", 312.97, 8.30, 150.41, 9.96),
        sized_at("/", 307.99, 4.98, 142.17, 9.96),
        sized_at("2 (up to the small terms) is made by", 340.0, 200.0, 142.17, 9.96),
    ];
    let idx: Vec<usize> = (0..lone.len()).collect();
    let rows = snap_baselines_to_rows(&lone, &idx);
    assert_ne!(rows[1], rows[2], "{rows:?}");
}

/// A glyph whose edges meet two pieces of a line but which stands below
/// it, as the next line's period or an index under a sign does, is not
/// lifted into the line.
#[test]
fn test_a_glyph_below_two_pieces_of_a_line_stays_on_its_own_line() {
    let spans = vec![
        sized_at("assemble the rows from the single parts", 316.69, 245.4, 154.12, 9.96),
        sized_at(".", 312.97, 8.30, 134.0, 9.96),
        sized_at("of parts. We set out a method to", 54.0, 261.19, 154.12, 9.96),
        sized_at(")", 302.46, 3.87, 142.17, 9.96),
        sized_at("/", 307.99, 4.98, 142.17, 9.96),
        sized_at("2 (up to the small terms) is made by", 321.27, 240.82, 142.17, 9.96),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_ne!(rows[1], rows[4], "the glyph below was lifted into the line: {rows:?}");
}

/// A sign over smaller pieces whose edges meet its own, as a sum over
/// its limits, stays on its line: the pieces are its limits' row.
#[test]
fn test_a_sign_over_its_smaller_limits_stays_on_its_line() {
    let spans = vec![
        sized_at("we write the sum of the terms as", 72.0, 150.0, 154.15, 9.96),
        sized_at("[i]q =", 226.0, 30.0, 154.15, 9.96),
        sized_at("S", 262.0, 10.52, 154.15, 9.96),
        sized_at("itqt.", 278.0, 20.0, 154.15, 9.96),
        sized_at("t", 259.0, 3.0, 146.4, 6.97),
        sized_at("in[D]", 272.52, 16.0, 146.4, 6.97),
        sized_at("and the next line of the text runs on", 72.0, 200.0, 136.0, 9.96),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(rows[2], rows[1], "the sum left its line: {rows:?}");
    assert_ne!(rows[2], rows[4], "the sum went down to its limits: {rows:?}");
}

/// A word of a tightly set text layer, placed word by word, whose edges
/// meet two words of the next line by chance, was drawn with its own
/// line, before the next line's words: it stays on its line.
#[test]
fn test_a_word_drawn_before_the_next_lines_pieces_stays_on_its_line() {
    let word = |text: &str, x: f32, w: f32, y: f32, seq: usize| crate::model::TextSpan {
        sequence: seq,
        ..sized_at(text, x, w, y, 6.0)
    };
    let spans = vec![
        word("Pebble", 90.2, 17.1, 501.2, 0),
        word("on", 109.0, 8.4, 501.2, 1),
        word("Harbour,", 121.8, 23.2, 501.2, 2),
        word("rests", 147.4, 15.0, 501.2, 3),
        word("by the", 106.0, 15.8, 495.4, 4),
        word("Grey", 124.0, 18.3, 495.4, 5),
        word("Shore", 145.0, 20.0, 495.4, 6),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(rows[2], rows[0], "the word stays on its line: {rows:?}");
    assert_ne!(rows[2], rows[4], "{rows:?}");
    // Drawn between the two pieces, it is on their line.
    let mut between = spans.clone();
    between[2].sequence = 5;
    between[5].sequence = 6;
    between[6].sequence = 7;
    let rows = snap_baselines_to_rows(&between, &idx);
    assert_eq!(rows[2], rows[4], "{rows:?}");
    // The two pieces drawn in the other order, the run between them in
    // the drawing as well: it is on their line just the same.
    let mut reversed = spans.clone();
    reversed[6].sequence = 4;
    reversed[2].sequence = 5;
    reversed[4].sequence = 6;
    let rows = snap_baselines_to_rows(&reversed, &idx);
    assert_eq!(rows[2], rows[4], "{rows:?}");
    // A run with no drawing order beside drawn pieces gives no evidence:
    // it is on their line, as before the drawing order was read.
    let mut unordered = spans.clone();
    unordered[2].sequence = 0;
    let rows = snap_baselines_to_rows(&unordered, &idx);
    assert_eq!(rows[2], rows[4], "{rows:?}");
}

/// A glyph drawn with runs of its own row meeting its edges, as each
/// glyph of a line drawn one at a time is, stays on its row even where
/// its edges also meet two pieces of the line under it.
#[test]
fn test_a_glyph_with_neighbours_on_its_row_stays_on_it() {
    let spans = vec![
        sized_at("ab", 300.0, 12.97, 150.41, 9.96),
        sized_at("c", 312.97, 8.30, 150.41, 9.96),
        sized_at("de", 321.27, 12.0, 150.41, 9.96),
        sized_at("of parts. We set out a method to", 54.0, 261.19, 154.12, 9.96),
        sized_at("/", 307.99, 4.98, 142.17, 9.96),
        sized_at("2 (up to the small terms) is made by", 321.27, 240.82, 142.17, 9.96),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_ne!(rows[1], rows[4], "a glyph of its own row was moved: {rows:?}");
}

/// Thousands of runs drawn on one pair of edges, on alternating
/// baselines, are placed without comparing every pair: the pass looks
/// at a few runs on each edge.
#[test]
fn test_runs_stacked_on_one_edge_are_placed_in_bounded_work() {
    let n = 6000usize;
    let mut spans = Vec::with_capacity(n);
    for k in 0..n {
        let y = if k % 2 == 0 { 700.0 } else { 693.0 };
        spans.push(sized_at("ab", 100.0 + (k % 3) as f32 * 10.0, 10.0, y, 10.0));
    }
    let idx: Vec<usize> = (0..n).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(rows.len(), n);
}

/// A long line of one size, drawn left to right, has one baseline and
/// top: finding its row visits each edge once, not each run so far.
#[test]
fn test_a_long_row_of_one_size_visits_each_edge_once() {
    let n = 2000usize;
    let spans: Vec<crate::model::TextSpan> = (0..n)
        .map(|k| crate::model::TextSpan {
            text: "w".to_string(),
            bbox: crate::geometry::Rect::new(k as f32 * 8.0, 700.0, 6.0, 10.0),
            font_size: 10.0,
            ..Default::default()
        })
        .collect();
    let idx: Vec<usize> = (0..n).collect();
    let _ = snap_probe::take();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert!(rows.windows(2).all(|w| w[0] == w[1]), "one row");
    let visits = snap_probe::take();
    assert!(visits < n * 4, "{visits} visits for {n} runs");
}

/// Runs drawn over one another at one point each keep a row of their own
/// (a line drawn over another is not one line), all at one baseline. A
/// later run's nearest is the first of them, so the others need not be
/// gathered: the rows gathered grow with the runs, not their square.
#[test]
fn test_runs_drawn_over_one_another_gather_rows_in_linear_work() {
    let gathered = |n: usize| {
        let spans: Vec<crate::model::TextSpan> = (0..n)
            .map(|k| sized_at(&format!("w{k}"), 100.0, 12.0, 400.0, 9.0))
            .collect();
        let idx: Vec<usize> = (0..n).collect();
        crate::work::reset();
        let (_, seeds) = snap_rows(&spans, &idx);
        let opened: std::collections::HashSet<usize> = seeds.iter().copied().collect();
        assert_eq!(opened.len(), n, "each run drawn over another opens a row of its own");
        crate::work::count(crate::work::Work::RowsGathered)
    };
    let (small, large) = (gathered(250), gathered(2_000));
    assert!(
        large <= 11 * small.max(1),
        "250 runs gathered {small} rows, 2,000 gathered {large}"
    );
}

/// The nearest-row search leaves out only rows that cannot win: on pages
/// of runs drawn over one another at a few points, in several sizes and
/// in sizes a thousandth of a point apart, some raised or lowered as
/// scripts, some on lines a little apart, the rows are those of the full
/// gathering.
#[test]
fn test_rows_snapped_by_the_nearest_search_are_the_full_gathering_s() {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = move |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    for page in 0..300 {
        let n = 20 + next(60) as usize;
        // On some pages far out, where a point is wider than the search's
        // rounding slack.
        let far = if page % 5 == 0 { 300_000.0 } else { 0.0 };
        let points: Vec<(f32, f32)> = (0..1 + next(4))
            .map(|_| (50.0 + next(8) as f32 * 30.0, far + 700.0 - next(6) as f32 * 11.0))
            .collect();
        let spans: Vec<crate::model::TextSpan> = (0..n)
            .map(|k| {
                let (x, y) = points[next(points.len() as u64) as usize];
                // Sizes from 6 to 30 pt (heights more than twice apart,
                // whose distance is the baseline's alone), and sizes a
                // thousandth apart.
                let size = [
                    6.0,
                    9.0,
                    9.0,
                    9.0,
                    12.0,
                    9.001,
                    9.0 + next(9) as f32 * 0.001,
                    24.0,
                    30.0,
                ][next(9) as usize];
                // Some a tenth of an em of 9 pt off, the edge of the band
                // a stack mate is not looked for in.
                let shift =
                    [0.0, 0.0, 0.0, 2.5, -2.0, 0.4, 1.0, 9.6, -3.6, 0.9, -0.9][next(11) as usize];
                // Some on a half-point column's edge or just either side
                // of it, where the stack-mate search's columns begin.
                let dx = [0.0, 0.0, 0.0, 7.0, 13.0, 0.25, 0.49, 0.5, 0.51][next(9) as usize];
                // Some narrower than 0.15 em, so their ends are in reach
                // of a run drawn at the same point.
                let width = [0.5, 1.5, 3.0, 6.0, 10.0, 14.0][next(6) as usize];
                // Some one glyph long, which may be pieces of a stacked
                // delimiter.
                let text = if next(5) == 0 {
                    "x".to_string()
                } else {
                    format!("r{k}")
                };
                let mut span = sized_at(&text, x + dx, width, y + shift, size);
                // Some rotated, some raised by a rise.
                span.rotation_degrees = [0.0, 0.0, 0.0, 0.0, 90.0][next(5) as usize];
                span.text_rise = [0.0, 0.0, 0.0, 0.1][next(4) as usize];
                // Some invisible (an OCR layer's), whose ends begin no
                // continuation.
                span.render_mode = [0, 0, 0, 0, 3][next(5) as usize];
                span
            })
            .collect();
        // Some pages with a run at no number's place or an endless one.
        let mut spans = spans;
        if page % 7 == 3 {
            let k = next(n as u64) as usize;
            match next(7) {
                4 => spans[k].bbox.height = 3e38,
                5 => spans.iter_mut().for_each(|span| span.bbox.height = 0.0),
                6 => spans.iter_mut().for_each(|span| span.bbox.y -= 720.0),
                0 => spans[k].bbox.x = f32::NAN,
                1 => spans[k].bbox.y = f32::NAN,
                2 => spans[k].bbox.y = f32::INFINITY,
                _ => spans[k].bbox.height = f32::NAN,
            }
        }
        let idx: Vec<usize> = (0..n).collect();
        let with = snap_rows_impl(&spans, &idx, None);
        // The snapping as it was: every row in reach gathered, every run
        // near a baseline walked.
        FULL_GATHERING.with(|c| c.set(true));
        LINEAR_BASELINE_WALKS.with(|c| c.set(true));
        KEEP_EVERY_END.with(|c| c.set(true));
        let without = snap_rows_impl(&spans, &idx, None);
        FULL_GATHERING.with(|c| c.set(false));
        LINEAR_BASELINE_WALKS.with(|c| c.set(false));
        KEEP_EVERY_END.with(|c| c.set(false));
        // Compared as printed: a row's baseline may be no number, which
        // equals nothing.
        assert_eq!(format!("{with:?}"), format!("{without:?}"), "page {page}: the rows differ");
    }
}

/// Runs drawn over one another in two sizes, the larger first, and in
/// sizes that drift by a thousandth of a point from run to run: each
/// still opens a row of its own at one point, and the rows gathered for
/// them grow with the runs, not their square.
#[test]
fn test_runs_drawn_over_one_another_in_several_sizes_gather_rows_in_linear_work() {
    let gathered = |n: usize, size_of: &dyn Fn(usize) -> f32| {
        let spans: Vec<crate::model::TextSpan> = (0..n)
            .map(|k| sized_at(&format!("w{k}"), 100.0, 12.0, 400.0, size_of(k)))
            .collect();
        let idx: Vec<usize> = (0..n).collect();
        crate::work::reset();
        let (_, seeds) = snap_rows(&spans, &idx);
        let opened: std::collections::HashSet<usize> = seeds.iter().copied().collect();
        assert_eq!(opened.len(), n, "each run drawn over another opens a row of its own");
        crate::work::count(crate::work::Work::RowsGathered)
    };
    // Two runs in three of the larger size, so that size is the modal
    // one and its rows are laid down first.
    let two_sizes = |k: usize| if k.is_multiple_of(3) { 9.0 } else { 12.0f32 };
    let drifting = |k: usize| 9.0f32 + k as f32 * 0.001;
    for (name, size_of) in [
        ("two sizes", &two_sizes as &dyn Fn(usize) -> f32),
        ("drifting", &drifting),
    ] {
        let (small, large) = (gathered(250, size_of), gathered(2_000, size_of));
        assert!(
            large <= 11 * small.max(1),
            "{name}: 250 runs gathered {small} rows, 2,000 gathered {large}"
        );
    }
}

/// Narrow runs drawn at one point in sizes a thousandth of a point
/// apart overlap too little to keep apart, so they join one row whose
/// entries at their common baseline grow with every run; reading them
/// for each later run made the search quadratic. The row is the
/// nearest at that baseline, so its other entries are not read.
#[test]
fn test_narrow_runs_joining_one_row_at_one_point_are_placed_in_linear_work() {
    let gathered = |n: usize| {
        let spans: Vec<crate::model::TextSpan> = (0..n)
            .map(|k| sized_at(&format!("w{k}"), 100.0, 1.5, 400.0, 6.0 + k as f32 * 0.001))
            .collect();
        let idx: Vec<usize> = (0..n).collect();
        crate::work::reset();
        let (_, seeds) = snap_rows(&spans, &idx);
        let opened: std::collections::HashSet<usize> = seeds.iter().copied().collect();
        assert_eq!(opened.len(), 1, "the runs join one row");
        crate::work::count(crate::work::Work::RowsGathered)
    };
    let (small, large) = (gathered(250), gathered(2_000));
    assert!(large <= 11 * small.max(1), "250 runs read {small} entries, 2,000 read {large}");
}

/// Runs narrower than 0.15 em drawn at one point end within the reach
/// of the end lookup from the point, so every later run read every
/// earlier run's end: whether each opens a row of its own (3 pt wide at
/// 24 pt, past the overlap a row keeps apart) or all join one (0.5 pt
/// at 6 pt), the entries read grow with the runs, not their square.
#[test]
fn test_narrow_runs_stacked_at_one_point_read_ends_in_linear_work() {
    let read = |n: usize, width: f32, size: f32| {
        let spans: Vec<crate::model::TextSpan> = (0..n)
            .map(|k| sized_at(&format!("w{k}"), 100.0, width, 400.0, size))
            .collect();
        let idx: Vec<usize> = (0..n).collect();
        crate::work::reset();
        let _ = snap_rows(&spans, &idx);
        crate::work::count(crate::work::Work::RowsGathered)
            + crate::work::count(crate::work::Work::SnapMembers)
    };
    for (name, width, size) in [("own rows", 3.0, 24.0), ("one row", 0.5, 6.0)] {
        let (small, large) = (read(250, width, size), read(2_000, width, size));
        assert!(large <= 11 * small.max(1), "{name}: 250 runs read {small}, 2,000 read {large}");
    }
}

/// Pairs stacked at one point, a narrow base and a smaller run beginning
/// at its end, raised past the row tolerance as a script is. With as many
/// runs of each size the smaller is the modal one and its runs are laid
/// down first, so no base's end is read for them: a run's end is read
/// only for a later run smaller than its size group's largest. The ends
/// read grow with the pairs, not their square. (Laid down the other way
/// round, bases first, every script reads every base's end.)
#[test]
fn test_scripts_beyond_the_tolerance_over_stacked_narrow_bases_read_ends_in_linear_work() {
    let read = |pairs: usize| {
        let mut spans: Vec<crate::model::TextSpan> = Vec::new();
        for k in 0..pairs {
            spans.push(sized_at(&format!("b{k}"), 100.0, 1.5, 400.0, 24.0));
            spans.push(sized_at(&format!("s{k}"), 101.5, 1.0, 409.6, 14.0));
        }
        let idx: Vec<usize> = (0..spans.len()).collect();
        crate::work::reset();
        let _ = snap_rows(&spans, &idx);
        crate::work::count(crate::work::Work::RowsGathered)
            + crate::work::count(crate::work::Work::SnapMembers)
    };
    let (small, large) = (read(250), read(2_000));
    assert!(large <= 11 * small.max(1), "250 pairs read {small}, 2,000 read {large}");
}

/// Narrow runs of two sizes stacked at one point, the larger size laid
/// down first (it is the modal one): the bases, no wider than the
/// overlap a space test needs, join one row, and each smaller run
/// beginning at their end is read against that row. Every placed base
/// entered its own end, so each smaller run read every base's end and
/// every run on its baseline. The work grows with the runs, not their
/// square; and the same with bases 3 pt wide, each a row of its own.
#[test]
fn test_narrow_runs_of_two_sizes_stacked_at_one_point_are_snapped_in_linear_work() {
    for (name, width, script_x) in [("narrow", 1.5f32, 101.5f32), ("3 pt", 3.0, 103.0)] {
        let read = |bases: usize| {
            let mut spans: Vec<crate::model::TextSpan> = Vec::new();
            for k in 0..bases {
                spans.push(sized_at(&format!("b{k}"), 100.0, width, 400.0, 24.0));
            }
            for k in 0..bases / 2 {
                spans.push(sized_at(&format!("s{k}"), script_x, 1.0, 409.6, 14.0));
            }
            let idx: Vec<usize> = (0..spans.len()).collect();
            crate::work::reset();
            let rows = snap_rows(&spans, &idx);
            let work = crate::work::count(crate::work::Work::RowsGathered)
                + crate::work::count(crate::work::Work::SnapMembers)
                + crate::work::count(crate::work::Work::BaselineNeighbours);
            (rows, work)
        };
        let (rows_small, small) = read(250);
        let (rows_large, large) = read(2_000);
        assert_eq!(rows_small.0.len(), 375);
        assert_eq!(rows_large.0.len(), 3_000);
        assert!(large <= 11 * small.max(1), "{name}: 250 bases cost {small}, 2,000 cost {large}");
    }
}

/// A page of invisible text (an OCR layer, `Tr` 3) begins no
/// continuation, so no row is ever looked for by a run's end in full:
/// the full end index is never filled.
#[test]
fn test_a_page_of_invisible_runs_fills_no_full_end_index() {
    let spans: Vec<crate::model::TextSpan> = (0..400)
        .map(|k| {
            let mut s = sized_at(
                &format!("w{k}"),
                72.0 + (k % 8) as f32 * 60.0,
                40.0,
                700.0 - (k / 8) as f32 * 12.0,
                10.0,
            );
            s.render_mode = 3;
            s
        })
        .collect();
    let idx: Vec<usize> = (0..spans.len()).collect();
    crate::work::reset();
    let rows = snap_rows(&spans, &idx);
    assert_eq!(rows.0.len(), spans.len(), "every run gets a row");
    assert_eq!(
        crate::work::count(crate::work::Work::EndEntries),
        0,
        "run ends entered in a full end index nothing reads"
    );
}

/// Lines of runs set side by side: the nearest row of each run is
/// found by reading the sets by baseline and top outward from its edges,
/// each set and direction sought once, not once more for every value read.
#[test]
fn test_the_nearest_row_is_found_seeking_each_set_once_per_direction() {
    let mut spans: Vec<crate::model::TextSpan> = Vec::new();
    for line in 0..60 {
        for k in 0..5 {
            spans.push(sized_at(
                &format!("w{line}x{k}"),
                72.0 + 60.0 * k as f32,
                40.0,
                700.0 - 11.0 * line as f32,
                10.0,
            ));
        }
    }
    let idx: Vec<usize> = (0..spans.len()).collect();
    crate::work::reset();
    let _ = snap_rows(&spans, &idx);
    let seeks = crate::work::count(crate::work::Work::RowSeeks);
    assert!(
        seeks <= 4 * spans.len(),
        "{seeks} seeks for {} runs: more than one per set and direction",
        spans.len()
    );
}

/// Lines of words in one size, one-glyph words among them: no run is a
/// script of another, so the indexes kept for scripts (the runs by
/// baseline, the one-glyph runs by column) are never read and never
/// built.
#[test]
fn test_a_page_without_scripts_builds_no_script_index() {
    let mut spans: Vec<crate::model::TextSpan> = Vec::new();
    for line in 0..40 {
        for k in 0..6 {
            let text = if k == 2 {
                "a".to_string()
            } else {
                format!("w{line}x{k}")
            };
            spans.push(sized_at(
                &text,
                72.0 + 70.0 * k as f32,
                40.0,
                700.0 - 14.0 * line as f32,
                10.0,
            ));
        }
    }
    let idx: Vec<usize> = (0..spans.len()).collect();
    crate::work::reset();
    let _ = snap_rows(&spans, &idx);
    assert_eq!(
        crate::work::count(crate::work::Work::SnapIndexEntries),
        0,
        "runs entered in script indexes on a page without scripts"
    );
}

/// A column of one-glyph runs of one font at one x: the pieces of a
/// stacked delimiter are found with work that grows with the pieces,
/// not their square, whether the pieces touch (each one a piece) or are
/// drawn over one another (none).
#[test]
fn test_the_pieces_of_a_tall_column_of_one_glyph_runs_are_found_in_linear_work() {
    for (name, pitch) in [("touching", 9.0f32), ("overprinted", 0.0)] {
        let read = |pieces: usize| {
            let spans: Vec<crate::model::TextSpan> = (0..pieces)
                .map(|k| sized_at("x", 100.0, 5.0, 700.0 - pitch * k as f32, 10.0))
                .collect();
            let idx: Vec<usize> = (0..spans.len()).collect();
            crate::work::reset();
            let _ = snap_rows(&spans, &idx);
            crate::work::count(crate::work::Work::StackedPieceComparisons)
        };
        let (small, large) = (read(250), read(2_000));
        assert!(
            large <= 11 * small.max(1),
            "{name}: 250 pieces compared {small}, 2,000 compared {large}"
        );
    }
}

/// A run of the row's size, starting past everything on the row, is no
/// script of any member and overlaps none: nothing needs comparing.
#[test]
fn test_runs_drawn_left_to_right_are_not_compared_with_their_row() {
    let n = 500usize;
    let spans: Vec<crate::model::TextSpan> = (0..n)
        .map(|k| crate::model::TextSpan {
            text: "word".to_string(),
            bbox: crate::geometry::Rect::new(k as f32 * 30.0, 700.0, 25.0, 10.0),
            font_size: 10.0,
            ..Default::default()
        })
        .collect();
    let idx: Vec<usize> = (0..n).collect();
    let _ = snap_probe::take_member_walks();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert!(rows.windows(2).all(|w| w[0] == w[1]), "one row");
    assert_eq!(snap_probe::take_member_walks(), 0);
}

/// A smaller run overlapping earlier ones on the row, a script above
/// its base and runs set back are still judged as they were.
#[test]
fn test_a_script_and_an_overlap_are_still_found_on_a_row() {
    let run = |text: &str, x: f32, y: f32, width: f32, size: f32| crate::model::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, y, width, size),
        font_size: size,
        ..Default::default()
    };
    let spans = vec![
        run("base", 72.0, 700.0, 40.0, 10.0),
        run("2", 112.0, 703.0, 4.0, 7.0),
        run("next", 117.0, 700.0, 30.0, 10.0),
        run("overprinted", 72.0, 700.2, 40.0, 10.0),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let _ = snap_probe::take_member_walks();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(rows[0], rows[1], "the script joins its base's row");
    assert_eq!(rows[0], rows[2], "the rest of the line joins it");
    assert_ne!(rows[0], rows[3], "a run over the same space keeps its own row");
    assert!(snap_probe::take_member_walks() > 0, "those were compared");
}

/// A run is blank exactly when trimming it leaves nothing, for every
/// character, alone and beside a letter.
#[test]
fn test_a_blank_run_is_what_trimming_empties() {
    assert!(is_blank(""));
    for c in (0..=0x10FFFFu32).filter_map(char::from_u32) {
        let alone = c.to_string();
        assert_eq!(is_blank(&alone), alone.trim().is_empty(), "{c:?}");
        let beside = format!("{c}x{c}");
        assert_eq!(is_blank(&beside), beside.trim().is_empty(), "{c:?}");
    }
}

/// Two overlapping runs ask whether they are stacked: a question about
/// the pair, not one to answer by walking every run of the set.
#[test]
fn test_overlapping_runs_are_compared_as_a_pair_without_walking_the_set() {
    let spans: Vec<crate::model::TextSpan> = (0..60)
        .map(|k| {
            let x = 72.0 + 20.0 * k as f32;
            crate::model::TextSpan {
                text: "overlaps".to_string(),
                bbox: crate::geometry::Rect::new(x, 700.0, 40.0, 10.0),
                font_size: 10.0,
                ..Default::default()
            }
        })
        .collect();
    let idx: Vec<usize> = (0..spans.len()).collect();
    let _ = snap_probe::take_run_walks();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(rows.len(), 60);
    assert_eq!(snap_probe::take_run_walks(), 0);
}

/// The memo's key walks each run's fields once per question: both of its
/// seeded hashes are fed from one walk. It walked them once per seed,
/// formatting six fields each time, on every snap an XY-cut asks for.
#[test]
fn test_the_row_memo_walks_each_run_once_to_key_a_question() {
    let n = 300usize;
    let spans: Vec<crate::model::TextSpan> = (0..n)
        .map(|k| {
            sized_at(
                &format!("w{k}"),
                (k % 30) as f32 * 20.0,
                15.0,
                // Baselines a little apart: such rows are searched for.
                700.0 - (k / 30) as f32 * 12.0 - 0.2 * (k % 2) as f32,
                10.0,
            )
        })
        .collect();
    let idx: Vec<usize> = (0..n).collect();
    let _scope = page_row_scope();
    crate::work::reset();
    let _ = snap_rows(&spans, &idx);
    let walks = crate::work::count(crate::work::Work::MemoRunWalks);
    assert!(walks > 0, "the question is keyed");
    assert!(walks <= n, "{walks} walks of {n} runs to key one question");
}

/// Inside one row memo, questions about the whole page and then about
/// each half of it walk each run once to key them all: a run's digest is
/// worked out once for the scope, not once by every question it is in.
#[test]
fn test_overlapping_row_questions_in_one_memo_walk_each_run_once() {
    let n = 200usize;
    let spans: Vec<crate::model::TextSpan> = (0..n)
        .map(|k| {
            sized_at(
                &format!("w{k}"),
                (k % 20) as f32 * 25.0,
                15.0,
                // Baselines a little apart: such rows are searched for.
                700.0 - (k / 20) as f32 * 12.0 - 0.2 * (k % 2) as f32,
                10.0,
            )
        })
        .collect();
    let all: Vec<usize> = (0..n).collect();
    let (first, second) = all.split_at(n / 2);
    crate::work::reset();
    crate::utils::with_row_memo(&spans, || {
        let _ = snap_rows(&spans, &all);
        let _ = snap_rows(&spans, first);
        let _ = snap_rows(&spans, second);
    });
    let walks = crate::work::count(crate::work::Work::MemoRunWalks);
    assert!(walks > 0, "the questions are keyed");
    assert!(walks <= n, "{walks} run walks to key three questions over {n} runs");
}

/// Inside one row memo a set asked about again is answered with the
/// rows found for it, which are the rows a fresh snap finds, and a
/// slice of the same length elsewhere is snapped on its own.
#[test]
fn test_rows_asked_again_in_a_memo_equal_a_fresh_snap() {
    let spans = vec![
        sized_at("first", 72.0, 30.0, 700.0, 10.0),
        sized_at("line", 104.0, 20.0, 700.4, 10.0),
        sized_at("second", 72.0, 36.0, 686.0, 10.0),
        sized_at("line", 110.0, 20.0, 686.0, 10.0),
    ];
    let other: Vec<crate::model::TextSpan> = spans
        .iter()
        .map(|s| {
            let mut s = s.clone();
            s.bbox.y -= 100.0;
            s
        })
        .collect();
    let all: Vec<usize> = (0..spans.len()).collect();
    let part = vec![0, 1, 2];
    let fresh_all = snap_rows(&spans, &all);
    let fresh_part = snap_rows(&spans, &part);
    let fresh_other = snap_rows(&other, &all);
    let _ = snap_probe::take_snapped();
    let (a, b, again, o) = with_row_memo(&spans, || {
        (
            snap_rows(&spans, &all),
            snap_rows(&spans, &part),
            snap_rows(&spans, &all),
            snap_rows(&other, &all),
        )
    });
    assert_eq!(a, fresh_all);
    assert_eq!(b, fresh_part);
    assert_eq!(again, fresh_all);
    assert_eq!(o, fresh_other);
    assert_eq!(snap_probe::take_snapped(), vec![4, 3, 4], "sets snapped");
}

/// The same runs asked about again from another copy of the page (a pass
/// that holds its own clone of the spans) are not snapped again: the
/// kept rows are found by the runs and the question, not by where the
/// slice stands in memory. Keyed by address, every copy missed, and an
/// OCR page snapped the same sets once per pass.
#[test]
fn test_the_same_runs_asked_about_from_a_copy_are_snapped_once() {
    let spans: Vec<crate::model::TextSpan> = (0..6)
        .map(|i| {
            // Baselines a little apart: such rows are searched for.
            let y = 700.0 - 14.0 * (i / 3) as f32 - 0.2 * (i % 3) as f32;
            run(10.0 + 30.0 * (i % 3) as f32, 25.0, y, 10.0, "word")
        })
        .collect();
    let copy = spans.clone();
    let all: Vec<usize> = (0..spans.len()).collect();
    let fresh = snap_rows(&spans, &all);
    let _ = snap_probe::take_snapped();
    let (first, again) =
        with_row_memo(&spans, || (snap_rows(&spans, &all), snap_rows(&copy, &all)));
    assert_eq!(first, fresh);
    assert_eq!(again, fresh, "the copy's rows are the page's rows");
    assert_eq!(snap_probe::take_snapped(), vec![6], "the set is snapped once");
}

/// A wide accent, a few ems across and drawn before the letters under
/// it, is a mark on their space: the letters join the line's row.
#[test]
fn test_letters_under_a_wide_accent_join_their_row() {
    let spans = vec![
        sized_at("with the pair in (", 126.7, 132.2, 665.46, 9.96),
        sized_at("^", 262.32, 23.22, 668.34, 9.96),
        sized_at(")", 284.64, 3.32, 665.46, 9.96),
        sized_at("Q", 259.44, 7.19, 665.46, 9.96),
        sized_at("(", 273.24, 3.32, 665.46, 9.96),
        sized_at("Z", 277.08, 5.54, 665.46, 9.96),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let (_, seeds) = snap_rows(&spans, &idx);
    for k in 2..spans.len() {
        let what = &spans[k].text;
        assert_eq!(seeds[k], seeds[0], "{what:?} is on its line's row: {seeds:?}");
    }
}

use super::*;
use std::cmp::Ordering;

/// The quickselect medians agree with the sort they replace on every
/// length and on ties, NaNs and negative values.
#[test]
fn test_medians_match_the_sorted_definition() {
    let mut seed = 0x9E37_79B9u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for len in 1..40usize {
        for _ in 0..20 {
            let values: Vec<f32> = (0..len)
                .map(|_| match next() % 7 {
                    0 => f32::NAN,
                    1 => 0.0,
                    2 => -((next() % 5) as f32),
                    _ => (next() % 9) as f32 * 0.5,
                })
                .collect();
            let mut sorted = values.clone();
            sorted.sort_by(|a, b| safe_float_cmp(*a, *b));
            let mid = len / 2;
            let expect_upper = sorted[mid];
            let expect_interp = if len % 2 == 0 {
                (sorted[mid - 1] + sorted[mid]) / 2.0
            } else {
                sorted[mid]
            };
            let mut v = values.clone();
            let got_upper = median_upper(&mut v);
            let mut v = values.clone();
            let got_interp = median_interpolated(&mut v);
            // Elements the comparator calls equal (0.0 and -0.0) may
            // land at `mid` in either order; both answers are the
            // same number.
            let same = |a: f32, b: f32| a == b || (a.is_nan() && b.is_nan());
            assert!(same(got_upper, expect_upper), "{values:?}: {got_upper} vs {expect_upper}");
            assert!(same(got_interp, expect_interp), "{values:?}: {got_interp} vs {expect_interp}");
        }
    }
}

/// Build a span at an explicit baseline/height for the row-snapping
/// tests below.
fn row_span(y: f32, height: f32, text: &str) -> crate::model::TextSpan {
    row_span_at(0.0, y, height, text)
}

/// As [`row_span`], at an explicit left edge — for cases where the
/// horizontal extents matter and must not overlap.
fn row_span_at(x: f32, y: f32, height: f32, text: &str) -> crate::model::TextSpan {
    crate::model::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, y, 10.0, height),
        font_size: height,
        ..Default::default()
    }
}

/// An accent drawn over a letter before the letter, and before the rest
/// of its line, seeds the line's row; the letter it overlaps still
/// joins that row, the accent being the run set off the row's common
/// baseline.
#[test]
fn test_a_letter_under_an_accent_drawn_first_joins_its_row() {
    let at = |text: &str, x: f32, w: f32, y: f32| crate::model::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, y, w, 10.0),
        font_size: 10.0,
        ..Default::default()
    };
    let spans = vec![
        at("~", 250.0, 5.8, 702.7),
        at("elements that are good for", 72.0, 175.0, 700.0),
        at("f", 250.0, 2.8, 700.0),
        at(".", 256.0, 2.8, 700.0),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(rows[2], rows[1], "the letter is on its line's row: {rows:?}");
}

/// A raised digit after a name whose box runs a few points past its
/// last letter does not keep the name off the line: the digit is a
/// script at the run's end, not a run drawn over it.
#[test]
fn test_a_script_reaching_into_the_end_of_a_run_shares_its_line() {
    // The digits outnumber the names, so they are the page's commonest
    // size and lay the row down before the names join it.
    let spans = vec![
        sized_at("3", 347.32, 3.88, 617.25, 6.97),
        sized_at("Ada Placeholder", 134.81, 73.08, 613.64, 9.96),
        sized_at("1", 207.9, 3.88, 617.25, 6.97),
        sized_at(", Mira Testname", 278.7, 71.95, 613.64, 9.96),
        sized_at(", Bea Specimen", 351.8, 70.0, 613.64, 9.96),
        sized_at("4", 421.8, 3.88, 617.25, 6.97),
        sized_at("2", 274.3, 3.88, 617.25, 6.97),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let (_, seeds) = snap_rows(&spans, &idx);
    assert_eq!(seeds[3], seeds[1], "the name is on its line's row: {seeds:?}");
    assert_eq!(seeds[3], seeds[4], "{seeds:?}");
    assert_eq!(seeds[3], seeds[0], "{seeds:?}");
}

/// Two lines drawn over each other still keep their rows, though one is
/// set at a script's size: they share far more than a glyph.
#[test]
fn test_a_small_line_drawn_over_a_line_is_no_script_at_its_end() {
    let spans = vec![
        sized_at("a footer stamped over the first one", 72.0, 120.0, 52.0, 7.0),
        sized_at("the first footer of the page here", 72.0, 140.0, 50.0, 9.0),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let (_, seeds) = snap_rows(&spans, &idx);
    assert_ne!(seeds[1], seeds[0], "{seeds:?}");
}

/// The subscript list `₁,₁` set under a superscript `(0)` stacked over
/// it stays on its base's row whole: the first `₁` as a script of the
/// base, and the rest after it, however the superscript overlaps them.
#[test]
fn test_a_subscript_list_under_a_stacked_superscript_stays_on_its_bases_row() {
    let spans = vec![
        sized_at("The value of", 89.56, 103.04, 468.91, 11.96),
        sized_at("w", 197.14, 8.37, 468.91, 11.96),
        sized_at("is found at once", 221.68, 217.67, 468.91, 11.96),
        sized_at("(0)", 205.83, 10.82, 475.02, 7.97),
        sized_at("1", 205.51, 4.23, 465.98, 7.97),
        sized_at(",", 209.74, 2.35, 465.98, 7.97),
        sized_at("1", 212.09, 4.23, 465.98, 7.97),
        // The lines above and below, in the body's size.
        sized_at("of the ideal named in the previous section", 89.56, 300.0, 486.5, 11.96),
        sized_at("and the next line of the paragraph", 72.0, 300.0, 451.34, 11.96),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let (_, seeds, moved) = snap_rows_with_scripts(&spans, &idx);
    for k in 3..7 {
        let what = &spans[k].text;
        assert_eq!(seeds[k], seeds[1], "{what:?} is on the base's row: {seeds:?}");
    }
    assert!(moved[4], "the first subscript is placed as the base's script: {moved:?}");
}

/// An upper and a lower bound put on their base's row from either side
/// of it (`snap_shift` of opposite signs) are one row and read upper
/// bound first, though their pieces interleave by left edge. Runs moved
/// from one side only keep the order and the rows they had.
#[test]
fn test_a_stack_put_on_its_row_from_either_side_is_read_upper_bound_first() {
    let shifted = |text: &str, x: f32, w: f32, shift: f32| {
        let mut s = sized_at(text, x, w, 700.0, 7.97);
        s.snap_shift = shift;
        s
    };
    let spans = vec![
        sized_at("1.5", 100.0, 16.0, 700.0, 11.96),
        shifted("+0", 116.0, 8.0, 4.9),
        shifted(".42", 124.0, 9.0, 4.9),
        shifted("\u{2212}0", 116.0, 9.0, -2.9),
        shifted(".31", 124.0, 9.0, -2.9),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert!(rows[1..].iter().all(|r| *r == rows[1]), "one row: {rows:?}");
    assert_eq!(
        read_along_rows(&spans),
        ["1.5", "+0", ".42", "\u{2212}0", ".31"],
        "upper bound whole, then lower"
    );
    // Moved from one side only (a superscript over a subscript left
    // where it was drawn): read by left edge, as before.
    let one_side = vec![
        sized_at("1.5", 100.0, 16.0, 700.0, 11.96),
        shifted("+0", 116.0, 8.0, 4.9),
        shifted(".42", 124.0, 9.0, 4.9),
        shifted("\u{2212}0", 116.0, 9.0, 0.0),
        shifted(".31", 124.0, 9.0, 0.0),
    ];
    let order = read_along_rows(&one_side);
    assert_ne!(order, ["1.5", "+0", ".42", "\u{2212}0", ".31"], "{order:?}");
}

/// Runs taken as one row, in the order `reading_x_in_rows` reads them.
fn read_along_rows(spans: &[crate::model::TextSpan]) -> Vec<String> {
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = vec![spans[0].bbox.y; spans.len()];
    let keys = reading_x_in_rows(spans, &idx, &rows);
    let mut order = idx;
    order.sort_by(|&a, &b| {
        row_band_then_x(rows[a], keys[a], rows[b], keys[b])
            .then_with(|| safe_float_cmp(spans[b].bbox.y, spans[a].bbox.y))
    });
    order.into_iter().map(|k| spans[k].text.clone()).collect()
}

/// A superscript drawn as two runs, `−` and `1`, over a subscript
/// `j,i` at the first one's x: the superscript is read whole, then the
/// subscript, then the rest of the row.
#[test]
fn test_a_stacks_lower_piece_is_read_after_the_whole_upper_piece() {
    let spans = vec![
        sized_at("=", 330.8, 8.5, 471.2, 10.9),
        sized_at("a", 342.4, 5.8, 471.2, 10.9),
        sized_at("\u{2212}", 348.1, 6.6, 471.2, 8.0),
        sized_at("1", 354.7, 4.2, 471.2, 8.0),
        sized_at("j,i", 348.1, 8.8, 468.0, 8.0),
        sized_at("and so on", 362.0, 40.0, 471.2, 10.9),
    ];
    assert_eq!(read_along_rows(&spans), ["=", "a", "\u{2212}", "1", "j,i", "and so on"]);
}

/// A superscript `1/2` over a subscript `L2(Ω)` of one base, both
/// beginning at the base's end, set further apart than a fraction's
/// halves: the superscript is read whole, then the subscript. Read by
/// left edge they interleaved, `1 L 2 /2 (Ω)`.
#[test]
fn test_a_superscript_over_a_subscript_of_one_base_is_read_whole_first() {
    let spans = vec![
        sized_at("u", 330.0, 15.0, 172.80, 11.96),
        sized_at("1", 345.36, 3.98, 178.92, 7.97),
        sized_at("/2", 349.56, 6.20, 178.92, 7.97),
        sized_at("L", 345.36, 5.40, 168.84, 7.97),
        sized_at("2", 351.12, 3.00, 171.12, 5.98),
        sized_at("(\u{3a9})", 355.32, 12.0, 168.84, 7.97),
        sized_at(".", 370.44, 3.0, 172.80, 11.96),
    ];
    assert_eq!(read_along_rows(&spans), ["u", "1", "/2", "L", "2", "(\u{3a9})", "."]);
    // Two pieces a line's em or more apart are not one base's scripts.
    let mut apart = spans.clone();
    for s in &mut apart[3..6] {
        s.bbox.y -= 4.0;
    }
    assert_ne!(read_along_rows(&apart), ["u", "1", "/2", "L", "2", "(\u{3a9})", "."]);
}

/// The lower piece drawn as several runs starting a little left of the
/// upper piece (`w⁽⁰⁾₁,₁`): all of it is read after the upper piece,
/// in its own order.
#[test]
fn test_a_stacks_lower_piece_drawn_as_runs_keeps_its_own_order() {
    let spans = vec![
        sized_at("w", 197.14, 8.37, 468.91, 11.96),
        sized_at("(0)", 205.83, 10.82, 475.02, 7.97),
        sized_at("1", 205.51, 4.23, 465.98, 7.97),
        sized_at(",", 209.74, 2.35, 465.98, 7.97),
        sized_at("1", 212.09, 4.23, 465.98, 7.97),
        sized_at("is found", 221.68, 40.0, 468.91, 11.96),
    ];
    assert_eq!(read_along_rows(&spans), ["w", "(0)", "1", ",", "1", "is found"]);
}

/// A row of thousands of runs, all drawn at one place in two sizes
/// one over the other, or each continuing the one before: the stack
/// order looks at a bounded number of neighbours per run, so its work
/// grows with the row, not with its square.
#[test]
fn test_stack_order_work_is_linear_in_a_long_row() {
    let n = 4000;
    let piled: Vec<crate::model::TextSpan> = (0..n)
        .map(|k| {
            let y = if k % 2 == 0 { 100.0 } else { 96.0 };
            sized_at("x", 50.0, 4.0, y, 7.0)
        })
        .chain(std::iter::once(sized_at("base", 10.0, 30.0, 98.0, 10.0)))
        .collect();
    // Two long pieces, one over the other, within the row bound.
    let half = n / 2;
    let chained: Vec<crate::model::TextSpan> = (0..half)
        .map(|k| sized_at("x", 10.0 + 4.0 * k as f32, 4.0, 100.0, 7.0))
        .chain((0..half).map(|k| sized_at("y", 10.0 + 4.0 * k as f32, 4.0, 96.0, 7.0)))
        .chain(std::iter::once(sized_at("base", 0.0, 8.0, 98.0, 10.0)))
        .collect();
    for spans in [piled, chained] {
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = vec![98.0; spans.len()];
        stack_probe::take();
        let keys = reading_x_in_rows(&spans, &idx, &rows);
        let work = stack_probe::take();
        assert_eq!(keys.len(), spans.len());
        assert!(work <= 200 * spans.len(), "{work} steps for {} runs", spans.len());
    }
}

/// A letter, its subscript drawn where its advance ends, and the rest
/// of the label opening with a word space at that same place: the
/// subscript is read before the rest, which is read where its ink
/// begins. Without glyph advances the rest keeps its left edge.
#[test]
fn test_a_run_opening_with_a_space_is_read_where_its_ink_begins() {
    let mut rest = sized_at(" = 2kΩ", 119.62, 21.17, 375.86, 6.3);
    rest.char_widths = vec![1.75, 3.68, 1.75, 3.5, 3.15, 4.84];
    let spans = vec![
        sized_at("R", 115.07, 4.55, 375.86, 6.3),
        rest.clone(),
        sized_at("L", 119.62, 2.5, 374.06, 4.5),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = vec![375.86; spans.len()];
    let keys = reading_x_in_rows(&spans, &idx, &rows);
    assert!(keys[2] < keys[1], "the subscript read after the rest: {keys:?}");
    assert!((keys[1] - 121.37).abs() < 0.01, "the rest not read at its ink: {keys:?}");
    rest.char_widths.clear();
    assert_eq!(inked_left(&rest), 119.62);
}

/// A turned run opening with a blank is read at its left edge: its
/// advances run along its own direction, so the blank's width says
/// nothing about where along the row its ink begins.
#[test]
fn test_a_turned_run_opening_with_a_blank_is_read_at_its_edge() {
    let mut turned = crate::model::TextSpan {
        text: " shade!".to_string(),
        bbox: crate::geometry::Rect::new(100.0, 100.0, 34.0, 12.0),
        font_size: 12.0,
        char_widths: vec![3.0, 6.0, 6.0, 5.0, 5.0, 5.0, 4.0],
        rotation_degrees: 135.0,
        ..Default::default()
    };
    assert_eq!(inked_left(&turned), 100.0);
    turned.rotation_degrees = 0.0;
    assert_eq!(inked_left(&turned), 103.0);
    // A quarter-turned run's box lies along its advances: its blank
    // places its ink as an upright run's does.
    turned.rotation_degrees = 90.0;
    assert_eq!(inked_left(&turned), 103.0);
    turned.rotation_degrees = 270.0;
    assert_eq!(inked_left(&turned), 103.0);
}

/// An inline fraction whose numerator `n` is centred over a wider
/// denominator `α(G_{n,d})` on the line's row: the numerator is read,
/// then the denominator whole, not the numerator inside it.
#[test]
fn test_a_numerator_inside_its_denominators_width_is_read_before_it() {
    let spans = vec![
        sized_at("= (1 +", 270.7, 39.4, 104.9, 10.9),
        sized_at("(1))", 317.8, 18.2, 104.9, 10.9),
        sized_at("n", 348.8, 5.1, 109.2, 8.0),
        sized_at("\u{3b1}", 337.2, 5.4, 101.0, 8.0),
        sized_at("(", 342.6, 3.3, 101.0, 8.0),
        sized_at("G", 345.9, 5.0, 101.0, 8.0),
        sized_at("n,d", 351.0, 10.7, 99.6, 6.0),
        sized_at(")", 362.2, 3.3, 101.0, 8.0),
        sized_at("= (1 +", 369.7, 32.1, 104.9, 10.9),
    ];
    let order = read_along_rows(&spans);
    let at = |t: &str| order.iter().position(|s| s == t).unwrap();
    assert!(at("n") < at("\u{3b1}"), "{order:?}");
    assert_eq!(
        order[at("\u{3b1}")..at("\u{3b1}") + 4],
        ["\u{3b1}", "(", "G", "n,d"],
        "{order:?}"
    );
}

/// A script of a run inside a script, `Q⁽⁰⁾` in the subscript of a `P`:
/// the `(0)` stands over the `w` after `Q` but is `Q`'s script, so `Q`
/// is read first, as drawn.
/// A subscript list `(t^n_1, t^m_2)` whose letter has a superscript
/// over a subscript of its own: the lower script is that letter's,
/// read with it, not after the whole list.
#[test]
fn test_a_script_under_a_letter_of_a_subscript_is_read_with_that_letter() {
    let spans = vec![
        sized_at("Since", 70.92, 26.52, 607.68, 11.96),
        sized_at("c", 101.52, 5.04, 607.68, 11.96),
        sized_at("(", 106.56, 3.24, 605.88, 7.97),
        sized_at("t", 109.80, 3.00, 605.88, 7.97),
        sized_at("n", 112.80, 4.56, 607.68, 5.98),
        sized_at(",tm", 117.96, 11.88, 605.88, 7.97),
        sized_at(")", 130.44, 3.24, 605.88, 7.97),
        sized_at("1", 112.80, 3.60, 603.36, 5.98),
        sized_at("2", 123.36, 3.60, 603.36, 5.98),
        sized_at("= 0, we get", 137.64, 60.0, 607.68, 11.96),
    ];
    let order = read_along_rows(&spans);
    let at = |t: &str| order.iter().position(|s| s == t).unwrap();
    assert!(at("n") < at("1") && at("1") < at(",tm"), "{order:?}");
    assert!(at(")") < at("= 0, we get"), "{order:?}");
}

#[test]
fn test_a_script_of_a_run_inside_a_script_is_read_after_that_run() {
    let spans = vec![
        sized_at("P", 100.0, 7.0, 500.0, 10.0),
        sized_at("Q", 107.2, 5.6, 497.5, 7.0),
        sized_at("(0)", 113.0, 6.0, 500.5, 5.0),
        sized_at("w", 113.0, 3.6, 496.0, 5.0),
        sized_at("is the projection", 125.0, 70.0, 500.0, 10.0),
    ];
    let order = read_along_rows(&spans);
    let at = |t: &str| order.iter().position(|s| s == t).unwrap();
    assert!(at("Q") < at("(0)"), "{order:?}");
}

/// An upper piece with a script of its own, `r(C_L)` over `p`: the
/// script and the bracket after it are part of the upper piece, which
/// is read whole before the lower one.
#[test]
fn test_a_stacks_upper_piece_takes_its_own_script_along() {
    let spans = vec![
        sized_at("in F", 147.6, 20.3, 516.9, 9.0),
        sized_at("r", 167.8, 3.7, 521.7, 7.0),
        sized_at("p", 167.8, 4.1, 515.5, 7.0),
        sized_at("(", 171.7, 3.1, 521.7, 7.0),
        sized_at("C", 174.9, 5.7, 521.7, 7.0),
        sized_at("L", 180.6, 4.8, 520.7, 5.0),
        sized_at(")", 185.8, 3.1, 521.7, 7.0),
        sized_at("(as a coset) is given", 193.5, 90.0, 516.9, 9.0),
    ];
    assert_eq!(
        read_along_rows(&spans),
        [
            "in F",
            "r",
            "(",
            "C",
            "L",
            ")",
            "p",
            "(as a coset) is given"
        ]
    );
}

/// A wide accent one glyph over a broad capital, a hair over an em wide
/// and no wider than the capital, is a mark on it: the capital stays on
/// its line whatever character the font maps the accent to.
#[test]
fn test_a_wide_accent_no_wider_than_its_letter_keeps_the_letter_on_its_line() {
    let at = |text: &str, x: f32, w: f32, y: f32, size: f32| crate::model::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, y, w, size),
        font_size: size,
        ..Default::default()
    };
    // One glyph a hair over an em wide, raised over a broad capital, its
    // character mapped to a letter (a font's wrong ToUnicode).
    let spans = vec![
        at("\u{103}", 101.08, 10.92, 702.76, 10.91),
        at("W", 100.0, 13.08, 700.0, 10.91),
        at("words on the line", 116.0, 80.0, 700.0, 10.91),
    ];
    let rows = snap_baselines_to_rows(&spans, &[0, 1, 2]);
    assert_eq!(rows[1], rows[2], "the letter left its line: {rows:?}");
    // The capital drawn after the rest of its line, as a producer may.
    let rows = snap_baselines_to_rows(&spans, &[0, 2, 1]);
    assert_eq!(rows[1], rows[2], "the letter drawn last left its line: {rows:?}");
    // A glyph a little wider than the capital, or over an em wide over a
    // narrow letter, is no mark on it: the letter keeps a row apart.
    for (w, letter, lw) in [(13.5, "W", 13.08), (11.5, "i", 3.03)] {
        let spans = vec![
            at("\u{103}", 100.0 + 0.5 * (lw - w), w, 702.76, 10.91),
            at(letter, 100.0, lw, 700.0, 10.91),
            at("words on the line", 116.0, 80.0, 700.0, 10.91),
        ];
        let rows = snap_baselines_to_rows(&spans, &[0, 1, 2]);
        assert_ne!(rows[0], rows[1], "a glyph {w} wide over {letter} was a mark: {rows:?}");
    }
}

/// Hats set apart along a line make a row of their own before the
/// letters under them are placed: a letter under one of them is the one
/// its hat marks, and keeps its line.
#[test]
fn test_a_letter_under_one_of_a_row_of_hats_keeps_its_line() {
    let at = |text: &str, x: f32, w: f32, y: f32, size: f32| crate::model::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, y, w, size),
        font_size: size,
        ..Default::default()
    };
    // The line's first piece and two hats along it placed, then the
    // capital under the first hat: the row holds two hats at their own
    // height and one piece of the line, and the capital is weighed
    // against it.
    let spans = vec![
        at("words before the mark", 72.0, 137.64, 168.22, 10.91),
        at("\u{102}", 216.48, 10.92, 170.98, 10.91),
        at("\u{102}", 321.48, 10.92, 170.98, 10.91),
        at("W", 213.84, 13.08, 168.22, 10.91),
        at("words between", 231.12, 83.64, 168.22, 10.91),
        at("W", 318.84, 13.08, 168.22, 10.91),
    ];
    let order: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &order);
    assert_eq!(rows[3], rows[0], "the capital under the first hat left its line: {rows:?}");
    assert_eq!(rows[5], rows[0], "the capital under the second hat left its line: {rows:?}");
}

/// A superscript stacked over a subscript after one base starts where
/// the subscript starts: it is no hat over it, though other one-glyph
/// scripts set apart stand at its height. Both stay on the base's line.
#[test]
fn test_a_script_stacked_over_a_script_is_no_mark_over_it() {
    let at = |text: &str, x: f32, w: f32, y: f32, size: f32| crate::model::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, y, w, size),
        font_size: size,
        ..Default::default()
    };
    let spans = vec![
        at("words before the base", 72.0, 120.0, 600.0, 9.96),
        at("1", 268.02, 3.97, 604.75, 6.97),
        at("2", 330.0, 3.97, 604.75, 6.97),
        at("00", 268.02, 7.94, 602.28, 6.97),
        at("words after", 280.0, 50.0, 600.0, 9.96),
    ];
    let order: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &order);
    assert_ne!(
        rows[3], rows[1],
        "the subscript was taken for the superscript's letter: {rows:?}"
    );
}

/// Glyphs drawn one per run, touching, over a lower run make a line,
/// not a row of marks: the run under them keeps a row of its own.
#[test]
fn test_touching_glyphs_drawn_one_per_run_are_no_row_of_marks() {
    let at = |text: &str, x: f32, w: f32, y: f32, size: f32| crate::model::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, y, w, size),
        font_size: size,
        ..Default::default()
    };
    let spans = vec![
        at("a", 100.0, 5.4, 702.76, 10.91),
        at("b", 105.4, 5.4, 702.76, 10.91),
        at("c", 110.8, 5.4, 702.76, 10.91),
        at("x", 100.0, 5.4, 700.0, 10.91),
        at("lower words", 106.0, 60.0, 700.0, 10.91),
    ];
    let order: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &order);
    assert_ne!(rows[0], rows[3], "a touching glyph was a mark: {rows:?}");
}

/// Only an accent's shape is a mark on the run under it. A line of text
/// drawn over another a little higher, a drop cap beside the line, and
/// a denominator under its numerator each keep the run they overlap
/// on a row of its own, as before.
#[test]
fn test_only_an_accents_shape_is_a_mark_on_the_run_under_it() {
    let at = |text: &str, x: f32, w: f32, y: f32, size: f32| crate::model::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, y, w, size),
        font_size: size,
        ..Default::default()
    };
    let idx = |n: usize| (0..n).collect::<Vec<usize>>();
    // A line of text drawn over another, 2 pt higher.
    let overlaid = vec![
        at("the first line of the page", 72.0, 120.0, 702.0, 10.0),
        at("words drawn over it", 72.0, 100.0, 700.0, 10.0),
    ];
    let rows = snap_baselines_to_rows(&overlaid, &idx(2));
    assert_ne!(rows[1], rows[0], "a line over a line: {rows:?}");
    // A drop cap a little above the line's baseline.
    let drop_cap = vec![
        at("L", 72.0, 20.0, 702.0, 30.0),
        at("ine beside it", 75.0, 60.0, 700.0, 10.0),
    ];
    let rows = snap_baselines_to_rows(&drop_cap, &idx(2));
    assert_ne!(rows[1], rows[0], "a drop cap: {rows:?}");
    // A numerator glyph over a denominator under the line.
    let fraction = vec![
        at("a =", 60.0, 18.0, 700.0, 10.0),
        at("m", 80.0, 6.0, 702.5, 10.0),
        at("1", 80.5, 5.0, 697.5, 10.0),
    ];
    let rows = snap_baselines_to_rows(&fraction, &idx(3));
    assert_ne!(rows[2], rows[1], "a denominator under its numerator: {rows:?}");
    // A line's closing hyphen over the middle of the next line's run.
    let hyphen = vec![
        at("producing a long run of words on the line", 72.0, 200.0, 700.0, 10.0),
        at("-", 200.0, 3.3, 702.0, 10.0),
    ];
    let rows = snap_baselines_to_rows(&hyphen, &idx(2));
    assert_ne!(rows[1], rows[0], "a hyphen over a run's middle: {rows:?}");
}

/// A fraction's denominator, set under its numerator below the line's
/// baseline, is no run of that line: it gets a row of its own, so the
/// line's runs are not sorted around it by x.
#[test]
fn test_a_fractions_denominator_is_not_on_its_lines_row() {
    let at = |text: &str, x: f32, w: f32, y: f32, size: f32| crate::model::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, y, w, size),
        font_size: size,
        ..Default::default()
    };
    let spans = vec![
        at("such that |S| \u{2264}", 400.0, 97.0, 685.7, 12.0),
        at("2(", 500.8, 7.5, 685.7, 8.0),
        at("n", 508.4, 5.1, 685.7, 8.0),
        at("\u{2212}", 513.5, 6.6, 685.7, 8.0),
        at("4)", 520.1, 7.5, 685.7, 8.0),
        at("5", 512.1, 4.2, 681.6, 8.0),
        at(", which", 528.8, 36.3, 685.7, 12.0),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_ne!(rows[5], rows[0], "the denominator's row: {rows:?}");
}

/// A government form's masthead, at the geometry the file draws. A
/// 19 pt centred title spans all three lines of an 8 pt stamp beside
/// it, so its top edge lands 0.4 pt from the stamp's first line while
/// its baseline sits 11.5 pt away.
///
/// Taking the better-agreeing edge put the title on the stamp's
/// opening row, which sorted it between `Prescribed by Treasury` and
/// `Department` — splitting one phrase and gluing its second half to
/// the line below.
/// Snapping a page of runs in very large type does not measure each run
/// against most of the page: a row is visited only when one of its
/// members is within reach on an edge or is a run this one can
/// continue, not because its seed is within the tallest run's height
/// (which, at 2,500 pt on the largest page, is a third of the rows).
#[test]
fn test_very_large_type_visits_about_as_many_rows_as_small_type() {
    let visits = |size: f32| {
        let spans: Vec<crate::model::TextSpan> = (0..3000usize)
            .map(|i| {
                let x = ((i * 7919) % 14_000) as f32;
                let y = 200.0 + ((i * 104_729) % 13_900) as f32;
                row_span_at(x, y, size, "ab")
            })
            .collect();
        let idx: Vec<usize> = (0..spans.len()).collect();
        let _ = snap_probe::take();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(rows.len(), spans.len());
        snap_probe::take()
    };
    let n = 3000usize;
    let (small, large) = (visits(10.0), visits(2500.0));
    assert!(small < n * 10, "10 pt runs visited {small} placed runs");
    assert!(
        large < n * n / 10,
        "2500 pt runs visited {large} placed runs, most of the page for each"
    );
}

/// A run of infinite or huge size is placed like any other: the size
/// group of a size past every finite group is the top one, not an
/// overflow.
#[test]
fn test_runs_of_infinite_and_huge_size_get_rows() {
    let mut spans = vec![
        row_span(700.0, 10.0, "body"),
        row_span(700.0, f32::INFINITY, "inf"),
        row_span(650.0, f32::MAX, "max"),
        row_span(600.0, f32::NAN, "nan"),
    ];
    spans[1].bbox.x = 100.0;
    spans[2].bbox.x = 200.0;
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(rows.len(), 4);
}

#[test]
fn test_tall_centred_run_does_not_join_a_short_row_beside_it() {
    let spans = vec![
        row_span(723.0, 8.2, "Prescribed by Treasury"),
        row_span(716.0, 8.3, "Department"),
        row_span(709.1, 8.2, "Treasury Dept. Cir. 1076"),
        row_span(711.5, 19.3, "DIRECT DEPOSIT SIGN-UP FORM"),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_ne!(
        rows[3], rows[0],
        "a run 2.4x the height of the line beside it does not share its row"
    );
}

/// A skewed scan's OCR line, word by word: the baseline rises 3.1 pt
/// from the first word to the last across a 200 pt column. Measured
/// from the row's seed — its highest word — the first word fell
/// 3.07 pt away, past the 3 pt tolerance, and became a row of its own
/// that sorted after the line: `records had not been taken.
/// Recording,` then `written`, on every line of the page. A word
/// belongs to a row it is within tolerance of at its nearest member;
/// the drift across a line is gradual, and the next line is a whole
/// pitch away.
#[test]
fn test_a_skewed_ocr_line_is_one_row_however_far_it_drifts() {
    let words = ["written", "records had", "not been taken.", "Recording,"];
    let spans: Vec<crate::model::TextSpan> = words
        .iter()
        .enumerate()
        .map(|(k, w)| row_span_at(130.0 + 55.0 * k as f32, 727.91 + 1.03 * k as f32, 9.9, w))
        .chain([
            row_span_at(130.0, 716.0, 9.9, "as discussed,"),
            row_span_at(185.0, 717.0, 9.9, "was initiated on the following day."),
        ])
        .collect();
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert!(
        rows[..4].iter().all(|r| *r == rows[0]),
        "the four words of one line share a row; got {rows:?}"
    );
    assert_ne!(rows[4], rows[0], "the next line is its own row; got {rows:?}");
}

/// A run at an explicit left edge, width and font size, for the
/// continuation tests below.
fn run(x: f32, width: f32, y: f32, size: f32, text: &str) -> crate::model::TextSpan {
    crate::model::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, y, width, size),
        font_size: size,
        ..Default::default()
    }
}

/// A run drawn over a line of body text — a link at another size, its
/// baseline a fifth of an em below the line's, its box over the line's
/// second and third runs — is not one of the line's runs: the line's own
/// runs follow one another along it, and this one lies over them. It is
/// seeded a row of its own (guard for the row sort that reads it inside
/// the line, document.rs).
#[test]
fn test_a_run_drawn_over_a_lines_words_keeps_a_row_of_its_own() {
    let spans = vec![
        run(36.86, 147.14, 397.27, 11.0, "people us only in street was "),
        run(182.05, 20.12, 394.86, 11.41, "//must"),
        run(185.48, 13.86, 397.27, 11.0, "on "),
        run(200.82, 326.04, 397.27, 11.0, "always know more halfway, is of should"),
        run(36.86, 489.99, 385.17, 11.0, "from was also instrument sentence made"),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let (rows, seeds) = snap_rows(&spans, &idx);
    assert_eq!(seeds[0], seeds[2], "the line's runs share a row: {rows:?}");
    assert_eq!(seeds[0], seeds[3], "the line's runs share a row: {rows:?}");
    assert_ne!(seeds[1], seeds[0], "the run over the line is not on it: {rows:?}");
}

/// An upper limit `n-m` drawn in three pieces over a sign at the line's
/// size: the first piece overlaps the sign by 3 pt, the rest stands over
/// it whole. The pieces are read on one row, the first with the rest;
/// and a limit whose last piece is the one reaching past the sign keeps
/// that piece with the others.
#[test]
fn test_the_pieces_of_a_limit_over_a_sign_share_one_row() {
    let spans = vec![
        run(72.0, 200.0, 540.0, 9.96, "a line of text above the display"),
        run(300.0, 200.0, 540.0, 9.96, "and the rest of that line"),
        run(250.0, 30.0, 512.71, 9.96, "value ="),
        run(305.0, 40.0, 512.71, 9.96, "f(A)"),
        run(285.20, 14.39, 522.17, 9.96, "S"),
        run(283.28, 4.92, 525.16, 6.97, "n"),
        run(288.20, 6.23, 525.16, 6.97, "-"),
        run(294.43, 7.07, 525.16, 6.97, "m"),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let (rows, seeds) = snap_rows(&spans, &idx);
    assert_eq!(seeds[5], seeds[6], "the limit's first piece left its rest: {rows:?}");
    assert_eq!(seeds[6], seeds[7], "the limit was split: {rows:?}");
    // A limit `b-2` whose last piece ends past the sign under it.
    let spans = vec![
        run(72.0, 200.0, 260.0, 8.97, "a line of text above the display"),
        run(300.0, 200.0, 260.0, 8.97, "and the rest of that line"),
        run(230.0, 100.0, 233.32, 8.97, "value = 1 + n"),
        run(370.0, 50.0, 233.32, 8.97, "(b + s)"),
        run(350.00, 13.0, 239.97, 8.97, "S"),
        run(349.81, 3.5, 242.70, 6.97, "b"),
        run(353.31, 6.23, 242.70, 6.97, "-"),
        run(359.54, 3.97, 242.70, 6.97, "2"),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let (rows, seeds) = snap_rows(&spans, &idx);
    assert!(seeds[5] == seeds[6] && seeds[6] == seeds[7], "the limit was split: {rows:?}");
}

/// The pieces of drawn runs are linked with work that grows with the
/// runs, whether the runs follow one another along a line or are drawn
/// over one another at one point.
#[test]
fn test_the_pieces_of_runs_are_linked_in_linear_work() {
    for (name, step) in [("along a line", 5.0f32), ("drawn over one another", 0.0)] {
        let read = |runs: usize| {
            let spans: Vec<crate::model::TextSpan> = (0..runs)
                .map(|k| run(100.0 + step * k as f32, 5.0, 700.0, 10.0, "x"))
                .collect();
            let idx: Vec<usize> = (0..spans.len()).collect();
            crate::work::reset();
            let _ = snap_rows(&spans, &idx);
            crate::work::count(crate::work::Work::RowPieceLinks)
        };
        let (small, large) = (read(250), read(2_000));
        assert!(
            large <= 9 * small.max(1),
            "{name}: 250 runs read {small} ends, 2,000 read {large}"
        );
    }
}

/// `if n₀ < n` beside a tall brace, at the geometry the file draws.
/// The subscript `0` begins where `n` ends, 1.8 pt under its baseline;
/// its top edge sits 1.65 pt from the top of the brace piece on the
/// line below, and the better-agreeing edge put it on the brace's row:
/// the line read `if n < n` and the `0` stood under it with the
/// fraction's denominator.
#[test]
fn test_a_subscript_is_on_its_base_line_not_on_a_row_whose_top_agrees() {
    let spans = vec![
        run(299.76, 6.84, 176.52, 11.96, "if"),
        run(310.44, 6.96, 176.52, 11.96, "n"),
        run(325.44, 19.44, 176.52, 11.96, "< n"),
        run(270.36, 10.68, 169.08, 11.96, "\u{23aa}"),
        run(282.24, 4.2, 169.08, 7.97, "2"),
        run(317.40, 4.2, 174.72, 7.97, "0"),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(rows[5], rows[1], "`0` is on the row of `n`; got {rows:?}");
    assert_ne!(rows[3], rows[1], "the brace piece is a row below; got {rows:?}");
}

/// `µ′ᵣ(t)` at the geometry the file draws: the prime stands on the
/// base's line, the subscript `r` under it at the same x, 2.46 pt
/// lower. The pair is a stack, and the prime on the base's row is no
/// run the subscript is drawn over; kept off that row, the `r` was
/// read on a line of its own after the whole line.
#[test]
fn test_a_subscript_stacked_under_a_mark_is_on_its_base_row() {
    let spans = vec![
        run(148.71, 156.44, 602.57, 10.0, "It can be seen that"),
        run(309.01, 6.0, 602.57, 10.0, "\u{3bc}"),
        run(315.01, 2.3, 602.57, 7.0, "\u{2032}"),
        run(315.01, 3.7, 600.11, 7.0, "r"),
        run(319.42, 3.87, 602.57, 10.0, "("),
        run(323.30, 3.6, 602.57, 10.0, "t"),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(rows[3], rows[1], "`r` is on the row of `\u{3bc}`; got {rows:?}");
    assert_eq!(rows[2], rows[1], "the prime is on it too; got {rows:?}");
}

/// A script set at a glyph boundary inside a run is that glyph's, and
/// the run's text goes on after it: the `p` of `ε_p^{KS}` begins where
/// the `ε` of a run `εKS and KS orbitals` ends. It is no script of the
/// run as a whole; read after the run on the run's line, it was glued
/// to the run's last word, `orbitalsp`.
#[test]
fn test_a_script_inside_a_run_is_not_a_script_of_the_run() {
    let mut base = run(152.35, 82.21, 122.61, 9.96, "εKS and KS orbitals");
    base.char_widths = vec![5.32; 19];
    let p = run(157.67, 3.49, 120.15, 6.97, "p");
    assert!(!is_script_of(&p, &base));
}

/// A run `F rs` merged from `F r` and its superscript `s`, with the
/// subscript `q` stacked under the `s`, drawn where the `F r` part ends.
fn merged_stack() -> (crate::model::TextSpan, crate::model::TextSpan) {
    let mut base = run(230.0, 30.8, 500.0, 11.96, "F rs");
    base.drawn_parts = vec![
        crate::model::DrawnPart {
            rect: crate::geometry::Rect::new(230.0, 500.0, 26.43, 11.96),
            font_size: 11.96,
        },
        crate::model::DrawnPart {
            rect: crate::geometry::Rect::new(256.8, 504.32, 4.0, 7.97),
            font_size: 7.97,
        },
    ];
    let q = run(256.44, 4.0, 497.0, 7.97, "q");
    (base, q)
}

/// A subscript beginning where a part of a merged run ends is a script
/// of that part; a run with no parts keeps refusing a script inside it.
#[test]
fn test_a_script_at_the_end_of_a_merged_runs_part_is_its_script() {
    let (base, q) = merged_stack();
    assert!(!is_script_of(&q, &base), "inside the run as a whole");
    assert!(script_of_a_drawn_part(&q, &base), "at the end of the `F r` part");
    let mut whole = base.clone();
    whole.drawn_parts.clear();
    assert!(!script_of_a_drawn_part(&q, &whole), "a run read whole has no parts");
    // The same stack in a run whose base text goes on after it: the
    // script would be read after the run's last word.
    let mut goes_on = base.clone();
    goes_on.drawn_parts.push(crate::model::DrawnPart {
        rect: crate::geometry::Rect::new(262.0, 500.0, 30.0, 11.96),
        font_size: 11.96,
    });
    assert!(!script_of_a_drawn_part(&q, &goes_on), "the run goes on past the stack");
}

/// The subscript under a superscript merged into its base stays on the
/// base's row, not on a row of its own.
#[test]
fn test_a_subscript_under_a_merged_superscript_stays_on_its_bases_row() {
    let (base, q) = merged_stack();
    let spans = vec![
        run(72.0, 155.0, 500.0, 11.96, "consider a composition"),
        base,
        run(266.0, 120.0, 500.0, 11.96, "where it is an integer"),
        run(72.0, 200.0, 485.0, 11.96, "the next line of the paragraph"),
        q,
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(rows[4], rows[1], "`q` stays on its base's row; got {rows:?}");
}

/// A script set as several runs is placed by its first. `n´₁`, the
/// superscript of `Bₚ`, begins inside the `Bp` run, and its `´₁`
/// begins where the run ends; taken alone as a script of `Bp`, the
/// `´₁` was read on the line and the `n` on a line under it.
#[test]
fn test_the_rest_of_a_script_stays_with_its_first_run() {
    let mut base = run(199.92, 11.88, 316.54, 10.91, "Bp");
    base.char_widths = vec![7.5, 4.38];
    let spans = vec![
        run(72.0, 65.76, 316.54, 10.91, "we know that"),
        base,
        run(227.76, 120.6, 316.54, 10.91, "is an isomorphism"),
        run(352.8, 5.52, 316.54, 10.91, "p"),
        run(362.28, 5.76, 316.54, 10.91, "P"),
        run(207.12, 5.16, 313.42, 7.97, "n"),
        run(212.28, 6.6, 313.42, 7.97, "´"),
        run(218.88, 4.2, 313.42, 7.97, "₁"),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(rows[6], rows[5], "`´` stays with `n`; got {rows:?}");
    assert_eq!(rows[7], rows[5], "`₁` stays with `n`; got {rows:?}");
}

/// The counter-case: a run that begins where a piece of a stacked
/// brace ends is not thereby on the piece's row. The pieces of a tall
/// brace are one-glyph runs stacked at one x and span the lines beside
/// them; the numerator `1` after the lowest one belongs to
/// `if n > 2n₀`, the line its top edge agrees with.
#[test]
fn test_a_run_after_a_stacked_brace_piece_keeps_the_row_its_edges_give() {
    let spans = vec![
        run(299.76, 6.84, 159.84, 11.96, "if"),
        run(310.44, 19.44, 159.84, 11.96, "n >"),
        run(333.12, 5.88, 159.84, 11.96, "2"),
        run(270.36, 10.68, 165.60, 11.96, "\u{23a9}"),
        run(282.36, 4.2, 164.52, 7.97, "1"),
        run(270.36, 10.68, 169.08, 11.96, "\u{23aa}"),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(rows[4], rows[0], "`1` is on the row of `if`; got {rows:?}");
}

/// A wide hat drawn as its own glyph over `K`, before it, is a mark
/// on the `K`'s space: it stands off the line's baseline, the `K` on
/// it, so the `K` stays on the line rather than opening a row of its
/// own. The subscript `mmv` set after the `K` stays on the line too:
/// following its base to an artefact row took it off the line, and
/// `E (K̂ₘₘᵥ)ᵀ` was read `E ( b` / `)T ,` / `Kmmv`.
#[test]
fn test_a_script_does_not_follow_its_base_off_the_line_under_an_accent() {
    let spans = vec![
        run(304.72, 6.13, 615.74, 10.91, "E"),
        run(316.64, 4.24, 615.74, 10.91, "("),
        run(323.48, 6.06, 618.49, 10.91, "b"),
        run(320.88, 9.27, 615.74, 10.91, "K"),
        run(330.93, 16.79, 618.49, 7.97, "mmv"),
        run(348.31, 4.24, 615.74, 10.91, ")"),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(rows[3], rows[1], "`K` is on the line under its hat; got {rows:?}");
    assert_eq!(rows[4], rows[1], "`mmv` is on the line; got {rows:?}");
}

/// A script whose nearest row is a row of other scripts stays there.
/// `X^{(n)}_{TDA}`: the `TDA` begins where `X` ends and sits 3.4 pt
/// under it, on the row of the line's other subscripts. Moved onto
/// the base's row it was read in among the base line's runs —
/// `TDAXTDA (n)` — rather than with the scripts the line is read with.
#[test]
fn test_a_script_on_a_row_of_scripts_is_not_moved_to_its_base() {
    let spans = vec![
        run(54.0, 30.0, 335.0, 9.96, "matrices"),
        run(226.16, 9.81, 335.0, 9.96, "εev"),
        run(300.0, 60.0, 335.0, 9.96, "are built"),
        run(396.75, 15.49, 335.0, 9.96, "AX"),
        run(412.24, 2.32, 335.0, 6.97, "("),
        run(230.92, 2.99, 331.61, 6.97, "p"),
        run(412.24, 14.05, 331.61, 6.97, "TDA"),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(rows[6], rows[5], "`TDA` stays with the scripts' row; got {rows:?}");
}

/// The subscript of a large operator set between two lines is read
/// where the operator is read. `∏_r` stands under `if and only if`,
/// alone on its row; its `r` begins where the `∏` ends, but moved
/// onto the `∏`'s row it made a row of two the line regrouping took
/// for a second line, and the scripts of the line above were read
/// after it: `T T = T i` / `τi ω τω`.
#[test]
fn test_a_script_of_a_lone_operator_is_not_moved_to_its_row() {
    let spans = vec![
        run(81.6, 85.5, 544.40, 9.96, "On the other hand,"),
        run(232.6, 57.5, 544.40, 9.96, "if and only if"),
        run(268.8, 9.4, 539.92, 9.96, "Q"),
        run(278.2, 3.8, 537.46, 6.97, "r"),
        run(81.6, 150.0, 532.45, 9.96, "random walk on Hecke algebra"),
        run(302.4, 60.0, 532.45, 9.96, ", where each"),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_ne!(rows[3], rows[2], "`r` is not moved onto the row of `Q`; got {rows:?}");
}

/// A run that begins a cell's width after another is no continuation
/// of it, whatever the writing system. Chinese is set without word
/// spaces, so the space test finds no gap between two table cells,
/// `步骤中明确提示输入数据` and `作用` 29 pt on; read as one run continuing
/// the other, `作用` was drawn across a column cut ahead of its own
/// cell's `2.`.
#[test]
fn test_a_run_a_cell_away_is_no_continuation() {
    let cell = run(121.46, 119.41, 668.86, 10.56, "步骤中明确提示输入数据");
    let next = run(269.57, 21.12, 668.86, 10.56, "作用");
    assert!(!continues_run(&cell, &next));
}

/// The numerator and denominator of an inline fraction stand at one x
/// after the `−` of `exp −½`; the denominator begins where the `−`
/// ends and sits 3.4 pt under the line, like a subscript. Moved onto
/// the `−`'s row as one, it was read before the numerator: `exp −21`.
/// A stack is read as drawn.
#[test]
fn test_a_piece_of_a_stacked_fraction_is_not_moved_as_a_script() {
    let spans = vec![
        run(89.05, 15.22, 661.99, 9.96, "exp"),
        run(110.08, 7.75, 661.99, 9.96, "−"),
        run(119.03, 3.97, 658.56, 6.97, "2"),
        run(119.03, 3.97, 661.99, 6.97, "1"),
        run(124.19, 3.87, 661.99, 9.96, "("),
        run(128.07, 17.73, 661.99, 9.96, "yobs"),
        run(89.05, 9.0, 654.5, 9.96, "L"),
        run(100.0, 9.0, 654.5, 9.96, "= √"),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let (_, _, moved) = snap_rows_with_scripts(&spans, &idx);
    assert!(!moved[2], "the denominator is not moved as a script; got {moved:?}");
}

/// A subscript at the end of a caption's line, the caption set beside a
/// column of text whose lines fall between the caption's: the script's
/// top is nearer the top of the column's line beside it than its
/// baseline is to its base's, but that line's runs stand far to the
/// left, and the script begins where its base ends. It is on its base's
/// row; on the column's line it was read between a broken word's halves.
#[test]
fn test_a_script_beside_another_blocks_line_is_on_its_base_line() {
    let spans = vec![
        run(108.0, 170.0, 296.33, 9.95, "the lines of words"),
        run(108.0, 170.0, 285.42, 10.06, "of another block here and"),
        run(286.2, 218.0, 300.8, 10.0, "a caption set at the side"),
        run(286.2, 192.0, 289.76, 10.0, "its last line ends with"),
        run(478.2, 9.4, 289.76, 10.0, "L"),
        run(487.6, 7.3, 288.26, 7.0, "sc"),
        run(495.4, 2.5, 289.76, 10.0, "."),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(rows[5], rows[4], "`sc` is on the row of `L`; got {rows:?}");
    assert_ne!(rows[5], rows[1], "`sc` is not on the column's line; got {rows:?}");
}

/// A subscript beside the middle of a tall brace: `𝑢ᵢ(𝑡) = 0` with its
/// `𝑖` 0.9 pt from the baseline of a brace piece's row and 1.5 pt from
/// its base's. The brace's pieces are on no line; read on their row,
/// the `𝑖` was set on a line of its own under the equation.
#[test]
fn test_a_script_nearest_a_brace_piece_is_on_its_base_line() {
    let mut spans: Vec<crate::model::TextSpan> = [577.69, 574.70, 571.71, 568.72, 565.73]
        .iter()
        .map(|&y| run(82.11, 5.5, y, 9.96, "\u{23aa}"))
        .collect();
    let base = spans.len();
    spans.push(run(257.48, 4.98, 572.31, 9.96, "𝑢"));
    let script = spans.len();
    spans.push(run(262.80, 2.33, 570.81, 7.27, "𝑖"));
    spans.push(run(266.42, 3.32, 572.31, 9.96, "("));
    spans.push(run(270.09, 2.77, 572.31, 9.96, "𝑡"));
    spans.push(run(273.44, 40.0, 572.31, 9.96, ") = 0 on"));
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(rows[script], rows[base], "`𝑖` is on the row of `𝑢`; got {rows:?}");
}

/// A subscript whose top is level with the top of a brace's last piece,
/// drawn further than a line's height below the piece before it: `kₘ + 1`
/// is one line, and the brace's end is not the line of its `ₘ`.
#[test]
fn test_a_script_level_with_the_end_of_a_wide_set_brace_is_on_its_base_line() {
    let mut spans = vec![
        run(100.0, 8.0, 212.0, 9.0, "\u{23aa}"),
        run(100.0, 8.0, 200.0, 9.0, "\u{23a9}"),
    ];
    let base = spans.len();
    spans.push(run(108.2, 4.1, 204.0, 9.0, "k"));
    let script = spans.len();
    spans.push(run(112.3, 4.6, 203.0, 6.0, "m"));
    spans.push(run(118.0, 7.0, 204.0, 9.0, "+"));
    spans.push(run(127.0, 40.0, 204.0, 9.0, "1 if so"));
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(rows[script], rows[base], "`m` is on the row of `k`; got {rows:?}");
}

/// A tall bracket drawn as one glyph that maps to a piece's character is one
/// line's own bracket, not a stack: a script level with it is read as beside
/// any other bracket.
#[test]
fn test_a_tall_bracket_of_one_glyph_is_no_stack() {
    // The bracket of the line below stands at the same x.
    let rows_with = |bracket: &str| {
        let spans = vec![
            run(100.0, 8.0, 240.0, 9.0, bracket),
            run(100.0, 8.0, 200.0, 9.0, bracket),
            run(108.2, 4.1, 204.0, 9.0, "k"),
            run(112.3, 4.6, 203.0, 6.0, "m"),
            run(118.0, 7.0, 204.0, 9.0, "+"),
            run(127.0, 40.0, 204.0, 9.0, "1 if so"),
        ];
        snap_baselines_to_rows(&spans, &[0, 1, 2, 3, 4, 5])
    };
    assert_eq!(rows_with("\u{239d}"), rows_with("("));
}

/// A run at the same x a line away is not a piece of a script's
/// stack. `Ω¹` with a brace piece's row nearer the `¹` than the line
/// and, 13.7 pt under it, the next line's `(` at the same x: taken for
/// the denominator of a fraction, the `¹` was not moved to its base's
/// line and was read under the display.
#[test]
fn test_a_run_a_line_away_at_the_same_x_does_not_stack_a_script() {
    let mut spans: Vec<crate::model::TextSpan> = [339.60, 336.61, 333.62, 330.64]
        .iter()
        .map(|&y| run(64.13, 5.5, y, 9.96, "\u{23aa}"))
        .collect();
    spans.push(run(313.19, 9.96, 337.21, 9.96, "on"));
    let base = spans.len();
    spans.push(run(331.46, 7.41, 337.21, 9.96, "Ω"));
    let script = spans.len();
    spans.push(run(338.87, 3.64, 335.72, 7.27, "¹"));
    spans.push(run(343.5, 3.32, 337.21, 9.96, "("));
    spans.push(run(338.87, 3.32, 322.0, 9.96, "("));
    spans.push(run(300.0, 60.0, 322.0, 9.96, "the next line"));
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(rows[script], rows[base], "`¹` is on the row of `Ω`; got {rows:?}");
}

/// An OCR layer (invisible text, `Tr` 3) carries the recogniser's
/// estimates of size and baseline. A 7 pt run that happens to begin
/// where an 8 pt run ends, 3 pt under that run's baseline and 1.5 pt
/// over the next row's, is on the row its edges give, not lifted to
/// the run it abuts as if it were a subscript: lifting such runs drew
/// a newspaper's neighbouring column, and a Japanese page's per-glyph
/// runs, onto the wrong lines.
#[test]
fn test_an_ocr_run_abutting_a_larger_one_is_not_its_script() {
    let ocr = |x: f32, w: f32, y: f32, size: f32, text: &str| {
        let mut s = run(x, w, y, size, text);
        s.render_mode = 3;
        s
    };
    let spans = vec![
        ocr(0.0, 40.0, 100.0, 8.0, "resides"),
        ocr(60.0, 40.0, 100.0, 8.0, "nanely-"),
        ocr(110.0, 30.0, 100.0, 8.0, "and"),
        ocr(150.0, 40.0, 95.5, 8.0, "first page,"),
        ocr(40.0, 12.0, 97.0, 7.0, "as"),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(rows[4], rows[3], "`as` is on the 95.5 row; got {rows:?}");
    // Drawn in ink, the same run is a subscript of the run it continues.
    let inked: Vec<crate::model::TextSpan> = spans
        .into_iter()
        .map(|mut s| {
            s.render_mode = 0;
            s
        })
        .collect();
    let rows = snap_baselines_to_rows(&inked, &idx);
    assert_eq!(rows[4], rows[0], "an inked script joins its base; got {rows:?}");
}

/// The counter-case that keeps the narrowing honest. Two runs of
/// comparable height whose tops agree exactly and whose baselines do
/// not — a superscript, a drop capital, a box carrying a descender —
/// must still snap together. This is the case the better-agreeing-edge
/// rule exists for, and it passes with or without the height guard.
#[test]
fn test_comparable_runs_still_snap_on_their_better_edge() {
    // Side by side, as a superscript actually sits: sharing a line
    // means sharing neither ink nor the space it occupies.
    let spans = vec![
        row_span_at(0.0, 700.0, 10.0, "body"),
        row_span_at(12.0, 703.0, 7.0, "sup"),
    ];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(rows[0], rows[1], "runs of similar height still join on whichever edge agrees");
}

#[test]
fn test_safe_float_cmp_normal() {
    assert_eq!(safe_float_cmp(1.0, 2.0), Ordering::Less);
    assert_eq!(safe_float_cmp(2.0, 1.0), Ordering::Greater);
    assert_eq!(safe_float_cmp(1.5, 1.5), Ordering::Equal);
}

#[test]
fn test_safe_float_cmp_nan() {
    assert_eq!(safe_float_cmp(f32::NAN, f32::NAN), Ordering::Equal);
    assert_eq!(safe_float_cmp(f32::NAN, 0.0), Ordering::Greater);
    assert_eq!(safe_float_cmp(0.0, f32::NAN), Ordering::Less);
}

fn tategaki_rect(x: f32, y: f32, w: f32) -> crate::geometry::Rect {
    crate::geometry::Rect::new(x, y, w, 12.0)
}

/// Two well-separated columns: rightmost column first, top-to-bottom
/// within each (the ordering the pre-fix comparator also produced
/// for the well-behaved case — this must not regress).
/// A page offering a cut at every column — groups standing ever
/// further apart — is still read whole and in column order, with
/// the nesting bounded.
/// Columns of Mongolian progress left to right; the same columns of
/// Japanese right to left.
#[test]
fn test_vertical_columns_follow_their_script() {
    let r = |x: f32, y: f32| crate::geometry::Rect::new(x, y, 12.0, 12.0);
    let items = vec![
        ("b1", r(130.0, 700.0)),
        ("a1", r(100.0, 700.0)),
        ("a2", r(100.0, 688.0)),
    ];
    assert!(vertical_columns_run_left_to_right(["ᠠᠡᠢᠣ", "ᠤᠥᠦᠧ"]));
    assert!(!vertical_columns_run_left_to_right(["あかるい", "そら"]));
    let ltr: Vec<&str> = sort_vertical_columns(items.clone(), |it| &it.1, true)
        .iter()
        .map(|it| it.0)
        .collect();
    assert_eq!(ltr, ["a1", "a2", "b1"]);
    let rtl: Vec<&str> = sort_vertical_columns(items, |it| &it.1, false)
        .iter()
        .map(|it| it.0)
        .collect();
    assert_eq!(rtl, ["b1", "a1", "a2"]);
}

#[test]
fn test_sort_vertical_tategaki_bounds_its_cuts() {
    let mut x = 10_000.0f32;
    let mut gap = 20.0f32;
    let mut items = Vec::new();
    for k in 0..2000usize {
        items.push((k, tategaki_rect(x, 700.0, 12.0)));
        x -= gap;
        gap *= 1.002;
    }
    let sorted = sort_vertical_columns(items, |it| &it.1, false);
    assert_eq!(sorted.len(), 2000);
    assert!(sorted.windows(2).all(|w| w[0].1.x > w[1].1.x));
}

/// A vertical table of contents: each column a title at the top and
/// its page number at the foot, the band between them empty. The
/// numbers are short and stand at the foot, so the page is one block
/// and each column reads title then number.
#[test]
fn test_sort_vertical_tategaki_keeps_a_contents_column_whole() {
    let mut items = Vec::new();
    for (k, x) in [320.0, 300.0, 280.0].iter().enumerate() {
        let title = ["A", "C", "E"][k];
        let number = ["B", "D", "F"][k];
        items.push((title, tategaki_rect(*x, 700.0, 12.0)));
        items.push((title, tategaki_rect(*x, 688.0, 12.0)));
        items.push((number, tategaki_rect(*x, 400.0, 12.0)));
    }
    let sorted = sort_vertical_columns(items, |it| &it.1, false);
    let order: String = sorted.iter().map(|it| it.0).collect();
    assert_eq!(order, "AABCCDEEF");
}

/// A headline column standing apart at the right, running the height
/// of two tiers beside it: the headline first, then the tiers one
/// after the other.
#[test]
fn test_sort_vertical_tategaki_cuts_a_headline_off_before_the_tiers() {
    let mut items = vec![
        ("H", tategaki_rect(400.0, 700.0, 12.0)),
        ("H", tategaki_rect(400.0, 388.0, 12.0)),
    ];
    for (label, top) in [("A", 700.0), ("B", 540.0)] {
        for x in [320.0, 300.0] {
            for k in 0..10 {
                items.push((label, tategaki_rect(x, top - 12.0 * k as f32, 12.0)));
            }
        }
    }
    // The headline's middle, so it crosses the band between the tiers.
    for k in 1..26 {
        items.push(("H", tategaki_rect(400.0, 700.0 - 12.0 * k as f32, 12.0)));
    }
    let sorted = sort_vertical_columns(items, |it| &it.1, false);
    let order: String = sorted.iter().map(|it| it.0).collect();
    let expected: String = "H".repeat(27) + &"A".repeat(20) + &"B".repeat(20);
    assert_eq!(order, expected);
}

/// Two tiers of vertical writing stacked down the page, their
/// columns at the same x: the upper tier's columns are read right to
/// left, then the lower tier's, never a column of one joined to the
/// column of the other under it.
#[test]
fn test_sort_vertical_tategaki_reads_stacked_tiers_one_after_the_other() {
    // Two tiers of two columns, four characters each, 32 pt apart;
    // listed scrambled.
    let mut items = Vec::new();
    for (tier, top) in [(0, 700.0), (1, 620.0)] {
        for (col, x) in [(0, 320.0), (1, 300.0)] {
            for k in 0..4 {
                let label = (b'A' + (tier * 8 + col * 4 + k) as u8) as char;
                items.push((label, tategaki_rect(x, top - 12.0 * k as f32, 12.0)));
            }
        }
    }
    items.reverse();
    items.swap(3, 11);
    let sorted = sort_vertical_columns(items, |it| &it.1, false);
    let order: String = sorted.iter().map(|it| it.0).collect();
    assert_eq!(order, "ABCDEFGHIJKLMNOP");
}

#[test]
fn test_sort_vertical_tategaki_two_columns() {
    let items = vec![
        ("D", tategaki_rect(300.0, 700.0, 12.0)),
        ("F", tategaki_rect(300.0, 676.0, 12.0)),
        ("B", tategaki_rect(500.0, 688.0, 12.0)),
        ("C", tategaki_rect(500.0, 676.0, 12.0)),
        ("A", tategaki_rect(500.0, 700.0, 12.0)),
        ("E", tategaki_rect(300.0, 688.0, 12.0)),
    ];
    let sorted = sort_vertical_columns(items, |it| &it.1, false);
    let order: String = sorted.iter().map(|it| it.0).collect();
    assert_eq!(order, "ABCDEF");
}

/// A chain of X-centers each within `tol` of its neighbor but
/// spanning far more than `tol` overall made the old pairwise
/// `|a - b| <= tol` comparator non-transitive (A<B, B<C, C<A),
/// which panicked `sort_by` on Rust 1.81+. Single-linkage
/// clustering must read the whole chain as one column, top to
/// bottom, without panicking.
#[test]
fn test_sort_vertical_tategaki_chained_centers() {
    // Centers step by 8pt across 64 spans (630pt total span) — every
    // adjacent pair is "same column" under a naive tolerance check,
    // but the first and last are 500+pt apart.
    let items: Vec<(usize, crate::geometry::Rect)> = (0..64)
        .map(|i| (i, tategaki_rect(i as f32 * 8.0, ((i * 37) % 64) as f32 * 7.0, 10.0)))
        .collect();
    let sorted = sort_vertical_columns(items, |it| &it.1, false);
    assert_eq!(sorted.len(), 64);
    assert!(
        sorted.windows(2).all(|w| w[0].1.y >= w[1].1.y),
        "one chained column must read top-to-bottom"
    );
}

/// Two spans only 2pt apart (well within `tol`) must land in the
/// same column even when their absolute X-centers straddle what
/// would be a fixed quantization-bucket boundary (e.g. `tol`
/// multiples of 100 straddling x=250). Single-linkage clustering
/// only looks at the gap between neighbors, so it has no such
/// boundary effect — unlike banding each center independently via
/// `round(x / tol)`.
#[test]
fn test_sort_vertical_tategaki_no_boundary_straddle_effect() {
    let items = vec![
        ("near", tategaki_rect(249.0, 700.0, 100.0)),
        ("straddle", tategaki_rect(251.0, 690.0, 100.0)),
        ("far", tategaki_rect(10.0, 680.0, 100.0)),
    ];
    let sorted = sort_vertical_columns(items, |it| &it.1, false);
    // "near" and "straddle" are 2pt apart (tol = 100) so they must
    // share a column and sort top-to-bottom relative to each other,
    // both ahead of the genuinely distant "far" column.
    let order: Vec<&str> = sorted.iter().map(|it| it.0).collect();
    assert_eq!(order, vec!["near", "straddle", "far"]);
}

/// Non-finite coordinates must not panic the sort, and every item
/// must survive the permutation exactly once.
#[test]
fn test_sort_vertical_tategaki_non_finite() {
    let mut items: Vec<(usize, crate::geometry::Rect)> = (0..32)
        .map(|i| (i, tategaki_rect((i % 8) as f32 * 40.0, i as f32 * 5.0, 12.0)))
        .collect();
    items[3].1.x = f32::NAN;
    items[11].1.y = f32::NAN;
    items[17].1.width = f32::NAN;
    items[23].1.x = f32::INFINITY;
    let sorted = sort_vertical_columns(items, |it| &it.1, false);
    let mut ids: Vec<usize> = sorted.iter().map(|it| it.0).collect();
    ids.sort_unstable();
    assert_eq!(ids, (0..32).collect::<Vec<_>>());
}

#[test]
fn test_safe_float_cmp_infinity() {
    assert_eq!(safe_float_cmp(f32::INFINITY, f32::INFINITY), Ordering::Equal);
    assert_eq!(safe_float_cmp(f32::INFINITY, 1.0), Ordering::Greater);
    assert_eq!(safe_float_cmp(f32::NEG_INFINITY, f32::INFINITY), Ordering::Less);
}

/// Verify that sort_by using safe_float_cmp never panics with NaN values.
/// This is a regression test for the "total order" panic that affected 42
/// PDFs across 5 test datasets (issue found in v0.3.11-pre).
#[test]
fn test_sort_with_nan_does_not_panic() {
    let mut values = [3.0_f32, f32::NAN, 1.0, f32::NAN, 2.0, f32::NAN, 0.5];
    values.sort_by(|a, b| safe_float_cmp(*a, *b));
    // NaN values should sort to the end (NaN > all numbers)
    assert!(values[0..4].iter().all(|v| !v.is_nan()));
    assert!(values[4..].iter().all(|v| v.is_nan()));
}

/// Verify transitivity: if a < b and b < c then a < c.
/// The previous `partial_cmp().unwrap_or(Equal)` pattern violated this
/// when NaN was involved, causing Rust's sort to panic.
#[test]
fn test_safe_float_cmp_transitivity() {
    let a = 1.0_f32;
    let b = 2.0_f32;
    let nan = f32::NAN;

    // a < b
    assert_eq!(safe_float_cmp(a, b), Ordering::Less);
    // b < NaN
    assert_eq!(safe_float_cmp(b, nan), Ordering::Less);
    // Therefore a < NaN (transitivity)
    assert_eq!(safe_float_cmp(a, nan), Ordering::Less);
}

/// Cells in the same tabular row with slightly-different Y values
/// must stay together and be ordered by X, not interleaved with
/// cells from other rows.
#[test]
fn test_row_aware_span_cmp_tolerates_y_jitter() {
    // Row 1 at y ≈ 100 with small per-cell jitter.
    // Row 2 at y ≈ 86 (14pt leading below).
    // A strict Y sort would interleave them because some row-1
    // cells have lower Y than some row-2 cells.
    #[derive(Debug, Clone, Copy)]
    struct Cell {
        y: f32,
        x: f32,
        id: &'static str,
    }
    let mut cells = [
        Cell {
            y: 100.5,
            x: 50.0,
            id: "r1-c1",
        },
        Cell {
            y: 99.7,
            x: 150.0,
            id: "r1-c2",
        },
        Cell {
            y: 100.2,
            x: 250.0,
            id: "r1-c3",
        },
        Cell {
            y: 86.4,
            x: 50.0,
            id: "r2-c1",
        },
        Cell {
            y: 85.8,
            x: 150.0,
            id: "r2-c2",
        },
        Cell {
            y: 86.1,
            x: 250.0,
            id: "r2-c3",
        },
    ];
    cells.sort_by(|a, b| row_aware_span_cmp(a.y, a.x, b.y, b.x));
    let order: Vec<&str> = cells.iter().map(|c| c.id).collect();
    assert_eq!(
        order,
        vec!["r1-c1", "r1-c2", "r1-c3", "r2-c1", "r2-c2", "r2-c3"],
        "cells from the same row must stay contiguous and X-sorted"
    );
}

/// Row-aware comparator must still put distinct-leading rows in
/// top-to-bottom reading order.
#[test]
fn test_row_aware_span_cmp_distinct_rows_descending() {
    let mut rows = [
        (100.0f32, 0.0f32, "top"),
        (50.0, 0.0, "middle"),
        (10.0, 0.0, "bottom"),
    ];
    rows.sort_by(|a, b| row_aware_span_cmp(a.0, a.1, b.0, b.1));
    assert_eq!(rows[0].2, "top");
    assert_eq!(rows[1].2, "middle");
    assert_eq!(rows[2].2, "bottom");
}

/// The comparator is used by sort_by, which requires a valid total
/// order. Run a randomized stress test to confirm no transitivity
/// panics.
#[test]
fn test_row_aware_span_cmp_is_total_order() {
    let mut v: Vec<(f32, f32)> = (0..200)
        .map(|i| ((i as f32) * 0.73, ((i * 17) % 500) as f32))
        .collect();
    v.sort_by(|a, b| row_aware_span_cmp(a.0, a.1, b.0, b.1));
}

/// The RTL variant keeps rows top-to-bottom but orders
/// X *descending* (right-to-left) within a row — a pure-RTL line's
/// logical reading order.
/// Two spans in one band at the same x still order by baseline.
#[test]
fn test_sub_band_baseline_difference_still_decides() {
    assert_eq!(
        row_aware_span_cmp(98.36, 232.08, 98.21, 232.08),
        Ordering::Less,
        "one band, one x: the baseline must decide, or sort stability does"
    );
    assert_eq!(row_aware_span_cmp(98.21, 232.08, 98.36, 232.08), Ordering::Greater);
}

/// The banding still does its job: within a band, x decides whatever
/// the baselines are doing. This is the case banding exists for and the
/// tiebreak must not disturb it.
#[test]
fn test_x_still_decides_within_a_band() {
    assert_eq!(row_aware_span_cmp(98.36, 100.0, 98.21, 200.0), Ordering::Less);
    assert_eq!(row_aware_span_cmp(98.21, 100.0, 98.36, 200.0), Ordering::Less);
}

/// `row_band_then_x` deliberately stops before the baseline, so a
/// caller sorting on a synthetic key can apply its own tiebreak on the
/// real geometry. The two comparators must differ in exactly this way,
/// or the split has no effect and the hazard comes back.
#[test]
fn test_band_and_x_comparator_leaves_a_same_x_tie_open() {
    assert_eq!(row_band_then_x(98.21, 232.08, 98.36, 232.08), Ordering::Equal);
    assert_eq!(row_aware_span_cmp(98.21, 232.08, 98.36, 232.08), Ordering::Greater);
    // Wherever x differs the two agree, so swapping one for the other
    // moves nothing except the tie.
    assert_eq!(
        row_band_then_x(98.36, 100.0, 98.21, 200.0),
        row_aware_span_cmp(98.36, 100.0, 98.21, 200.0)
    );
}

/// Two spans in one row share a row key — that is what the key is
/// for — so any tiebreak read back from it compares them equal and
/// hands their order to the sequence they arrived in. A space-only run
/// drawn a fifth of a point under a heading, at the same left edge and
/// emitted first, then sorted ahead of the heading's own text and broke
/// a two-line section title into body text plus its last word.
///
/// The row key settles the band and `x`; the baseline the page draws
/// settles what is left.
#[test]
fn test_shared_row_key_leaves_the_baseline_to_decide() {
    use crate::model::TextSpan;
    let span = |y: f32, text: &str| TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(36.0, y, 100.0, 12.0),
        font_size: 12.0,
        ..Default::default()
    };
    // Emitted in the order a producer drew them: the space first.
    let spans = vec![span(745.73, " "), span(745.93, "Section Title")];
    let idx: Vec<usize> = (0..spans.len()).collect();
    let key = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(key[0], key[1], "the two runs are one row, so the hazard this guards is real");

    // Ordering on the key alone cannot separate them.
    assert_eq!(row_band_then_x_axis(0.0, key[0], 36.0, 0.0, key[1], 36.0), Ordering::Equal);
    // Adding the drawn baseline does, and puts the heading first.
    let ordered = row_band_then_x_axis(0.0, key[0], 36.0, 0.0, key[1], 36.0)
        .then_with(|| safe_float_cmp(spans[1].bbox.y, spans[0].bbox.y));
    assert_eq!(
        ordered,
        Ordering::Greater,
        "the run drawn higher on the page must be read first"
    );
}

/// A different band still wins over x.
#[test]
fn test_different_band_still_wins_over_x() {
    assert_eq!(row_aware_span_cmp(120.0, 400.0, 98.0, 50.0), Ordering::Less);
}

/// Identical geometry is genuinely equal — the comparator must not
/// invent an order where there is no evidence for one.
#[test]
fn test_identical_geometry_is_equal() {
    assert_eq!(row_aware_span_cmp(98.36, 232.08, 98.36, 232.08), Ordering::Equal);
}

#[test]
fn test_row_aware_span_cmp_rtl_within_row_is_descending() {
    // Same row (Y within band), laid out left-to-right by X.
    let mut row = [
        (100.0f32, 10.0f32, "leftmost"),
        (100.0, 50.0, "mid"),
        (100.0, 90.0, "rightmost"),
    ];
    row.sort_by(|a, b| row_aware_span_cmp_rtl(a.0, a.1, b.0, b.1));
    // Rightmost (highest X) reads first in RTL.
    assert_eq!(["rightmost", "mid", "leftmost"], [row[0].2, row[1].2, row[2].2]);
}

/// Rows still order top-to-bottom regardless of the within-row flip.
#[test]
fn test_row_aware_span_cmp_rtl_rows_top_to_bottom() {
    let mut rows = [
        (10.0f32, 0.0f32, "bottom"),
        (100.0, 0.0, "top"),
        (50.0, 0.0, "middle"),
    ];
    rows.sort_by(|a, b| row_aware_span_cmp_rtl(a.0, a.1, b.0, b.1));
    assert_eq!(["top", "middle", "bottom"], [rows[0].2, rows[1].2, rows[2].2]);
}

/// Must be a valid total order for `sort_by` (no transitivity panic).
#[test]
fn test_row_aware_span_cmp_rtl_is_total_order() {
    let mut v: Vec<(f32, f32)> = (0..200)
        .map(|i| ((i as f32) * 0.73, ((i * 17) % 500) as f32))
        .collect();
    v.sort_by(|a, b| row_aware_span_cmp_rtl(a.0, a.1, b.0, b.1));
}

/// Sort a large array with mixed NaN/normal values to stress-test.
#[test]
fn test_sort_stress_with_nan() {
    let mut values: Vec<f32> = (0..100).map(|i| i as f32).collect();
    // Insert NaN at various positions
    for i in (0..100).step_by(7) {
        values[i] = f32::NAN;
    }
    // Must not panic
    values.sort_by(|a, b| safe_float_cmp(*a, *b));
}

#[test]
fn test_safe_prefix_ascii() {
    assert_eq!(safe_prefix("hello", 3), "hel");
    assert_eq!(safe_prefix("hello", 10), "hello");
    assert_eq!(safe_prefix("", 5), "");
    assert_eq!(safe_prefix("hi", 0), "");
}

#[test]
fn test_safe_prefix_multibyte() {
    let text = "✚✳★✵"; // 4 × 3-byte chars = 12 bytes
    assert_eq!(safe_prefix(text, 10), "✚✳★"); // rounds down from 10 to 9
    assert_eq!(safe_prefix(text, 9), "✚✳★"); // exact boundary
    assert_eq!(safe_prefix(text, 12), "✚✳★✵"); // full string
}

#[test]
fn test_safe_suffix_ascii() {
    assert_eq!(safe_suffix("hello", 3), "llo");
    assert_eq!(safe_suffix("hello", 10), "hello");
    assert_eq!(safe_suffix("", 5), "");
    assert_eq!(safe_suffix("hi", 0), "");
}

#[test]
fn test_safe_suffix_multibyte() {
    let text = "AB✚✳★✵"; // 14 bytes: A(0) B(1) ✚(2..5) ✳(5..8) ★(8..11) ✵(11..14)
                         // 14 - 10 = 4, byte 4 is inside ✚ → rounds up to 5
    assert_eq!(safe_suffix(text, 10), "✳★✵");
}

/// Runs drawn in `order` (their `sequence`), each `(text, x, width, y, size)`.
fn drawn(runs: &[(&str, f32, f32, f32, f32)], order: &[usize]) -> Vec<crate::model::TextSpan> {
    runs.iter()
        .zip(order)
        .map(|(&(t, x, w, y, s), &q)| {
            let mut span = sized_at(t, x, w, y, s);
            span.sequence = q;
            span
        })
        .collect()
}

/// A list `( K, ∂, ∂` and the sentence going on after it share one
/// baseline (580.86, 10.91 pt); a bar accent of the same size rides
/// 2.88 pt up over the last item, ending 1.06 pt past it. The sentence's
/// runs are on the list's row, not the bar's.
#[test]
fn test_runs_on_a_baseline_stay_on_its_row_past_a_raised_bar() {
    let spans = drawn(
        &[
            ("=", 479.38, 5.94, 593.81, 10.91),
            ("(", 126.67, 4.85, 580.86, 10.91),
            ("K, ∂, ∂", 131.52, 29.66, 580.86, 10.91),
            ("¯", 156.77, 5.45, 583.74, 10.91),
            (", are motilusan ", 166.64, 70.48, 580.86, 10.91),
            ("epovidager obi nutefalomi:", 238.28, 119.89, 580.86, 10.91),
        ],
        &[0, 1, 2, 5, 7, 13],
    );
    let all: Vec<usize> = (0..spans.len()).collect();
    let row = snap_baselines_to_rows(&spans, &all);
    assert_eq!(row[4], row[1], "the sentence goes on on the list's row: {row:?}");
    assert_eq!(row[5], row[1], "the sentence goes on on the list's row: {row:?}");
}

/// `R(1) =` is followed by a tilde drawn 2.8 pt over the line (9.96 pt)
/// at the equals sign's x, then `E` with a raised `¹` and the rest of the
/// sentence on the baseline: every run on the baseline is one row.
#[test]
fn test_a_tilde_over_an_equals_sign_leaves_its_line_one_row() {
    let spans = drawn(
        &[
            ("ka", 548.18, 7.13, 360.54, 9.96),
            ("remotilusane povidag ero ", 56.69, 316.21, 349.08, 9.96),
            ("umeka", 373.51, 22.02, 349.08, 9.96),
            ("R(1) =", 398.63, 30.72, 349.08, 9.96),
            ("∼", 421.6, 7.75, 351.88, 9.96),
            ("E", 432.12, 6.11, 349.08, 9.96),
            ("¹", 438.8, 3.97, 352.7, 6.97),
            ("mot ilusane. Pov ", 446.37, 76.88, 349.08, 9.96),
            ("idagero", 523.86, 31.44, 349.08, 9.96),
        ],
        &[0, 1, 21, 22, 23, 25, 26, 27, 33],
    );
    let all: Vec<usize> = (0..spans.len()).collect();
    let row = snap_baselines_to_rows(&spans, &all);
    for k in [3, 5, 7, 8] {
        assert_eq!(row[k], row[2], "run {k} is on the line's row: {row:?}");
    }
}

/// A norm `kar` (11.96 pt) followed by its subscript group: `E` 7.97 pt
/// set 2.52 pt low, a stacked `1` over `0` (5.98 pt), `(Ω)` 7.97 pt, then
/// `=` back on the baseline. The subscript group is moved onto the norm's
/// row; the raised `1` does not take the row alone.
#[test]
#[ignore = "open: a stacked script pair splits its base off the line"]
fn test_a_subscript_group_with_a_stacked_pair_joins_its_base_row() {
    let spans = drawn(
        &[
            ("kar", 238.32, 18.72, 172.8, 11.96),
            ("E", 257.04, 6.96, 170.28, 7.97),
            ("1", 264.6, 3.6, 173.04, 5.98),
            ("0", 264.0, 3.6, 167.76, 5.98),
            ("(Ω)", 268.68, 12.6, 170.28, 7.97),
            ("=", 285.12, 9.12, 172.8, 11.96),
        ],
        &[0, 3, 4, 5, 6, 7],
    );
    let all: Vec<usize> = (0..spans.len()).collect();
    let row = snap_baselines_to_rows(&spans, &all);
    assert_eq!(row[1], row[0], "the letter is on the norm's row: {row:?}");
    assert_eq!(row[4], row[0], "the argument is on the norm's row: {row:?}");
}

/// A sentence line (9.96 pt, baseline 154.12) over a formula line
/// (142.17) whose radical sign, the same size, is drawn 8.24 pt above the
/// formula's baseline and 3.71 pt under the sentence's. A glyph of the
/// line's own size that far off its baseline is not on that row.
#[test]
#[ignore = "open: a tall radical is read into the line above it"]
fn test_a_radical_of_the_body_size_off_the_baseline_is_not_on_that_row() {
    let spans = drawn(
        &[
            ("ka REM ", 54.0, 35.89, 154.12, 9.96),
            (
                "otilus. An epovida g erobinute falomipe surakod en ",
                91.39,
                223.79,
                154.12,
                9.96,
            ),
            (
                "ibatuvolegasirume karemotil usa-nepov idag erobin utefalo",
                316.69,
                245.4,
                154.12,
                9.96,
            ),
            ("mi Pes.", 54.0, 28.85, 142.17, 9.96),
            ("/", 307.99, 4.98, 142.17, 9.96),
            ("√", 312.97, 8.3, 150.41, 9.96),
        ],
        &[0, 4, 20, 31, 34, 35],
    );
    let all: Vec<usize> = (0..spans.len()).collect();
    let row = snap_baselines_to_rows(&spans, &all);
    assert_ne!(row[5], row[1], "the radical is not on the sentence's row: {row:?}");
}

/// A 7.82 pt figure label sits 3.54 pt above a 9.96 pt body line that
/// ends in a hyphen, 107 pt right of the line's end. It touches no run of
/// the line, so it is not one of its scripts and not on its row.
#[test]
#[ignore = "open: a figure label beside a hyphenated line end keeps the word apart"]
fn test_a_label_far_past_a_lines_end_is_not_on_its_row() {
    let spans = drawn(
        &[
            ("Karemotil Usane", 364.95, 54.12, 702.67, 7.82),
            ("pov idagero binutefal om ipesu rakod-", 108.0, 150.09, 699.13, 9.96),
            ("enib atuvol. Egas, irumekar emotil usa", 108.0, 148.43, 688.22, 9.96),
        ],
        &[0, 1, 12],
    );
    let all: Vec<usize> = (0..spans.len()).collect();
    let row = snap_baselines_to_rows(&spans, &all);
    assert_ne!(row[0], row[1], "the label is not on the line's row: {row:?}");
}

/// A 10.91 pt line holds a barless inline fraction: a 7.97 pt numerator
/// raised 4.32 pt and a 7.97 pt denominator lowered 3.72 pt over the same
/// x span. Numerator and denominator are not one row.
#[test]
#[ignore = "open: a barless inline fraction is read glyph by glyph across its parts"]
fn test_a_barless_fractions_numerator_and_denominator_are_two_rows() {
    let spans = drawn(
        &[
            ("·", 342.12, 3.02, 264.48, 10.91),
            ("g", 354.36, 3.92, 268.8, 7.97),
            ("−", 362.28, 6.58, 268.8, 7.97),
            ("1", 368.88, 4.23, 268.8, 7.97),
            ("-oBIN ute", 386.4, 48.0, 264.48, 10.91),
            ("e", 348.72, 3.92, 260.76, 7.97),
            ("+", 356.64, 6.58, 260.76, 7.97),
            ("r", 363.24, 4.41, 260.76, 7.97),
            ("−", 367.92, 6.58, 260.76, 7.97),
            ("1", 374.52, 4.23, 260.76, 7.97),
        ],
        &[7, 8, 10, 11, 17, 12, 13, 14, 15, 16],
    );
    let all: Vec<usize> = (0..spans.len()).collect();
    let row = snap_baselines_to_rows(&spans, &all);
    assert_ne!(row[1], row[5], "numerator and denominator are two rows: {row:?}");
}

/// A superscript set between two pieces of a smaller row under a line
/// (a name `G`, its `0` lowered and its `1` raised, then `(V)`) goes
/// with that row and not up to the line above it.
#[test]
fn test_a_superscript_over_two_pieces_of_a_lower_row_stays_with_that_row() {
    let spans = vec![
        sized_at("|u|", 200.0, 18.0, 500.0, 12.0),
        sized_at("G", 219.0, 7.0, 497.0, 8.0),
        sized_at("0", 226.0, 3.5, 494.5, 6.0),
        sized_at("1", 226.5, 3.5, 500.5, 6.0),
        sized_at("(V)", 230.0, 12.5, 497.0, 8.0),
        sized_at("=", 246.0, 9.0, 500.0, 12.0),
        sized_at("5", 258.0, 7.0, 500.0, 12.0),
    ];
    // As the rows leave it: the name's pieces on one row, the `1` alone
    // on a baseline of its own, nearer the line above than the name's.
    let idx: Vec<usize> = (0..spans.len()).collect();
    let mut rows: Vec<f32> = spans.iter().map(|s| s.bbox.y).collect();
    let mut seeds = idx.clone();
    for p in [2, 4] {
        rows[p] = rows[1];
        seeds[p] = 1;
    }
    keep_a_glyph_between_pieces_of_a_line(&spans, &idx, &mut rows, &mut seeds);
    assert_eq!(rows[3], rows[1], "the superscript left its row: {rows:?}");
    assert_eq!(seeds[3], 1, "{seeds:?}");
}

/// A subscript on its base's row stays there, though an accent over the
/// base ends where the subscript begins: a letter with a tilde over it
/// and the subscript `12` after it, three times along a row, is read
/// with the subscripts on the letters' row, not the accents'.
#[test]
fn test_a_subscript_on_its_base_row_is_not_moved_to_an_accent_over_the_base() {
    let mut spans = Vec::new();
    for x in [100.0_f32, 160.0, 220.0] {
        spans.push(run(x + 1.5, 5.5, 503.0, 11.0, "~"));
    }
    let base = spans.len();
    for x in [100.0_f32, 160.0, 220.0] {
        spans.push(run(x, 8.5, 500.0, 11.0, "P"));
    }
    let subs = spans.len();
    for (x, t) in [(100.0_f32, "12"), (160.0, "22"), (220.0, "32")] {
        spans.push(run(x + 8.5, 8.5, 498.5, 8.0, t));
    }
    spans.push(run(250.0, 30.0, 500.0, 11.0, "= 0"));
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    for k in subs..subs + 3 {
        assert_eq!(rows[k], rows[base], "`{}` is on the letters' row; got {rows:?}", spans[k].text);
    }
}

/// A lone operator carries no script. A fraction's denominator `b2/n`
/// begins where a minus sign ends, smaller and lower, beside the rows of
/// a stacked fraction earlier on the line: it stays on its own row, not
/// lifted onto the line as the minus sign's subscript.
#[test]
fn test_a_denominator_after_an_operator_is_not_its_script() {
    let mut spans = vec![
        run(200.0, 16.0, 300.0, 11.0, "2 +"),
        run(220.0, 5.5, 304.0, 8.0, "a"),
        run(225.5, 6.5, 304.0, 8.0, "-"),
        run(232.0, 5.0, 304.0, 8.0, "b"),
        run(220.0, 5.5, 296.0, 8.0, "a"),
        run(225.5, 6.5, 296.0, 8.0, "+"),
        run(232.0, 5.0, 296.0, 8.0, "b"),
        run(240.0, 17.0, 300.0, 11.0, "log"),
        run(260.0, 8.5, 300.0, 11.0, "-"),
        run(277.0, 4.0, 304.0, 8.0, "2"),
        run(290.0, 4.0, 300.0, 11.0, "("),
        run(294.0, 9.0, 300.0, 11.0, "Y"),
    ];
    for k in 0..6 {
        let y = 360.0 - 14.0 * k as f32 - if k > 2 { 80.0 } else { 0.0 };
        spans.push(run(72.0, 400.0, y, 11.0, "a plain line of words near the formula"));
    }
    let script = spans.len();
    spans.push(run(268.5, 5.0, 296.0, 8.0, "b"));
    spans.push(run(273.5, 3.5, 296.0, 5.0, "2"));
    let rest = spans.len();
    spans.push(run(277.0, 9.5, 296.0, 8.0, "/n"));
    let idx: Vec<usize> = (0..spans.len()).collect();
    let rows = snap_baselines_to_rows(&spans, &idx);
    assert_eq!(rows[script], rows[rest], "`b` is on the row of `/n`; got {rows:?}");
}

/// An exponent group of five small runs raised over a line, and past the
/// equals sign a second group: a letter set higher with small scripts of
/// its own. Every run of the first group is on one row; its last runs do
/// not join the second group.
#[test]
fn test_an_exponent_group_keeps_its_runs_on_one_row() {
    let spans = drawn(
        &[
            (") = (", 200.0, 24.0, 500.0, 10.0),
            ("-", 224.0, 8.0, 500.0, 10.0),
            ("1)", 232.0, 9.0, 500.0, 10.0),
            ("|", 241.0, 2.5, 504.0, 7.0),
            ("B", 243.5, 6.5, 504.0, 7.0),
            ("n{", 250.0, 9.5, 504.0, 7.0),
            ("q", 259.5, 4.5, 504.0, 7.0),
            ("}|", 264.0, 6.5, 504.0, 7.0),
            ("e", 271.0, 4.5, 500.0, 10.0),
            ("=", 305.0, 8.0, 500.0, 10.0),
            ("m", 328.0, 4.5, 506.0, 10.0),
            ("P", 333.0, 6.5, 504.0, 7.0),
            ("u{", 340.0, 9.5, 504.0, 7.0),
        ],
        &[10, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26],
    );
    let all: Vec<usize> = (0..spans.len()).collect();
    let row = snap_baselines_to_rows(&spans, &all);
    assert_eq!(row[6], row[3], "the group's later runs share its row: {row:?}");
    assert_eq!(row[7], row[3], "the group's later runs share its row: {row:?}");
}

/// Runs set in plain rows get their rows without a search, and the answer is
/// the search's; one raised, small, overlapping or touching run sends the
/// page to the search.
#[test]
fn test_rows_already_set_apart_are_read_as_they_stand() {
    let mut spans = Vec::new();
    for r in 0..6 {
        for c in 0..4 {
            // Rows given out of order, as a table drawn by columns does.
            let y = 700.0 - 14.0 * ((r * 5) % 6) as f32;
            spans.push(sized_at("Cell", 72.0 + 90.0 * c as f32, 30.0, y, 9.0));
        }
    }
    let idx: Vec<usize> = (0..spans.len()).collect();
    let (rows, seeds) = rows_set_apart(&spans, &idx).expect("plain rows");
    let (searched, searched_seeds) = snap_rows_impl(&spans, &idx, None);
    assert_eq!((&rows, &seeds), (&searched, &searched_seeds));
    for (k, s) in spans.iter().enumerate() {
        assert_eq!(rows[k], s.bbox.y);
        assert_eq!(seeds[k], k - k % 4);
    }

    let refused = |change: &dyn Fn(&mut crate::model::TextSpan)| {
        let mut spans = spans.clone();
        change(&mut spans[5]);
        rows_set_apart(&spans, &idx).is_none()
    };
    assert!(refused(&|s| s.text_rise = 2.0), "a raised run");
    assert!(refused(&|s| s.font_size = 6.0), "a run of another size");
    assert!(refused(&|s| s.bbox.x -= 65.0), "a run over its neighbour");
    assert!(refused(&|s| s.bbox.y += 1.0), "a run into the row above");
    assert!(refused(&|s| s.rotation_degrees = 90.0), "a turned run");
    assert!(refused(&|s| s.text = " ".into()), "a blank run");
}

/// Runs the search moves onto another row are left to it: a radical sign
/// above the line whose gap it fills, though no box reaches into the row
/// above, and rows within the snap tolerance whose tops only round apart.
#[test]
fn test_rows_close_enough_to_snap_are_searched() {
    let same = |spans: &[crate::model::TextSpan]| {
        let idx: Vec<usize> = (0..spans.len()).collect();
        assert_eq!(snap_rows(spans, &idx), snap_rows_impl(spans, &idx, None));
    };
    let mut radical = sized_at("\u{221a}", 100.0, 10.0, 700.0, 12.0);
    radical.sequence = 1;
    let mut after = sized_at("2 of them", 110.0, 40.0, 689.0, 11.0);
    after.sequence = 2;
    let spans = [
        sized_at("the root /", 50.0, 50.0, 689.0, 11.0),
        radical,
        after,
    ];
    let (rows, _) = snap_rows(&spans, &[0, 1, 2]);
    assert_eq!(rows, [689.0; 3], "the sign is on the line its gap is in");
    same(&spans);
    let low = |x: f32, y: f32, h: f32| {
        let mut s = sized_at("word", x, 30.0, y, h);
        s.font_size = 2.0;
        s
    };
    same(&[low(0.0, 700.0, 3.000_000_2), low(50.0, 697.0, 3.000_000_2)]);
    same(&[low(0.0, 1.0e8, 3.5), low(50.0, 99_999_992.0, 8.0)]);
    let plain = |x: f32, y: f32| sized_at("word", x, 30.0, y, 9.0);
    same(&[plain(100.0, -0.0), plain(0.0, 0.0), plain(0.0, 14.0)]);
}

/// Runs drawn at one place, more than are gathered at once, among lines on both sides: the
/// rows are those found with every run measured.
#[test]
fn test_many_runs_at_one_place_keep_the_rows_of_the_runs_beside_them() {
    for stacked in [3, 16, 17, 18, 60] {
        let mut spans: Vec<crate::model::TextSpan> = Vec::new();
        for k in 0..stacked {
            spans.push(sized_at(&format!("s{k}"), 72.0, 40.0, 500.0, 10.0));
        }
        for (k, y) in [500.0, 501.0, 499.0, 512.0, 488.0, 500.0]
            .into_iter()
            .enumerate()
        {
            spans.push(sized_at(&format!("b{k}"), 130.0 + 60.0 * k as f32, 40.0, y, 10.0));
        }
        let idx: Vec<usize> = (0..spans.len()).collect();
        let (_, rows) = snap_rows(&spans, &idx);
        let of_neighbours = &rows[stacked..];
        let first = rows[0];
        let on_first: Vec<bool> = of_neighbours.iter().map(|&r| r == first).collect();
        assert_eq!(on_first, [true, true, true, false, false, true], "{stacked} at one place");
    }
}

/// A tall page whose lines start at the same few places, each line a point below the last and
/// beginning where the last ends. Every row then has an end where a run begins, and only the
/// rows near the run's own height can hold a base of it: what is read grows with the lines.
#[test]
fn test_lines_that_start_at_the_same_places_down_a_page_are_snapped_in_linear_work() {
    let read = |lines: usize| {
        let spans: Vec<crate::model::TextSpan> = (0..lines)
            .map(|k| {
                let (along, down) = ((k % 50) as f32, k as f32);
                sized_at("l", 32.0 * along, 27.0, 50_000.0 - down, 120.0 + along)
            })
            .collect();
        let idx: Vec<usize> = (0..lines).collect();
        crate::work::reset();
        let rows = snap_rows(&spans, &idx);
        let work = crate::work::count(crate::work::Work::RowsGathered);
        if lines <= 2_000 {
            FULL_GATHERING.with(|full| full.set(true));
            let of_every_row = snap_rows(&spans, &idx);
            FULL_GATHERING.with(|full| full.set(false));
            assert_eq!(rows, of_every_row);
        }
        work
    };
    let (small, large) = (read(2_000), read(16_000));
    assert!(large <= 10 * small, "2,000 lines read {small} rows, 16,000 read {large}");
}
