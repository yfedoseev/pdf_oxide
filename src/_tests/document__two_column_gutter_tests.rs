use super::*;

/// One run, built from a row of geometry.
///
/// The text is placeholder — words of `x` between the given numbers of
/// leading and trailing spaces — and `char_widths` is built so the leading
/// spaces occupy `pre`, the trailing spaces `post`, and the ink the rest.
/// That is exactly the arithmetic the extent measurement performs, and no
/// wording is needed to exercise it.
fn run_from(row: &str) -> Option<TextSpan> {
    let f: Vec<&str> = row.split('\t').collect();
    if f.len() != 11 {
        return None;
    }
    let num = |i: usize| f[i].parse::<f32>().unwrap_or(0.0);
    let cnt = |i: usize| f[i].parse::<usize>().unwrap_or(0);
    let (x, y, w, h, size, rot) = (num(0), num(1), num(2), num(3), num(4), num(5));
    let (n, lead, trail) = (cnt(6), cnt(7), cnt(8));
    let (pre, post) = (num(9).max(0.0), num(10).max(0.0));
    let mid = n.checked_sub(lead + trail)?;
    if mid == 0 {
        return None;
    }
    let mut text = String::with_capacity(n);
    text.push_str(&" ".repeat(lead));
    for i in 0..mid {
        // Words, so the region classifier sees prose and not one long token.
        text.push(if i > 0 && i % 7 == 0 { ' ' } else { 'x' });
    }
    text.push_str(&" ".repeat(trail));
    let ink = (w - pre - post).max(0.0);
    let mut char_widths = Vec::with_capacity(n);
    char_widths.extend(std::iter::repeat_n(pre / lead.max(1) as f32, lead));
    char_widths.extend(std::iter::repeat_n(ink / mid as f32, mid));
    char_widths.extend(std::iter::repeat_n(post / trail.max(1) as f32, trail));
    Some(TextSpan {
        provenance: None,
        snap_shift: 0.0,
        drawn_parts: Vec::new(),
        past_pen: Vec::new(),
        text_rise: 0.0,
        text,
        bbox: crate::geometry::Rect {
            x,
            y,
            width: w,
            height: h,
        },
        font_name: "F1".to_string(),
        font_size: size,
        font_weight: crate::layout::FontWeight::Normal,
        is_italic: false,
        is_monospace: false,
        color: crate::layout::Color::new(0.0, 0.0, 0.0),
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
        artifact_type: None,
        char_widths,
        char_x_offsets: Vec::new(),
        heading_level: None,
        rotation_degrees: rot,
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
    })
}

fn page(tsv: &str) -> Vec<TextSpan> {
    tsv.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .filter_map(run_from)
        .enumerate()
        .map(|(i, mut s)| {
            s.sequence = i;
            s
        })
        .collect()
}

/// A span of `text` at `x`, `y`, `w` pt wide, for the band test below.
fn at(text: &str, x: f32, y: f32, w: f32) -> TextSpan {
    let mut s =
        run_from(&format!("{x}\t{y}\t{w}\t10\t10\t0.0\t{}\t0\t0\t0\t0", text.chars().count()))
            .expect("a run");
    s.text = text.to_string();
    s.char_widths = Vec::new();
    s
}

/// A spread whose gutter between its two pages runs clear from top to
/// bottom is cut there, though one page holds a block of two narrower
/// columns under its own title and standfirst. The block's gutter stands
/// only under that page's banner — the standfirst crosses it and stops
/// short of the gutter between the pages — so it is that page's own
/// business, not a third column of the spread. Taken for one, it
/// declined the cut between the pages, and the full-measure paragraph
/// beside the block was read in pieces.
#[test]
fn test_a_gutter_local_to_one_half_does_not_decline_the_cut() {
    let mut spans = Vec::new();
    let prose = "word word word word word word word word word";
    // The right-hand page: one column of forty full-measure lines.
    for i in 0..40 {
        spans.push(at(prose, 320.0, 740.0 - 11.0 * i as f32, 250.0));
    }
    // The left-hand page: a title, three standfirst lines across the
    // page's measure, and a block of two columns under them.
    spans.push(at("YOUR FOUR WEEK PLAN", 60.0, 740.0, 150.0));
    for i in 0..3 {
        spans.push(at(prose, 40.0, 715.0 - 12.0 * i as f32, 245.0));
    }
    let narrow = "word word word word word word";
    for i in 0..24 {
        let y = 660.0 - 11.0 * i as f32;
        spans.push(at(narrow, 40.0, y, 113.0));
        spans.push(at(narrow, 175.0, y, 115.0));
    }
    let gutter = PdfDocument::classifier_column_gutter(&spans)
        .expect("the gutter between the two pages runs the page's height");
    assert!((290.0..=320.0).contains(&gutter), "the cut is between the pages, at {gutter}");
}

/// Three columns of prose whose two left columns share a subheading are
/// Still three columns. `prose_two_column_gutter`'s coverage
/// sweep closes a corridor on one bridging run, so the subheading hid
/// the first gutter and the page was cut at the second; the two left
/// columns were then read across each other. The third column here is
/// short — eleven runs, under the fifteen-percent bar the left-edge
/// clustering asks of a column start — so that gate does not save the
/// page either, as it did not on the spread that showed this.
/// Two columns of prose under lines set across the whole measure, each
/// cut into pieces where a citation changes the fill colour: the pieces
/// of one line are that line, wider than a column, and the gutter
/// between the columns stays found. A line cut in one colour at a
/// change of font keeps its pieces.
#[test]
fn test_classifier_gutter_takes_a_full_line_cut_by_colour_as_one_line() {
    let mut spans = Vec::new();
    for i in 0..12 {
        let y = 600.0 - 12.0 * i as f32;
        spans.push(at("words of the left column", 72.0, y, 210.0));
        spans.push(at("words of the right column", 310.0, y, 220.0));
    }
    for n in 0..8 {
        let y = 796.0 - 12.0 * n as f32;
        for (k, (x, w)) in [(72.0f32, 140.0f32), (212.0, 150.0), (362.0, 168.0)]
            .into_iter()
            .enumerate()
        {
            let mut s = at("a piece of a full line", x, y, w);
            s.color = crate::layout::Color::new(0.0, if k == 1 { 0.5 } else { 0.0 }, 0.0);
            spans.push(s);
        }
    }
    let gutters = PdfDocument::classifier_column_gutters(&spans);
    assert!(
        gutters.is_some_and(|(first, _)| (282.0..=310.0).contains(&first)),
        "the pieces of lines cut by colour hid the gutter: {gutters:?}"
    );
}

/// A one-column page under a figure: a small table at the left and a
/// chart's labels at the right over prose set across the measure. One
/// prose line is cut by colour, and the join of its pieces stops at a word
/// space short of a run in the other colour: the pieces it takes are not
/// the whole printed line, and stay column content. No gutter is found
/// through the chart.
#[test]
fn test_a_colour_join_stopped_short_of_its_line_opens_no_gutter() {
    let colour = |mut s: TextSpan, blue: bool| {
        s.color = crate::layout::Color::new(
            0.0,
            if blue { 0.35 } else { 0.0 },
            if blue { 0.66 } else { 0.0 },
        );
        s
    };
    let mut spans = Vec::new();
    for i in 0..14 {
        let y = 720.0 - 14.0 * i as f32;
        spans.push(at("Label row 1,000 250,000", 71.0, y, 159.0));
        let x = 250.0 + 18.0 * (i % 7) as f32;
        spans.push(at("chart label", x, y - 5.0, 52.0));
        spans.push(at("tick", 470.0 - 9.0 * (i % 5) as f32, y - 3.0, 22.0));
    }
    for i in 0..16 {
        let y = 500.0 - 12.0 * i as f32;
        if i == 3 {
            // Cut by colour, and a word space before the second change.
            spans.push(colour(at("a prose line cut by colour at a", 71.0, y, 163.6), false));
            spans.push(colour(at("28", 234.6, y, 10.0), true));
            spans.push(colour(at("and running on past the middle", 244.6, y, 119.7), false));
            spans.push(colour(at("3", 368.4, y, 5.0), true));
            spans.push(colour(at("and the rest of its words", 373.4, y, 85.4), false));
            spans.push(colour(at("to the right edge", 458.8, y, 82.2), false));
        } else {
            spans.push(at("a prose line set across the whole measure of the page", 71.0, y, 470.0));
        }
    }
    let gutters = PdfDocument::classifier_column_gutters(&spans);
    assert!(gutters.is_none(), "a gutter was found through the figure: {gutters:?}");
}

/// A table of four unruled columns whose cells wrap, the first column
/// holding labels on a few rows only, under prose across the measure: no
/// two-column page is found in it.
#[test]
fn test_an_unruled_table_of_four_columns_is_no_two_column_page() {
    let mut spans = Vec::new();
    for i in 0..6 {
        let y = 720.0 - 11.0 * i as f32;
        spans.push(at("a line of prose set across the whole measure here", 50.8, y, 383.0));
    }
    spans.push(at("a line of prose ending near the middle", 46.0, 648.0, 206.0));
    spans.push(at("Table six: the title of the table", 156.0, 630.0, 176.0));
    let mut y = 615.0f32;
    for group in 0..7 {
        if group == 0 || group == 4 {
            spans.push(at("A group header row", 183.0, y, 125.0));
            y -= 10.96;
        }
        for row in 0..5 {
            if row < 2 {
                spans.push(at("Item label part", 50.8, y, 80.0));
            }
            spans.push(at("cell words of two", 147.5, y, 84.0));
            spans.push(at("other cell words", 248.2, y, 86.0));
            spans.push(at("last cell words a", 348.9, y, 85.0));
            y -= 10.96;
        }
    }
    let gutters = PdfDocument::classifier_column_gutters(&spans);
    assert!(gutters.is_none(), "a column gutter was found in the table: {gutters:?}");
}

#[test]
fn test_a_full_line_cut_by_colour_is_no_column_content() {
    let colour = |s: &mut TextSpan, k: usize| {
        s.color = crate::layout::Color::new(0.0, if k == 1 { 0.5 } else { 0.0 }, 0.0);
    };
    let page = |cut_by: &str| {
        let mut spans = Vec::new();
        for i in 0..12 {
            let y = 600.0 - 12.0 * i as f32;
            spans.push(at("words of the left column", 72.0, y, 210.0));
            spans.push(at("words of the right column", 310.0, y, 220.0));
        }
        for (n, y) in [700.0f32, 688.0].into_iter().enumerate() {
            for (k, (x, w)) in [(72.0f32, 140.0f32), (212.0, 150.0), (362.0, 168.0)]
                .into_iter()
                .enumerate()
            {
                let mut s = at("a piece of a full line", x, y, w);
                if cut_by == "colour" {
                    colour(&mut s, k);
                } else {
                    s.font_name = format!("F{k}{n}");
                }
                spans.push(s);
            }
        }
        spans
    };
    let gutter = PdfDocument::prose_two_column_gutter(&page("colour"))
        .expect("the gutter under lines cut by colour");
    assert!((282.0..=310.0).contains(&gutter), "gutter at {gutter}");
    assert_eq!(
        PdfDocument::prose_two_column_gutter(&page("font")),
        None,
        "pieces cut at a change of font are pieces, as before"
    );
}

#[test]
fn test_three_prose_columns_bridged_by_a_subheading_are_declined() {
    let mut spans = Vec::new();
    let text = "word word word word word word";
    // Two columns of forty body lines and a third of eleven pull-quote
    // lines at twice the size, all three the same height.
    for (start, end, lines, leading, size) in [
        (40.0, 380.0, 40, 12.0, 10.0),
        (400.0, 740.0, 40, 12.0, 10.0),
        (760.0, 1100.0, 11, 43.6, 20.0),
    ] {
        for i in 0..lines {
            let y = 700.0 - leading * i as f32;
            let mut s = at(text, start, y, end - start);
            s.char_widths = Vec::new();
            s.font_size = size;
            s.bbox.height = size;
            spans.push(s);
        }
    }
    // A subheading running from the first column into the second — under
    // six tenths of the measure, so it counts as column content and its
    // run closes the first gutter to the coverage sweep.
    let mut heading = at("A subheading over two columns", 40.0, 712.0, 560.0);
    heading.char_widths = Vec::new();
    spans.push(heading);
    assert_eq!(
        PdfDocument::prose_two_column_gutter(&spans),
        None,
        "a three-column page was cut at its one visible gutter; the two columns the \
             subheading spans are then read across each other"
    );
}

/// Three columns whose two gutters differ in width are still three
/// columns. A page carrying an abstract in three languages side
/// by side had gutters of 19 pt and 33 pt; the second-gutter test asked
/// the narrower one to be at least six tenths of the wider (19.8 pt) and
/// so saw one gutter, cut the page at it, and read the first two
/// abstracts across each other, each line of the first running into the
/// matching line of the second. An earlier release read the three columns
/// down. The width
/// ratio was never the point of that test; the separation is.
#[test]
fn test_three_columns_with_unequal_gutters_are_declined() {
    let mut spans = Vec::new();
    // Column measures: 60..200, 219..360, 393..540 — gutters of 19 and
    // 33 pt. Forty lines a column, each one run the column's width.
    for (start, end) in [(60.0, 200.0), (219.0, 360.0), (393.0, 540.0)] {
        for i in 0..40 {
            let y = 700.0 - 12.0 * i as f32;
            let mut s = at("word word word word word word", start, y, end - start);
            s.char_widths = Vec::new();
            spans.push(s);
        }
    }
    assert_eq!(
        PdfDocument::classifier_column_gutter(&spans),
        None,
        "a three-column page was cut at its wider gutter; the two columns on the other \
             side are then read across each other"
    );
}

/// Three columns of cards under six header lines: two run across both
/// gutters, four across the second only — more than the sweep tolerates,
/// so the second gutter is closed to it. Over the cards' rows the second
/// gutter is clean; the header lines stand above the columns. The page is
/// cut at its first gutter and its second is found, at which the half
/// beyond is read column by column, not its two columns across each
/// other.
#[test]
fn test_header_lines_over_three_columns_do_not_hide_the_second_gutter() {
    let mut spans = Vec::new();
    for i in 0..6 {
        let y = 760.0 - 12.0 * i as f32;
        let (x0, w) = if i < 2 {
            (200.0, 230.0)
        } else {
            (250.0, 260.0)
        };
        spans.push(at("word word word word word word word", x0, y, w));
    }
    for i in 0..30 {
        let y = 680.0 - 12.0 * i as f32;
        for (x0, w) in [(72.0, 144.0), (238.0, 131.0), (391.0, 140.0)] {
            spans.push(at("word word word word word", x0, y, w - ((i % 3) as f32) * 6.0));
        }
    }
    let gutters = PdfDocument::classifier_column_gutters(&spans);
    assert!(
        gutters.is_some_and(|(first, second)| (216.0..238.0).contains(&first)
            && second.is_some_and(|s| (369.0..391.0).contains(&s))),
        "the header lines hid the second gutter: {gutters:?}"
    );
}

/// The same cards under header lines that cross the second gutter only,
/// none over both: nothing says the header runs over all the columns, so
/// the hidden-gutter sweep takes no second gutter.
#[test]
fn test_header_lines_over_the_second_gutter_only_find_no_second_gutter() {
    let mut spans = Vec::new();
    for i in 0..6 {
        let y = 760.0 - 12.0 * i as f32;
        spans.push(at("word word word word word word word", 250.0, y, 260.0));
    }
    for i in 0..30 {
        let y = 680.0 - 12.0 * i as f32;
        for (x0, w) in [(72.0, 144.0), (238.0, 131.0), (391.0, 140.0)] {
            spans.push(at("word word word word word", x0, y, w - ((i % 3) as f32) * 6.0));
        }
    }
    let gutters = PdfDocument::classifier_column_gutters(&spans);
    assert!(
        gutters.is_some_and(|(first, second)| (216.0..238.0).contains(&first) && second.is_none()),
        "no header line runs over both gutters, yet a second gutter was taken: {gutters:?}"
    );
}

/// Runs from a measured page's rows: x y w h size text.
fn measured_runs(rows: &str) -> Vec<TextSpan> {
    rows.lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| {
            let f: Vec<&str> = l.splitn(6, '\t').collect();
            let num = |i: usize| f.get(i).and_then(|v| v.parse::<f32>().ok());
            let (x, y, w, h, size) = (num(0)?, num(1)?, num(2)?, num(3)?, num(4)?);
            let text = f.get(5)?;
            if text.is_empty() || w <= 0.0 {
                return None;
            }
            let mut s = at(text, x, y, w);
            s.bbox.height = h;
            s.font_size = size;
            Some(s)
        })
        .collect()
}

/// A run with no finite position is a row of its own: the column
/// emit's row loops move on past it and the page is read.
#[test]
fn test_a_run_with_no_finite_position_does_not_stall_the_column_emit() {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut spans = Vec::new();
        for i in 0..12 {
            let y = 700.0 - 12.0 * i as f32;
            spans.push(at("word word word word word", 60.0, y, 200.0));
            spans.push(at("word word word word word", 320.0, y, 200.0));
        }
        spans[5].bbox.y = f32::NAN;
        PdfDocument::reorder_column_major_with_bands(&mut spans, 290.0);
        let _ = tx.send(spans.len());
    });
    assert_eq!(
        rx.recv_timeout(std::time::Duration::from_secs(20)),
        Ok(24),
        "the column emit stalled on a run with no finite position"
    );
}

/// Two columns of contents entries without leaders, set on shared
/// baselines, each entry a title and a page number flush right: the
/// gaps from titles to numbers are wider than the gutter on both sides,
/// but the two sides repeat one layout, so the rows are no table's and
/// each column is read top to bottom.
#[test]
fn test_two_columns_of_titles_and_numbers_on_shared_baselines_are_no_table() {
    let mut spans = Vec::new();
    for i in 0..12 {
        let y = 700.0 - 14.0 * i as f32;
        let w = 70.0 + (i % 4) as f32 * 20.0;
        spans.push(at(&format!("left title {i}"), 72.0, y, w));
        spans.push(at(&format!("{}", 3 + 2 * i), 279.0, y, 11.0));
        spans.push(at(&format!("right title {i}"), 322.0, y, w));
        spans.push(at(&format!("{}", 63 + 2 * i), 529.0, y, 11.0));
    }
    PdfDocument::reorder_column_major_with_bands(&mut spans, 306.0);
    let order: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
    let pos = |t: &str| order.iter().position(|&o| o == t).unwrap();
    assert!(
        pos("25") < pos("right title 0"),
        "the two columns' entries were read across: {order:?}"
    );
}

/// A grid of narrow items alone, the same count on both sides of the
/// gutter (a calendar's days): its sides are alike but hold no line of
/// words, so its rows are a table's and are read across.
#[test]
fn test_a_grid_of_narrow_items_alike_on_both_sides_is_read_by_rows() {
    let mut spans = Vec::new();
    for i in 0..6 {
        let y = 700.0 - 14.0 * i as f32;
        for (k, x) in [72.0, 150.0, 228.0, 300.0, 378.0, 456.0]
            .into_iter()
            .enumerate()
        {
            spans.push(at(&format!("r{i}c{k}"), x, y, 12.0));
        }
    }
    PdfDocument::reorder_column_major_with_bands(&mut spans, 270.0);
    let order: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
    let pos = |t: &str| order.iter().position(|&o| o == t).unwrap();
    assert_eq!(pos("r0c3"), pos("r0c2") + 1, "the grid's row was cut: {order:?}");
    assert_eq!(pos("r1c0"), pos("r0c5") + 1, "the grid's row was cut: {order:?}");
}

/// Two columns of a glossary, each entry a long term and its
/// definition on one line, and two columns of contents whose leaders
/// stand as pieces of their own between title and number: both are
/// entries alike on both sides, so each page is read column by column.
#[test]
fn test_glossary_and_leadered_contents_columns_are_read_by_column() {
    for leaders in [false, true] {
        let mut spans = Vec::new();
        for i in 0..12 {
            let y = 700.0 - 14.0 * i as f32;
            for (x0, side) in [(72.0, "left"), (322.0, "right")] {
                if leaders {
                    spans.push(at(&format!("{side} title {i}"), x0, y, 80.0));
                    let k = if side == "left" { i } else { i + 1 };
                    let lw = 20.0 + (k % 3) as f32 * 25.0;
                    spans.push(at(". . . . .", x0 + 180.0 - lw, y, lw));
                    spans.push(at(&format!("{}", 3 + i), x0 + 207.0, y, 11.0));
                } else {
                    spans.push(at(&format!("{side} term {i}"), x0, y, 60.0));
                    spans.push(at("a definition of the term", x0 + 100.0, y, 118.0));
                }
            }
        }
        PdfDocument::reorder_column_major_with_bands(&mut spans, 306.0);
        let order: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
        let pos = |t: &str| order.iter().position(|&o| o == t).unwrap();
        let (last_left, first_right) = if leaders {
            ("left title 11", "right title 0")
        } else {
            ("left term 11", "right term 0")
        };
        assert!(
            pos(last_left) < pos(first_right),
            "the two columns' entries (leaders: {leaders}) were read across: {order:?}"
        );
    }
}

/// Two-up entry pages whose pieces do not start at one offset from
/// their side's first piece: right-to-left contents (the number first,
/// the title right-aligned to the column's edge), a run-in glossary (a
/// term of its own width, its definition a fixed gap after it) and
/// contents with indented sub-entries. Each piece stands where its
/// fellow does, moved by the column pitch, by its end or its gap from
/// the piece before, so each page is read by column.
#[test]
fn test_entry_pages_aligned_by_end_gap_or_indent_are_read_by_column() {
    for layout in 0..3 {
        let mut spans = Vec::new();
        for i in 0..12 {
            let y = 700.0 - 14.0 * i as f32;
            for (x0, side) in [(72.0_f32, "left"), (322.0, "right")] {
                let w = 60.0 + ((i + usize::from(side == "right")) % 4) as f32 * 15.0;
                match layout {
                    0 => {
                        spans.push(at(&format!("{side} {i}"), x0, y, 6.0));
                        spans.push(at(&format!("{side} title {i}"), x0 + 218.0 - w, y, w));
                    },
                    1 => {
                        let tw = 12.0 + ((i + usize::from(side == "right")) % 3) as f32 * 8.0;
                        spans.push(at(&format!("{side} term {i}"), x0, y, tw));
                        spans.push(at(&format!("{side} meaning {i}"), x0 + tw + 34.0, y, 160.0));
                    },
                    _ => {
                        let indent = if (i + usize::from(side == "right")) % 3 == 0 {
                            0.0
                        } else {
                            18.0
                        };
                        spans.push(at(&format!("{side} title {i}"), x0 + indent, y, w));
                        spans.push(at(&format!("{}", 3 + i), x0 + 207.0, y, 11.0));
                    },
                }
            }
        }
        PdfDocument::reorder_column_major_with_bands(&mut spans, 306.0);
        let order: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
        let last_left = order.iter().rposition(|o| o.starts_with("left")).unwrap();
        let first_right = order.iter().position(|o| o.starts_with("right")).unwrap();
        assert!(
            last_left < first_right,
            "layout {layout}: the two columns' entries were read across: {order:?}"
        );
    }
}

/// An unruled table of four columns of words, every cell a line of
/// words, two columns a side of the gutter at unequal widths: its sides
/// do not repeat one layout, so its rows are a table's and are read
/// across.
#[test]
fn test_a_table_of_word_cells_at_unequal_widths_is_read_by_rows() {
    let mut spans = Vec::new();
    for i in 0..8 {
        let y = 700.0 - 14.0 * i as f32;
        spans.push(at(&format!("first cell {i}"), 72.0, y, 50.0));
        spans.push(at(&format!("second cell {i}"), 150.0, y, 80.0));
        spans.push(at(&format!("third cell {i}"), 262.0, y, 60.0));
        spans.push(at(&format!("fourth cell {i}"), 380.0, y, 120.0));
    }
    PdfDocument::reorder_column_major_with_bands(&mut spans, 246.0);
    let order: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
    let k = order.iter().position(|&o| o == "first cell 2").unwrap();
    assert_eq!(
        &order[k..k + 4],
        [
            "first cell 2",
            "second cell 2",
            "third cell 2",
            "fourth cell 2"
        ],
        "{order:?}"
    );
}

/// A table whose header row and a subtotal row are laid out as two alike
/// sides, a line of words and a narrow item each, among rows of
/// figures: its run of cell rows is mostly figures, so it stands and
/// every row is read across.
#[test]
fn test_a_tables_rows_of_alike_sides_among_rows_of_figures_are_read_by_rows() {
    let mut spans = Vec::new();
    for i in 0..6 {
        let y = 700.0 - 14.0 * i as f32;
        if i == 0 || i == 3 {
            spans.push(at(&format!("Heading words {i}"), 72.0, y, 60.0));
            spans.push(at("(kg)", 200.0, y, 18.0));
            spans.push(at(&format!("Other heading {i}"), 250.0, y, 60.0));
            spans.push(at("(kg)", 380.0, y, 18.0));
        } else {
            spans.push(at(&format!("m{i}"), 72.0, y, 30.0));
            spans.push(at("1.5", 140.0, y, 14.0));
            spans.push(at("2.5", 200.0, y, 14.0));
            spans.push(at("3.5", 250.0, y, 14.0));
            spans.push(at("4.5", 315.0, y, 14.0));
            spans.push(at("5.5", 380.0, y, 14.0));
        }
    }
    PdfDocument::reorder_column_major_with_bands(&mut spans, 232.0);
    let order: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
    for m in ["m1", "m4"] {
        let k = order.iter().position(|&o| o == m).unwrap();
        assert_eq!(&order[k..k + 6], [m, "1.5", "2.5", "3.5", "4.5", "5.5"], "{order:?}");
    }
}

/// Three columns of lines cut at the first gutter: the half beyond it is
/// read again at the second, its header line first, then each of its
/// columns top to bottom.
#[test]
fn test_the_half_beyond_the_first_gutter_reads_by_its_own_columns() {
    let mut spans = vec![at("head", 250.0, 760.0, 260.0)];
    for i in 0..4 {
        let y = 700.0 - 12.0 * i as f32;
        spans.push(at(&format!("a{i}"), 72.0, y, 140.0));
        spans.push(at(&format!("b{i}"), 238.0, y, 125.0));
        spans.push(at(&format!("c{i}"), 391.0, y, 135.0));
    }
    PdfDocument::reorder_column_major_with_bands(&mut spans, 227.0);
    PdfDocument::reorder_beyond_a_second_gutter(&mut spans, 227.0, 380.0, &[]);
    let order: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
    let pos = |t: &str| order.iter().position(|&o| o == t).unwrap();
    assert!(pos("b3") < pos("c0"), "{order:?}");
    assert!(pos("a3") < pos("b0"), "{order:?}");
    assert!(pos("head") < pos("b0"), "{order:?}");
}

/// A table beyond the first gutter that the second gutter crosses: the
/// second cut keeps the page's tables as the first does, and each of the
/// table's rows is read across, its label then its figures.
#[test]
fn test_a_table_beyond_the_first_gutter_is_read_by_its_rows_at_the_second() {
    let mut spans = Vec::new();
    for i in 0..6 {
        let y = 700.0 - 12.0 * i as f32;
        spans.push(at(&format!("a{i}"), 72.0, y, 140.0));
        spans.push(at(&format!("l{i}"), 238.0, y, 60.0));
        spans.push(at(&format!("f{i}"), 400.0, y, 20.0));
    }
    let tables = [[236.0, 630.0, 422.0, 712.0]];
    PdfDocument::reorder_column_major_with_bands_keeping(&mut spans, 227.0, &tables);
    PdfDocument::reorder_beyond_a_second_gutter(&mut spans, 227.0, 380.0, &tables);
    let order: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
    let pos = |t: &str| order.iter().position(|&o| o == t).unwrap();
    assert_eq!(pos("f0"), pos("l0") + 1, "the table's row was cut: {order:?}");
    assert_eq!(pos("l1"), pos("f0") + 1, "the table's row was cut: {order:?}");
}

/// A contents page set in two columns: in the left one, each title is
/// followed by a narrow label and a page number standing in strips of
/// their own, a corridor from the right column. That corridor is a column
/// away from the gutter, but the strip between them is no column of text
/// of the right column's measure: the page is two columns, cut at its
/// gutter, not declined as three.
#[test]
fn test_a_contents_columns_label_and_folio_strip_is_no_third_column() {
    let mut spans = Vec::new();
    for i in 0..40 {
        let y = 700.0 - 12.0 * i as f32;
        let title_w = 120.0 + (i % 5) as f32 * 9.0;
        spans.push(at("word word word word", 50.0, y, title_w));
        spans.push(at("AB", 241.0, y, 20.0));
        spans.push(at("12/34", 265.0, y, 20.0));
        spans.push(at("word word word word word word", 302.0, y, 198.0));
    }
    let gutter = PdfDocument::classifier_column_gutter(&spans);
    assert!(
        gutter.is_some_and(|g| (210.0..241.0).contains(&g)),
        "the label and folio strip made the page three columns: {gutter:?}"
    );
}

/// The same contents page as set: the labels and page numbers sit on the
/// baselines of the left column's titles, a point and a half under them,
/// and the right column's lines stand three points lower again. The strip
/// ends the left column's lines, so the gutter is the corridor past it,
/// between the page numbers and the right column, not the wider space
/// between the titles and their labels.
#[test]
fn test_a_label_and_folio_strip_on_its_titles_lines_stays_in_their_column() {
    let mut spans = Vec::new();
    for i in 0..40 {
        let y = 700.0 - 12.0 * i as f32;
        // Titles end a word space or two short of their labels' corridor,
        // as leader dots carry them on: no label-and-value gap.
        let title_w = 140.0 + (i % 5) as f32 * 4.0;
        spans.push(at("word word word word word word", 50.0, y, title_w));
        spans.push(at("AB", 241.0, y - 1.4, 20.0));
        spans.push(at("12/34", 265.0, y - 1.4, 22.0));
        spans.push(at("word word word word word word", 302.0, y - 4.8, 198.0));
    }
    let gutter = PdfDocument::classifier_column_gutter(&spans);
    assert!(
        gutter.is_some_and(|g| (287.0..302.0).contains(&g)),
        "the strip was cut from the titles whose lines it ends: {gutter:?}"
    );
}

/// A strip whose figures sit on the rows of a table beside it — the
/// table's other groups of figures in columns of their own — is a group
/// of that table's cells. Labels on the very baselines of a contents
/// column's titles, one run of text a line and its leader dots beside
/// them, are not.
#[test]
fn test_a_strip_on_the_rows_of_a_table_beside_it_is_the_tables() {
    let mut spans: Vec<TextSpan> = Vec::new();
    let (mut table, mut figures, mut contents, mut labels) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let push = |spans: &mut Vec<TextSpan>, s: TextSpan, side: &mut Vec<usize>| {
        side.push(spans.len());
        spans.push(s);
    };
    for i in 0..12 {
        let y = 700.0 - 17.0 * i as f32;
        push(&mut spans, at("Label of a row", 27.0, y, 80.0), &mut table);
        push(&mut spans, at("24", 186.0, y, 9.6), &mut table);
        push(&mut spans, at("3%", 213.6, y, 11.8), &mut table);
        push(&mut spans, at("38", 312.0, y, 9.6), &mut figures);
        push(&mut spans, at("5%", 339.4, y, 11.8), &mut figures);
        let (y, title_w) = (y - 500.0, 120.0 + (i % 4) as f32 * 15.0);
        push(&mut spans, at("word word word word word word", 27.0, y, title_w), &mut contents);
        // The titles' leader dots, one run a dot at fixed places.
        for x in [200.0, 211.0, 222.0, 233.0, 244.0] {
            if x > 27.0 + title_w + 4.0 {
                push(&mut spans, at(".", x, y, 4.0), &mut contents);
            }
        }
        push(&mut spans, at("AB 12", 312.0, y, 22.0), &mut labels);
    }
    let ext: Vec<Option<(f32, f32)>> = spans
        .iter()
        .map(|s| Some((s.bbox.x, s.bbox.x + s.bbox.width)))
        .collect();
    let with = |near: &[usize], strip: &[usize]| -> Vec<usize> {
        near.iter().chain(strip).copied().collect()
    };
    let cols = with(&table, &figures);
    assert!(
        PdfDocument::strip_rows_are_a_tables(&spans, &ext, &cols, &figures, 300.0, 363.0, 8.0),
        "figures on the table's rows were not read as the table's"
    );
    let cols = with(&contents, &labels);
    assert!(
        !PdfDocument::strip_rows_are_a_tables(&spans, &ext, &cols, &labels, 300.0, 363.0, 8.0),
        "labels on the baselines of a contents column's titles were read as a table's"
    );
}

/// Figures raised by a text rise sit on their rows' default baselines:
/// read from the rise-free baseline, as the column emit keys its rows,
/// they are the table's cells still.
#[test]
fn test_a_strip_raised_by_a_text_rise_still_sits_on_its_rows() {
    let mut spans = Vec::new();
    for i in 0..12 {
        let y = 700.0 - 17.0 * i as f32;
        spans.push(at("Label of a row", 27.0, y, 80.0));
        spans.push(at("24", 186.0, y, 9.6));
        spans.push(at("3%", 213.6, y, 11.8));
        let mut f = at("38", 312.0, y + 2.0, 9.6);
        f.text_rise = 0.2;
        spans.push(f);
    }
    let ext: Vec<Option<(f32, f32)>> = spans
        .iter()
        .map(|s| Some((s.bbox.x, s.bbox.x + s.bbox.width)))
        .collect();
    let all: Vec<usize> = (0..spans.len()).collect();
    let strip: Vec<usize> = (0..spans.len()).filter(|i| i % 4 == 3).collect();
    assert!(
        PdfDocument::strip_rows_are_a_tables(&spans, &ext, &all, &strip, 300.0, 363.0, 8.0),
        "figures raised by a text rise were read off their rows"
    );
}

/// Strip runs on the baselines of justified prose set a word a run, and
/// of a script set a glyph a run: their runs stand a word space apart at
/// most, so they hold no column of cells, and the strip is not a table's.
#[test]
fn test_a_strip_beside_words_or_glyphs_set_a_run_each_is_no_tables() {
    for (unit, step, gap) in [("word", 24.0_f32, 2.5_f32), ("\u{6587}", 8.0, 0.0)] {
        let mut spans = Vec::new();
        for i in 0..12 {
            let y = 700.0 - 12.0 * i as f32;
            let mut x = 27.0;
            while x + step <= 250.0 {
                spans.push(at(unit, x, y, step));
                x += step + gap;
            }
            spans.push(at("AB 12", 312.0, y, 24.0));
        }
        let ext: Vec<Option<(f32, f32)>> = spans
            .iter()
            .map(|s| Some((s.bbox.x, s.bbox.x + s.bbox.width)))
            .collect();
        let all: Vec<usize> = (0..spans.len()).collect();
        let strip: Vec<usize> = all
            .iter()
            .copied()
            .filter(|&i| spans[i].bbox.x > 300.0)
            .collect();
        assert!(
            !PdfDocument::strip_rows_are_a_tables(&spans, &ext, &all, &strip, 300.0, 363.0, 8.0),
            "runs set a {unit} each were taken for a table's cells"
        );
    }
}

/// A table's labels and one figure column, right-aligned, its figures of
/// different widths: their left edges are ragged and their right edge is
/// the side's last, yet they are a column of cells, and the strip of the
/// other year's figures on their rows is the table's.
#[test]
fn test_a_strip_beside_one_right_aligned_figure_column_is_the_tables() {
    let mut spans = Vec::new();
    for i in 0..12 {
        let y = 700.0 - 17.0 * i as f32;
        let w = [24.0, 10.0, 17.0][i % 3];
        spans.push(at("Label of a row", 27.0, y, 80.0));
        spans.push(at("1,234", 225.0 - w, y, w));
        spans.push(at("56", 312.0, y, 9.6));
    }
    let ext: Vec<Option<(f32, f32)>> = spans
        .iter()
        .map(|s| Some((s.bbox.x, s.bbox.x + s.bbox.width)))
        .collect();
    let all: Vec<usize> = (0..spans.len()).collect();
    let strip: Vec<usize> = (0..spans.len()).filter(|i| i % 3 == 2).collect();
    assert!(
        PdfDocument::strip_rows_are_a_tables(&spans, &ext, &all, &strip, 300.0, 363.0, 8.0),
        "a right-aligned figure column was not taken for a table's cells"
    );
}

/// A note number drawn inside a row's text run, then a narrow run a word
/// space past the text's end: the gap before the narrow run is measured
/// from the furthest ink before it, the text's end, so it is no cell.
#[test]
fn test_a_run_a_word_space_past_a_line_with_a_marker_inside_it_is_no_cell() {
    let mut spans = Vec::new();
    for i in 0..12 {
        let y = 700.0 - 17.0 * i as f32;
        spans.push(at("Label of a row and its text", 27.0, y, 160.0));
        spans.push(at("1", 40.0, y, 4.0));
        spans.push(at("x", 190.0, y, 8.0));
        spans.push(at("AB 12", 312.0, y, 24.0));
    }
    let ext: Vec<Option<(f32, f32)>> = spans
        .iter()
        .map(|s| Some((s.bbox.x, s.bbox.x + s.bbox.width)))
        .collect();
    let all: Vec<usize> = (0..spans.len()).collect();
    let strip: Vec<usize> = (0..spans.len()).filter(|i| i % 4 == 3).collect();
    assert!(
        !PdfDocument::strip_rows_are_a_tables(&spans, &ext, &all, &strip, 300.0, 363.0, 8.0),
        "a gap was measured from a marker inside the line, not the line's end"
    );
}

/// The strip-beside-a-table test reads each run a bounded number of
/// times: a table eight times as long costs eight times the work.
#[test]
fn test_the_strip_beside_a_table_test_grows_with_the_runs() {
    let work = |n: usize| -> usize {
        let mut spans = Vec::new();
        for i in 0..n {
            let y = 9000.0 - 17.0 * i as f32;
            spans.push(at("Label of a row", 27.0, y, 80.0));
            spans.push(at("24", 186.0, y, 9.6));
            spans.push(at("38", 312.0, y, 9.6));
        }
        let ext: Vec<Option<(f32, f32)>> = spans
            .iter()
            .map(|s| Some((s.bbox.x, s.bbox.x + s.bbox.width)))
            .collect();
        let all: Vec<usize> = (0..spans.len()).collect();
        let strip: Vec<usize> = (0..spans.len()).filter(|i| i % 3 == 2).collect();
        crate::work::reset();
        assert!(PdfDocument::strip_rows_are_a_tables(
            &spans, &ext, &all, &strip, 300.0, 363.0, 8.0
        ));
        crate::work::count(crate::work::Work::StripRowRuns)
    };
    let (small, large) = (work(50), work(400));
    assert!(small > 0, "no work counted");
    assert!(
        large <= 9 * small,
        "work grew faster than the runs: {small} -> {large} for 8x the rows"
    );
}

/// After the gutter moves past a label strip to the narrower corridor
/// beyond it, a gap inside the far column — narrower than the widest
/// corridor's four tenths but wider than the moved corridor's — is still
/// no further gutter: the page's measure of a gutter stays the widest
/// corridor's.
#[test]
fn test_a_gap_inside_a_column_is_no_gutter_after_the_gutter_moves_past_a_strip() {
    let mut spans = Vec::new();
    for i in 0..40 {
        let y = 700.0 - 12.0 * i as f32;
        let title_w = 140.0 + (i % 5) as f32 * 4.0;
        spans.push(at("word word word word word word", 50.0, y, title_w));
        spans.push(at("AB", 241.0, y - 1.4, 20.0));
        spans.push(at("12/34", 265.0, y - 1.4, 22.0));
        spans.push(at("word word word word", 302.0, y - 4.8, 93.0));
        spans.push(at("word word word word", 405.0, y - 4.8, 95.0));
    }
    let gutter = PdfDocument::classifier_column_gutter(&spans);
    assert!(
        gutter.is_some_and(|g| (287.0..302.0).contains(&g)),
        "a gap inside the far column was taken for a further gutter: {gutter:?}"
    );
}

/// A label strip set on its titles' lines, the far column's lines 1.7
/// pt under them, in the same row band: the hole the moved gutter cuts
/// is judged by its own width, so the strip's runs a corridor short of
/// the far column on every row bridge nothing and the cut stands.
#[test]
fn test_a_strip_beside_a_far_column_a_point_or_two_lower_keeps_the_moved_cut() {
    let mut spans = Vec::new();
    for i in 0..40 {
        let y = 703.0 - 12.0 * i as f32;
        let title_w = 140.0 + (i % 5) as f32 * 4.0;
        spans.push(at("word word word word word word", 50.0, y, title_w));
        spans.push(at("AB", 241.0, y - 0.3, 20.0));
        spans.push(at("12/34", 265.0, y - 0.3, 22.0));
        spans.push(at("word word word word", 302.0, y - 2.0, 93.0));
        spans.push(at("word word word word", 405.0, y - 2.0, 95.0));
    }
    let gutter = PdfDocument::classifier_column_gutter(&spans);
    assert!(
        gutter.is_some_and(|g| (287.0..302.0).contains(&g)),
        "the moved cut was declined: {gutter:?}"
    );
}

/// A strip on the baselines of the column beyond the second corridor —
/// the numbers of a hanging list, each on its own entry's line — is that
/// column's: the gutter stays at the widest corridor, before the strip.
#[test]
fn test_a_strip_on_the_far_columns_lines_does_not_move_the_gutter() {
    let mut spans = Vec::new();
    for i in 0..40 {
        let y = 700.0 - 12.0 * i as f32;
        let title_w = 120.0 + (i % 5) as f32 * 9.0;
        spans.push(at("word word word word word word", 50.0, y, title_w));
        spans.push(at("AB", 241.0, y - 4.8, 20.0));
        spans.push(at("12/34", 265.0, y - 4.8, 22.0));
        spans.push(at("word word word word word word", 302.0, y - 4.8, 198.0));
    }
    let gutter = PdfDocument::classifier_column_gutter(&spans);
    assert!(
        gutter.is_some_and(|g| (210.0..241.0).contains(&g)),
        "a strip on the far column's lines moved the gutter: {gutter:?}"
    );
}

/// A two-column page whose left column holds a table under a few lines
/// of prose: the table's own gap between two of its columns is a
/// corridor too, a column away from the page's gutter. Its sides are a
/// table's cells, not columns of text of one measure, so the page is
/// still two columns, cut at its gutter.
#[test]
fn test_a_table_gap_inside_one_column_is_no_third_column() {
    let mut spans = Vec::new();
    for i in 0..33 {
        let y = 700.0 - 12.0 * i as f32;
        if i < 3 {
            spans.push(at("word word word word word word word", 74.0, y, 239.0));
        } else {
            spans.push(at("word word", 74.0, y, 76.0));
            spans.push(at("word word", 160.0, y, 84.0));
            spans.push(at("12", 262.0, y, 28.0));
            spans.push(at("3.4", 295.0, y, 18.0));
        }
        spans.push(at("word word word word word word", 345.0, y, 218.0));
    }
    let gutter = PdfDocument::classifier_column_gutter(&spans);
    assert!(
        gutter.is_some_and(|g| (313.0..345.0).contains(&g)),
        "a table's gap in one column made the page three columns: {gutter:?}"
    );
}

/// A run above both columns on one side — a document-type word at the
/// top right over a title at the left — and a footer line of a run on
/// each side are bands, though none of their runs crosses the gutter:
/// the word is read first and the footer last, not each with its side.
#[test]
fn test_runs_above_and_below_both_columns_are_bands() {
    let mut spans = vec![
        at("Brief", 400.0, 760.0, 40.0),
        at("Title", 60.0, 730.0, 40.0),
    ];
    for i in 0..8 {
        let y = 690.0 - 14.0 * i as f32;
        spans.push(at(&format!("L{i}"), 60.0, y, 150.0));
        spans.push(at(&format!("R{i}"), 320.0, y, 150.0));
    }
    spans.push(at("Date", 60.0, 60.0, 40.0));
    spans.push(at("Owner", 450.0, 60.0, 40.0));
    PdfDocument::reorder_column_major_with_bands(&mut spans, 290.0);
    let order: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(order.first(), Some(&"Brief"), "{order:?}");
    assert_eq!(&order[order.len() - 2..], &["Date", "Owner"], "{order:?}");
    let pos = |t: &str| order.iter().position(|o| *o == t).unwrap();
    assert!(pos("L7") < pos("R0"), "the columns are read one after the other: {order:?}");
    // A right column that only starts higher, its lines running on
    // without a gap, stays a column.
    let mut spans = Vec::new();
    for i in 0..8 {
        spans.push(at(&format!("R{i}"), 320.0, 704.0 - 14.0 * i as f32, 150.0));
        spans.push(at(&format!("L{i}"), 60.0, 690.0 - 14.0 * i as f32, 150.0));
    }
    PdfDocument::reorder_column_major_with_bands(&mut spans, 290.0);
    let order: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(order.first(), Some(&"L0"), "{order:?}");
}

/// The opening of a column above a gap in the other — more than three
/// lines — is no band; nor are two columns' last lines, a caption under
/// each at its column's left edge, a footer.
#[test]
fn test_a_column_opening_and_two_captions_are_not_bands() {
    let mut spans = Vec::new();
    // The left column opens with a figure (no text) and its text starts
    // lower; the right column opens with five lines, a section break
    // where the left column's text starts, then eight more lines.
    for i in 0..8 {
        spans.push(at(&format!("L{i}"), 60.0, 640.0 - 14.0 * i as f32, 150.0));
    }
    for i in 0..5 {
        spans.push(at(&format!("A{i}"), 320.0, 760.0 - 14.0 * i as f32, 150.0));
    }
    for i in 0..8 {
        spans.push(at(&format!("R{i}"), 320.0, 640.0 - 14.0 * i as f32, 150.0));
    }
    // A caption under each column, at its left edge, on one baseline.
    spans.push(at("CapL", 60.0, 480.0, 60.0));
    spans.push(at("CapR", 320.0, 480.0, 60.0));
    PdfDocument::reorder_column_major_with_bands(&mut spans, 290.0);
    let order: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
    let pos = |t: &str| order.iter().position(|o| *o == t).unwrap();
    assert!(
        pos("L7") < pos("A0"),
        "the left column first, the right one's opening with it: {order:?}"
    );
    assert!(pos("A4") < pos("R0"), "{order:?}");
    assert!(pos("CapL") < pos("R0"), "the left caption is read with its column: {order:?}");
}

/// A caption set one run per word under two side-by-side plots is a
/// band, though no single run crosses the gutter. The tick rows
/// of the two plots meet at the gutter 200 pt apart; the caption's words
/// meet there 3 pt apart. Read column-major, the caption's left words
/// came out with the left plot and its right words a paragraph later.
#[test]
fn test_a_caption_whose_words_meet_at_the_gutter_is_a_band() {
    let mut spans = Vec::new();
    for i in 0..6 {
        let y = 700.0 - 20.0 * i as f32;
        spans.push(at("0.8", 60.0, y, 15.0));
        spans.push(at("0.8", 320.0, y, 15.0));
    }
    for i in 0..5 {
        let dx = 40.0 * i as f32;
        spans.push(at("0.5", 80.0 + dx, 580.0, 15.0));
        spans.push(at("0.5", 340.0 + dx, 580.0, 15.0));
    }
    let caption = [
        "Figure",
        "29:",
        "[Test",
        "Case",
        "3]",
        "(Left)",
        "Reference",
        "Darcy",
        "Velocity",
        "Field.",
        "(Right)",
        "Perturbed",
        "Velocity",
    ];
    let mut x = 60.0;
    for w in caption {
        let width = w.chars().count() as f32 * 5.0;
        spans.push(at(w, x, 555.0, width));
        x += width + 3.0;
    }
    PdfDocument::reorder_column_major_with_bands(&mut spans, 280.0);
    let order: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
    let first = order
        .iter()
        .position(|t| *t == "Figure")
        .expect("the caption is there");
    assert_eq!(
        &order[first..first + caption.len()],
        &caption[..],
        "the caption was dealt to the columns instead of read as a band: {order:?}"
    );
}

/// A superscript in a column stays on its own line. A 7 pt superscript
/// sits 5 pt above the line it belongs to and 6.5 pt below the one
/// before; on the column reader's fixed 3 pt grid it was a row of its own
/// between the two and printed inside the hyphenated `cir-` / `cuit`. Its
/// top edge meets its line's top to 2 pt, which is what the snapped rows
/// read.
#[test]
fn test_a_superscript_in_a_column_stays_on_its_line() {
    let sized = |text: &str, x: f32, y: f32, w: f32, size: f32| {
        let mut s = at(text, x, y, w);
        s.bbox.height = size;
        s.font_size = size;
        s
    };
    let mut spans = Vec::new();
    for i in 0..8 {
        let y = 190.0 - 11.5 * i as f32;
        spans.push(sized("left", 54.0, y, 245.0, 10.0));
    }
    spans.push(sized("above", 317.0, 156.0, 245.0, 10.0));
    spans.push(sized("cir-", 317.0, 144.5, 245.0, 10.0));
    spans.push(sized("cuit", 317.0, 133.0, 210.0, 10.0));
    spans.push(sized("sup", 536.5, 138.0, 6.0, 7.0));
    spans.push(sized("eq", 545.0, 133.0, 10.0, 10.0));
    spans.push(sized("below", 317.0, 121.5, 245.0, 10.0));
    PdfDocument::reorder_column_major_with_bands(&mut spans, 308.0);
    let order: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
    let pos = |t: &str| order.iter().position(|o| *o == t).expect(t);
    assert!(
        pos("cir-") < pos("cuit") && pos("cuit") < pos("sup") && pos("sup") < pos("eq"),
        "the superscript left its line: {order:?}"
    );
}

/// Three ragged columns of 9 pt type at x = 42, 222 and 402, 168 pt
/// wide with 12 pt gutters — a tax-instructions page — have
/// two gutters and nothing else: not the word gaps inside the lines.
#[test]
fn test_page_corridors_finds_both_gutters_of_three_columns() {
    let mut spans = Vec::new();
    for (col, x0) in [42.0, 222.0, 402.0].into_iter().enumerate() {
        for row in 0..40 {
            // Ragged right: the lines end between 120 and 168 pt.
            let w = 120.0 + ((row * 7 + col * 3) % 49) as f32;
            spans.push(at("xxxxxxxx xxxxxx xxxxxxx xxxxx", x0, 740.0 - 11.0 * row as f32, w));
        }
    }
    let corridors = PdfDocument::page_corridors(&spans);
    assert_eq!(corridors.len(), 2, "two gutters: {corridors:?}");
    assert!(
        (corridors[0] - 216.0).abs() < 6.0 && (corridors[1] - 396.0).abs() < 6.0,
        "{corridors:?}"
    );
}

/// One column of sixty lines, each set as two runs of three words with a
/// word space between them that lines up from line to line, six of the
/// lines set in one run across it: the lined-up spaces are no gutter, and
/// six crossing lines are more than the page's words allow.
#[test]
fn test_a_word_space_in_line_with_the_next_is_no_gutter_in_one_column() {
    let mut spans = Vec::new();
    for row in 0..60 {
        let y = 740.0 - 11.0 * row as f32;
        if row % 10 == 4 {
            spans.push(at("xxxxxxxx xxxxxx xxxxxxx xxxxx xxxx xxxxxx", 54.0, y, 170.0));
        } else {
            spans.push(at("xxxxxxxx xxxxxx xxxxxxx", 54.0, y, 144.0));
            spans.push(at("xxxxx xxxx xxxxxx", 206.0, y, 148.0));
        }
    }
    let corridors = PdfDocument::page_corridors(&spans);
    assert!(corridors.is_empty(), "one column has no gutter: {corridors:?}");
}

/// Two columns of forty short entries (two words a line, an index), with
/// three lines set across both for section heads: the gutter holds, a
/// sparse page of few words is not read line by line across it.
#[test]
fn test_a_sparse_two_column_page_keeps_its_gutter_past_a_few_section_heads() {
    let mut spans = Vec::new();
    for row in 0..40 {
        let y = 740.0 - 14.0 * row as f32;
        if row % 13 == 6 {
            spans.push(at("xxxxxxxx xxxxxx xxxxxxx xxxxx xxxx xxxxxx", 54.0, y, 406.0));
        } else {
            spans.push(at("xxxxxxxx xxxxxx xxxxxxx", 54.0, y, 180.0));
            spans.push(at("xxxxxxx xxxxx xxxxxx", 270.0, y, 180.0));
        }
    }
    let corridors = PdfDocument::page_corridors(&spans);
    assert!(!corridors.is_empty(), "the gutter between the index columns holds");
}

/// Three columns of forty lines, one run per line, four of whose middle
/// lines reach into the second gutter. The prose detector's second-
/// corridor sweep tolerated one per cent of the runs — two — so the
/// second gutter was hidden and the page was cut at the first, its two
/// right columns read across each other; a tenth of the rows.
#[test]
fn test_prose_detector_sees_the_second_gutter_through_a_few_straddlers() {
    let mut spans = Vec::new();
    for row in 0..40 {
        let y = 740.0 - 11.0 * row as f32;
        let reach = if row % 10 == 3 { 176.0 } else { 160.0 };
        spans.push(at("xxxxxxxx xxxxxx xxxxxxx xxxxx", 42.0, y, 160.0));
        spans.push(at("xxxxxxxx xxxxxx xxxxxxx xxxxx", 222.0, y, reach));
        // The third column is short — eleven runs, under the fifteen per
        // cent bar of the column-start clustering — as on the spread that
        // showed, so that gate does not decline the page for us.
        if row < 11 {
            spans.push(at("xxxxxxxx xxxxxx xxxxxxx xxxxx", 402.0, y, 160.0));
        }
    }
    assert_eq!(
        PdfDocument::prose_two_column_gutter(&spans),
        None,
        "three columns are not two, whatever crosses the second gutter"
    );
}

/// Two columns of forty lines, one run per line, four of whose left lines
/// reach a few points into the gutter. The corridor sweep tolerated one
/// per cent of the column runs — one — and the four straddlers hid the
/// gutter; a tenth of the rows.
#[test]
fn test_page_corridors_tolerates_straddlers_by_the_rows_not_the_runs() {
    let mut spans = Vec::new();
    for row in 0..40 {
        let y = 740.0 - 11.0 * row as f32;
        let reach = if row % 10 == 3 { 176.0 } else { 160.0 };
        spans.push(at("xxxxxxxx xxxxxx xxxxxxx xxxxx", 42.0, y, reach));
        spans.push(at("xxxxxxxx xxxxxx xxxxxxx xxxxx", 222.0, y, 160.0));
    }
    let corridors = PdfDocument::page_corridors(&spans);
    assert_eq!(corridors.len(), 1, "one gutter: {corridors:?}");
    assert!((corridors[0] - 212.0).abs() < 8.0, "{corridors:?}");
}

/// A reference list's numbers end six points short of their bodies —
/// a hanging indent, under an em — and that is not a gutter, whatever
/// the sweep's trims add to the measured corridor. Three such
/// columns of references (a Royal Society page) read down the columns
/// because their labels stay linked to their bodies.
#[test]
fn test_page_corridors_does_not_take_a_hanging_indent_for_a_gutter() {
    let mut spans = Vec::new();
    for x0 in [43.0, 217.0, 392.0] {
        for row in 0..40 {
            let y = 740.0 - 11.0 * row as f32;
            if row % 4 == 0 {
                // The label, its body starting 6 pt after it.
                spans.push(at("19.", x0, y, 9.0));
            }
            spans.push(at("xxxxxxxx xxxxxx xxxxxxx xxxxx", x0 + 15.0, y, 140.0));
        }
    }
    let corridors = PdfDocument::page_corridors(&spans);
    assert_eq!(corridors.len(), 2, "the two gutters and no label corridor: {corridors:?}");
    assert!(corridors.iter().all(|&c| c > 190.0), "{corridors:?}");
}

/// A small table of symbols and values beside nothing — six rows alone
/// in the lower half of a single-column page — leaves an empty corridor
/// between its columns, but six rows are not a column of the page.
#[test]
fn test_page_corridors_needs_columns_on_both_sides() {
    let mut spans = Vec::new();
    for row in 0..30 {
        // Full lines, and every fifth line a paragraph's short last line
        // — the only prose the sweep's band exclusion lets through.
        let (text, w) = if row % 5 == 4 {
            ("xxxxxxxx xxxxxx xxxxxxx", 110.0)
        } else {
            ("xxxxxxxx xxxxxx xxxxxxx xxxxx xxxxxxxx xxxxxx xxxxxxx", 200.0)
        };
        spans.push(at(text, 61.0, 740.0 - 12.0 * row as f32, w));
    }
    for row in 0..6 {
        let y = 360.0 - 12.0 * row as f32;
        spans.push(at("xx (xxx)", 200.0, y, 40.0));
        spans.push(at("1.25", 300.0, y, 20.0));
    }
    let corridors = PdfDocument::page_corridors(&spans);
    assert!(corridors.is_empty(), "a six-row table is not two columns: {corridors:?}");
}

/// Two columns of forty lines whose left column arrives as one run per
/// line and whose right column arrives as one run per word — the state
/// an IEEE letter set one run per word reaches `extract_text` in, its
/// left column stitched by the gutter coalescer and its mathematics-laden
/// right column not — are two columns to the classifier: its balance gate
/// weighs runs, rows and ink and lets two of the three decide.
#[test]
fn test_classifier_balances_the_sides_by_more_than_runs() {
    let mut spans = Vec::new();
    for row in 0..40 {
        let y = 740.0 - 12.0 * row as f32;
        spans.push(at(
            "xxxxxxxx xxxxxx xxxxxxx xxxxx xxxxxxxx xxxxxx xxxxxxx xxxx",
            49.0,
            y,
            250.0,
        ));
        // Each row starts the word list one word further on, so no two
        // rows put a word gap at the same x.
        let words = [
            "xxxxxxx", "xxxxx", "xxxxxxxx", "xxx", "xxxxxx", "xxxxxxx", "xxxxx", "xxxxxxxx",
            "xxxx", "xxxxxxx", "xxxxx", "xxxxx",
        ];
        let mut x = 312.0;
        for word in words
            .iter()
            .cycle()
            .skip(row % words.len())
            .take(words.len())
        {
            let w = word.len() as f32 * 5.0;
            spans.push(at(word, x, y, w));
            x += w + 3.0;
        }
    }
    let gutter = PdfDocument::classifier_column_gutter(&spans)
        .expect("two columns of forty lines each, whatever their runs");
    assert!((gutter - 306.0).abs() < 8.0, "gutter at {gutter}");
}

/// A single column of mathematics with a numbered display every other
/// line has right-hand content on a third of its rows — a quarter inch of
/// it on each — and is one column. A guard: a balance gate weighing rows
/// alone accepted such a column, and this fixture is declined by the
/// classifier's other gates as well.
#[test]
fn test_classifier_declines_a_column_with_equation_numbers_at_the_margin() {
    let mut spans = Vec::new();
    for row in 0..30 {
        let y = 740.0 - 12.0 * row as f32;
        if row % 2 == 1 {
            // A display equation, its number at the margin.
            spans.push(at("xxxx = xxxxx + xxxxxx", 180.0, y, 120.0));
            spans.push(at("(10)", 500.0, y, 20.0));
        } else {
            spans.push(at(
                "xxxxxxxx xxxxxx xxxxxxx xxxxx xxxxxxxx xxxxxx xxxxxxx xxxxxxxxx xxxx xxxxxx",
                61.0,
                y,
                360.0,
            ));
        }
    }
    assert_eq!(
        PdfDocument::classifier_column_gutter(&spans),
        None,
        "equation numbers at the margin are not a column"
    );
}

/// Three columns under a title that spans the first two: the title's
/// vertical links chain the two columns into one block, which no same-row
/// veto can see, and the topological order must decline the page rather
/// than read the block across. The IRS instructions page's first
/// page has this shape.
#[test]
fn test_a_block_fused_across_any_gutter_declines_the_page() {
    let mut spans = Vec::new();
    spans.push(at("Instructions for Form 1116", 42.0, 752.0, 300.0));
    for (col, x0) in [42.0, 222.0, 402.0].into_iter().enumerate() {
        for row in 0..30 {
            let w = 130.0 + ((row * 7 + col * 3) % 39) as f32;
            spans.push(at("xxxxxxxx xxxxxx xxxxxxx xxxxx", x0, 740.0 - 11.0 * row as f32, w));
        }
    }
    if let Some(order) = PdfDocument::topological_block_order(&spans) {
        // If it does order the page, every line of a column must follow
        // the previous line of that column, with no other column between.
        let xs: Vec<f32> = order.iter().map(|s| s.bbox.x).collect();
        let mut switches = 0;
        for w in xs.windows(2) {
            if (w[0] - w[1]).abs() > 100.0 {
                switches += 1;
            }
        }
        assert!(switches <= 3, "the columns were read across: {switches} column switches");
    }
}

/// Two columns of forty lines, one run per line, four of whose left lines
/// reach a few points into the gutter — an OCR'd page's overreaching
/// boxes. The corridor's straddler tolerance was one per cent of the
/// column RUNS, one here, and the four straddlers hid the gutter; the same
/// page set one run per word had 500 runs and a tolerance of six. A
/// straddler is a line, so the tolerance is a tenth of the rows.
#[test]
fn test_classifier_tolerates_straddlers_by_the_rows_not_the_runs() {
    let mut spans = Vec::new();
    for row in 0..40 {
        let y = 740.0 - 12.0 * row as f32;
        let reach = if row % 10 == 3 { 262.0 } else { 250.0 };
        spans.push(at("xxxxxxxx xxxxxx xxxxxxx xxxxx xxxxxxxx xxxxxx", 49.0, y, reach));
        spans.push(at("xxxxxxx xxxxx xxxxxxxx xxx xxxxxx xxxxxxx", 312.0, y, 250.0));
    }
    let gutter = PdfDocument::classifier_column_gutter(&spans)
        .expect("four overreaching lines in forty rows do not hide the gutter");
    assert!((gutter - 306.0).abs() < 8.0, "gutter at {gutter}");
}

/// An 8 pt gutter between two prose columns at 10 pt type still cuts.
/// The sweep reports it a little over one em once it trims 2 pt off
/// each run, and both halves are prose, so the numeric-grid guard
/// does not apply.
#[test]
fn test_a_gutter_narrower_than_one_em_still_cuts_prose_columns() {
    let mut spans = Vec::new();
    for row in 0..40 {
        let y = 740.0 - 12.0 * row as f32;
        spans.push(at("xxxxxxxx xxxxxx xxxxxxx xxxxx xxxxxxxx xxxxxx", 60.0, y, 250.0));
        spans.push(at("xxxxxxx xxxxx xxxxxxxx xxx xxxxxx xxxxxxx", 318.0, y, 220.0));
    }
    let gutter = PdfDocument::classifier_column_gutter(&spans).expect(
        "an 8 pt gutter between prose columns is a column, though it is under one em of the 10 pt type",
    );
    assert!((gutter - 314.0).abs() < 8.0, "gutter at {gutter}");
}

/// Labels beside a column of `12.68`-shaped values, with 3 pt of air
/// between them. The sweep reports that air as about 7 pt, under one
/// em of the 10 pt type. The values classify as a reference column and
/// the labels as prose, which is a numeric grid, not two columns.
#[test]
fn test_a_prose_label_column_beside_numbered_values_is_not_cut() {
    let mut spans = Vec::new();
    for row in 0..40 {
        let y = 740.0 - 12.0 * row as f32;
        spans.push(at("Essential oil of the aerial parts", 60.0, y, 200.0));
        // 2.5 pt of air. The sweep trims 2 pt off each end, so it
        // reports about 6.5 pt: over the noise floor, under 7 pt.
        spans.push(at("12.68 micrograms per adult", 262.5, y, 180.0));
    }
    assert_eq!(
        PdfDocument::classifier_column_gutter(&spans),
        None,
        "a label column and a column of decimal values were read as two columns"
    );
}

/// The same two shapes with a real gutter between them still cut.
/// Thirty points of air is wider than one em, so the numeric-grid
/// guard does not apply.
#[test]
fn test_prose_beside_a_reference_column_keeps_a_wide_gutter() {
    let mut spans = Vec::new();
    for row in 0..40 {
        let y = 740.0 - 12.0 * row as f32;
        spans.push(at("Essential oil of the aerial parts", 40.0, y, 200.0));
        spans.push(at("12. Smith, Jones and Lee 1998", 270.0, y, 200.0));
    }
    let gutter = PdfDocument::classifier_column_gutter(&spans)
        .expect("a wide gutter between prose and a reference column is still a column");
    assert!((gutter - 255.0).abs() < 15.0, "gutter at {gutter}");
}

/// Three columns under a two-line headline set over the second and third
/// only, a page with a narrow column between two wide ones (a fifth of
/// their measure), and one whose middle column holds a table of figures:
/// each is three columns, declined, not cut in two
/// with the narrow or headed columns read across each other.
#[test]
fn test_three_columns_under_a_partial_headline_or_with_a_narrow_one_are_declined() {
    let mut headed = Vec::new();
    for i in 0..2 {
        let y = 760.0 - 14.0 * i as f32;
        headed.push(at("headline words over two columns of the page", 240.0, y, 290.0));
    }
    for i in 0..40 {
        let y = 720.0 - 12.0 * i as f32;
        for (x0, w) in [(72.0, 150.0), (240.0, 130.0), (390.0, 140.0)] {
            headed.push(at("word word word word word", x0, y, w - ((i % 3) as f32) * 6.0));
        }
    }
    assert_eq!(
        PdfDocument::classifier_column_gutter(&headed),
        None,
        "a headline over two of three columns made the page two"
    );
    let mut narrow = Vec::new();
    for i in 0..40 {
        let y = 720.0 - 12.0 * i as f32;
        let w = 200.0 - ((i % 3) as f32) * 6.0;
        narrow.push(at("word word word word word word word", 72.0, y, w));
        narrow.push(at("word word word", 292.0, y, 44.0));
        narrow.push(at("word word word word word word word", 356.0, y, w));
    }
    assert_eq!(
        PdfDocument::classifier_column_gutter(&narrow),
        None,
        "a narrow third column was read as part of a two-column page"
    );
    // A middle column holding a table of short figures, two to a row,
    // between paragraphs of its own prose.
    let mut table = Vec::new();
    for i in 0..40 {
        let y = 720.0 - 12.0 * i as f32;
        let w = 150.0 - ((i % 3) as f32) * 6.0;
        table.push(at("word word word word word", 72.0, y, w));
        if (10..30).contains(&i) {
            table.push(at("12.5", 250.0, y, 20.0));
            table.push(at("3.75", 300.0, y, 20.0));
        } else {
            table.push(at("word word word", 248.0, y, 74.0));
        }
        table.push(at("word word word word word", 390.0, y, w));
    }
    assert_eq!(
        PdfDocument::classifier_column_gutter(&table),
        None,
        "a middle column set as a table was read as part of a two-column page"
    );
}

/// A news page of five columns of 7 pt type on a 548 pt measure, the
/// central band holding two gutters 70 pt apart with a 58 pt column
/// between them. "A column away" was 0.15 of the measure, 82 pt here, so
/// the two gutters read as one gutter with a hole in it and the page was
/// cut at one of them and read across. Four ems of the column type —
/// 28 pt — is well over any hole and under any column.
#[test]
fn test_classifier_declines_five_news_columns_with_a_narrow_one() {
    let mut spans = Vec::new();
    let words = ["xxxxx", "xxxxxxx", "xxxx", "xxxxxx", "xxxxxxxx", "xxx"];
    // (left edge, width) of each column.
    let columns = [
        (40.0, 60.0),
        (112.0, 118.0),
        (242.0, 58.0),
        (312.0, 138.0),
        (462.0, 126.0),
    ];
    for (col, (x0, cw)) in columns.into_iter().enumerate() {
        for row in 0..60 {
            let y = 760.0 - 9.0 * row as f32;
            let text = format!("{} {}", words[(row + col) % 6], words[(row * 2 + col) % 6]);
            let mut s = at(&text, x0, y, cw - 2.0 - ((row + col) % 3) as f32 * 3.0);
            s.font_size = 7.0;
            spans.push(s);
        }
    }
    assert_eq!(PdfDocument::classifier_column_gutter(&spans), None, "five columns are not two");
}

/// The line through the table set as ONE run — as the extractor merges
/// it once the word spaces carry their weight — is as much a line
/// through the table as the same words in eight runs.
#[test]
fn test_a_table_cut_by_a_one_run_text_line_is_not_a_table() {
    use crate::structure::table_extractor::{Table, TableCell, TableRow};
    let cell = |text: &str, x: f32, y: f32, w: f32| {
        let mut c = TableCell::new(text.to_string(), false);
        if !text.is_empty() {
            c.spans = vec![at(text, x, y, w)];
        }
        c
    };
    let mut table = Table::new();
    table.bbox = Some(crate::geometry::Rect::new(140.0, 300.0, 310.0, 200.0));
    for (i, y) in [480.0, 460.0, 440.0].into_iter().enumerate() {
        let mut row = TableRow::new(false);
        row.cells = vec![
            cell(&format!("0.{i}"), 150.0, y, 12.0),
            cell("", 300.0, y, 0.0),
            cell(&format!("0.{i}"), 420.0, y, 12.0),
        ];
        table.rows.push(row);
    }
    let mut row = TableRow::new(false);
    row.cells = vec![
        cell("", 150.0, 379.0, 0.0),
        cell("caught", 270.0, 379.0, 30.0),
        cell("", 420.0, 379.0, 0.0),
    ];
    table.rows.push(row);
    let mut page = vec![at(
        "alpha beta gamma delta caught epsilon zeta eta theta",
        72.0,
        379.0,
        470.0,
    )];
    page.extend(
        table
            .rows
            .iter()
            .flat_map(|r| r.cells.iter())
            .flat_map(|c| c.spans.clone()),
    );
    assert!(
        PdfDocument::table_cuts_a_text_line(&table, &page),
        "one run from margin to margin is a line through the table"
    );
}

/// A run of tagged letters held by no cell, set within one row and
/// reaching an em into two of its cells, is a paragraph's line the
/// grid's columns part: the grid is not a table. The same run inside one
/// cell's width is not, nor an untagged run (a header set across the
/// columns it heads).
#[test]
fn test_a_table_whose_columns_part_a_line_is_not_a_table() {
    use crate::structure::table_extractor::{Table, TableCell, TableRow};
    let boxed = |text: &str, x: f32, w: f32| {
        let mut c = TableCell::new(text.to_string(), false);
        c.bbox = Some(crate::geometry::Rect::new(x, 408.0, w, 12.0));
        if !text.is_empty() {
            c.spans = vec![at(text, x + 2.0, 410.0, 10.0)];
        }
        c
    };
    let mut table = Table::new();
    table.bbox = Some(crate::geometry::Rect::new(90.0, 396.0, 486.0, 36.0));
    let mut row = TableRow::new(false);
    row.cells = vec![
        boxed("", 90.0, 126.0),
        boxed("", 216.0, 172.0),
        boxed("41", 482.0, 22.0),
    ];
    table.rows.push(row);
    let held: Vec<TextSpan> = table
        .rows
        .iter()
        .flat_map(|r| r.cells.iter())
        .flat_map(|c| c.spans.clone())
        .collect();
    let tagged = |text: &str, w: f32| {
        let mut s = at(text, 115.0, 410.0, w);
        s.mcid = Some(7);
        s
    };
    let prose: HashSet<u32> = [7].into_iter().collect();
    let mut across = held.clone();
    across.push(tagged("Pay online or by mail, see", 116.0));
    assert!(
        PdfDocument::table_row_splits_a_run(&table, &across, &prose),
        "a tagged line running from one cell into the next"
    );
    let mut header = held.clone();
    header.push(at("Pay online or by mail, see", 115.0, 410.0, 116.0));
    assert!(
        !PdfDocument::table_row_splits_a_run(&table, &header, &prose),
        "an untagged run across two columns, as a header heads them"
    );
    let mut within = held.clone();
    within.push(tagged("Pay online", 60.0));
    assert!(
        !PdfDocument::table_row_splits_a_run(&table, &within, &prose),
        "a run inside one cell's width"
    );
    let mut in_cells = held.clone();
    in_cells.push(tagged("Pay online or by mail, see", 116.0));
    assert!(
        !PdfDocument::table_row_splits_a_run(&table, &in_cells, &HashSet::new()),
        "a run tagged as the table's own content (its MCID under a table element)"
    );
    let mut spread = held.clone();
    spread[0] = at("Pay", 150.0, 410.0, 20.0);
    spread.push(tagged("Pay online or by mail, see", 116.0));
    let mut spread_table = table.clone();
    spread_table.rows[0].cells[0].spans = vec![at("Pay", 150.0, 410.0, 20.0)];
    assert!(
        !PdfDocument::table_row_splits_a_run(&spread_table, &spread, &prose),
        "a run whose words the table spread over its cells is held"
    );
    // The same tagged run with its words in two cells of the row: the
    // table parted one element's line, so it is no table.
    let mut parted_table = spread_table.clone();
    parted_table.rows[0].cells[1].spans = vec![at("mail,", 218.0, 410.0, 12.0)];
    let mut parted = spread.clone();
    parted.push(at("mail,", 218.0, 410.0, 12.0));
    assert!(
        PdfDocument::table_row_splits_a_run(&parted_table, &parted, &prose),
        "a tagged run whose words stand in two cells of one row"
    );
    assert!(
        !PdfDocument::table_row_splits_a_run(&parted_table, &parted, &HashSet::new()),
        "the same cells with no prose MCID on the page"
    );
}

/// A grid parting a run of the page's prose (an MCID the structure tree
/// places outside any table element) is dropped; with no such MCID — an
/// untagged page — the grid is kept.
#[test]
fn test_a_grid_parting_marked_content_is_dropped_only_on_a_tagged_page() {
    use crate::structure::table_extractor::{Table, TableCell, TableRow};
    let boxed = |text: &str, x: f32, w: f32| {
        let mut c = TableCell::new(text.to_string(), false);
        c.bbox = Some(crate::geometry::Rect::new(x, 408.0, w, 12.0));
        if !text.is_empty() {
            c.spans = vec![at(text, x + 2.0, 410.0, 10.0)];
        }
        c
    };
    let mut table = Table::new();
    table.bbox = Some(crate::geometry::Rect::new(90.0, 396.0, 486.0, 36.0));
    let mut row = TableRow::new(false);
    row.cells = vec![
        boxed("", 90.0, 126.0),
        boxed("", 216.0, 172.0),
        boxed("41", 482.0, 22.0),
    ];
    table.rows.push(row);
    let mut spans: Vec<TextSpan> = table
        .rows
        .iter()
        .flat_map(|r| r.cells.iter())
        .flat_map(|c| c.spans.clone())
        .collect();
    let mut line = at("Pay online or by mail, see", 115.0, 410.0, 116.0);
    line.mcid = Some(3);
    spans.push(line);
    assert!(
        PdfDocument::finish_page_tables(vec![table.clone()], &spans, &[3].into_iter().collect())
            .is_empty(),
        "on a tagged page the grid parting a paragraph's line is dropped"
    );
    assert_eq!(
        PdfDocument::finish_page_tables(vec![table], &spans, &HashSet::new()).len(),
        1,
        "without a structure tree the grid is kept"
    );
}

/// A grid whose labels are written across its vertical rules at the
/// rules' own height, on boxes that hide the rules behind them, is no
/// table; a label between two rules, a line over a rule broken beneath
/// it, and a cell's text running on over rules left in sight leave it
/// one.
#[test]
fn test_a_label_across_a_drawn_rule_of_the_grid_is_no_table() {
    use crate::elements::PathContent;
    use crate::structure::table_extractor::Table;
    let mut table = Table::new();
    table.bbox = Some(crate::geometry::Rect::new(213.0, 106.0, 206.0, 144.0));
    let rules: Vec<PathContent> = (0..9)
        .map(|k| {
            let x = 213.0 + 25.7 * k as f32;
            PathContent::line(x, 106.0, x, 250.0).with_stroke(crate::layout::Color::black())
        })
        .collect();
    let label = |x: f32, y: f32, w: f32| TextSpan {
        text: "a label of words".to_string(),
        bbox: crate::geometry::Rect::new(x, y, w, 8.0),
        font_size: 8.0,
        ..TextSpan::default()
    };
    // A white box under the label, painted after what comes before it.
    let boxed = |mut paths: Vec<PathContent>| {
        paths.push(
            PathContent::rect(305.0, 216.0, 60.0, 16.0).with_fill(crate::layout::Color::white()),
        );
        paths
    };
    // Across the rules at 315.8 and 341.5, on a box that hides them.
    assert!(PdfDocument::a_line_runs_through_a_drawn_rule(
        &table,
        &[label(310.0, 220.0, 50.0)],
        &boxed(rules.clone())
    ));
    // Across the same rules left in sight: a cell's text running on over
    // the empty cells beside it.
    assert!(!PdfDocument::a_line_runs_through_a_drawn_rule(
        &table,
        &[label(310.0, 220.0, 50.0)],
        &rules
    ));
    // A box painted before the rules, which stand over it.
    let mut under = boxed(Vec::new());
    under.extend(rules.iter().cloned());
    assert!(!PdfDocument::a_line_runs_through_a_drawn_rule(
        &table,
        &[label(310.0, 220.0, 50.0)],
        &under
    ));
    // A box whose edge only meets the rule at 315.8 and stops short of
    // the one at 341.5 hides neither.
    let mut touching = rules.clone();
    touching
        .push(PathContent::rect(315.8, 216.0, 25.0, 16.0).with_fill(crate::layout::Color::white()));
    assert!(!PdfDocument::a_line_runs_through_a_drawn_rule(
        &table,
        &[label(310.0, 220.0, 50.0)],
        &touching
    ));
    // A guard (green before the half-width was asked, kept so it stays
    // so): a box over a rule that covers its middle but ends inside its
    // stroke leaves the rule's edge in sight: a hairline is hidden by a
    // box that starts 0.3 pt left of it, a rule 2 pt wide is not.
    let narrow_box =
        PathContent::rect(327.7, 216.0, 40.0, 16.0).with_fill(crate::layout::Color::white());
    for (width, hidden) in [(0.4f32, true), (2.0, false)] {
        let paths = vec![
            PathContent::line(328.0, 106.0, 328.0, 250.0)
                .with_stroke(crate::layout::Color::black())
                .with_stroke_width(width),
            narrow_box.clone(),
        ];
        assert_eq!(
            PdfDocument::a_line_runs_through_a_drawn_rule(
                &table,
                &[label(310.0, 220.0, 50.0)],
                &paths
            ),
            hidden,
            "a rule {width} pt wide"
        );
    }
    // A run of figures across a hidden rule is asked as a run of letters
    // is: by where it lies, not what it spells.
    let figures = TextSpan {
        text: "1 234 567".to_string(),
        ..label(310.0, 220.0, 50.0)
    };
    assert!(PdfDocument::a_line_runs_through_a_drawn_rule(
        &table,
        &[figures],
        &boxed(rules.clone())
    ));
    // Inside one cell.
    assert!(!PdfDocument::a_line_runs_through_a_drawn_rule(
        &table,
        &[label(317.0, 220.0, 22.0)],
        &rules
    ));
    // Above the rules' top: a heading over a rule broken under it.
    assert!(!PdfDocument::a_line_runs_through_a_drawn_rule(
        &table,
        &[label(310.0, 252.0, 50.0)],
        &rules
    ));
    // A hairline of the page's design grid, running on far past the
    // table, is no rule of the table's grid.
    let hairline = vec![
        PathContent::line(328.0, 40.0, 328.0, 760.0).with_stroke(crate::layout::Color::black())
    ];
    assert!(!PdfDocument::a_line_runs_through_a_drawn_rule(
        &table,
        &[label(310.0, 220.0, 50.0)],
        &boxed(hairline)
    ));
    // A chart's grid line running on a little past the cells found in
    // it is a rule of that grid.
    let chart_line = vec![
        PathContent::line(328.0, 80.0, 328.0, 280.0).with_stroke(crate::layout::Color::black())
    ];
    assert!(PdfDocument::a_line_runs_through_a_drawn_rule(
        &table,
        &[label(310.0, 220.0, 50.0)],
        &boxed(chart_line)
    ));
}

/// The drawn-rule check measures each box against the rules within its
/// own extent, and only once a run crosses a rule: a grid of N rules
/// under N boxes, one rule in each, is N meetings, not N squared; a
/// line crossing no rule measures none.
#[test]
fn test_the_drawn_rule_check_measures_each_box_against_its_own_rules() {
    use crate::elements::PathContent;
    use crate::structure::table_extractor::Table;
    let mut table = Table::new();
    table.bbox = Some(crate::geometry::Rect::new(0.0, 0.0, 4000.0, 100.0));
    let count = 400;
    let mut paths: Vec<PathContent> = (0..count)
        .map(|k| {
            let x = 5.0 + 10.0 * k as f32;
            PathContent::line(x, 0.0, x, 100.0).with_stroke(crate::layout::Color::black())
        })
        .collect();
    paths.extend((0..count).map(|k| {
        PathContent::rect(2.0 + 10.0 * k as f32, 40.0, 6.0, 20.0)
            .with_fill(crate::layout::Color::white())
    }));
    let run = |x: f32, y: f32, w: f32| TextSpan {
        text: "xxxx".to_string(),
        bbox: crate::geometry::Rect::new(x, y, w, 8.0),
        font_size: 8.0,
        ..TextSpan::default()
    };
    HIDDEN_RULE_MEETINGS.with(|c| c.set(0));
    assert!(!PdfDocument::a_line_runs_through_a_drawn_rule(
        &table,
        &[run(6.0, 80.0, 3.0)],
        &paths
    ));
    assert_eq!(HIDDEN_RULE_MEETINGS.with(|c| c.get()), 0, "no run crosses a rule");
    assert!(PdfDocument::a_line_runs_through_a_drawn_rule(
        &table,
        &[run(0.0, 46.0, 30.0)],
        &paths
    ));
    assert_eq!(HIDDEN_RULE_MEETINGS.with(|c| c.get()), count);
    // A ruled table drawn a row at a time — 200 rows of 20 segments —
    // under a fill on each of its first 50 rows: a box meets every
    // row's segments within its extent, but hides only its own row's.
    // The bound is on the stretches hidden, and the line across the
    // first row is still found.
    let mut table = Table::new();
    table.bbox = Some(crate::geometry::Rect::new(0.0, 0.0, 2000.0, 4000.0));
    let mut paths: Vec<PathContent> = Vec::new();
    for row in 0..200 {
        for col in 0..20 {
            let (x, y) = (50.0 + 100.0 * col as f32, 20.0 * row as f32);
            paths.push(
                PathContent::line(x, y, x, y + 20.0).with_stroke(crate::layout::Color::black()),
            );
        }
    }
    paths.extend((0..50).map(|row| {
        PathContent::rect(45.0, 20.0 * row as f32 + 5.0, 990.0, 10.0)
            .with_fill(crate::layout::Color::white())
    }));
    assert!(PdfDocument::a_line_runs_through_a_drawn_rule(
        &table,
        &[run(0.0, 6.0, 200.0)],
        &paths
    ));
    // Boxes painted under every rule, each spanning them all, meet
    // nothing: the visits stop at their bound, and the table is kept.
    let mut table = Table::new();
    table.bbox = Some(crate::geometry::Rect::new(0.0, 0.0, 6000.0, 100.0));
    let mut paths: Vec<PathContent> = (0..1500)
        .map(|k| {
            PathContent::rect(4.0, 1.0 + 0.05 * k as f32, 2990.0, 20.0)
                .with_fill(crate::layout::Color::white())
        })
        .collect();
    paths.extend((0..1500).map(|k| {
        let x = 5.0 + 2.0 * k as f32;
        PathContent::line(x, 0.0, x, 100.0).with_stroke(crate::layout::Color::black())
    }));
    HIDDEN_RULE_MEETINGS.with(|c| c.set(0));
    assert!(!PdfDocument::a_line_runs_through_a_drawn_rule(
        &table,
        &[run(0.0, 6.0, 200.0)],
        &paths
    ));
    let visits = HIDDEN_RULE_MEETINGS.with(|c| c.get());
    assert!(visits <= MAX_HIDDEN_RULE_VISITS + 1, "{visits} visits");
}

/// A table through which a line of the page's text runs is dropped; a
/// table beside a column of text is kept.
#[test]
fn test_a_table_cut_by_a_text_line_is_not_a_table() {
    use crate::structure::table_extractor::{Table, TableCell, TableRow};
    let cell = |text: &str, x: f32, y: f32, w: f32| {
        let mut c = TableCell::new(text.to_string(), false);
        if !text.is_empty() {
            c.spans = vec![at(text, x, y, w)];
        }
        c
    };
    // Tick labels in two columns over three rows, and a paragraph word
    // caught in the middle column on a fourth row.
    let mut table = Table::new();
    table.bbox = Some(crate::geometry::Rect::new(140.0, 300.0, 310.0, 200.0));
    for (i, y) in [480.0, 460.0, 440.0].into_iter().enumerate() {
        let mut row = TableRow::new(false);
        row.cells = vec![
            cell(&format!("0.{i}"), 150.0, y, 12.0),
            cell("", 300.0, y, 0.0),
            cell(&format!("0.{i}"), 420.0, y, 12.0),
        ];
        table.rows.push(row);
    }
    let mut row = TableRow::new(false);
    row.cells = vec![
        cell("", 150.0, 379.0, 0.0),
        cell("caught", 270.0, 379.0, 30.0),
        cell("", 420.0, 379.0, 0.0),
    ];
    table.rows.push(row);
    // The page: the line the caught word belongs to, one run per word as
    // the page draws it, running from margin to margin on the table's
    // row — words clear of the table on the left, words clear of it on
    // the right, the caught word inside.
    let mut page: Vec<TextSpan> = [
        ("alpha", 72.0),
        ("beta", 105.0),
        ("gamma", 135.0),
        ("delta", 200.0),
        ("epsilon", 419.9),
        ("zeta", 460.0),
        ("eta", 490.0),
        ("theta", 510.0),
    ]
    .into_iter()
    .map(|(w, x)| at(w, x, 379.0, w.len() as f32 * 5.0))
    .collect();
    page.extend(
        table
            .rows
            .iter()
            .flat_map(|r| r.cells.iter())
            .flat_map(|c| c.spans.clone()),
    );
    assert!(
        PdfDocument::table_cuts_a_text_line(&table, &page),
        "a paragraph line runs through the table"
    );
    // A paragraph line that starts left of the table and runs on into it,
    // ending at the column's edge inside the table, cuts it too.
    // The line's first words run to just before the caught word, which
    // the table holds as its cell.
    let mut ends_inside: Vec<TextSpan> = vec![at(
        "the line of a paragraph that runs into the",
        72.0,
        379.0,
        195.0,
    )];
    ends_inside.extend(
        table
            .rows
            .iter()
            .flat_map(|r| r.cells.iter())
            .flat_map(|c| c.spans.clone()),
    );
    assert!(
        PdfDocument::table_cuts_a_text_line(&table, &ends_inside),
        "a line running into the table from one side cuts it"
    );
    // Beside a column of text — letters on one side only — the table stands.
    let beside: Vec<TextSpan> = page.iter().filter(|s| s.bbox.x < 400.0).cloned().collect();
    assert!(
        !PdfDocument::table_cuts_a_text_line(&table, &beside),
        "text on one side of a table is a neighbour, not a line through it"
    );
}
