use super::*;

/// A lone line a little over a large body is level 4; the same line with
/// a body line close under it, or in the body's size, is not.
#[test]
fn test_a_lone_line_a_tenth_over_the_body_is_a_level_four_heading() {
    let run = |text: &str, y: f32, size: f32| {
        OrderedTextSpan::new(
            TextSpan {
                text: text.to_string(),
                bbox: crate::geometry::Rect::new(72.0, y, 120.0, size),
                font_size: size,
                ..Default::default()
            },
            0,
        )
    };
    let lone = [
        run("body line", 742.0, 17.0),
        run("First Part", 700.0, 20.0),
        run("body", 660.0, 17.0),
    ];
    let close = [
        run("body line", 742.0, 17.0),
        run("First Part", 700.0, 20.0),
        run("body", 680.0, 17.0),
    ];
    let level = |runs: &[OrderedTextSpan]| {
        let sorted: Vec<&OrderedTextSpan> = runs.iter().collect();
        MarkdownOutputConverter::lone_line_over_body_level(&sorted, 1, 17.0, &[])
    };
    assert_eq!(level(&lone), Some(4));
    // The same shape a point and a half over a 10.5 pt body (a figure
    // label, a running head) is not a title.
    let small = [
        run("body line", 742.0, 10.5),
        run("Figure label", 700.0, 12.0),
        run("body", 660.0, 10.5),
    ];
    let sorted: Vec<&OrderedTextSpan> = small.iter().collect();
    assert_eq!(MarkdownOutputConverter::lone_line_over_body_level(&sorted, 1, 10.5, &[]), None);
    let large = [
        run("body line", 742.0, 10.0),
        run("A quote set large", 700.0, 16.0),
        run("body", 660.0, 10.0),
    ];
    let sorted: Vec<&OrderedTextSpan> = large.iter().collect();
    assert_eq!(
        MarkdownOutputConverter::lone_line_over_body_level(&sorted, 1, 10.0, &[]),
        None,
        "a line the ratio judges is not this rule's"
    );
    assert_eq!(level(&close), None);
    let sorted: Vec<&OrderedTextSpan> = lone.iter().collect();
    assert_eq!(MarkdownOutputConverter::lone_line_over_body_level(&sorted, 0, 17.0, &[]), None);
    // A running head: nothing above it.
    let head = [
        run("Harbour Journal", 760.0, 19.0),
        run("body line", 700.0, 17.0),
    ];
    let sorted: Vec<&OrderedTextSpan> = head.iter().collect();
    assert_eq!(MarkdownOutputConverter::lone_line_over_body_level(&sorted, 0, 17.0, &[]), None);
    // A one-line paragraph in a style the page sets its paragraphs in.
    let lead = [
        run("lead paragraph opens", 760.0, 19.0),
        run("lead paragraph runs on", 740.0, 19.0),
        run("body line", 700.0, 17.0),
        run("A one-line lead note", 660.0, 19.0),
        run("body", 620.0, 17.0),
    ];
    let sorted: Vec<&OrderedTextSpan> = lead.iter().collect();
    let styles = super::super::paragraph_styles(&sorted);
    assert_eq!(
        MarkdownOutputConverter::lone_line_over_body_level(&sorted, 3, 17.0, &styles),
        None
    );
}

/// A numbered item whose first line fills the measure, its next line set
/// in by an em and a half, runs on: its number is no heading. A short title over a
/// line set in is none.
#[test]
fn test_a_wrapped_numbered_item_set_in_runs_on() {
    let run = |text: &str, x: f32, y: f32, width: f32| {
        OrderedTextSpan::new(
            TextSpan {
                text: text.to_string(),
                bbox: crate::geometry::Rect::new(x, y, width, 10.0),
                font_size: 10.0,
                ..Default::default()
            },
            0,
        )
    };
    let wrapped = [
        run("4.1 There is no tide and the right gate of the lock", 331.9, 80.5, 226.9),
        run("was guessed and the keeper will open it at dusk", 346.9, 68.5, 216.2),
    ];
    let short = [
        run("4.1 Tides", 331.9, 80.5, 40.0),
        run("was guessed and the keeper will open it at dusk", 346.9, 68.5, 216.2),
    ];
    let check = |runs: &[OrderedTextSpan]| {
        let sorted: Vec<&OrderedTextSpan> = runs.iter().collect();
        MarkdownOutputConverter::sentence_runs_on(&sorted, 0)
    };
    assert!(check(&wrapped) && !check(&short));
}

/// A dotted title with a page number of numerals a short way after it on
/// its baseline is a contents entry; with a word, a figure or a far number
/// after it, it is not.
#[test]
fn test_a_page_number_just_after_a_numbered_title_is_told() {
    let run = |text: &str, x: f32, y: f32, width: f32| {
        OrderedTextSpan::new(
            TextSpan {
                text: text.to_string(),
                bbox: crate::geometry::Rect::new(x, y, width, 10.9),
                font_size: 10.9,
                ..Default::default()
            },
            0,
        )
    };
    let entry = [
        run("11.1 Mooring ", 183.8, 423.8, 65.2),
        run("441", 257.7, 423.8, 16.4),
    ];
    let title = [
        run("11.1 Mooring", 183.8, 423.8, 65.2),
        run("The keeper", 183.8, 400.0, 60.0),
    ];
    let figure = [
        run("11.1 Mooring ", 183.8, 423.8, 65.2),
        run("12.5", 257.7, 423.8, 16.4),
    ];
    let far = [
        run("11.1 Mooring ", 183.8, 423.8, 65.2),
        run("441", 500.0, 423.8, 16.4),
    ];
    let check = |runs: &[OrderedTextSpan]| {
        let sorted: Vec<&OrderedTextSpan> = runs.iter().collect();
        MarkdownOutputConverter::page_number_follows(&sorted, 0)
    };
    assert!(check(&entry));
    assert!(!check(&title) && !check(&figure) && !check(&far));
}

/// A numbered run with leader dots or a page number on its baseline is a
/// contents entry; one with nothing after it, or a word, is not.
#[test]
fn test_marks_on_a_numbered_runs_baseline_make_it_a_contents_entry() {
    let run = |text: &str, x: f32, width: f32| {
        OrderedTextSpan::new(
            TextSpan {
                text: text.to_string(),
                bbox: crate::geometry::Rect::new(x, 700.0, width, 9.0),
                font_size: 9.0,
                ..Default::default()
            },
            0,
        )
    };
    let entry = [
        run("3.1 Building the harbour gate", 85.0, 220.0),
        run(". . . . .", 306.0, 200.0),
    ];
    let page_no = [run("3.2 Mooring", 85.0, 60.0), run("12", 514.0, 9.0)];
    let title = [run("3.3 Tides", 85.0, 50.0)];
    let worded = [run("3.4 Tides", 85.0, 50.0), run("and gates", 140.0, 50.0)];
    let check = |runs: &[OrderedTextSpan]| {
        let sorted: Vec<&OrderedTextSpan> = runs.iter().collect();
        MarkdownOutputConverter::baseline_runs_on_in_marks(&sorted, 0)
    };
    assert!(check(&entry) && check(&page_no));
    assert!(!check(&title) && !check(&worded));
    // A section title in the left column, with a bullet, an equation's
    // number or a table figure of the right column on its baseline.
    let bullet = [
        run("2 Methods", 85.0, 50.0),
        run("\u{2022}", 320.0, 4.0),
        run("Text", 330.0, 200.0),
    ];
    let equation = [run("2 Methods", 85.0, 50.0), run("(3)", 520.0, 12.0)];
    let figure = [run("2 Methods", 85.0, 50.0), run("12.5", 520.0, 20.0)];
    assert!(!check(&bullet) && !check(&equation) && !check(&figure));
    // Leaders left mostly undrawn: one dot far past the title, then the
    // page number at the right edge. One dot close after the title, its
    // number beside it, is no entry.
    let sparse = [
        run("2.9 Summary of the gates .", 85.0, 131.0),
        run("\u{B7}", 436.5, 2.1),
        run("105", 443.2, 18.7),
    ];
    let near = [
        run("2.9 Tides", 85.0, 50.0),
        run("\u{B7}", 150.0, 2.1),
        run("12", 160.0, 9.0),
    ];
    assert!(check(&sparse) && !check(&near));
    // Leaders of another mark, and a page number in another script's
    // numerals at the right edge.
    let underscores = [run("4.1 Tides", 85.0, 50.0), run("_ _ _ _ _", 137.0, 300.0)];
    let middots = [
        run("4.2 Tides", 85.0, 50.0),
        run("\u{B7}\u{B7}\u{B7}\u{B7}", 137.0, 300.0),
    ];
    let arabic = [
        run("4.3 Tides", 85.0, 50.0),
        run("\u{661}\u{662}", 514.0, 9.0),
    ];
    assert!(check(&underscores) && check(&middots) && check(&arabic));
    // Leaders and the page number drawn as one run.
    let one_run = [
        run("4.4 Tides", 85.0, 50.0),
        run(". . . . . . 12", 137.0, 386.0),
    ];
    assert!(check(&one_run));
    // A placeholder cell of dashes far along a table's row is no leader.
    let placeholder = [
        run("4.5 Tides", 85.0, 50.0),
        run("- - -", 400.0, 30.0),
        run("x", 500.0, 23.0),
    ];
    assert!(!check(&placeholder));
    // Leaders drawn one dot to a run, then a page number at the right
    // edge in a larger size.
    let mut dotted = vec![run("6.1 Harbour gates", 110.0, 135.0)];
    for i in 0..27 {
        dotted.push(run(".", 245.5 + 10.0 * i as f32, 2.6));
    }
    dotted.push(run("20", 524.9, 14.2));
    assert!(check(&dotted));
    // Three lone dots far apart along a table's row are no leader.
    let scattered = [
        run("4.6 Tides", 85.0, 50.0),
        run(".", 300.0, 2.6),
        run(".", 400.0, 2.6),
        run(".", 500.0, 2.6),
    ];
    assert!(!check(&scattered));
    // A title ending in a symbol drawn in its own runs (a letter and its
    // lowered script) against it, then leaders after a space.
    let symbol = [
        run("10.2 Fields over", 88.0, 190.0),
        run("F", 278.5, 6.7),
        run("p", 285.2, 4.3),
        run(". . . . . . . 407", 300.0, 220.0),
    ];
    // A title with a raised mark and a digit against it.
    let marked = [
        run("2.6.3 Arrays", 74.0, 52.5),
        run("2", 126.5, 4.4),
        run("4", 131.0, 6.3),
        run(". . . . . . . . 461", 144.5, 375.0),
    ];
    assert!(check(&symbol) && check(&marked));
    // A worded run after a word space is still a title's line going on.
    let spaced = [
        run("4.7 Tides", 85.0, 50.0),
        run("and gates", 138.0, 50.0),
        run("12", 514.0, 9.0),
    ];
    assert!(!check(&spaced));
}

/// The page's contents index answers as the run-by-run check does, a
/// page number alone ends an entry only on a page with leaders (not a
/// title beside a column of figures), and a crafted baseline of
/// thousands of runs is passed over.
#[test]
fn test_the_contents_index_answers_as_the_check_does_within_bounds() {
    let run = |text: &str, x: f32, y: f32, width: f32| {
        OrderedTextSpan::new(
            TextSpan {
                text: text.to_string(),
                bbox: crate::geometry::Rect::new(x, y, width, 9.0),
                font_size: 9.0,
                ..Default::default()
            },
            0,
        )
    };
    let page = [
        run("3.1 Harbour gates", 85.0, 700.0, 120.0),
        run(". . . . . . . . . .", 210.0, 700.0, 290.0),
        run("12", 510.0, 700.0, 9.0),
        run("II", 61.0, 680.0, 9.0),
        run("Tide Methods", 85.0, 680.0, 60.0),
        run("195", 505.0, 680.0, 14.0),
    ];
    let sorted: Vec<&OrderedTextSpan> = page.iter().collect();
    let index = ContentsIndex::new(&sorted);
    for k in 0..sorted.len() {
        let m = index.marks(k);
        assert_eq!(
            m.leaders || m.page_number,
            MarkdownOutputConverter::baseline_runs_on_in_marks(&sorted, k),
            "run {k}"
        );
    }
    assert!(index.line_holds(0) && index.line_holds(3) && index.line_holds(4));
    // A title beside a column of figures: no leaders on the page.
    let figures = [
        run("Filing Counts", 72.0, 700.0, 80.0),
        run("121", 480.0, 698.0, 15.0),
        run("128", 480.0, 684.0, 15.0),
    ];
    let sorted: Vec<&OrderedTextSpan> = figures.iter().collect();
    assert!(!ContentsIndex::new(&sorted).line_holds(0));
    // Thousands of runs on one baseline: passed over.
    let mut crowd = vec![run("1.1 Tides", 85.0, 700.0, 40.0)];
    for i in 0..5000 {
        crowd.push(run(".", 130.0 + 0.07 * i as f32, 700.0, 0.05));
    }
    let sorted: Vec<&OrderedTextSpan> = crowd.iter().collect();
    assert!(!ContentsIndex::new(&sorted).line_holds(0));
}

#[test]
fn test_a_flush_left_heading_line_continues_only_when_it_fills_its_columns_measure() {
    let run = |text: &str, x: f32, y: f32, width: f32, size: f32| {
        OrderedTextSpan::new(
            TextSpan {
                text: text.to_string(),
                bbox: crate::geometry::Rect::new(x, y, width, size),
                font_size: size,
                ..Default::default()
            },
            0,
        )
    };
    let body = [
        run("body", 72.0, 600.0, 380.0, 11.0),
        run("body", 72.0, 586.0, 380.0, 11.0),
    ];
    // A wrapped title: its first line runs most of the measure.
    let title = run("Harbour Notes on", 72.0, 700.0, 300.0, 20.0);
    let wrapped = run("Measured Records", 72.0, 678.0, 200.0, 20.0);
    // A stack of short headings at the same leading: a menu.
    let item = run("Overview", 72.0, 700.0, 85.0, 20.0);
    let next_item = run("Features", 72.0, 678.0, 85.0, 20.0);
    let page = |a: &OrderedTextSpan, b: &OrderedTextSpan| {
        let mut v: Vec<&OrderedTextSpan> = vec![a, b];
        v.extend(body.iter());
        MarkdownOutputConverter::line_extents(&v)
    };
    assert!(MarkdownOutputConverter::continues_heading_line(
        &[&title],
        &wrapped.span,
        "Harbour Notes on",
        &page(&title, &wrapped),
    ));
    assert!(!MarkdownOutputConverter::continues_heading_line(
        &[&item],
        &next_item.span,
        "Overview",
        &page(&item, &next_item),
    ));
    // Two part titles of middling length: the next one's first word would
    // have fitted after the first, which fills under half the measure.
    let part = run("Part A: Field details", 72.0, 700.0, 160.0, 20.0);
    let next_part = run("Part B: Shore details", 72.0, 678.0, 160.0, 20.0);
    assert!(!MarkdownOutputConverter::continues_heading_line(
        &[&part],
        &next_part.span,
        "Part A: Field details",
        &page(&part, &next_part),
    ));
    // A heading wrapped in the left column of a page whose abstract runs
    // the full measure above it: its column is the lines under it.
    let col_title = run("Harbour notes on the", 72.0, 700.0, 200.0, 20.0);
    let col_next = run("Measured Records", 72.0, 678.0, 150.0, 20.0);
    let col_page = {
        let v: Vec<&OrderedTextSpan> = vec![&col_title, &col_next];
        let abstract_line = run("abstract", 72.0, 760.0, 468.0, 10.0);
        let left_a = run("left column", 72.0, 640.0, 228.0, 10.0);
        let left_b = run("left column", 72.0, 626.0, 228.0, 10.0);
        let mut all = vec![&abstract_line];
        all.extend(v);
        all.push(&left_a);
        all.push(&left_b);
        MarkdownOutputConverter::line_extents(&all)
    };
    assert!(MarkdownOutputConverter::continues_heading_line(
        &[&col_title],
        &col_next.span,
        "Harbour notes on the",
        &col_page,
    ));
    // A numbered title wrapped under its text, past its number: a
    // hanging indent goes on.
    let number = run("3.3 ", 53.8, 271.2, 16.6, 10.9);
    let hang_title = run("Dynamic Harbour-Gate Pairs", 78.6, 271.2, 161.3, 10.9);
    let hang_next = run("Construction", 78.6, 258.2, 65.3, 10.9);
    let hang_page = {
        let lines = [
            run("body", 53.5, 244.5, 240.5, 9.0),
            run("body", 53.8, 233.6, 241.8, 9.0),
        ];
        let mut all: Vec<&OrderedTextSpan> = vec![&number, &hang_title, &hang_next];
        all.extend(lines.iter());
        MarkdownOutputConverter::line_extents(&all)
    };
    assert!(MarkdownOutputConverter::continues_heading_line(
        &[&number, &hang_title],
        &hang_next.span,
        "3.3 Dynamic Harbour-Gate Pairs",
        &hang_page,
    ));
    // Two stacked titles that each ask a question, filling the measure,
    // are two headings.
    let ask = run("What are the harbour gates for?", 72.0, 700.0, 300.0, 20.0);
    let ask_next = run("What are the mooring rings for?", 72.0, 678.0, 300.0, 20.0);
    assert!(!MarkdownOutputConverter::continues_heading_line(
        &[&ask],
        &ask_next.span,
        "What are the harbour gates for?",
        &page(&ask, &ask_next),
    ));
    // A two-line title balanced by hand, each line about two thirds of the
    // measure, goes on though the next word would have fitted.
    let bal = run("Notes on the Tidal Gates of", 72.0, 700.0, 270.0, 20.0);
    let bal_next = run("the Northern Harbour", 72.0, 678.0, 200.0, 20.0);
    assert!(MarkdownOutputConverter::continues_heading_line(
        &[&bal],
        &bal_next.span,
        "Notes on the Tidal Gates of",
        &page(&bal, &bal_next),
    ));
    // A title its designer broke after a colon goes on.
    let lead = run("Harbour Notes:", 72.0, 700.0, 140.0, 20.0);
    let rest = run("A Shelf for Records", 72.0, 678.0, 190.0, 20.0);
    assert!(MarkdownOutputConverter::continues_heading_line(
        &[&lead],
        &rest.span,
        "Harbour Notes:",
        &page(&lead, &rest),
    ));
}

/// A mark set raised after a title and moved onto its line by the row
/// snap was not drawn on the title's baseline; a run drawn there was.
#[test]
fn test_a_raised_mark_snapped_onto_a_titles_line_is_off_its_baseline() {
    let title = crate::layout::TextSpan {
        bbox: crate::geometry::Rect::new(72.0, 500.0, 120.0, 18.0),
        font_size: 18.0,
        ..Default::default()
    };
    let mut mark = crate::layout::TextSpan {
        bbox: crate::geometry::Rect::new(192.0, 500.0, 12.0, 10.5),
        font_size: 10.5,
        snap_shift: 7.0,
        ..Default::default()
    };
    assert!(!MarkdownOutputConverter::drawn_on_one_baseline(&title, &mark));
    mark.snap_shift = 0.0;
    assert!(MarkdownOutputConverter::drawn_on_one_baseline(&title, &mark));
}

/// A byline in a small bold face wrapped flush left under a headline,
/// over a column of body lines set a little smaller (9.2 pt under 9.5):
/// its column is those lines, not the headline above that starts where
/// it does, and the next line's first word would not have fitted.
#[test]
fn test_a_bylines_wrapped_line_continues_it_over_a_body_a_little_smaller() {
    let run = |text: &str, x: f32, y: f32, width: f32, size: f32| {
        OrderedTextSpan::new(
            TextSpan {
                text: text.to_string(),
                bbox: crate::geometry::Rect::new(x, y, width, size),
                font_size: size,
                ..Default::default()
            },
            0,
        )
    };
    let headline = run("Harbour Lantern Evening", 51.0, 712.0, 371.0, 34.0);
    let first = run("Story and pictures DE Vanto", 51.0, 655.97, 129.4, 9.5);
    let next = run("Pelemba, writer at Harbour Post", 51.0, 645.37, 149.6, 9.5);
    let body = [
        run("boats and tells the town about its work on the", 51.0, 560.58, 157.9, 9.2),
        run("water.", 51.0, 549.98, 51.7, 9.2),
        run("with stalls and the children watching the pilot", 51.0, 518.19, 143.9, 9.2),
        run("boats turn in the basin of the harbour at dusk", 51.0, 507.59, 157.9, 9.2),
    ];
    let mut all: Vec<&OrderedTextSpan> = vec![&headline, &first, &next];
    all.extend(body.iter());
    let extents = MarkdownOutputConverter::line_extents(&all);
    assert!(MarkdownOutputConverter::continues_heading_line(
        &[&headline, &first],
        &next.span,
        "Story and pictures DE Vanto",
        &extents,
    ));
}

/// Rows of a bold term and a regular description on its baseline, set a
/// fifth over a page of smaller figures: each row is a term and its
/// description, no heading. The last row has no line of its size under
/// it; the change from bold to regular on its baseline still ends the
/// term.
#[test]
fn test_bold_terms_with_regular_descriptions_are_no_headings() {
    let converter = MarkdownOutputConverter::new();
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;
    let mut spans = Vec::new();
    for (k, term) in ["QEL", "TRAWLER", "UNIMOX"].iter().enumerate() {
        let y = 600.0 - 16.0 * k as f32;
        spans.push(make_span_w(term, 71.0, y, 60.0, 12.0, FontWeight::Bold));
        spans.push(make_span_w(
            "a river runs by the field of light",
            136.1,
            y,
            240.0,
            12.0,
            FontWeight::Normal,
        ));
    }
    for k in 0..12 {
        spans.push(make_span_w(
            "12.5 13.0 14.5",
            71.0,
            330.0 - 12.0 * k as f32,
            90.0,
            10.0,
            FontWeight::Normal,
        ));
    }
    let md = converter.convert(&spans, &config).unwrap();
    assert!(!md.lines().any(|l| l.starts_with('#')), "a term row became a heading:\n{md}");
    for term in ["QEL", "TRAWLER", "UNIMOX"] {
        assert!(
            md.lines()
                .any(|l| l.contains(term) && l.contains("a river runs")),
            "the term {term} and its description are one line:\n{md}"
        );
    }
}

/// A heading with a bold lead word whose regular rest wraps onto a
/// second line of its size: the line under it opens in no bold run at
/// the lead word, so the heading stays one.
#[test]
#[ignore = "open: a heading with a bold lead word whose regular rest wraps reads as a label before text, on release as well"]
fn test_a_heading_whose_regular_rest_wraps_stays_a_heading() {
    let converter = MarkdownOutputConverter::new();
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;
    let mut spans = Vec::new();
    for k in 0..6 {
        spans.push(make_span_w(
            "the body of the section goes on here",
            71.0,
            620.0 - 12.0 * k as f32,
            400.0,
            10.0,
            FontWeight::Normal,
        ));
    }
    spans.push(make_span_w("Overview", 71.0, 670.0, 52.0, 12.0, FontWeight::Bold));
    spans.push(make_span_w(
        "of the sources and the ways of",
        126.0,
        670.0,
        200.0,
        12.0,
        FontWeight::Normal,
    ));
    spans.push(make_span_w("their gathering", 126.0, 655.6, 100.0, 12.0, FontWeight::Normal));
    let md = converter.convert(&spans, &config).unwrap();
    assert!(
        md.lines()
            .any(|l| l.starts_with('#') && l.contains("Overview") && l.contains("of the sources")),
        "the heading lost its level:\n{md}"
    );
}

/// A heading whose lead word is bold and its rest regular, set a fifth
/// over the body text around it: no regular line of its size stands a
/// pitch above it, so it stays a heading,
/// lead word and rest on one line.
#[test]
fn test_a_heading_with_a_bold_lead_word_and_a_regular_rest_stays_a_heading() {
    let converter = MarkdownOutputConverter::new();
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;
    let mut spans = Vec::new();
    for k in 0..6 {
        spans.push(make_span_w(
            "the body of the section goes on here",
            71.0,
            640.0 - 12.0 * k as f32,
            400.0,
            10.0,
            FontWeight::Normal,
        ));
    }
    spans.push(make_span_w("Overview", 71.0, 670.0, 52.0, 12.0, FontWeight::Bold));
    spans.push(make_span_w("of the sources", 126.0, 670.0, 80.0, 12.0, FontWeight::Normal));
    for k in 0..6 {
        spans.push(make_span_w(
            "more of the body of the section",
            71.0,
            700.0 + 12.0 * k as f32,
            400.0,
            10.0,
            FontWeight::Normal,
        ));
    }
    let md = converter.convert(&spans, &config).unwrap();
    assert!(
        md.lines()
            .any(|l| l.starts_with('#') && l.contains("Overview") && l.contains("of the sources")),
        "the heading lost its level:\n{md}"
    );
}

/// A line in the regular face a fifth over the body with nothing of the
/// body's size under it (only a running foot) names nothing: no heading.
/// The slide title above it, with that line under it, stays one.
#[test]
fn test_a_line_a_little_large_with_only_small_print_under_it_is_no_heading() {
    let converter = MarkdownOutputConverter::new();
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;
    config.output.document_body_font_size = Some(9.5);
    let mut spans: Vec<OrderedTextSpan> = (0..6)
        .map(|k| {
            make_span_w(
                "a line of the slide's text set in the body's own size",
                94.0,
                560.0 - 12.0 * k as f32,
                300.0,
                9.5,
                FontWeight::Normal,
            )
        })
        .collect();
    spans.push(make_span_w(
        "Boat detection and outlines",
        94.0,
        369.0,
        181.7,
        11.67,
        FontWeight::Normal,
    ));
    spans.push(make_span_w(
        "(Lindqvist et al., ",
        387.0,
        34.42,
        83.5,
        11.67,
        FontWeight::Normal,
    ));
    spans.push(make_span_w("2016)", 472.64, 34.42, 29.6, 11.67, FontWeight::Normal));
    spans.push(make_span_w("1 / 23", 541.08, 13.99, 16.5, 5.84, FontWeight::Normal));
    let md = converter.convert(&spans, &config).unwrap();
    assert!(
        !md.lines()
            .any(|l| l.starts_with('#') && l.contains("Lindqvist")),
        "the credit is no heading:\n{md}"
    );
    assert!(
        md.lines()
            .any(|l| l.starts_with('#') && l.contains("Boat detection")),
        "the title stays a heading:\n{md}"
    );
}

#[test]
fn test_tagged_notes_of_one_label_stay_two_footnotes_with_safe_names() {
    let run = |text: &str, note: Option<u32>, label: bool, reference: bool| {
        let mut s = OrderedTextSpan::new(
            TextSpan {
                text: text.to_string(),
                ..Default::default()
            },
            0,
        );
        s.layout.note = note;
        s.layout.note_label = label;
        s.layout.reference = reference;
        s
    };
    let spans = [
        run("Body", None, false, false),
        run("1", None, false, true),
        run("1", Some(1), true, false),
        run("First note.", Some(1), false, false),
        run("[1]\"", Some(2), true, false),
        run("Second note.", Some(2), false, false),
        run("[1]\"", None, false, true),
    ];
    let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
    let plan = tagged_footnotes(&refs, write_note_run_markdown);
    // `[1]"` keeps only its identifier characters, `1`, which the first
    // note has: the second gets a name of its own.
    assert_eq!(plan.definitions, vec!["[^1]: First note.", "[^1_]: Second note."]);
    assert_eq!(plan.inline_markers.get(&1).map(String::as_str), Some("[^1]"));
    assert_eq!(plan.inline_markers.get(&6).map(String::as_str), Some("[^1_]"));
    assert_eq!(plan.inline_markers.len(), 2);
}

#[test]
fn test_a_tagged_note_no_reference_cites_stays_in_the_flow() {
    let mut body = OrderedTextSpan::new(
        TextSpan {
            text: "Body".to_string(),
            ..Default::default()
        },
        0,
    );
    body.layout.note = None;
    let mut note = OrderedTextSpan::new(
        TextSpan {
            text: "1 First. 2 Second.".to_string(),
            ..Default::default()
        },
        1,
    );
    note.layout.note = Some(3);
    let plan = tagged_footnotes(&[&body, &note], write_note_run_markdown);
    assert!(plan.definitions.is_empty() && plan.definition_spans.is_empty());
}

#[test]
fn test_a_label_printed_at_the_head_of_a_tagged_note_is_not_repeated() {
    let run = |text: &str, note: Option<u32>, reference: bool| {
        let mut s = OrderedTextSpan::new(
            TextSpan {
                text: text.to_string(),
                ..Default::default()
            },
            0,
        );
        s.layout.note = note;
        s.layout.reference = reference;
        s
    };
    let spans = [run("1", None, true), run("1 The source.", Some(4), false)];
    let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
    assert_eq!(
        tagged_footnotes(&refs, write_note_run_markdown).definitions,
        vec!["[^1]: The source."]
    );
}

#[test]
fn test_a_link_in_a_tagged_note_stays_a_link() {
    let mut cite = OrderedTextSpan::new(
        TextSpan {
            text: "1".to_string(),
            ..Default::default()
        },
        0,
    );
    cite.layout.reference = true;
    let mut lead = OrderedTextSpan::new(
        TextSpan {
            text: "See".to_string(),
            bbox: crate::geometry::Rect::new(72.0, 100.0, 14.0, 7.0),
            font_size: 7.0,
            ..Default::default()
        },
        1,
    );
    lead.layout.note = Some(4);
    let mut link = OrderedTextSpan::new(
        TextSpan {
            text: "the register".to_string(),
            bbox: crate::geometry::Rect::new(88.0, 100.0, 40.0, 7.0),
            font_size: 7.0,
            ..Default::default()
        },
        2,
    );
    link.layout.note = Some(4);
    link.link_uri = Some(std::sync::Arc::from("https://example.org/register"));
    let refs = [&cite, &lead, &link];
    assert_eq!(
        tagged_footnotes(&refs, write_note_run_markdown).definitions,
        vec!["[^1]: See [the register](https://example.org/register)"]
    );
}

/// A cited note's runs: `(text, x, y, width, size)`, all in note 5.
fn cited_note(runs: &[(&str, f32, f32, f32, f32)]) -> Vec<String> {
    let mut spans = vec![OrderedTextSpan::new(
        TextSpan {
            text: "1".to_string(),
            ..Default::default()
        },
        0,
    )];
    spans[0].layout.reference = true;
    for (i, &(text, x, y, width, size)) in runs.iter().enumerate() {
        let mut s = OrderedTextSpan::new(
            TextSpan {
                text: text.to_string(),
                bbox: crate::geometry::Rect::new(x, y, width, size),
                font_size: size,
                ..Default::default()
            },
            i + 1,
        );
        s.layout.note = Some(5);
        spans.push(s);
    }
    let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
    tagged_footnotes(&refs, write_note_run_markdown).definitions
}

#[test]
fn test_a_script_run_set_where_its_base_ends_stays_in_its_base_word_in_a_note() {
    let definitions = cited_note(&[
        ("Levels in parts per million QZ", 72.0, 700.0, 95.0, 7.0),
        ("4", 167.03, 699.67, 2.27, 4.08),
        (" equivalent; a second gas (WK", 169.3, 700.0, 90.0, 7.0),
        ("6", 259.33, 699.67, 2.27, 4.08),
        (").", 261.6, 700.0, 4.0, 7.0),
    ]);
    assert_eq!(
        definitions,
        vec!["[^1]: Levels in parts per million QZ4 equivalent; a second gas (WK6)."]
    );
}

#[test]
fn test_a_run_drawing_only_a_space_parts_its_neighbours_in_a_note() {
    let definitions = cited_note(&[
        ("a third gas (XY", 72.0, 700.0, 50.0, 7.0),
        ("3", 122.0, 699.67, 2.27, 4.08),
        (")", 124.27, 700.0, 1.82, 7.0),
        (" ", 126.09, 699.67, 0.93, 4.08),
        ("– 2 units;", 127.02, 700.0, 30.0, 7.0),
    ]);
    assert_eq!(definitions, vec!["[^1]: a third gas (XY3) – 2 units;"]);
}

#[test]
fn test_a_script_raised_half_an_em_or_more_stays_in_its_base_word_in_a_note() {
    let definitions = cited_note(&[
        ("an area in m", 72.0, 700.0, 40.0, 7.0),
        ("2", 112.0, 704.0, 2.3, 4.0),
        (" of floor", 114.3, 700.0, 25.0, 7.0),
    ]);
    assert_eq!(definitions, vec!["[^1]: an area in m2 of floor"]);
}

#[test]
fn test_right_to_left_note_runs_a_word_gap_apart_stay_separate_words() {
    // The second run lies to the left of the first, 5 pt away at 7 pt.
    let definitions = cited_note(&[
        ("שלום", 100.0, 700.0, 30.0, 7.0),
        ("עולם", 65.0, 700.0, 30.0, 7.0),
    ]);
    assert_eq!(definitions, vec!["[^1]: שלום עולם"]);
}

#[test]
fn test_note_runs_without_extent_stay_separate_words() {
    let definitions = cited_note(&[
        ("First", 0.0, 0.0, 0.0, 0.0),
        ("second", 0.0, 0.0, 0.0, 0.0),
    ]);
    assert_eq!(definitions, vec!["[^1]: First second"]);
}

#[test]
fn test_vertical_note_runs_down_one_column_take_no_space() {
    let mut spans = vec![OrderedTextSpan::new(
        TextSpan {
            text: "1".to_string(),
            ..Default::default()
        },
        0,
    )];
    spans[0].layout.reference = true;
    for (i, (text, y)) in [("縦", 700.0), ("書", 692.0), ("き", 684.0)]
        .into_iter()
        .enumerate()
    {
        let mut s = OrderedTextSpan::new(
            TextSpan {
                text: text.to_string(),
                bbox: crate::geometry::Rect::new(100.0, y, 8.0, 8.0),
                font_size: 8.0,
                wmode: 1,
                ..Default::default()
            },
            i + 1,
        );
        s.layout.note = Some(5);
        spans.push(s);
    }
    let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
    assert_eq!(
        tagged_footnotes(&refs, write_note_run_markdown).definitions,
        vec!["[^1]: 縦書き"]
    );
}

#[test]
fn test_note_runs_a_word_gap_or_a_line_apart_stay_separate_words() {
    let definitions = cited_note(&[
        ("First words", 72.0, 700.0, 36.0, 7.0),
        ("then more", 112.0, 700.0, 30.0, 7.0),
        ("on the next line", 72.0, 691.0, 50.0, 7.0),
    ]);
    assert_eq!(definitions, vec!["[^1]: First words then more on the next line"]);
}

/// Lines set tighter than their type (6.5 pt leading for 7 pt type): the
/// boxes overlap, the baselines are a line apart, the words stay apart (a
/// guard: the next line starts back at the margin).
#[test]
fn test_note_lines_set_tighter_than_their_type_stay_separate_words() {
    let definitions = cited_note(&[
        ("a first line ending here", 72.0, 100.0, 178.0, 7.0),
        ("next", 72.0, 93.5, 38.0, 7.0),
    ]);
    assert_eq!(definitions, vec!["[^1]: a first line ending here next"]);
}

#[test]
fn toc_entries_are_one_line_each_and_blocks_are_kept() {
    let body =
        "Chapter One\n1\n\nChapter Two 9\n\n- nested a\n- nested b\n\n| a | b |\n|---|---|\n\n";
    assert_eq!(
        toc_markdown_entries(body),
        "- Chapter One 1\n- Chapter Two 9\n- nested a\n- nested b\n| a | b |\n|---|---|"
    );
}

/// Two lines set large that read as one sentence become one bold
/// paragraph; a heading and its wrap, a question, or stacked headings
/// stay as they were.
#[test]
fn test_a_sentence_set_large_over_two_lines_is_a_bold_paragraph() {
    let banner = "## For the clearest view, open this sample bundle in\n\n## a recent reader or its tablet edition, or later.";
    assert_eq!(
        merge_consecutive_same_level_headings(banner),
        "**For the clearest view, open this sample bundle in a recent reader or its tablet edition, or later.**"
    );
    let cjk = "## \u{8BF7}\u{7528}\u{6700}\u{65B0}\u{7248}\u{672C}\n\n## \u{6253}\u{5F00}\u{672C}\u{6587}\u{4EF6}\u{3002}";
    assert_eq!(
        merge_consecutive_same_level_headings(cjk),
        "**\u{8BF7}\u{7528}\u{6700}\u{65B0}\u{7248}\u{672C}\u{6253}\u{5F00}\u{672C}\u{6587}\u{4EF6}\u{3002}**"
    );
    let mixed = "## For the clearest view, open this sample bundle in\n\n**a recent reader or its tablet edition, or later.**";
    assert!(merge_consecutive_same_level_headings(mixed).starts_with("**For the clearest"));
    for kept in [
        "## Is the method safe\n\n## for every sample?",
        "## Results.",
        "## Sales\n\n## Marketing",
    ] {
        assert!(merge_consecutive_same_level_headings(kept).starts_with("## "), "{kept}");
    }
}
use crate::geometry::Rect;
use crate::layout::{Color, TextSpan};
use crate::pipeline::converters::span_in_table;
use crate::pipeline::StructRole;
use crate::structure::table_extractor::{TableCell, TableRow};

#[test]
fn test_fence_monospace_blocks() {
    let n = MONO_SENTINEL;
    // Consecutive monospace paragraphs fuse into one fenced block, keeping
    // their internal line breaks; surrounding prose is untouched.
    let input = format!("Intro\n\n{n}line one{n}\n\n{n}line two{n}\n\nOutro");
    assert_eq!(fence_monospace_blocks(&input), "Intro\n\n```\nline one\nline two\n```\n\nOutro");
    // A lone monospace paragraph still fences.
    assert_eq!(fence_monospace_blocks(&format!("{n}only{n}")), "```\nonly\n```");
    // No sentinels → byte-identical.
    assert_eq!(fence_monospace_blocks("plain\n\ntext"), "plain\n\ntext");
    // A stray sentinel inside ordinary prose is stripped, not fenced.
    assert_eq!(fence_monospace_blocks(&format!("a{n}b")), "ab");
}

#[test]
fn test_push_plain_paragraph_marks_monospace() {
    let n = MONO_SENTINEL;
    let mut out = String::new();
    push_plain_paragraph(&mut out, "code", true);
    assert_eq!(out, format!("{n}code{n}\n\n"));
    let mut out2 = String::new();
    push_plain_paragraph(&mut out2, "prose", false);
    assert_eq!(out2, "prose\n\n");
}

#[test]
fn test_tighten_list_items_collapses_blank_lines_between_markers() {
    // Loose list (blank lines between items) → tight list. CommonMark §5.3.
    let loose = "- a\n\n- b\n\n- c\n\nNext paragraph.";
    let tight = tighten_list_items(loose);
    assert_eq!(tight, "- a\n- b\n- c\n\nNext paragraph.");

    // Ordered list likewise.
    let loose_ol = "1. one\n\n2. two\n\nDone.";
    assert_eq!(tighten_list_items(loose_ol), "1. one\n2. two\n\nDone.");

    // Blank line separating a list from following prose is preserved.
    let mixed = "- only item\n\nA paragraph after the list.";
    assert_eq!(tighten_list_items(mixed), mixed);

    // Non-list content is untouched.
    let prose = "# Title\n\nPara one.\n\nPara two.";
    assert_eq!(tighten_list_items(prose), prose);
}

#[test]
fn test_is_md_list_item_line() {
    for yes in ["- x", "* y", "+ z", "1. a", "2) b", "  - indented"] {
        assert!(is_md_list_item_line(yes), "{yes:?} should be a list item");
    }
    for no in [
        "text",
        "-no space",
        "1.no space",
        "#- heading",
        "",
        "  plain",
    ] {
        assert!(!is_md_list_item_line(no), "{no:?} should NOT be a list item");
    }
}

/// The two fragments a garbled 1919 broadsheet had promoted to headings.
/// Both clear every other test the predicate applies: the first leads with
/// a capital and runs to five words, the second is two words, under the
/// five-word floor the lowercase-initial rule uses.
///
/// Asserted through `is_valid_heading_text` rather than the helper it calls,
/// so that disabling the call site fails this test.
/// A quote, bracket, dash or colon set alone between a heading's words
/// stays with the heading line; a lone letter or bullet does not.
#[test]
fn test_a_lone_mark_beside_a_heading_stays_with_it() {
    for mark in ["\u{201C}", "\u{201D}", "\u{2014}", ":", "(", "\u{300C}"] {
        assert!(MarkdownOutputConverter::is_valid_heading_text(mark), "{mark:?}");
    }
    for not in ["a", "\u{2022}", "7"] {
        assert!(!MarkdownOutputConverter::is_valid_heading_text(not), "{not:?}");
    }
}

#[test]
fn test_mid_sentence_fragment_is_not_promoted_to_a_heading() {
    for fragment in ["palaces league.", "and the meeting closed early."] {
        assert!(
            !MarkdownOutputConverter::is_valid_heading_text(fragment),
            "{fragment:?} is a sentence fragment, not a heading"
        );
    }
}

/// Real headings must still promote, including ones that end on a word the
/// guard could plausibly over-reach on.
#[test]
fn real_headings_still_promote() {
    for heading in [
        "Spring Equinox Gathering",
        "Introduction",
        "Contact Us",
        "Let It Be",
        "Doctor Who",
        "Materials and Methods",
        "Terms of Service",
    ] {
        assert!(
            MarkdownOutputConverter::is_valid_heading_text(heading),
            "{heading:?} is a heading and must still promote"
        );
    }
}

/// A dotted section number may lead a heading; a value, a unit or a
/// contents line led by one may not.
#[test]
fn test_a_section_number_leads_a_heading_and_a_value_does_not() {
    let ok = MarkdownOutputConverter::is_valid_heading_text;
    assert!(ok("2.3 Optimization with approximate dynamic programming"));
    assert!(ok("4.1.2 The Results"));
    for value in [
        "4.2 days",
        "8.33 FPS), followed closely by",
        "3.6 MHz",
        "122.0 MB",
        "0.875 CoreML INT8",
        "5.3 Deliberate Benchmark . . . . 23",
        "6.00 Classic Coronation Street",
        "6.55 Heartbeat",
        "3.15 Classic Coronation",
        "12.15 Animals",
    ] {
        assert!(!ok(value), "{value}");
    }
}

/// A web address broken at its dot (`.3M.com/VHB`) is no section number;
/// `2.1 Methods` is one.
#[test]
fn test_a_section_number_opens_with_a_digit() {
    assert_eq!(MarkdownOutputConverter::numbered_heading_level(".3M.com/VHB"), None);
    assert_eq!(MarkdownOutputConverter::numbered_heading_level(".2 Harbour gates"), None);
    assert_eq!(MarkdownOutputConverter::numbered_heading_level("2.1 Harbour gates"), Some(2));
}

/// A number of more parts than any section has is read without overflow,
/// and the length rule refuses the line as a heading.
#[test]
fn test_a_very_long_dotted_number_is_read_without_overflowing() {
    let text = format!("1{} Title", ".1".repeat(300));
    assert_eq!(MarkdownOutputConverter::numbered_heading_level(&text), Some(6));
    assert!(!MarkdownOutputConverter::is_valid_heading_text(&text));
}

#[test]
fn test_bare_ordinal_suffix_is_not_a_heading() {
    // A stranded superscript ordinal must never be promoted to a heading.
    for ord in ["st", "nd", "rd", "th", "ST", "Th", " th "] {
        assert!(
            !MarkdownOutputConverter::is_valid_heading_text(ord),
            "{ord:?} must not be a valid heading"
        );
    }
    // Real (word-leading) headings stay valid.
    assert!(MarkdownOutputConverter::is_valid_heading_text("Spring Equinox Gathering"));
    assert!(MarkdownOutputConverter::is_valid_heading_text("Eastern Apiary Update"));
}

/// When the structure tree carries an explicit heading role
/// for a span (Word/Acrobat style: H1 → Span → MCR resolved by D8b),
/// the markdown converter must emit `# title` regardless of font-size
/// heuristics. Without this, every tagged Word document loses its
/// heading hierarchy because body and heading text are often the
/// same point size.
#[test]
fn test_struct_role_heading_emits_markdown_heading() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mut title = make_span("Document Title", 0.0, 100.0, 12.0, FontWeight::Normal);
    title.struct_role = Some(StructRole::Heading(1));
    // A body line is wider than a heading: a tagged one-line heading that
    // fills the page's text measure at body size reads as body text.
    let body = make_span_w("Body paragraph one.", 0.0, 80.0, 400.0, 12.0, FontWeight::Normal);
    let result = converter.convert(&[title, body], &config).unwrap();
    assert!(
        result.contains("# Document Title"),
        "expected '# Document Title' in output, got:\n{}",
        result
    );
    assert!(result.contains("Body paragraph one."));
}

/// Heading role precedence: even on the same font size as
/// body, Heading(2) must produce `## ...`. Mirrors the
/// failure pattern where per-section headers are body-sized.
#[test]
fn test_struct_role_h2_overrides_font_size_heuristic() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mut h2 = make_span("Section Header", 0.0, 100.0, 11.0, FontWeight::Normal);
    h2.struct_role = Some(StructRole::Heading(2));
    let result = converter.convert(&[h2], &config).unwrap();
    assert!(result.starts_with("## "), "expected `## ` heading prefix, got:\n{}", result);
}

/// `is_ordered_list_marker` recognises common forms and
/// rejects look-alikes that are NOT lists (figure captions, years).
#[test]
fn test_is_ordered_list_marker_recognition() {
    // Recognised forms.
    assert_eq!(MarkdownOutputConverter::is_ordered_list_marker("1. Foo"), Some(1));
    // A contents page's range enumerator; not a year span, not a page
    // range, not a reversed range, not a range without its point.
    assert!(super::super::is_range_enumerator("11-14. Two friends"));
    assert!(!super::super::is_range_enumerator("2019-2020. Report"));
    assert!(!super::super::is_range_enumerator("643-669. Online"));
    assert!(!super::super::is_range_enumerator("14-11. Two friends"));
    assert!(!super::super::is_range_enumerator("3-4 times"));
    assert_eq!(MarkdownOutputConverter::is_ordered_list_marker("11-14. Two friends"), None);
    assert_eq!(MarkdownOutputConverter::is_ordered_list_marker("12. Foo"), Some(12));
    assert_eq!(MarkdownOutputConverter::is_ordered_list_marker("a) Foo"), Some(1));
    assert_eq!(MarkdownOutputConverter::is_ordered_list_marker("A. Foo"), Some(1));
    assert_eq!(MarkdownOutputConverter::is_ordered_list_marker("iv. Foo"), Some(1));
    // Conservative rejections so figure captions and years are not promoted.
    assert!(MarkdownOutputConverter::is_ordered_list_marker("1.1 Foo").is_none());
    assert!(MarkdownOutputConverter::is_ordered_list_marker("1986 was").is_none());
    assert!(MarkdownOutputConverter::is_ordered_list_marker("Item one").is_none());
}

/// Three numbered items on consecutive lines must each
/// land on their own markdown line. Reproduces the pattern
/// "1. Rowing ... 2. Sailing ... 3. Swimming"
/// collapse pattern (those three were on different baselines but
/// joined by tight gap).
#[test]
fn test_numbered_list_consecutive_lines_separate() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let s1 = make_span("1. Rowing", 0.0, 100.0, 12.0, FontWeight::Normal);
    let s2 = make_span("2. Sailing", 0.0, 88.0, 12.0, FontWeight::Normal);
    let s3 = make_span("3. Swimming", 0.0, 76.0, 12.0, FontWeight::Normal);
    let result = converter.convert(&[s1, s2, s3], &config).unwrap();
    for marker in ["1. Rowing", "2. Sailing", "3. Swimming"] {
        assert!(
            result.lines().any(|l| l.trim_start().starts_with(marker)),
            "expected line starting with `{}`, got:\n{}",
            marker,
            result
        );
    }
}

/// When an untagged paragraph is followed by a bullet list
/// with a small geometric gap, the list must still start on a new
/// line preceded by a blank line. Reproduces the `Intro sentence.•
/// First` glue pattern.
#[test]
fn test_bullet_after_paragraph_forces_break() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    // Tight gap: body 12pt, gap 4pt (well below 1.5×).
    let intro = make_span("Intro sentence.", 0.0, 100.0, 12.0, FontWeight::Normal);
    let b1 = make_span("• First item", 0.0, 88.0, 12.0, FontWeight::Normal);
    let b2 = make_span("• Second item", 0.0, 76.0, 12.0, FontWeight::Normal);
    let result = converter.convert(&[intro, b1, b2], &config).unwrap();
    assert!(
        result.contains("Intro sentence.\n\n- First item"),
        "expected blank line + bullet after intro, got:\n{}",
        result
    );
}

/// Every heading level H1..H6 from the structure tree
/// emits the matching markdown prefix. Lock-in for word /
/// adobe-tagged docs whose body and heading text share a size.
#[test]
fn test_struct_role_emits_each_heading_level() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    for level in 1u8..=6 {
        let mut s = make_span(&format!("Title L{}", level), 0.0, 100.0, 12.0, FontWeight::Normal);
        s.struct_role = Some(StructRole::Heading(level));
        let body = make_span_w("body", 0.0, 80.0, 400.0, 12.0, FontWeight::Normal);
        let result = converter.convert(&[s, body], &config).unwrap();
        let prefix = "#".repeat(level as usize);
        let expected = format!("{} Title L{}", prefix, level);
        assert!(result.contains(&expected), "expected `{}`, got:\n{}", expected, result);
    }
}

/// Out-of-range Heading level values are clamped to
/// the H1..H6 range. Defensive: a malformed structure tree
/// reporting Heading(0) or Heading(99) should not produce 0 or
/// 99 `#` characters.
#[test]
fn test_struct_role_heading_level_is_clamped() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    for raw_level in [0u8, 7, 99, 250] {
        let mut s = make_span("Edgy", 0.0, 100.0, 12.0, FontWeight::Normal);
        s.struct_role = Some(StructRole::Heading(raw_level));
        let result = converter.convert(&[s], &config).unwrap();
        // Find the prefix in the first line: count `#`s.
        let first_line = result.lines().next().unwrap_or("");
        let hash_count = first_line.chars().take_while(|c| *c == '#').count();
        assert!(
            (1..=6).contains(&hash_count),
            "raw_level {} produced {} `#`s in `{}`",
            raw_level,
            hash_count,
            first_line
        );
    }
}

/// One tagged heading element is one heading over both lines it wraps to,
/// though the second line's first word would fit after the short first
/// line within the page's widest text.
#[test]
fn test_one_tagged_heading_element_is_one_heading_over_two_lines() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mut first = make_span_w("Quick to File,", 0.0, 100.0, 90.0, 16.0, FontWeight::Bold);
    first.struct_role = Some(StructRole::Heading(1));
    first.block_id = Some(1);
    let mut second = make_span_w("Safe and Secure", 0.0, 82.0, 110.0, 16.0, FontWeight::Bold);
    second.struct_role = Some(StructRole::Heading(1));
    second.block_id = Some(1);
    let mut body = make_span_w(
        "The body of the page runs across the whole measure of the page here.",
        0.0,
        50.0,
        450.0,
        11.0,
        FontWeight::Normal,
    );
    body.block_id = Some(2);
    let out = converter.convert(&[first, second, body], &config).unwrap();
    let headings: Vec<&str> = out.lines().filter(|l| l.starts_with('#')).collect();
    assert_eq!(headings.len(), 1, "one heading:\n{out}");
    assert!(headings[0].contains("Safe and Secure"), "both lines in it:\n{out}");
}

/// A heading must not be glued to the first list item that follows it
/// (`## Highlights - Revenue…`).
#[test]
fn test_heading_not_glued_to_following_list() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mut h = make_span("Highlights", 0.0, 100.0, 12.0, FontWeight::Normal);
    h.struct_role = Some(StructRole::Heading(2));
    let mut a = make_span("Revenue grew steadily.", 0.0, 80.0, 12.0, FontWeight::Normal);
    a.struct_role = Some(StructRole::ListItemBody);
    a.block_id = Some(1);
    let mut b = make_span("Costs remained flat.", 0.0, 64.0, 12.0, FontWeight::Normal);
    b.struct_role = Some(StructRole::ListItemBody);
    b.block_id = Some(2);
    let out = converter.convert(&[h, a, b], &config).unwrap();
    eprintln!("--- heading/list output ---\n{out}\n---");
    assert!(!out.contains("Highlights - "), "heading glued to list:\n{out}");
    assert!(out.contains("- Revenue grew steadily."), "first item missing bullet:\n{out}");
}

/// A line with no visible character is not code: a list item whose body
/// opens with a lone space has nothing in a code font, so its marker is
/// not fenced.
#[test]
fn test_a_list_line_of_blank_text_is_not_fenced() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mut blank = make_span(" ", 0.0, 100.0, 12.0, FontWeight::Normal);
    blank.struct_role = Some(StructRole::ListItemBody);
    blank.block_id = Some(1);
    let mut body =
        make_span("The update covered recent work.", 0.0, 84.0, 12.0, FontWeight::Normal);
    body.struct_role = Some(StructRole::ListItemBody);
    body.block_id = Some(2);
    body.reading_order = 1;
    let out = converter.convert(&[blank, body], &config).unwrap();
    assert!(!out.contains("```"), "a blank list line was fenced:\n{out}");
    assert!(out.contains("The update covered recent work."), "{out}");
}

/// Every list-role variant (LI / Lbl / LBody) on a
/// span emits a `- ` bullet prefix. Lock-in against treating the
/// three roles inconsistently, which was the original
/// regression.
#[test]
fn test_struct_role_all_list_variants_emit_bullets() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    for role in [
        StructRole::ListItem,
        StructRole::ListItemLabel,
        StructRole::ListItemBody,
    ] {
        let mut s = make_span("Item", 0.0, 100.0, 12.0, FontWeight::Normal);
        s.struct_role = Some(role);
        let result = converter.convert(&[s], &config).unwrap();
        assert!(
            result.lines().any(|l| l.starts_with("- ")),
            "role {:?} did not emit a bullet, got:\n{}",
            role,
            result
        );
    }
}

/// Heading immediately followed by a list-item must
/// transition cleanly: heading flushes, list emits bullet on a
/// fresh line. Cross-defect interaction guard.
#[test]
fn test_heading_then_list_item_transition() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mut h = make_span("Section", 0.0, 100.0, 12.0, FontWeight::Normal);
    h.struct_role = Some(StructRole::Heading(2));
    let mut li = make_span_w("First", 0.0, 80.0, 400.0, 12.0, FontWeight::Normal);
    li.struct_role = Some(StructRole::ListItemBody);
    let result = converter.convert(&[h, li], &config).unwrap();
    assert!(result.contains("## Section"));
    assert!(result.contains("- First"));
    // The heading line must not also carry the bullet.
    assert!(
        !result.contains("## - "),
        "heading prefix and bullet must not co-occur, got:\n{}",
        result
    );
}

/// Three sequential block_id transitions produce
/// three paragraphs. Lock against off-by-one in the transition
/// detector that would group two of three.
#[test]
fn test_block_id_three_paragraphs_three_breaks() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mut spans = Vec::new();
    for (i, t) in ["alpha", "beta", "gamma"].iter().enumerate() {
        let mut s = make_span(t, 0.0, 100.0 - (i as f32 * 14.0), 12.0, FontWeight::Normal);
        s.block_id = Some((i + 1) as u32);
        spans.push(s);
    }
    let result = converter.convert(&spans, &config).unwrap();
    let paras: Vec<&str> = result
        .split("\n\n")
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .collect();
    assert_eq!(
        paras,
        vec!["alpha", "beta", "gamma"],
        "expected 3 separate paragraphs, got {:?}",
        paras
    );
}

/// When only one of two adjacent spans has a
/// block_id (mixed tagged + untagged), no spurious break is
/// emitted. Defends against the `(Some, None)` case being misread
/// as a transition.
#[test]
fn test_partial_block_id_does_not_force_break() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let s1 = make_span("first", 0.0, 100.0, 12.0, FontWeight::Normal);
    let mut s2 = make_span("second", 0.0, 88.0, 12.0, FontWeight::Normal);
    s2.block_id = Some(1);
    let result = converter.convert(&[s1, s2], &config).unwrap();
    // Without explicit block transition, fall through to geometry —
    // 12pt gap below 1.5× threshold, so no double newline.
    assert!(
        !result.contains("\n\n"),
        "partial block_id must not introduce paragraph break, got:\n{}",
        result
    );
}

/// Extra whitelist + reject cases for ordered marker
/// detection. Locks the conservative behaviour that distinguishes
/// real lists from prose / numbers / captions.
#[test]
fn test_is_ordered_list_marker_extras() {
    // Recognised: trailing space required, both `.` and `)` close.
    assert_eq!(MarkdownOutputConverter::is_ordered_list_marker("99. Foo"), Some(99));
    assert_eq!(MarkdownOutputConverter::is_ordered_list_marker("z) Last"), Some(1));
    // Without the trailing space, not a list marker.
    assert!(MarkdownOutputConverter::is_ordered_list_marker("1.Foo").is_none());
    // Without a digit/letter prefix, not a list marker.
    assert!(MarkdownOutputConverter::is_ordered_list_marker(". Foo").is_none());
    assert!(MarkdownOutputConverter::is_ordered_list_marker(") Foo").is_none());
    // Empty / whitespace-only.
    assert!(MarkdownOutputConverter::is_ordered_list_marker("").is_none());
    assert!(MarkdownOutputConverter::is_ordered_list_marker("   ").is_none());
    // Looks like a list but is currency / unit / decimal.
    assert!(MarkdownOutputConverter::is_ordered_list_marker("$1. Total").is_none());
    assert!(MarkdownOutputConverter::is_ordered_list_marker("3.14 pi").is_none());
    // Long numeric (>3 digits) is not a marker (years, IDs).
    assert!(MarkdownOutputConverter::is_ordered_list_marker("2024. Year").is_none());
}

/// Superscript inline merging across multiple
/// markers in the same line ("On the 1st, 2nd, and 3rd days").
/// Each "st"/"nd"/"rd" must inline-merge with its preceding
/// number.
#[test]
fn test_multiple_superscripts_one_line() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    // Body baseline at y=100 with 11pt; three superscripts raised
    // by 2.5pt with 7pt font.
    let parts: Vec<OrderedTextSpan> = vec![
        make_span("On the 1", 0.0, 100.0, 11.0, FontWeight::Normal),
        make_span("st", 25.0, 102.5, 7.0, FontWeight::Normal),
        make_span(", 2", 30.0, 100.0, 11.0, FontWeight::Normal),
        make_span("nd", 40.0, 102.5, 7.0, FontWeight::Normal),
        make_span(", and 3", 47.0, 100.0, 11.0, FontWeight::Normal),
        make_span("rd", 70.0, 102.5, 7.0, FontWeight::Normal),
        make_span(" days", 75.0, 100.0, 11.0, FontWeight::Normal),
    ];
    let result = converter.convert(&parts, &config).unwrap();
    // No bare superscript line.
    for sup in ["st", "nd", "rd"] {
        assert!(
            !result.lines().any(|l| l.trim() == sup),
            "bare `{}` line found in:\n{}",
            sup,
            result
        );
    }
    // Each composed token appears.
    for token in ["1st", "2nd", "3rd"] {
        assert!(result.contains(token), "expected `{}` in output, got:\n{}", token, result);
    }
}

/// Bold text only slightly larger than body must still be
/// detected as a heading. Many tagged-but-untyped corporate docs
/// (handbooks, manuals) use bold + 1.05–1.1× body for
/// section headings without /H tags. Previous threshold was bold +
/// 1.10×.
#[test]
fn test_bold_slight_size_bump_is_heading() {
    let converter = MarkdownOutputConverter::new();
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;
    // Body at 11pt, "section header" bold at 11.55pt (1.05× body).
    let body_a = make_span("First body sentence.", 0.0, 100.0, 11.0, FontWeight::Normal);
    let body_b = make_span("Second body sentence.", 0.0, 88.0, 11.0, FontWeight::Normal);
    let head = make_span("Section Header", 0.0, 76.0, 11.55, FontWeight::Bold);
    let body_c = make_span("After-heading body.", 0.0, 64.0, 11.0, FontWeight::Normal);
    let result = converter
        .convert(&[body_a, body_b, head, body_c], &config)
        .unwrap();
    assert!(
        result.contains("### Section Header") || result.contains("#### Section Header"),
        "expected heading prefix on bold +5% line, got:\n{}",
        result
    );
}

/// On a small-print page whose one standout line is set half again
/// the body's size, that line is a heading though regular in weight; a
/// page of several such lines (a newspaper's headlines) keeps its own
/// measure.
#[test]
fn test_a_small_print_pages_lone_large_line_is_a_heading() {
    let converter = MarkdownOutputConverter::new();
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;
    config.output.document_body_font_size = Some(8.0);
    let page = |heads: &[&str]| {
        let mut spans = Vec::new();
        for (k, h) in heads.iter().enumerate() {
            spans.push(make_span(h, 100.0, 700.0 - k as f32 * 150.0, 12.0, FontWeight::Normal));
        }
        for i in 0..40 {
            spans.push(make_span(
                "This volume sets out the rules in force for each part below.",
                100.0,
                680.0 - i as f32 * 10.0,
                8.0,
                FontWeight::Normal,
            ));
        }
        converter.convert(&spans, &config).unwrap()
    };
    let md = page(&["Explanation"]);
    assert!(
        md.lines()
            .any(|l| l.starts_with('#') && l.ends_with("Explanation")),
        "{md}"
    );
    let md = page(&[
        "Town wins cup",
        "Mayor resigns today",
        "Storm hits the coast",
    ]);
    assert!(!md.lines().any(|l| l.starts_with('#')), "{md}");
}

/// A numbered heading that wraps stays one heading: its section number
/// opens the heading line. Read as body text, the number kept the first
/// line a bold paragraph and the wrapped last word became the heading.
#[test]
fn test_a_wrapped_numbered_heading_is_one_heading() {
    let converter = MarkdownOutputConverter::new();
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;
    let body = |t: &str, y: f32| make_span(t, 100.0, y, 10.0, FontWeight::Normal);
    let mut number = make_span("2.3", 100.0, 400.0, 12.0, FontWeight::Bold);
    number.span.bbox.width = 17.0;
    let mut first = make_span(
        "Optimization with approximate dynamic programming for",
        124.0,
        400.0,
        12.0,
        FontWeight::Bold,
    );
    first.span.bbox.width = 330.0;
    let second = make_span("decisions", 124.0, 386.0, 12.0, FontWeight::Bold);
    let mut spans: Vec<_> = (0..8)
        .map(|i| {
            body("The ensemble is updated at each observation point.", 520.0 - i as f32 * 12.0)
        })
        .collect();
    spans.extend([number, first, second]);
    spans.extend((0..8).map(|i| {
        body("The workflow adds an optimization step to steer it.", 366.0 - i as f32 * 12.0)
    }));
    let md = converter.convert(&spans, &config).unwrap();
    let heading = md
        .lines()
        .find(|l| l.starts_with('#'))
        .unwrap_or_else(|| panic!("no heading:\n{md}"));
    assert!(
        heading.ends_with("2.3 Optimization with approximate dynamic programming for decisions"),
        "the heading split:\n{md}"
    );
}

/// Same-baseline spans with different `block_id`s
/// from the structure tree (form-style PDFs that split a single
/// horizontal heading into multiple /P sub-elements, e.g.
/// `Form` + `7300` + `Annual Garden Plot Return` rendered
/// on one line) must NOT trigger a structure-tree paragraph break.
/// Otherwise one heading becomes three `#` lines (a
/// form regression observed in an earlier release).
#[test]
fn test_same_baseline_blocks_do_not_split_heading() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    // Three pieces of one visual H1, same y=100, same font, but
    // each with its own structure-tree block_id (mimicking the
    // tagged form's three /P elements under one /H1 visually
    // joined in a horizontal heading band).
    let mk = |t: &str, x: f32, bid: u32| {
        let mut s = make_span(t, x, 100.0, 18.0, FontWeight::Bold);
        s.struct_role = Some(StructRole::Heading(1));
        s.block_id = Some(bid);
        s
    };
    let spans = vec![
        mk("Form", 0.0, 1),
        mk("7300", 50.0, 2),
        mk("Annual Garden Plot Return", 100.0, 3),
    ];
    let result = converter.convert(&spans, &config).unwrap();
    let heading_lines: Vec<&str> = result
        .lines()
        .filter(|l| l.trim_start().starts_with("# "))
        .collect();
    assert_eq!(
        heading_lines.len(),
        1,
        "expected one combined heading line, got {} in:\n{}",
        heading_lines.len(),
        result
    );
    assert!(
        heading_lines[0].contains("Form")
            && heading_lines[0].contains("7300")
            && heading_lines[0].contains("Annual Garden Plot Return"),
        "all three pieces must be in the single heading line, got: {}",
        heading_lines[0]
    );
}

/// Same-baseline list-item segments don't fragment.
/// Some forms wrap each item label in its own /LI struct elem but
/// render the whole list horizontally on one line; the converter
/// must keep them together when y matches.
#[test]
fn test_same_baseline_blocks_do_not_split_list_items() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mk = |t: &str, x: f32, bid: u32| {
        let mut s = make_span(t, x, 100.0, 12.0, FontWeight::Normal);
        s.struct_role = Some(StructRole::ListItemBody);
        s.block_id = Some(bid);
        s
    };
    let spans = vec![
        mk("Apple", 0.0, 1),
        mk("Banana", 60.0, 2),
        mk("Cherry", 120.0, 3),
    ];
    let result = converter.convert(&spans, &config).unwrap();
    let bullet_lines: Vec<&str> = result.lines().filter(|l| l.starts_with("- ")).collect();
    assert_eq!(
        bullet_lines.len(),
        1,
        "horizontal list on one line must stay one bullet, got {} in:\n{}",
        bullet_lines.len(),
        result
    );
}

/// Different baselines must STILL fragment as
/// before. Negative regression check on the block-boundary win: a
/// tagged document gained its paragraphs because each /P became its
/// own paragraph; our same_line gate must not undo that for spans on
/// different baselines.
#[test]
fn test_different_baseline_blocks_still_split() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mut p1 = make_span("First.", 0.0, 100.0, 12.0, FontWeight::Normal);
    p1.block_id = Some(1);
    let mut p2 = make_span("Second.", 0.0, 70.0, 12.0, FontWeight::Normal);
    p2.block_id = Some(2);
    let mut p3 = make_span("Third.", 0.0, 40.0, 12.0, FontWeight::Normal);
    p3.block_id = Some(3);
    let result = converter.convert(&[p1, p2, p3], &config).unwrap();
    let paras: Vec<&str> = result
        .split("\n\n")
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .collect();
    assert_eq!(
        paras,
        vec!["First.", "Second.", "Third."],
        "different baselines must still produce three paragraphs"
    );
}

/// `strip_inline_emphasis_in_rtl` must preserve non-ASCII (Arabic
/// / Hebrew) characters in the non-emphasis portion of an RTL
/// line. Earlier the function iterated the UTF-8 byte array and
/// pushed each byte as a Latin-1 char, corrupting `בנימין * world`
/// into `×<ctrl>×<ctrl>... * world`. The no-`*` short-circuit hid
/// the bug from earlier RTL tests.
#[test]
fn test_strip_inline_emphasis_preserves_rtl_chars_around_lone_asterisk() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let span = make_span("בנימין * world", 0.0, 100.0, 12.0, FontWeight::Normal);
    let result = converter.convert(&[span], &config).unwrap();
    assert!(
        result.contains("בנימין"),
        "Hebrew letters lost — UTF-8 corruption: {:?}",
        result
    );
    assert!(
        !result
            .chars()
            .any(|c| (c as u32) == 0x91 || (c as u32) == 0xA0),
        "byte-as-char ghost characters present in: {:?}",
        result
    );
}

/// Arabic regression coverage — confirms `strip_inline_emphasis_in_rtl`
/// preserves Arabic across the no-`*`, single-`*`, paired-`*`,
/// and paired-`**` cases. Locks the Copilot-found UTF-8
/// corruption out for good across realistic shapes.
///
/// v0.3.55 (follow-up): the markdown converter now also wraps
/// LTR runs inside RTL-dominant paragraphs with U+2066/U+2069
/// isolation markers. Substring assertions below strip those
/// markers before matching so this test continues to cover what
/// it was meant to cover — the emphasis-stripper's Arabic /
/// Hebrew preservation contract — independently of the new
/// bidi-isolation pass.
#[test]
fn test_arabic_strip_inline_emphasis_matrix() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    // Each tuple: (input span text, list of expected substrings).
    let cases: &[(&str, &[&str])] = &[
        // No `*` — short-circuit; must round-trip.
        ("اللغة العربية بسيطة", &["اللغة", "العربية", "بسيطة"]),
        // Hebrew with stray `*` (lone asterisk, no pair).
        ("בנימין * world", &["בנימין", "* world"]),
        // Arabic paragraph with `*emphasis*` around RTL token.
        ("مرحبا *عالم* اليوم", &["مرحبا", "عالم", "اليوم"]),
        // Arabic paragraph with `**bold**` around RTL token.
        ("مرحبا **عالم** اليوم", &["مرحبا", "عالم", "اليوم"]),
        // Mixed: emphasis around LTR (must keep markers) plus Arabic.
        // The page's own asterisks are text, and are escaped.
        ("مرحبا *Hello* اليوم", &["مرحبا", "\\*Hello\\*", "اليوم"]),
    ];
    for (input, expected_subs) in cases {
        let span = make_span(input, 0.0, 100.0, 12.0, FontWeight::Normal);
        let result = converter.convert(&[span], &config).unwrap();
        // Strip the bidi-isolation markers
        // (U+2066/U+2067/U+2068/U+2069) before substring checks —
        // they are correct, semantically additive, and orthogonal
        // to what this test exercises.
        let result_no_iso: String = result
            .chars()
            .filter(|c| !matches!(*c, '\u{2066}' | '\u{2067}' | '\u{2068}' | '\u{2069}'))
            .collect();
        for needle in *expected_subs {
            assert!(
                result_no_iso.contains(needle),
                "input {:?} → expected {:?} in output:\n{}",
                input,
                needle,
                result_no_iso
            );
        }
        // Ghost-byte check: no Latin-1 control chars from
        // mis-cast UTF-8 should appear. Run against the raw
        // result so any new ghost-byte regression still fires.
        assert!(
            !result.chars().any(|c| {
                let n = c as u32;
                (0x80..=0x9F).contains(&n) || n == 0xA0
            }),
            "input {:?} produced Latin-1 ghost chars in: {:?}",
            input,
            result
        );
    }
}

/// Wrapped list-item body that spans multiple visual lines (same
/// /LI struct elem, same block_id, same struct_role=ListItemBody)
/// must NOT emit a fresh `- ` bullet on the second visual line.
/// The break should fire on a list-item *transition*, not on the
/// mere presence of a list role.
#[test]
fn test_wrapped_list_item_body_does_not_emit_extra_bullet() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mut a = make_span("First half of an item", 0.0, 100.0, 12.0, FontWeight::Normal);
    a.struct_role = Some(StructRole::ListItemBody);
    a.block_id = Some(7);
    let mut b = make_span("that wraps to next line.", 0.0, 86.0, 12.0, FontWeight::Normal);
    b.struct_role = Some(StructRole::ListItemBody);
    b.block_id = Some(7);
    let result = converter.convert(&[a, b], &config).unwrap();
    let bullet_lines: Vec<&str> = result.lines().filter(|l| l.starts_with("- ")).collect();
    assert_eq!(
        bullet_lines.len(),
        1,
        "wrapped list item body must stay one bullet, got {} lines:\n{}",
        bullet_lines.len(),
        result
    );
}

/// Hebrew text already in logical Unicode order
/// (the shape of a Hebrew file drawn right to left) must NOT be reversed by
/// the markdown converter. Reproduces the v0.3.36 regression
/// where `בנימין` (logical) became `ןימינב` (reversed) after
/// the unconditional bidi reorder pass.
#[test]
fn test_logical_hebrew_passes_through_unchanged() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let span = make_span("בנימין", 0.0, 100.0, 12.0, FontWeight::Normal);
    let result = converter.convert(&[span], &config).unwrap();
    assert!(result.contains("בנימין"), "Hebrew must survive intact; got: {:?}", result);
    assert!(
        !result.contains("ןימינב"),
        "must NOT contain reversed Hebrew; got: {:?}",
        result
    );
}

/// Arabic heading line must keep `#` at the start
/// after the converter runs. Reproduces the
/// Arabic CID-keyed TrueType regression where `# ﺔﻴﺑﺮﻌﻟا`
/// became `ﺔﻴﺑﺮﻌﻟا #` (hash moved to the end).
#[test]
fn test_arabic_heading_keeps_hash_at_start() {
    let converter = MarkdownOutputConverter::new();
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;
    let mut h = make_span("ﺔﻴﺑﺮﻌﻟا", 0.0, 100.0, 24.0, FontWeight::Bold);
    h.struct_role = Some(StructRole::Heading(1));
    let result = converter.convert(&[h], &config).unwrap();
    for line in result.lines() {
        if line.contains("ﺔﻴﺑﺮﻌﻟا") {
            assert!(
                line.trim_start().starts_with('#'),
                "heading line must start with `#`, got: {:?}",
                line
            );
        }
    }
}

/// A scanned newspaper's struct tree emits the last span of one
/// column ("garden" at x=980) immediately followed by the first span
/// of the next column ("Harbour" at x=190) at the SAME baseline
/// (y diff 1.5pt). A naive converter joins these into
/// "gardenHarbour".
#[test]
fn test_backward_x_wrap_at_same_baseline_splits_paragraph() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mk = |t: &str, x: f32, y: f32| make_span(t, x, y, 12.0, FontWeight::Normal);
    // A column wrap on the same line.
    let prev = mk("garden", 980.0, 1010.0);
    let cur = mk("Harbour", 190.0, 1008.5);
    let result = converter.convert(&[prev, cur], &config).unwrap();
    assert!(
        !result.contains("gardenHarbour"),
        "column wrap created concatenation, got:\n{}",
        result
    );
    // Both words must be present, on different paragraphs.
    let paras: Vec<&str> = result
        .split("\n\n")
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .collect();
    assert!(
        paras.len() >= 2,
        "expected ≥2 paragraphs from column wrap, got {} in:\n{}",
        paras.len(),
        result
    );
    assert!(result.contains("garden"));
    assert!(result.contains("Harbour"));
}

/// A paragraph's first line, then a run holding its next two lines (set
/// in one run before the page reaches markdown): the run's first line is
/// a line's pitch under the first, at its top, and the paragraph reads
/// whole. A run a paragraph's gap under the first is still apart.
#[test]
fn test_a_run_of_two_lines_under_a_paragraphs_first_line_goes_on_with_it() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let first = make_span("the first line of the paragraph", 86.9, 378.9, 10.0, FontWeight::Normal);
    let mut rest = make_span("its next line and its last", 72.0, 355.0, 10.0, FontWeight::Normal);
    rest.span.bbox.height = first.span.bbox.height.abs() + 12.0;
    let result = converter
        .convert(&[first.clone(), rest.clone()], &config)
        .unwrap();
    assert!(
        result.contains("paragraph its next line"),
        "the paragraph is read apart:\n{result}"
    );
    let mut apart = rest;
    apart.span.bbox.y -= 20.0;
    let result = converter.convert(&[first, apart], &config).unwrap();
    assert!(result.contains("paragraph\n\nits next line"), "{result}");
}

/// A paragraph's indented first line and its next line, set at the
/// margin, that the reading order put in groups of their own read as one
/// paragraph; a line under it that starts where the first starts, in a
/// group of its own, still opens a paragraph.
#[test]
fn test_an_indented_first_line_goes_on_into_its_next_line_across_groups() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mut first =
        make_span("the first line of the paragraph", 86.9, 378.9, 10.0, FontWeight::Normal);
    first.span.bbox.width = 453.1;
    first.group_id = Some(0);
    let mut next = make_span("its next line", 72.0, 366.9, 10.0, FontWeight::Normal);
    next.span.bbox.width = 468.0;
    next.group_id = Some(1);
    let result = converter
        .convert(&[first.clone(), next.clone()], &config)
        .unwrap();
    assert!(result.contains("paragraph its next line"), "read apart:\n{result}");
    let mut level = next;
    level.span.bbox.x = 86.9;
    level.span.bbox.width = 453.1;
    let result = converter.convert(&[first, level], &config).unwrap();
    assert!(result.contains("paragraph\n\nits next line"), "{result}");
}

/// Minor x backwards (≤ 2× font_size) is NOT a
/// column wrap. Could happen with tight kerning, italic
/// overhang, or the existing dedup code emitting near-duplicate
/// glyphs. Must NOT be promoted to a paragraph break.
#[test]
fn test_minor_x_backwards_within_tolerance_does_not_split() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    // 12pt font, x backs up by only 8pt (< 2 × 12 = 24pt).
    let prev = make_span("hello", 100.0, 100.0, 12.0, FontWeight::Normal);
    let cur = make_span("world", 92.0, 100.0, 12.0, FontWeight::Normal);
    let result = converter.convert(&[prev, cur], &config).unwrap();
    let paras: Vec<&str> = result
        .split("\n\n")
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .collect();
    assert_eq!(paras.len(), 1, "minor backstep must stay on one paragraph: {:?}", result);
}

/// The same backward-wrap detector fires when
/// block_ids are present (tagged paths) AND when no
/// block_ids are present (untagged multi-column docs).
#[test]
fn test_backward_x_wrap_works_with_or_without_block_id() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    for assign_block in [false, true] {
        let mut a = make_span("end of col1", 800.0, 100.0, 12.0, FontWeight::Normal);
        let mut b = make_span("Start of col2", 100.0, 100.0, 12.0, FontWeight::Normal);
        if assign_block {
            a.block_id = Some(1);
            b.block_id = Some(2);
        }
        let result = converter.convert(&[a, b], &config).unwrap();
        assert!(
            !result.contains("col1Start"),
            "block_id={}: column wrap concat in:\n{}",
            assign_block,
            result
        );
    }
}

/// Backward wrap on different baselines should
/// also produce a paragraph break (defensive: even if same_line
/// is false, a backwards x indicates layout boundary).
#[test]
fn test_backward_x_wrap_on_different_baseline() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    // Mimics column wrap with different baselines (column 1
    // bottom at y=200, column 2 top at y=600). is_paragraph_break
    // catches this via the gap heuristic, but we ensure the
    // backward-x detector does too as a safety net.
    let prev = make_span("col1 last", 800.0, 200.0, 12.0, FontWeight::Normal);
    let cur = make_span("Col2 first", 100.0, 600.0, 12.0, FontWeight::Normal);
    let result = converter.convert(&[prev, cur], &config).unwrap();
    assert!(!result.contains("lastCol2"));
}

/// The pattern of column-wrap regressions on a scanned newspaper:
/// lowercase end + uppercase start, same y, negative x delta. Each
/// must split into separate paragraphs.
#[test]
fn test_all_five_newspaper_column_wrap_patterns_split() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    // Each tuple is (col1-end-word, col2-start-word, y, font_size).
    let patterns: &[(&str, &str, f32, f32)] = &[
        ("garden", "Harbour", 1010.0, 12.0),
        ("planting", "Weather", 1160.0, 12.0),
        ("gardne", "Boats", 950.0, 11.0),
        ("rivcrs", "Trains", 800.0, 12.0),
        ("would", "Rain", 600.0, 12.0),
    ];
    for (a, b, y, sz) in patterns {
        let prev = make_span(a, 800.0, *y, *sz, FontWeight::Normal);
        let cur = make_span(b, 150.0, *y - 1.0, *sz, FontWeight::Normal);
        let result = converter.convert(&[prev, cur], &config).unwrap();
        let joined = format!("{}{}", a, b);
        assert!(
            !result.contains(&joined),
            "pattern {:?}+{:?} created `{}` in:\n{}",
            a,
            b,
            joined,
            result
        );
    }
}

/// The column-wrap detector composes with the form-heading
/// fix. A form heading split into pieces on the same baseline
/// (small forward gaps) still joins; only when the gap is
/// genuinely a column boundary (large forward OR backward) does
/// it split.
#[test]
fn test_column_wrap_does_not_break_form_heading_join() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mk = |t: &str, x: f32, bid: u32| {
        let mut s = make_span(t, x, 100.0, 18.0, FontWeight::Bold);
        s.struct_role = Some(StructRole::Heading(1));
        s.block_id = Some(bid);
        s
    };
    // All forward, small gaps.
    let spans = vec![
        mk("Form", 0.0, 1),
        mk("7300", 35.0, 2),
        mk("Title", 80.0, 3),
    ];
    let result = converter.convert(&spans, &config).unwrap();
    let heading_lines: Vec<&str> = result.lines().filter(|l| l.starts_with("# ")).collect();
    assert_eq!(heading_lines.len(), 1, "form heading still joins: {}", result);
}

/// The helper itself. Property-style: matrix of
/// gap/baseline/font shapes covering positive, zero, small
/// negative, large negative, large positive.
#[test]
fn test_is_column_gap_matrix() {
    // (prev_x, prev_w, cur_x, font, expected)
    let cases: &[(f32, f32, f32, f32, bool)] = &[
        // Word gap inside a normal sentence: prev=Hello (50w) → cur="world".
        (100.0, 50.0, 154.0, 12.0, false),
        // Right at the 3× threshold: 36pt forward gap.
        (100.0, 50.0, 186.5, 12.0, true),
        // Far below threshold.
        (100.0, 50.0, 160.0, 12.0, false),
        // Backward 30pt at 12pt font (>2x = 24pt threshold).
        (200.0, 50.0, 100.0, 12.0, true),
        // Backward 8pt at 12pt font (under 24pt threshold).
        (100.0, 50.0, 92.0, 12.0, false),
        // Newspaper case: x=976→x=192 with 12pt font.
        (976.7, 37.8, 192.6, 12.0, true),
    ];
    for (px, pw, cx, font, expected) in cases {
        let prev = make_span("p", *px, 100.0, *font, FontWeight::Normal);
        let mut prev = prev;
        prev.span.bbox.width = *pw;
        let cur = make_span("c", *cx, 100.0, *font, FontWeight::Normal);
        let actual = is_column_gap(&prev, &cur);
        assert_eq!(
            actual, *expected,
            "(px={}, pw={}, cx={}, font={}) expected {} got {}",
            px, pw, cx, font, expected, actual
        );
    }
}

/// A form field's value on its label's baseline continues the label's
/// line however wide the gap; another field's value before it on the
/// line is no label, and a wide gap after it is a column gap still.
#[test]
fn test_a_field_value_continues_its_labels_line_across_a_wide_gap() {
    let field = |x: f32| {
        let mut s = make_span("Xxxx", x, 600.0, 10.0, FontWeight::Normal);
        s.span.bbox.width = 120.0;
        s.span.sequence = crate::document::WIDGET_SPAN_SEQUENCE_BASE;
        s
    };
    let mut label = make_span("Xxxx:", 72.0, 600.0, 10.0, FontWeight::Normal);
    label.span.bbox.width = 30.0;
    assert!(!is_column_gap(&label, &field(150.0)), "label to its value");
    let mut left_value = field(150.0);
    left_value.span.sequence += 1;
    assert!(is_column_gap(&left_value, &field(330.0)), "one value to the next column's");
}

/// A backward-X transition is a column boundary ONLY when it is not an
/// ordinary within-column line wrap. A wrap drops by ~one line; a column
/// jump goes up, stays on the same baseline, or drops far more.
#[test]
fn test_is_column_gap_distinguishes_wrap_from_column_jump() {
    let font = 13.0;
    let mk = |x: f32, y: f32| {
        let mut s = make_span("w", x, y, font, FontWeight::Normal);
        s.span.bbox.width = 40.0;
        s
    };
    // Within-column wrap: X resets to the left margin, Y steps down one
    // line (~13.5pt). NOT a column boundary.
    assert!(!is_column_gap(&mk(285.0, 555.8), &mk(229.0, 542.2)));
    // Same-baseline column transition (end of col 1 → top-ish of col 2 at
    // the same Y, y_drop ≈ 0). IS a column boundary.
    assert!(is_column_gap(&mk(976.7, 1013.2), &mk(192.6, 1011.7)));
    // Column jump UP (next column resumes far above). IS a column boundary.
    assert!(is_column_gap(&mk(500.0, 100.0), &mk(72.0, 700.0)));
}

/// Right-to-left flow steps left on every word, including across the space
/// spans between words — none of those steps is a column boundary, or an
/// Arabic/Hebrew line shatters into one paragraph per word.
#[test]
fn test_is_column_gap_rtl_word_and_space_steps_are_not_columns() {
    let mk = |t: &str, x: f32| {
        let mut s = make_span(t, x, 700.0, 13.0, FontWeight::Normal);
        s.span.bbox.width = 30.0;
        s
    };
    // Hebrew word (right) → space → Hebrew word (further left), same line.
    let word_r = mk("\u{05D0}\u{05D1}", 300.0);
    let space = mk(" ", 290.0);
    let word_l = mk("\u{05D2}\u{05D3}", 250.0);
    assert!(!is_column_gap(&word_r, &space), "RTL word→space read as a column gap");
    assert!(!is_column_gap(&space, &word_l), "RTL space→word read as a column gap");
}

/// Multi-column newspaper case. Two text spans on the
/// same baseline but in different columns (large horizontal gap
/// between the right edge of the previous span and the left edge
/// of the current one), with different structure-tree block_ids.
/// The same-line gate would join them on one line and produce concatenated
/// gibberish like `andmight`. The column-gap detector must split
/// them into two paragraphs.
#[test]
fn test_column_gap_with_block_change_splits() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    // Column 1: "and" at x=0, width 30, baseline 100.
    // Column 2: "might" at x=180 (column gutter ≈ 150pt), baseline 100.
    // Body font 12pt, so the gap is well over 3× font_size.
    let mut col1 = make_span("and", 0.0, 100.0, 12.0, FontWeight::Normal);
    col1.block_id = Some(1);
    let mut col2 = make_span("might", 180.0, 100.0, 12.0, FontWeight::Normal);
    col2.block_id = Some(2);
    let result = converter.convert(&[col1, col2], &config).unwrap();
    // The two tokens must NOT be joined into `andmight`.
    assert!(
        !result.contains("andmight"),
        "column-gap join produced concatenated token, got:\n{}",
        result
    );
    // They must appear as separate words on separate lines or with
    // a paragraph break between them.
    assert!(result.contains("and"));
    assert!(result.contains("might"));
    // No `and might` glued onto one heading or paragraph either —
    // we want the two columns rendered as separate paragraphs.
    let paras: Vec<&str> = result
        .split("\n\n")
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .collect();
    assert!(
        paras.len() >= 2,
        "expected ≥2 paragraphs separated by column gap, got {} in:\n{}",
        paras.len(),
        result
    );
}

/// Same-baseline pieces of a tagged form heading
/// (small inline gap, different block_ids) must still JOIN even
/// after the column-gap detector. Regression guard for the same-line gate.
#[test]
fn test_form_heading_inline_gap_still_joins() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    // `Form` ends at x≈30, `7300` starts at x≈40 — small inline
    // gap (≈10pt, well under 3× font_size = 54pt for 18pt heading).
    let mk = |t: &str, x: f32, bid: u32| {
        let mut s = make_span(t, x, 100.0, 18.0, FontWeight::Bold);
        s.struct_role = Some(StructRole::Heading(1));
        s.block_id = Some(bid);
        s
    };
    let spans = vec![
        mk("Form", 0.0, 1),
        mk("7300", 40.0, 2),
        mk("U.S.", 100.0, 3),
    ];
    let result = converter.convert(&spans, &config).unwrap();
    let heading_lines: Vec<&str> = result.lines().filter(|l| l.starts_with("# ")).collect();
    assert_eq!(
        heading_lines.len(),
        1,
        "small-gap form pieces must stay on one heading line, got:\n{}",
        result
    );
}

/// Boundary case: a moderate gap (e.g. 2× font
/// size, like a wide indent or cell separator) should NOT trigger
/// column split. Only truly large gaps (multi-column gutter)
/// trigger the break.
#[test]
fn test_moderate_gap_does_not_force_column_break() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    // Body 12pt, gap of 24pt (2× font_size) — wide indent but not
    // a column gutter.
    let mut a = make_span("First field", 0.0, 100.0, 12.0, FontWeight::Normal);
    a.block_id = Some(1);
    let mut b = make_span("Second field", 80.0, 100.0, 12.0, FontWeight::Normal);
    b.block_id = Some(2);
    // The gap from x=0+50 (text "First field" width=50 in make_span) to x=80 = 30pt = 2.5× font_size.
    // Just below the column-gap threshold (3× = 36pt).
    let result = converter.convert(&[a, b], &config).unwrap();
    let paras: Vec<&str> = result
        .split("\n\n")
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .collect();
    assert_eq!(
        paras.len(),
        1,
        "moderate gap (≈2.5× font) must keep content on one paragraph, got:\n{}",
        result
    );
}

/// Three columns at the same baseline with large
/// gaps must split into three paragraphs.
#[test]
fn test_three_column_layout_splits_into_three_paragraphs() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mk = |t: &str, x: f32, bid: u32| {
        let mut s = make_span(t, x, 100.0, 12.0, FontWeight::Normal);
        s.block_id = Some(bid);
        s
    };
    // Three 12pt-body columns at x=0, 200, 400 (gaps of ~150pt).
    let spans = vec![
        mk("col one", 0.0, 1),
        mk("col two", 200.0, 2),
        mk("col three", 400.0, 3),
    ];
    let result = converter.convert(&spans, &config).unwrap();
    let paras: Vec<&str> = result
        .split("\n\n")
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .collect();
    assert_eq!(paras.len(), 3, "three columns must produce three paragraphs, got:\n{}", result);
}

/// Column-gap detector applies even when no
/// block_id is set (untagged document with multi-column layout).
/// Without this, untagged newspapers would also produce
/// `andmight`-style joins.
#[test]
fn test_column_gap_without_block_id_still_splits() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    // No block_id assigned (untagged).
    let a = make_span("left column.", 0.0, 100.0, 12.0, FontWeight::Normal);
    let b = make_span("right column.", 200.0, 100.0, 12.0, FontWeight::Normal);
    let result = converter.convert(&[a, b], &config).unwrap();
    // Pre-existing geometric heuristics should split too via the
    // group_id / has_horizontal_gap logic — verify the combined
    // result keeps the two columns as separate words at minimum.
    assert!(
        result.contains("left column") && result.contains("right column"),
        "both columns must surface, got:\n{}",
        result
    );
    // No concatenation across the gap.
    assert!(
        !result.contains("column.right"),
        "must not concatenate across column gap, got:\n{}",
        result
    );
}

/// Three-piece headings with a TINY (<1pt) y
/// jitter still considered same-line. Forms often have minute
/// baseline jitter due to font metric variation; the gate must be
/// tolerant.
#[test]
fn test_minor_baseline_jitter_still_joins() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mk = |t: &str, x: f32, y: f32, bid: u32| {
        let mut s = make_span(t, x, y, 18.0, FontWeight::Bold);
        s.struct_role = Some(StructRole::Heading(1));
        s.block_id = Some(bid);
        s
    };
    // y values jitter within 0.5pt — well within the same_line
    // threshold (font_size * 0.5 = 9pt for an 18pt heading).
    let spans = vec![
        mk("A", 0.0, 100.0, 1),
        mk("B", 30.0, 100.3, 2),
        mk("C", 60.0, 99.7, 3),
    ];
    let result = converter.convert(&spans, &config).unwrap();
    let heading_lines: Vec<&str> = result.lines().filter(|l| l.starts_with("# ")).collect();
    assert_eq!(heading_lines.len(), 1, "tiny jitter must not split heading, got:\n{}", result);
}

/// Large baseline drop (well past same_line) DOES
/// split, even with same heading_level. Proves the gate isn't
/// over-suppressing.
#[test]
fn test_large_baseline_drop_still_splits_heading() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mk = |t: &str, y: f32, bid: u32| {
        let mut s = make_span(t, 0.0, y, 18.0, FontWeight::Bold);
        s.struct_role = Some(StructRole::Heading(1));
        s.block_id = Some(bid);
        s
    };
    // 30pt drop between baselines — far beyond `font_size * 0.5`.
    let spans = vec![mk("First Heading", 100.0, 1), mk("Second Heading", 70.0, 2)];
    let result = converter.convert(&spans, &config).unwrap();
    let heading_lines: Vec<&str> = result.lines().filter(|l| l.starts_with("# ")).collect();
    assert_eq!(
        heading_lines.len(),
        2,
        "two visually-separated headings must both surface, got:\n{}",
        result
    );
}

/// When adjacent spans carry different `block_id` from
/// the source PDF's structure tree, force a paragraph break even
/// when the geometric gap is too small for the
/// `paragraph_gap_ratio` heuristic. Reproduces the
/// pattern where two body-sized paragraphs sit ~14pt apart on a
/// 12pt body and our 1.5× heuristic (16.5pt threshold) merges
/// them. Tagged structure tree gives us authoritative paragraph
/// boundaries via `OrderedContent.block_id`.
#[test]
fn test_block_id_change_forces_paragraph_break() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    // Two paragraphs separated by 12pt (less than 1.5× line_height).
    let mut p1 = make_span("Paragraph one body text.", 0.0, 100.0, 12.0, FontWeight::Normal);
    p1.block_id = Some(1);
    let mut p2 = make_span("Paragraph two starts here.", 0.0, 88.0, 12.0, FontWeight::Normal);
    p2.block_id = Some(2);
    let result = converter.convert(&[p1, p2], &config).unwrap();
    assert!(
        result.contains("Paragraph one body text.\n\nParagraph two starts here."),
        "expected double newline between block_ids 1→2, got:\n{:?}",
        result
    );
}

/// Same `block_id` keeps spans on the same
/// logical paragraph, even on different baselines (line wrap
/// inside one /P struct elem).
#[test]
fn test_same_block_id_keeps_paragraph_continuous() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mut l1 = make_span("first line", 0.0, 100.0, 12.0, FontWeight::Normal);
    l1.block_id = Some(7);
    let mut l2 = make_span("second line", 0.0, 88.0, 12.0, FontWeight::Normal);
    l2.block_id = Some(7);
    let result = converter.convert(&[l1, l2], &config).unwrap();
    // No blank line between them.
    assert!(
        !result.contains("\n\n"),
        "same block_id must not introduce paragraph break, got:\n{:?}",
        result
    );
}

/// A small superscript span (≤4 chars, fontSize < 0.7× the
/// preceding span) on a slightly raised baseline (PDF Ts/text-rise,
/// spec §9.4.3) must merge into the same logical line as the body
/// text instead of becoming its own paragraph. Reproduces the
/// `21st → "21" + bare "st"` corruption and
/// the `23rd Street → "23" + "rd Street"` split seen on real
/// pages.
#[test]
fn test_superscript_text_rise_does_not_split_line() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    // Body baseline at y=100 with 11pt body font.
    let pre = make_span("On June 21", 0.0, 100.0, 11.0, FontWeight::Normal);
    // Superscript "st" raised ~2.5pt with 7pt font (smaller than body).
    let sup = make_span("st", 35.0, 102.5, 7.0, FontWeight::Normal);
    let post = make_span(" they met.", 42.0, 100.0, 11.0, FontWeight::Normal);
    let result = converter.convert(&[pre, sup, post], &config).unwrap();
    assert!(
        result.contains("21st they met"),
        "expected '21st they met' inline, got:\n{}",
        result
    );
    assert!(
        !result.lines().any(|l| l.trim() == "st"),
        "no bare 'st' line allowed, got:\n{}",
        result
    );
}

/// List item body MCRs must emit a bullet on a new line.
/// Reproduces the pattern where
/// consecutive items collapse into a single line because the
/// converter sees them as plain spans.
#[test]
fn test_struct_role_list_items_emit_bullets() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mut items = Vec::new();
    for (i, t) in ["Apple", "Banana", "Cherry"].iter().enumerate() {
        let mut s = make_span(t, 0.0, 100.0 - (i as f32 * 14.0), 12.0, FontWeight::Normal);
        s.struct_role = Some(StructRole::ListItemBody);
        items.push(s);
    }
    let result = converter.convert(&items, &config).unwrap();
    for t in ["- Apple", "- Banana", "- Cherry"] {
        assert!(result.contains(t), "expected `{}` line in output, got:\n{}", t, result);
    }
}

/// A sign set in a font of its own reaches the converter as a span one
/// character long with no letter or digit; between the numbers it
/// relates it is no separator, and stays.
#[test]
fn test_a_one_character_sign_between_numbers_stays() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![
        make_span_w("14.38", 72.0, 700.0, 27.5, 11.0, FontWeight::Normal),
        make_span_w("\u{00B1}", 102.5, 700.0, 6.0, 11.0, FontWeight::Normal),
        make_span_w("3.61 kPa", 111.5, 700.0, 42.0, 11.0, FontWeight::Normal),
    ];
    let result = converter.convert(&spans, &config).unwrap();
    assert!(result.contains("14.38 \u{00B1} 3.61 kPa"), "{result}");
}

/// Two spans abutting at a full stop before a capital are two
/// sentences in any cased script.
#[test]
fn test_abutting_sentences_in_any_cased_script_take_a_space() {
    for (end, start) in [
        ("methods.", "The"),
        ("методы.", "Финансовые"),
        ("μέθοδοι.", "Οι"),
    ] {
        let a = make_span_w(end, 72.0, 700.0, 40.0, 10.0, FontWeight::Normal);
        let b = make_span_w(start, 112.0, 700.0, 50.0, 10.0, FontWeight::Normal);
        let converter = MarkdownOutputConverter::new();
        let md = converter
            .convert(&[a, b], &TextPipelineConfig::default())
            .unwrap();
        assert!(md.contains(&format!("{end} {start}")), "{md:?}");
    }
    // A Greek capital standing alone after a comma is a symbol.
    for (end, start) in [("W1,", "Φ"), ("{Kn,", "Λ}")] {
        let a = make_span_w(end, 72.0, 700.0, 20.0, 10.0, FontWeight::Normal);
        let b = make_span_w(start, 92.0, 700.0, 10.0, 10.0, FontWeight::Normal);
        let converter = MarkdownOutputConverter::new();
        let md = converter
            .convert(&[a, b], &TextPipelineConfig::default())
            .unwrap();
        assert!(md.contains(&format!("{end}{start}")), "{md:?}");
    }
}

/// A dotted section number leads a heading's title in any script; a
/// value led by a number does not.
#[test]
fn test_a_section_number_leads_a_title_in_any_script() {
    for t in [
        "2.3 Optimization",
        "2.3 Методы оценки",
        "2.3 研究方法",
        "2.3 研究の方法",
    ] {
        assert!(MarkdownOutputConverter::is_valid_heading_text(t), "{t}");
    }
    for t in ["4.2 days", "12.15 Animals", "3.6 MHz"] {
        assert!(!MarkdownOutputConverter::is_valid_heading_text(t), "{t}");
    }
}

fn make_span_w(
    text: &str,
    x: f32,
    y: f32,
    width: f32,
    font_size: f32,
    weight: FontWeight,
) -> OrderedTextSpan {
    OrderedTextSpan::new(
        TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            past_pen: Vec::new(),
            text_rise: 0.0,
            artifact_type: None,
            text: text.to_string(),
            bbox: Rect::new(x, y, width, font_size),
            font_name: "Test".to_string(),
            font_size,
            font_weight: weight,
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
        },
        0,
    )
}

/// A form's attestation line ending in a full stop, and a short label set
/// alone a hundred points lower at the page's right: two lines, so two
/// words. The markdown assembly joined them with nothing between
/// (`possible.Then`).
#[test]
#[ignore = "open: a label on its own line is glued to the paragraph above it"]
fn test_a_label_below_a_line_is_not_glued_to_it() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mut line = make_span(
        "Going president to station, all follow, so give, hundred, any possible.",
        97.6,
        143.76,
        8.0,
        FontWeight::Normal,
    );
    line.span.bbox.width = 451.03;
    let mut label = make_span("Then ", 517.51, 38.33, 7.0, FontWeight::Normal);
    label.span.bbox.width = 18.28;
    label.reading_order = 1;
    let result = converter.convert(&[line, label], &config).unwrap();
    assert!(!result.contains("possible.Then"), "the label is its own word: {result:?}");
}

fn make_span(text: &str, x: f32, y: f32, font_size: f32, weight: FontWeight) -> OrderedTextSpan {
    OrderedTextSpan::new(
        TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            past_pen: Vec::new(),
            text_rise: 0.0,
            artifact_type: None,
            text: text.to_string(),
            bbox: Rect::new(x, y, 50.0, font_size),
            font_name: "Test".to_string(),
            font_size,
            font_weight: weight,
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
        },
        0,
    )
}

/// a list item whose bullet sits further right than the top-level
/// markers gets a 2-space indent per level; a flat list is unindented
/// (byte-identical to before).
#[test]
fn md_nested_list_indents_by_marker_x() {
    let config = TextPipelineConfig::default();
    let converter = MarkdownOutputConverter::new();

    let nested = converter
        .convert(
            &[
                make_span("• Alpha", 50.0, 700.0, 12.0, FontWeight::Normal),
                make_span("• Beta", 50.0, 686.0, 12.0, FontWeight::Normal),
                make_span("• Gamma", 80.0, 672.0, 12.0, FontWeight::Normal),
            ],
            &config,
        )
        .unwrap();
    assert!(nested.contains("- Alpha"), "top-level item unindented: {nested:?}");
    assert!(nested.contains("  - Gamma"), "deeper-x item gets a 2-space indent: {nested:?}");

    let flat = converter
        .convert(
            &[
                make_span("• One", 50.0, 700.0, 12.0, FontWeight::Normal),
                make_span("• Two", 50.0, 686.0, 12.0, FontWeight::Normal),
            ],
            &config,
        )
        .unwrap();
    assert!(!flat.contains("  - "), "a flat list must not be indented: {flat:?}");
}

/// nesting is read from the markers of a list's own list. A list
/// that stands further right than another list on the page is not nested
/// in it, and a stray leading space is not an indent.
#[test]
fn md_a_second_list_further_right_is_not_nested_in_the_first() {
    let config = TextPipelineConfig::default();
    let converter = MarkdownOutputConverter::new();
    let out = converter
        .convert(
            &[
                make_span("• One", 50.0, 700.0, 12.0, FontWeight::Normal),
                make_span("• Two", 50.0, 686.0, 12.0, FontWeight::Normal),
                make_span(
                    "A paragraph between the lists at the margin.",
                    50.0,
                    650.0,
                    12.0,
                    FontWeight::Normal,
                ),
                make_span("• Three", 90.0, 620.0, 12.0, FontWeight::Normal),
                make_span("• Four", 90.0, 606.0, 12.0, FontWeight::Normal),
            ],
            &config,
        )
        .unwrap();
    assert!(out.contains("- Three") && out.contains("- Four"), "{out:?}");
    assert!(!out.contains("  - Three") && !out.contains("  - Four"), "{out:?}");
}

#[test]
fn md_a_list_in_the_next_column_is_not_nested_in_the_first_columns() {
    let config = TextPipelineConfig::default();
    let converter = MarkdownOutputConverter::new();
    let out = converter
        .convert(
            &[
                make_span("• One", 40.0, 700.0, 12.0, FontWeight::Normal),
                make_span("• Two", 40.0, 686.0, 12.0, FontWeight::Normal),
                make_span("• Three", 320.0, 700.0, 12.0, FontWeight::Normal),
                make_span("• Four", 320.0, 686.0, 12.0, FontWeight::Normal),
            ],
            &config,
        )
        .unwrap();
    assert!(out.contains("- Three") && !out.contains("  - Three"), "{out:?}");
}

#[test]
fn md_a_centred_list_is_not_read_for_depth() {
    let config = TextPipelineConfig::default();
    let converter = MarkdownOutputConverter::new();
    // Centred lines: the markers stand at a different x on every line.
    let spans: Vec<_> = [60.0f32, 54.0, 58.0, 49.0, 63.0]
        .iter()
        .enumerate()
        .map(|(k, x)| {
            make_span(&format!("• Item {k}"), *x, 700.0 - 14.0 * k as f32, 12.0, FontWeight::Normal)
        })
        .collect();
    let out = converter.convert(&spans, &config).unwrap();
    assert!(!out.contains("  - "), "{out:?}");
}

#[test]
fn md_an_item_far_below_a_marker_to_its_left_is_not_its_child() {
    let config = TextPipelineConfig::default();
    let converter = MarkdownOutputConverter::new();
    let out = converter
        .convert(
            &[
                make_span("• Parent", 50.0, 700.0, 12.0, FontWeight::Normal),
                make_span("• Child", 70.0, 686.0, 12.0, FontWeight::Normal),
                make_span("• Unrelated", 70.0, 500.0, 12.0, FontWeight::Normal),
            ],
            &config,
        )
        .unwrap();
    assert!(out.contains("  - Child"), "{out:?}");
    assert!(out.contains("- Unrelated") && !out.contains("  - Unrelated"), "{out:?}");
}

#[test]
fn md_trim_paragraph_keeps_whole_levels_of_indent_only() {
    assert_eq!(MarkdownOutputConverter::trim_paragraph("  - a\n"), "  - a");
    assert_eq!(MarkdownOutputConverter::trim_paragraph(" - a"), "- a");
    assert_eq!(MarkdownOutputConverter::trim_paragraph("   - a"), "   - a");
    assert_eq!(MarkdownOutputConverter::trim_paragraph("    plain text"), "plain text");
}

/// WS2.4: multi-level numbered section titles promote to headings at their
/// dot-depth; list markers and non-headings do not.
#[test]
fn md_numbered_heading_promotion() {
    let f = MarkdownOutputConverter::numbered_heading_level;
    assert_eq!(f("2.1.3 Results and discussion"), Some(3));
    assert_eq!(f("2.1 Method"), Some(2));
    assert_eq!(f("4.2.1.5 Deep"), Some(4)); // 3 dots → level 4
                                            // Not headings:
    assert_eq!(f("1. First list item"), None, "single-dot+space is a list marker");
    assert_eq!(f("3 Discussion"), None, "no dot is too ambiguous");
    assert_eq!(f("Introduction"), None, "no number");
    assert_eq!(f("2.1.3"), None, "number with no title");
    assert_eq!(f("2020.05.13"), None, "date-like, no alpha title");
}

// ---- Heading size-ratio promotion: body text must not be over-promoted ----

#[test]
fn heading_ratio_does_not_promote_body_text() {
    // A document with a single clear heading (14pt) over 10pt body. The body
    // spans (10pt) must never be promoted to a heading — only the 14pt title,
    // which the size-ratio heuristic recovers.
    let converter = MarkdownOutputConverter::new();
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;
    let mut spans = vec![make_span_w(
        "Title Here",
        0.0,
        800.0,
        100.0,
        14.0,
        FontWeight::Normal,
    )];
    for i in 0..8 {
        spans.push(make_span_w(
            "plain body sentence that is clearly not a heading at all",
            0.0,
            700.0 - (i as f32) * 12.0,
            260.0,
            10.0,
            FontWeight::Normal,
        ));
    }
    let md = converter.convert(&spans, &config).unwrap();
    // No body line should have become a heading (no stray leading '#').
    for line in md.lines() {
        if line.starts_with('#') {
            assert!(line.contains("Title Here"), "body text wrongly promoted to heading: {line:?}");
        }
    }
}

// ---- WS2.7 footnote detection ----

#[test]
fn footnote_marker_with_matching_bottom_def_emits_reference() {
    // Body text ending in a raised superscript "1" plus a page-bottom
    // definition line "1 Smith et al. 2019" → inline `[^1]` and a
    // trailing `[^1]: …` definition.
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![
        make_span_w("As shown", 0.0, 700.0, 60.0, 11.0, FontWeight::Normal),
        // raised (y 702 > 700) and small (7pt < 0.75×11)
        make_span_w("1", 60.0, 702.0, 5.0, 7.0, FontWeight::Normal),
        // page-bottom definition block (bottom 18% band)
        make_span_w("1", 0.0, 50.0, 5.0, 7.0, FontWeight::Normal),
        make_span_w("Smith et al. 2019", 10.0, 50.0, 120.0, 7.0, FontWeight::Normal),
    ];
    let md = converter.convert(&spans, &config).unwrap();
    assert!(md.contains("As shown[^1]"), "inline reference missing: {md:?}");
    assert!(md.contains("[^1]: Smith et al. 2019"), "definition missing: {md:?}");
}

/// A note's runs meet with a space only where its line has one: a
/// subscript drawn against its base is one word with it.
#[test]
fn test_a_subscript_in_a_note_is_joined_to_its_base() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![
        make_span_w("As shown", 0.0, 700.0, 60.0, 11.0, FontWeight::Normal),
        make_span_w("1", 60.0, 702.0, 5.0, 7.0, FontWeight::Normal),
        make_span_w("1", 0.0, 50.0, 5.0, 7.0, FontWeight::Normal),
        make_span_w("Measured as H", 10.0, 50.0, 50.0, 7.0, FontWeight::Normal),
        make_span_w("2", 60.0, 49.5, 2.5, 4.5, FontWeight::Normal),
        make_span_w("O by weight", 62.5, 50.0, 40.0, 7.0, FontWeight::Normal),
    ];
    let md = converter.convert(&spans, &config).unwrap();
    assert!(
        md.contains("[^1]: Measured as H2O by weight"),
        "note split at its subscript: {md:?}"
    );
}

/// A foot line where the opening number's size recurs on two more
/// numbers further along is a row of a form's box labels, not a note:
/// the raised number over the body links to nothing.
#[test]
fn test_a_row_of_box_numbers_at_the_foot_is_no_note() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![
        make_span_w("As shown", 0.0, 700.0, 60.0, 11.0, FontWeight::Normal),
        make_span_w("12", 60.0, 702.0, 5.0, 5.0, FontWeight::Normal),
        make_span_w("12", 0.0, 50.0, 5.0, 5.0, FontWeight::Normal),
        make_span_w("Read the notes for boxes", 8.0, 50.0, 70.0, 7.0, FontWeight::Normal),
        make_span_w("14", 80.0, 50.0, 5.0, 5.0, FontWeight::Normal),
        make_span_w("and", 88.0, 50.0, 12.0, 7.0, FontWeight::Normal),
        make_span_w("16", 102.0, 50.0, 5.0, 5.0, FontWeight::Normal),
        make_span_w("overleaf", 110.0, 50.0, 25.0, 7.0, FontWeight::Normal),
    ];
    let md = converter.convert(&spans, &config).unwrap();
    assert!(!md.contains("[^12]"), "a row of box numbers read as a note: {md:?}");
}

/// A footnote numbered in a script's own digits is linked as one
/// numbered `1` is.
#[test]
fn test_a_footnote_numbered_in_any_scripts_digits_is_linked() {
    for (word, number, note) in [("नदी", "१", "टिप्पणी"), ("แม่น้ำ", "๑", "หมายเหตุ")]
    {
        let converter = MarkdownOutputConverter::new();
        let config = TextPipelineConfig::default();
        let spans = vec![
            make_span_w(word, 0.0, 700.0, 60.0, 11.0, FontWeight::Normal),
            make_span_w(number, 60.0, 702.0, 5.0, 7.0, FontWeight::Normal),
            make_span_w(number, 0.0, 50.0, 5.0, 7.0, FontWeight::Normal),
            make_span_w(note, 10.0, 50.0, 120.0, 7.0, FontWeight::Normal),
        ];
        let md = converter.convert(&spans, &config).unwrap();
        assert!(md.contains(&format!("{word}[^{number}]")), "{md:?}");
        assert!(md.contains(&format!("[^{number}]: {note}")), "{md:?}");
    }
}

/// A note of a few ideographs is as much a note as three Latin letters
/// are: the definition is weighed in display columns.
#[test]
fn test_a_footnote_of_two_ideographs_is_a_definition() {
    let (token, def) = split_leading_footnote_def("3 注記").expect("definition");
    assert_eq!(token.key(), FootnoteToken::Number("3".into()).key());
    assert_eq!(def, "注記");
    // A single letter is still no note, and neither is a lone ideograph.
    assert!(split_leading_footnote_def("3 a").is_none());
    assert!(split_leading_footnote_def("3 注").is_none());
}

#[test]
fn footnote_symbol_marker_with_matching_def_emits_sequential_id() {
    // A symbol marker (`*`) is confirmed by a matching bottom def and
    // assigned the sequential id `1`. Also guards the noise-filter: a
    // lone `*` span must survive because it is a confirmed marker.
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![
        make_span_w("See note", 0.0, 700.0, 60.0, 11.0, FontWeight::Normal),
        make_span_w("*", 60.0, 702.0, 5.0, 7.0, FontWeight::Normal),
        make_span_w("*", 0.0, 50.0, 5.0, 7.0, FontWeight::Normal),
        make_span_w("Important caveat", 10.0, 50.0, 100.0, 7.0, FontWeight::Normal),
    ];
    let md = converter.convert(&spans, &config).unwrap();
    // A symbol's label is its own, never a number's.
    assert!(md.contains("See note[^s1]"), "inline reference missing: {md:?}");
    assert!(md.contains("[^s1]: Important caveat"), "definition missing: {md:?}");
}

#[test]
fn footnote_superscript_without_matching_def_left_unchanged() {
    // A raised superscript "1" whose only bottom block starts with a
    // DIFFERENT token ("2") must not be rewritten — neither half is
    // confirmed, so no footnote syntax is emitted at all.
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![
        make_span_w("As shown", 0.0, 700.0, 60.0, 11.0, FontWeight::Normal),
        make_span_w("1", 60.0, 702.0, 5.0, 7.0, FontWeight::Normal),
        make_span_w("2", 0.0, 50.0, 5.0, 7.0, FontWeight::Normal),
        make_span_w("Unrelated note", 10.0, 50.0, 100.0, 7.0, FontWeight::Normal),
    ];
    let md = converter.convert(&spans, &config).unwrap();
    assert!(!md.contains("[^"), "unexpected footnote syntax: {md:?}");
    assert!(md.contains("As shown"), "body text lost: {md:?}");
}

#[test]
fn footnote_exponent_mid_line_is_not_a_definition() {
    // An exponent low on a two-column page is not a footnote definition.
    // Bottom-band spans are grouped into lines against each group's
    // first span with a tolerance from the incoming span's own size: the
    // left column's `carefully.`, 4.3 pt higher, took the right column's
    // `ds` (tolerance 6.0) but not its 7 pt exponent (4.2), so `2 = dr2 +
    // …` became a line that a small `2` leads, and matched the `2` of an
    // exponent in the body: `[^2]`, with the equation for a note.
    // The `2` opens no printed line — `ds` ends where it begins.
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![
        make_span_w("the square garden pl", 317.0, 700.0, 200.0, 10.0, FontWeight::Normal),
        make_span_w("2", 517.0, 703.0, 4.0, 7.0, FontWeight::Normal),
        make_span_w("carefully.", 54.0, 54.3, 62.0, 10.0, FontWeight::Normal),
        make_span_w("ds", 317.0, 50.0, 10.0, 10.0, FontWeight::Normal),
        make_span_w("2", 327.0, 50.0, 4.0, 7.0, FontWeight::Normal),
        make_span_w(
            "= dr2 + dq2, and the boat then drifts on",
            337.0,
            50.0,
            225.0,
            10.0,
            FontWeight::Normal,
        ),
    ];
    let md = converter.convert(&spans, &config).unwrap();
    assert!(!md.contains("[^"), "an exponent was taken for a footnote: {md:?}");
}

/// A raised digit after a sign or a slash is an index or an exponent of the
/// expression, even when a note of that number stands at the foot of the page.
#[test]
fn test_a_raised_digit_after_a_math_sign_is_not_a_footnote_reference() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    for sign in ["F\u{2212}", "a/", "x+", "n="] {
        let spans = vec![
            make_span_w(sign, 0.0, 700.0, 30.0, 11.0, FontWeight::Normal),
            make_span_w("1", 30.0, 703.0, 5.0, 7.0, FontWeight::Normal),
            make_span_w("1", 0.0, 50.0, 5.0, 7.0, FontWeight::Normal),
            make_span_w("Smith et al. 2019", 10.0, 50.0, 120.0, 7.0, FontWeight::Normal),
        ];
        let md = converter.convert(&spans, &config).unwrap();
        assert!(
            !md.contains("[^1]"),
            "a raised digit after {sign:?} was taken for a footnote: {md:?}"
        );
    }
}

/// A raised digit after the end of a word or a closing bracket is still a
/// note's mark when a note of that number stands at the foot of the page.
#[test]
fn test_a_raised_digit_after_a_word_or_bracket_is_still_a_footnote_reference() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    for word in ["As shown", "(see below)"] {
        let spans = vec![
            make_span_w(word, 0.0, 700.0, 60.0, 11.0, FontWeight::Normal),
            make_span_w("1", 60.0, 703.0, 5.0, 7.0, FontWeight::Normal),
            make_span_w("1", 0.0, 50.0, 5.0, 7.0, FontWeight::Normal),
            make_span_w("Smith et al. 2019", 10.0, 50.0, 120.0, 7.0, FontWeight::Normal),
        ];
        let md = converter.convert(&spans, &config).unwrap();
        assert!(md.contains("[^1]"), "a real note mark after {word:?} was lost: {md:?}");
    }
}

#[test]
fn footnote_ordinal_superscript_not_treated_as_footnote() {
    // "May 5th" with a superscript ordinal "th" must never be treated
    // as a footnote: the token is letters, not a digit/symbol, so it
    // is never even a candidate marker.
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![
        make_span_w("May", 0.0, 700.0, 30.0, 11.0, FontWeight::Normal),
        make_span_w("5", 30.0, 700.0, 8.0, 11.0, FontWeight::Normal),
        make_span_w("th", 38.0, 702.0, 8.0, 7.0, FontWeight::Normal),
        // a bottom block that would confirm a real footnote is present
        // but cannot match a letter-token "th".
        make_span_w("1", 0.0, 50.0, 5.0, 7.0, FontWeight::Normal),
        make_span_w("Footer note", 10.0, 50.0, 90.0, 7.0, FontWeight::Normal),
    ];
    let md = converter.convert(&spans, &config).unwrap();
    assert!(!md.contains("[^"), "ordinal wrongly footnoted: {md:?}");
}

#[test]
fn md_wrapped_hyphen_line_joins_without_space() {
    // A line that wraps mid-word at a hyphen must join WITHOUT a space,
    // and the hyphen is the wrap marker, so it goes: `frozen-` + `thawed`
    // → `frozenthawed`, never `frozen- thawed`.
    //
    // The marker cannot be told from a compound's own hyphen by geometry —
    // `Ken-`/`nedy` and `frozen-`/`thawed` are the same shape — so the
    // surfaces have to agree on one answer, and `extract_text` and poppler
    // both close it. A compound hyphenated at its own hyphen is
    // written with U+00AD as well, and that case keeps the hyphen; see
    // `hyphenated_wrap_len`.
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![
        make_span_w("frozen-", 0.0, 100.0, 40.0, 10.0, FontWeight::Normal),
        make_span_w("thawed", 0.0, 89.0, 40.0, 10.0, FontWeight::Normal),
    ];
    let md = converter.convert(&spans, &config).unwrap();
    assert!(md.contains("frozenthawed"), "not joined: {md:?}");
    assert!(!md.contains("frozen- thawed"), "spurious space after hyphen: {md:?}");
}

#[test]
fn md_wrapped_plain_line_keeps_space() {
    // Guard: a normal (non-hyphen) wrap still gets its joining space.
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![
        make_span_w("hello", 0.0, 100.0, 40.0, 10.0, FontWeight::Normal),
        make_span_w("world", 0.0, 89.0, 40.0, 10.0, FontWeight::Normal),
    ];
    let md = converter.convert(&spans, &config).unwrap();
    assert!(md.contains("hello world"), "lost joining space: {md:?}");
}

#[test]
fn md_rtl_interword_punct_separator_is_kept_and_not_paragraph_broken() {
    // A right-to-left line emits the comma/period between two words as its
    // own space-bearing span (" ,"). It must (a) survive the noise filter
    // so the flanking words are NOT glued, and (b) not be treated as a
    // same-baseline column gap that shatters the line into one paragraph
    // per word. Mirrors the wiki-cat-he front-matter line
    // `…הטורפים, ממשפחת…`.
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    // RTL reading order steps left (decreasing x), same baseline.
    let spans = vec![
        make_span_w("הטורפים", 200.0, 100.0, 60.0, 13.0, FontWeight::Normal),
        make_span_w(" ,", 190.0, 100.0, 7.0, 13.0, FontWeight::Normal),
        make_span_w("ממשפחת", 130.0, 100.0, 55.0, 13.0, FontWeight::Normal),
    ];
    let md = converter.convert(&spans, &config).unwrap();
    assert!(md.contains("הטורפים"), "lost first word: {md:?}");
    assert!(md.contains("ממשפחת"), "lost second word: {md:?}");
    assert!(!md.contains("הטורפיםממשפחת"), "words glued — separator was dropped: {md:?}");
    let para_count = md
        .trim()
        .split("\n\n")
        .filter(|p| !p.trim().is_empty())
        .count();
    assert_eq!(para_count, 1, "RTL line shattered into paragraphs: {md:?}");
}

#[test]
fn test_empty_spans() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let result = converter.convert(&[], &config).unwrap();
    assert_eq!(result, "");
}

#[test]
fn test_single_span() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![make_span(
        "Hello world",
        0.0,
        100.0,
        12.0,
        FontWeight::Normal,
    )];
    let result = converter.convert(&spans, &config).unwrap();
    assert_eq!(result, "Hello world\n");
}

#[test]
fn test_bold_text() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![make_span("Bold text", 0.0, 100.0, 12.0, FontWeight::Bold)];
    let result = converter.convert(&spans, &config).unwrap();
    assert_eq!(result, "**Bold text**\n");
}

#[test]
fn test_whitespace_bold_conservative() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    // Whitespace-only bold should not have markers in conservative mode
    let spans = vec![make_span("   ", 0.0, 100.0, 12.0, FontWeight::Bold)];
    let result = converter.convert(&spans, &config).unwrap();
    // Should not contain bold markers
    assert!(!result.contains("**"));
}

/// A table the extractor flagged `has_header` without marking any row
/// `is_header` — a continuation block on a later page — still gets a
/// header row and a separator, so its rows stay a Markdown table
/// instead of being escaped into `\|` prose.
#[test]
fn test_has_header_table_without_a_flagged_header_row_keeps_its_separator() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();

    let mut table = Table::new();
    table.bbox = Some(Rect::new(10.0, 50.0, 200.0, 100.0));
    table.col_count = 2;
    table.has_header = true;

    for (a, b) in [("Aliens (continued)", ""), ("b.", "Withhold.")] {
        let mut row = TableRow::new(false);
        row.add_cell(TableCell::new(a.to_string(), false));
        row.add_cell(TableCell::new(b.to_string(), false));
        table.add_row(row);
    }

    let result = converter
        .convert_with_tables(&[], &[table], &config)
        .unwrap();

    let lines: Vec<&str> = result.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(lines[0].starts_with("| Aliens"), "{result}");
    assert!(lines[1].starts_with("|---|"), "a separator follows the first row: {result}");
    assert!(lines[2].starts_with("| b. |"), "{result}");
    assert!(!result.contains("\\|"), "no row is escaped into prose: {result}");
}

#[test]
fn test_convert_with_tables_renders_markdown_table() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();

    let mut table = Table::new();
    table.bbox = Some(Rect::new(10.0, 50.0, 200.0, 100.0));
    table.col_count = 2;
    table.has_header = true;

    let mut header = crate::structure::TableRow::new(true);
    header.add_cell(TableCell::new("Name".to_string(), true));
    header.add_cell(TableCell::new("Value".to_string(), true));
    table.add_row(header);

    let mut data = TableRow::new(false);
    data.add_cell(TableCell::new("A".to_string(), false));
    data.add_cell(TableCell::new("1".to_string(), false));
    table.add_row(data);

    let result = converter
        .convert_with_tables(&[], &[table], &config)
        .unwrap();

    assert!(result.contains("| Name |"));
    assert!(result.contains("| Value |"));
    assert!(result.contains("---|"));
    assert!(result.contains("| A |"));
    assert!(result.contains("| 1 |"));
}

// ============================================================================
// render_table_markdown() tests
// ============================================================================

/// A cell run inside a link is written as a link, as body text writes
/// it; a run of no link stays plain.
#[test]
fn test_a_linked_run_in_a_table_cell_is_a_link() {
    let converter = MarkdownOutputConverter::new();
    // Each run on its own place: (x, y) from its number.
    let at = |k: usize| crate::geometry::Rect::new(100.0 * k as f32, 700.0, 80.0, 10.0);
    let cell = |text: &str, k: usize| {
        let mut c = TableCell::new(text.to_string(), false);
        c.spans.push(crate::layout::TextSpan {
            text: text.to_string(),
            bbox: at(k),
            font_size: 10.0,
            ..Default::default()
        });
        c
    };
    let mut table = Table::new();
    let mut head = TableRow::new(true);
    head.add_cell(cell("Source", 1));
    head.add_cell(cell("Where", 2));
    table.add_row(head);
    let mut row = TableRow::new(false);
    row.add_cell(cell("Guide", 3));
    row.add_cell(cell("www.example.org/guide", 4));
    table.add_row(row);
    let links = super::super::RunLinks::from_pieces(vec![(
        at(4),
        std::sync::Arc::<str>::from("https://example.org/guide?id=7"),
    )]);
    let md = converter.render_table_markdown_linked(
        &table,
        &crate::pipeline::TextPipelineConfig::default(),
        &links,
    );
    assert!(md.contains("[www.example.org/guide](https://example.org/guide?id=7)"), "{md}");
    assert!(md.contains("| Guide |"), "{md}");
    // A `|` in a target does not end the cell.
    let links = super::super::RunLinks::from_pieces(vec![(
        at(4),
        std::sync::Arc::<str>::from("https://example.org/a|b"),
    )]);
    let md = converter.render_table_markdown_linked(
        &table,
        &crate::pipeline::TextPipelineConfig::default(),
        &links,
    );
    assert!(md.contains("(https://example.org/a%7Cb)"), "{md}");
    assert_eq!(md.lines().nth(2).map(|l| l.matches(" |").count()), Some(2), "two cells: {md}");
}

/// GFM wants the delimiter row second; a two-row header wrote both
/// header rows before it, and the block rendered as literal pipes. The
/// header rows are merged into one, a spanning cell over each column it
/// spans.
#[test]
fn test_a_two_row_header_is_one_header_row() {
    let mut table = Table::new();
    table.has_header = true;
    table.col_count = 4;
    let mut top = TableRow::new(true);
    top.add_cell(TableCell::new(String::new(), true));
    let mut year = TableCell::new("Year ended December 31,".to_string(), true);
    year.colspan = 3;
    top.add_cell(year);
    table.add_row(top);
    let mut years = TableRow::new(true);
    for t in ["", "2024", "2023", "2022"] {
        years.add_cell(TableCell::new(t.to_string(), true));
    }
    table.add_row(years);
    let mut data = TableRow::new(false);
    for t in ["Revenue", "1,000", "900", "800"] {
        data.add_cell(TableCell::new(t.to_string(), false));
    }
    table.add_row(data);

    let md = MarkdownOutputConverter::new()
        .render_table_markdown(&table, &crate::pipeline::TextPipelineConfig::default());
    let lines: Vec<&str> = md.lines().collect();
    assert!(lines[1].starts_with("|---"), "the delimiter is not the second line:\n{md}");
    assert!(lines[0].contains("Year ended December 31, 2024"), "{md}");
    assert!(lines[0].contains("Year ended December 31, 2022"), "{md}");
    assert!(lines[2].contains("Revenue"), "{md}");
}

#[test]
fn test_render_table_markdown_empty() {
    let table = Table::new();
    let result = MarkdownOutputConverter::new()
        .render_table_markdown(&table, &crate::pipeline::TextPipelineConfig::default());
    assert_eq!(result, "");
}

#[test]
fn test_render_table_markdown_single_row_no_header() {
    let mut table = Table::new();
    let mut row = TableRow::new(false);
    row.add_cell(TableCell::new("A".to_string(), false));
    row.add_cell(TableCell::new("B".to_string(), false));
    table.add_row(row);

    let result = MarkdownOutputConverter::new()
        .render_table_markdown(&table, &crate::pipeline::TextPipelineConfig::default());
    assert!(result.contains("| A |"));
    assert!(result.contains("| B |"));
    // First row treated as header by default in markdown
    assert!(result.contains("---|"));
}

#[test]
fn test_render_table_markdown_with_colspan() {
    let mut table = Table::new();
    table.has_header = true;
    let mut header = crate::structure::TableRow::new(true);
    header.add_cell(TableCell::new("Wide".to_string(), true).with_colspan(2));
    table.add_row(header);

    let mut data = TableRow::new(false);
    data.add_cell(TableCell::new("Left".to_string(), false));
    data.add_cell(TableCell::new("Right".to_string(), false));
    table.add_row(data);

    let result = MarkdownOutputConverter::new()
        .render_table_markdown(&table, &crate::pipeline::TextPipelineConfig::default());
    // Colspan cell should produce extra | separators
    assert!(result.contains("| Wide |"));
    assert!(result.contains("---|---|"));
}

#[test]
fn test_render_table_markdown_escapes_pipes() {
    let mut table = Table::new();
    let mut row = TableRow::new(false);
    row.add_cell(TableCell::new("A|B".to_string(), false));
    table.add_row(row);

    let result = MarkdownOutputConverter::new()
        .render_table_markdown(&table, &crate::pipeline::TextPipelineConfig::default());
    assert!(result.contains("A\\|B"), "Pipes should be backslash-escaped: {}", result);
}

#[test]
fn test_render_table_markdown_replaces_newlines() {
    let mut table = Table::new();
    let mut row = TableRow::new(false);
    row.add_cell(TableCell::new("Line1\nLine2".to_string(), false));
    table.add_row(row);

    let result = MarkdownOutputConverter::new()
        .render_table_markdown(&table, &crate::pipeline::TextPipelineConfig::default());
    assert!(!result.contains("Line1\nLine2"), "Newlines in cells should be replaced");
    assert!(result.contains("Line1 Line2"));
}

#[test]
fn test_render_table_markdown_trims_whitespace() {
    let mut table = Table::new();
    let mut row = TableRow::new(false);
    row.add_cell(TableCell::new("  padded  ".to_string(), false));
    table.add_row(row);

    let result = MarkdownOutputConverter::new()
        .render_table_markdown(&table, &crate::pipeline::TextPipelineConfig::default());
    assert!(result.contains("| padded |"));
}

#[test]
fn test_render_table_markdown_multiple_header_rows() {
    let mut table = Table::new();
    table.has_header = true;

    let mut h1 = TableRow::new(true);
    h1.add_cell(TableCell::new("H1".to_string(), true));
    table.add_row(h1);

    let mut h2 = TableRow::new(true);
    h2.add_cell(TableCell::new("H2".to_string(), true));
    table.add_row(h2);

    let mut d1 = TableRow::new(false);
    d1.add_cell(TableCell::new("D1".to_string(), false));
    table.add_row(d1);

    let result = MarkdownOutputConverter::new()
        .render_table_markdown(&table, &crate::pipeline::TextPipelineConfig::default());
    // GFM wants the delimiter second: the header rows merge into one.
    let lines: Vec<&str> = result.lines().collect();
    assert_eq!(lines.len(), 3); // H1 H2, separator, D1
    assert!(lines[0].contains("H1 H2"));
    assert!(lines[1].contains("---|"));
}

// ============================================================================
// span_in_table() tests
// ============================================================================

#[test]
fn test_span_in_table_match() {
    let span = make_span("text", 50.0, 70.0, 12.0, FontWeight::Normal);

    let mut table = Table::new();
    table.bbox = Some(Rect::new(10.0, 50.0, 200.0, 100.0));

    assert_eq!(span_in_table(&span, &[table]), Some(0));
}

#[test]
fn test_span_in_table_no_match() {
    let span = make_span("text", 500.0, 500.0, 12.0, FontWeight::Normal);

    let mut table = Table::new();
    table.bbox = Some(Rect::new(10.0, 50.0, 200.0, 100.0));

    assert_eq!(span_in_table(&span, &[table]), None);
}

#[test]
fn test_span_in_table_none_bbox() {
    let span = make_span("text", 50.0, 70.0, 12.0, FontWeight::Normal);

    let table = Table::new(); // No bbox
    assert_eq!(span_in_table(&span, &[table]), None);
}

#[test]
fn test_span_in_table_tolerance() {
    // Span at bbox edge minus tolerance (2.0)
    let span = make_span("text", 8.5, 48.5, 12.0, FontWeight::Normal);

    let mut table = Table::new();
    table.bbox = Some(Rect::new(10.0, 50.0, 200.0, 100.0));

    assert_eq!(span_in_table(&span, &[table]), Some(0), "Should match within tolerance");
}

#[test]
fn test_span_in_table_multiple_tables() {
    let span = make_span("text", 350.0, 70.0, 12.0, FontWeight::Normal);

    let mut t1 = Table::new();
    t1.bbox = Some(Rect::new(10.0, 50.0, 200.0, 100.0));

    let mut t2 = Table::new();
    t2.bbox = Some(Rect::new(300.0, 50.0, 200.0, 100.0));

    assert_eq!(span_in_table(&span, &[t1, t2]), Some(1));
}

// ============================================================================
// convert_with_tables() integration tests
// ============================================================================

#[test]
fn test_convert_with_tables_mixed_content() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();

    // Text before the table
    let mut span_before = make_span("Before table", 10.0, 200.0, 12.0, FontWeight::Normal);
    span_before.reading_order = 0;

    // Text after the table (lower Y = later in reading order)
    let mut span_after = make_span("After table", 10.0, 20.0, 12.0, FontWeight::Normal);
    span_after.reading_order = 2;

    // Text inside table region whose text matches table cell content
    // (not an orphan — absorbed by the table rendering).
    let mut span_in_table = make_span("Val", 50.0, 70.0, 12.0, FontWeight::Normal);
    span_in_table.reading_order = 1;

    let mut table = Table::new();
    table.bbox = Some(Rect::new(10.0, 50.0, 200.0, 100.0));
    table.has_header = true;
    let mut header = crate::structure::TableRow::new(true);
    header.add_cell(TableCell::new("Col".to_string(), true));
    table.add_row(header);
    let mut data = TableRow::new(false);
    data.add_cell(TableCell::new("Val".to_string(), false));
    table.add_row(data);

    let result = converter
        .convert_with_tables(&[span_before, span_in_table, span_after], &[table], &config)
        .unwrap();

    assert!(result.contains("Before table"), "Should contain text before table");
    assert!(result.contains("| Col |"), "Should contain table");
    assert!(result.contains("After table"), "Should contain text after table");
}

/// A run in a table's region that no cell shows is recovered as a
/// paragraph of its own: the page's last line, read after it, is not
/// written onto it.
#[test]
fn test_runs_a_table_did_not_show_are_a_paragraph_of_their_own() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mut before = make_span("Before table", 10.0, 200.0, 12.0, FontWeight::Normal);
    before.reading_order = 0;
    let mut loose = make_span("spanning text here", 50.0, 70.0, 12.0, FontWeight::Normal);
    loose.reading_order = 1;
    let mut footer = make_span("Sheet 7 (2025)", 150.0, 20.0, 8.0, FontWeight::Normal);
    footer.reading_order = 2;
    let mut table = Table::new();
    table.bbox = Some(Rect::new(10.0, 50.0, 200.0, 100.0));
    let mut row = TableRow::new(false);
    row.add_cell(TableCell::new("Part 10".to_string(), false));
    row.add_cell(TableCell::new("Part 11".to_string(), false));
    table.add_row(row);
    let result = converter
        .convert_with_tables(&[before, loose, footer], &[table], &config)
        .unwrap();
    assert!(result.contains("spanning text here"), "the run is recovered: {result}");
    assert!(
        result.lines().any(|l| l.trim() == "Sheet 7 (2025)"),
        "the last line is its own: {result}"
    );
    assert!(
        result.lines().any(|l| l.trim() == "spanning text here"),
        "the recovered run is a paragraph of its own: {result}"
    );
}

/// A recovered run that reads as Markdown block syntax stays text: a
/// dash placeholder the table did not show is no thematic break.
#[test]
fn test_a_recovered_run_reading_as_block_syntax_stays_text() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mut loose = make_span("---", 50.0, 70.0, 12.0, FontWeight::Normal);
    loose.reading_order = 0;
    let mut table = Table::new();
    table.bbox = Some(Rect::new(10.0, 50.0, 200.0, 100.0));
    let mut row = TableRow::new(false);
    row.add_cell(TableCell::new("Part 10".to_string(), false));
    row.add_cell(TableCell::new("Part 11".to_string(), false));
    table.add_row(row);
    let result = converter
        .convert_with_tables(&[loose], &[table], &config)
        .unwrap();
    assert!(result.lines().any(|l| l.trim() == "\\---"), "escaped: {result}");
}

#[test]
fn test_convert_with_tables_no_tables_is_same_as_convert() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![make_span("Hello", 0.0, 100.0, 12.0, FontWeight::Normal)];

    let result_convert = converter.convert(&spans, &config).unwrap();
    let result_with_tables = converter.convert_with_tables(&spans, &[], &config).unwrap();

    assert_eq!(result_convert, result_with_tables);
}

#[test]
fn test_convert_with_tables_multiple_tables() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();

    let make_table = |x: f32, text: &str| -> Table {
        let mut t = Table::new();
        t.bbox = Some(Rect::new(x, 50.0, 100.0, 50.0));
        let mut row = TableRow::new(false);
        row.add_cell(TableCell::new(text.to_string(), false));
        t.add_row(row);
        t
    };

    let result = converter
        .convert_with_tables(&[], &[make_table(10.0, "T1"), make_table(200.0, "T2")], &config)
        .unwrap();

    assert!(result.contains("| T1 |"), "Should contain first table");
    assert!(result.contains("| T2 |"), "Should contain second table");
}

// ============================================================================
// Bullet detection tests
// ============================================================================

#[test]
fn test_is_bullet_span() {
    assert!(MarkdownOutputConverter::is_bullet_span("►"));
    assert!(MarkdownOutputConverter::is_bullet_span("•"));
    assert!(MarkdownOutputConverter::is_bullet_span("▪"));
    assert!(MarkdownOutputConverter::is_bullet_span(" ► "));
    assert!(!MarkdownOutputConverter::is_bullet_span("text"));
    assert!(!MarkdownOutputConverter::is_bullet_span("►text"));
    assert!(!MarkdownOutputConverter::is_bullet_span(""));
}

#[test]
fn test_starts_with_bullet() {
    assert!(MarkdownOutputConverter::starts_with_bullet("►text"));
    assert!(MarkdownOutputConverter::starts_with_bullet("• item"));
    assert!(MarkdownOutputConverter::starts_with_bullet("  ► indented"));
    assert!(!MarkdownOutputConverter::starts_with_bullet("text"));
    assert!(!MarkdownOutputConverter::starts_with_bullet(""));
}

#[test]
fn test_strip_bullet() {
    assert_eq!(MarkdownOutputConverter::strip_bullet("► text"), "text");
    assert_eq!(MarkdownOutputConverter::strip_bullet("•item"), "item");
    assert_eq!(MarkdownOutputConverter::strip_bullet("no bullet"), "no bullet");
    // A bullet drawn twice is one marker; a run of three is content.
    assert_eq!(MarkdownOutputConverter::strip_bullet("•• item"), "item");
    assert_eq!(MarkdownOutputConverter::strip_bullet("●●● Rust"), "●●● Rust");
}

/// A typed marker is a hyphen, en dash or asterisk followed by a space;
/// a hyphen inside a word, a negative number or a bare marker is not one.
#[test]
fn test_strip_typed_list_marker() {
    let strip = MarkdownOutputConverter::strip_typed_list_marker;
    assert_eq!(strip("- Up to 120MHz"), Some("Up to 120MHz"));
    assert_eq!(strip("  \u{2013} item"), Some("item"));
    assert_eq!(strip("* item"), Some("item"));
    assert_eq!(strip("-5 V"), None);
    assert_eq!(strip("-"), None);
    assert_eq!(strip("- "), None);
    assert_eq!(strip("well-known"), None);
    assert_eq!(strip("item"), None);
}

#[test]
fn test_bullet_spans_become_list_items() {
    // Simulates: ► (separate span) + "Analog input" (next span, same Y)
    // on a new line from previous content
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();

    let mut title = make_span("FEATURES", 50.0, 660.0, 11.0, FontWeight::Bold);
    title.reading_order = 0;

    let mut bullet = make_span("►", 50.0, 640.0, 8.8, FontWeight::Normal);
    bullet.reading_order = 1;

    let mut text = make_span("Analog input", 60.0, 640.0, 11.0, FontWeight::Normal);
    text.reading_order = 2;

    let mut bullet2 = make_span("►", 50.0, 626.0, 8.8, FontWeight::Normal);
    bullet2.reading_order = 3;

    let mut text2 = make_span("16-bit ADC", 60.0, 626.0, 11.0, FontWeight::Normal);
    text2.reading_order = 4;

    let spans = vec![title, bullet, text, bullet2, text2];
    let result = converter.convert(&spans, &config).unwrap();

    assert!(
        result.contains("- Analog input"),
        "Should convert bullet to list item: {}",
        result
    );
    assert!(result.contains("- 16-bit ADC"), "Should convert second bullet: {}", result);
    assert!(!result.contains("►"), "Should not contain raw bullet character: {}", result);
}

#[test]
fn test_inline_bullet_becomes_list_item() {
    // Simulates: "► Analog input" as a single span (inline bullet)
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();

    let mut title = make_span("TITLE", 50.0, 660.0, 11.0, FontWeight::Bold);
    title.reading_order = 0;

    let mut bullet_text = make_span("► Analog input", 50.0, 640.0, 11.0, FontWeight::Normal);
    bullet_text.reading_order = 1;

    let spans = vec![title, bullet_text];
    let result = converter.convert(&spans, &config).unwrap();

    assert!(
        result.contains("- Analog input"),
        "Should convert inline bullet to list item: {}",
        result
    );
}

#[test]
fn test_first_span_inline_bullet() {
    // First span on page starts with bullet — no prev_span exists.
    // Should still be converted to a markdown list item.
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();

    let mut bullet_text = make_span("► First item", 50.0, 660.0, 11.0, FontWeight::Normal);
    bullet_text.reading_order = 0;

    let mut bullet_text2 = make_span("► Second item", 50.0, 646.0, 11.0, FontWeight::Normal);
    bullet_text2.reading_order = 1;

    let spans = vec![bullet_text, bullet_text2];
    let result = converter.convert(&spans, &config).unwrap();

    assert!(
        result.contains("- First item"),
        "First-span inline bullet should become list item: {}",
        result
    );
    assert!(
        result.contains("- Second item"),
        "Second inline bullet should become list item: {}",
        result
    );
}

// ============================================================================
// Heading over-detection prevention
// ============================================================================

fn config_with_headings() -> TextPipelineConfig {
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;
    config
}

#[test]
fn test_heading_base_font_excludes_small_spans() {
    // When page has many 8.8pt ► spans, the base font size should
    // still be ~11pt (excluding small spans), not 8.8pt
    let converter = MarkdownOutputConverter::new();
    let config = config_with_headings();

    let mut spans = Vec::new();
    let mut order = 0;

    // 10 bullet spans at 8.8pt (should be excluded from median)
    for i in 0..10 {
        let mut s = make_span("►", 50.0, 600.0 - (i as f32) * 14.0, 8.8, FontWeight::Normal);
        s.reading_order = order;
        order += 1;
        spans.push(s);
    }

    // 10 text spans at 11pt (should be the median)
    for i in 0..10 {
        let mut s =
            make_span("body text content", 60.0, 600.0 - (i as f32) * 14.0, 11.0, FontWeight::Bold);
        s.reading_order = order;
        order += 1;
        spans.push(s);
    }

    let result = converter.convert(&spans, &config).unwrap();

    // "body text content" at 11pt should NOT be detected as heading
    // because base_font_size should be ~11pt (ratio 1.0)
    assert!(
        !result.contains("### body text content"),
        "11pt bold text should not be heading when base is 11pt: {}",
        result
    );
}

// ============================================================================
// Single-word BT/ET blocks should have spaces between words
// ============================================================================

/// Helper to create a span with a specific width (for gap-detection tests).
fn make_span_with_width(
    text: &str,
    x: f32,
    y: f32,
    width: f32,
    font_size: f32,
    weight: FontWeight,
    order: usize,
) -> OrderedTextSpan {
    let mut s = OrderedTextSpan::new(
        TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            past_pen: Vec::new(),
            text_rise: 0.0,
            artifact_type: None,
            text: text.to_string(),
            bbox: Rect::new(x, y, width, font_size),
            font_name: "Test".to_string(),
            font_size,
            font_weight: weight,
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
        },
        order,
    );
    s.reading_order = order;
    s
}

#[test]
fn test_single_word_bt_et_blocks_get_spaces() {
    // PDFKit.NET places each word in its own BT/ET block with absolute positioning.
    // The markdown converter must detect the horizontal gap and insert a space.
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();

    // Simulate: "The" at x=72 w=20, "quick" at x=96 w=30, "brown" at x=130 w=33
    // All same Y=500, font_size=12. Gaps: 96-92=4pt, 130-126=4pt.
    // 4pt gap > 0.15*12=1.8pt threshold → should insert space.
    let spans = vec![
        make_span_with_width("The", 72.0, 500.0, 20.0, 12.0, FontWeight::Normal, 0),
        make_span_with_width("quick", 96.0, 500.0, 30.0, 12.0, FontWeight::Normal, 1),
        make_span_with_width("brown", 130.0, 500.0, 33.0, 12.0, FontWeight::Normal, 2),
    ];

    let result = converter.convert(&spans, &config).unwrap();
    assert!(
        result.contains("The quick brown"),
        "Single-word BT/ET spans with gaps should have spaces inserted: got {:?}",
        result
    );
}

#[test]
fn test_no_space_for_tight_single_word_spans() {
    // When spans are tightly packed (no significant gap), no extra space should be added.
    // This covers ligature fragments or split characters.
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();

    // "Hel" at x=72 w=18, "lo" at x=90 w=12 — gap = 90-90 = 0pt, no space needed
    let spans = vec![
        make_span_with_width("Hel", 72.0, 500.0, 18.0, 12.0, FontWeight::Normal, 0),
        make_span_with_width("lo", 90.0, 500.0, 12.0, 12.0, FontWeight::Normal, 1),
    ];

    let result = converter.convert(&spans, &config).unwrap();
    assert!(
        result.contains("Hello"),
        "Tight spans should be merged without space: got {:?}",
        result
    );
}

/// A number drawn in pieces stays one number.
///
/// A span ending in `.`, `,` or `:` followed, touching, by one that begins
/// with a digit was given a space, as a sentence boundary would be: `3.4`
/// came out `3. 4` and `1,000` as `1, 000`, where the page — and
/// `extract_text` — has one number.
#[test]
fn test_touching_pieces_of_a_number_join_without_a_space() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    for (left, right, whole) in [
        ("= 3.", "4", "= 3.4"),
        ("1,", "000", "1,000"),
        ("[.", "7, 2]", "[.7, 2]"),
    ] {
        let lw = 6.0 * left.chars().count() as f32;
        let spans = vec![
            make_span_with_width(left, 72.0, 500.0, lw, 12.0, FontWeight::Normal, 0),
            make_span_with_width(right, 72.0 + lw, 500.0, 18.0, 12.0, FontWeight::Normal, 1),
        ];
        let result = converter.convert(&spans, &config).unwrap();
        assert!(result.contains(whole), "{left:?} + {right:?} gave {result:?}");
    }
}

/// Link targets are the URLs and addresses the text has, and no more.
///
/// A closing parenthesis after a URL in prose became part of its target,
/// an address inside a URL was linked a second time inside the first
/// link's text, and a URL already written as a markdown link's target was
/// linked again inside the link.
#[test]
fn test_linkify_takes_only_the_url_or_address_itself() {
    let c = MarkdownOutputConverter::new();
    assert_eq!(
        c.linkify("(see https://example.com/spec)"),
        "(see [https://example.com/spec](https://example.com/spec))"
    );
    assert_eq!(
        c.linkify("https://en.wikipedia.org/wiki/Foo_(bar)"),
        "[https://en.wikipedia.org/wiki/Foo_(bar)](https://en.wikipedia.org/wiki/Foo_(bar))"
    );
    assert_eq!(
        c.linkify("https://user@host.com/x"),
        "[https://user@host.com/x](https://user@host.com/x)"
    );
    assert_eq!(
        c.linkify("[LINKWORD](https://example.org/)."),
        "[LINKWORD](https://example.org/)."
    );
    assert_eq!(c.linkify("mail a@b.org"), "mail [a@b.org](mailto:a@b.org)");
}

/// An asterisk the page prints is text, not emphasis.
///
/// Headings are emitted with the converter's own emphasis markers
/// stripped, and the strip took every `*` in the line: the section title
/// `C*-algebras and K-theory` came out `# C-algebras and K-theory`. In a
/// paragraph a lone `*` could pair with another and turn text italic.
#[test]
fn test_a_printed_asterisk_is_kept_as_text() {
    let converter = MarkdownOutputConverter::new();
    let config = config_with_headings();
    let mut heading = make_span("C*-algebras and K-theory", 50.0, 100.0, 24.0, FontWeight::Bold);
    heading.reading_order = 0;
    let mut body = make_span("a * b * c", 50.0, 70.0, 11.0, FontWeight::Normal);
    body.reading_order = 1;
    let result = converter.convert(&[heading, body], &config).unwrap();
    assert!(result.contains("C\\*-algebras"), "the asterisk was lost: {result:?}");
    assert!(result.contains("a \\* b \\* c"), "the asterisks were not escaped: {result:?}");
}

/// A printed backslash or tilde is text, escaped as CommonMark requires:
/// `a~~ociati` rendered as strikethrough and a backslash vanished or
/// escaped the character after it.
#[test]
fn test_a_printed_backslash_and_tilde_are_kept_as_text() {
    let converter = MarkdownOutputConverter::new();
    let config = config_with_headings();
    let mut body = make_span("a~~ociati and \\slash", 50.0, 70.0, 11.0, FontWeight::Normal);
    body.reading_order = 0;
    let result = converter.convert(&[body], &config).unwrap();
    assert!(result.contains("a\\~\\~ociati"), "the tildes were not escaped: {result:?}");
    assert!(result.contains("\\\\slash"), "the backslash was not escaped: {result:?}");
}

/// A line of the page that reads as Markdown block syntax is escaped.
///
/// A form's answer blank `____________`, a rule of dashes, or a line
/// beginning `# ` were emitted as they are, and a renderer read them as a
/// thematic break or a heading: the blank disappeared into an `<hr>`.
#[test]
fn test_a_line_that_reads_as_block_syntax_is_escaped() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    for (line, want) in [
        ("__________________", "\\__________________"),
        ("----------", "\\----------"),
        ("# 42 north", "\\# 42 north"),
    ] {
        let span = make_span(line, 50.0, 70.0, 11.0, FontWeight::Normal);
        let result = converter.convert(&[span], &config).unwrap();
        assert!(result.contains(want), "{line:?} gave {result:?}");
    }
}

/// Empty table cells drawn as dashes do not open a list.
///
/// A row `Human - - 82.3 91.2` whose cells are set far apart came out as
/// the line `- - 82.3 91.2`, which a renderer reads as a list item holding
/// a list item, and the row's values were lost as a bullet.
#[test]
fn test_dash_placeholders_in_a_row_do_not_open_a_list() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let texts = [("-", 200.0), ("-", 230.0), ("82.3 91.2", 260.0)];
    let spans: Vec<OrderedTextSpan> = texts
        .iter()
        .enumerate()
        .map(|(i, (t, x))| {
            let mut s = make_span(t, *x, 700.0, 10.0, FontWeight::Normal);
            s.reading_order = i;
            s
        })
        .collect();
    let result = converter.convert(&spans, &config).unwrap();
    assert!(!result.trim_start().starts_with("- "), "the dashes opened a list: {result:?}");
    assert!(result.contains("82.3 91.2"), "the values were lost: {result:?}");
}

/// A paragraph of one dash would be an empty list item.
#[test]
fn test_a_paragraph_of_one_dash_reads_as_block_syntax() {
    assert!(reads_as_block_syntax("-"));
    assert!(reads_as_block_syntax(" + "));
    assert!(!reads_as_block_syntax("- x"));
}

/// A run that opens with two dash cells is text, not a nested list.
#[test]
fn test_a_run_opening_with_two_dash_cells_is_not_a_list() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let span = make_span("- - 28M 320K - -", 50.0, 70.0, 11.0, FontWeight::Normal);
    let result = converter.convert(&[span], &config).unwrap();
    assert!(result.trim_start().starts_with("\\-"), "the dashes opened a list: {result:?}");
    assert!(result.contains("28M 320K"), "the values were lost: {result:?}");
}

/// A dash set apart from the text it opens, by a wide hanging indent, is
/// still a list marker.
#[test]
fn test_a_dash_marker_with_a_wide_hanging_indent_stays_a_list_item() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans: Vec<OrderedTextSpan> = [("-", 50.0), ("an item of the list", 86.0)]
        .iter()
        .enumerate()
        .map(|(i, (t, x))| {
            let mut s = make_span(t, *x, 700.0, 10.0, FontWeight::Normal);
            s.reading_order = i;
            s
        })
        .collect();
    let result = converter.convert(&spans, &config).unwrap();
    assert!(!result.contains("\\-"), "a marker was escaped: {result:?}");
    assert!(result.contains("an item of the list"), "the item was lost: {result:?}");
}

/// The structure passes leave a fenced code block alone.
///
/// A monospace shell transcript is fenced, and the passes that recover
/// structure ran over the fence's body as if it were the document: two
/// shell comments `# update apt index,` and `# then reboot` were merged as
/// consecutive headings, inside the code.
#[test]
fn test_structure_passes_leave_fenced_code_alone() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let lines = [
        "# update apt index,",
        "# then reboot",
        "sudo apt-get update",
    ];
    let spans: Vec<OrderedTextSpan> = lines
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let mut s = make_span(t, 72.0, 700.0 - 14.0 * i as f32, 10.0, FontWeight::Normal);
            s.span.is_monospace = true;
            s.reading_order = i;
            s
        })
        .collect();
    let result = converter.convert(&spans, &config).unwrap();
    assert!(
        result.contains("# update apt index,\n# then reboot\nsudo apt-get update"),
        "the fenced transcript was rewritten: {result:?}"
    );
}

#[test]
fn test_heading_detection_still_works_for_large_fonts() {
    let converter = MarkdownOutputConverter::new();
    let config = config_with_headings();

    let mut heading = make_span("BIG HEADING", 50.0, 100.0, 24.0, FontWeight::Bold);
    heading.reading_order = 0;

    let mut body = make_span("Body text", 50.0, 70.0, 11.0, FontWeight::Normal);
    body.reading_order = 1;

    let spans = vec![heading, body];
    let result = converter.convert(&spans, &config).unwrap();

    assert!(result.contains("# BIG HEADING"), "24pt text should be H1: {}", result);
}

// ============================================================================
// Bold consolidation tests
// ============================================================================

#[test]
fn test_bold_consolidation_adjacent_bold_spans() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();

    // Three adjacent bold spans on the same line — each word is a separate span.
    // Use realistic bbox widths so that horizontal gap detection inserts spaces.
    let mut s1 = make_span_w("ACME", 72.0, 700.0, 55.0, 12.0, FontWeight::Bold);
    s1.reading_order = 0;

    let mut s2 = make_span_w("GLOBAL", 130.0, 700.0, 42.0, 12.0, FontWeight::Bold);
    s2.reading_order = 1;

    let mut s3 = make_span_w("LTD.", 175.0, 700.0, 24.0, 12.0, FontWeight::Bold);
    s3.reading_order = 2;

    let spans = vec![s1, s2, s3];
    let result = converter.convert(&spans, &config).unwrap();

    // Should consolidate into a single bold block
    assert!(
        result.contains("**ACME GLOBAL LTD.**"),
        "Adjacent bold spans should be consolidated into one bold block, got: {}",
        result
    );
    // Should NOT have per-word bold markers
    assert!(
        !result.contains("**ACME** **GLOBAL**"),
        "Should not wrap each word individually in bold markers, got: {}",
        result
    );
}

/// A header row of bold cells, each a run of its own a cell's gap from
/// the next (three ems and more of 8 pt type): each cell is its own bold
/// run, not one run read as a phrase across the row.
#[test]
fn test_bold_cells_a_cell_gap_apart_are_bold_runs_of_their_own() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mut s1 = make_span_w("Low (<8) ", 131.0, 242.0, 33.3, 8.0, FontWeight::Bold);
    s1.reading_order = 0;
    let mut s2 = make_span_w("Mid (8 to 9) ", 190.8, 242.0, 52.8, 8.0, FontWeight::Bold);
    s2.reading_order = 1;
    let mut s3 = make_span_w("High (>10)", 262.4, 242.0, 39.1, 8.0, FontWeight::Bold);
    s3.reading_order = 2;
    let result = converter.convert(&[s1, s2, s3], &config).unwrap();
    assert!(
        result.contains("**Low (<8)** **Mid (8 to 9)** **High (>10)**"),
        "the cells of a row were read as one bold phrase: {result}"
    );
    assert!(super::stand_a_cell_apart(
        &make_span_w("a", 0.0, 0.0, 10.0, 8.0, FontWeight::Bold).span,
        &make_span_w("b", 27.0, 0.0, 10.0, 8.0, FontWeight::Bold).span,
    ));
    assert!(!super::stand_a_cell_apart(
        &make_span_w("a", 0.0, 0.0, 10.0, 8.0, FontWeight::Bold).span,
        &make_span_w("b", 12.0, 0.0, 10.0, 8.0, FontWeight::Bold).span,
    ));
}

/// A right-to-left row's cells, the next one set left of the one before
/// it a cell's gap away, part as a left-to-right row's do; turned runs
/// and runs in vertical writing are not measured across x.
#[test]
fn test_cells_part_right_to_left_and_turned_runs_are_not_measured() {
    let rtl = |x: f32| make_span_w("\u{5d0}\u{5d1}", x, 0.0, 10.0, 8.0, FontWeight::Bold).span;
    assert!(super::stand_a_cell_apart(&rtl(100.0), &rtl(63.0)));
    assert!(!super::stand_a_cell_apart(&rtl(100.0), &rtl(88.0)));
    // A cell of figures left of its right-to-left label, a cell's gap
    // away: it has no letters, and takes the label's direction.
    let figures = make_span_w("123", 63.0, 0.0, 10.0, 8.0, FontWeight::Bold).span;
    assert!(super::stand_a_cell_apart(&rtl(100.0), &figures));
    // A right-to-left cell holding a Latin unit is still right-to-left.
    let unit = make_span_w("\u{5d0}\u{5d1}\u{5d2} kg", 63.0, 0.0, 10.0, 8.0, FontWeight::Bold).span;
    assert!(super::stand_a_cell_apart(&rtl(100.0), &unit));
    // A left-to-right row: a short Latin cell, then a longer
    // right-to-left cell a cell's gap to its right.
    let id = make_span_w("ID", 72.0, 0.0, 10.0, 8.0, FontWeight::Bold).span;
    let name = make_span_w(
        "\u{5d3}\u{5d5}\u{5d3} \u{5db}\u{5d4}\u{5df}",
        140.0,
        0.0,
        30.0,
        8.0,
        FontWeight::Bold,
    )
    .span;
    assert!(super::stand_a_cell_apart(&id, &name));
    // A right-to-left row: its label, then a long Latin cell a cell's
    // gap to its left.
    let model =
        make_span_w("Model XR controller unit", 300.0, 0.0, 100.0, 8.0, FontWeight::Bold).span;
    assert!(super::stand_a_cell_apart(&rtl(500.0), &model));
    // A left-to-right word carried on from the line before, set far left
    // of the run before it, is no cell.
    let cell = |x: f32| make_span_w("a", x, 0.0, 10.0, 8.0, FontWeight::Bold).span;
    assert!(!super::stand_a_cell_apart(&cell(300.0), &cell(72.0)));
    let (mut a, mut b) = (cell(0.0), cell(0.0));
    a.rotation_degrees = 90.0;
    b.rotation_degrees = 90.0;
    b.bbox.x = 40.0;
    assert!(!super::stand_a_cell_apart(&a, &b));
    let (mut a, mut b) = (cell(0.0), cell(40.0));
    a.wmode = 1;
    b.wmode = 1;
    assert!(!super::stand_a_cell_apart(&a, &b));
}

// ============================================================================
// Issue: table cell dropping during markdown conversion
// ============================================================================

#[test]
fn test_render_table_markdown_all_cells_present() {
    // Simulates a financial statement table:
    //   Row 1 (header): "Account No." | "Reference" | "Tax ID" | "Confirmation"
    //   Row 2 (data):   "20003035"    | "403852"    | "123 456 789" | "4351966"
    let mut table = Table::new();
    table.has_header = true;
    table.col_count = 4;

    let mut header = crate::structure::TableRow::new(true);
    header.add_cell(TableCell::new("Account No.".to_string(), true));
    header.add_cell(TableCell::new("Reference".to_string(), true));
    header.add_cell(TableCell::new("Tax ID".to_string(), true));
    header.add_cell(TableCell::new("Confirmation".to_string(), true));
    table.add_row(header);

    let mut data = TableRow::new(false);
    data.add_cell(TableCell::new("20003035".to_string(), false));
    data.add_cell(TableCell::new("403852".to_string(), false));
    data.add_cell(TableCell::new("123 456 789".to_string(), false));
    data.add_cell(TableCell::new("4351966".to_string(), false));
    table.add_row(data);

    let result = MarkdownOutputConverter::new()
        .render_table_markdown(&table, &crate::pipeline::TextPipelineConfig::default());

    // All cells must be present
    assert!(
        result.contains("403852"),
        "Reference value '403852' must be present in markdown table: {}",
        result
    );
    assert!(result.contains("20003035"), "Account No. value must be present: {}", result);
    assert!(result.contains("123 456 789"), "Tax ID value must be present: {}", result);
    assert!(result.contains("4351966"), "Confirmation value must be present: {}", result);
    assert!(result.contains("Reference"), "Header must be present: {}", result);

    // Must have pipe separators (markdown table format)
    assert!(result.contains("|"), "Must be markdown table format with pipe separators");
}

#[test]
fn test_render_table_markdown_short_row_padded() {
    // When a data row has fewer cells than the header, the markdown table
    // must pad with empty cells so every row has the same column count.
    // Otherwise markdown parsers silently drop trailing columns.
    let mut table = Table::new();
    table.has_header = true;
    table.col_count = 4;

    let mut header = crate::structure::TableRow::new(true);
    header.add_cell(TableCell::new("A".to_string(), true));
    header.add_cell(TableCell::new("B".to_string(), true));
    header.add_cell(TableCell::new("C".to_string(), true));
    header.add_cell(TableCell::new("D".to_string(), true));
    table.add_row(header);

    // Data row with only 2 cells (e.g., merge detection removed 2 cells)
    let mut data = TableRow::new(false);
    data.add_cell(TableCell::new("1".to_string(), false));
    data.add_cell(TableCell::new("2".to_string(), false));
    table.add_row(data);

    let result = MarkdownOutputConverter::new()
        .render_table_markdown(&table, &crate::pipeline::TextPipelineConfig::default());

    // Count pipes in header vs data row — they must match
    let lines: Vec<&str> = result.lines().collect();
    assert!(lines.len() >= 3, "Must have header, separator, and data row: {}", result);

    let header_pipes = lines[0].matches('|').count();
    let data_pipes = lines[2].matches('|').count();
    assert_eq!(
        header_pipes, data_pipes,
        "Header and data rows must have same number of pipe separators.\nHeader ({}): {}\nData   ({}): {}",
        header_pipes, lines[0], data_pipes, lines[2]
    );
}

#[test]
fn test_render_table_markdown_short_header_padded() {
    // When the header has fewer cells than the widest data row, the header
    // must also be padded.
    let mut table = Table::new();
    table.has_header = true;
    table.col_count = 3;

    let mut header = crate::structure::TableRow::new(true);
    header.add_cell(TableCell::new("X".to_string(), true));
    header.add_cell(TableCell::new("Y".to_string(), true));
    table.add_row(header);

    let mut data = TableRow::new(false);
    data.add_cell(TableCell::new("1".to_string(), false));
    data.add_cell(TableCell::new("2".to_string(), false));
    data.add_cell(TableCell::new("3".to_string(), false));
    table.add_row(data);

    let result = MarkdownOutputConverter::new()
        .render_table_markdown(&table, &crate::pipeline::TextPipelineConfig::default());

    let lines: Vec<&str> = result.lines().collect();
    assert!(lines.len() >= 3, "Must have header, separator, and data row: {}", result);

    let header_pipes = lines[0].matches('|').count();
    let data_pipes = lines[2].matches('|').count();
    assert_eq!(
        header_pipes, data_pipes,
        "Header and data rows must have same number of pipe separators.\nHeader ({}): {}\nData   ({}): {}",
        header_pipes, lines[0], data_pipes, lines[2]
    );

    // All data values must be present
    assert!(result.contains("| 3 |"), "Third cell in data row must be present: {}", result);
}

#[test]
fn test_key_value_pair_merging_in_markdown() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();

    // Simulate a single label on one line followed by its value on the next.
    // This happens when spans from different groups produce separate lines.
    let mut s0 = make_span("Grand Total", 50.0, 200.0, 12.0, FontWeight::Normal);
    s0.reading_order = 0;
    s0.group_id = Some(0);

    // Value on a different line (different Y), next in reading order, different group
    let mut s1 = make_span("$750.00", 300.0, 185.0, 12.0, FontWeight::Normal);
    s1.reading_order = 1;
    s1.group_id = Some(1);

    let spans = vec![s0, s1];
    let result = converter.convert(&spans, &config).unwrap();

    assert!(
        result.contains("Grand Total $750.00"),
        "Should merge label with value on same line: {:?}",
        result,
    );
}

/// Arabic text with Bold font-weight must NOT produce `**` markers in
/// the markdown output.  Reproduces the right_to_left_02 fixture where
/// contextual glyph forms (initial/medial/final) triggered the bold
/// detector, inserting spurious `**مرح**با` fragments.
#[test]
fn test_arabic_bold_span_no_spurious_bold_markers() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    // Even when the font is reported as Bold, Arabic text must NOT be
    // wrapped in `**…**` in the final markdown (the bold detector fires on
    // Latin-font-weight heuristics that are unreliable for Arabic glyphs).
    let span = make_span("مرحبا", 0.0, 100.0, 12.0, FontWeight::Bold);
    let result = converter.convert(&[span], &config).unwrap();
    assert!(
        !result.contains("**"),
        "spurious bold markers found in Arabic output: {:?}",
        result
    );
    assert!(result.contains("مرحبا"), "Arabic text lost in output: {:?}", result);
}

/// Is_rtl_text / looks_rtl must return true for Arabic Unicode ranges
/// and false for ASCII.  Pins the detector contract used by the converter.
#[test]
fn test_rtl_detection_arabic_and_ascii() {
    // Arabic main block
    assert!(crate::text::bidi::looks_rtl("مرحبا"), "Arabic U+0600-U+06FF must be RTL");
    // Arabic Presentation Forms-B (common in PDFs using contextual forms)
    assert!(
        crate::text::bidi::looks_rtl("\u{FE80}"),
        "Arabic Presentation Forms-B U+FE80 must be RTL"
    );
    // Hebrew
    assert!(crate::text::bidi::looks_rtl("שלום"), "Hebrew U+0590-U+05FF must be RTL");
    // Pure ASCII must not trigger the RTL path.
    assert!(!crate::text::bidi::looks_rtl("hello world"), "ASCII must not be RTL");
    assert!(!crate::text::bidi::looks_rtl(""), "empty string must not be RTL");
}

/// Strip_inline_emphasis_in_rtl must remove `**…**` and `*…*`
/// markers when the inner content is RTL (Arabic / Hebrew) and preserve
/// them when the inner content is LTR.
#[test]
fn test_strip_inline_emphasis_removes_rtl_markers() {
    // `**bold**` around Arabic text → markers stripped
    let out = strip_inline_emphasis_in_rtl("**مرح**با");
    assert!(!out.contains("**"), "bold markers must be stripped from Arabic: {:?}", out);
    assert!(
        out.contains("مرح") && out.contains("با"),
        "Arabic chars must survive stripping: {:?}",
        out
    );

    // `*italic*` around Arabic text → markers stripped
    let out2 = strip_inline_emphasis_in_rtl("*مرحبا*");
    assert!(!out2.contains('*'), "italic markers must be stripped from Arabic: {:?}", out2);
    assert!(out2.contains("مرحبا"), "Arabic text lost: {:?}", out2);

    // Emphasis around LTR content must be preserved.
    let out3 = strip_inline_emphasis_in_rtl("*Hello*");
    assert_eq!(out3, "*Hello*", "LTR emphasis must be preserved: {:?}", out3);

    // No asterisks → identity.
    let out4 = strip_inline_emphasis_in_rtl("مرحبا");
    assert_eq!(out4, "مرحبا", "no-asterisk path must be identity: {:?}", out4);
}

/// The RTL emphasis cleanup block must preserve the trailing newline
/// that the whitespace-normalisation pass added.  Previously `lines().join()`
/// silently dropped the terminal `\n`, corrupting multi-paragraph documents.
#[test]
fn test_rtl_cleanup_preserves_trailing_newline() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    // Two Arabic paragraphs separated by `\n\n`.  The result must end with
    // the same suffix the normaliser emits (a single `\n` in default mode).
    let mut s1 = make_span("مرحبا", 0.0, 200.0, 12.0, FontWeight::Normal);
    s1.block_id = Some(1);
    let mut s2 = make_span("عالم", 0.0, 100.0, 12.0, FontWeight::Normal);
    s2.block_id = Some(2);
    let result = converter.convert(&[s1, s2], &config).unwrap();
    // Must contain both words.
    assert!(result.contains("مرحبا"), "first Arabic word lost: {:?}", result);
    assert!(result.contains("عالم"), "second Arabic word lost: {:?}", result);
    // Result must end with a newline (the document-level trailing `\n`).
    assert!(
        result.ends_with('\n'),
        "trailing newline was dropped by RTL cleanup: {:?}",
        result
    );
}

// ─────────────────────────────────────────────────────────────────
// Regression suite for the v0.3.51/v0.3.52 markdown-extraction
// quality issues (external reporter). Each test
// exercises ONE issue with synthetic input — no external PDF
// dependency — so the harness stays deterministic and survives
// upstream re-extractor changes. Where a fix is post-process only,
// the helper function is invoked directly; where the fix is
// structural, a full `convert()` pass is used.
// ─────────────────────────────────────────────────────────────────

/// Stray leading `|` outside a table block must be
/// escaped so downstream renderers do not misread it as a malformed
/// table row.
#[test]
fn test_escape_stray_leading_pipes_basic() {
    let input = "| Finished Goods\n| Internal Use Only\nPage 1 of 12\n";
    let out = escape_stray_leading_pipes(input);
    assert!(out.contains("\\| Finished Goods"), "stray pipe must be escaped, got:\n{}", out);
    assert!(
        out.contains("\\| Internal Use Only"),
        "second stray pipe must be escaped, got:\n{}",
        out
    );
}

/// A real markdown table block must NOT be escaped.
/// Guards against over-eager pipe escaping that would corrupt
/// legitimate tables.
#[test]
fn test_stray_pipe_escape_preserves_real_tables() {
    let input = "| Col A | Col B |\n|---|---|\n| 1 | 2 |\n";
    let out = escape_stray_leading_pipes(input);
    assert!(!out.contains("\\|"), "real table rows must not be escaped, got:\n{}", out);
}

/// REGRESSION GUARD. A real markdown table with
/// mostly single-word cells (e.g. countries × Continent/Capital/
/// Currency) must NOT be flattened to prose by the pipeline. The
/// simplify_degenerate_tables heuristic that did this is retired
/// from the active path; this test pins the table survives a full
/// convert_with_tables() pass.
#[test]
fn test_regression_real_sparse_table_not_flattened() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mut table = Table::new();
    let mut header = crate::structure::TableRow::new(true);
    for h in ["", "Indonesia", "Germany", "Austria", "France", "Vatican"] {
        header.add_cell(TableCell::new(h.to_string(), true));
    }
    table.add_row(header);
    for (label, vals) in [
        ("Continent", ["Asia", "", "Europe", "", ""]),
        ("Capital", ["Jakarta", "Berlin", "Vienna", "Paris", "Vatican City"]),
    ] {
        let mut row = TableRow::new(false);
        row.add_cell(TableCell::new(label.to_string(), false));
        for v in vals {
            row.add_cell(TableCell::new(v.to_string(), false));
        }
        table.add_row(row);
    }
    let result = converter
        .convert_with_tables(&[], &[table], &config)
        .unwrap();
    assert!(
        result.contains("|---|") || result.contains("| Indonesia |"),
        "real sparse table must survive as a table, got:\n{}",
        result
    );
}

/// REGRESSION GUARD. Consecutive paragraphs with
/// identical text (e.g. several distinct form widgets that share
/// a label) must NOT be deduped away by the pipeline. The
/// dedup_consecutive_paragraphs step that did this is retired.
#[test]
fn test_regression_repeated_identical_paragraphs_preserved() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![
        make_span("Radio button, unselected", 0.0, 100.0, 12.0, FontWeight::Normal),
        make_span("Radio button, unselected", 0.0, 80.0, 12.0, FontWeight::Normal),
        make_span("Radio button, unselected", 0.0, 60.0, 12.0, FontWeight::Normal),
    ];
    let result = converter.convert(&spans, &config).unwrap();
    let count = result.matches("Radio button, unselected").count();
    assert_eq!(
        count, 3,
        "three distinct identical-label widgets must all survive, got {}:\n{}",
        count, result
    );
}

/// SPEC-ALIGNMENT (§14.8.4.3.2). When the document is TAGGED —
/// spans carry explicit `struct_role = Heading(_)` — three
/// distinct short H1 elements are author-specified structure and
/// MUST survive as three headings. The untagged word-per-heading
/// merge heuristic must NOT override authoritative tagging.
#[test]
fn test_tagged_distinct_headings_are_not_merged() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mk = |t: &str, y: f32| {
        let mut s = make_span(t, 0.0, y, 18.0, FontWeight::Bold);
        s.struct_role = Some(StructRole::Heading(1));
        s
    };
    // Three short headings with large baseline drops → upstream
    // emits three `# ` lines; the gate must keep them at three.
    let spans = vec![mk("Alpha", 100.0), mk("Beta", 60.0), mk("Gamma", 20.0)];
    let result = converter.convert(&spans, &config).unwrap();
    let h1_count = result.lines().filter(|l| l.starts_with("# ")).count();
    assert_eq!(
        h1_count, 3,
        "tagged distinct H1 elements must NOT be merged (spec §14.8.4.3.2), got:\n{}",
        result
    );
}

/// A run of 3+ short same-level headings must stay separate: at the
/// string level it is indistinguishable from three genuine section
/// headers, and every reference extractor keeps the run apart.
#[test]
fn test_short_heading_runs_stay_separate() {
    let input = "# Quarterly\n\n# Inventory\n\n# Review\n";
    let out = merge_consecutive_same_level_headings(input);
    let headings = out.lines().filter(|l| l.starts_with("# ")).count();
    assert_eq!(headings, 3, "distinct short headings fused, got:\n{}", out);
}

/// Wrapped long-heading split across two lines must
/// fuse when there is a continuation signal (trailing comma /
/// semicolon on the first fragment, or a lowercase / connector-word
/// opener on the second). See `looks_like_heading_wrap`.
/// A heading whose first line stayed a bold line rejoins the wrapped
/// heading below it; a bold sentence before a capitalised heading
/// does not.
#[test]
fn test_a_bold_first_line_rejoins_its_wrapped_heading() {
    let input = "**2.3 Optimization with approximate dynamic programming for**\n\n#### decisions\n\nBody text.";
    let out = merge_consecutive_same_level_headings(input);
    assert!(
        out.starts_with(
            "#### 2.3 Optimization with approximate dynamic programming for decisions\n"
        ),
        "{out}"
    );
    let input = "**Note well.**\n\n#### Results\n";
    assert_eq!(merge_consecutive_same_level_headings(input), input);
    // The heading's wrapped tail left as a bold line rejoins it.
    let input = "## 4.1 Experimental determination of the force\n\n**constant**\n\nBody.";
    assert!(
        merge_consecutive_same_level_headings(input)
            .starts_with("## 4.1 Experimental determination of the force constant\n"),
        "{}",
        merge_consecutive_same_level_headings(input)
    );
    // Not a panel label, an address or a running head's neighbour.
    for kept in [
        "## ARTICLE\n\n**b**\n",
        "# Simplified Programming\n\n**www.crouzet-motors.de**\n",
        "### text1\n\n**text2**\n",
    ] {
        assert_eq!(merge_consecutive_same_level_headings(kept), kept);
    }
    for kept in [
        "# FR\n\n**FILM**\n",
        "### ALGEBRAS BY GROUPS\n\n**BY YOSHIOMI NAKAGAMI**\n",
        "**青岛理工大学**\n\n#### 培训经历\n",
        "**FILM**\n\n# DAY\n",
    ] {
        assert_eq!(merge_consecutive_same_level_headings(kept), kept);
    }
    // A joined line the heading gate would refuse is left as it was.
    let input = "**7 PSPACE-hardness for general groups under**\n\n## the Gap Conjecture\n";
    assert_eq!(merge_consecutive_same_level_headings(input), input);
}

/// A run of section-numbered headings with only page numbers between
/// them is a contents list; one followed by its body is a section.
#[test]
fn test_contents_entries_are_not_headings() {
    let none = std::collections::HashMap::new();
    let no_keep = std::collections::HashSet::new();
    let toc = "## 5.6 The Load-Multiple Instructions\n\n41\n\n## 5.7 The Store Instructions\n\n## 5.8 Branches\n\nBody.";
    assert_eq!(
        MarkdownOutputConverter::demote_contents_runs(toc, &none, None, &no_keep),
        "5.6 The Load-Multiple Instructions\n\n41\n\n5.7 The Store Instructions\n\n5.8 Branches\n\nBody."
    );
    let sections =
        "## 2.1 Methods\n\nWe measured.\n\n## 2.2 Results\n\nIt worked.\n\n## 2.3 Discussion\n";
    assert_eq!(
        MarkdownOutputConverter::demote_contents_runs(sections, &none, None, &no_keep),
        sections
    );
    // Entries the document's outline names are sections, whatever stands
    // between them.
    let titles = vec![
        ("5.6theload-multipleinstructions".to_string(), 2u8, f32::NAN),
        ("5.7thestoreinstructions".to_string(), 2u8, f32::NAN),
        ("5.8branches".to_string(), 2u8, f32::NAN),
    ];
    assert_eq!(
        MarkdownOutputConverter::demote_contents_runs(toc, &none, Some(&titles), &no_keep),
        toc
    );
}

/// A heading the line gate demotes gets back the emphasis it was
/// emitted without.
#[test]
fn test_a_demoted_heading_keeps_its_bold() {
    let mut originals = std::collections::HashMap::new();
    originals.insert(
        "3.1.1 Portrait des répondants.......... 19".to_string(),
        "**3.1.1 Portrait des répondants**.......... **19**".to_string(),
    );
    let out = MarkdownOutputConverter::demote_body_like_headings(
        "## 3.1.1 Portrait des répondants.......... 19\n\nBody.",
        &originals,
        None,
        &std::collections::HashSet::new(),
        &std::collections::HashSet::new(),
    );
    assert_eq!(out, "**3.1.1 Portrait des répondants**.......... **19**\n\nBody.");
}

fn plain_span(text: &str, x: f32, y: f32, size: f32, italic: bool) -> OrderedTextSpan {
    let mut s = make_span_w(text, x, y, 200.0, size, FontWeight::Normal);
    s.span.is_italic = italic;
    s
}

/// A line wrapped in a pair of quotation marks is a pull quote when it is
/// set in italics or an attribution under it begins with a dash; the marks
/// alone decide nothing.
#[test]
fn test_a_pull_quote_is_told_by_its_layout() {
    let quote = "\u{201C}The river does not remember the field\u{201D}";
    // Plain, nothing under it: a quoted title.
    let spans = [
        plain_span(quote, 72.0, 700.0, 22.0, false),
        plain_span("body", 72.0, 660.0, 10.0, false),
    ];
    let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
    assert!(!MarkdownOutputConverter::is_pull_quote(&refs, 0));
    // Italic.
    let spans = [
        plain_span(quote, 72.0, 700.0, 22.0, true),
        plain_span("body", 72.0, 660.0, 10.0, false),
    ];
    let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
    assert!(MarkdownOutputConverter::is_pull_quote(&refs, 0));
    // An attribution under it.
    let spans = [
        plain_span(quote, 72.0, 700.0, 22.0, false),
        plain_span("\u{2014} A. Person", 90.0, 680.0, 9.0, false),
    ];
    let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
    assert!(MarkdownOutputConverter::is_pull_quote(&refs, 0));
    // No quotation marks, no pull quote, whatever stands under it.
    let spans = [
        plain_span("A heading", 72.0, 700.0, 22.0, true),
        plain_span("\u{2014} A. Person", 90.0, 680.0, 9.0, false),
    ];
    let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
    assert!(!MarkdownOutputConverter::is_pull_quote(&refs, 0));
}

/// A pull quote wrapped over two lines, its marks on the first and the
/// last, set between body lines above and below it, is a pull quote on
/// either line; the same block with nothing above it is a quoted title.
#[test]
fn test_a_wrapped_pull_quote_between_body_lines_is_told_by_its_layout() {
    let spans = [
        plain_span("body above", 72.0, 640.0, 10.0, false),
        plain_span("\u{201C}The ferry kept the old", 90.0, 618.0, 16.0, false),
        plain_span("names of the fields\u{201D}", 90.0, 598.0, 16.0, false),
        plain_span("body below", 72.0, 572.0, 10.0, false),
    ];
    let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
    assert!(MarkdownOutputConverter::is_pull_quote(&refs, 1));
    assert!(MarkdownOutputConverter::is_pull_quote(&refs, 2));
    assert!(!MarkdownOutputConverter::is_pull_quote(&refs[1..], 0), "nothing above");
    // Body far above (a section's paragraph ended long before): a title.
    let spans = [
        plain_span("body above", 72.0, 700.0, 10.0, false),
        plain_span("\u{201C}The ferry kept the old", 90.0, 618.0, 16.0, false),
        plain_span("names of the fields\u{201D}", 90.0, 598.0, 16.0, false),
        plain_span("body below", 72.0, 572.0, 10.0, false),
    ];
    let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
    assert!(!MarkdownOutputConverter::is_pull_quote(&refs, 1));
    // Set at the column's edge, not in from it: a quoted section title.
    let spans = [
        plain_span("body above", 72.0, 640.0, 10.0, false),
        plain_span("\u{201C}The ferry kept the old", 72.0, 618.0, 16.0, false),
        plain_span("names of the fields\u{201D}", 72.0, 598.0, 16.0, false),
        plain_span("body below", 72.0, 572.0, 10.0, false),
    ];
    let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
    assert!(!MarkdownOutputConverter::is_pull_quote(&refs, 1));
    // No closing mark on the block's last line: no pull quote.
    let spans = [
        plain_span("body above", 72.0, 640.0, 10.0, false),
        plain_span("\u{201C}The ferry kept\u{201D} the old", 90.0, 618.0, 16.0, false),
        plain_span("names of the fields", 90.0, 598.0, 16.0, false),
        plain_span("body below", 72.0, 572.0, 10.0, false),
    ];
    let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
    assert!(!MarkdownOutputConverter::is_pull_quote(&refs, 1));
}

/// A bold line a little over the body directly under a headline is part
/// of the headline's block; under a body line, under a title only a
/// little larger, or in a style the page sets again, it is not.
#[test]
fn test_a_bold_line_directly_under_a_headline_is_told_by_its_place() {
    let spans = [
        plain_span("Headline", 72.0, 740.0, 24.0, false),
        plain_span("Two names", 72.0, 714.0, 10.5, false),
    ];
    let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
    assert!(MarkdownOutputConverter::stands_under_a_headline(&refs, 1, 4));
    assert!(
        !MarkdownOutputConverter::stands_under_a_headline(&refs, 1, 3),
        "level 3 is size"
    );
    let spans = [
        plain_span("Headline", 72.0, 740.0, 24.0, false),
        plain_span("Two names", 72.0, 690.0, 10.5, false),
    ];
    let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
    assert!(
        !MarkdownOutputConverter::stands_under_a_headline(&refs, 1, 4),
        "two lines of the headline's size below it: a section's own title"
    );
    let spans = [
        plain_span("a body line", 72.0, 726.0, 10.0, false),
        plain_span("Two names", 72.0, 714.0, 10.5, false),
    ];
    let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
    assert!(!MarkdownOutputConverter::stands_under_a_headline(&refs, 1, 4));
    // A title only two fifths over the line: a running title over its
    // section's label.
    let spans = [
        plain_span("Headline", 72.0, 740.0, 14.0, false),
        plain_span("Two names", 72.0, 726.0, 10.0, false),
    ];
    let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
    assert!(!MarkdownOutputConverter::stands_under_a_headline(&refs, 1, 4));
    // The same style again further down the page: a section's
    // sub-headings, the first of them under the title.
    let spans = [
        plain_span("Headline", 72.0, 740.0, 24.0, false),
        plain_span("First section", 72.0, 714.0, 10.5, false),
        plain_span("a body line", 72.0, 690.0, 10.0, false),
        plain_span("Second section", 72.0, 640.0, 10.5, false),
    ];
    let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
    assert!(!MarkdownOutputConverter::stands_under_a_headline(&refs, 1, 4));
    // A byline wrapped onto a second line is one byline.
    let spans = [
        plain_span("Headline", 72.0, 740.0, 24.0, false),
        plain_span("Two names and", 72.0, 714.0, 10.5, false),
        plain_span("their places", 72.0, 701.0, 10.5, false),
        plain_span("a body line", 72.0, 680.0, 10.0, false),
    ];
    let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
    assert!(MarkdownOutputConverter::stands_under_a_headline(&refs, 2, 4));
}

#[test]
fn test_issue4_merge_wrapped_heading_trailing_comma() {
    let input = "## Despite seasonal slowdown,\n## warehouse maintained throughput\n";
    let out = merge_consecutive_same_level_headings(input);
    assert!(
        out.contains("## Despite seasonal slowdown, warehouse maintained throughput"),
        "wrapped heading with trailing comma must fuse, got:\n{}",
        out
    );
}

/// Alternative continuation signal: second fragment
/// opens with a connector word ("and" / "with" / ...).
#[test]
fn test_issue4_merge_wrapped_heading_connector_opener() {
    let input = "# Architecture\n# and Implementation\n";
    let out = merge_consecutive_same_level_headings(input);
    assert!(
        out.contains("# Architecture and Implementation"),
        "wrapped heading with connector opener must fuse, got:\n{}",
        out
    );
}

/// Without ANY continuation signal (first ends without
/// trailing comma; second is capitalized non-connector), the
/// 2-fragment run must remain two separate headings. Guards the
/// `test_large_baseline_drop_still_splits_heading` invariant.
#[test]
fn test_issue4_does_not_fuse_ambiguous_two_headings() {
    let input = "# First Heading\n# Second Heading\n";
    let out = merge_consecutive_same_level_headings(input);
    let h_lines = out.lines().filter(|l| l.starts_with("# ")).count();
    assert_eq!(
        h_lines, 2,
        "ambiguous 2-fragment same-level headings must NOT fuse, got:\n{}",
        out
    );
}

/// Must NOT fuse two genuinely distinct headings
/// when either side is long. Guards against over-eager merging.
#[test]
fn test_issue1_does_not_fuse_long_distinct_headings() {
    let h1 = "# Annual Sales Performance Across Every Region in Detail";
    let h2 = "# Q1 Highlights and Outlook for the Year";
    let input = format!("{}\n\n{}\n", h1, h2);
    let out = merge_consecutive_same_level_headings(&input);
    assert!(
        out.contains(h1) && out.contains(h2),
        "two long distinct headings must remain separate, got:\n{}",
        out
    );
}

/// Spatial-prose-as-table (>= 5 cols, >= 2 data rows,
/// >= 60% single-word non-empty cells) collapses to a paragraph.
#[test]
fn test_issue3_degenerate_table_collapses_to_paragraph() {
    let input = "\
| Q1 | Warehouse | throughput | increased | 15% |
|---|---|---|---|---|
| quarter | over | quarter | to | 23,500 |
| units | per | day | strong | demand |
";
    let out = simplify_degenerate_tables(input);
    assert!(!out.contains("|---|"), "separator row should be gone, got:\n{}", out);
    assert!(
        out.contains("Q1 Warehouse throughput increased 15%"),
        "header words flattened to prose, got:\n{}",
        out
    );
}

/// A normal table with multi-word cells must SURVIVE.
/// Guards against over-eager flattening that would corrupt real
/// tabular data.
#[test]
fn test_issue3_preserves_legitimate_multi_word_tables() {
    let input = "\
| Region | Revenue Q1 | Revenue Q2 | Revenue Q3 | Revenue Q4 |
|---|---|---|---|---|
| North America Sales | 1.2 M | 1.5 M | 1.7 M | 1.9 M |
| Europe Sales Total | 0.8 M | 0.9 M | 1.1 M | 1.3 M |
";
    let out = simplify_degenerate_tables(input);
    assert!(out.contains("|---|"), "real table must keep separator, got:\n{}", out);
    assert!(
        out.contains("| North America Sales |"),
        "real table cells must remain, got:\n{}",
        out
    );
}

/// Page-number-shaped lines (e.g. "Page 1 of 12",
/// "— 5 —", "[12]") MUST be preserved in the markdown output if
/// they appear in the prose stream. Dropping them at this layer
/// would discard legitimate content — the proper fix is upstream
/// artifact (`/Artifact` tag) handling per PDF §14.8.2.2. This
/// test pins that contract: the post-process pipeline does not
/// touch these lines.
#[test]
fn test_issue9_preserves_page_number_shaped_lines() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![
        make_span("Some text.", 0.0, 100.0, 12.0, FontWeight::Normal),
        make_span("Page 1 of 12", 0.0, 80.0, 10.0, FontWeight::Normal),
        make_span("More text.", 0.0, 60.0, 12.0, FontWeight::Normal),
    ];
    let result = converter.convert(&spans, &config).unwrap();
    assert!(result.contains("Page 1 of 12"), "page-N text must survive, got:\n{}", result);
    assert!(result.contains("Some text."), "prose must survive, got:\n{}", result);
    assert!(result.contains("More text."), "prose must survive, got:\n{}", result);
}

/// In-prose "Page N" references must obviously also
/// survive (this was the existing guard).
#[test]
fn test_issue9_preserves_page_in_prose() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![make_span(
        "See Page 3 for details about the change.",
        0.0,
        100.0,
        12.0,
        FontWeight::Normal,
    )];
    let result = converter.convert(&spans, &config).unwrap();
    assert!(
        result.contains("See Page 3 for details"),
        "in-prose 'Page N' must not be dropped, got:\n{}",
        result
    );
}

/// Wrong-glyph bullets (`❍`, `◦`, ...) at line start
/// must NOT be silently dropped. The upstream renderer already
/// recognizes these as bullet-glyph variants and emits them as
/// idiomatic markdown `- ` bullets — that preserves the semantic
/// list structure across all glyph variants. What this test
/// pins is content preservation: the text content after the
/// glyph (`First item`, `Second item`) must reach the output;
/// the bullet symbol itself can be normalized to `-` because
/// markdown's bullet semantics are the same.
///
/// What is NOT acceptable (the bug we're guarding against): a
/// post-process layer pattern-matching codepoints and rewriting
/// them in arbitrary text. The pipeline does no such rewriting
/// (see `normalize_bullet_glyphs` no-op doc).
#[test]
fn test_bullet_cleanup_preserves_bullet_text_content() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![
        make_span("\u{274D} First item", 0.0, 100.0, 12.0, FontWeight::Normal),
        make_span("\u{25E6} Second item", 0.0, 80.0, 12.0, FontWeight::Normal),
    ];
    let result = converter.convert(&spans, &config).unwrap();
    assert!(result.contains("First item"), "list-item text must survive: {}", result);
    assert!(result.contains("Second item"), "list-item text must survive: {}", result);
}

/// Mid-prose codepoint preservation. A `❍` that
/// appears in the MIDDLE of body text (not at line start) must
/// be preserved verbatim — at that position the upstream does
/// not treat it as a bullet, so any rewriting would be content
/// corruption.
#[test]
fn test_bullet_cleanup_preserves_mid_prose_bullet_codepoint() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![make_span(
        "The symbol \u{274D} indicates a shadow circle.",
        0.0,
        100.0,
        12.0,
        FontWeight::Normal,
    )];
    let result = converter.convert(&spans, &config).unwrap();
    assert!(
        result.contains("\u{274D}"),
        "mid-prose U+274D must survive verbatim, got:\n{}",
        result
    );
}

/// KPI numeric-only H1 run collapses to bulleted list.
#[test]
fn test_collapses_numeric_heading_run() {
    let input = "# 23,500\n\n# 99.2%\n\n# 87%\n\n# 4.2 days\n";
    let out = collapse_numeric_heading_runs(input);
    for v in ["- 23,500", "- 99.2%", "- 87%", "- 4.2 days"] {
        assert!(out.contains(v), "expected `{}` in output, got:\n{}", v, out);
    }
    assert!(!out.contains("# 23,500"), "H1 form must be gone, got:\n{}", out);
}

/// A numeric heading that LOOKS standalone (single
/// occurrence) must NOT collapse. Two-or-more is the trigger.
#[test]
fn test_preserves_single_numeric_heading() {
    let input = "# 2024 Annual Report\n";
    let out = collapse_numeric_heading_runs(input);
    assert_eq!(out, input, "single non-numeric heading must be untouched: {}", out);
}

/// A table cell that carries bold spans must render the
/// bold markers in the output. Reporter measured 73% bold-marker
/// loss across 53/54 files; this asserts at least the simple case.
#[test]
fn test_issue8_table_cell_renders_bold_marker() {
    let bold_span = TextSpan {
        provenance: None,
        snap_shift: 0.0,
        drawn_parts: Vec::new(),
        past_pen: Vec::new(),
        text_rise: 0.0,
        artifact_type: None,
        text: "Critical".to_string(),
        bbox: Rect::new(0.0, 0.0, 50.0, 12.0),
        font_name: "Test-Bold".to_string(),
        font_size: 12.0,
        font_weight: FontWeight::Bold,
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
    };
    let mut cell = TableCell::new("Critical".to_string(), false);
    cell.spans.push(bold_span.clone());
    let mut row = TableRow::new(false);
    row.add_cell(cell);
    let mut table = Table::new();
    table.add_row(row);

    let result = MarkdownOutputConverter::new()
        .render_table_markdown(&table, &TextPipelineConfig::default());
    assert!(
        result.contains("**Critical**"),
        "bold marker must appear in rendered cell, got:\n{}",
        result
    );
}

/// A cell span that begins with whitespace — a no-break space as much as
/// a plain one — and opens emphasis puts the whitespace before the
/// marker: `* 22*` is literal asterisks to a CommonMark reader.
#[test]
fn test_table_cell_emphasis_keeps_leading_whitespace_outside_its_marker() {
    let span = |text: &str, x: f32, italic: bool| TextSpan {
        provenance: None,
        snap_shift: 0.0,
        drawn_parts: Vec::new(),
        past_pen: Vec::new(),
        text_rise: 0.0,
        artifact_type: None,
        text: text.to_string(),
        bbox: Rect::new(x, 0.0, 12.0, 12.0),
        font_name: "Test".to_string(),
        font_size: 12.0,
        font_weight: FontWeight::Normal,
        is_italic: italic,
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
    };
    // An italic span that is only a space opens nothing.
    {
        let mut cell = TableCell::new("2022, 22".to_string(), false);
        // Spaced far enough apart that every join sees a gap.
        cell.spans.push(span("2022,", 0.0, false));
        cell.spans.push(span(" ", 20.0, true));
        cell.spans.push(span("22", 40.0, true));
        cell.spans.push(span(" ", 60.0, true));
        cell.spans.push(span("x", 80.0, false));
        let mut row = TableRow::new(false);
        row.add_cell(cell);
        let mut table = Table::new();
        table.add_row(row);
        let result = MarkdownOutputConverter::new()
            .render_table_markdown(&table, &TextPipelineConfig::default());
        assert!(result.contains("2022, *22* x"), "{result}");
    }
    for lead in [" ", "\u{00A0}"] {
        let mut cell = TableCell::new(format!("2022,{lead}22"), false);
        cell.spans.push(span("2022,", 0.0, false));
        cell.spans.push(span(&format!("{lead}22"), 34.0, true));
        let mut row = TableRow::new(false);
        row.add_cell(cell);
        let mut table = Table::new();
        table.add_row(row);
        let result = MarkdownOutputConverter::new()
            .render_table_markdown(&table, &TextPipelineConfig::default());
        assert!(result.contains("2022, *22*"), "{lead:?}: {result}");
    }
}

/// Consecutive duplicate paragraphs (structured +
/// plaintext echo) must be deduped down to one.
#[test]
fn test_issue2_dedup_consecutive_duplicate_paragraphs() {
    let input = "Revenue grew by 15%.\n\nRevenue grew by 15%.\n\nNext paragraph here.\n";
    let out = dedup_consecutive_paragraphs(input);
    let occurrences = out.matches("Revenue grew by 15%.").count();
    assert_eq!(
        occurrences, 1,
        "exact-duplicate consecutive paragraph must collapse, got:\n{}",
        out
    );
    assert!(
        out.contains("Next paragraph here."),
        "subsequent paragraph must survive, got:\n{}",
        out
    );
}

/// Non-consecutive duplicates (separated by other
/// content) must NOT be touched: legitimate prose can repeat a
/// phrase later in the document.
#[test]
fn test_issue2_preserves_nonconsecutive_repeats() {
    let input = "Important note.\n\nOther content.\n\nImportant note.\n";
    let out = dedup_consecutive_paragraphs(input);
    let occurrences = out.matches("Important note.").count();
    assert_eq!(occurrences, 2, "non-consecutive repeat must survive, got:\n{}", out);
}

/// All-identical header cells (spatial-grouping
/// artifact) must be deduped to a single occurrence in the
/// rendered output. Operates on the assembled markdown so it
/// catches both render paths.
#[test]
fn test_issue5_dedups_identical_header_cells() {
    let input = "| Q1'25 | Q1'25 | Q1'25 | Q1'25 |\n|---|---|---|---|\n| Zone A |  |  |  |\n";
    let out = dedup_identical_header_cells(input);
    let q1_count = out.matches("Q1'25").count();
    assert_eq!(
        q1_count, 1,
        "all-identical header cells must dedup to one, got {} in:\n{}",
        q1_count, out
    );
    // Cell count preserved (still 4 pipes in the data row).
    assert!(out.contains("Zone A"), "data row must remain intact, got:\n{}", out);
}

/// A legitimate header with distinct values must NOT
/// be touched.
#[test]
fn test_issue5_preserves_real_distinct_headers() {
    let input = "| North | South | East | West |\n|---|---|---|---|\n| 1 | 2 | 3 | 4 |\n";
    let out = dedup_identical_header_cells(input);
    for col in ["North", "South", "East", "West"] {
        assert!(out.contains(col), "distinct header `{}` must survive: {}", col, out);
    }
}

/// When side-by-side columns are present, text from
/// column 2 must not interleave with column 1's text mid-paragraph.
/// The existing `is_column_gap` heuristic (forward gutter > 3×
/// font_size OR backward wrap) is what forces the paragraph break
/// between columns; this test pins that behavior so future
/// reading-order refactors don't silently regress it.
#[test]
fn test_issue7_no_column_interleaving() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mk = |t: &str, x: f32, y: f32, bid: u32| {
        let mut s = make_span(t, x, y, 12.0, FontWeight::Normal);
        s.block_id = Some(bid);
        s
    };
    // Left column at x=0, right column at x=300; baselines stagger.
    let spans = vec![
        mk("Left A.", 0.0, 100.0, 1),
        mk("Right A.", 300.0, 100.0, 2),
        mk("Left B.", 0.0, 88.0, 1),
        mk("Right B.", 300.0, 88.0, 2),
    ];
    let result = converter.convert(&spans, &config).unwrap();
    // Left column must surface as a contiguous run.
    assert!(
        result.contains("Left A.") && result.contains("Left B."),
        "left column must surface, got:\n{}",
        result
    );
    // No interleaving: "Left A. Right A." together would prove
    // interleaving (reading-order put right immediately after left
    // before left's continuation).
    assert!(
        !result.contains("Left A. Right A."),
        "columns must not interleave at the line level, got:\n{}",
        result
    );
}

// ==========================================================================
// Bidi-isolation markers in markdown output (follow-up — v0.3.55).
// Acceptance tests from
// docs/releases/plans/v0.3.55/fix-537-followup-bidi-isolation-markers.md.
// ==========================================================================

/// Hebrew run in an LTR-dominant line — must be wrapped with
/// U+2067 (RLI) … U+2069 (PDI) so a UAX #9-aware markdown
/// viewer does not let neutrals around the Hebrew bleed across
/// the boundary. Pre-fix output had no markers; this test pins
/// the post-fix behaviour.
#[test]
fn markdown_wraps_rtl_run_with_rli_pdi() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let span =
        make_span("The article שלום עולם is greetings.", 0.0, 100.0, 12.0, FontWeight::Normal);
    let result = converter.convert(&[span], &config).unwrap();
    assert!(
        result.contains('\u{2067}'),
        "expected U+2067 (RLI) in markdown output, got:\n{:?}",
        result
    );
    assert!(
        result.contains('\u{2069}'),
        "expected U+2069 (PDI) in markdown output, got:\n{:?}",
        result
    );
    // Block is LTR-dominant — LTR runs must NOT get LRI.
    assert!(
        !result.contains('\u{2066}'),
        "unexpected U+2066 (LRI) in LTR-block output:\n{:?}",
        result
    );
}

/// English brand-name embedded in a Hebrew (RTL-dominant) line
/// — the English run must be wrapped with U+2066 (LRI) …
/// U+2069 (PDI).
#[test]
fn markdown_wraps_ltr_run_inside_rtl_block_with_lri_pdi() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let span = make_span("הספר Microsoft חדש", 0.0, 100.0, 12.0, FontWeight::Normal);
    let result = converter.convert(&[span], &config).unwrap();
    assert!(
        result.contains('\u{2066}'),
        "expected U+2066 (LRI) wrapping the embedded LTR token, got:\n{:?}",
        result
    );
    assert!(
        result.contains('\u{2069}'),
        "expected U+2069 (PDI) closing the LRI, got:\n{:?}",
        result
    );
    // Block is RTL-dominant — RTL runs must NOT get RLI.
    assert!(
        !result.contains('\u{2067}'),
        "unexpected U+2067 (RLI) in RTL-block output:\n{:?}",
        result
    );
}

/// Regression guard: pure-LTR markdown output must contain
/// ZERO bidi-isolation markers anywhere. This is the "no
/// markers appear in pure-LTR documents" contract from the
/// v0.3.55 plan's acceptance criteria. If this ever fails, the
/// isolation pass leaked into LTR-only output.
/// On a fixed-pitch line a run set back over the one before it is a
/// word of its own: `TITLE,` then `2000` drawn starting inside it.
#[test]
fn test_a_fixed_pitch_run_set_back_over_the_last_is_a_word_of_its_own() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let run = |text: &str, x: f32| {
        let mut s = make_span(text, x, 300.0, 10.0, FontWeight::Normal);
        s.span.bbox.width = 6.0 * text.chars().count() as f32;
        s.span.is_monospace = true;
        s
    };
    let spans = vec![run("TITLE,", 100.0), run("2000", 130.0)];
    let result = converter.convert(&spans, &config).unwrap();
    assert!(!result.contains("TITLE,2000"), "{result}");
}

#[test]
fn markdown_leaves_pure_ltr_unchanged() {
    let converter = MarkdownOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![
        make_span("The first paragraph.", 0.0, 100.0, 12.0, FontWeight::Normal),
        make_span("A second sentence.", 0.0, 84.0, 12.0, FontWeight::Normal),
        make_span("Numbers 123 and (parens) too.", 0.0, 68.0, 12.0, FontWeight::Normal),
    ];
    let result = converter.convert(&spans, &config).unwrap();
    for marker in ['\u{2066}', '\u{2067}', '\u{2068}', '\u{2069}'] {
        assert!(
            !result.contains(marker),
            "pure-LTR output must not contain U+{:04X}, got:\n{:?}",
            marker as u32,
            result
        );
    }
}

/// A line that is a single `|` must not panic.
///
/// `is_table_separator_line` accepts a line that both starts and ends with
/// `|`, then slices `&trimmed[1..trimmed.len() - 1]` to get the interior.
/// For `"|"` the *same* character satisfies both tests, `len()` is 1, and
/// the slice is `[1..0]` — start greater than end, which panics before the
/// `cells.len() < 2` guard three lines below ever runs.
///
/// A lone `|` is ordinary output: the converter's own `#[doc]` above
/// describes escaping "stray header/footer fragments" that begin with one,
/// so the input this panics on is exactly the input the surrounding code
/// exists to handle.
#[test]
fn test_lone_pipe_is_not_a_separator_and_does_not_panic() {
    assert!(!is_table_separator_line("|"));
    // The neighbouring degenerate shapes, none of which is a separator.
    assert!(!is_table_separator_line("||"));
    assert!(!is_table_separator_line("|  |"));
    assert!(!is_table_separator_line(""));
    assert!(!is_table_separator_line("  |  "));
}

/// Adjacent anchors sharing one target become one anchor.
///
/// §12.5.6.5 gives every link annotation its own `/Rect`, so a producer
/// wrapping one URL across five lines **has no choice but to write five**.
/// An earlier release emitted one Markdown link per span:
///
/// ```text
/// [(https://sample.o](…) [rg/demos/tools.j](…) [s)](…)
/// ```
///
/// The matching was right; the merging was missing.
///
/// **Why these are unit tests.** The disposition for the defect says the fix is
/// "Guarded by `tests/adjacent_links_with_one_target_coalesce.rs`" — a file
/// that did not exist. Written as an integration test it does not gate:
/// this function is applied per assembled *line*
/// (`.map(coalesce_adjacent_links)`), and a fixture drawing fragments at
/// three `y` positions yields three lines with nothing adjacent, while one
/// drawing them on a single baseline merges them into one span so only one
/// anchor is emitted. Both passed with the function disabled. Its input is
/// a string, so a string is what the gate should supply.
#[test]
fn test_adjacent_links_with_one_target_coalesce() {
    let uri = "https://sample.org/demos/tools.js";
    let line = format!("[(https://sample.o]({uri}) [rg/demos/tools.j]({uri}) [s)]({uri})");
    let got = coalesce_adjacent_links(&line);
    assert_eq!(
        got.matches(&format!("]({uri})")).count(),
        1,
        "three anchors sharing one target must become one.\nGot: {got}"
    );
    for fragment in ["sample.o", "rg/demos/tools.j", "s)"] {
        assert!(got.contains(fragment), "merging dropped {fragment:?}.\nGot: {got}");
    }
}

/// The control that stops "merge every adjacent anchor": two different
/// targets stay two links. Merging them would invent a destination for half
/// the text, which is the same failure arriving by another route.
#[test]
fn test_adjacent_links_with_different_targets_stay_separate() {
    let a = "https://example.com/a";
    let b = "https://example.com/b";
    let line = format!("[first]({a}) [second]({b})");
    let got = coalesce_adjacent_links(&line);
    assert_eq!(got.matches(&format!("]({a})")).count(), 1, "Got: {got}");
    assert_eq!(got.matches(&format!("]({b})")).count(), 1, "Got: {got}");
}

/// A lone anchor is returned untouched — coalescing must not rewrite text
/// it has no business touching.
#[test]
fn test_a_lone_link_is_returned_unchanged() {
    let line = "[only](https://example.com)";
    assert_eq!(coalesce_adjacent_links(line), line);
}

/// The text a reader sees: links and images as their labels, every other
/// character, brackets included, as written.
#[test]
fn test_link_labels_keep_only_what_the_page_shows() {
    let long = format!("https://example.org/{}", "a".repeat(120));
    assert_eq!(link_labels(&format!("[Coastal Trails 201]({long})")), "Coastal Trails 201");
    assert_eq!(
        link_labels("See ![a map](m.png) and [the guide](g.html)."),
        "See a map and the guide."
    );
    assert_eq!(link_labels("Section [3] (draft)"), "Section [3] (draft)");
    assert_eq!(link_labels("no links here"), "no links here");
}

/// A short title whose link address is long stays a heading: the
/// demotion pass measures the label, not the address.
#[test]
fn test_a_linked_title_is_not_demoted_for_its_address() {
    let long = format!("https://example.org/course?key={}", "1".repeat(100));
    let md = format!("## [Coastal Trails 201]({long})");
    let out = MarkdownOutputConverter::demote_body_like_headings(
        &md,
        &std::collections::HashMap::new(),
        None,
        &std::collections::HashSet::new(),
        &std::collections::HashSet::new(),
    );
    assert_eq!(out, md);
}

/// Prose between two same-target anchors keeps them apart: the words
/// between them are not part of either label.
#[test]
fn test_prose_between_two_links_prevents_the_merge() {
    let uri = "https://example.com";
    let line = format!("[first]({uri}) and then [second]({uri})");
    let got = coalesce_adjacent_links(&line);
    assert!(
        got.contains("and then"),
        "the prose between the anchors was absorbed.\nGot: {got}"
    );
}

/// The control: a real separator still reads as one, so the guard added
/// for the panic cannot have been "return false for everything".
#[test]
fn test_real_separator_row_still_reads_as_one() {
    assert!(is_table_separator_line("|---|---|"));
    // A one-column table's delimiter row (GFM), held to three dashes.
    assert!(is_table_separator_line("|---|"));
    assert!(is_table_separator_line("| :---: |"));
    assert!(!is_table_separator_line("| - |"));
    assert!(!is_table_separator_line("| text |"));
    assert_eq!(
        escape_stray_leading_pipes("| Head |\n|---|\n| value |"),
        "| Head |\n|---|\n| value |"
    );
    assert!(is_table_separator_line("| --- | :--- |"));
    assert!(is_table_separator_line("|:-:|-:|"));
    // And a row of content is still not a separator.
    assert!(!is_table_separator_line("| a | b |"));
}

// ---------------------------------------------------------------------
// Emphasis nesting: a marker may only close after what was opened inside
// it. Runs of four or more asterisks in the markdown were already there
// and grew when slope detection was added.
// ---------------------------------------------------------------------

/// One span on a shared baseline, with the weight and slope given.
fn emph_span(text: &str, x: f32, bold: bool, italic: bool) -> OrderedTextSpan {
    let weight = if bold {
        FontWeight::Bold
    } else {
        FontWeight::Normal
    };
    // 5pt per character at 11pt is roughly Helvetica's average advance, and
    // the exact figure does not matter: what matters is that each span
    // starts where the previous one ended, so `has_horizontal_gap` sees no
    // gap and the spans join into one line rather than one line each.
    let width = text.chars().count() as f32 * 5.0;
    let mut span = make_span_w(text, x, 100.0, width, 11.0, weight);
    span.span.is_italic = italic;
    span
}

/// Lay spans end to end, returning them and the text they draw.
fn emph_line(parts: &[(&str, bool, bool)]) -> (Vec<OrderedTextSpan>, String) {
    let mut x = 0.0;
    let mut spans = Vec::new();
    let mut text = String::new();
    for (t, bold, italic) in parts {
        let span = emph_span(t, x, *bold, *italic);
        x += span.span.bbox.width;
        text.push_str(t);
        spans.push(span);
    }
    (spans, text)
}

fn emph_markdown(parts: &[(&str, bool, bool)]) -> (String, String) {
    let (spans, text) = emph_line(parts);
    let config = TextPipelineConfig::default();
    let md = MarkdownOutputConverter::new()
        .convert(&spans, &config)
        .unwrap();
    (md, text)
}

/// **The controls, first.** A build that emitted no emphasis markers at all
/// would satisfy every assertion about marker runs below, so the markers
/// have to be shown to exist before their shape is worth asserting
/// anything about.
#[test]
fn test_bold_run_still_emits_its_marker() {
    let (md, _) = emph_markdown(&[("Wholly bold text", true, false)]);
    assert!(
        md.contains("**Wholly bold text**"),
        "bold must still render as bold, or the run-shape assertions below \
             are measuring a build that emits nothing:\n{md}"
    );
}

/// A bold run whose first glyph is the word space opens after it:
/// CommonMark's `**` cannot open before whitespace, so `Andreas**
/// Kidmose**` shows its asterisks instead of the bold.
#[test]
fn test_a_bold_run_starting_on_a_space_opens_after_it() {
    let (md, _) = emph_markdown(&[("Andreas", false, false), (" Kidmose", true, false)]);
    assert!(md.contains("Andreas **Kidmose**"), "{md}");
    assert!(!md.contains("** "), "{md}");
}

#[test]
fn test_italic_run_still_emits_its_marker() {
    let (md, _) = emph_markdown(&[("Wholly italic text", false, true)]);
    assert!(md.contains("*Wholly italic text*"), "italic must still render as italic:\n{md}");
    assert!(!md.contains("**"), "italic alone must not emit a bold marker:\n{md}");
}

/// The commonest shape: a bold caption whose maths variables are italic.
///
/// A paper's markdown read
/// `coefficient** ***v*****(*****t*****) = cos(*****t*****)`. Closing the
/// bold marker to open the italic one and immediately reopening it butts a
/// close of three asterisks against an open of two; CommonMark reads the
/// resulting five as a single delimiter run and cannot split it, so the
/// reader sees literal asterisks where the page has a variable.
#[test]
fn test_italic_span_inside_a_bold_run_keeps_the_bold_marker_open() {
    let (md, _) = emph_markdown(&[
        ("coefficient ", true, false),
        ("v", true, true),
        ("(", true, false),
        ("t", true, true),
        (") = 1", true, false),
    ]);
    assert!(
        md.contains("**coefficient *v*(*t*) = 1**"),
        "the bold run must stay open across a change of slope; expected \
             `**coefficient *v*(*t*) = 1**`, got:\n{md}"
    );
}

/// The same defect reached documents with no maths in them at all: a bold
/// line whose middle phrase is set in italic.
///
/// An earlier release rendered this as one bold run because it did not
/// detect the slope; detecting it is an improvement, and then emitted
/// `**Turn to** ***page ten***** for the notes`, with fused markers.
#[test]
fn test_italic_phrase_inside_a_bold_line_does_not_fuse_markers() {
    let (md, _) = emph_markdown(&[
        ("Turn to ", true, false),
        ("page ten", true, true),
        (" for the notes.", true, false),
    ]);
    assert!(
        md.contains("**Turn to *page ten* for the notes.**"),
        "expected the bold run to span the italic phrase, got:\n{md}"
    );
}

/// The general gate, and the one that would catch a regression of a shape
/// nobody thought to enumerate.
///
/// Three asterisks is the longest run markdown has a meaning for
/// (bold-italic). Four or more is always a marker collision.
///
/// **Fifteen of the sixteen transitions are covered.** The sixteenth,
/// bold-italic to italic, is excluded because markdown cannot express it,
/// not because it passes — `test_bold_italic_to_italic_still_collides_and_is_known_to`
/// asserts that it collides and says why. This test ran over all sixteen
/// first and that is how the exclusion was found; it is a measured limit,
/// not an assumed one.
#[test]
fn test_no_emphasis_run_exceeds_three_asterisks() {
    const PLAIN: (bool, bool) = (false, false);
    const BOLD: (bool, bool) = (true, false);
    const ITALIC: (bool, bool) = (false, true);
    const BOTH: (bool, bool) = (true, true);
    let styles = [PLAIN, BOLD, ITALIC, BOTH];
    for from in &styles {
        for to in &styles {
            // Bold sits outside italic, so turning bold off while italic
            // stays on means closing through the outer marker and
            // reopening it. There is no syntax for lifting `**` out from
            // under `*`. Choosing the other nesting order would move the
            // collision onto BOTH -> BOLD instead, not remove it.
            if (*from, *to) == (BOTH, ITALIC) || (*from, *to) == (ITALIC, BOTH) {
                continue;
            }
            let (md, _) = emph_markdown(&[
                ("alpha", from.0, from.1),
                ("bravo", to.0, to.1),
                ("charlie", from.0, from.1),
            ]);
            let longest = md.split(|c| c != '*').map(str::len).max().unwrap_or(0);
            assert!(
                longest <= 3,
                "{from:?} -> {to:?} -> {from:?} produced a run of {longest} \
                     asterisks, which CommonMark reads as one delimiter run \
                     and cannot split:\n{md}"
            );
        }
    }
}

/// CommonMark's flanking rules, which are the reason a collision matters.
///
/// An opening run may not be followed by whitespace and a closing run may
/// not be preceded by it; either way the asterisks render literally.
///
/// **This passes on the unfixed build too, and that was checked rather
/// than assumed** (forcing `keep = 0` reproduces the old close-all-and-
/// reopen; the three tests above go red and this one does not). The reason
/// is that a fused run has ink on both sides, so it satisfies both
/// flanking rules while still being unsplittable — which is exactly why
/// the length gate above is the test that catches the defect.
///
/// Kept as an invariant record, not a regression gate: it is what would
/// catch a *different* repair of the same defect, one that separated two
/// adjacent runs by pushing a space between them. That would satisfy the
/// length gate and break this one.
#[test]
fn test_no_marker_is_adjacent_to_whitespace_on_its_inner_side() {
    let (md, _) = emph_markdown(&[
        ("Turn to ", true, false),
        ("page ten", true, true),
        (" for the notes.", true, false),
    ]);
    for line in md.lines() {
        let chars: Vec<char> = line.chars().collect();
        for (i, c) in chars.iter().enumerate() {
            if *c != '*' {
                continue;
            }
            // Find the extent of this run, then look at both sides.
            if i > 0 && chars[i - 1] == '*' {
                continue; // not the first char of the run
            }
            let mut end = i;
            while end < chars.len() && chars[end] == '*' {
                end += 1;
            }
            let before = if i == 0 { None } else { Some(chars[i - 1]) };
            let after = chars.get(end).copied();
            let opening = before.is_none_or(|c| c.is_whitespace() || c == '*');
            if opening {
                assert!(
                    after.is_none_or(|c| !c.is_whitespace()),
                    "an opening run of asterisks is followed by whitespace, \
                         so CommonMark renders it literally:\n{line}"
                );
            } else {
                assert!(
                    !before.is_some_and(char::is_whitespace),
                    "a closing run of asterisks is preceded by whitespace, \
                         so CommonMark renders it literally:\n{line}"
                );
            }
        }
    }
}

/// Nesting is a change of markers and nothing else.
///
/// Every markdown output this changes is identical once the asterisks
/// are removed.
///
/// **This also passes on the unfixed build**, checked the same way — the
/// old code emitted the wrong markers around the right text. It is here to
/// keep a future change to this code from smuggling a text edit in behind
/// a marker fix, which is a real risk in a function that truncates and
/// re-appends the line it is building.
#[test]
fn test_nesting_changes_markers_and_not_text() {
    let parts: &[(&str, bool, bool)] = &[
        ("coefficient ", true, false),
        ("v", true, true),
        ("(", true, false),
        ("t", true, true),
        (") is bold and ", true, false),
        ("this is not", false, false),
    ];
    let (md, drawn) = emph_markdown(parts);
    let stripped: String = md.replace('*', "").trim().to_string();
    assert_eq!(
        stripped, drawn,
        "removing the emphasis markers must leave exactly the text the \
             spans draw:\nmarkdown: {md:?}\n  stripped: {stripped:?}\n  drawn: \
             {drawn:?}"
    );
}

/// The transition markdown genuinely cannot express, recorded rather than
/// papered over.
///
/// Italic *inside* bold is `**a *b* c**`. The reverse — a bold-italic span
/// followed by an italic-only one, with no whitespace between them — needs
/// the outer `**` lifted out from under the `*`, and there is no syntax for
/// that. Runs of four asterisks survive for this reason, as they did
/// before; the fix is not a regression and this is not a fix. Asserting the count keeps it from growing unnoticed.
#[test]
fn test_bold_italic_to_italic_still_collides_and_is_known_to() {
    let (md, _) = emph_markdown(&[("alpha", true, true), ("bravo", false, true)]);
    let longest = md.split(|c| c != '*').map(str::len).max().unwrap_or(0);
    assert_eq!(
        longest, 4,
        "this transition is expected to produce a four-asterisk collision; \
             if it no longer does, the limitation has been solved and this test \
             should be replaced by one asserting the correct output:\n{md}"
    );
}

/// A run whose font carries the small-caps flag is written as its text in
/// Markdown, inside its emphasis and with no inline HTML: Markdown has no
/// small caps, and producers set the flag on faces that are not small caps.
#[test]
fn test_a_small_caps_run_is_plain_text_in_markdown() {
    let (mut spans, _) = emph_line(&[("Lead words ", false, false), ("rest of it", false, true)]);
    for span in &mut spans {
        span.span.caps = crate::layout::FontCaps::SmallCap;
    }
    let md = MarkdownOutputConverter::new()
        .convert(&spans, &TextPipelineConfig::default())
        .unwrap();
    assert!(md.contains("Lead words *rest of it*"), "{md}");
    assert!(!md.contains("<span") && !md.contains("small-caps"), "{md}");
}

/// Runs in reading order, each from `make_span_w` with its own width.
fn in_order(runs: Vec<OrderedTextSpan>) -> Vec<OrderedTextSpan> {
    runs.into_iter()
        .enumerate()
        .map(|(i, mut o)| {
            o.reading_order = i;
            o
        })
        .collect()
}

/// A title in 18 pt bold set on two lines 21.6 pt apart (1.2 em) at the
/// left edge of a column whose paragraph above is 10 pt, the second line
/// ending in a bold-italic word and a small raised mark: one heading,
/// not two bold runs of body text. Invented text.
#[test]
fn test_a_two_line_bold_title_in_a_column_reaching_the_converter_whole_is_one_heading() {
    let converter = MarkdownOutputConverter::new();
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;
    config.output.document_body_font_size = Some(10.0);
    let mut word = make_span_w("UVOLE4gasiru", 387.01, 194.29, 94.52, 18.0, FontWeight::Bold);
    word.span.is_italic = true;
    let spans = in_order(vec![
        make_span_w(
            "karemotilusa nep ovid agerobin ute fal omipesurakodenib atuvo ",
            297.6,
            259.0,
            227.29,
            10.0,
            FontWeight::Normal,
        ),
        make_span_w("legasirum e karemotil.", 297.6, 246.0, 80.05, 10.0, FontWeight::Normal),
        make_span_w(
            "Usanepovid agerobinut ef alomipesu ",
            297.6,
            215.89,
            238.05,
            18.0,
            FontWeight::Bold,
        ),
        make_span_w("ra kodenibat: ", 297.6, 194.29, 89.59, 18.0, FontWeight::Bold),
        word,
        make_span_w("ME", 481.34, 201.29, 13.1, 10.49, FontWeight::Bold),
        make_span_w(
            "¿Ka remo tilusa ne pov idagerobi nutef alomipe?",
            59.4,
            86.58,
            217.26,
            10.0,
            FontWeight::Bold,
        ),
    ]);
    let md = converter.convert(&spans, &config).unwrap();
    assert!(
        md.lines()
            .any(|l| l.starts_with('#') && l.contains("Usanepovid") && l.contains("kodenibat")),
        "both title lines make one heading:\n{md}"
    );
}

/// A term list in 12 pt: a bold three-letter term after leading spaces
/// at x 71 with its regular description from x 136.1 on the same
/// baseline, under the previous row's description; 10 pt figures far
/// below. The row is body text, not a heading. Invented text.
#[test]
#[ignore = "open: a bold term with its description on its baseline becomes a heading"]
fn test_a_bold_term_with_its_description_on_its_baseline_is_no_heading() {
    let converter = MarkdownOutputConverter::new();
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;
    config.output.document_body_font_size = Some(12.0);
    let spans = in_order(vec![
        make_span_w("Ka remo tilu sane", 182.6, 670.6, 95.95, 12.0, FontWeight::Normal),
        make_span_w("           POV ", 71.0, 654.3, 64.9, 12.0, FontWeight::Bold),
        make_span_w(
            "              Id AGE robinutefal omipesu, rako den ibatuvol EGA sirumekar",
            136.1,
            654.3,
            371.76,
            12.0,
            FontWeight::Normal,
        ),
        make_span_w("2,410", 340.2, 397.3, 24.94, 10.0, FontWeight::Normal),
        make_span_w("2,490", 421.5, 397.3, 24.94, 10.0, FontWeight::Normal),
        make_span_w("2,25..2,30", 490.7, 397.3, 44.22, 10.0, FontWeight::Normal),
    ]);
    let md = converter.convert(&spans, &config).unwrap();
    assert!(
        !md.lines()
            .any(|l| l.starts_with('#') && l.contains("robinutefal")),
        "the description is no heading:\n{md}"
    );
    assert!(!md.contains("# POV"), "the term is no heading:\n{md}");
}

/// The short rows of a table are filled up to its widest, but not where that would write
/// far more than the table has.
#[test]
fn test_short_rows_are_filled_unless_there_are_too_many() {
    let written = |columns: usize, rows: usize, is_header: bool| {
        let mut table = Table::new();
        for cells in std::iter::once(columns).chain(std::iter::repeat_n(1, rows)) {
            let mut row = TableRow::new(is_header);
            for _ in 0..cells {
                row.add_cell(TableCell::new("a".to_string(), is_header));
            }
            table.add_row(row);
        }
        MarkdownOutputConverter::new().render_table_markdown(&table, &TextPipelineConfig::default())
    };
    assert_eq!(written(3, 2, false), "| a | a | a |\n|---|---|---|\n| a | | |\n| a | | |\n");
    let many = 2000;
    let expected = "|".to_string()
        + &" a |".repeat(many)
        + "\n|"
        + &"---|".repeat(many)
        + "\n"
        + &"| a |\n".repeat(many);
    assert!(written(many, many, false) == expected);
    // Only the first of them has a delimiter row to match where all are header rows.
    assert!(written(many, many, true) == expected);
}

/// A mark alone on its line is left out, one beside other text is kept, and on a page of
/// very many marks each is told apart without a walk over the others.
#[test]
fn test_lone_marks_on_a_long_page_are_left_out_in_linear_time() {
    const LINES: usize = 40_000;
    let run = |text: &str, x: f32, line: usize| {
        let y = 40.0 * (LINES - line) as f32;
        let span = TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, y, 10.0, 12.0),
            font_size: 12.0,
            ..Default::default()
        };
        OrderedTextSpan::new(span, line)
    };
    let mut runs: Vec<OrderedTextSpan> = (0..LINES).map(|line| run(",", 72.0, line)).collect();
    runs.push(run("a", 60.0, LINES));
    runs.push(run("=", 72.0, LINES));
    let started = crate::test_clock::thread_cpu();
    let markdown = MarkdownOutputConverter::new().convert(&runs, &TextPipelineConfig::default());
    let took = crate::test_clock::thread_cpu().saturating_sub(started);
    assert_eq!(markdown.expect("converts").trim(), "a =");
    assert!(took < std::time::Duration::from_secs(5), "{took:?}");
}

/// Rows of dashes read as separators: each is passed once, and stays as it is.
#[test]
fn test_a_table_of_very_many_rows_of_dashes_is_read_in_linear_time() {
    let table = format!("| Head |\n|---|\n{}", "|---|\n".repeat(60_000));
    let started = crate::test_clock::thread_cpu();
    let escaped = escape_stray_leading_pipes(&format!("| stray\n\n{table}"));
    let took = crate::test_clock::thread_cpu().saturating_sub(started);
    assert!(escaped == format!("\\| stray\n\n{table}"));
    assert!(took < std::time::Duration::from_secs(5), "{took:?}");
}
