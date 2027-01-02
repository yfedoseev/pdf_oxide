use super::*;
use std::collections::HashSet;

/// A page's body runs, one per entry, top down: text, left edge, size.
fn body(lines: &[(&str, f32, f32)]) -> Vec<TextSpan> {
    lines
        .iter()
        .enumerate()
        .map(|(n, &(text, x, size))| TextSpan {
            text: text.to_string(),
            // A run's width is its drawn extent: about half an em a
            // character, so a label is narrow and a line of text wide.
            bbox: crate::geometry::Rect::new(
                x,
                700.0 - 14.0 * n as f32,
                0.5 * size * text.chars().count() as f32,
                size,
            ),
            font_size: size,
            ..Default::default()
        })
        .collect()
}

/// Body text at 10 pt from the left margin, each line a full measure.
fn prose(lines: &[&str]) -> Vec<TextSpan> {
    let mut spans = body(&lines.iter().map(|&l| (l, 72.0, 10.0)).collect::<Vec<_>>());
    for s in &mut spans {
        s.bbox.width = 300.0;
    }
    spans
}

fn joined(
    pages: &[&str],
    bodies: Vec<Vec<TextSpan>>,
    running: &[&str],
    words: &[&str],
    surface: PageSurface,
) -> Vec<String> {
    let mut pages: Vec<String> = pages.iter().map(|p| p.to_string()).collect();
    let words: HashSet<String> = words.iter().map(|w| w.to_string()).collect();
    let running: HashSet<String> = running.iter().map(|w| w.to_string()).collect();
    let seam = |k: usize| PageSeam {
        running: std::sync::OnceLock::from(running.clone()),
        hyphens_declared: false,
        spans: std::sync::Arc::new(bodies[k].clone()),
    };
    close_hyphen_across_pages(&mut pages, seam, &words, surface);
    pages
}

/// The word moves back to the page it began on, past the footer under
/// it and the header over its continuation.
#[test]
fn test_a_word_broken_at_a_page_break_joins_past_its_running_lines() {
    let pages = joined(
        &[
            "The rule of govern-\n\nQuarterly Review 1\n",
            "Quarterly Review 2\n\nment holds for all.\n",
        ],
        vec![
            prose(&["An opening line.", "The rule of govern-"]),
            prose(&["ment holds for all.", "A second line."]),
        ],
        &["Quarterly", "Review", "1", "2"],
        &[],
        PageSurface::Markdown,
    );
    assert_eq!(pages[0], "The rule of government\n\nQuarterly Review 1\n");
    assert_eq!(pages[1], "Quarterly Review 2\n\nholds for all.\n");
}

/// A running header that never changes is not flagged by the artifact
/// pass; repeating at the head of the page before, it is passed over.
#[test]
fn test_an_unchanging_running_header_does_not_stop_the_join() {
    let pages = joined(
        &[
            "Field Notes\n\nThe rule of govern-\n",
            "Field Notes\n\nment holds for all.\n",
        ],
        vec![
            prose(&["An opening line.", "The rule of govern-"]),
            prose(&["ment holds for all.", "A second line."]),
        ],
        &[],
        &[],
        PageSurface::Text,
    );
    assert_eq!(pages[0], "Field Notes\n\nThe rule of government\n");
    assert_eq!(pages[1], "Field Notes\n\nholds for all.\n");
}

/// A heading opening the next page continues nothing.
#[test]
fn test_a_page_opening_on_a_heading_keeps_the_hyphen() {
    let bodies = || {
        vec![
            prose(&["An opening line.", "The rule of govern-"]),
            prose(&["Ment holds for all.", "A second line."]),
        ]
    };
    let before = [
        "The rule of govern-\n",
        "## results\n\nment holds for all.\n",
    ];
    assert_eq!(joined(&before, bodies(), &[], &[], PageSurface::Markdown), before);
    let before = ["The rule of govern-\n", "Ment holds for all.\n"];
    assert_eq!(joined(&before, bodies(), &[], &[], PageSurface::Text), before);
}

/// A compound the document draws whole keeps its hyphen across the break.
#[test]
fn test_a_compound_split_at_a_page_break_keeps_its_hyphen() {
    let pages = joined(
        &["a well-\n", "known result\n"],
        vec![
            prose(&["An opening line.", "a well-"]),
            prose(&["known result", "More."]),
        ],
        &[],
        &["well-known"],
        PageSurface::Text,
    );
    assert_eq!(pages, ["a well-known\n", "result\n"]);
}

/// A title word whose initial is a run of its own is one word; runs a
/// word gap apart, or on another line, are not.
#[test]
fn test_runs_form_one_word_only_without_a_word_gap() {
    let run = |text: &str, x: f32, y: f32, w: f32| crate::layout::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, y, w, 64.0),
        font_size: 64.0,
        ..Default::default()
    };
    assert!(runs_form_one_word(
        &run("T", 170.5, 512.4, 42.2),
        &run("he", 205.7, 512.4, 67.7)
    ));
    assert!(!runs_form_one_word(
        &run("The", 100.0, 512.4, 100.0),
        &run("Advantage", 216.0, 512.4, 280.0)
    ));
    assert!(!runs_form_one_word(
        &run("T", 170.5, 512.4, 42.2),
        &run("he", 205.7, 453.4, 67.7)
    ));
}

/// A label of several levels says more than a list's numbering; a
/// single marker in any of its forms does not.
#[test]
fn test_only_a_label_of_several_levels_is_a_multi_level_number() {
    for label in ["1.1", "2.3.4", "A.1", "1.2."] {
        assert!(is_multi_level_number(label), "{label}");
    }
    for label in [
        "1.", "(a)", "[1]", "1", "a", "1:", "xviii.", "A)", "-", "\u{2022}",
    ] {
        assert!(!is_multi_level_number(label), "{label}");
    }
}

/// A value split from its label by a paragraph break joins it, unless
/// the converter knows the value stands apart from the line above.
#[test]
fn test_a_value_known_to_stand_apart_is_not_joined_to_its_label() {
    let text = "Grand Total\n\n$750.00\n";
    assert_eq!(merge_key_value_pairs(text), "Grand Total $750.00\n");
    assert_eq!(merge_key_value_pairs_except(text, |l| l.starts_with("$750")), text);
}

/// In HTML the seam is between paragraphs.
#[test]
fn test_an_html_paragraph_split_at_a_page_break_joins() {
    let pages = joined(
        &[
            "<p>The rule of govern-</p>\n<p>Folio 7</p>\n",
            "<p>ment held.</p>\n<p>Next point.</p>\n",
        ],
        vec![
            prose(&["An opening line.", "The rule of govern-"]),
            prose(&["ment held.", "Next point."]),
        ],
        &["Folio", "7"],
        &[],
        PageSurface::Html,
    );
    assert_eq!(pages[0], "<p>The rule of government</p>\n<p>Folio 7</p>\n");
    assert_eq!(pages[1], "<p>held.</p>\n<p>Next point.</p>\n");
}

/// A text in a script without word spaces continues the same way: the
/// test is the layout, not the words.
#[test]
fn test_the_continuation_is_judged_by_layout_in_any_script() {
    let pages = joined(
        &["Правило управле-\n", "ния действует.\n"],
        vec![
            prose(&["Первая строка.", "Правило управле-"]),
            prose(&["ния действует.", "Вторая строка."]),
        ],
        &[],
        &[],
        PageSurface::Text,
    );
    assert_eq!(pages, ["Правило управления\n", "действует.\n"]);
}

/// A page that opens on a figure's labels — lined up with one another
/// but each an em or two wide, or placed where no line of text starts —
/// is no continuation, and neither is a number before a dash.
#[test]
fn test_a_figure_label_or_a_number_is_not_a_continuation() {
    let foot = || prose(&["An opening line.", "the maximum a poste-"]);
    let before = ["the maximum a poste-\n", "a\n"];
    let labels = body(&[("a", 62.0, 10.0), ("b", 62.0, 10.0), ("c", 62.0, 10.0)]);
    assert_eq!(joined(&before, vec![foot(), labels], &[], &[], PageSurface::Text), before);
    let mut placed = prose(&["The text goes on.", "And on."]);
    placed.push(body(&[("a a 50 2.0", 240.0, 10.0)]).remove(0));
    let before = ["the maximum a poste-\n", "a a 50 2.0\n"];
    assert_eq!(joined(&before, vec![foot(), placed], &[], &[], PageSurface::Text), before);
    let before = ["Gain error at 20-\n", "at the start of the range\n"];
    let bodies = vec![
        prose(&["An opening line.", "Gain error at 20-"]),
        prose(&["at the start of the range", "More."]),
    ];
    assert_eq!(joined(&before, bodies, &[], &[], PageSurface::Text), before);
}

/// A scanned page's recognised text sets each line at its own rounded
/// size; the continuation is still a line of the column.
#[test]
fn test_a_continuation_at_another_size_still_joins() {
    let mut next = prose(&["ment held for all.", "A second line."]);
    next[0].font_size = 9.0;
    let pages = joined(
        &["The rule of govern-\n", "ment held for all.\n"],
        vec![prose(&["An opening line.", "The rule of govern-"]), next],
        &[],
        &[],
        PageSurface::Text,
    );
    assert_eq!(pages, ["The rule of government\n", "held for all.\n"]);
}

/// A table row or a list item on either side is no paragraph to join.
#[test]
fn test_a_table_row_at_the_page_foot_is_not_joined() {
    let bodies = || {
        vec![
            prose(&["An opening line.", "| a | b- |"]),
            prose(&["c is next", "More."]),
        ]
    };
    let before = ["| a | b- |\n", "c is next\n"];
    assert_eq!(joined(&before, bodies(), &[], &[], PageSurface::Markdown), before);
    let before = ["text of govern-\n", "- ment item\n"];
    assert_eq!(joined(&before, bodies(), &[], &[], PageSurface::Markdown), before);
}

fn ordered(text: &str, x: f32, y: f32, w: f32, size: f32, rise: f32) -> OrderedTextSpan {
    OrderedTextSpan::new(
        TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, y, w, size),
            font_size: size,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            past_pen: Vec::new(),
            text_rise: rise,
            ..Default::default()
        },
        0,
    )
}

/// A title the outline lists is read over the runs that spell it, a whole
/// line of them; a line that goes on past it is not the title.
#[test]
fn test_an_outline_title_is_matched_over_split_runs() {
    let titles = vec![("6.5electricalcharacteristics".to_string(), 2u8, f32::NAN)];
    let owned = [
        ordered("6.5 ", 72.0, 700.0, 18.0, 11.0, 0.0),
        ordered("Electrical Characteristics", 92.0, 700.0, 120.0, 11.0, 0.0),
        ordered("body text follows on the next line", 72.0, 680.0, 150.0, 9.0, 0.0),
    ];
    let spans: Vec<&OrderedTextSpan> = owned.iter().collect();
    assert_eq!(
        outline_heading_levels(&spans, Some(&titles), None, &[]),
        vec![Some(2), Some(2), None]
    );
    // The same words with a page number after them on the line are a
    // contents entry, not the heading.
    let entry = [
        ordered("6.5 Electrical Characteristics", 72.0, 700.0, 140.0, 11.0, 0.0),
        ordered("10", 230.0, 700.0, 10.0, 11.0, 0.0),
    ];
    let spans: Vec<&OrderedTextSpan> = entry.iter().collect();
    assert_eq!(outline_heading_levels(&spans, Some(&titles), None, &[]), vec![None, None]);
    // And no titles, no levels.
    assert_eq!(outline_heading_levels(&spans, None, None, &[]), vec![None, None]);
}

/// Two outline entries that spell the same title, at different levels,
/// name one span range: the first entry's level is the heading's, and the
/// answer does not depend on the order candidates are visited in.
#[test]
fn test_two_outline_entries_for_one_span_range_resolve_to_the_first() {
    let owned = [
        ordered("Overview", 72.0, 700.0, 60.0, 11.0, 0.0),
        ordered("body text follows on the next line", 72.0, 680.0, 150.0, 9.0, 0.0),
    ];
    let spans: Vec<&OrderedTextSpan> = owned.iter().collect();
    let titles = vec![
        ("overview".to_string(), 1u8, f32::NAN),
        ("overview".to_string(), 3u8, f32::NAN),
    ];
    for _ in 0..20 {
        assert_eq!(outline_heading_levels(&spans, Some(&titles), None, &[]), vec![Some(1), None]);
    }
    let swapped = vec![titles[1].clone(), titles[0].clone()];
    assert_eq!(outline_heading_levels(&spans, Some(&swapped), None, &[]), vec![Some(3), None]);
}

/// One copy of a title is the heading: the one nearest the view's top, not
/// a copy in the margin, not a cell of a table.
#[test]
fn test_one_copy_of_an_outline_title_is_the_heading() {
    let mut owned = [
        ordered("Results", 72.0, 770.0, 40.0, 9.0, 0.0),
        ordered("Results", 72.0, 700.0, 40.0, 9.0, 0.0),
        ordered("Results", 72.0, 500.0, 40.0, 9.0, 0.0),
    ];
    for s in owned.iter_mut() {
        s.span.font_weight = crate::layout::FontWeight::Bold;
    }
    let spans: Vec<&OrderedTextSpan> = owned.iter().collect();
    let extent = Some((0.0, 792.0));
    let none_given = vec![("results".to_string(), 1u8, f32::NAN)];
    // The margin copy is no heading; of the others the highest is.
    assert_eq!(
        outline_heading_levels(&spans, Some(&none_given), extent, &[]),
        vec![None, Some(1), None]
    );
    // With a view top, the copy nearest it.
    let at_500 = vec![("results".to_string(), 1u8, 505.0)];
    assert_eq!(
        outline_heading_levels(&spans, Some(&at_500), extent, &[]),
        vec![None, None, Some(1)]
    );
    // A cell of a table is none.
    assert_eq!(
        outline_heading_levels(&spans, Some(&none_given), extent, &[false, true, false]),
        vec![None, None, Some(1)]
    );
}

/// A paragraph the outline names, set as body text, is no heading; the
/// same line set bold is one.
#[test]
fn test_an_outline_names_a_body_paragraph_and_it_stays_a_paragraph() {
    let titles = vec![("thegatesopenatdusk.".to_string(), 1u8, f32::NAN)];
    let mut owned = [
        ordered("The keeper walks along the lock", 72.0, 720.0, 300.0, 10.0, 0.0),
        ordered("The gates open at dusk.", 72.0, 700.0, 120.0, 10.0, 0.0),
        ordered("and the river bends past the mill", 72.0, 680.0, 300.0, 10.0, 0.0),
    ];
    let spans: Vec<&OrderedTextSpan> = owned.iter().collect();
    assert_eq!(outline_heading_levels(&spans, Some(&titles), None, &[]), vec![None; 3]);
    owned[1].span.font_weight = crate::layout::FontWeight::Bold;
    let spans: Vec<&OrderedTextSpan> = owned.iter().collect();
    assert_eq!(
        outline_heading_levels(&spans, Some(&titles), None, &[]),
        vec![None, Some(1), None]
    );
    // A numbered title at the body's size in the body's face is one.
    let numbered = vec![("1.introduction".to_string(), 1u8, f32::NAN)];
    let owned = [
        ordered("The keeper walks along the lock", 72.0, 720.0, 300.0, 10.0, 0.0),
        ordered("1. Introduction", 72.0, 700.0, 80.0, 10.0, 0.0),
        ordered("and the river bends past the mill", 72.0, 680.0, 300.0, 10.0, 0.0),
    ];
    let spans: Vec<&OrderedTextSpan> = owned.iter().collect();
    assert_eq!(
        outline_heading_levels(&spans, Some(&numbered), None, &[]),
        vec![None, Some(1), None]
    );
}

/// Raised and lowered runs: by baseline, by declared text rise, and not by
/// a smaller run on its base's own baseline.
#[test]
fn test_raised_and_lowered_runs_are_scripts() {
    let owned = [
        ordered("word", 72.0, 700.0, 40.0, 11.0, 0.0),
        ordered("1", 112.0, 705.0, 4.0, 7.0, 0.0),
        ordered("word", 72.0, 600.0, 40.0, 11.0, 0.0),
        ordered("2", 112.0, 597.0, 4.0, 7.0, 0.0),
        ordered("word", 72.0, 500.0, 40.0, 11.0, 0.0),
        ordered("unit", 112.0, 500.0, 18.0, 7.0, 0.0),
        ordered("word", 72.0, 400.0, 40.0, 11.0, 0.0),
        ordered("3", 112.0, 400.0, 4.0, 7.0, 0.5),
    ];
    let spans: Vec<&OrderedTextSpan> = owned.iter().collect();
    assert_eq!(script_levels(&spans), vec![0, 1, 0, -1, 0, 0, 0, 1]);
}

/// A page whose most common size is the document's body keeps that body as
/// its heading base whether or not a smaller note shares the page: the 12 pt
/// ceiling is for a page with no body of its own.
#[test]
fn test_the_documents_body_is_the_heading_base_on_a_page_with_a_note() {
    let run = |size: f32, y: f32| {
        OrderedTextSpan::new(
            TextSpan {
                text: "words".to_string(),
                bbox: crate::geometry::Rect::new(72.0, y, 40.0, size),
                font_size: size,
                ..Default::default()
            },
            0,
        )
    };
    let mut owned: Vec<OrderedTextSpan> =
        (0..6).map(|k| run(14.0, 600.0 - 18.0 * k as f32)).collect();
    owned.push(run(18.0, 700.0));
    owned.push(run(10.0, 60.0));
    let spans: Vec<&OrderedTextSpan> = owned.iter().collect();
    // Without the document's body the page measures itself and is capped.
    assert_eq!(heading_base(&spans, true, None).size, 12.0);
    // With it, the page's most common size is the body.
    assert_eq!(heading_base(&spans, true, Some(14.0)).size, 14.0);
    // A page whose most common size is smaller than the body keeps its own.
    let labels: Vec<OrderedTextSpan> = (0..6).map(|k| run(9.5, 600.0 - 12.0 * k as f32)).collect();
    let spans: Vec<&OrderedTextSpan> = labels.iter().collect();
    assert_eq!(heading_base(&spans, true, Some(14.0)).size, 9.5);
    // And a page of display lines in a document of 14 pt text (a slide, a
    // poster) keeps its own measure: the document's body does not turn
    // each of its large lines into a heading.
    let mut slide: Vec<OrderedTextSpan> =
        (0..8).map(|k| run(20.0, 600.0 - 24.0 * k as f32)).collect();
    slide.push(run(14.0, 100.0));
    let spans: Vec<&OrderedTextSpan> = slide.iter().collect();
    assert_eq!(
        heading_base(&spans, true, Some(14.0)).size,
        heading_base(&spans, true, None).size
    );
}
