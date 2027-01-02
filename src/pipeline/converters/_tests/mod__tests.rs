use super::*;

/// A page's paragraph styles are those of lines whose sentence runs on
/// into the next line at their left edge; a regular-weight run in one is
/// body text wherever it stands, a run in another size or bold is not.
#[test]
fn test_a_run_in_the_pages_paragraph_style_is_body_text() {
    let run = |text: &str, x: f32, y: f32, size: f32, weight: crate::layout::FontWeight| {
        OrderedTextSpan::new(
            TextSpan {
                text: text.to_string(),
                bbox: crate::geometry::Rect::new(x, y, 300.0, size),
                font_size: size,
                font_weight: weight,
                font_name: "ABCDEF+Serif".to_string(),
                ..Default::default()
            },
            0,
        )
    };
    use crate::layout::FontWeight::{Bold, Normal};
    let lone = |r: OrderedTextSpan| {
        let mut page = vec![
            run("a paragraph set at twelve points that", 72.0, 600.0, 12.0, Normal),
            run("runs on into its next line here", 72.0, 586.0, 12.0, Normal),
        ];
        page.push(r);
        page
    };
    let check = |page: &[OrderedTextSpan], at: usize| {
        let sorted: Vec<&OrderedTextSpan> = page.iter().collect();
        in_paragraph_style(&paragraph_styles(&sorted), &sorted, at)
    };
    // A one-line note in the style, its subset tag another one.
    let mut note = run("* a one-line note", 72.0, 500.0, 12.0, Normal);
    note.span.font_name = "GHIJKL+Serif".to_string();
    assert!(check(&lone(note), 2));
    assert!(!check(&lone(run("Title", 72.0, 700.0, 18.0, Normal)), 2));
    assert!(!check(&lone(run("Label", 72.0, 700.0, 12.0, Bold)), 2));
    // A subhead opening its line in another face keeps its level.
    let mut subhead = run("Subhead", 72.0, 700.0, 12.0, Normal);
    subhead.span.font_name = "Sans".to_string();
    assert!(!check(&lone(subhead), 2), "another face");
    // A link in mid-line, in another colour, is in the prose's style.
    let mut page = lone(run("a line of prose with a", 72.0, 520.0, 12.0, Normal));
    let mut link = run("link", 300.0, 520.0, 12.0, Normal);
    link.span.color = crate::model::Color::new(0.0, 0.0, 0.8);
    page.push(link);
    assert!(check(&page, 3), "a mid-line link");
}

/// A run of three or more of one bullet glyph is content (a rating row),
/// not a list marker; one glyph, or a pair drawn twice, is a marker.
#[test]
fn test_a_run_of_three_bullet_glyphs_is_not_a_bullet() {
    assert!(starts_with_bullet_glyph("\u{2022} item"));
    assert!(starts_with_bullet_glyph("\u{2022}\u{2022} item"));
    assert!(!starts_with_bullet_glyph("\u{2022}\u{2022}\u{2022} Rust"));
    assert!(!starts_with_bullet_glyph("\u{25CF}\u{25CF}\u{25CF}\u{25CB}\u{25CB} Rust"));
}

/// An ellipsis with its full stop is prose, and only a numeral is an entry
/// number: a word of roman letters is not.
#[test]
fn test_an_ellipsis_and_a_roman_looking_word_do_not_end_a_contents_entry() {
    assert!(!ends_with_a_leader("and then...."));
    // A page number directly against the leader run is the entry's number.
    assert!(ends_with_a_leader("Chapter 1.......................................1"));
    assert!(ends_with_a_leader("Chapter 2 . . . . . . . . . . . .14"));
    // ... but a short run beside digits is an ellipsis or a decimal.
    assert!(!ends_with_a_leader("and then...3"));
    assert!(!ends_with_a_leader("version 1.2"));
    assert!(!ends_with_a_leader("Total 12"));
    assert!(!ends_with_a_leader("Wait ... mild"));
    assert!(!ends_with_a_leader("Wait . . . vivid"));
    assert!(ends_with_a_leader("Methods ..... iv"));
    assert!(ends_with_a_leader("Methods ..... XIV"));
    assert!(ends_with_a_leader("Introduction ........ 5"));
}

fn marker(x: f32, y: f32, bottom: f32) -> ListMarker {
    ListMarker {
        x,
        y,
        size: 10.0,
        bottom,
        width: 2,
    }
}

/// Four indents of one step are four levels, each past its parent's
/// content column; markers set at irregular places (centred lines) are
/// not read for depth.
#[test]
fn test_regular_indents_are_levels_and_irregular_ones_are_not() {
    let stair = [
        marker(72.0, 700.0, 700.0),
        marker(90.0, 688.0, 688.0),
        marker(108.0, 676.0, 676.0),
        marker(126.0, 664.0, 664.0),
    ];
    let got = list_marker_depths(&stair);
    assert_eq!(got.iter().map(|d| d.0).collect::<Vec<_>>(), [0, 1, 2, 3]);
    assert_eq!(got.iter().map(|d| d.1).collect::<Vec<_>>(), [0, 2, 4, 6]);
    let centred = [
        marker(150.0, 700.0, 700.0),
        marker(131.0, 688.0, 688.0),
        marker(188.0, 676.0, 676.0),
        marker(120.0, 664.0, 664.0),
        marker(171.0, 652.0, 652.0),
    ];
    assert!(list_marker_depths(&centred).iter().all(|d| *d == (0, 0)));
}

/// A body that wraps over many lines does not end the run: the next
/// marker follows the end of the item, not its marker.
#[test]
fn test_a_long_item_body_does_not_end_the_list_run() {
    let items = [
        marker(72.0, 700.0, 700.0),
        marker(90.0, 688.0, 640.0),
        marker(90.0, 628.0, 628.0),
    ];
    assert_eq!(
        list_marker_depths(&items)
            .iter()
            .map(|d| d.0)
            .collect::<Vec<_>>(),
        [0, 1, 1]
    );
}

/// A line under the start of a full line's text wraps it, whatever group
/// the order put it in; under a short line, set in from the text's start,
/// under a stack of short labels or figures, under a table row, after a
/// blank line, or after the only line of its group, it does not.
#[test]
fn test_a_line_under_a_full_lines_text_wraps_it() {
    let at = |text: &str, x: f32, y: f32, w: f32, group: usize| {
        OrderedTextSpan::new(
            crate::layout::TextSpan {
                text: text.to_string(),
                bbox: crate::geometry::Rect::new(x, y, w, 10.0),
                font_size: 10.0,
                ..Default::default()
            },
            0,
        )
        .with_group(group)
    };
    // A keyed entry's first line, then its second line run to the margin.
    let key = at("[K1] ", 72.0, 700.0, 36.0, 0);
    let first = at("the boat left the harbour at dawn", 130.0, 700.0, 410.0, 0);
    let second = at("and sailed along the coast", 130.0, 686.0, 250.0, 0);
    let rest = at("until the evening", 380.0, 686.0, 160.0, 0);
    let last = at("Noon, 1990.", 128.0, 672.0, 130.0, 1);
    let before = [&key, &first, &second, &rest];
    let edges = group_extents(&before);
    assert!(wraps_a_full_line(&before, &last, &edges));
    // The second line wraps the first, the key aside, under an earlier
    // entry's full line that sets the measure.
    let earlier = at("an earlier entry ends on a full line", 130.0, 728.0, 410.0, 0);
    let opening = [&earlier, &key, &first];
    assert!(wraps_a_full_line(&opening, &second, &group_extents(&opening)));
    // Under a short line, or set in by a paragraph indent, it does not.
    let short = at("a short last line.", 130.0, 686.0, 90.0, 0);
    assert!(!wraps_a_full_line(&[&key, &first, &short], &last, &edges));
    let indented = at("A new paragraph", 142.0, 672.0, 130.0, 1);
    assert!(!wraps_a_full_line(&before, &indented, &edges));
    // A stack of short labels at the margin is no text.
    let label_above = at("PUMP A INLET", 420.0, 714.0, 120.0, 13);
    let label = at("PUMP B INLET", 420.0, 700.0, 120.0, 13);
    let label_below = at("PUMP B OUTLET", 420.0, 686.0, 120.0, 14);
    let labels = [&label_above, &label];
    assert!(!wraps_a_full_line(&labels, &label_below, &group_extents(&labels)));
    // Nor is a column of figures.
    let figure_above = at("1,200,300", 470.0, 714.0, 70.0, 6);
    let figure = at("340,050", 470.0, 700.0, 70.0, 6);
    let figure_below = at("90,400", 470.0, 686.0, 70.0, 7);
    let figures = [&figure_above, &figure];
    assert!(!wraps_a_full_line(&figures, &figure_below, &group_extents(&figures)));
    // A table row reaches the margin with its cells a column gap apart;
    // the next row is no wrap of it.
    let head = at("Station 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17", 130.0, 658.0, 410.0, 0);
    let row_label = at("Quay", 130.0, 644.0, 30.0, 0);
    let cells = at("5,100 0 0 3,000 0 900 0 0", 300.0, 644.0, 240.0, 0);
    let next_row = at("Pier", 130.0, 630.0, 25.0, 1);
    let rows = [&head, &row_label, &cells];
    assert!(!wraps_a_full_line(&rows, &next_row, &group_extents(&rows)));
    // A list in a narrow column beside wider text in its group is no
    // full line, though it ends where the line above it does.
    let wide = at("a line of the text beside the list, at full measure", 72.0, 560.0, 300.0, 4);
    let entry_above = at("a keeper of the lighthouse on", 390.0, 564.0, 130.0, 4);
    let entry = at("the northern cape near the town", 390.0, 550.0, 132.0, 4);
    let next_entry = at("Another Keeper, Warden of", 390.0, 536.0, 118.0, 5);
    let list = [&wide, &entry_above, &entry];
    assert!(!wraps_a_full_line(&list, &next_entry, &group_extents(&list)));
    // A blank line of spaces is no wrap, nor a line past a blank line.
    let blank_line = at(" ", 130.0, 672.0, 2.7, 1);
    assert!(!wraps_a_full_line(&before, &blank_line, &edges));
    let after_blank = at("Dusk, 1991.", 128.0, 658.0, 130.0, 1);
    assert!(!wraps_a_full_line(&before, &after_blank, &edges));
    // A group of one line under a running head sets no margin.
    let head_line = at("A RUNNING HEAD", 400.0, 760.0, 140.0, 8);
    let alone = at("the only line of its paragraph, at the margin", 130.0, 700.0, 410.0, 9);
    let below = at("the next line", 130.0, 686.0, 140.0, 10);
    let lone = [&head_line, &alone];
    assert!(!wraps_a_full_line(&lone, &below, &group_extents(&lone)));
    // Right-to-left lines are left as they were.
    let rtl_above = at("\u{5d0}\u{5d1}\u{5d2}", 130.0, 714.0, 410.0, 11);
    let rtl = at("\u{5d0}\u{5d1}\u{5d2}", 130.0, 700.0, 410.0, 11);
    let rtl_next = at("\u{5d0}\u{5d1}\u{5d2}", 130.0, 686.0, 300.0, 12);
    let rtl_lines = [&rtl_above, &rtl];
    assert!(!wraps_a_full_line(&rtl_lines, &rtl_next, &group_extents(&rtl_lines)));
}

/// A bracketed label standing alone before a gapped run on its baseline
/// opens an entry; a citation with no gap after it does not.
#[test]
fn test_a_label_with_a_gapped_run_beside_it_opens_an_entry() {
    let at = |text: &str, x: f32, w: f32| crate::layout::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, 700.0, w, 10.0),
        font_size: 10.0,
        ..Default::default()
    };
    let label = at("[AB09] ", 72.0, 36.0);
    assert!(opens_a_labelled_entry(&label, Some(&at("Ann Brown", 130.0, 50.0))));
    assert!(!opens_a_labelled_entry(&label, Some(&at("Ann Brown", 109.0, 50.0))));
    assert!(!opens_a_labelled_entry(
        &at("[12] shows", 72.0, 50.0),
        Some(&at("x", 130.0, 5.0))
    ));
    assert!(!opens_a_labelled_entry(&label, None));
}

/// A contents entry ends in a leader run (and its number); a prose
/// ellipsis does not, and neither does a line with no leader at all.
#[test]
fn test_a_leader_run_ends_a_contents_entry_but_a_prose_ellipsis_does_not() {
    assert!(ends_with_a_leader("Introduction ........ 5"));
    assert!(ends_with_a_leader("Introduction ........"));
    assert!(ends_with_a_leader("Methods . . . iv"));
    assert!(!ends_with_a_leader("and so on..."));
    assert!(!ends_with_a_leader("wait for it . . ."));
    assert!(!ends_with_a_leader("The results are in Table 5"));
}

/// One row of bold cells is a heading laid out as a table only when it
/// names a section: a number, then a title. A totals row is data.
#[test]
fn test_only_a_numbered_title_row_is_a_heading_layout() {
    use crate::structure::table_extractor::{Table, TableCell, TableRow};
    let one_row = |cells: &[&str]| {
        let mut row = TableRow::new(false);
        row.cells = cells
            .iter()
            .map(|t| {
                let mut c = TableCell::new(t.to_string(), false);
                c.spans = vec![TextSpan {
                    text: t.to_string(),
                    font_size: 10.0,
                    font_weight: crate::layout::FontWeight::Bold,
                    ..Default::default()
                }];
                c
            })
            .collect();
        let mut table = Table::new();
        table.rows.push(row);
        table
    };
    assert!(is_heading_layout_table(&one_row(&["6.1", "Network preparation"]), 9.0));
    assert!(is_heading_layout_table(&one_row(&["4.", "Results"]), 9.0));
    assert!(!is_heading_layout_table(&one_row(&["Total", "1,250.00"]), 9.0));
    assert!(!is_heading_layout_table(&one_row(&["2024", "1,250.00"]), 9.0));
    assert!(is_heading_layout_table(&one_row(&["1", "Introduction"]), 9.0));
    assert!(is_heading_layout_table(&one_row(&["12", "Appendix"]), 9.0));
    assert!(is_heading_layout_table(&one_row(&["A.1", "Appendix"]), 9.0));
    assert!(is_heading_layout_table(&one_row(&["IV.", "Results"]), 9.0));
}

/// A heading line whose geometry is not a number is neither demoted nor
/// the cause of a panic: every comparison with it is false, so it keeps
/// its tag.
#[test]
fn test_headings_with_non_finite_geometry_stay_headings() {
    let line = |y: f32, size: f32, width: f32, tag: Option<StructRole>| {
        let mut s = OrderedTextSpan::new(
            TextSpan {
                text: "A line of text that is long enough".to_string(),
                font_size: size,
                bbox: crate::geometry::Rect::new(72.0, y, width, size),
                ..Default::default()
            },
            0,
        );
        s.struct_role = tag;
        s
    };
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let spans = [
            line(700.0, 11.0, 400.0, None),
            line(680.0, bad, 400.0, Some(StructRole::Heading(1))),
            line(bad, 11.0, 100.0, Some(StructRole::Heading(1))),
        ];
        let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
        let body_text = headings_set_as_body_text(&refs);
        assert!(!body_text[1], "size {bad}");
        assert!(!body_text[2], "short line, baseline {bad}");
    }
}

#[test]
fn test_page_anchor() {
    assert_eq!(page_anchor(0), "#page-1");
    assert!(is_page_anchor("#page-12"));
    assert!(!is_page_anchor("#page-"));
    assert!(!is_page_anchor("#page-1x"));
    assert!(!is_page_anchor("javascript:#page-1"));
    // Markdown keeps its scheme check: a page anchor is not a URL.
    assert!(!is_safe_link_uri("#page-1"));
}

/// RFC 3986 §5.4.1's normal examples.
#[test]
fn test_resolve_uri_reference() {
    let base = "http://a/b/c/d;p?q";
    for (r, want) in [
        ("g", "http://a/b/c/g"),
        ("./g", "http://a/b/c/g"),
        ("g/", "http://a/b/c/g/"),
        ("/g", "http://a/g"),
        ("//g", "http://g"),
        ("?y", "http://a/b/c/d;p?y"),
        ("g?y", "http://a/b/c/g?y"),
        ("#s", "http://a/b/c/d;p?q#s"),
        ("g#s", "http://a/b/c/g#s"),
        ("..", "http://a/b/"),
        ("../g", "http://a/b/g"),
        ("../..", "http://a/"),
        ("../../g", "http://a/g"),
        ("", "http://a/b/c/d;p?q"),
        ("https://x/y", "https://x/y"),
    ] {
        assert_eq!(resolve_uri_reference(base, r), want, "{r}");
    }
    // A base that is not absolute leaves the reference alone.
    assert_eq!(resolve_uri_reference("docs/", "a.html"), "a.html");
}

#[test]
fn test_create_converter_markdown() {
    let converter = create_converter("markdown").unwrap();
    assert_eq!(converter.name(), "MarkdownOutputConverter");
    assert_eq!(converter.mime_type(), "text/markdown");
}

#[test]
fn test_create_converter_html() {
    let converter = create_converter("html").unwrap();
    assert_eq!(converter.name(), "HtmlOutputConverter");
    assert_eq!(converter.mime_type(), "text/html");
}

#[test]
fn test_create_converter_text() {
    let converter = create_converter("text").unwrap();
    assert_eq!(converter.name(), "PlainTextConverter");
    assert_eq!(converter.mime_type(), "text/plain");
}

#[test]
fn test_create_converter_unknown() {
    // An unknown format is an error that names it, as an unknown filter is.
    match create_converter("unknown") {
        Err(crate::error::Error::Unsupported(what)) => assert!(what.contains("unknown")),
        other => panic!("expected an unsupported-format error, got {:?}", other.map(|_| ())),
    }
}

// ========================================================================
// Key-value pair merging tests
// ========================================================================

#[test]
fn test_key_value_pair_merging_basic() {
    let input = "Grand Total\n$750.00\nNet Amount\n$250.00\n";
    let expected = "Grand Total $750.00\nNet Amount $250.00\n";
    assert_eq!(merge_key_value_pairs(input), expected);
}

#[test]
fn test_a_value_line_that_opens_with_a_run_kept_apart_is_not_joined() {
    let input = "- Third byte: the device returns the low byte\n\n3.3 V **Part** VDD\n";
    let kept = merge_key_value_pairs_except(input, |line| line.starts_with("3.3 V"));
    assert_eq!(kept, input);
    // Without the run kept apart, the pass joins the pair as before.
    let joined = merge_key_value_pairs_except("Grand Total\n\n$750.00\n", |_| false);
    assert_eq!(joined, "Grand Total $750.00\n");
}

/// Markdown's backslashes are no part of what a line shows: they make no value
/// line too long to be one, and a run known to stand apart is found by its
/// own text.
#[test]
fn test_markdown_escapes_do_not_change_which_lines_are_label_and_value() {
    let two_values = "(3.4) p -1 \\<b(s0)\\<c1 and x2+y\n\n2\n";
    assert_eq!(two_values.lines().next().unwrap().chars().count(), 31);
    assert_eq!(merge_key_value_pairs_except(two_values, |_| false), two_values);

    let stands_apart = "Next page\n\n5($'\\<\n";
    assert_eq!(merge_key_value_pairs_except(stands_apart, |line| line == "5($'<"), stands_apart);
}

#[test]
fn test_key_value_pair_merging_no_false_positive_on_sentences() {
    // Lines ending with period should not be treated as labels.
    let input = "This is a sentence.\n$100.00\n";
    assert_eq!(merge_key_value_pairs(input), input);
}

#[test]
fn test_key_value_pair_merging_negative_numbers() {
    let input = "Balance Due\n-$42.50\n";
    let expected = "Balance Due -$42.50\n";
    assert_eq!(merge_key_value_pairs(input), expected);
}

#[test]
fn test_key_value_pair_merging_plain_numbers() {
    let input = "Account Number\n434508032\n";
    let expected = "Account Number 434508032\n";
    assert_eq!(merge_key_value_pairs(input), expected);
}

#[test]
fn test_a_markdown_link_destination_is_safe_and_cannot_break_out() {
    assert_eq!(
        markdown_link_destination("https://a.example/x y(1)"),
        Some("https://a.example/x%20y%281%29".to_string())
    );
    assert_eq!(markdown_link_destination("javascript:alert(1)"), None);
    assert_eq!(markdown_link_destination("https://a.example/\n# x"), None);
    assert_eq!(
        markdown_link_destination("https://a.example/<b>\"`[]"),
        Some("https://a.example/%3Cb%3E%22%60%5B%5D".to_string())
    );
}

#[test]
fn test_is_safe_link_uri_allows_navigable_and_rejects_active_content() {
    for ok in [
        "https://example.com",
        "http://x",
        "mailto:a@b.com",
        "tel:+15551234",
        "FTP://h",
    ] {
        assert!(is_safe_link_uri(ok), "{ok} should be allowed");
    }
    for bad in [
        "javascript:alert(1)",
        "  javascript:alert(1)",
        "JavaScript:alert(1)",
        "data:text/html,<script>",
        "vbscript:msgbox",
        "file:///etc/passwd",
        "relative/path",
        "",
    ] {
        assert!(!is_safe_link_uri(bad), "{bad} should be rejected");
    }
}

/// A link's target is looked at no further than its scheme, which white space may precede.
#[test]
fn test_the_scheme_of_a_link_is_read_from_its_start() {
    assert!(is_safe_link_uri("\u{a0} HTTPS://example.com"));
    assert!(is_safe_link_uri(&format!("{}http://x", " ".repeat(64))));
    assert!(!is_safe_link_uri(&format!("{}http://x", " ".repeat(65))));
    assert!(!is_safe_link_uri(" ".repeat(70).as_str()));
    assert!(!is_safe_link_uri("http:/"));
    assert!(!is_safe_link_uri("htt\u{e9}://x"));
}

/// Runs under the placeholder a font that names itself nowhere is
/// reported under are one face when one font drew them and two when two
/// did; a name is one face with itself and with its subset-tagged forms.
#[test]
fn test_runs_under_the_unnamed_font_placeholder_are_told_apart_by_their_font() {
    let unnamed = crate::fonts::font_dict::UNNAMED_FONT;
    let run = |font_key: u32| TextSpan {
        font_name: unnamed.to_string(),
        font_key,
        ..TextSpan::default()
    };
    assert!(same_face_of(&run(1), &run(1)), "one font is one face");
    assert!(!same_face_of(&run(1), &run(2)), "two fonts are two faces");
    let named = TextSpan {
        font_name: "Helvetica".to_string(),
        ..TextSpan::default()
    };
    assert!(!same_face_of(&run(1), &named), "a nameless font is not a named one");
    assert!(!same_face_of(&run(0), &run(1)), "an unkeyed run is not a keyed font's");
    // The same, by font rather than by face.
    assert!(same_font_of(&run(1), &run(1)));
    assert!(!same_font_of(&run(1), &run(2)));
    assert!(
        !same_font_of(
            &named,
            &TextSpan {
                font_name: "ABCDEF+Helvetica".to_string(),
                ..TextSpan::default()
            }
        ),
        "two subsets are two fonts, though one face"
    );
    assert!(same_face(unnamed, unnamed));
    assert!(same_face("ABCDEF+Helvetica", "GHIJKL+Helvetica"));
    assert!(!same_face("Helvetica", "Courier"));
}

#[test]
fn test_key_value_merge_does_not_glue_list_items_to_headings() {
    // A heading/label must not absorb the following list item, whether
    // the item is a bullet ("- ...") or an ordered marker ("1. ...").
    let bullet = "## Highlights\n- Revenue grew steadily.\n";
    assert_eq!(merge_key_value_pairs(bullet), bullet, "bullet item glued");
    let ordered = "## Next Steps\n1. Finalize the budget.\n";
    assert_eq!(merge_key_value_pairs(ordered), ordered, "ordered item glued");
}

#[test]
fn test_a_line_opening_with_a_range_enumerator_is_not_merged_upward() {
    let entry = "Part one\n11-14. Two friends meet\n";
    assert_eq!(merge_key_value_pairs(entry), entry);
    // A bare number after a label is still its value.
    assert_eq!(merge_key_value_pairs("Total\n11-14\n"), "Total 11-14\n");
}

#[test]
fn test_key_value_pair_merging_skips_long_values() {
    // A long "value" line should not be merged (it is probably a paragraph).
    let input = "Introduction\nThis is a full paragraph of text that continues.\n";
    assert_eq!(merge_key_value_pairs(input), input);
}

#[test]
fn test_key_value_pair_merging_preserves_blank_lines() {
    let input = "Section A\n\nTotal\n$100\n";
    let expected = "Section A\n\nTotal $100\n";
    assert_eq!(merge_key_value_pairs(input), expected);
}

#[test]
fn test_key_value_pair_merging_consecutive_pairs() {
    let input = "Subtotal\n$200.00\nTax\n$18.00\nTotal\n$218.00\n";
    let expected = "Subtotal $200.00\nTax $18.00\nTotal $218.00\n";
    assert_eq!(merge_key_value_pairs(input), expected);
}

#[test]
fn test_key_value_pair_merging_euro_and_pound() {
    let input = "Price\n€49.99\nShipping\n£5.00\n";
    let expected = "Price €49.99\nShipping £5.00\n";
    assert_eq!(merge_key_value_pairs(input), expected);
}

#[test]
fn test_key_value_pair_merging_parenthesized_negative() {
    let input = "Net Loss\n(1,234.56)\n";
    let expected = "Net Loss (1,234.56)\n";
    assert_eq!(merge_key_value_pairs(input), expected);
}

#[test]
fn test_key_value_pair_merging_no_merge_value_value() {
    // Two consecutive value-only lines should not merge.
    let input = "$100\n$200\n";
    assert_eq!(merge_key_value_pairs(input), input);
}

/// An enumerator alone is a list item with a label and no body: it starts
/// its own line, not the end of the item above. A number is still a value.
#[test]
fn test_an_enumerator_alone_is_not_a_value() {
    for input in [
        "1. first entry\n2.\n3. third entry\n",
        "a) first entry\n\nb)\n",
    ] {
        assert_eq!(merge_key_value_pairs(input), input);
    }
    assert_eq!(merge_key_value_pairs("Quantity\n2\n"), "Quantity 2\n");
}

#[test]
fn test_key_value_pair_merging_empty_input() {
    assert_eq!(merge_key_value_pairs(""), "");
    assert_eq!(merge_key_value_pairs("single line\n"), "single line\n");
}

// ========================================================================
// has_horizontal_gap CJK suppression tests
// ========================================================================

/// A cell's run is linked where linked pieces of one target cover it,
/// each stretch counted once, a neighbour's sliver aside; a run covered
/// in part, crossed by another target, on another line, or of several
/// lines with one linked, is not.
#[test]
fn test_a_run_is_linked_where_one_targets_pieces_cover_it() {
    let rect = crate::geometry::Rect::new;
    let piece = |x: f32, w: f32, uri: &str| {
        let mut s = OrderedTextSpan::new(
            crate::layout::TextSpan {
                text: "x".into(),
                bbox: rect(x, 100.0, w, 10.0),
                ..Default::default()
            },
            0,
        );
        s.link_uri = Some(std::sync::Arc::from(uri));
        s
    };
    let run = |x: f32, w: f32, y: f32| crate::layout::TextSpan {
        text: "x".into(),
        bbox: rect(x, y, w, 10.0),
        ..Default::default()
    };
    let pieces = [
        piece(100.0, 60.0, "https://a.example/one"),
        piece(160.0, 40.0, "https://a.example/one"),
        piece(300.0, 50.0, "https://a.example/two"),
        piece(350.0, 50.0, "https://a.example/three"),
    ];
    let links = run_links(pieces.iter());
    assert_eq!(links.of(&run(100.0, 100.0, 100.0)).map(|u| &**u), Some("https://a.example/one"));
    assert!(links.of(&run(100.0, 200.0, 100.0)).is_none(), "linked in part");
    assert!(links.of(&run(300.0, 100.0, 100.0)).is_none(), "two targets");
    assert!(links.of(&run(100.0, 100.0, 140.0)).is_none(), "another line");
    assert!(run_links([].iter()).of(&run(100.0, 100.0, 100.0)).is_none());

    // A run of two lines, its first line linked: plain.
    let tall = crate::layout::TextSpan {
        text: "x".into(),
        bbox: rect(100.0, 95.0, 100.0, 20.0),
        font_size: 8.0,
        ..Default::default()
    };
    assert!(links.of(&tall).is_none(), "one line of two linked");
    // One line with a small superscript cut as a piece of its own.
    let mut sup = piece(895.0, 5.0, "https://a.example/seven");
    sup.span.bbox = rect(895.0, 104.0, 5.0, 6.0);
    let marked = [piece(800.0, 95.0, "https://a.example/seven"), sup];
    let line = crate::layout::TextSpan {
        text: "x".into(),
        bbox: rect(800.0, 100.0, 100.0, 12.0),
        font_size: 10.0,
        ..Default::default()
    };
    assert_eq!(
        run_links(marked.iter()).of(&line).map(|u| &**u),
        Some("https://a.example/seven"),
        "a superscript's piece leaves one line linked"
    );
    // Half the run linked, its piece drawn twice: still half.
    let twice = [
        piece(500.0, 50.0, "https://a.example/four"),
        piece(500.0, 50.0, "https://a.example/four"),
    ];
    assert!(
        run_links(twice.iter())
            .of(&run(500.0, 100.0, 100.0))
            .is_none(),
        "drawn twice"
    );
    // A neighbour's piece reaching over by a sliver leaves the link.
    let sliver = [
        piece(600.0, 100.0, "https://a.example/five"),
        piece(699.5, 60.0, "https://a.example/six"),
    ];
    assert_eq!(
        run_links(sliver.iter())
            .of(&run(600.0, 100.0, 100.0))
            .map(|u| &**u),
        Some("https://a.example/five")
    );
}

/// Build a minimal TextSpan for gap tests.
///
/// `x` is the left edge of the span, `w` is its width, `text` is the
/// content.  Font size is set to 10 so that the 0.15em threshold = 1.5.
fn make_span(x: f32, w: f32, text: &str) -> crate::layout::TextSpan {
    crate::layout::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, 0.0, w, 10.0),
        font_size: 10.0,
        ..Default::default()
    }
}

/// Symbol and Wingdings bullets, given as their private-use code points,
/// are list markers; another private-use code (a symbol font's letter) is
/// not.
#[test]
fn test_symbol_font_bullets_are_list_markers() {
    let span = |text: &str, font: &str| TextSpan {
        text: text.to_string(),
        font_name: font.to_string(),
        ..Default::default()
    };
    // Symbol's bullet in any font; the Wingdings bullets in Wingdings.
    assert!(is_bullet_span("\u{F0B7}"));
    assert!(span_is_bullet(&span(" \u{F06E} ", "ABCDEF+Wingdings-Regular")));
    assert!(span_starts_with_bullet(&span("\u{F06C} item", "Wingdings")));
    // The same codes in the Symbol font are Greek letters.
    assert!(!span_is_bullet(&span("\u{F06C}", "Symbol")));
    assert!(!span_starts_with_bullet(&span("\u{F06E} = 3", "SymbolMT")));
    assert!(!is_bullet_span("\u{F06E}"));
    assert!(!is_bullet_span("\u{F041}"));
}

/// A change of font a tenth of an em or more after a run of the same size
/// is a word space, under the generic threshold; the same gap in one font,
/// a contact across fonts, or a smaller script, is not.
/// Body-sized text after a label ends the heading; a run as large as a
/// display heading is part of it.
#[test]
fn test_a_run_in_label_needs_body_sized_text_after_it() {
    assert!(is_run_in_body_size(11.0, 11.0), "body text after a bold label");
    assert!(is_run_in_body_size(9.0, 9.0), "a label and its text in one size");
    assert!(!is_run_in_body_size(22.0, 11.0), "the rest of a 22 pt title");
    assert!(!is_run_in_body_size(13.77, 10.0), "a small-caps run of a title");
    // A paragraph set a size above the page's most common one.
    assert!(is_run_in_body_size(8.5, 7.0), "instructions over a form's notes");
    assert!(is_run_in_body_size(12.0, 10.0), "body text over table cells");
    assert!(is_run_in_body_size(14.0, 11.5), "a lead paragraph's text");
}

/// Text a quarter over the body after a run-in label goes on into the
/// next line in its size; a heading's own second run that size has no
/// such line under it.
#[test]
fn test_a_headings_second_run_a_quarter_over_the_body_is_no_run_in_text() {
    let run = |text: &str, x: f32, y: f32, size: f32| {
        OrderedTextSpan::new(
            TextSpan {
                text: text.to_string(),
                bbox: crate::geometry::Rect::new(x, y, 120.0, size),
                font_size: size,
                ..Default::default()
            },
            0,
        )
    };
    let heading = [
        run("What is", 72.0, 700.0, 15.0),
        run("new in this release", 130.0, 700.0, 15.0),
        run("body line", 72.0, 670.0, 12.0),
    ];
    let sorted: Vec<&OrderedTextSpan> = heading.iter().collect();
    assert!(!is_text_after_a_run_in_label(&sorted, 1, 12.0));
    let run_in = [
        run("Further changes.", 72.0, 700.0, 8.5),
        run("The office has made a page for", 150.0, 700.0, 8.5),
        run("the changes of this year and", 72.0, 689.8, 8.5),
    ];
    let sorted: Vec<&OrderedTextSpan> = run_in.iter().collect();
    assert!(is_text_after_a_run_in_label(&sorted, 1, 7.0));
    assert!(is_text_after_a_run_in_label(&sorted, 1, 8.5), "at the body size");
}

/// A comma drawn as a run of its own on a heading's line (where a link
/// is placed) holds no text: it is no body text after a run-in label.
#[test]
fn test_a_lone_comma_on_a_headings_line_is_no_text_after_a_label() {
    let run = |text: &str, x: f32, y: f32| {
        OrderedTextSpan::new(
            TextSpan {
                text: text.to_string(),
                bbox: crate::geometry::Rect::new(x, y, 90.0, 12.0),
                font_size: 12.0,
                ..Default::default()
            },
            0,
        )
    };
    let line = [
        run("Ada Lindqvist", 86.0, 559.5),
        run(",", 150.0, 559.5),
        run(" Bo Moreau, Cy Okafor", 191.2, 559.5),
        run("and Ed Hansen", 86.0, 545.5),
    ];
    let sorted: Vec<&OrderedTextSpan> = line.iter().collect();
    assert!(!is_text_after_a_run_in_label(&sorted, 1, 10.0));
    assert!(is_text_after_a_run_in_label(&sorted, 0, 10.0), "a run of words is");
}

#[test]
fn test_a_font_change_a_tenth_of_an_em_apart_is_a_word_gap() {
    // An italic face is flagged italic, as a font's descriptor or name
    // makes it.
    let run = |x: f32, w: f32, text: &str, font: &str| crate::layout::TextSpan {
        text: text.to_string(),
        font_name: font.to_string(),
        bbox: crate::geometry::Rect::new(x, 700.0, w, 10.0),
        font_size: 10.0,
        is_italic: font.contains("Italic"),
        ..Default::default()
    };
    let word = run(72.0, 30.0, "where", "Times-Roman");
    let gap = |a: &crate::layout::TextSpan, b: &crate::layout::TextSpan| {
        has_horizontal_gap(a, b) || font_change_word_gap(a, b)
    };
    assert!(gap(&word, &run(103.4, 5.0, "r", "MathItalic")));
    assert!(!gap(&word, &run(103.4, 5.0, "r", "Times-Roman")));
    assert!(!gap(&word, &run(102.6, 5.0, "]", "MathItalic")));
    // Punctuation and brackets across the change are no word space.
    assert!(!gap(&word, &run(103.4, 3.0, ",", "MathItalic")));
    assert!(!gap(&word, &run(103.4, 5.0, "(X)", "MathItalic")));
    assert!(!gap(&word, &run(103.4, 20.0, "-module", "MathItalic")));
    assert!(gap(&word, &run(103.4, 20.0, "-0.02", "MathItalic")));
    assert!(!gap(&word, &run(103.4, 8.0, "₊₁", "MathItalic")));
    assert!(!gap(&word, &run(103.4, 8.0, "/c", "MathItalic")));
    // Nor in writing that sets no word spaces.
    let han = run(72.0, 30.0, "分享", "SimSun");
    assert!(!gap(&han, &run(103.4, 10.0, "！", "MS-Mincho")));
    assert!(!gap(&han, &run(103.4, 10.0, "十分", "MS-Mincho")));
    // A CJK character beside a Latin word keeps the rule.
    assert!(gap(
        &run(72.0, 30.0, "string", "Times-Roman"),
        &run(103.4, 10.0, "的", "SimSun")
    ));
    let open = run(72.0, 4.0, "(", "Times-Roman");
    assert!(!gap(&open, &run(77.4, 5.0, "f", "MathItalic")));
    let mut script = run(103.4, 4.0, "2", "MathRoman7");
    script.font_size = 7.0;
    assert!(!gap(&word, &script));
    // Reading-order continuity keeps its own seam test.
    assert!(!has_horizontal_gap(&word, &run(103.4, 5.0, "r", "MathItalic")));
    // One upright face drawn from two font resources changes nothing the
    // reader sees: `AV` from one and an accented `Ś` from another are one
    // word. A seam of two scripts is a change even in one style.
    let av = run(72.0, 14.0, "AV", "TimesRomanStd");
    assert!(!gap(&av, &run(87.5, 7.0, "Śa", "TimesRomanAccents")));
    assert!(gap(&av, &run(87.5, 7.0, "α", "TimesRomanGreek")));
    // Two upright fonts of two families are a seen change.
    let n = run(72.0, 14.0, "πN", "CMR10");
    assert!(gap(&n, &run(87.5, 14.0, "det", "CMMIB10")));
    assert!(one_family_name("ABCDEF+TimesNewRomanMTStd", "TimesNewRomanPSMT"));
    assert!(!one_family_name("CMMI10", "CMR10"));
    // Two fonts without names share no family by their placeholder.
    assert!(!one_family_name(
        crate::fonts::font_dict::UNNAMED_FONT,
        crate::fonts::font_dict::UNNAMED_FONT
    ));
}

/// In a table cell, a line break after a word-final hyphen joins the
/// wrapped word without a space; any other line break, and a dash set
/// apart, still take one.
#[test]
fn test_cell_line_break_after_a_word_hyphen_takes_no_space() {
    let line = |x: f32, y: f32, w: f32, text: &str| crate::layout::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, y, w, 9.0),
        font_size: 9.0,
        ..Default::default()
    };
    let upper = line(144.0, 676.0, 200.0, "in controller sam-");
    let lower = line(144.0, 665.0, 80.0, "ple mode, then hold.");
    assert!(!cell_spans_need_space(&upper, &lower));
    let plain = line(144.0, 676.0, 200.0, "in controller sample");
    assert!(cell_spans_need_space(&plain, &lower));
    let apart = line(144.0, 676.0, 200.0, "range 1.85 -");
    assert!(cell_spans_need_space(&apart, &lower));
}

/// A document that declares its hyphens keeps a U+002D at a wrap; its
/// soft hyphen is still the marker that is stripped.
#[test]
fn test_declared_hyphens_keep_a_hard_hyphen_at_a_wrap() {
    let none = std::collections::HashSet::new();
    assert_eq!(
        hyphenated_wrap_len("stored frozen-", "thawed", &none, true),
        Some(WrapClose::KeepHyphen)
    );
    assert!(matches!(
        hyphenated_wrap_len("stored frozen-", "thawed", &none, false),
        Some(WrapClose::StripMarker(1))
    ));
    assert!(matches!(
        hyphenated_wrap_len("hyphen\u{00AD}", "ation", &none, true),
        Some(WrapClose::StripMarker(_))
    ));
}

/// A piece of a run cut at a link is a word apart from a run that jumps
/// back to the left of it: `14`, cut from `Theorem 14`, then a run a
/// column to its left, as after the uncut run. The jump leaves far more
/// than a word space, so the piece parts by geometry whatever its
/// characters' direction.
#[test]
fn test_link_cut_piece_parts_from_a_run_far_back_of_it() {
    let piece = make_span(496.8, 10.8, "14");
    let next = make_span(246.5, 7.1, "\u{2206}");
    assert!(has_horizontal_gap(&piece, &next));
    let whole = make_span(450.7, 56.9, "Theorem 14");
    assert!(has_horizontal_gap(&whole, &next));
    let mut cut = crate::pipeline::OrderedTextSpan::new(piece, 0);
    let after = crate::pipeline::OrderedTextSpan::new(next, 1);
    assert!(ordered_spans_have_gap(None, &cut, &after));
    cut.run_reads_ltr = reads_ltr("Theorem 14");
    assert!(ordered_spans_have_gap(None, &cut, &after));
}

/// A piece of a run cut at a link keeps the run's direction: a run that
/// jumps back far to the left of `14` while stretching back over it is
/// not wholly back of it, and only the direction the piece keeps from
/// `Theorem 14` tells the jump from a right-to-left number's next piece.
#[test]
fn test_link_cut_piece_keeps_its_run_direction() {
    let piece = make_span(496.8, 10.8, "14");
    // A run a column back on the baseline is a word of its own whatever
    // the direction: the step back is far more than a word space.
    assert!(has_horizontal_gap(&piece, &make_span(246.5, 7.1, "\u{2206}")));
    let next = make_span(246.5, 260.0, "\u{2206}");
    assert!(!has_horizontal_gap(&piece, &next), "digits carry no direction");
    let whole = make_span(450.7, 56.9, "Theorem 14");
    assert!(has_horizontal_gap(&whole, &next));
    let mut cut = crate::pipeline::OrderedTextSpan::new(piece, 0);
    let after = crate::pipeline::OrderedTextSpan::new(next, 1);
    assert!(!ordered_spans_have_gap(None, &cut, &after));
    cut.run_reads_ltr = reads_ltr("Theorem 14");
    assert!(ordered_spans_have_gap(None, &cut, &after));
    assert!(!reads_ltr("14") && !reads_ltr("\u{05D0}\u{05D1} 14"));
}

/// A field's value beside the text it abuts is a word of its own; two
/// runs of the page's text with no gap are one.
#[test]
fn test_a_field_value_abutting_text_is_apart() {
    let label = make_span(0.0, 30.0, "Agree");
    let mut mark = make_span(30.0, 10.0, "[x]");
    assert!(!has_horizontal_gap(&label, &mark));
    mark.sequence = crate::document::WIDGET_SPAN_SEQUENCE_BASE + 3;
    assert!(has_horizontal_gap(&label, &mark));
    assert!(has_horizontal_gap(&mark, &label));
    // Two fields side by side keep the plain gap test.
    let mut other = make_span(40.0, 10.0, "[ ]");
    other.sequence = crate::document::WIDGET_SPAN_SEQUENCE_BASE + 4;
    assert!(!has_horizontal_gap(&mark, &other));
}

/// Korean separates words with spaces, so a word-sized gap between two
/// Hangul runs is a space; between two Chinese runs it is not.
#[test]
fn test_a_gap_between_korean_words_is_a_space() {
    let prev = make_span(0.0, 30.0, "한국어");
    let curr = make_span(33.0, 20.0, "문장");
    assert!(has_horizontal_gap(&prev, &curr));
    let prev = make_span(0.0, 20.0, "中文");
    let curr = make_span(23.0, 20.0, "文本");
    assert!(!has_horizontal_gap(&prev, &curr));
}

/// Ordered-list markers numbered in other scripts: Arabic-Indic and
/// Persian digits (`١.`, `۲.`), Devanagari and full-width digits, and a
/// Hebrew letter (`א.`, `ב)`) as a Latin letter is (`a.`). Only ASCII
/// was read, so those lists were paragraphs.
#[test]
fn test_an_ordered_marker_numbered_in_another_script_is_read() {
    assert_eq!(
        is_ordered_list_marker("\u{0661}. \u{0627}\u{0644}\u{0628}\u{0646}\u{062F}"),
        Some(1)
    );
    assert_eq!(is_ordered_list_marker("\u{06F2}) \u{0645}\u{0648}\u{0631}\u{062F}"), Some(2));
    assert_eq!(is_ordered_list_marker("\u{0967}\u{0966}. \u{0915}"), Some(10));
    assert_eq!(is_ordered_list_marker("\u{FF13}. item"), Some(3));
    assert_eq!(is_ordered_list_marker("\u{05D0}. \u{05E1}\u{05E2}\u{05D9}\u{05E3}"), Some(1));
    assert_eq!(is_ordered_list_marker("\u{05D1}) \u{05E1}\u{05E2}\u{05D9}\u{05E3}"), Some(1));
    // Not markers: a digit run with no marker punctuation, a Hebrew word.
    assert_eq!(
        is_ordered_list_marker("\u{0661}\u{0669}\u{0668}\u{0664} \u{0633}\u{0646}\u{0629}"),
        None
    );
    assert_eq!(is_ordered_list_marker("\u{05E9}\u{05DC}\u{05D5}\u{05DD}. \u{05D0}"), None);
}

/// Which line-final hyphens a wrap continues without a space: one
/// attached to what precedes it, and not a rule or a dash set apart.
#[test]
fn test_a_hyphen_continues_a_wrap_only_when_attached() {
    for joins in [
        "three sub-",
        "COVID-",
        "2020-",
        "(3, 12)-",
        "[1]-",
        "[-0.32,-",
        "*S*-",
    ] {
        assert!(ends_with_word_hyphen(joins), "{joins:?}");
    }
    for apart in ["-------", "-", "1.85 -", "CUP G43C22004580005 -"] {
        assert!(!ends_with_word_hyphen(apart), "{apart:?}");
    }
    // Already followed by a space: nothing is added.
    assert!(ends_with_word_hyphen("Hughes6 - "));
}

/// A list's marker in any script and form opens an item, with its
/// number where it has one; a word, a figure in running text or a
/// lone ideograph does not.
#[test]
fn test_ordered_markers_of_every_script_open_an_item() {
    for (t, n) in [
        ("б) тропа", 1),
        ("β. μονοπάτι", 1),
        ("א. שביל", 1),
        ("٢. الطريق", 2),
        ("๒. ทาง", 2),
        ("२) रास्ता", 2),
        ("２．绿田", 2),
        ("二、绿田", 2),
        ("十二、绿田", 12),
        ("（二）窓", 2),
        ("(б) тропа", 1),
        ("② 绿田", 2),
        ("⑵绿田", 2),
    ] {
        assert_eq!(is_ordered_list_marker(t), Some(n), "{t}");
    }
    for t in [
        "二十年来",
        "河、水",
        "сад и река",
        "٢٠٢٣ الطريق",
        "①",
        "（二",
        "б)тропа",
    ] {
        assert_eq!(is_ordered_list_marker(t), None, "{t}");
    }
}

/// A numeric marker's length takes the marker and its space; a letter
/// or roman marker has none, so an `<ol>` never redraws it.
#[test]
fn test_a_numeric_marker_is_measured_and_a_letter_one_is_not() {
    for (t, rest) in [
        ("1. Item", "Item"),
        ("12) Item", "Item"),
        ("二、绿田", "绿田"),
        ("（二）窓", "窓"),
        ("๒. ทาง", "ทาง"),
        ("② 绿田", "绿田"),
        ("  ٢. الطريق", "الطريق"),
    ] {
        let len = numeric_marker_len(t).unwrap_or_else(|| panic!("{t}"));
        assert_eq!(&t[len..], rest, "{t}");
    }
    for t in ["a) item", "б) тропа", "iv. item", "plain text"] {
        assert_eq!(numeric_marker_len(t), None, "{t}");
    }
}

/// A wrap between two letters of a script without word spaces, or
/// between one and its full-width punctuation, joins with nothing; any
/// other wrap joins with a space.
#[test]
fn test_a_line_join_takes_a_space_only_where_the_script_spaces_words() {
    for (a, b) in [
        ('外', 'に'),
        ('张', '绿'),
        ('。', '绿'),
        ('ก', 'ข'),
        ('ン', '、'),
    ] {
        assert!(!line_join_needs_space(a, b), "{a}{b}");
    }
    for (a, b) in [
        ('d', 'w'),
        ('а', 'б'),
        ('त', 'छ'),
        ('ה', 'ו'),
        ('F', '文'),
        ('文', 'P'),
        ('.', 'T'),
    ] {
        assert!(line_join_needs_space(a, b), "{a}{b}");
    }
}

/// A Thai or Devanagari word a producer splits into two runs (a font
/// switch for a vowel sign or tone mark) keeps no space at the seam, as
/// in `extract_text`: these scripts carry word breaks as explicit space
/// glyphs, so a gap between two runs of the same one is inside a word. A
/// run of another script beside it still gets its space.
#[test]
fn test_a_gap_inside_a_complex_script_word_is_not_a_space() {
    let prev = make_span(0.0, 30.0, "\u{0E20}\u{0E32}\u{0E29}\u{0E32}");
    let curr = make_span(33.0, 20.0, "\u{0E44}\u{0E17}\u{0E22}");
    assert!(!has_horizontal_gap(&prev, &curr), "Thai");
    let prev = make_span(0.0, 30.0, "\u{0939}\u{093F}\u{0928}\u{094D}");
    let curr = make_span(33.0, 20.0, "\u{0926}\u{0940}");
    assert!(!has_horizontal_gap(&prev, &curr), "Devanagari");
    let prev = make_span(0.0, 30.0, "\u{0E44}\u{0E17}\u{0E22}");
    let curr = make_span(33.0, 20.0, "Thai");
    assert!(has_horizontal_gap(&prev, &curr), "Thai beside Latin");
}

// ========================================================================
// sentence-fragment rejection for heading promotion
// ========================================================================

/// The guard is English-shaped and must only ever reject, so a heading in a
/// language it knows nothing about has to pass untouched — including
/// scripts with no case, where `is_lowercase()` is false for every
/// character.
#[test]
fn test_heading_in_another_script_is_untouched() {
    for heading in [
        "\u{7b2c}\u{4e00}\u{7ae0}",
        "\u{627}\u{644}\u{645}\u{642}\u{62f}\u{645}\u{629}",
        "\u{41f}\u{440}\u{435}\u{434}\u{438}\u{441}\u{43b}\u{43e}\u{432}\u{438}\u{435}",
        "\u{7d50}\u{8ad6}\u{3068}\u{8003}\u{5bdf}",
    ] {
        assert!(
            !reads_as_a_sentence_fragment(heading),
            "{heading:?} must not be rejected by an English-shaped rule"
        );
    }
}

// ========================================================================
// has_horizontal_gap right-to-left scoping
// ========================================================================

/// Build a span at an explicit x/width/size, for the RTL geometry below.
fn rtl_span(x: f32, w: f32, fs: f32, text: &str) -> crate::layout::TextSpan {
    crate::layout::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, 0.0, w, fs),
        font_size: fs,
        ..Default::default()
    }
}

#[test]
fn arabic_glyphs_stepping_leftward_are_not_separated() {
    // The shape that exposed this: two glyphs of one Arabic word, the
    // second starting well left of the first and carrying a zero
    // advance. A right-to-left continuation steps leftward by definition,
    // so the backward-step discontinuity rule must not claim it.
    let prev = rtl_span(500.0, 0.0, 22.0, "\u{629}");
    let curr = rtl_span(390.0, 0.0, 22.0, "\u{632}");
    assert!(
        !has_horizontal_gap(&prev, &curr),
        "an RTL continuation is not a reading discontinuity"
    );
}

#[test]
fn hebrew_glyphs_stepping_leftward_are_not_separated() {
    let prev = rtl_span(300.0, 0.0, 12.0, "\u{5e9}");
    let curr = rtl_span(288.0, 0.0, 12.0, "\u{5dc}");
    assert!(!has_horizontal_gap(&prev, &curr), "Hebrew advances right-to-left too");
}

#[test]
fn test_latin_backward_step_is_still_a_discontinuity() {
    // The rule the RTL guard narrows must still fire for left-to-right
    // text, where a run beginning left of the previous run's start is a
    // new line or column — this is what stops `It is the` becoming
    // `theisIt`.
    let prev = rtl_span(300.0, 20.0, 12.0, "the");
    let curr = rtl_span(100.0, 12.0, 12.0, "It");
    assert!(
        has_horizontal_gap(&prev, &curr),
        "a Latin run starting 200pt back is a discontinuity"
    );
}

#[test]
fn adjacent_latin_kerning_is_still_not_a_gap() {
    let prev = rtl_span(100.0, 18.0, 12.0, "Effi");
    let curr = rtl_span(118.1, 26.0, 12.0, "ciency");
    assert!(!has_horizontal_gap(&prev, &curr), "a sub-em gap is inter-glyph kerning");
}

/// The four span pairs of a Persian form's issue date, at the geometry the
/// file actually draws. The digits are laid down left-to-right —
/// `1403` `/` `09` `/` `19` at ascending x — and the bidi pass reverses
/// them into reading order, so each consecutive pair in the flow steps
/// leftward. Nothing here carries an Arabic character, so a guard keyed on
/// right-to-left characters cannot see that this is a right-to-left run.
///
/// The last pair is the tell: `/`→`1403` ends at 160.32 against a previous
/// start of 160.22, missing the backward-step test by a tenth of a point
/// where the other three met it. That is why the damage was asymmetric —
/// `19 / 09 /1403`, a space before every separator but not after the last.
#[test]
fn test_date_in_a_right_to_left_run_is_not_split_at_its_separators() {
    let date = [
        (176.54, 11.28, "19"),
        (174.02, 2.48, "/"),
        (162.74, 11.28, "09"),
        (160.22, 2.48, "/"),
        (137.90, 22.42, "1403"),
    ];
    for pair in date.windows(2) {
        let (px, pw, pt) = pair[0];
        let (cx, cw, ct) = pair[1];
        let prev = rtl_span(px, pw, 12.0, pt);
        let curr = rtl_span(cx, cw, 12.0, ct);
        assert!(
            !has_horizontal_gap(&prev, &curr),
            "a date must not gain a break between {pt:?} and {ct:?}"
        );
    }
}

/// A percentage from the same page. `%` is a bidi terminator and the digits
/// are European numbers; neither establishes a direction, so neither can
/// justify reading a leftward step as a discontinuity.
#[test]
fn test_percentage_in_a_right_to_left_run_keeps_its_sign() {
    let prev = rtl_span(202.49, 5.63, 12.0, "5");
    let curr = rtl_span(197.21, 5.24, 12.0, "%");
    assert!(
        !has_horizontal_gap(&prev, &curr),
        "a percent sign must not be separated from its number"
    );
}

/// Two figures of a chart a column apart on one baseline, drawn right
/// to left: neither carries a letter, and the step back is far more
/// than a word space. They are two words.
#[test]
fn test_figures_a_column_apart_drawn_backward_on_one_baseline_are_apart() {
    let prev = rtl_span(473.82, 15.07, 8.0, "-2.9");
    let curr = rtl_span(351.91, 31.16, 8.0, "$95,450");
    assert!(has_horizontal_gap(&prev, &curr));
}

/// A right-to-left word and the number after it in reading order, drawn
/// leftward, read as before: no gap, whether the number stands closer
/// than a word space or a column away — a right-to-left run keeps the
/// plain gap test.
#[test]
fn test_a_right_to_left_word_and_a_number_stepping_back_read_as_before() {
    let prev = rtl_span(180.0, 30.0, 12.0, "\u{0635}\u{0641}\u{062d}\u{0629}");
    assert!(!has_horizontal_gap(&prev, &rtl_span(168.5, 11.0, 12.0, "12")));
    assert!(!has_horizontal_gap(&prev, &rtl_span(60.0, 11.0, 12.0, "12")));
}

/// The counter-case that keeps the narrowing honest. Identical leftward
/// geometry, but with strong left-to-right letters on both sides this is a
/// genuine reading discontinuity and must still separate — it is what stops
/// a re-ordered OCR layer emitting `It is the` as `theisIt`.
#[test]
fn test_latin_backward_step_with_letters_still_separates() {
    let prev = rtl_span(176.54, 11.28, 12.0, "is");
    let curr = rtl_span(160.22, 11.28, 12.0, "the");
    assert!(
        has_horizontal_gap(&prev, &curr),
        "a backward step between Latin words is still a discontinuity"
    );
}

#[test]
fn test_has_horizontal_gap_cjk_cjk_suppressed() {
    // CJK char followed by CJK char with a gap > 0.15em → no space.
    let prev = make_span(0.0, 10.0, "数"); // ends with CJK
    let curr = make_span(12.0, 10.0, "学"); // starts with CJK; gap = 2.0 > 1.5
    assert!(!has_horizontal_gap(&prev, &curr), "CJK→CJK should suppress space insertion");
}

/// Ideographs more than a cell apart are two pieces, and so are two
/// runs most of a line apart in height however close across: a table
/// cell centred beside the first line of its neighbour.
#[test]
fn test_ideograph_runs_apart_are_separated() {
    let prev = make_span(0.0, 20.0, "数学");
    assert!(has_horizontal_gap(&prev, &make_span(29.0, 20.0, "文本")), "0.9 em apart");
    let mut lower = make_span(25.7, 20.0, "文本");
    lower.bbox.y = -9.0;
    assert!(has_horizontal_gap(&prev, &lower), "0.57 em apart, baselines 0.9 em apart");
    assert!(!has_horizontal_gap(&prev, &make_span(25.7, 20.0, "文本")), "same baseline");
}

#[test]
fn test_has_horizontal_gap_cjk_fullwidth_suppressed() {
    // CJK char followed by fullwidth operator → no space.
    let prev = make_span(0.0, 10.0, "Q"); // ends with ASCII (not CJK alone)
                                          // override: use a CJK ending character
    let prev_cjk = make_span(0.0, 10.0, "量");
    let curr = make_span(12.0, 10.0, "＜"); // starts with fullwidth '<'; gap = 2.0
    assert!(
        !has_horizontal_gap(&prev_cjk, &curr),
        "CJK→fullwidth-op should suppress space insertion"
    );
    let _ = prev; // silence unused warning
}

#[test]
fn test_has_horizontal_gap_fullwidth_cjk_suppressed() {
    // Fullwidth operator followed by CJK char → no space.
    let prev = make_span(0.0, 10.0, "≤"); // ends with math op
    let curr = make_span(12.0, 10.0, "Q"); // pure ASCII start — not suppressed
                                           // For suppression we need curr to start with CJK
    let curr_cjk = make_span(12.0, 10.0, "量");
    assert!(
        !has_horizontal_gap(&prev, &curr_cjk),
        "fullwidth-op→CJK should suppress space insertion"
    );
    let _ = curr; // silence unused warning
}

#[test]
fn test_has_horizontal_gap_latin_latin_unchanged() {
    // Latin→Latin: gap-based logic unchanged — gap > threshold → true.
    let prev = make_span(0.0, 10.0, "hello");
    let curr = make_span(12.0, 10.0, "world"); // gap = 2.0 > 1.5
    assert!(
        has_horizontal_gap(&prev, &curr),
        "Latin→Latin with gap > threshold should still insert space"
    );
}

#[test]
fn test_has_horizontal_gap_latin_latin_no_gap() {
    // Latin→Latin: gap ≤ threshold → false (no change from CJK fix).
    let prev = make_span(0.0, 10.0, "hello");
    let curr = make_span(11.0, 10.0, "world"); // gap = 1.0 < 1.5
    assert!(
        !has_horizontal_gap(&prev, &curr),
        "Latin→Latin below threshold should not insert space"
    );
}

#[test]
fn test_has_horizontal_gap_two_pure_math_ops_unchanged() {
    // Two pure math operators (neither is CJK): gap-based logic unchanged.
    let prev = make_span(0.0, 10.0, "≤");
    let curr = make_span(12.0, 10.0, "≥"); // gap = 2.0 > 1.5; neither is CJK
    assert!(
        has_horizontal_gap(&prev, &curr),
        "math-op→math-op (no CJK) should still apply gap-based logic"
    );
}

// ========================================================================
// span_in_table cell-aware regression tests
//
// These guarantee that:
//   * a span inside the outer table bbox is still "in table" when no cell
//     bbox exists (e.g. MCID-based tagged-PDF tables, or unit-test
//     fixtures) — preserves the legacy contract
//   * a span inside the outer bbox but outside every cell bbox is NOT
//     "in table" — sparse score columns whose cells never got detected
//     fall through to paragraph flow instead of being silently dropped
// ========================================================================

fn make_table_no_cells(x: f32, y: f32, width: f32, height: f32) -> Table {
    let mut t = Table::new();
    t.bbox = Some(crate::geometry::Rect::new(x, y, width, height));
    t
}

fn make_table_with_cell(
    table_bbox: (f32, f32, f32, f32),
    cell_bbox: (f32, f32, f32, f32),
) -> Table {
    use crate::structure::table_extractor::{TableCell, TableRow};
    let mut t = Table::new();
    t.bbox = Some(crate::geometry::Rect::new(
        table_bbox.0,
        table_bbox.1,
        table_bbox.2,
        table_bbox.3,
    ));
    let mut row = TableRow::new(false);
    let mut cell = TableCell::new(String::new(), false);
    cell.bbox =
        Some(crate::geometry::Rect::new(cell_bbox.0, cell_bbox.1, cell_bbox.2, cell_bbox.3));
    row.cells.push(cell);
    t.rows.push(row);
    t.col_count = 1;
    t
}

#[test]
fn test_a_leading_dash_marker_is_measured_with_its_space() {
    assert_eq!(leading_dash_marker_len("- Item"), Some(2));
    assert_eq!(leading_dash_marker_len("\u{2013}  Item"), Some(5));
    assert_eq!(leading_dash_marker_len("-Item"), None, "a dash glued to a word is the word's");
    assert_eq!(leading_dash_marker_len("- "), None, "no text after it");
    assert_eq!(leading_dash_marker_len("7.2-3 Text"), None);
}

#[test]
fn test_list_ordinals_follow_the_declared_numbering() {
    use crate::structure::ListNumbering;
    assert_eq!(list_ordinal(ListNumbering::Decimal, 12), "12");
    assert_eq!(list_ordinal(ListNumbering::UpperRoman, 14), "XIV");
    assert_eq!(list_ordinal(ListNumbering::LowerRoman, 4), "iv");
    assert_eq!(list_ordinal(ListNumbering::UpperAlpha, 28), "AB");
    assert_eq!(list_ordinal(ListNumbering::LowerAlpha, 1), "a");
}

fn make_ordered_span(x: f32, y: f32) -> crate::pipeline::OrderedTextSpan {
    let span = crate::layout::TextSpan {
        text: "test".to_string(),
        bbox: crate::geometry::Rect::new(x, y, 5.0, 10.0),
        font_size: 10.0,
        ..Default::default()
    };
    crate::pipeline::OrderedTextSpan::new(span, 0)
}

/// A page whose runs sit at absurd or non-finite positions has no rhythm,
/// and reading it neither panics nor overflows.
#[test]
fn test_page_rhythm_of_absurd_positions_is_empty_and_does_not_panic() {
    for x in [f32::MAX, f32::INFINITY, f32::NAN, -f32::MAX, 1.0e30] {
        let spans: Vec<crate::pipeline::OrderedTextSpan> = (0..8)
            .map(|k| make_ordered_span(if k % 2 == 0 { x } else { 72.0 }, 700.0 - 14.0 * k as f32))
            .collect();
        let rhythm = PageRhythm::of(&spans);
        let a = spans[0].span.clone();
        let b = spans[1].span.clone();
        assert!(!rhythm.indent_opens(&a, &b) || rhythm.pitch.is_some());
        let _ = rhythm.short_title_before_number(&a, &b);
        let _ = rhythm.gap_limit(&spans[0].span, 10.0, 1.5);
    }
}

fn line_of_runs(y: f32, pieces: &[(f32, f32)]) -> Vec<crate::pipeline::OrderedTextSpan> {
    pieces
        .iter()
        .map(|&(x0, x1)| {
            let span = crate::layout::TextSpan {
                text: "word".to_string(),
                bbox: crate::geometry::Rect::new(x0, y, x1 - x0, 10.0),
                font_size: 10.0,
                ..Default::default()
            };
            crate::pipeline::OrderedTextSpan::new(span, 0)
        })
        .collect()
}

/// Rows of separate short runs set a plot or a table apart say nothing
/// of a paragraph's leading: the pitch is read from lines of running
/// text only, so rows 20 pt apart above three prose lines leave no pitch,
/// and the paragraph limit stays the font size's own.
#[test]
fn test_page_rhythm_pitch_ignores_rows_of_separate_runs() {
    let mut spans = Vec::new();
    for k in 0..7 {
        // Two tick labels a plot apart, 20 pt down each row.
        spans.extend(line_of_runs(700.0 - 20.0 * k as f32, &[(60.0, 66.0), (320.0, 334.0)]));
    }
    for k in 0..3 {
        // Running text: runs one word space apart, 12 pt leading.
        spans.extend(line_of_runs(500.0 - 12.0 * k as f32, &[(60.0, 200.0), (203.0, 330.0)]));
    }
    let rhythm = PageRhythm::of(&spans);
    assert_eq!(rhythm.pitch, None, "the tick rows set no pitch");
    assert_eq!(rhythm.gap_limit(&spans[0].span, 10.0, 1.5), 15.0);

    // The same rows set as running text are a paragraph's lines, and
    // their 20 pt is the page's pitch.
    let mut spans = Vec::new();
    for k in 0..7 {
        spans.extend(line_of_runs(700.0 - 20.0 * k as f32, &[(60.0, 200.0), (203.0, 334.0)]));
    }
    let rhythm = PageRhythm::of(&spans);
    assert_eq!(rhythm.pitch, Some(20.0));
}

/// A body set double from x 100, one row of it broken by wide gaps, over
/// footnotes that start at x 72: the footnotes are on no column of the body,
/// and a mark set in after a short line that ends a sentence opens the next.
#[test]
fn test_a_footnote_past_the_bodys_edge_has_the_pages_rhythm() {
    let mut spans = Vec::new();
    for k in 0..20 {
        spans.extend(line_of_runs(700.0 - 18.0 * k as f32, &[(100.0, 520.0)]));
    }
    // Rows with gaps: they name the body a column beside two slivers.
    spans.extend(line_of_runs(340.0, &[(100.0, 300.0), (325.0, 520.0)]));
    spans.extend(line_of_runs(322.0, &[(100.0, 360.0), (385.0, 520.0)]));
    spans.extend(line_of_runs(304.0, &[(20.0, 30.0), (545.0, 555.0)]));
    let mut note = line_of_runs(130.0, &[(72.0, 187.0), (187.0, 190.0)]);
    note[1].span.text = ".".to_string();
    spans.extend(note.clone());
    let next = line_of_runs(118.0, &[(86.0, 540.0)]);
    spans.extend(next.clone());
    let rhythm = PageRhythm::of(&spans);
    assert_eq!(rhythm.beside.len(), 1, "the body reads as a column");
    assert!(rhythm.indent_opens(&next[0].span, &note[1].span));
}

/// The wrap of a numbered item stands under the item's text: it opens no
/// paragraph, though the line before stops a little short after an
/// abbreviation: its first word had no room there. A line set in under text
/// that stands at the margin does, and so does one whose first word had room.
#[test]
fn test_the_wrap_of_a_hanging_item_opens_no_paragraph() {
    for (marker, word, opens) in [
        (true, "Incorporated", false),
        (false, "Incorporated", true),
        (true, "It is so and will be so as long as it may be", true),
    ] {
        let mut spans = Vec::new();
        for k in 0..12 {
            let y = 700.0 - 13.0 * k as f32;
            let end = if k % 4 == 0 { 480.0 } else { 520.0 };
            let first = if marker {
                [(95.0, 105.0), (117.0, end)]
            } else {
                [(95.0, 115.0), (117.0, end)]
            };
            if k % 4 == 0 {
                spans.extend(line_of_runs(y, &first));
            } else {
                spans.extend(line_of_runs(y, &[(117.0, end)]));
            }
        }
        spans[1].span.text = "of Example, Inc.".to_string();
        spans[2].span.text = word.to_string();
        let rhythm = PageRhythm::of(&spans);
        let found = rhythm.indent_opens(&spans[2].span, &spans[1].span);
        assert_eq!(found, opens, "{marker} {word}");
    }
}

/// Two short columns of labels, a line's height of space between them: no
/// columns of running text, so a label is not joined to the one over it.
#[test]
fn test_labels_in_two_columns_are_no_columns_of_running_text() {
    let mut spans = Vec::new();
    for (k, width) in [146.0, 140.0, 142.0, 148.0, 144.0, 147.0]
        .iter()
        .enumerate()
    {
        let y = 700.0 - 25.0 * k as f32;
        let mut row = vec![(20.0, 20.0 + width)];
        if k >= 3 {
            row.push((210.0, 210.0 + width));
        }
        spans.extend(line_of_runs(y, &row));
    }
    let rhythm = PageRhythm::of(&spans);
    assert_eq!(rhythm.beside.len(), 0);
    let (first, second) = (&spans[0].span, &spans[1].span);
    assert!(
        25.0 > rhythm.gap_limit(first, 9.0, 1.5) || rhythm.indent_opens(second, first),
        "each label is a line of its own"
    );
}

/// Two columns, the left one set double and the right one close: each keeps
/// its own leading, so an indented line in the right one opens a paragraph.
#[test]
fn test_a_close_set_column_beside_a_double_set_one_keeps_its_rhythm() {
    // The left column runs on alone below the right one: those lines give the
    // page a pitch, the double-set one.
    let mut spans = Vec::new();
    for k in 0..24 {
        spans.extend(line_of_runs(700.0 - 24.0 * k as f32, &[(60.0, 280.0)]));
    }
    let mut right = Vec::new();
    for k in 0..24 {
        let left = if k == 10 { 332.0 } else { 320.0 };
        right.extend(line_of_runs(700.0 - 12.0 * k as f32, &[(left, 540.0)]));
    }
    right[9].span.text = "word.".to_string();
    spans.extend(right.clone());
    let rhythm = PageRhythm::of(&spans);
    assert_eq!(rhythm.pitch, Some(24.0));
    assert_eq!(rhythm.gap_limit(&right[9].span, 10.0, 1.5), 15.0);
    assert!(rhythm.indent_opens(&right[10].span, &right[9].span));
    assert!(!rhythm.indent_opens(&right[12].span, &right[11].span));
}

/// Two columns on one set of baselines, the gutter under two sizes wide: a row
/// of the two is not one line over both, and an indent in the right column
/// opens a paragraph.
#[test]
fn test_a_row_over_a_narrow_gutter_is_the_lines_of_two_columns() {
    // Where the short lines of the left column are says how much of it the
    // rows with a wide gap show.
    for short in [3, 4] {
        let mut spans = Vec::new();
        let mut right = Vec::new();
        for k in 0..30 {
            let y = 700.0 - 16.0 * k as f32;
            let end = if k % 7 == short { 200.0 } else { 302.0 };
            spans.extend(line_of_runs(y, &[(60.0, end)]));
            let (x0, x1) = match k {
                9 => (320.0, 450.0),
                10 => (332.0, 540.0),
                _ => (320.0, 540.0),
            };
            right.extend(line_of_runs(y, &[(x0, x1)]));
        }
        right[9].span.text = "word.".to_string();
        spans.extend(right.clone());
        let rhythm = PageRhythm::of(&spans);
        assert!(rhythm.indent_opens(&right[10].span, &right[9].span), "{short}");
        assert!(!rhythm.indent_opens(&right[12].span, &right[11].span), "{short}");
    }
}

fn in_container(
    x: f32,
    y: f32,
    order: usize,
    container: Option<(StructContainer, u32)>,
) -> crate::pipeline::OrderedTextSpan {
    let mut s = make_ordered_span(x, y);
    s.reading_order = order;
    s.container = container;
    s
}

#[test]
fn test_split_container_segments_keeps_a_leader_between_two_spans_of_a_line_in_the_container() {
    let toc = Some((StructContainer::Toc, 5));
    let leader = |x: f32, y: f32, order: usize| {
        let mut s = in_container(x, y, order, None);
        s.span.text = "........".to_string();
        s.span.bbox.width = 100.0;
        s
    };
    // Two entries: a tagged title and page number each, the untagged
    // leader between them read after all the tagged spans.
    let spans = vec![
        in_container(72.0, 700.0, 0, toc),
        in_container(540.0, 700.0, 1, toc),
        in_container(72.0, 686.0, 2, toc),
        in_container(540.0, 686.0, 3, toc),
        leader(150.0, 700.0, 4),
        leader(150.0, 686.0, 5),
    ];
    let segments = split_container_segments(&spans, &[]).unwrap();
    assert_eq!(segments.len(), 1, "one contents run, not a run per interruption");
    let xs: Vec<(f32, f32)> = segments[0]
        .spans
        .iter()
        .map(|s| (s.span.bbox.x, s.span.bbox.y))
        .collect();
    assert_eq!(
        xs,
        vec![
            (72.0, 700.0),
            (150.0, 700.0),
            (540.0, 700.0),
            (72.0, 686.0),
            (150.0, 686.0),
            (540.0, 686.0)
        ],
        "each leader stands between its title and its page number"
    );
}

#[test]
fn test_split_container_segments_keeps_the_pages_reading_orders() {
    let toc = Some((StructContainer::Toc, 5));
    let mut leader = in_container(150.0, 700.0, 9, None);
    leader.span.text = "........".to_string();
    leader.span.bbox.width = 100.0;
    let spans = vec![
        in_container(72.0, 700.0, 3, toc),
        in_container(540.0, 700.0, 4, toc),
        leader,
    ];
    let segments = split_container_segments(&spans, &[]).unwrap();
    let orders: Vec<(f32, usize)> = segments[0]
        .spans
        .iter()
        .map(|s| (s.span.bbox.x, s.reading_order))
        .collect();
    // Images are anchored to the page's reading orders, so a span keeps its
    // own; the joined leader takes the order of the title it follows.
    assert_eq!(orders, vec![(72.0, 3), (150.0, 3), (540.0, 4)]);
}

#[test]
fn test_split_container_segments_keeps_two_leaders_of_one_entry_left_to_right() {
    let toc = Some((StructContainer::Toc, 5));
    let leader = |x: f32, order: usize| {
        let mut s = in_container(x, 700.0, order, None);
        s.span.text = "....".to_string();
        s.span.bbox.width = 50.0;
        s
    };
    let spans = vec![
        in_container(72.0, 700.0, 0, toc),
        in_container(540.0, 700.0, 1, toc),
        leader(150.0, 2),
        leader(300.0, 3),
    ];
    let segments = split_container_segments(&spans, &[]).unwrap();
    let xs: Vec<f32> = segments[0].spans.iter().map(|s| s.span.bbox.x).collect();
    assert_eq!(xs, vec![72.0, 150.0, 300.0, 540.0]);
}

#[test]
fn test_split_container_segments_does_not_take_untagged_text_beside_the_container() {
    let toc = Some((StructContainer::Toc, 5));
    let mut text = in_container(700.0, 700.0, 2, None);
    text.span.text = "........".to_string();
    let spans = vec![
        in_container(72.0, 700.0, 0, toc),
        in_container(540.0, 700.0, 1, toc),
        text, // to the right of every span of the container: not between
    ];
    let segments = split_container_segments(&spans, &[]).unwrap();
    assert_eq!(segments.len(), 2);
}

#[test]
fn split_container_segments_is_none_without_a_container() {
    let spans = vec![
        in_container(0.0, 0.0, 0, None),
        in_container(0.0, 20.0, 1, None),
    ];
    assert!(split_container_segments(&spans, &[]).is_none());
}

#[test]
fn split_container_segments_cuts_at_container_boundaries() {
    let quote = Some((StructContainer::BlockQuote, 7));
    let spans = vec![
        in_container(0.0, 0.0, 0, None),
        in_container(0.0, 20.0, 1, quote),
        in_container(0.0, 40.0, 2, quote),
        in_container(0.0, 60.0, 3, None),
    ];
    let segments = split_container_segments(&spans, &[]).unwrap();
    let shape: Vec<(Option<StructContainer>, usize)> = segments
        .iter()
        .map(|s| (s.container, s.spans.len()))
        .collect();
    assert_eq!(shape, vec![(None, 1), (Some(StructContainer::BlockQuote), 2), (None, 1)]);
    assert!(segments
        .iter()
        .all(|s| s.spans.iter().all(|x| x.container.is_none())));
}

#[test]
fn split_container_segments_gives_a_table_to_the_run_of_its_first_span() {
    let caption = Some((StructContainer::Caption, 3));
    let spans = vec![
        in_container(500.0, 500.0, 0, caption),
        in_container(50.0, 70.0, 1, None),
    ];
    let table = make_table_with_cell((10.0, 50.0, 200.0, 100.0), (40.0, 60.0, 100.0, 20.0));
    let segments = split_container_segments(&spans, &[table]).unwrap();
    assert_eq!(segments.len(), 2);
    assert!(segments[0].tables.is_empty());
    assert_eq!(segments[1].tables.len(), 1);
    assert_eq!(segments[1].spans.len(), 1, "the span stays with the table that claims it");
}

#[test]
fn split_container_segments_keeps_a_table_no_span_claims() {
    let caption = Some((StructContainer::Caption, 3));
    let spans = vec![
        in_container(0.0, 0.0, 0, None),
        in_container(0.0, 20.0, 1, caption),
    ];
    let table = make_table_with_cell((300.0, 300.0, 50.0, 50.0), (300.0, 300.0, 50.0, 50.0));
    let segments = split_container_segments(&spans, &[table]).unwrap();
    let kept: usize = segments.iter().map(|s| s.tables.len()).sum();
    assert_eq!(kept, 1, "a table that no span claims is still rendered");
    assert_eq!(segments.last().unwrap().tables.len(), 1);
}

/// A row of values set as one run, the values spaced a column apart by
/// word spacing, is claimed by the cells holding its values: coverage is
/// counted over its glyphs, not over the gaps between them.
/// A run whose marked-content identifier no cell carries is still the
/// table's where it lies inside the run a cell renders (a script the
/// cell's run took in); one beside every cell run is not.
#[test]
fn test_a_marked_piece_inside_a_cell_run_is_the_tables() {
    use crate::structure::table_extractor::{TableCell, TableRow};
    let run = |text: &str, x: f32, w: f32, mcid: u32| crate::layout::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, 670.0, w, 8.0),
        font_size: 8.0,
        mcid: Some(mcid),
        ..Default::default()
    };
    let mut table = Table::new();
    table.bbox = Some(crate::geometry::Rect::new(300.0, 650.0, 240.0, 40.0));
    let mut row = TableRow::new(false);
    let mut cell = TableCell::new("Link (I2C)".to_string(), false);
    cell.spans = vec![run("Link (I2C)", 310.0, 60.0, 7)];
    cell.mcids = vec![7];
    row.cells.push(cell);
    table.rows.push(row);
    let piece = crate::pipeline::OrderedTextSpan::new(run("2", 350.0, 3.0, 8), 0);
    assert_eq!(span_in_table(&piece, std::slice::from_ref(&table)), Some(0));
    let beside = crate::pipeline::OrderedTextSpan::new(run("note", 450.0, 20.0, 9), 1);
    assert_eq!(span_in_table(&beside, std::slice::from_ref(&table)), None);
}

/// A caption centred over a table, read after it, comes before it; a
/// centred page number under it stays where it is.
#[test]
fn test_a_caption_over_a_table_is_moved_before_it() {
    use crate::structure::table_extractor::{TableCell, TableRow};
    let at = |text: &str, x: f32, y: f32, w: f32, order: usize| {
        crate::pipeline::OrderedTextSpan::new(
            crate::layout::TextSpan {
                text: text.to_string(),
                bbox: crate::geometry::Rect::new(x, y, w, 10.0),
                font_size: 10.0,
                ..Default::default()
            },
            order,
        )
    };
    let mut table = Table::new();
    table.bbox = Some(crate::geometry::Rect::new(100.0, 600.0, 400.0, 100.0));
    let mut row = TableRow::new(false);
    let mut cell = TableCell::new("cell".to_string(), false);
    cell.spans = vec![at("cell", 110.0, 680.0, 20.0, 0).span];
    row.cells.push(cell);
    table.rows.push(row);
    let spans = [
        at("cell", 110.0, 680.0, 20.0, 0),
        at("12", 295.0, 585.0, 10.0, 1),
        at("Caption over it", 265.0, 708.0, 70.0, 2),
    ];
    let mut sorted: Vec<&crate::pipeline::OrderedTextSpan> = spans.iter().collect();
    place_captions_beside_their_tables(&mut sorted, std::slice::from_ref(&table));
    let order: Vec<&str> = sorted.iter().map(|s| s.span.text.as_str()).collect();
    assert_eq!(order, ["Caption over it", "cell", "12"]);
}

/// A line centred under a table, read after the next one's runs, is
/// moved to stand right after the table's first run; a line set across
/// the measure under it is not a caption and keeps its place.
#[test]
fn test_a_caption_under_a_table_is_moved_beside_it() {
    use crate::structure::table_extractor::{TableCell, TableRow};
    let at = |text: &str, x: f32, y: f32, w: f32, order: usize| {
        crate::pipeline::OrderedTextSpan::new(
            crate::layout::TextSpan {
                text: text.to_string(),
                bbox: crate::geometry::Rect::new(x, y, w, 10.0),
                font_size: 10.0,
                ..Default::default()
            },
            order,
        )
    };
    let mut table = Table::new();
    table.bbox = Some(crate::geometry::Rect::new(100.0, 600.0, 400.0, 100.0));
    let mut row = TableRow::new(false);
    let mut cell = TableCell::new("cell".to_string(), false);
    cell.spans = vec![at("cell", 110.0, 680.0, 20.0, 0).span];
    row.cells.push(cell);
    table.rows.push(row);
    let cell_run = at("cell", 110.0, 680.0, 20.0, 0);
    let below = at("A paragraph across the measure under the table", 100.0, 560.0, 400.0, 1);
    let caption = at("Caption of it", 270.0, 585.0, 60.0, 2);
    let spans = [cell_run, below, caption];
    let mut sorted: Vec<&crate::pipeline::OrderedTextSpan> = spans.iter().collect();
    place_captions_beside_their_tables(&mut sorted, std::slice::from_ref(&table));
    let order: Vec<&str> = sorted.iter().map(|s| s.span.text.as_str()).collect();
    assert_eq!(
        order,
        [
            "cell",
            "Caption of it",
            "A paragraph across the measure under the table"
        ]
    );
}

#[test]
fn span_in_table_claims_a_word_spaced_row_of_values() {
    use crate::structure::table_extractor::{TableCell, TableRow};
    let at = |text: &str, x: f32, w: f32| crate::layout::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, 670.0, w, 8.0),
        font_size: 8.0,
        ..Default::default()
    };
    let mut table = Table::new();
    table.bbox = Some(crate::geometry::Rect::new(300.0, 650.0, 240.0, 40.0));
    let mut row = TableRow::new(false);
    for (text, x, w) in [("-", 320.0, 2.7), ("1", 388.7, 4.4), ("1", 459.1, 4.4)] {
        let mut cell = TableCell::new(text.to_string(), false);
        cell.spans = vec![at(text, x, w)];
        row.cells.push(cell);
    }
    table.rows.push(row);
    let mut run = at("- 1 1 ", 320.0, 216.0);
    // `-`, a space widened to the column pitch, `1`, the same, `1`, and
    // a trailing space as wide.
    run.char_widths = vec![2.7, 66.0, 4.4, 66.0, 4.4, 72.5];
    let ordered = crate::pipeline::OrderedTextSpan::new(run, 0);
    assert_eq!(span_in_table(&ordered, &[table]), Some(0));
}

/// Span inside outer bbox of a Table that has no cells at all — legacy
/// passthrough must still return Some.  Covers unit-test fixtures and
/// MCID-based tagged-PDF Tables built without per-cell layout.
#[test]
fn span_in_table_no_cells_legacy_passthrough() {
    let table = make_table_no_cells(10.0, 50.0, 200.0, 100.0);
    let span = make_ordered_span(50.0, 70.0); // inside outer bbox
    assert_eq!(
        span_in_table(&span, &[table]),
        Some(0),
        "no-cell Table preserves legacy outer-bbox contract"
    );
}

/// Span inside the outer bbox AND owned by a cell → Some.
#[test]
fn span_in_table_owned_by_cell() {
    let table = make_table_with_cell(
        (10.0, 50.0, 200.0, 100.0), // outer
        (40.0, 60.0, 100.0, 20.0),  // cell at (40..140, 60..80)
    );
    let span = make_ordered_span(50.0, 70.0); // inside cell
    assert_eq!(span_in_table(&span, &[table]), Some(0));
}

/// Span inside outer bbox but outside every cell — sparse score column
/// case.  Must return None so paragraph flow picks it up.
#[test]
fn span_in_table_outer_bbox_only_returns_none() {
    let table = make_table_with_cell(
        (10.0, 50.0, 200.0, 100.0), // outer: x=10..210, y=50..150
        (10.0, 50.0, 50.0, 100.0),  // cell only covers x=10..60
    );
    // Span at x=150 sits inside outer bbox (10..210) but outside cell
    // (10..60) — represents a column the detector missed.
    let span = make_ordered_span(150.0, 70.0);
    assert_eq!(
        span_in_table(&span, &[table]),
        None,
        "span outside every cell must NOT be marked in_table — \
             paragraph flow needs to pick it up instead of dropping"
    );
}

/// Span outside every table's outer bbox → None.
#[test]
fn span_in_table_outside_all_tables() {
    let table = make_table_with_cell((10.0, 50.0, 200.0, 100.0), (40.0, 60.0, 100.0, 20.0));
    let span = make_ordered_span(500.0, 500.0);
    assert_eq!(span_in_table(&span, &[table]), None);
}

// ========================================================================
// reference-marker boundary
// ========================================================================

/// A span at an explicit x/width/size/font, for the marker geometry below.
fn marker_span(x: f32, w: f32, fs: f32, font: &str, text: &str) -> crate::layout::TextSpan {
    crate::layout::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, 0.0, w, fs),
        font_size: fs,
        font_name: font.to_string(),
        ..Default::default()
    }
}

/// A footnote marker set 1 pt after its word at a 10 pt body size, i.e.
/// 0.10 em — well inside the 0.15 em bar, so `has_horizontal_gap`
/// declines and the two glue as `harbourmaster55`.
#[test]
fn test_footnote_marker_after_a_word_is_a_boundary() {
    let word = marker_span(120.0, 190.0, 10.0, "ABCDEF+Serif10", "harbourmaster");
    let marker = marker_span(311.0, 6.0, 7.0, "GHIJKL+Serif7", "55.");
    assert!(
        !has_horizontal_gap(&word, &marker),
        "precondition: the gap rule must decline this, or the test proves nothing"
    );
    assert!(
        is_reference_marker_boundary(&word, &marker),
        "a numeral set smaller after a prose word is a reference callout"
    );
}

/// The counter-case, and the reason gap size cannot be the discriminator:
/// a maths subscript sits *further* from its base (0.14 em) than the
/// footnote marker does (0.10 em), so any threshold that splits the marker
/// fuses this. The base being a symbol rather than a prose word is what
/// separates them — the same rule `merge_sub_superscript_spans` uses.
#[test]
fn test_maths_subscript_is_not_a_boundary() {
    for (base, sub) in [
        ("W", "2"),
        ("H", "2"),
        ("ADP", "3"),
        ("SO", "4"),
        ("x", "2"),
    ] {
        let b = marker_span(100.0, 8.0, 12.0, "BODY+Font", base);
        let s = marker_span(109.7, 4.0, 7.0, "SUB+Font", sub);
        assert!(
            !is_reference_marker_boundary(&b, &s),
            "{base}+{sub} is a subscript on a symbol host and must stay joined"
        );
    }
}

/// An italic base is a mathematical expression, not prose.
#[test]
fn test_italic_base_is_not_a_prose_word() {
    let mut base = marker_span(100.0, 30.0, 10.0, "BODY+Font", "alpha");
    base.is_italic = true;
    let marker = marker_span(131.0, 5.0, 6.5, "SUB+Font", "2");
    assert!(!is_reference_marker_boundary(&base, &marker));
}

/// The marker must be a numeral. A letter following a word at the advance
/// edge is a glyph-split word, not a callout, and must stay joined.
#[test]
fn test_letter_continuation_is_not_a_marker() {
    let base = marker_span(100.0, 30.0, 10.0, "BODY+Font", "ultrasonographi");
    let cont = marker_span(131.0, 20.0, 10.0, "BODY+Font", "cally");
    assert!(!is_reference_marker_boundary(&base, &cont));
}

/// Same font means one run, whatever the size — no callout.
#[test]
fn test_same_font_resource_is_not_a_boundary() {
    let base = marker_span(100.0, 30.0, 10.0, "SAME+Font", "phosphorylation");
    let marker = marker_span(131.0, 5.0, 6.5, "SAME+Font", "55");
    assert!(!is_reference_marker_boundary(&base, &marker));
}

// ========================================================================
// the body size headings are measured against
// ========================================================================

/// `n` spans at `size`, laid out down the page.
fn sized_spans(spec: &[(f32, usize)]) -> Vec<OrderedTextSpan> {
    let mut out = Vec::new();
    let mut y = 700.0f32;
    for (size, n) in spec {
        for _ in 0..*n {
            let span = crate::layout::TextSpan {
                text: "text".to_string(),
                bbox: crate::geometry::Rect::new(0.0, y, 100.0, *size),
                font_size: *size,
                ..Default::default()
            };
            out.push(OrderedTextSpan::new(span, 0));
            y -= size * 1.4;
        }
    }
    out
}

fn base_of(spec: &[(f32, usize)]) -> f32 {
    let owned = sized_spans(spec);
    let refs: Vec<&OrderedTextSpan> = owned.iter().collect();
    base_heading_font_size(&refs, true)
}

/// **The control.** An ordinary page — body at 10pt, a title at 20pt — must
/// still measure against the body.
///
/// The change below only ever moves a base that is above 12pt, so if this
/// one moved, it moved something it had no business touching.
#[test]
fn test_ordinary_page_measures_against_its_body_text() {
    assert_eq!(base_of(&[(10.0, 40), (20.0, 1)]), 10.0);
    assert_eq!(base_of(&[(11.0, 100), (14.0, 6), (28.0, 1)]), 11.0);
}

/// A page whose body text is simply large is not a page of headings.
///
/// The 12pt ceiling made every ratio on such a page 2.0 or more, so every
/// line of ordinary prose was promoted to H1. Seen on a 20-word
/// multiscript sample page, which came out as twenty headings, and on a
/// music score whose noteheads became headings.
#[test]
fn test_page_set_entirely_in_large_type_is_not_all_headings() {
    assert_eq!(
        base_of(&[(24.0, 20)]),
        24.0,
        "a page whose every line is 24pt has a body size of 24pt; measuring \
             it against 12pt makes every line an H1"
    );
    // And one large line among large body text is still a heading.
    assert_eq!(base_of(&[(24.0, 20), (48.0, 1)]), 24.0);
}

/// **A title page is not what the ceiling protects**, which is worth
/// recording because it is the first thing anyone assumes.
///
/// Three lines at 28, 20 and 14pt, one each. There is no mode — every
/// count is 1 — and the tie-break already resolves to the *smallest*
/// bucket, so the base is 14 whether the ceiling applies or not. The
/// outcome is the same either way: 2.0x, 1.43x and 1.0x against 14 gives
/// H1, H2 and no heading, and 2.33x, 1.67x and 1.17x against 12 gives the
/// same three answers.
///
/// I asserted 12.0 here first on a false premise — that the mode of a page
/// with no repeated size is its largest line. It is not; `max_by`'s
/// tie-break is `b.0.cmp(&a.0)`, which is reversed, so the mode is 14. The
/// answer is 12.0 anyway, but because 14 occurs **once**: a size carried by
/// a single span is not a body size, and the ceiling applies.
#[test]
fn test_title_page_takes_the_ceiling_because_no_size_repeats() {
    assert_eq!(base_of(&[(28.0, 1), (20.0, 1), (14.0, 1)]), 12.0);
}

/// One line, alone on the page, is a title.
///
/// `tests/test_pipeline_markdown_converter.rs::test_heading_detection_h1`
/// is a single 24pt bold span and expects `# Main Heading`. Its size is
/// trivially the smallest on the page, so the smallest-size rule alone
/// demoted it — the second failure of this fix that the suite caught and
/// real documents could not.
#[test]
fn test_single_line_alone_on_the_page_is_a_title() {
    assert_eq!(base_of(&[(24.0, 1)]), 12.0, "one 24pt line is a heading");
    // Twenty lines at the same size are each other's body, not twenty
    // headings. This is the multiscript page.
    assert_eq!(base_of(&[(24.0, 20)]), 24.0);
}

/// **Where the ceiling does the work it exists for.**
///
/// A page whose *plurality* is large type with smaller type beneath it:
/// eight 20pt lines and three 11pt ones. The mode is 20, so without the
/// ceiling every 20pt line measures 1.0 against itself and the page yields
/// no heading at all — while the 11pt body measures 0.55 and yields none
/// either. The ceiling makes the 20pt lines 1.67x, which is what they are.
///
/// This is the shape `consecutive_short_headings_stay_separate` has, and a
/// fix that simply deleted the ceiling would pass every other assertion
/// here and break this one.
#[test]
fn test_large_plurality_over_smaller_text_still_takes_the_ceiling() {
    assert_eq!(
        base_of(&[(20.0, 8), (11.0, 3)]),
        12.0,
        "the mode is the heading size and smaller text exists, so the \
             ceiling stands"
    );
}

/// The discriminator is whether any smaller text exists, and **not**
/// whether the mode is a majority.
///
/// The majority rule was written first, tried on real documents, and
/// found wrong by `consecutive_short_headings_stay_separate` — three 20pt
/// headings above one 12pt line make the heading size a three-to-one
/// majority, and the rule then declared it the body size and demoted all
/// three. Span counts on a four-span page say nothing about which size is
/// prose. This test is the counter-example, kept so the majority rule
/// cannot be reintroduced by someone who finds it more natural.
#[test]
fn test_size_with_smaller_text_beneath_it_may_still_be_headings() {
    // Three headings, one line of body: the mode is the heading size and a
    // majority, and the ceiling must still apply.
    assert_eq!(base_of(&[(20.0, 3), (12.0, 1)]), 12.0);
    // The same page with the sizes swapped in count is unchanged, because
    // the counts are not what decides.
    assert_eq!(base_of(&[(20.0, 1), (12.0, 3)]), 12.0);
    // Two large sizes and nothing small: the smaller of them is the body.
    assert_eq!(base_of(&[(24.0, 20), (30.0, 3)]), 24.0);
}

/// Sizes below 9pt are not counted towards the body size at all, so they
/// cannot tip the majority either way. That predates this change; pinning
/// it because the majority test divides by the counted total and would be
/// wrong if it divided by the span total instead.
#[test]
fn test_text_below_nine_point_does_not_count_towards_the_body_size() {
    assert_eq!(
        base_of(&[(24.0, 10), (6.0, 100)]),
        24.0,
        "100 spans of 6pt footnote matter must not outvote the body text \
             they annotate"
    );
}

/// A check-box mark is a field's state, not the page's type: a form's
/// many marks do not outvote its labels.
#[test]
fn test_check_box_marks_do_not_count_towards_the_body_size() {
    let mut owned = sized_spans(&[(12.0, 3), (9.0, 6)]);
    assert_eq!(base_heading_font_size(&owned.iter().collect::<Vec<_>>(), true), 9.0);
    for s in owned.iter_mut().filter(|s| s.span.font_size == 9.0) {
        s.check_box = Some(false);
    }
    assert_eq!(base_heading_font_size(&owned.iter().collect::<Vec<_>>(), true), 12.0);
}

/// Plain text measures a seam between two runs of different sizes in the
/// smaller run's em, the converters and the word list in the larger's; a
/// sign after a smaller run is measured in its own size on both.
#[test]
fn test_each_surface_measures_a_mixed_size_seam_in_its_own_em() {
    let seam = |p, c, h| word_space_bar(p, c, Some(h), SeamEm::Seam);
    let larger = |p, c, h| word_space_bar(p, c, Some(h), SeamEm::Larger);
    assert!((seam(8.0, 10.0, 'n') - 1.2).abs() < 1e-4);
    assert!((larger(8.0, 10.0, 'n') - 1.5).abs() < 1e-4);
    assert!((seam(10.0, 7.0, '2') - 1.05).abs() < 1e-4);
    assert!((larger(10.0, 7.0, '2') - 1.5).abs() < 1e-4);
    // `R^(NxN),`: the comma after a smaller run takes its own size.
    assert!((seam(7.0, 10.0, ',') - 1.5).abs() < 1e-4);
    // A missing size falls back to the larger on both.
    assert!((seam(0.0, 10.0, 'a') - 1.5).abs() < 1e-4);
}

/// A run cut at a link is counted once: its later pieces do not vote.
#[test]
fn test_link_cut_pieces_count_as_their_run() {
    let mut owned = sized_spans(&[(10.0, 4), (11.0, 9)]);
    assert_eq!(base_heading_font_size(&owned.iter().collect::<Vec<_>>(), true), 11.0);
    // Three 11 pt runs, each cut into three pieces.
    for (i, s) in owned
        .iter_mut()
        .filter(|s| s.span.font_size == 11.0)
        .enumerate()
    {
        s.link_cut_piece = i % 3 != 0;
    }
    assert_eq!(base_heading_font_size(&owned.iter().collect::<Vec<_>>(), true), 10.0);
}

/// With heading detection off the function is a constant, and the footnote
/// detector that also reads it gets that constant.
#[test]
fn test_heading_detection_off_yields_the_fixed_base() {
    let owned = sized_spans(&[(24.0, 20)]);
    let refs: Vec<&OrderedTextSpan> = owned.iter().collect();
    assert_eq!(base_heading_font_size(&refs, false), 12.0);
}

/// A page with nothing on it at all.
#[test]
fn test_page_with_no_countable_text_yields_the_fixed_base() {
    assert_eq!(base_of(&[]), 12.0);
    assert_eq!(base_of(&[(6.0, 5)]), 12.0);
}

/// What stands far before the end of a line has no say in whether it ends in a leader.
#[test]
fn test_a_leader_is_looked_for_at_the_end_of_a_long_line() {
    let long = "é".repeat(10_000);
    assert!(ends_with_a_leader(&format!("{long} ........ 5")));
    assert!(!ends_with_a_leader(&format!("{long} 5")));
    assert!(!ends_with_a_leader(&format!("..... {} .", " ".repeat(10_000))));
}
