#[test]
fn test_a_styled_paragraph_in_a_contents_list_is_one_item() {
    assert_eq!(
        super::toc_html_items("<p style=\"text-indent: -36pt\"><a href=\"#p9\">Entry</a></p>\n"),
        "<li><a href=\"#p9\">Entry</a></li>\n"
    );
    assert_eq!(super::super::strip_paragraph_open("<p lang=\"de\">x</p>"), Some("x</p>"));
    assert_eq!(
        super::toc_html_items("<p lang=\"de\" style=\"text-indent: 1pt\">Eintrag</p>\n"),
        "<li lang=\"de\">Eintrag</li>\n"
    );
    assert_eq!(super::super::strip_paragraph_open("<pre>x"), None);
}

#[test]
fn test_a_paragraphs_style_carries_its_alignment_and_indents() {
    use crate::structure::layout_attributes::TextAlign;
    assert_eq!(paragraph_style(ParagraphLayout::default()), "");
    let layout = ParagraphLayout {
        align: Some((TextAlign::End, true)),
        start_indent: 36.0,
        end_indent: 0.0,
        text_indent: -12.5,
    };
    assert_eq!(
        paragraph_style(layout),
        " style=\"text-align: left; margin-inline-start: 36pt; text-indent: -12.5pt\""
    );
    assert_eq!(cell_scope(&Some(crate::structure::McidScope::Page(3))), None);
}

fn tagged_table(cells: Vec<(&str, bool, Option<&str>, Vec<&str>)>) -> Table {
    use crate::structure::table_extractor::{
        CellScope, TableCell, TableRow, TaggedCellInfo, TaggedTableInfo,
    };
    let mut row = TableRow::new(false);
    let mut infos = Vec::new();
    for (text, header, id, headers) in cells {
        row.cells.push(TableCell::new(text.to_string(), header));
        infos.push(TaggedCellInfo {
            scope: header.then_some(CellScope::Column),
            headers: headers.into_iter().map(String::from).collect(),
            id: id.map(String::from),
        });
    }
    let mut t = Table::new();
    t.rows.push(row);
    t.col_count = infos.len();
    t.tagged = Some(TaggedTableInfo {
        summary: None,
        cells: vec![infos],
    });
    t
}

#[test]
fn cell_ids_are_html_id_tokens_in_their_own_namespace() {
    let html = HtmlOutputConverter::render_table_html(&tagged_table(vec![
        ("a", true, Some("page-3"), vec![]),
        ("b", true, Some("two words"), vec![]),
        ("c", true, Some("q\"<x>'"), vec![]),
    ]));
    assert!(html.contains("id=\"h-page-3\""), "{html}");
    assert!(html.contains("id=\"h-two-words\""), "{html}");
    assert!(html.contains("id=\"h-q--x--\""), "{html}");
    assert!(!html.contains("id=\"page-3\""), "{html}");
    assert!(!html.contains("\"two words\"") && !html.contains("<x>"), "{html}");
}

#[test]
fn headers_name_only_ids_the_same_table_emits() {
    let html = HtmlOutputConverter::render_table_html(&tagged_table(vec![
        ("h", true, Some("a b"), vec![]),
        ("v", false, None, vec!["a b", "missing"]),
    ]));
    assert!(html.contains("headers=\"h-a-b\""), "{html}");
    assert!(!html.contains("missing"), "{html}");
    let none = HtmlOutputConverter::render_table_html(&tagged_table(vec![(
        "v",
        false,
        None,
        vec!["nowhere"],
    )]));
    assert!(!none.contains("headers="), "{none}");
}

#[test]
fn language_notes_go_on_the_block_and_never_wrap_a_run() {
    let marks = vec![(Some("de".to_string()), false), (None, true)];
    let note = |i: usize| format!("{LANG_MARK_OPEN}{i}{LANG_MARK_CLOSE}");
    let html = format!("<p>{}Hallo Welt</p>\n<p>plain</p>\n<h1>{}Titel</h1>\n", note(0), note(0));
    assert_eq!(
        hoist_language_marks(&html, &marks),
        "<p lang=\"de\">Hallo Welt</p>\n<p>plain</p>\n<h1 lang=\"de\">Titel</h1>\n"
    );
    // Mostly unmarked text keeps the document's language.
    let mixed = format!("<p>long text of the document {}de</p>\n", note(0));
    assert_eq!(hoist_language_marks(&mixed, &marks), "<p>long text of the document de</p>\n");
    let rtl = format!("<li>{}x</li>\n", note(1));
    assert_eq!(hoist_language_marks(&rtl, &marks), "<li dir=\"rtl\">x</li>\n");
}

#[test]
fn anything_that_is_not_a_note_is_text() {
    let marks = vec![(Some("de".to_string()), false)];
    // An index the table does not hold, a non-number, a missing close, a
    // lone close: all are text, written as character references.
    for stray in [
        format!("{LANG_MARK_OPEN}7{LANG_MARK_CLOSE}"),
        format!("{LANG_MARK_OPEN}x{LANG_MARK_CLOSE}"),
        format!("{LANG_MARK_OPEN}+0{LANG_MARK_CLOSE}"),
        format!("{LANG_MARK_OPEN}0"),
        LANG_MARK_CLOSE.to_string(),
    ] {
        let out = hoist_language_marks(&format!("<p>{stray}z</p>\n"), &marks);
        assert!(!out.contains(LANG_MARK_OPEN) && !out.contains(LANG_MARK_CLOSE), "{out:?}");
        assert!(!out.contains("lang="), "{out:?}");
        assert!(out.ends_with("z</p>\n"), "{out:?}");
    }
}

#[test]
fn text_with_the_delimiters_is_written_as_character_references() {
    assert_eq!(HtmlOutputConverter::escape_html("a\u{E000}0\u{E001}b"), "a&#xE000;0&#xE001;b");
}

#[test]
fn toc_html_items_wrap_paragraphs_and_keep_other_blocks_whole() {
    let body = "<p>Chapter One 1</p>\n<table>\n<tr><td>a</td></tr>\n</table>\n<ul>\n<li>x</li>\n</ul>\n<p>Two</p>\n";
    assert_eq!(
        super::toc_html_items(body),
        "<li>Chapter One 1</li>\n<li><table>\n<tr><td>a</td></tr>\n</table></li>\n<li><ul>\n<li>x</li>\n</ul></li>\n<li>Two</li>\n"
    );
}

/// A marker position that is not a number is top level and ends the run;
/// the markers after it are nested by the ones that follow them.
#[test]
fn test_list_items_with_a_non_finite_marker_position_stay_top_level() {
    let item = |x: f32, y: f32, text: &str| {
        format!("{}<li>{text}</li>\n", item_marker_tag((x, y, 12.0, false, y, false)))
    };
    let body = [
        item(72.0, 700.0, "a"),
        item(f32::NAN, 686.0, "b"),
        item(72.0, 672.0, "c"),
        item(90.0, 658.0, "d"),
    ]
    .concat();
    assert_eq!(
        nest_list_items("ul", &body),
        "<li>a</li>\n<li>b</li>\n<li>c\n<ul>\n<li>d</li>\n</ul>\n</li>\n"
    );
}

/// Items a paragraph apart are separate lists: the second is not nested
/// in the first however far right it stands.
#[test]
fn test_list_items_far_apart_are_not_nested() {
    let item = |x: f32, y: f32, text: &str| {
        format!("{}<li>{text}</li>\n", item_marker_tag((x, y, 12.0, false, y, false)))
    };
    let body = [item(72.0, 700.0, "a"), item(90.0, 500.0, "b")].concat();
    assert_eq!(nest_list_items("ul", &body), "<li>a</li>\n<li>b</li>\n");
}

/// The HTML converter gates heading promotion through its own predicate,
/// so the sentence-fragment rule has to be asserted there too — the two
/// formats must agree on what is a heading.
#[test]
fn test_mid_sentence_fragment_is_not_promoted_to_a_heading() {
    for fragment in ["palaces league.", "and the meeting closed early."] {
        assert!(
            HtmlOutputConverter::looks_like_non_heading(fragment),
            "{fragment:?} is a sentence fragment, not a heading"
        );
    }
    for heading in [
        "Spring Equinox Gathering",
        "Materials and Methods",
        "Doctor Who",
    ] {
        assert!(
            !HtmlOutputConverter::looks_like_non_heading(heading),
            "{heading:?} is a heading and must still promote"
        );
    }
}

use super::*;

/// Bold and link markup is read through, italics are kept: a bold or
/// linked contents entry ends in its number, an italic line in its own
/// last word.
#[test]
fn test_markup_is_read_through_but_italics_are_kept() {
    assert_eq!(
        without_tags_but_italics("<strong>Scope</strong> ..... <a href=\"#p\">4</a>"),
        "Scope ..... 4"
    );
    assert_eq!(without_tags_but_italics("<em>we waited... I</em>"), "<em>we waited... I</em>");
    assert!(!crate::pipeline::converters::ends_with_a_leader(&without_tags_but_italics(
        "<em>we waited... I</em>"
    )));
}

/// A section number of one part and a full stop, then a capitalised title,
/// is a numbered title; a value (`4.2 days`, `3.6 MHz`), a lowercase
/// continuation and a number with no full stop are not.
#[test]
fn test_a_single_part_section_number_then_a_title_is_a_numbered_title() {
    let yes = |t: &str| HtmlOutputConverter::is_a_numbered_title(t);
    assert!(yes("1. Introduction"));
    assert!(yes("12. Related Work"));
    assert!(!yes("4.2 days"));
    assert!(!yes("3.6 MHz"));
    assert!(!yes("1. and then some more words follow here"));
    assert!(!yes("1 Introduction"));
    assert!(!yes("123. Introduction"));
    assert!(!yes("1."));
}

#[test]
fn test_a_section_number_numbers_the_title_beside_it() {
    let with_width = |text: &str, x: f32, w: f32| {
        let mut s = make_span(text, x, 700.0, 14.0, FontWeight::Bold);
        s.span.bbox.width = w;
        s
    };
    let title = with_width("Introduction", 90.0, 90.0);
    for number in ["1", "2.1", "3.4.2.", "A.1"] {
        assert!(numbers_the_title(&with_width(number, 72.0, 12.0), &title, true), "{number}");
    }
    // Not a section number, too far, another size, another weight.
    assert!(!numbers_the_title(&with_width("12a", 72.0, 12.0), &title, true));
    assert!(!numbers_the_title(&with_width("1999", 72.0, 12.0), &title, true));
    assert!(!numbers_the_title(&with_width("7", 20.0, 8.0), &title, true));
    let small = make_span("1", 72.0, 700.0, 9.0, FontWeight::Bold);
    assert!(!numbers_the_title(&small, &title, true));
    assert!(!numbers_the_title(&with_width("1", 72.0, 12.0), &title, false));
}

/// A section number in any script's digits, or led by a capital of any
/// cased script, numbers the title beside it.
#[test]
fn test_a_section_number_in_any_script_numbers_the_title() {
    let with_width = |text: &str, x: f32, w: f32| {
        let mut s = make_span(text, x, 700.0, 14.0, FontWeight::Bold);
        s.span.bbox.width = w;
        s
    };
    let title = with_width("Введение", 90.0, 90.0);
    for number in ["٢", "٢.١", "२.१", "２.１", "Б.1"] {
        assert!(numbers_the_title(&with_width(number, 72.0, 12.0), &title, true), "{number}");
    }
    assert!(!numbers_the_title(&with_width("१९९९", 72.0, 12.0), &title, true));
}

#[test]
fn test_adjacent_decorations_of_one_tag_join() {
    assert_eq!(
        coalesce_adjacent_decorations("<mark>a</mark><mark>b</mark> <mark>c</mark>"),
        "<mark>ab c</mark>"
    );
    assert_eq!(coalesce_adjacent_decorations("<u>a</u><s>b</s>"), "<u>a</u><s>b</s>");
}

#[test]
fn test_a_wrap_is_judged_before_a_decorations_closing_tag() {
    let line = "<mark>com-</mark>";
    assert_eq!(&line[..line.len() - trailing_inline_close_len(line)], "<mark>com-");
}
use crate::geometry::Rect;
use crate::layout::{Color, TextSpan};
use crate::pipeline::converters::span_in_table;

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

#[test]
fn test_empty_spans() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let result = converter.convert(&[], &config).unwrap();
    assert_eq!(result, "");
}

#[test]
fn test_single_paragraph() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![make_span(
        "Hello world",
        0.0,
        100.0,
        12.0,
        FontWeight::Normal,
    )];
    let result = converter.convert(&spans, &config).unwrap();
    assert_eq!(result, "<p>Hello world</p>\n");
}

#[test]
fn test_bold_text() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![make_span("Bold", 0.0, 100.0, 12.0, FontWeight::Bold)];
    let result = converter.convert(&spans, &config).unwrap();
    assert_eq!(result, "<p><strong>Bold</strong></p>\n");
}

#[test]
fn test_html_escaping() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![make_span(
        "<script>alert('XSS')</script>",
        0.0,
        100.0,
        12.0,
        FontWeight::Normal,
    )];
    let result = converter.convert(&spans, &config).unwrap();
    assert!(result.contains("&lt;script&gt;"));
    assert!(!result.contains("<script>"));
}

// ============================================================================
// render_table_html() tests
// ============================================================================

use crate::structure::table_extractor::{TableCell, TableRow};

#[test]
fn test_render_table_html_empty() {
    let table = Table::new();
    let result = HtmlOutputConverter::render_table_html(&table);
    assert_eq!(result, "");
}

#[test]
fn test_render_table_html_basic() {
    let mut table = Table::new();
    table.has_header = true;

    let mut header = TableRow::new(true);
    header.add_cell(TableCell::new("Name".to_string(), true));
    header.add_cell(TableCell::new("Age".to_string(), true));
    table.add_row(header);

    let mut data = TableRow::new(false);
    data.add_cell(TableCell::new("Alice".to_string(), false));
    data.add_cell(TableCell::new("30".to_string(), false));
    table.add_row(data);

    let result = HtmlOutputConverter::render_table_html(&table);
    assert!(result.contains("<table>"));
    assert!(result.contains("</table>"));
    assert!(result.contains("<thead>"));
    assert!(result.contains("</thead>"));
    assert!(result.contains("<tbody>"));
    assert!(result.contains("</tbody>"));
    assert!(result.contains("<th>Name</th>"));
    assert!(result.contains("<th>Age</th>"));
    assert!(result.contains("<td>Alice</td>"));
    assert!(result.contains("<td>30</td>"));
}

#[test]
fn test_render_table_html_no_header() {
    let mut table = Table::new();

    let mut row = TableRow::new(false);
    row.add_cell(TableCell::new("A".to_string(), false));
    table.add_row(row);

    let result = HtmlOutputConverter::render_table_html(&table);
    assert!(result.contains("<table>"));
    assert!(!result.contains("<thead>"), "Should not have thead when no header");
    assert!(result.contains("<tbody>"));
    assert!(result.contains("<td>A</td>"));
}

#[test]
fn test_render_table_html_colspan() {
    let mut table = Table::new();
    let mut row = TableRow::new(false);
    row.add_cell(TableCell::new("Wide".to_string(), false).with_colspan(3));
    table.add_row(row);

    let result = HtmlOutputConverter::render_table_html(&table);
    assert!(result.contains("colspan=\"3\""), "Should have colspan attribute: {}", result);
}

#[test]
fn test_render_table_html_rowspan() {
    let mut table = Table::new();
    let mut row = TableRow::new(false);
    row.add_cell(TableCell::new("Tall".to_string(), false).with_rowspan(2));
    table.add_row(row);

    let result = HtmlOutputConverter::render_table_html(&table);
    assert!(result.contains("rowspan=\"2\""), "Should have rowspan attribute: {}", result);
}

#[test]
fn test_render_table_html_escapes_content() {
    let mut table = Table::new();
    let mut row = TableRow::new(false);
    row.add_cell(TableCell::new("<b>bold</b>".to_string(), false));
    row.add_cell(TableCell::new("A & B".to_string(), false));
    table.add_row(row);

    let result = HtmlOutputConverter::render_table_html(&table);
    assert!(result.contains("&lt;b&gt;bold&lt;/b&gt;"), "HTML should be escaped: {}", result);
    assert!(result.contains("A &amp; B"), "Ampersand should be escaped: {}", result);
    assert!(!result.contains("<b>bold</b>"), "Raw HTML should not appear");
}

#[test]
fn test_render_table_html_all_header_rows() {
    let mut table = Table::new();
    table.has_header = true;

    let mut h1 = TableRow::new(true);
    h1.add_cell(TableCell::new("H1".to_string(), true));
    table.add_row(h1);

    let mut h2 = TableRow::new(true);
    h2.add_cell(TableCell::new("H2".to_string(), true));
    table.add_row(h2);

    let result = HtmlOutputConverter::render_table_html(&table);
    assert!(result.contains("<thead>"));
    assert!(result.contains("<th>H1</th>"));
    assert!(result.contains("<th>H2</th>"));
    // No tbody when all rows are headers
    assert!(!result.contains("<tbody>"));
}

// ============================================================================
// convert_with_tables() tests
// ============================================================================

#[test]
fn test_convert_with_tables_renders_html_table() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();

    let mut table = Table::new();
    table.bbox = Some(Rect::new(10.0, 50.0, 200.0, 100.0));
    table.has_header = true;

    let mut header = TableRow::new(true);
    header.add_cell(TableCell::new("X".to_string(), true));
    table.add_row(header);

    let mut data = TableRow::new(false);
    data.add_cell(TableCell::new("Y".to_string(), false));
    table.add_row(data);

    let result = converter
        .convert_with_tables(&[], &[table], &config)
        .unwrap();

    assert!(result.contains("<table>"), "Should contain HTML table: {}", result);
    assert!(result.contains("<th>X</th>"));
    assert!(result.contains("<td>Y</td>"));
}

#[test]
fn test_convert_with_tables_mixed_content() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();

    let mut span_before = make_span("Intro", 10.0, 200.0, 12.0, FontWeight::Normal);
    span_before.reading_order = 0;

    let mut span_in_table = make_span("Inside", 50.0, 70.0, 12.0, FontWeight::Normal);
    span_in_table.reading_order = 1;

    let mut table = Table::new();
    table.bbox = Some(Rect::new(10.0, 50.0, 200.0, 100.0));
    let mut row = TableRow::new(false);
    row.add_cell(TableCell::new("Cell".to_string(), false));
    table.add_row(row);

    let result = converter
        .convert_with_tables(&[span_before, span_in_table], &[table], &config)
        .unwrap();

    assert!(result.contains("<p>Intro</p>"), "Should contain paragraph: {}", result);
    assert!(result.contains("<table>"), "Should contain table: {}", result);
    // The span lies in the table's region but the table renders only
    // "Cell", so nothing re-emits "Inside". Dropping it here is the loss
    // this converter used to suffer and markdown never did: suppression is
    // only safe when the table actually renders the text it claimed.
    assert!(
        result.contains("Inside"),
        "a claimed span the table does not render must survive: {}",
        result
    );
}

/// The other direction, so recovery cannot pass by emitting everything: a
/// span the table DOES render stays suppressed.
#[test]
fn test_convert_with_tables_suppresses_a_span_the_table_renders() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();

    let mut span_in_table = make_span("Cell", 50.0, 70.0, 12.0, FontWeight::Normal);
    span_in_table.reading_order = 0;

    let mut table = Table::new();
    table.bbox = Some(Rect::new(10.0, 50.0, 200.0, 100.0));
    let mut row = TableRow::new(false);
    row.add_cell(TableCell::new("Cell".to_string(), false));
    table.add_row(row);

    let result = converter
        .convert_with_tables(&[span_in_table], &[table], &config)
        .unwrap();

    assert_eq!(
        result.matches("Cell").count(),
        1,
        "the table renders this span, so it must not also appear as prose: {}",
        result
    );
}

#[test]
fn test_convert_with_tables_no_tables_same_as_convert() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![make_span("Hello", 0.0, 100.0, 12.0, FontWeight::Normal)];

    let result_convert = converter.convert(&spans, &config).unwrap();
    let result_with_tables = converter.convert_with_tables(&spans, &[], &config).unwrap();

    assert_eq!(result_convert, result_with_tables);
}

#[test]
fn test_heading_not_assigned_to_non_heading_content() {
    // Addresses, box numbers, currency amounts, and long text should NOT be headings
    // even when their font size is large relative to the base size.
    let converter = HtmlOutputConverter::new();
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;

    // Many body text spans at 10pt to establish a clear 10pt median
    let mut body1 = make_span("Gross revenue", 10.0, 200.0, 10.0, FontWeight::Normal);
    body1.reading_order = 4;
    let mut body2 = make_span("Operating expenses", 10.0, 220.0, 10.0, FontWeight::Normal);
    body2.reading_order = 5;
    let mut body3 = make_span("Net income", 10.0, 240.0, 10.0, FontWeight::Normal);
    body3.reading_order = 6;
    let mut body4 = make_span("Interest paid", 10.0, 260.0, 10.0, FontWeight::Normal);
    body4.reading_order = 7;
    let mut body5 = make_span("Depreciation", 10.0, 280.0, 10.0, FontWeight::Normal);
    body5.reading_order = 8;

    // Address at 24pt — large font but NOT a heading (it's an address)
    let mut address = make_span("123 Main Street", 10.0, 20.0, 24.0, FontWeight::Normal);
    address.reading_order = 0;

    // Box/form label at 20pt — NOT a heading (it's a form box number)
    let mut box_label = make_span("Box 14", 10.0, 60.0, 20.0, FontWeight::Normal);
    box_label.reading_order = 1;

    // Currency amount at 24pt — NOT a heading
    let mut amount = make_span("$65,700.00", 10.0, 100.0, 24.0, FontWeight::Normal);
    amount.reading_order = 2;

    // Long text at 24pt — NOT a heading (too long to be a heading)
    let mut long_text = make_span(
        "This is a very long paragraph of text that goes on and on and contains many words and should never be classified as a heading because headings are short descriptive labels",
        10.0, 140.0, 24.0, FontWeight::Normal,
    );
    long_text.reading_order = 3;

    let spans = vec![
        address, box_label, amount, long_text, body1, body2, body3, body4, body5,
    ];
    let result = converter
        .convert_semantic_mode(&spans, &[], &config)
        .unwrap();

    // None of these should be in heading tags
    assert!(!result.contains("<h1>123 Main Street"), "Address should not be h1: {}", result);
    assert!(
        !result.contains("<h2>Box 14") && !result.contains("<h1>Box 14"),
        "Box label should not be a heading: {}",
        result
    );
    assert!(
        !result.contains("<h1>$65,700.00") && !result.contains("<h2>$65,700.00"),
        "Currency amount should not be a heading: {}",
        result
    );
    assert!(
        !result.contains("<h1>This is a very long"),
        "Long text should not be a heading: {}",
        result
    );

    // All content should be in paragraph tags
    assert!(result.contains("<p>"), "Content should be in <p> tags: {}", result);
}

#[test]
fn test_stacked_titles_that_each_ask_a_question_are_two_headings() {
    let converter = HtmlOutputConverter::new();
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;
    let mut spans = vec![
        make_span("What are Gate to Lock Assemblies?", 10.0, 20.0, 20.0, FontWeight::Bold),
        make_span("What are Mill to Weir Assemblies?", 10.0, 42.0, 20.0, FontWeight::Bold),
    ];
    for y in [80.0f32, 100.0, 120.0, 140.0] {
        spans.push(make_span(
            "the keeper walks along the lock at dusk and the river bends",
            10.0,
            y,
            10.0,
            FontWeight::Normal,
        ));
    }
    for (k, s) in spans.iter_mut().enumerate() {
        s.reading_order = k;
    }
    let html = converter
        .convert_semantic_mode(&spans, &[], &config)
        .unwrap();
    let headings: usize = (1..=6)
        .map(|n| html.matches(&format!("<h{n}")).count())
        .sum();
    assert_eq!(headings, 2, "two headings: {html}");
    // A title wrapped after an initial is one heading.
    let mut spans = vec![
        make_span(
            "Federal loans of the Harbour Board of William D.",
            10.0,
            20.0,
            20.0,
            FontWeight::Bold,
        ),
        make_span("Ford for the Locks", 10.0, 42.0, 20.0, FontWeight::Bold),
    ];
    for y in [80.0f32, 100.0, 120.0, 140.0] {
        spans.push(make_span(
            "the keeper walks along the lock at dusk and the river bends",
            10.0,
            y,
            10.0,
            FontWeight::Normal,
        ));
    }
    for (k, s) in spans.iter_mut().enumerate() {
        s.reading_order = k;
    }
    let html = converter
        .convert_semantic_mode(&spans, &[], &config)
        .unwrap();
    let headings: usize = (1..=6)
        .map(|n| html.matches(&format!("<h{n}")).count())
        .sum();
    assert_eq!(headings, 1, "one heading: {html}");
}

#[test]
fn test_heading_assigned_to_real_headings() {
    // Genuine headings: short, descriptive, larger font, with enough body text
    // to establish a clear base font size.
    let converter = HtmlOutputConverter::new();
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;

    let mut heading = make_span("Introduction", 10.0, 20.0, 24.0, FontWeight::Bold);
    heading.reading_order = 0;

    let mut body1 =
        make_span("This is the body text of the document.", 10.0, 60.0, 10.0, FontWeight::Normal);
    body1.reading_order = 1;
    let mut body2 = make_span("More body text follows here.", 10.0, 80.0, 10.0, FontWeight::Normal);
    body2.reading_order = 2;
    let mut body3 = make_span("And even more content.", 10.0, 100.0, 10.0, FontWeight::Normal);
    body3.reading_order = 3;

    let spans = vec![heading, body1, body2, body3];
    let result = converter
        .convert_semantic_mode(&spans, &[], &config)
        .unwrap();

    // "Introduction" should be a heading
    assert!(
        result.contains("<h1>") || result.contains("<h2>") || result.contains("<h3>"),
        "Real heading should be detected: {}",
        result
    );
    assert!(result.contains("Introduction"), "Heading text should appear: {}", result);
}

#[test]
fn test_span_in_table_html() {
    let mut table = Table::new();
    table.bbox = Some(Rect::new(10.0, 50.0, 200.0, 100.0));

    let inside = make_span("inside", 50.0, 70.0, 12.0, FontWeight::Normal);
    let outside = make_span("outside", 500.0, 500.0, 12.0, FontWeight::Normal);

    assert_eq!(span_in_table(&inside, &[table.clone()]), Some(0));
    assert_eq!(span_in_table(&outside, &[table]), None);
}

/// A cell run inside a link is an anchor; an unsafe target is not.
#[test]
fn test_a_linked_run_in_a_table_cell_is_an_anchor() {
    let mut cell = crate::structure::table_extractor::TableCell::new("Guide".into(), false);
    let place = crate::geometry::Rect::new(100.0, 700.0, 40.0, 10.0);
    cell.spans.push(crate::layout::TextSpan {
        text: "Guide".into(),
        bbox: place,
        font_size: 10.0,
        ..Default::default()
    });
    let linked = |uri: &str| {
        super::super::RunLinks::from_pieces(vec![(place, std::sync::Arc::<str>::from(uri))])
    };
    let links = linked("https://example.org/a?b=1&c=2");
    let html = HtmlOutputConverter::render_cell_html_linked(&cell, &links);
    assert_eq!(
        html,
        "<a href=\"https://example.org/a?b=1&amp;c=2\" rel=\"noopener noreferrer\">Guide</a>"
    );
    let links = linked("javascript:alert(1)");
    assert_eq!(HtmlOutputConverter::render_cell_html_linked(&cell, &links), "Guide");
}

// ============================================================================
// render_cell_html() tests — span-walking path
// ============================================================================

/// Build a raw TextSpan (not OrderedTextSpan) for use in TableCell.spans.
fn make_raw_span(
    text: &str,
    x: f32,
    y: f32,
    width: f32,
    font_size: f32,
    weight: FontWeight,
    italic: bool,
) -> TextSpan {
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
    }
}

#[test]
fn test_render_cell_html_fallback_to_text_when_no_spans() {
    // When spans is empty the function returns escaped cell.text (trimmed).
    use crate::structure::table_extractor::TableCell;
    let cell = TableCell::new("  hello world  ".to_string(), false);
    let result = HtmlOutputConverter::render_cell_html(&cell);
    assert_eq!(result, "hello world");
}

#[test]
fn test_render_cell_html_fallback_escapes_html() {
    use crate::structure::table_extractor::TableCell;
    let cell = TableCell::new("<b>bold</b> & more".to_string(), false);
    let result = HtmlOutputConverter::render_cell_html(&cell);
    assert_eq!(result, "&lt;b&gt;bold&lt;/b&gt; &amp; more");
}

#[test]
fn test_render_cell_html_plain_spans() {
    // Two adjacent normal spans with no gap → concatenated without extra space.
    use crate::structure::table_extractor::TableCell;
    let mut cell = TableCell::new(String::new(), false);
    // Place spans directly adjacent: span1 ends at x=50, span2 starts at x=50.
    cell.spans
        .push(make_raw_span("hello", 0.0, 0.0, 50.0, 12.0, FontWeight::Normal, false));
    cell.spans
        .push(make_raw_span(" world", 50.0, 0.0, 50.0, 12.0, FontWeight::Normal, false));
    let result = HtmlOutputConverter::render_cell_html(&cell);
    // No gap inserted since span2 already starts with a space.
    assert_eq!(result, "hello world");
}

/// A run the word-boundary detector marks as starting a new word takes a
/// space in an HTML cell, as in a markdown cell, even where the runs
/// touch: a bold-set schedule cell read `Run60minsWU25mins` in HTML and
/// `Run 60mins WU 25mins` in markdown.
#[test]
fn test_render_cell_html_spaces_a_detected_word_boundary() {
    use crate::structure::table_extractor::TableCell;
    let mut cell = TableCell::new(String::new(), false);
    cell.spans
        .push(make_raw_span("Run", 0.0, 0.0, 20.0, 12.0, FontWeight::Bold, false));
    let mut next = make_raw_span("60mins", 20.0, 0.0, 36.0, 12.0, FontWeight::Bold, false);
    next.split_boundary_before = true;
    cell.spans.push(next);
    let result = HtmlOutputConverter::render_cell_html(&cell);
    assert_eq!(result, "<strong>Run</strong> <strong>60mins</strong>");
}

#[test]
fn test_render_cell_html_bold_span() {
    use crate::structure::table_extractor::TableCell;
    let mut cell = TableCell::new(String::new(), false);
    cell.spans
        .push(make_raw_span("Total", 0.0, 0.0, 30.0, 12.0, FontWeight::Bold, false));
    let result = HtmlOutputConverter::render_cell_html(&cell);
    assert_eq!(result, "<strong>Total</strong>");
}

#[test]
fn test_adjacent_italic_runs_make_one_emphasis_span() {
    assert_eq!(
        coalesce_adjacent_decorations("<p><em>Man</em><em>ager</em> <em>Mike</em></p>"),
        "<p><em>Manager Mike</em></p>"
    );
    // A plain word between them keeps them apart.
    assert_eq!(
        coalesce_adjacent_decorations("<em>a</em> b <em>c</em>"),
        "<em>a</em> b <em>c</em>"
    );
}

#[test]
fn test_render_cell_html_italic_span() {
    use crate::structure::table_extractor::TableCell;
    let mut cell = TableCell::new(String::new(), false);
    cell.spans
        .push(make_raw_span("Note", 0.0, 0.0, 25.0, 12.0, FontWeight::Normal, true));
    let result = HtmlOutputConverter::render_cell_html(&cell);
    assert_eq!(result, "<em>Note</em>");
}

#[test]
fn test_render_cell_html_bold_italic_span() {
    use crate::structure::table_extractor::TableCell;
    let mut cell = TableCell::new(String::new(), false);
    cell.spans
        .push(make_raw_span("Warn", 0.0, 0.0, 25.0, 12.0, FontWeight::Bold, true));
    let result = HtmlOutputConverter::render_cell_html(&cell);
    assert_eq!(result, "<strong><em>Warn</em></strong>");
}

#[test]
fn test_render_cell_html_gap_inserts_space() {
    // Span1 ends at x=30, span2 starts at x=35. Gap=5 > 12*0.15=1.8 → space inserted.
    use crate::structure::table_extractor::TableCell;
    let mut cell = TableCell::new(String::new(), false);
    cell.spans
        .push(make_raw_span("Label", 0.0, 0.0, 30.0, 12.0, FontWeight::Normal, false));
    cell.spans
        .push(make_raw_span("Value", 35.0, 0.0, 30.0, 12.0, FontWeight::Normal, false));
    let result = HtmlOutputConverter::render_cell_html(&cell);
    assert_eq!(result, "Label Value", "Gap should produce a space: {}", result);
}

#[test]
fn test_render_cell_html_no_gap_no_space() {
    // Span1 ends at x=30, span2 starts at x=30. Gap=0 → no space inserted.
    use crate::structure::table_extractor::TableCell;
    let mut cell = TableCell::new(String::new(), false);
    cell.spans
        .push(make_raw_span("foo", 0.0, 0.0, 30.0, 12.0, FontWeight::Normal, false));
    cell.spans
        .push(make_raw_span("bar", 30.0, 0.0, 30.0, 12.0, FontWeight::Normal, false));
    let result = HtmlOutputConverter::render_cell_html(&cell);
    assert_eq!(result, "foobar", "No gap should produce no space: {}", result);
}

#[test]
fn test_render_cell_html_mixed_bold_and_plain_with_gap() {
    // A bold label with a gap before a plain value — matches real table cell pattern.
    use crate::structure::table_extractor::TableCell;
    let mut cell = TableCell::new(String::new(), false);
    cell.spans
        .push(make_raw_span("Subtotal", 0.0, 0.0, 40.0, 12.0, FontWeight::Bold, false));
    cell.spans
        .push(make_raw_span("500.00", 50.0, 0.0, 35.0, 12.0, FontWeight::Normal, false));
    let result = HtmlOutputConverter::render_cell_html(&cell);
    assert_eq!(result, "<strong>Subtotal</strong> 500.00", "Result: {}", result);
}

#[test]
fn test_render_table_html_uses_spans_for_bold() {
    // End-to-end: a table whose cell has a bold span should emit <strong>.
    use crate::structure::table_extractor::{TableCell, TableRow};
    let mut table = Table::new();
    let mut row = TableRow::new(false);
    let mut cell = TableCell::new(String::new(), false);
    cell.spans
        .push(make_raw_span("Total", 0.0, 0.0, 30.0, 12.0, FontWeight::Bold, false));
    row.add_cell(cell);
    table.add_row(row);

    let result = HtmlOutputConverter::render_table_html(&table);
    assert!(
        result.contains("<td><strong>Total</strong></td>"),
        "Should render bold cell via spans: {}",
        result
    );
}

#[test]
fn test_tagged_heading_honored_without_strong() {
    let converter = HtmlOutputConverter::new();
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;
    // Bold span, body-sized font, but tagged as a level-1 heading.
    let mut span = make_span("Section Title", 0.0, 100.0, 12.0, FontWeight::Bold);
    span.struct_role = Some(StructRole::Heading(1));
    let out = converter.convert(&[span], &config).unwrap();
    assert!(out.contains("<h1>Section Title</h1>"), "got: {out}");
    assert!(!out.contains("<strong>"), "heading must not wrap text in <strong>: {out}");
}

/// A tagged list item's runs join as a paragraph's do: touching runs on
/// a line need no space (`steadily` + `.`), a soft-hyphen wrap closes, and
/// a plain wrap is a space. Every run was joined with a space, which
/// wrote `steadily .` and `signifi- cant`.
#[test]
fn test_a_tagged_list_items_runs_join_as_a_paragraphs_do() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let item = |text: &str, x: f32, y: f32, w: f32| {
        let mut s = make_span(text, x, y, 12.0, FontWeight::Normal);
        s.span.bbox.width = w;
        s.struct_role = Some(StructRole::ListItemBody);
        s.block_id = Some(1);
        s
    };
    let spans = vec![
        item("Revenue grew steadily", 0.0, 100.0, 120.0),
        item(".", 120.0, 100.0, 3.0),
        item("and was signifi\u{00AD}", 128.0, 100.0, 90.0),
        item("cant in the second half", 0.0, 86.0, 130.0),
        item("of the year", 0.0, 72.0, 60.0),
    ];
    let out = converter.convert(&spans, &config).unwrap();
    assert!(
        out.contains(
            "<li>Revenue grew steadily. and was significant in the second half of the year</li>"
        ),
        "got: {out}"
    );
}

/// An item whose body opens with a blank run before its drawn number
/// starts where the blank run does: set from its number, it looked
/// indented under the item before and was nested inside it.
#[test]
fn test_an_item_opening_with_a_blank_run_is_not_nested_under_the_one_before() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let run = |text: &str, x: f32, y: f32, w: f32, block: u32| {
        let mut s = make_span(text, x, y, 12.0, FontWeight::Normal);
        s.span.bbox.width = w;
        s.struct_role = Some(StructRole::ListItemBody);
        s.block_id = Some(block);
        s
    };
    let spans = vec![
        run("continued text", 0.0, 100.0, 80.0, 1),
        run(" ", 0.0, 86.0, 3.0, 2),
        run("38.", 12.0, 86.0, 15.0, 2),
        run("Author A, a title", 30.0, 86.0, 90.0, 2),
        run(" ", 0.0, 72.0, 3.0, 3),
        run("39.", 12.0, 72.0, 15.0, 3),
        run("Author B, a title", 30.0, 72.0, 90.0, 3),
    ];
    let out = converter.convert(&spans, &config).unwrap();
    let lists = out.matches("<ol").count() + out.matches("<ul").count();
    assert_eq!(lists, 1, "one list, no list nested in the first item: {out}");
    assert!(out.contains("Author A") && out.contains("Author B"), "{out}");
}

/// A whitespace-only run inside an item is its word space, a tagged
/// label (here a dash: the item's marker, which the `<ul>` supplies) is not
/// text of the body, and a hard hyphen at a wrap is kept as drawn.
#[test]
fn test_a_tagged_list_items_spaces_labels_and_hard_hyphens() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let run = |text: &str, x: f32, y: f32, w: f32, role: StructRole| {
        let mut s = make_span(text, x, y, 12.0, FontWeight::Normal);
        s.span.bbox.width = w;
        s.struct_role = Some(role);
        s.block_id = Some(1);
        s
    };
    let spans = vec![
        run("-", 0.0, 100.0, 4.0, StructRole::ListItemLabel),
        run("Qualifying", 4.5, 100.0, 60.0, StructRole::ListItemBody),
        run(" ", 64.5, 100.0, 3.0, StructRole::ListItemBody),
        run("Student and trustee-to-", 67.5, 100.0, 130.0, StructRole::ListItemBody),
        run("trustee transfers", 4.5, 86.0, 90.0, StructRole::ListItemBody),
    ];
    let out = converter.convert(&spans, &config).unwrap();
    assert!(
        out.contains("<li>Qualifying Student and trustee-to-trustee transfers</li>"),
        "got: {out}"
    );
}

/// Tagged items with no label whose bodies open with a blank run, then
/// their drawn number: the blank run opens nothing, the list is numbered
/// and no number is lost.
#[test]
fn test_a_blank_run_before_an_items_drawn_number_opens_no_bullet_list() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let run = |text: &str, x: f32, y: f32, w: f32, block: u32| {
        let mut s = make_span(text, x, y, 11.0, FontWeight::Normal);
        s.span.bbox.width = w;
        s.struct_role = Some(StructRole::ListItemBody);
        s.block_id = Some(block);
        s
    };
    let mut lead =
        make_span("The plan changes three things:", 72.0, 600.0, 11.0, FontWeight::Normal);
    lead.span.bbox.width = 160.0;
    let spans = vec![
        lead,
        run(" ", 98.4, 582.7, 3.0, 1),
        run("1.", 90.0, 582.7, 8.5, 1),
        run("The first item of the plan", 108.0, 582.7, 140.0, 1),
        run(" ", 98.4, 568.2, 3.0, 2),
        run("2.", 90.0, 568.2, 8.5, 2),
        run("The second item of the plan", 108.0, 568.2, 150.0, 2),
        run(" ", 98.4, 553.7, 3.0, 3),
        run("3.", 90.0, 553.7, 8.5, 3),
        run("The third item of the plan", 108.0, 553.7, 145.0, 3),
    ];
    let out = converter.convert(&spans, &config).unwrap();
    assert!(!out.contains("<ul"), "a numbered list is no bullet list: {out}");
    assert!(out.contains("<ol"), "{out}");
    for item in ["The first item", "The second item", "The third item"] {
        assert!(out.contains(&format!("<li>{item}")), "{item}: {out}");
    }
}

/// A decimal list whose first item's number is its tagged label and
/// whose second item draws its number in its body: the list numbers both,
/// and neither number is lost or written twice.
#[test]
fn test_a_number_drawn_in_a_later_items_body_is_its_marker() {
    use crate::structure::ListNumbering;
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let run = |text: &str, x: f32, y: f32, w: f32, role: StructRole, block: u32| {
        let mut s = make_span(text, x, y, 11.0, FontWeight::Normal);
        s.span.bbox.width = w;
        s.struct_role = Some(role);
        s.block_id = Some(block);
        s.list_numbering = Some(ListNumbering::Decimal);
        s
    };
    let spans = vec![
        run("1.", 70.0, 600.0, 9.0, StructRole::ListItemLabel, 1),
        run("The first item", 88.0, 600.0, 70.0, StructRole::ListItemBody, 2),
        run("2. ", 70.0, 580.0, 12.0, StructRole::ListItemBody, 3),
        run("The second item", 88.0, 580.0, 75.0, StructRole::ListItemBody, 3),
    ];
    let out = converter.convert(&spans, &config).unwrap();
    assert!(!out.contains("list-style-type: none"), "{out}");
    assert!(out.contains("<li>The first item</li>"), "{out}");
    assert!(out.contains("<li>The second item</li>"), "{out}");
}

/// A heading's word drawn in two abutting runs (`How` + `’s the plan …`),
/// the second not a heading on its own: the rest of the heading's line
/// joins it with no space where the runs touch.
#[test]
fn test_the_rest_of_a_headings_line_joins_where_the_runs_touch() {
    let converter = HtmlOutputConverter::new();
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;
    let run = |text: &str, x: f32, y: f32, w: f32, fs: f32, weight: FontWeight| {
        let mut s = make_span(text, x, y, fs, weight);
        s.span.bbox.width = w;
        s
    };
    let mut spans = vec![
        run("How", 90.0, 672.4, 28.33, 15.0, FontWeight::Bold),
        run(
            "\u{2019}s the plan for this Release",
            118.33,
            672.4,
            180.0,
            15.0,
            FontWeight::Bold,
        ),
    ];
    for k in 0..6 {
        spans.push(run(
            "Body text of the page runs on in its own size across the line here.",
            90.0,
            650.0 - 14.0 * k as f32,
            400.0,
            12.0,
            FontWeight::Normal,
        ));
    }
    let out = converter.convert(&spans, &config).unwrap();
    assert!(out.contains("How\u{2019}s the plan for this Release"), "{out}");
}

/// A preformatted block keeps its lines as drawn: a line of code ending
/// in a hyphen is not joined to the next, while prose outside the block
/// still is.
#[test]
fn test_a_code_line_ending_in_a_hyphen_is_not_joined_to_the_next() {
    let handler = HyphenationHandler::new();
    let html = "<pre><code>(stamp (get-day-\ncount))</code></pre>\n";
    assert_eq!(outside_preformatted(html, |t| handler.process_text(t)), html);
    let joined =
        outside_preformatted("<p>The govern-\nment</p>\n<pre><code>a-\nb</code></pre>\n", |t| {
            handler.process_text(t)
        });
    assert!(joined.contains("<pre><code>a-\nb</code></pre>"), "{joined}");
    // A block left open keeps its lines to the end.
    let open = "<p>Text</p>\n<pre><code>(get-day-\ncount))\n";
    assert_eq!(outside_preformatted(open, |t| handler.process_text(t)), open);
}

/// A digit raised more than half its size between two letters, each
/// run set on from where the last one's advance ends: one word, no
/// space either side of the script.
#[test]
fn test_a_script_raised_high_between_two_letters_takes_no_space() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let run = |text: &str, x: f32, y: f32, w: f32, fs: f32| {
        let mut s = make_span(text, x, y, fs, FontWeight::Normal);
        s.span.bbox.width = w;
        s
    };
    let spans = vec![
        run("the shared X", 410.9, 672.66, 64.96, 10.0),
        run("2", 475.86, 677.84, 4.17, 7.5),
        run("Y-link is in use", 480.03, 672.66, 60.0, 10.0),
    ];
    let out = converter.convert(&spans, &config).unwrap();
    for spaced in ["X <sup>", "</sup> Y", "X 2", "2 Y"] {
        assert!(!out.contains(spaced), "{spaced:?}: {out}");
    }
}

/// Ideograph labels a line apart: joined with nothing where the second
/// starts back at or before the first one's end, as a wrap does; set
/// further along, it is a word of its own.
#[test]
fn test_ideograph_lines_join_bare_only_where_they_wrap() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let run = |text: &str, x: f32, y: f32| {
        let mut s = make_span(text, x, y, 10.0, FontWeight::Normal);
        s.span.bbox.width = 20.0;
        s.block_id = Some(1);
        s
    };
    let wrap = vec![
        run("\u{5206}\u{4eab}", 100.0, 300.0),
        run("\u{5341}\u{5206}", 100.0, 288.0),
    ];
    let out = converter.convert(&wrap, &config).unwrap();
    assert!(out.contains("\u{4eab}\u{5341}"), "a wrap joins bare: {out}");
    let apart = vec![
        run("\u{5206}\u{4eab}", 100.0, 300.0),
        run("\u{5341}\u{5206}", 200.0, 288.0),
    ];
    let out = converter.convert(&apart, &config).unwrap();
    assert!(!out.contains("\u{4eab}\u{5341}"), "labels far apart: {out}");
}

/// In a code block a run set back over the one before it is a word of
/// its own: `TITLE,` then `2000` drawn starting inside it.
#[test]
fn test_a_code_run_set_back_over_the_last_is_a_word_of_its_own() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let run = |text: &str, x: f32| {
        let mut s = make_span(text, x, 300.0, 10.0, FontWeight::Normal);
        s.span.bbox.width = 6.0 * text.chars().count() as f32;
        s.span.is_monospace = true;
        s
    };
    let spans = vec![run("TITLE,", 100.0), run("2000", 130.0)];
    let out = converter.convert(&spans, &config).unwrap();
    assert!(!out.contains("TITLE,2000"), "{out}");
}

/// A right-to-left item drawn one zero-width letter per run, with its
/// word space as a run of its own: the letters join, the space stands.
#[test]
fn test_a_tagged_list_items_right_to_left_letters_join_and_words_part() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let run = |text: &str, x: f32, w: f32| {
        let mut s = make_span(text, x, 100.0, 12.0, FontWeight::Normal);
        s.span.bbox.width = w;
        s.struct_role = Some(StructRole::ListItemBody);
        s.block_id = Some(1);
        s
    };
    let spans = vec![
        run("\u{0642}", 230.0, 0.0),
        run("\u{0647}", 222.0, 0.0),
        run("\u{0648}\u{0629}", 210.0, 0.0),
        run(" ", 200.0, 3.4),
        run("\u{0645}\u{0642}\u{0637}\u{0631}\u{0629}", 160.0, 36.0),
    ];
    let out = converter.convert(&spans, &config).unwrap();
    assert!(out.contains("\u{0642}\u{0647}\u{0648}\u{0629} \u{0645}"), "got: {out}");
}

/// A marker-shaped run inside a tagged item (an author's initial) is
/// the item's text, not a label.
#[test]
fn test_an_initial_inside_a_tagged_item_is_kept() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let run = |text: &str, x: f32, w: f32, role: StructRole| {
        let mut s = make_span(text, x, 100.0, 12.0, FontWeight::Normal);
        s.span.bbox.width = w;
        s.struct_role = Some(role);
        s.block_id = Some(1);
        s
    };
    let spans = vec![
        run("1)", 0.0, 10.0, StructRole::ListItemLabel),
        run("A.", 14.0, 10.0, StructRole::ListItemBody),
        run("G. Palmer, Chemical Exchange", 28.0, 150.0, StructRole::ListItemBody),
    ];
    let out = converter.convert(&spans, &config).unwrap();
    assert!(out.contains("A. G. Palmer"), "got: {out}");
}

/// Two tagged headings are two headings, however they read: a heading
/// run ends with its structure element, as markdown's lines do, and a
/// tagged heading is the document's own (§14.8.4). A heading found only by
/// its size whose text reads as body copy (an arXiv stamp) is a paragraph,
/// the check markdown makes on untagged documents.
#[test]
fn test_heading_runs_end_with_their_element_and_size_headings_are_checked() {
    let converter = HtmlOutputConverter::new();
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;
    let mut body = make_span(
        "You can't take a berth if your boat is moored at the outer wharf all season. If you meet these terms, mark this box here.",
        0.0,
        100.0,
        10.0,
        FontWeight::Normal,
    );
    body.struct_role = Some(StructRole::Heading(2));
    body.block_id = Some(1);
    let mut title =
        make_span("Part I Keepers Who Tended the Lamps", 0.0, 60.0, 10.0, FontWeight::Bold);
    title.struct_role = Some(StructRole::Heading(2));
    title.block_id = Some(2);
    let out = converter.convert(&[body, title], &config).unwrap();
    assert!(out.contains("<h2>Part I Keepers Who Tended the Lamps</h2>"), "got: {out}");
    // Two elements on one line are one heading.
    let mut form = make_span("Chart", 0.0, 700.0, 10.0, FontWeight::Bold);
    form.struct_role = Some(StructRole::Heading(1));
    form.block_id = Some(1);
    let mut number = make_span("1040", 60.0, 700.0, 10.0, FontWeight::Bold);
    number.struct_role = Some(StructRole::Heading(1));
    number.block_id = Some(2);
    let out = converter.convert(&[form, number], &config).unwrap();
    assert!(out.contains("<h1>Chart 1040</h1>"), "got: {out}");
    assert!(!out.contains("mark this box here. Part I"), "two headings merged: {out}");

    let stamp =
        make_span("arXiv:0000.00000v1 [cs.XX] 1 Jan 2000", 0.0, 700.0, 20.0, FontWeight::Normal);
    let prose: Vec<_> = (0..4)
        .map(|k| {
            make_span(
                "Ordinary body text set at the body size of the page.",
                0.0,
                600.0 - 14.0 * k as f32,
                10.0,
                FontWeight::Normal,
            )
        })
        .collect();
    let mut spans = vec![stamp];
    spans.extend(prose);
    let out = converter.convert(&spans, &config).unwrap();
    assert!(!out.contains("<h1>arXiv"), "got: {out}");
    assert!(out.contains("arXiv:0000.00000v1"), "got: {out}");
}

#[test]
fn test_bullet_spans_emit_unordered_list() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![
        make_span("• First item", 0.0, 100.0, 12.0, FontWeight::Normal),
        make_span("• Second item", 0.0, 80.0, 12.0, FontWeight::Normal),
    ];
    let out = converter.convert(&spans, &config).unwrap();
    assert!(out.contains("<ul>"), "got: {out}");
    assert!(out.contains("<li>First item</li>"), "got: {out}");
    assert!(out.contains("<li>Second item</li>"), "got: {out}");
    assert!(out.contains("</ul>"), "got: {out}");
    assert!(!out.contains("<p>• "), "bullet must not survive as a paragraph: {out}");
}

#[test]
fn test_link_span_emits_anchor_but_rejects_active_content() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();

    let mut safe = make_span("docs", 0.0, 100.0, 12.0, FontWeight::Normal);
    safe.link_uri = Some(std::sync::Arc::from("https://example.com"));
    let out = converter.convert(&[safe], &config).unwrap();
    assert!(out.contains("<a href=\"https://example.com\""), "safe link missing: {out}");
    assert!(out.contains(">docs</a>"), "anchor text missing: {out}");

    let mut evil = make_span("click", 0.0, 100.0, 12.0, FontWeight::Normal);
    evil.link_uri = Some(std::sync::Arc::from("javascript:alert(1)"));
    let out = converter.convert(&[evil], &config).unwrap();
    assert!(!out.contains("<a "), "javascript: link must not produce an anchor: {out}");
    assert!(!out.contains("javascript:"), "javascript: scheme must not appear: {out}");
    assert!(out.contains("click"), "anchor text must survive: {out}");
}

#[test]
fn test_heading_keeps_its_link() {
    let converter = HtmlOutputConverter::new();
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;
    let mut span = make_span("Chapter one", 0.0, 100.0, 12.0, FontWeight::Normal);
    span.struct_role = Some(StructRole::Heading(2));
    span.link_uri = Some(std::sync::Arc::from("https://example.com/one"));
    let out = converter.convert(&[span], &config).unwrap();
    assert!(
        out.contains(
            "<h2><a href=\"https://example.com/one\" rel=\"noopener noreferrer\">Chapter one</a></h2>"
        ),
        "{out}"
    );
}

#[test]
fn test_check_box_span_emits_a_check_box_in_its_state() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    for (on, want) in [
        (true, "<input type=\"checkbox\" disabled checked>"),
        (false, "<input type=\"checkbox\" disabled>"),
    ] {
        let mut span =
            make_span(if on { "[x]" } else { "[ ]" }, 0.0, 100.0, 12.0, FontWeight::Normal);
        span.check_box = Some(on);
        let out = converter.convert(&[span], &config).unwrap();
        assert!(out.contains(want) && !out.contains('['), "{out}");
    }
    // The same text on a span that is not a check box stays text.
    let plain = make_span("[x]", 0.0, 100.0, 12.0, FontWeight::Normal);
    let out = converter.convert(&[plain], &config).unwrap();
    assert!(out.contains("[x]") && !out.contains("<input"), "{out}");
}

#[test]
fn test_ordered_marker_spans_emit_ordered_list() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![
        make_span("1. Alpha", 0.0, 100.0, 12.0, FontWeight::Normal),
        make_span("2. Beta", 0.0, 80.0, 12.0, FontWeight::Normal),
    ];
    let out = converter.convert(&spans, &config).unwrap();
    assert!(out.contains("<ol>"), "got: {out}");
    assert!(out.contains("<li>Alpha</li>"), "got: {out}");
    assert!(out.contains("<li>Beta</li>"), "got: {out}");
    assert!(out.contains("</ol>"), "got: {out}");
}
/// A word set a little larger than the text after it on its line is a
/// run-in label, and the space the file draws after it stays: it is the
/// only word boundary there when the next run starts inside that space.
#[test]
fn test_a_run_in_label_keeps_the_space_drawn_after_it() {
    let converter = HtmlOutputConverter::new();
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;
    config.output.document_body_font_size = Some(12.0);
    let mut spans = vec![
        make_span("LABEL ", 72.0, 700.0, 18.0, FontWeight::Bold),
        make_span("body words follow it ", 72.0, 700.0, 12.0, FontWeight::Normal),
        make_span("and more body words go on here", 72.0, 680.0, 12.0, FontWeight::Normal),
    ];
    spans[0].span.bbox.width = 60.0;
    spans[1].span.bbox.x = 131.0;
    spans[1].span.bbox.width = 150.0;
    let html = converter.convert(&spans, &config).unwrap();
    assert!(html.contains("<strong>LABEL</strong> body words"), "{html}");
}

/// A numbered label at the body's size with body text after it on its
/// line is a run-in label, as in markdown: the text after it does not
/// join it into a heading, and the next numbered line is not merged in.
#[test]
fn test_body_text_after_a_numbered_label_at_the_body_size_makes_no_heading() {
    let converter = HtmlOutputConverter::new();
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;
    let mut spans = vec![
        make_span("2.1 Kind", 53.0, 678.65, 10.45, FontWeight::Bold),
        make_span("Sealed Nickel Spare Cell Pack", 101.4, 678.65, 10.45, FontWeight::Normal),
        make_span("2.2 Make", 53.0, 661.61, 10.45, FontWeight::Bold),
        make_span("SNC-401525", 101.4, 661.61, 10.45, FontWeight::Normal),
    ];
    spans[0].span.bbox.width = 37.9;
    spans[1].span.bbox.width = 145.3;
    spans[2].span.bbox.width = 37.9;
    for (i, s) in spans.iter_mut().enumerate() {
        s.span.sequence = i;
    }
    let html = converter.convert(&spans, &config).unwrap();
    assert!(!html.contains("<h"), "no heading: {html}");
    assert!(html.contains("<strong>2.1 Kind</strong>"), "{html}");
    assert!(!html.contains("Pack 2.2"), "the items stay apart: {html}");
}

/// A bold first line rejoins the heading its last word wrapped into.
#[test]
fn test_a_bold_first_line_rejoins_its_wrapped_heading() {
    let html = "<p><strong>2.3 Optimization with approximate dynamic programming for</strong></p>\n<h4>decisions</h4>\n<p>Body.</p>\n";
    assert_eq!(
        join_bold_line_into_wrapped_heading(html),
        "<h4>2.3 Optimization with approximate dynamic programming for decisions</h4>\n<p>Body.</p>\n"
    );
    assert_eq!(
        join_bold_line_into_wrapped_heading(
            "<p><strong>PART 1—RULES OF PRACTICE IN</strong></p>\n<h3>PATENT CASES</h3>\n"
        ),
        "<h3>PART 1—RULES OF PRACTICE IN PATENT CASES</h3>\n"
    );
    let kept = "<p><strong>Note well.</strong></p>\n<h4>Results</h4>\n";
    assert_eq!(join_bold_line_into_wrapped_heading(kept), kept);
}

/// A list item's line closed at a soft hyphen loses the hyphen, and the
/// join that follows reads the shortened item: the item is written whole.
#[test]
fn test_a_list_items_soft_hyphen_wrap_is_closed_and_the_item_written() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![
        make_span(
            "\u{2022} A list item that wraps a hy\u{00AD}",
            50.0,
            100.0,
            12.0,
            FontWeight::Normal,
        ),
        make_span("phenated word", 50.0, 86.0, 12.0, FontWeight::Normal),
    ];
    let out = converter.convert(&spans, &config).unwrap();
    assert!(out.contains("<li>"), "{out}");
    assert!(out.contains("hyphenated word"), "the wrap was not closed whole: {out}");
}

/// A heading's wrapped last word, too short to be a heading alone,
/// stays in the heading.
#[test]
fn test_a_headings_short_wrapped_line_stays_in_the_heading() {
    // A small-print page: a one-word line is no heading there on its own.
    let converter = HtmlOutputConverter::new();
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;
    config.output.document_body_font_size = Some(8.0);
    let mut spans = vec![
        make_span("PART 1—RULES OF GENERAL", 150.0, 576.0, 10.0, FontWeight::Bold),
        make_span("APPLICABILITY", 150.0, 564.0, 10.0, FontWeight::Bold),
    ];
    for i in 0..40 {
        spans.push(make_span(
            "Body text of the part runs on and on.",
            150.0,
            540.0 - i as f32 * 9.0,
            8.0,
            FontWeight::Normal,
        ));
    }
    let out = converter.convert(&spans, &config).unwrap();
    assert!(out.contains("PART 1—RULES OF GENERAL APPLICABILITY</h"), "{out}");
}

/// A list item's line wrapped between two letters of a script that
/// writes no spaces joins with nothing, as a paragraph's does; a Latin
/// item's wrapped line joins with a space.
#[test]
fn test_a_list_items_line_wrapped_in_chinese_joins_without_a_space() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![
        make_span("\u{2022} 打新基金重仓个股：首", 50.0, 100.0, 12.0, FontWeight::Normal),
        make_span("先我们在持仓中也发现了", 62.0, 86.0, 12.0, FontWeight::Normal),
        make_span("\u{2022} A first item that", 50.0, 60.0, 12.0, FontWeight::Normal),
        make_span("wraps onto a line", 62.0, 46.0, 12.0, FontWeight::Normal),
    ];
    let out = converter.convert(&spans, &config).unwrap();
    assert!(out.contains("首先我们"), "a space was put inside the word: {out}");
    assert!(out.contains("that wraps onto"), "the Latin item's words ran together: {out}");
}

/// A numbered item's wrapped line stays in the item. Untagged items
/// ended at their first line and the rest became a paragraph after the
/// list: `<li>B. Rowan et al.,</li></ol><p>"Lamp field notes," …`.
#[test]
fn test_a_list_items_wrapped_line_stays_in_the_item() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![
        make_span("113. B. Rowan et al.,", 50.0, 100.0, 12.0, FontWeight::Normal),
        make_span("Lamp field notes, Quay Press", 62.0, 86.0, 12.0, FontWeight::Normal),
        make_span("114. A. Second et al.", 50.0, 72.0, 12.0, FontWeight::Normal),
        make_span("A paragraph after the list.", 50.0, 30.0, 12.0, FontWeight::Normal),
    ];
    let out = converter.convert(&spans, &config).unwrap();
    assert!(
        out.contains("<li>B. Rowan et al., Lamp field notes, Quay Press</li>"),
        "the wrapped line left the item: {out}"
    );
    assert!(out.contains("<li>A. Second et al.</li>"), "{out}");
    // **The control.** A paragraph a gap below the list is not an item.
    assert!(out.contains("<p>A paragraph after the list.</p>"), "{out}");
}

/// What follows a short last line is not the item's: an indented
/// paragraph under a bullet stays a paragraph, and a number that only
/// continues an item keeps its digits.
#[test]
fn test_a_bullet_run_takes_the_text_on_its_line() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let mut bullet = make_span("\u{25CF}", 222.0, 401.0, 6.0, FontWeight::Normal);
    bullet.span.bbox.width = 3.6;
    let spans = vec![
        make_span("Include on lines 2 through 5:", 222.0, 412.0, 10.0, FontWeight::Normal),
        bullet,
        make_span(" Any deductions you are taking", 228.4, 400.0, 10.0, FontWeight::Normal),
    ];
    let out = converter.convert(&spans, &config).unwrap();
    assert!(out.contains("<li>Any deductions you are taking</li>"), "{out}");
}

#[test]
fn test_a_list_item_does_not_absorb_what_follows_its_last_line() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    // A full line of text above sets the measure.
    let mut above =
        make_span("The measure of the column is this wide.", 43.0, 130.0, 12.0, FontWeight::Normal);
    above.span.bbox.width = 300.0;
    let spans = vec![
        above,
        make_span("\u{2022} Short item.", 43.0, 100.0, 12.0, FontWeight::Normal),
        make_span("Your deduction is increased", 54.0, 86.0, 12.0, FontWeight::Normal),
    ];
    let out = converter.convert(&spans, &config).unwrap();
    assert!(out.contains("<li>Short item.</li>"), "{out}");
    assert!(out.contains("<p>Your deduction is increased</p>"), "{out}");

    let spans = vec![
        make_span(
            "1. The force is k = 500. Each run of the model",
            50.0,
            100.0,
            12.0,
            FontWeight::Normal,
        ),
        make_span("500. Each run stops", 50.0 + 46.0 * 6.0, 100.0, 12.0, FontWeight::Normal),
    ];
    let out = converter.convert(&spans, &config).unwrap();
    assert!(out.contains("500. Each run stops"), "the digits were taken for a marker: {out}");

    // An item that has wrapped at its own pitch and column ends where a
    // line comes indented after a wider gap: that is a new paragraph.
    let line = |t: &str, x: f32, y: f32, w: f32| {
        let mut sp = make_span(t, x, y, 10.0, FontWeight::Normal);
        sp.span.bbox.width = w;
        sp
    };
    let spans = vec![
        line("\u{2022} You're a monthly schedule depositor making a", 36.0, 500.0, 218.0),
        line("payment in accordance with the accuracy of deposits", 36.0, 489.3, 242.0),
        line("rule. See section 11 of Pub. 15 for details. In this case,", 36.0, 478.6, 246.0),
        line("the amount of your payment may be $2,500 or more.", 36.0, 467.9, 236.0),
        line("Otherwise, you must make deposits by electronic funds", 46.0, 453.2, 251.0),
        line("transfer. See section 11 of Pub. 15 for deposit", 36.0, 442.5, 209.0),
    ];
    let out = converter.convert(&spans, &config).unwrap();
    assert!(out.contains("$2,500 or more.</li>"), "{out}");
    assert!(out.contains("<p>Otherwise, you must"), "{out}");

    // A last bare marker before a paragraph keeps its number: the text
    // after it on its line is a paragraph (a numbered heading `6.` +
    // `Conclusions` reads the same), so the number joins that.
    let mut marker = make_span("17. ", 50.0, 86.0, 12.0, FontWeight::Normal);
    marker.span.bbox.width = 10.0;
    let spans = vec![
        make_span("16. Pierre at his house", 50.0, 100.0, 12.0, FontWeight::Normal),
        marker.clone(),
        make_span("Countess Rostova 30", 62.0, 86.0, 12.0, FontWeight::Normal),
    ];
    let out = converter.convert(&spans, &config).unwrap();
    assert!(out.contains("<p>17. Countess Rostova 30</p>"), "{out}");
    let mut last = marker;
    last.span.bbox.y = 60.0;
    let spans = vec![
        make_span("16. Pierre at his house", 50.0, 100.0, 12.0, FontWeight::Normal),
        last,
        make_span("Countess Rostova 30", 50.0, 30.0, 12.0, FontWeight::Normal),
    ];
    let out = converter.convert(&spans, &config).unwrap();
    assert!(out.contains("17."), "the last marker was dropped: {out}");

    // A run-in head that opens a paragraph with an indented first line:
    // the paragraph's next line, back at the margin, is still its text.
    let mut body = make_span(
        "1) Prompt Engineering: Prompt engineering is the most",
        58.9,
        100.0,
        10.0,
        FontWeight::Normal,
    );
    body.span.bbox.width = 241.0;
    let mut next =
        make_span("direct and lightweight approach", 49.0, 88.0, 10.0, FontWeight::Normal);
    next.span.bbox.width = 251.0;
    let out = converter.convert(&[body, next], &config).unwrap();
    assert!(out.contains("the most direct and lightweight approach</li>"), "{out}");

    // A title and its author in another face, a narrow space apart.
    let mut title = make_span("1. Becoming", 150.0, 100.0, 6.7, FontWeight::Bold);
    title.span.bbox.width = 35.8;
    title.span.font_name = "StRyde-Bold".to_string();
    let mut author = make_span("Michelle Obama", 186.7, 100.0, 6.4, FontWeight::Normal);
    author.span.font_name = "StRyde-Light".to_string();
    let out = converter.convert(&[title, author], &config).unwrap();
    assert!(out.contains("</strong> Michelle Obama"), "{out}");
}

/// A word hyphenated at a line end rejoins when both lines are set in
/// bold, as it does in plain text: the first line's closing `</strong>`
/// hid the hyphen from the wrap test and HTML read `es- pecially`.
#[test]
fn test_a_hyphen_wrap_rejoins_across_styled_runs() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![
        make_span("of mathematics, es-", 0.0, 100.0, 12.0, FontWeight::Bold),
        make_span("pecially algebra.", 0.0, 86.0, 12.0, FontWeight::Bold),
    ];
    let out = converter.convert(&spans, &config).unwrap();
    let text = out.replace("<strong>", "").replace("</strong>", "");
    assert!(text.contains("especially"), "the wrap was not rejoined: {out}");
    assert!(!text.contains("es- pecially"), "{out}");
}

/// A letter or roman marker beginning a line — a section number, a
/// name's initial — keeps its letters. HTML made each a list item and an
/// `<ol>` then drew it as `1.`: `I. INTRODUCTION` read `1. INTRODUCTION`
/// and `K. Kowalczyk` lost its `K.`. Numeric markers still make a list.
#[test]
fn test_letter_and_roman_markers_stay_text() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![
        make_span("I. INTRODUCTION", 0.0, 200.0, 12.0, FontWeight::Normal),
        make_span("K. Kowalczyk and E. Lokas", 0.0, 180.0, 12.0, FontWeight::Normal),
        make_span("A. Problem formulation", 0.0, 160.0, 12.0, FontWeight::Normal),
    ];
    let out = converter.convert(&spans, &config).unwrap();
    assert!(!out.contains("<ol"), "letter markers became a list: {out}");
    for kept in ["I. INTRODUCTION", "K. Kowalczyk", "A. Problem formulation"] {
        assert!(out.contains(kept), "{kept:?} lost its marker: {out}");
    }
}

#[test]
fn test_a_whitespace_only_run_emits_no_paragraph() {
    // A `( ) Tj` between two headings has text and no words; an element
    // with nothing in it is not written.
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let spans = vec![
        make_span("Before", 0.0, 100.0, 12.0, FontWeight::Normal),
        make_span(" ", 0.0, 60.0, 12.0, FontWeight::Normal),
        make_span("After", 0.0, 20.0, 12.0, FontWeight::Normal),
    ];
    let out = converter.convert(&spans, &config).unwrap();
    assert!(!out.contains("<p></p>"), "got: {out}");
    assert!(out.contains("Before") && out.contains("After"), "got: {out}");
}

#[test]
fn test_adjacent_anchors_to_one_target_are_one_anchor() {
    let html = "<p>at the <a href=\"https://a\" rel=\"x\">Lantern</a> \
                    <a href=\"https://a\" rel=\"x\">Guild</a> site</p>";
    assert_eq!(
        coalesce_adjacent_anchors(html),
        "<p>at the <a href=\"https://a\" rel=\"x\">Lantern Guild</a> site</p>"
    );
}

#[test]
fn test_adjacent_anchors_to_different_targets_stay_apart() {
    let html = "<a href=\"https://a\">one</a> <a href=\"https://b\">two</a>";
    assert_eq!(coalesce_adjacent_anchors(html), html);
}

#[test]
fn test_anchors_with_text_between_them_stay_apart() {
    let html = "<a href=\"https://a\">one</a>, <a href=\"https://a\">two</a>";
    assert_eq!(coalesce_adjacent_anchors(html), html);
}

#[test]
fn test_a_target_that_prefixes_another_is_not_its_equal() {
    let html = "<a href=\"https://a\">one</a> <a href=\"https://ab\">two</a>";
    assert_eq!(coalesce_adjacent_anchors(html), html);
}

fn opens_its_line(spans: &[&OrderedTextSpan], idx: usize) -> bool {
    InkedRuns::of(spans).opens_its_line(idx)
}

fn follows_its_bullet(spans: &[&OrderedTextSpan], idx: usize) -> bool {
    InkedRuns::of(spans).follows_its_bullet(idx)
}

fn is_a_marker_opening_a_line(spans: &[&OrderedTextSpan], idx: usize) -> bool {
    InkedRuns::of(spans).is_a_marker_opening_a_line(idx)
}

/// A run is opened by a bullet glyph that opens its line just before it,
/// whatever the bullet's size or the line's direction; not by one on
/// another line, one behind a word between, or one drawn after other
/// text on its line (a separator).
#[test]
fn test_a_run_follows_the_bullet_that_opens_its_line() {
    let bullet = make_span("\u{2022}", 72.0, 500.0, 12.0, FontWeight::Normal);
    let item = make_span("Item text", 84.0, 500.0, 12.0, FontWeight::Normal);
    assert!(follows_its_bullet(&[&bullet, &item], 1));
    assert!(!follows_its_bullet(&[&bullet, &item], 0));

    let below = make_span("Item text", 84.0, 480.0, 12.0, FontWeight::Normal);
    assert!(!follows_its_bullet(&[&bullet, &below], 1));

    // Read right to left: the item stands left of its bullet.
    let rtl = make_span("Item text", 20.0, 500.0, 12.0, FontWeight::Normal);
    assert!(follows_its_bullet(&[&bullet, &rtl], 1));

    let word = make_span("word", 78.0, 500.0, 12.0, FontWeight::Normal);
    assert!(!follows_its_bullet(&[&bullet, &word, &item], 2));

    // A separator: the bullet follows a word on its line.
    let title = make_span("Title", 20.0, 500.0, 12.0, FontWeight::Normal);
    assert!(!follows_its_bullet(&[&title, &bullet, &item], 2));

    // A 10 pt bullet raised beside a 28 pt item: their boxes' bottoms
    // lie apart by more than a third of the bullet's size, and the
    // boxes overlap.
    let small = make_span("\u{2022}", 72.0, 510.0, 10.0, FontWeight::Normal);
    let large = make_span("Item text", 92.0, 500.0, 28.0, FontWeight::Normal);
    assert!(follows_its_bullet(&[&small, &large], 1));

    // A Wingdings bullet alone is a bullet; the same code in another
    // font (a Greek letter of Symbol) is not.
    let mut dingbat = make_span("\u{F06C}", 72.0, 500.0, 12.0, FontWeight::Normal);
    dingbat.span.font_name = "Wingdings-Regular".to_string();
    assert!(follows_its_bullet(&[&dingbat, &item], 1));
    let mut greek = make_span("\u{F06C}", 72.0, 500.0, 12.0, FontWeight::Normal);
    greek.span.font_name = "Symbol".to_string();
    assert!(!follows_its_bullet(&[&greek, &item], 1));

    // A dash alone opening its line marks a second-level item.
    let dash = make_span("\u{2013}", 72.0, 500.0, 12.0, FontWeight::Normal);
    assert!(follows_its_bullet(&[&dash, &item], 1));
}

/// A dash or bullet alone opening a line, with the item after it on the
/// line, is a list's marker; one with nothing after it, a run of space,
/// a mark within a line, an opening quotation mark, a section sign and a
/// number are not.
#[test]
fn test_a_dash_or_bullet_alone_opening_a_line_is_a_marker_and_other_marks_are_not() {
    let above = make_span("Above", 72.0, 520.0, 12.0, FontWeight::Normal);
    let item = make_span("Item", 84.0, 500.0, 12.0, FontWeight::Normal);
    for marker in ["\u{2013}", "\u{2022}"] {
        let m = make_span(marker, 72.0, 500.0, 12.0, FontWeight::Normal);
        assert!(is_a_marker_opening_a_line(&[&above, &m, &item], 1));
        // Nothing after the marker on its line (a turned title's runs,
        // each a line of its own): no marker.
        let below = make_span("Below", 72.0, 480.0, 12.0, FontWeight::Normal);
        assert!(!is_a_marker_opening_a_line(&[&above, &m, &below], 1));
        assert!(!is_a_marker_opening_a_line(&[&above, &m], 1));
    }
    for other in [" ", "\u{201C}", "\u{A7}", "(", ":", "7"] {
        let m = make_span(other, 72.0, 500.0, 12.0, FontWeight::Bold);
        assert!(!is_a_marker_opening_a_line(&[&above, &m, &item], 1), "{other:?}");
    }
    let word = make_span("Title N", 20.0, 500.0, 12.0, FontWeight::Bold);
    let dash = make_span("\u{2013}", 70.0, 500.0, 12.0, FontWeight::Bold);
    assert!(!is_a_marker_opening_a_line(&[&word, &dash, &item], 1));
}

/// Runs on one baseline are neighbours on a line only a few ems apart:
/// a run in another column is on none; a rotated run is on no page line.
#[test]
fn test_runs_share_a_line_only_as_neighbours_upright() {
    let a = make_span("Left", 72.0, 500.0, 12.0, FontWeight::Normal);
    let near = make_span("Near", 150.0, 500.0, 12.0, FontWeight::Normal);
    let far = make_span("Far", 320.0, 500.0, 12.0, FontWeight::Normal);
    assert!(share_a_line(&a.span, &near.span));
    assert!(!share_a_line(&a.span, &far.span));
    let mut turned = make_span("Turned", 150.0, 500.0, 12.0, FontWeight::Normal);
    turned.span.rotation_degrees = 90.0;
    assert!(!share_a_line(&a.span, &turned.span));
    // A bullet in the next column on the same baseline: the item still
    // opens its line, and its bullet is read with it.
    let bullet = make_span("\u{2022}", 320.0, 500.0, 12.0, FontWeight::Normal);
    let item = make_span("Item text", 332.0, 500.0, 12.0, FontWeight::Normal);
    assert!(opens_its_line(&[&a, &bullet], 1));
    assert!(follows_its_bullet(&[&a, &bullet, &item], 2));
}

/// A run opens its line when the run read before it is on another line,
/// and not when it is on the same one, whichever side it stands.
#[test]
fn test_a_run_opens_its_line_when_the_run_before_is_on_another() {
    let first = make_span("First", 72.0, 520.0, 12.0, FontWeight::Normal);
    let next = make_span("\u{2022} Next", 72.0, 500.0, 12.0, FontWeight::Normal);
    assert!(opens_its_line(&[&next], 0));
    assert!(opens_its_line(&[&first, &next], 1));
    let beside = make_span("Beside", 20.0, 500.0, 12.0, FontWeight::Normal);
    assert!(!opens_its_line(&[&beside, &next], 1));
    let blank = make_span(" ", 60.0, 500.0, 12.0, FontWeight::Normal);
    assert!(opens_its_line(&[&first, &blank, &next], 2));
}

/// A bold numbered label (10.45 pt), then a full-width colon in the
/// regular face drawn fill-and-stroke (render mode 2), then a regular
/// value: the label keeps its bold. Invented text.
#[test]
fn test_a_bold_label_reaching_the_converter_bold_stays_bold_before_a_stroked_colon() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let run = |text: &str, x: f32, width: f32, weight: FontWeight, order: usize| {
        let mut o = make_span(text, x, 661.61, 10.45, weight);
        o.span.bbox = Rect::new(x, 661.61, width, 10.45);
        o.reading_order = order;
        o
    };
    let mut colon = run("：", 97.44, 10.45, FontWeight::Normal, 1);
    colon.span.render_mode = 2;
    let spans = vec![
        run("2.2 Karem", 53.04, 44.41, FontWeight::Bold, 0),
        colon,
        run("OT", 108.0, 13.93, FontWeight::Normal, 2),
    ];
    let html = converter.convert(&spans, &config).unwrap();
    assert!(html.contains("<strong>2.2 Karem</strong>"), "the label is bold: {html}");
}

/// A numbered bold label on the heading route, then a regular full-width
/// colon and its value on the label's baseline, over body lines: the
/// label stays bold and the colon opens the value's paragraph.
#[test]
fn test_a_bold_label_on_the_heading_route_stays_bold_before_a_regular_colon() {
    let html = label_and_colon_page(FontWeight::Normal);
    assert!(
        html.contains("<strong>2.2 Karem</strong>：OT"),
        "the label's bold ends at the colon: {html}"
    );
}

/// The same line with the colon set bold, in the label's own weight: the
/// colon is the label's, inside its emphasis.
#[test]
fn test_a_colon_in_the_labels_own_weight_stays_in_the_label() {
    let html = label_and_colon_page(FontWeight::Bold);
    assert!(html.contains("2.2 Karem："), "the colon stays on the label: {html}");
    assert!(!html.contains("<strong>2.2 Karem</strong>："), "{html}");
}

fn label_and_colon_page(colon_weight: FontWeight) -> String {
    let converter = HtmlOutputConverter::new();
    let mut config = TextPipelineConfig::default();
    config.output.detect_headings = true;
    let run = |text: &str, x: f32, y: f32, width: f32, size: f32, weight, order: usize| {
        let mut o = make_span(text, x, y, size, weight);
        o.span.bbox = Rect::new(x, y, width, size);
        o.reading_order = order;
        o
    };
    let mut spans = vec![
        run("2. Qbyxe Kmlr", 53.04, 690.0, 90.0, 12.0, FontWeight::Bold, 0),
        run("2.2 Karem", 53.04, 661.61, 44.41, 10.45, FontWeight::Bold, 1),
        run("：", 97.44, 661.61, 10.45, 10.45, colon_weight, 2),
        run("OT", 108.0, 661.61, 13.93, 10.45, FontWeight::Normal, 3),
    ];
    for i in 0..6 {
        spans.push(run(
            "the river runs by the field and the light falls on the water",
            53.04,
            640.0 - 13.0 * i as f32,
            300.0,
            10.45,
            FontWeight::Normal,
            4 + i,
        ));
    }
    converter.convert(&spans, &config).unwrap()
}

/// A chart's axes: the vertical axis's `0` (8.77 pt) ends just past where
/// the horizontal axis's first tick `10` begins, 5.51 pt lower in the same
/// size, with its exponent `-3` (6.57 pt) raised on it. A run that size,
/// that far off the other's baseline, is no script of it. Invented text.
#[test]
fn test_an_origin_label_over_a_same_size_tick_is_no_script_of_it() {
    let converter = HtmlOutputConverter::new();
    let config = TextPipelineConfig::default();
    let run = |text: &str, x: f32, y: f32, width: f32, size: f32, order: usize| {
        let mut o = make_span(text, x, y, size, FontWeight::Normal);
        o.span.bbox = Rect::new(x, y, width, size);
        o.reading_order = order;
        o
    };
    let spans = vec![
        run("0", 112.64, 143.39, 4.88, 8.77, 0),
        run("10", 116.34, 137.88, 9.75, 8.77, 1),
        run("-3", 126.03, 141.11, 5.84, 6.57, 2),
        run("0.01", 178.0, 137.88, 17.07, 8.77, 3),
    ];
    let html = converter.convert(&spans, &config).unwrap();
    assert!(!html.contains("010"), "the origin is not glued to the tick: {html}");
}

#[test]
fn test_the_inked_runs_beside_each_run_are_those_a_search_finds() {
    let blank = make_span(" ", 72.0, 500.0, 12.0, FontWeight::Normal);
    let word = make_span("word", 84.0, 500.0, 12.0, FontWeight::Normal);
    for pattern in 0..64u32 {
        let spans: Vec<&OrderedTextSpan> = (0..6)
            .map(|k| if pattern >> k & 1 == 1 { &word } else { &blank })
            .collect();
        let inked = |k: &usize| pattern >> k & 1 == 1;
        let runs = InkedRuns::of(&spans);
        let before: Vec<Option<usize>> = (0..6).map(|i| (0..i).rev().find(inked)).collect();
        let after: Vec<Option<usize>> = (0..6).map(|i| (i + 1..6).find(inked)).collect();
        assert_eq!((runs.before, runs.after), (before, after), "{pattern:06b}");
    }
}

/// The text of a paragraph is kept as it grows, with where its last word ends.
#[test]
fn test_the_text_of_a_growing_paragraph_ends_at_its_last_word() {
    let mut text = super::StripsTags::new();
    let mut html = String::new();
    let mut ends = Vec::new();
    for piece in [
        "<b>one</b> ",
        " \u{3000}",
        "<em> </em>",
        " ",
        "two<br>",
        "\n",
    ] {
        html.push_str(piece);
        ends.push(text.trimmed_end_of(&html).to_string());
    }
    let italic = "one  \u{3000}<em> </em>";
    let two = "one  \u{3000}<em> </em> two";
    assert_eq!(ends, ["one", "one", italic, italic, two, two]);
}
