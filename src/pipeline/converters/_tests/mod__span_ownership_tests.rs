use super::*;
use crate::layout::TextSpan;
use crate::pipeline::ordered_span::OrderedTextSpan;
use crate::structure::table_extractor::{Table, TableCell, TableRow};

/// A box as tall as its top: its bottom edge is near 0, so a window's
/// lower edge is near 0 too, while the exact test rounds the top at 800.
/// The box is still a candidate for a line just above that top.
#[test]
fn test_a_tall_box_with_its_bottom_near_zero_reaches_a_line_at_its_top() {
    let boxes = BoxesByY::new([(-2e-5f32, 800.0f32)].into_iter());
    let (cb_y, cb_h) = (-2e-5f32, 800.0f32);
    let sy = 802.0f32;
    assert!(sy <= cb_y + cb_h + 2.0, "the exact test accepts the line");
    assert_eq!(boxes.reaching(sy - 2.0, sy + 2.0).collect::<Vec<_>>(), vec![0]);
}

/// On the small-print base a bold phrase a size up from the body is a
/// heading only where all the page's larger text is bold; where the base
/// was taken for one large line, only that line is.
#[test]
fn test_small_print_bold_tier_needs_an_all_bold_page() {
    let at = |text: &str, size: f32| {
        let mut s = span_at(text, 72.0, 700.0, 100.0);
        s.font_size = size;
        s.font_weight = crate::layout::FontWeight::Bold;
        OrderedTextSpan::new(s, 0)
    };
    let base = |bold_heads: bool| HeadingBase {
        size: 8.0,
        page_size: 10.0,
        bold_only: true,
        sparse_large: !bold_heads,
        bold_heads,
        running_head_y: None,
        title_stacks: [None; MAX_TITLE_STACKS],
    };
    let wrap = at("ERN OFFICES OF THE AGENCY,", 10.0);
    let large = at("SECTION A", 12.0);
    assert!(!base(false).admits(&wrap), "a title's wrap on a sparse-large page");
    assert!(base(false).admits(&large), "the page's one large line");
    assert!(base(true).admits(&wrap), "a bold section head on an all-bold page");
}

/// A small-print page whose larger lines are all bold but for its folio,
/// a run of figures in the book weight, is measured against the
/// document's body; a regular line of text there keeps the page's own.
#[test]
fn test_a_folio_in_the_book_weight_keeps_a_small_print_page_all_bold() {
    let at = |text: &str, y: f32, size: f32, bold: bool| {
        let mut s = span_at(text, 72.0, y, 100.0);
        s.font_size = size;
        if bold {
            s.font_weight = crate::layout::FontWeight::Bold;
        }
        OrderedTextSpan::new(s, 0)
    };
    let body: Vec<OrderedTextSpan> = (0..20)
        .map(|i| at("Body line of the small print runs on.", 690.0 - 11.0 * i as f32, 8.0, false))
        .collect();
    let base_with = |last: OrderedTextSpan| {
        let mut page = vec![
            at("Part C\u{2014}Notice of Hearing", 730.0, 10.0, true),
            at("Schedules", 719.6, 10.0, true),
            last,
        ];
        page.extend(body.iter().cloned());
        let refs: Vec<&OrderedTextSpan> = page.iter().collect();
        heading_base(&refs, true, Some(8.0))
    };
    let folio = base_with(at("22", 60.0, 10.0, false));
    assert_eq!((folio.size, folio.bold_heads), (8.0, true), "a folio");
    let note = base_with(at("A larger note", 60.0, 10.0, false));
    assert_eq!(note.size, 10.0, "a line of text");
}

/// A page's top line in two pieces at the two edges of its text block is
/// its running head; one centred title, or two columns' first lines a
/// gutter apart, is not.
#[test]
fn test_a_top_line_in_two_pieces_at_the_text_blocks_edges_is_a_running_head() {
    let at = |text: &str, x: f32, y: f32, width: f32| {
        OrderedTextSpan::new(span_at(text, x, y, width), 0)
    };
    let body = at("Body line of the small print runs on to the edge.", 132.0, 600.0, 348.0);
    let head = [
        at("Office of the Hearing Board", 132.0, 626.0, 138.0),
        at("\u{a7} 2.20", 456.0, 626.0, 24.0),
    ];
    let refs: Vec<&OrderedTextSpan> = head.iter().chain(std::iter::once(&body)).collect();
    assert_eq!(running_head_baseline(&refs), Some(626.0));
    let title = at("Part C\u{2014}Notice of Hearing", 230.0, 626.0, 140.0);
    assert_eq!(running_head_baseline(&[&title, &body]), None, "one centred title");
    let columns = [
        at("The left column opens here", 132.0, 626.0, 168.0),
        at("and the right one here", 312.0, 626.0, 168.0),
    ];
    let refs: Vec<&OrderedTextSpan> = columns.iter().chain(std::iter::once(&body)).collect();
    assert_eq!(running_head_baseline(&refs), None, "two columns' first lines");
    // A column's bold head at the top of the page and the other column's
    // first body line, a size down, are no running head.
    let mut head = at("Related Work", 132.0, 626.0, 60.0);
    head.span.font_size = 10.0;
    let mut first = at("the method we build on was first set out", 316.0, 626.0, 164.0);
    first.span.font_size = 8.0;
    let refs: Vec<&OrderedTextSpan> = vec![&head, &first, &body];
    assert_eq!(running_head_baseline(&refs), None, "a column head beside body text");
}

/// Three bold lines of one size a line pitch apart are a title stack; two
/// are a section head and its wrap, and a third line set further down is
/// a heading of its own.
#[test]
fn test_three_bold_lines_at_line_pitch_are_a_title_stack() {
    let at = |y: f32| {
        let mut s = span_at("PART 4\u{2014}RULES FOR THE HEARING", 200.0, y, 180.0);
        s.font_size = 10.0;
        s.font_weight = crate::layout::FontWeight::Bold;
        OrderedTextSpan::new(s, 0)
    };
    let three = [at(740.0), at(730.0), at(720.0)];
    let refs: Vec<&OrderedTextSpan> = three.iter().collect();
    assert_eq!(title_stacks(&refs)[0], Some((10.0, 740.0, 720.0)));
    let apart = [at(740.0), at(730.0), at(690.0)];
    let refs: Vec<&OrderedTextSpan> = apart.iter().collect();
    assert_eq!(title_stacks(&refs), [None; MAX_TITLE_STACKS]);
    // A two-line title and a head set a line and a half under it: the
    // pitch changes, so no stack.
    let head_under = [at(740.0), at(730.0), at(715.0)];
    let refs: Vec<&OrderedTextSpan> = head_under.iter().collect();
    assert_eq!(title_stacks(&refs), [None; MAX_TITLE_STACKS], "a head under a title");
    // Bold lines of two columns at one pitch do not overlap across the
    // page: no stack runs from one column into the other.
    let mut right = at(730.0);
    right.span.bbox.x = 400.0;
    let columns = [at(740.0), right, at(720.0)];
    let refs: Vec<&OrderedTextSpan> = columns.iter().collect();
    assert_eq!(title_stacks(&refs), [None; MAX_TITLE_STACKS], "two columns");
}

/// A run's inked extent leaves out the advances of its leading and
/// trailing blanks; a run without per-character widths keeps its box.
#[test]
fn test_inked_extent_trims_blank_advances() {
    let close = |got: (f32, f32), want: (f32, f32)| {
        assert!(
            (got.0 - want.0).abs() < 1e-3 && (got.1 - want.1).abs() < 1e-3,
            "{got:?} != {want:?}"
        )
    };
    let mut s = span_at("   2", 516.8, 700.0, 28.8);
    s.char_widths = vec![7.2, 7.2, 7.2, 7.2];
    close(inked_extent(&s), (516.8 + 21.6, 516.8 + 28.8));
    s.text = "2  ".to_string();
    s.char_widths = vec![7.2, 7.2, 7.2];
    s.bbox.width = 21.6;
    close(inked_extent(&s), (516.8, 516.8 + 7.2));
    let bare = span_at("   2", 516.8, 700.0, 28.8);
    close(inked_extent(&bare), (516.8, 516.8 + 28.8));
    let mut blank = span_at("   ", 516.8, 700.0, 21.6);
    blank.char_widths = vec![7.2, 7.2, 7.2];
    close(inked_extent(&blank), (516.8, 516.8 + 21.6));
}

/// A run a column away of the same size starts a new column of vertical
/// writing; a glyph set along the baseline, or ruby beside its column,
/// does not.
#[test]
fn test_a_new_vertical_column_is_told_by_its_geometry() {
    let column = |x: f32, text: &str| {
        let mut s = span_at(text, x, 600.0, 12.0);
        s.bbox.height = 120.0;
        s.font_size = 12.0;
        s.wmode = 1;
        s
    };
    // Two columns ending at one height.
    assert!(starts_vertical_column(&column(518.0, "ab"), &column(500.0, "cd")));
    // Glyphs of a vertical font set along one baseline.
    let glyph = |x: f32| {
        let mut s = span_at("M", x, 600.0, 12.0);
        s.bbox.height = 12.0;
        s.font_size = 12.0;
        s.wmode = 1;
        s
    };
    assert!(!starts_vertical_column(&glyph(100.0), &glyph(112.0)));
    // Ruby beside its column, half the size.
    let mut ruby = column(531.0, "r");
    ruby.font_size = 6.0;
    ruby.bbox.width = 6.0;
    assert!(!starts_vertical_column(&column(518.0, "ab"), &ruby));
    // Horizontal runs are never columns.
    assert!(!starts_vertical_column(
        &span_at("ab", 518.0, 600.0, 12.0),
        &span_at("cd", 500.0, 600.0, 12.0)
    ));
}

#[test]
fn test_a_superscript_after_its_host_attaches_and_a_word_does_not() {
    let mut host = span_at("x", 72.0, 700.0, 6.0);
    host.font_size = 12.0;
    let mut sup = span_at("2", 78.0 + 0.2 * 12.0, 704.0, 4.0);
    sup.font_size = 8.0;
    let mut word = span_at("next", 120.0, 700.0, 24.0);
    word.font_size = 12.0;
    let spans: Vec<OrderedTextSpan> = [host, sup, word]
        .into_iter()
        .enumerate()
        .map(|(i, s)| OrderedTextSpan::new(s, i))
        .collect();
    let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
    let attached = attached_scripts(&refs);
    assert!(attached.contains(&1) && !attached.contains(&2), "{attached:?}");
}

#[test]
fn test_a_cells_edges_are_its_css_borders_and_padding() {
    use crate::structure::{CellBox, TableBorder};
    let rules = CellBox {
        border: [
            Some(TableBorder::Solid),
            Some(TableBorder::Solid),
            Some(TableBorder::None),
            None,
        ],
        padding: [Some(2.0), Some(2.0), Some(4.0), Some(4.0)],
        border_thickness: [Some(0.5), Some(0.5), None, None],
        ..CellBox::default()
    };
    let css = super::html::cell_box_css(&rules, false);
    assert!(css.contains(&"border-top: 0.5pt solid".to_string()), "{css:?}");
    assert!(css.contains(&"border-left: none".to_string()), "{css:?}");
    assert!(!css.iter().any(|c| c.starts_with("border-right")), "{css:?}");
    assert!(css.contains(&"padding: 2pt 4pt 2pt 4pt".to_string()), "{css:?}");
    let zero = CellBox {
        border: [Some(TableBorder::Solid); 4],
        border_thickness: [Some(0.0); 4],
        ..CellBox::default()
    };
    assert_eq!(super::html::cell_box_css(&zero, false), vec!["border: none".to_string()]);
}

#[test]
fn test_a_blank_last_ruby_part_still_closes_the_ruby() {
    use crate::structure::RubyPart;
    let part = |text: &str, ruby: Option<RubyPart>| {
        let mut s = OrderedTextSpan::new(span_at(text, 0.0, 0.0, 10.0), 0);
        s.layout.ruby = ruby;
        s
    };
    let spans = [
        part("ab", Some(RubyPart::Base)),
        part("t", Some(RubyPart::Text)),
        part(" ", Some(RubyPart::Punct)),
    ];
    let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
    let out: String = (0..refs.len())
        .map(|i| ruby_markup(&refs, i, &refs[i].span.text).unwrap_or(refs[i].span.text.clone()))
        .collect();
    assert_eq!(out, "<ruby>ab<rt>t</rt></ruby> ");
}

#[test]
fn test_the_structure_breaks_a_paragraph_only_at_a_placed_elements_edge() {
    let at = |block: u32, placed: Option<u32>, inline: bool, y: f32| {
        let mut s = OrderedTextSpan::new(span_at("w", 0.0, y, 10.0), 0);
        s.block_id = Some(block);
        s.layout.placed_block = placed;
        s.layout.inline_element = inline;
        s
    };
    // Into and out of a placed element: a break.
    assert_eq!(
        tagged_paragraph_break(&at(2, Some(2), true, 700.0), &at(1, None, false, 700.0)),
        Some(true)
    );
    assert_eq!(
        tagged_paragraph_break(&at(3, None, false, 700.0), &at(2, Some(2), true, 700.0)),
        Some(true)
    );
    // Two blocks inside one placed element, or outside any: the geometry decides.
    assert_eq!(
        tagged_paragraph_break(&at(4, Some(2), false, 700.0), &at(3, Some(2), false, 700.0)),
        None
    );
    assert_eq!(
        tagged_paragraph_break(&at(4, None, false, 640.0), &at(3, None, false, 700.0)),
        None
    );
    // Two different inline elements, each starting a line: the geometry decides.
    assert_eq!(
        tagged_paragraph_break(&at(1, None, true, 640.0), &at(1, None, true, 700.0)),
        None
    );
    // Inline content of one block: no break.
    assert_eq!(
        tagged_paragraph_break(&at(1, None, true, 640.0), &at(1, None, false, 700.0)),
        Some(false)
    );
}

#[test]
fn test_the_parts_of_a_ruby_are_one_ruby_and_the_next_base_starts_another() {
    use crate::structure::RubyPart;
    let part = |text: &str, ruby: Option<RubyPart>| {
        let mut s = OrderedTextSpan::new(span_at(text, 0.0, 0.0, 10.0), 0);
        s.layout.ruby = ruby;
        s
    };
    let spans = [
        part("x ", None),
        part("ab", Some(RubyPart::Base)),
        part("(", Some(RubyPart::Punct)),
        part("t", Some(RubyPart::Text)),
        part(")", Some(RubyPart::Punct)),
        part("cd", Some(RubyPart::Base)),
        part("u", Some(RubyPart::Text)),
        part(" y", None),
    ];
    let refs: Vec<&OrderedTextSpan> = spans.iter().collect();
    let out: String = (0..refs.len())
        .map(|i| ruby_markup(&refs, i, &refs[i].span.text).unwrap_or(refs[i].span.text.clone()))
        .collect();
    assert_eq!(
        out,
        "x <ruby>ab<rp>(</rp><rt>t</rt><rp>)</rp></ruby><ruby>cd<rt>u</rt></ruby> y"
    );
    assert!(continues_ruby(refs[1], refs[3]) && !continues_ruby(refs[4], refs[5]));
    assert!(is_ruby_annotation(refs[3]) && !is_ruby_annotation(refs[1]));
}

fn span_at(text: &str, x: f32, y: f32, width: f32) -> TextSpan {
    TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect {
            x,
            y,
            width,
            height: 10.0,
        },
        font_size: 10.0,
        ..Default::default()
    }
}

/// A wrapped table heading is continued by the run under it in its own
/// column, not by another column's heading read first; a paragraph's
/// loosely set next line continues its broken line.
#[test]
fn test_a_wrap_returns_to_the_column_its_line_is_set_in() {
    let broken = span_at("Harbour-it-", 398.9, 656.7, 39.6);
    let far_left = span_at("Ledger", 120.9, 646.7, 31.1);
    let between = span_at("Fees", 268.7, 646.7, 17.8);
    let under = span_at("Quay", 409.4, 646.7, 18.7);
    let page = [broken.clone(), far_left.clone(), between, under.clone()];
    assert!(!wrap_returns_to_its_column(&broken, &far_left, page.iter()));
    assert!(wrap_returns_to_its_column(&broken, &under, page.iter()));
    // A loose paragraph line broken at a hyphen, its next line one run.
    let judg = span_at("that the judg-", 290.0, 720.0, 60.0);
    let ments = span_at("ments of the committee were fair", 72.0, 708.0, 160.0);
    let page = [judg.clone(), ments.clone()];
    assert!(wrap_returns_to_its_column(&judg, &ments, page.iter()));
    // A left column's line set a run per word, ending at the gutter on
    // `re-`; its last line `ment.` beside the right column's line.
    let words = [
        span_at("the", 72.0, 700.0, 14.0),
        span_at("harbour", 90.0, 700.0, 34.0),
        span_at("wall", 128.0, 700.0, 18.0),
        span_at("will", 150.0, 700.0, 16.0),
        span_at("slowly", 170.0, 700.0, 28.0),
        span_at("shift", 202.0, 700.0, 22.0),
        span_at("and", 228.0, 700.0, 16.0),
        span_at("then", 248.0, 700.0, 20.0),
        span_at("re-", 280.0, 700.0, 12.0),
    ];
    let ment = span_at("ment.", 72.0, 688.0, 24.0);
    let right = span_at("tide", 300.0, 688.0, 16.0);
    let page: Vec<TextSpan> = words.iter().cloned().chain([ment.clone(), right]).collect();
    assert!(wrap_returns_to_its_column(&words[8], &ment, page.iter()));
    // A right column's heading `Harbour-to-` beside a ragged left line
    // ending an em before it: the walk stops at the gutter the next row
    // shows, so the left column's next line read first does not
    // continue it.
    let left = span_at("stone quay pier", 72.0, 656.7, 216.0);
    let broken = span_at("Harbour-to-", 300.0, 656.7, 40.0);
    let left_next = span_at("ledger oar", 72.0, 646.7, 128.0);
    let under = span_at("Quay", 300.0, 646.7, 19.0);
    let page = [left.clone(), broken.clone(), left_next.clone(), under];
    assert!(!wrap_returns_to_its_column(&broken, &left_next, page.iter()));
}

/// A table whose single populated cell renders one run, plus an empty
/// placeholder cell in the lattice beside it. `bbox` covers both.
fn table_with_a_placeholder_cell() -> Table {
    let mut populated = TableCell::new("Region".to_string(), false);
    populated.bbox = Some(crate::geometry::Rect {
        x: 100.0,
        y: 700.0,
        width: 60.0,
        height: 12.0,
    });
    populated.spans = vec![span_at("Region", 102.0, 701.0, 34.0)];

    // The lattice square the detector left empty — no text was placed in it.
    let mut placeholder = TableCell::new(String::new(), false);
    placeholder.bbox = Some(crate::geometry::Rect {
        x: 160.0,
        y: 700.0,
        width: 60.0,
        height: 12.0,
    });

    let mut row = TableRow::new(false);
    row.add_cell(populated);
    row.add_cell(placeholder);

    let mut table = Table::new();
    table.add_row(row);
    table.bbox = Some(crate::geometry::Rect {
        x: 100.0,
        y: 700.0,
        width: 120.0,
        height: 12.0,
    });
    table
}

/// The loss half. A span whose origin lands in an empty lattice square is
/// rendered by no cell, so suppressing it from prose deletes it from the
/// document. The origin test said it belonged to the table; the cell's own
/// ink says otherwise, and the ink is what gets rendered.
#[test]
fn test_span_no_cell_renders_is_left_to_prose() {
    let table = table_with_a_placeholder_cell();
    let orphan = OrderedTextSpan::new(span_at("footnote", 165.0, 703.0, 40.0), 0);

    assert_eq!(
        span_in_table(&orphan, std::slice::from_ref(&table)),
        None,
        "a span sitting in an empty lattice square was suppressed from prose \
             and is rendered by nobody, so it is lost from every surface"
    );
}

/// The counter-case, and the reason the predicate cannot simply answer
/// `None`: a span the cell really does render must stay out of prose, or it
/// appears twice.
#[test]
fn test_span_a_cell_renders_is_claimed_by_it() {
    let table = table_with_a_placeholder_cell();
    let owned = OrderedTextSpan::new(span_at("Region", 102.0, 701.0, 34.0), 0);

    assert_eq!(
        span_in_table(&owned, std::slice::from_ref(&table)),
        Some(0),
        "a span the cell renders was also emitted into prose, so it appears twice"
    );
}

/// A tagged table answers from marked content, which is exact — and it
/// answers both ways, so an unclaimed span is not swept up by geometry.
#[test]
fn marked_content_decides_a_tagged_table_both_ways() {
    let mut cell = TableCell::new("Region".to_string(), false);
    cell.mcids = vec![7];
    cell.bbox = Some(crate::geometry::Rect {
        x: 100.0,
        y: 700.0,
        width: 60.0,
        height: 12.0,
    });
    let mut row = TableRow::new(false);
    row.add_cell(cell);
    let mut table = Table::new();
    table.add_row(row);
    table.bbox = Some(crate::geometry::Rect {
        x: 100.0,
        y: 700.0,
        width: 120.0,
        height: 12.0,
    });

    let mut inside = span_at("Region", 102.0, 701.0, 34.0);
    inside.mcid = Some(7);
    assert_eq!(
        span_in_table(&OrderedTextSpan::new(inside, 0), std::slice::from_ref(&table)),
        Some(0)
    );

    let mut other = span_at("caption", 102.0, 701.0, 34.0);
    other.mcid = Some(9);
    assert_eq!(
        span_in_table(&OrderedTextSpan::new(other, 0), std::slice::from_ref(&table)),
        None,
        "a span the table's marked content does not claim must reach prose, \
             even though it sits inside the table's bbox"
    );
}

/// A table carrying neither marked content nor cell spans still falls back
/// to the geometric rule, which is all there is for it.
#[test]
fn test_bare_table_still_uses_the_geometric_rule() {
    let mut table = Table::new();
    table.add_row(TableRow::new(false));
    table.bbox = Some(crate::geometry::Rect {
        x: 100.0,
        y: 700.0,
        width: 120.0,
        height: 12.0,
    });
    let inside = OrderedTextSpan::new(span_at("Region", 102.0, 701.0, 34.0), 0);
    assert_eq!(span_in_table(&inside, std::slice::from_ref(&table)), Some(0));
}

// ========================================================================
// Separator geometry for runs in a rotated writing frame
// ========================================================================

/// Build a span in a 90°-rotated writing frame on a `/Rotate 90` page.
///
/// The arguments are the *raw* `bbox` the extractor stores, which for such
/// a run is transposed: `w` is the cross-axis extent (the font size) and
/// `h` is the advance along the writing axis. `page_bbox()` is what puts
/// those back in the displayed frame.
fn rotated_span(x: f32, y: f32, w: f32, h: f32, fs: f32, text: &str) -> crate::layout::TextSpan {
    crate::layout::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, y, w, h),
        font_size: fs,
        rotation_degrees: 90.0,
        page_rotation_applied: 90,
        ..Default::default()
    }
}

/// The fusing pair: a chart's month/year axis labels drawn with
/// `Tm [0 18 -18 0]` on two text lines a `1.2 Td` step apart.
fn nov_and_07() -> (crate::layout::TextSpan, crate::layout::TextSpan) {
    (
        rotated_span(483.0, 80.0, 18.0, 34.0, 18.0, "Nov"),
        rotated_span(490.0, 72.4, 18.0, 20.0, 18.0, "07"),
    )
}

/// The premise every assertion below rests on: for a rotated run the
/// stored `bbox` is transposed, and only the displayed-frame box shows
/// the two labels on separate lines.
///
/// The content stream sets `0 18 -18 0 … Tm` and steps the year line by
/// `1.2 Td` at 18 pt — exactly the 21.6 pt this asserts. Pinning it here
/// means a change to `page_bbox` cannot silently invalidate the tests that
/// follow.
#[test]
fn test_rotated_label_pair_is_two_lines_apart_in_the_displayed_frame() {
    let (nov, year) = nov_and_07();
    // Raw boxes: the advance sits in `height`, so the line separation is
    // invisible — 7.6 pt, less than the 9 pt half-em line threshold.
    assert!(
        (nov.bbox.y - year.bbox.y - 7.6).abs() < 0.05,
        "raw boxes are {:.2} pt apart in y, expected 7.6",
        nov.bbox.y - year.bbox.y
    );
    // Displayed boxes: the advance moves to `width` and the real line
    // step appears.
    let (pn, py) = (nov.page_bbox(), year.page_bbox());
    assert!(
        (pn.y - py.y - 21.60).abs() < 0.05,
        "displayed boxes are {:.2} pt apart in y, expected the 1.2 em Td step of 21.60",
        pn.y - py.y
    );
    assert!(
        (pn.width - 34.0).abs() < 0.05 && (pn.height - 18.0).abs() < 0.05,
        "the advance belongs in width for a displayed rotated run, got {pn:?}"
    );
}

/// Two labels on separate lines of a rotated axis are stacked, and the
/// cell and paragraph renderers must separate them.
///
/// Measured against the raw `bbox` the y difference is 7.6 pt against a
/// 9 pt threshold, so the test reported "same line" and the two ran
/// together as `Nov07` — a string no consumer can split back apart.
#[test]
fn test_rotated_axis_label_stacks_above_the_year_beneath_it() {
    let (nov, year) = nov_and_07();
    assert!(
        spans_are_stacked(&nov, &year),
        "the month and the year sit on two text lines 21.6 pt apart"
    );
}

/// The counter-case, and the reason the rule cannot simply widen its
/// threshold: two labels genuinely on the *same* rotated line stay
/// unstacked. Both `07`s below share the year line at 18 pt.
#[test]
fn two_labels_on_one_rotated_line_are_not_stacked() {
    let first = rotated_span(490.0, 72.4, 18.0, 20.0, 18.0, "07");
    let second = rotated_span(552.0, 72.4, 18.0, 20.0, 18.0, "08");
    assert!(!spans_are_stacked(&first, &second), "both years sit on one line of the axis");
}

/// Along the writing axis, two labels on one rotated line that are far
/// apart must read as separated — the `07`/`08` pair above is 42 pt apart
/// in the displayed frame and must not fuse into `0708`.
#[test]
fn test_gap_along_the_rotated_writing_axis_separates() {
    let first = rotated_span(490.0, 72.4, 18.0, 20.0, 18.0, "07");
    let second = rotated_span(552.0, 72.4, 18.0, 20.0, 18.0, "08");
    assert!(
        has_horizontal_gap(&first, &second),
        "42 pt between two year labels is a gap on any axis"
    );
}

/// Adjacent glyphs of one rotated word must still join. Splitting a
/// rotated run into letters is the failure mode on the other side of this
/// fix, so it gets its own assertion: two halves of `Harbourside` set
/// back to back on the same rotated line, advance touching.
#[test]
fn adjacent_glyphs_of_a_rotated_word_do_not_separate() {
    // One displayed line is a shared `y + height` in the raw frame, with
    // the advance carried in raw `x` — the arrangement a rotated axis's
    // labels have. `Harbourside` stands for a rotated axis title, split
    // here near its midpoint.
    let first = rotated_span(104.0, 138.0, 28.0, 200.0, 28.0, "Harbour");
    // Next run begins exactly where the previous advance ended: displayed
    // x 104 + 200, same displayed y of 338.
    let second = rotated_span(304.0, 198.0, 28.0, 140.0, 28.0, "side");
    assert_eq!(
        first.page_bbox().y,
        second.page_bbox().y,
        "fixture must put both halves on one displayed line"
    );
    assert!(
        (second.page_bbox().x - (first.page_bbox().x + first.page_bbox().width)).abs() < 0.05,
        "fixture must make the second half continue the first's advance"
    );
    assert!(
        !has_horizontal_gap(&first, &second),
        "a continuing rotated run has no gap along its own axis"
    );
    assert!(
        !spans_are_stacked(&first, &second),
        "a continuing rotated run stays on its line"
    );
}

/// The unrotated control, at the identical numbers. `page_bbox()` is the
/// identity at rotation 0, so upright pages cannot move — this is the
/// guard that keeps the blast radius to rotated runs only.
#[test]
fn test_unrotated_pair_at_the_same_numbers_is_unchanged() {
    let nov = crate::layout::TextSpan {
        text: "Nov".to_string(),
        bbox: crate::geometry::Rect::new(483.0, 80.0, 18.0, 34.0),
        font_size: 18.0,
        ..Default::default()
    };
    let year = crate::layout::TextSpan {
        text: "07".to_string(),
        bbox: crate::geometry::Rect::new(490.0, 72.4, 18.0, 20.0),
        font_size: 18.0,
        ..Default::default()
    };
    assert_eq!(nov.page_bbox().x, nov.bbox.x, "rotation 0 must be identity");
    assert_eq!(nov.page_bbox().width, nov.bbox.width);
    // Upright, these overlap in x and sit 7.6 pt apart in y at 18 pt:
    // one line, no gap. That verdict is the status quo and must hold.
    assert!(!spans_are_stacked(&nov, &year));
    assert!(!has_horizontal_gap(&nov, &year));
}

// ========================================================================
// · hyphenated wrap markers
// ========================================================================

/// [`hyphenated_wrap_len`] with no in-document attestation, which is the
/// state every pre-existing case below was written against.
fn wrap(line: &str, next: &str) -> Option<WrapClose> {
    hyphenated_wrap_len(line, next, &std::collections::HashSet::new(), false)
}

/// The lowercase tail is what says a wrap happened; the marker alone does
/// not. Every case below is one `dehyphenate_line_breaks` already decides
/// for the text surface, asserted here so the two cannot drift apart.
#[test]
fn test_hyphen_before_a_lowercase_tail_is_a_wrap() {
    assert_eq!(wrap("named after Ken-", "nedy, who"), Some(WrapClose::StripMarker(1)));
    // Trailing spaces before the break are part of the line, not the marker.
    assert_eq!(wrap("named after Ken-  ", "nedy"), Some(WrapClose::StripMarker(3)));
}

#[test]
fn test_hyphen_before_a_capital_is_a_compound_and_is_kept() {
    assert_eq!(wrap("procedure, co-", "Worker relations"), None);
}

/// U+00AD is only ever a wrap, so it closes before either case — the one
/// place the two markers legitimately differ.
#[test]
fn test_soft_hyphen_closes_before_either_case() {
    assert_eq!(wrap("Cross\u{00AD}", "sectional"), Some(WrapClose::StripMarker(2)));
    assert_eq!(wrap("Cross\u{00AD}", "Sectional"), Some(WrapClose::StripMarker(2)));
}

/// The reported case, and the one that decides the whole design: a compound
/// hyphenated at its own hyphen carries **two** marks — the content hyphen
/// and the wrap marker after it. Only the marker goes.
///
/// The three possible answers were argued out in the issue:
/// `Cross-sectional` is what poppler and the rest of the panel produce and
/// what a reader means; `Cross-` + break + `sectional` is faithful to the
/// layout but unhelpful; `Crosssectional` is *"not a word in any
/// language"*. Only the first removes exactly the marker.
#[test]
fn test_content_hyphen_before_the_marker_survives_the_wrap() {
    // Two bytes for U+00AD, and nothing more — the hyphen stays.
    let line = "…information. Cross-\u{00AD}";
    let Some(WrapClose::StripMarker(len)) = wrap(line, "sectional") else {
        panic!("the wrap must close by stripping the marker");
    };
    assert_eq!(len, '\u{00AD}'.len_utf8(), "only the marker may be removed");
    assert!(
        line[..line.len() - len].ends_with("Cross-"),
        "the content hyphen must survive: {:?}",
        &line[..line.len() - len]
    );
    // The other document the issue names, same shape.
    assert_eq!(
        wrap("…analyses. Receiver-\u{00AD}", "operating"),
        Some(WrapClose::StripMarker('\u{00AD}'.len_utf8()))
    );
}

/// The marker still needs a word before it. A stray hyphen with no letter
/// ahead of it is not a compound, so a marker after it closes nothing.
#[test]
fn test_marker_after_a_bare_hyphen_is_not_a_wrap() {
    assert_eq!(wrap("see -\u{00AD}", "note"), None);
}

/// Everything that is not a wrap: a hyphen with no word before it, a line
/// that does not end on a marker at all, and an em dash.
#[test]
fn test_marker_with_no_word_before_it_is_not_a_wrap() {
    assert_eq!(wrap("see -", "note"), None);
    assert_eq!(wrap("no marker here", "continues"), None);
    assert_eq!(wrap("a dash\u{2014}", "then more"), None);
    assert_eq!(wrap("Ken-", ""), None);
}

// ------------------------------------------------------------------
// The lexical-hyphen guard. Every case below is a shape where a hyphen
// that belongs to the word was deleted.
// ------------------------------------------------------------------

/// **The document's own spelling is NOT used, and this records why.**
///
/// Every reviewer proposed the same oracle: if the
/// page writes the compound unbroken elsewhere, keep the hyphen. It is the
/// right idea and it cannot be implemented from the converter, because the
/// text reaching it has already been through span assembly, which joins
/// some wraps itself. The oracle then reads the release's own output as
/// evidence.
///
/// A paper that breaks `singular` twice is the proof. Its spans are `sin-`,
/// `gular values of`, `sin-`, `gular` — it never draws `sin-gular` — yet
/// assembly merges both pairs, so the oracle finds it attested twice and
/// turns a correct `singular` into `sin-gular`. A threshold cannot fix a
/// witness that manufactures its own testimony.
/// A span one line tall with an `x-y` token in it.
fn line_span(text: &str) -> crate::layout::TextSpan {
    crate::layout::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(0.0, 0.0, 200.0, 10.0),
        font_size: 10.0,
        ..Default::default()
    }
}

/// A run of `text` at `(x, y)`, 10 points tall.
fn run_at(text: &str, x: f32, y: f32) -> crate::layout::TextSpan {
    crate::layout::TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, y, 200.0, 10.0),
        font_size: 10.0,
        ..Default::default()
    }
}

fn divides(lines: &[crate::layout::TextSpan]) -> bool {
    document_vocabulary(std::iter::once(lines)).contains(DIVIDES_WORDS_AT_A_HYPHEN)
}

/// A word broken at a line-end hyphen that the document also draws whole
/// inside a line shows the document divides words with U+002D.
#[test]
fn test_a_word_broken_at_a_hyphen_and_drawn_whole_shows_division_at_a_hyphen() {
    let lines = [
        run_at("held at a fixed tempera-", 72.0, 700.0),
        run_at("ture for an hour; the temperature log", 72.0, 686.0),
    ];
    assert!(divides(&lines));
}

/// A compound broken at its hyphen, whose joined spelling the document
/// never draws, is no such evidence; nor is a joined word the document
/// also draws hyphenated.
#[test]
fn test_a_compound_broken_at_its_hyphen_is_no_evidence_of_division() {
    let lines = [
        run_at("keeps every panel fully self-", 72.0, 700.0),
        run_at("contained, so each one can be moved", 72.0, 686.0),
    ];
    assert!(!divides(&lines));
    let lines = [
        run_at("a co-op runs the co-op shop and the", 72.0, 700.0),
        run_at("the co-", 72.0, 686.0),
        run_at("op store sells the coop eggs too", 72.0, 672.0),
    ];
    assert!(!divides(&lines));
}

/// A hyphen drawn as a run of its own ends the word of the run before it.
#[test]
fn test_a_hyphen_drawn_as_its_own_run_ends_the_word_before_it() {
    let mut hyphen = run_at("-", 300.0, 700.0);
    hyphen.bbox = crate::geometry::Rect::new(300.0, 700.0, 3.0, 10.0);
    let lines = [
        run_at("held at a fixed tempera", 72.0, 700.0),
        hyphen,
        run_at("ture for an hour; the temperature log", 72.0, 686.0),
    ];
    assert!(divides(&lines));
}

/// A producer that draws each word as its own run still shows the word
/// whole: a run of one word between two others on its line.
#[test]
fn test_a_word_drawn_as_its_own_run_inside_a_line_counts_as_drawn_whole() {
    let word = |t: &str, x: f32, y: f32| {
        let mut r = run_at(t, x, y);
        r.bbox = crate::geometry::Rect::new(x, y, 40.0, 10.0);
        r
    };
    let lines = [
        word("fixed", 72.0, 700.0),
        word("tempera-", 120.0, 700.0),
        word("ture", 72.0, 686.0),
        word("the", 72.0, 600.0),
        word("temperature", 120.0, 600.0),
        word("log", 170.0, 600.0),
    ];
    assert!(divides(&lines));
    // The word at a line's edge may be half of a wrap, and is not taken.
    let edge = [
        word("fixed", 72.0, 700.0),
        word("tempera-", 120.0, 700.0),
        word("ture", 72.0, 686.0),
        word("the", 72.0, 600.0),
        word("temperature", 120.0, 600.0),
    ];
    assert!(!divides(&edge));
}

/// A page built so every line-end hyphen sees every run stops when the
/// page's budget is spent, and reports no division it has not found.
#[test]
fn test_a_page_that_puts_every_run_under_every_hyphen_is_bounded() {
    // Every hyphen's window, a line of 10,000 points below it, holds all
    // the runs beneath: 8,000 × 8,000 pairs without the budget.
    let mut lines: Vec<crate::layout::TextSpan> = (0..MAX_SEAM_PAGE_RUNS)
        .map(|k| {
            let mut r = run_at("ab-", k as f32, 10_000.0);
            r.font_size = 10_000.0;
            r
        })
        .collect();
    lines.extend((0..MAX_SEAM_PAGE_RUNS).map(|k| run_at("cd", k as f32, 600.0)));
    let started = crate::test_clock::thread_cpu();
    assert!(!divides(&lines));
    assert!(
        crate::test_clock::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(5)
    );
}

/// One run of megabytes under many hyphens, a run of megabytes of spaces
/// under them, and a head of megabytes are read only as far as the
/// longest half of a word.
#[test]
fn test_a_run_of_megabytes_under_many_hyphens_is_read_only_a_word_deep() {
    let huge = "a".repeat(4 << 20);
    let mut lines: Vec<crate::layout::TextSpan> =
        (0..1000).map(|k| run_at("ab-", k as f32, 700.0)).collect();
    lines.push(run_at(&huge, 0.0, 686.0));
    lines.push(run_at(&format!("{huge}-"), 0.0, 400.0));
    lines.push(run_at("cd", 0.0, 386.0));
    lines.push(run_at(&" ".repeat(4 << 20), 300.0, 686.0));
    let started = crate::test_clock::thread_cpu();
    assert!(!divides(&lines));
    // Read a word deep it takes about two seconds in a debug build; read
    // through, a run of megabytes under a thousand hyphens takes minutes.
    // The bound sits between the two, with room for a loaded machine.
    assert!(
        crate::test_clock::thread_cpu().saturating_sub(started)
            < std::time::Duration::from_secs(30)
    );
}

/// A candidate division comes back from its key as it went in, and two
/// different ones never share a key, however their bytes line up.
#[test]
fn test_a_division_candidate_is_held_in_one_key() {
    let cases = [
        ("", ""),
        ("", "tail"),
        ("head", ""),
        ("ab", "cd"),
        ("abc", "d"),
        ("a", "bcd"),
        ("\u{4}\0\0\0", "x"),
        ("wort", "\u{fc}ber"),
    ];
    let mut keys = std::collections::HashSet::new();
    for (head, tail) in cases {
        let key = division_key(head, tail);
        assert_eq!(division_of_key(&key), (head, tail));
        assert!(keys.insert(key), "{head:?} {tail:?} shares a key");
    }
}

/// A hyphenated word drawn once on each of two pages is drawn again, as
/// it is when one page draws it twice; drawn once it is not. The pages are
/// read apart and added in page order.
#[test]
fn test_a_hyphenated_word_drawn_on_two_pages_is_drawn_again() {
    let again = format!("{COMPOUND_DRAWN_AGAIN_PREFIX}well-known");
    let page = || vec![run_at("one well-known two", 0.0, 700.0)];
    let mut once = DocumentVocabulary::default();
    once.add_page(&page());
    let once = once.finish();
    assert!(once.contains("well-known") && !once.contains(&again), "{once:?}");

    let mut two_pages = DocumentVocabulary::default();
    two_pages.add_page(&page());
    two_pages.add_read_page(PageVocabulary::of(&page()));
    assert!(two_pages.finish().contains(&again));

    let mut one_page = DocumentVocabulary::default();
    one_page.add_page(&[
        run_at("one well-known two", 0.0, 700.0),
        run_at("three well-known four", 0.0, 600.0),
    ]);
    assert!(one_page.finish().contains(&again));
}

/// A document of many pages, each offering many candidate divisions,
/// keeps no more of them than the document-wide bound.
#[test]
fn test_a_documents_candidate_divisions_stay_within_their_bound() {
    // Letters only: a division's halves are alphabetic.
    let word = |mut n: usize| {
        let mut w = String::new();
        for _ in 0..4 {
            w.push(char::from(b'a' + (n % 26) as u8));
            n /= 26;
        }
        w
    };
    let mut vocabulary = DocumentVocabulary::default();
    for page in 0..64 {
        let mut lines: Vec<crate::layout::TextSpan> = Vec::new();
        for k in 0..200 {
            let y = 700.0 - 30.0 * (k % 20) as f32;
            lines.push(run_at(&format!("{}-", word(page * 1000 + k)), 0.0, y));
            lines.push(run_at(&word(500_000 + page * 1000 + k), 0.0, y - 14.0));
        }
        vocabulary.add_page(&lines);
    }
    // The pages offer more distinct pairs than the bound: it is reached
    // and not passed.
    assert_eq!(vocabulary.divisions.len(), MAX_VOCABULARY_DIVISIONS);
    assert!(vocabulary.division_bytes <= MAX_VOCABULARY_DIVISION_BYTES);
}

/// A run of spaces between the two lines does not hide the division.
#[test]
fn test_a_run_of_spaces_after_the_hyphen_does_not_hide_the_division() {
    let lines = [
        run_at("held at a fixed tempera-", 72.0, 700.0),
        run_at(" ", 280.0, 700.0),
        run_at("ture for an hour; the temperature log", 72.0, 686.0),
    ];
    assert!(divides(&lines));
}

/// Drawing order does not hide the division: the other column's line,
/// drawn between the two halves, is passed over.
#[test]
fn test_a_division_is_found_when_another_column_is_drawn_between_its_halves() {
    let lines = [
        run_at("held at a fixed tempera-", 72.0, 700.0),
        run_at("Results were stable across", 320.0, 700.0),
        run_at("ture for an hour; the temperature log", 72.0, 686.0),
    ];
    assert!(divides(&lines));
}

/// The halves must be a line apart: a run beside the hyphen, or above
/// it, is not where a wrapped word continues; nor is a capital, which
/// opens a name.
#[test]
fn test_division_evidence_needs_the_next_line_down() {
    let whole = run_at("the temperature log was kept by hand", 72.0, 600.0);
    let beside = [
        run_at("held at a fixed tempera-", 72.0, 700.0),
        run_at("ture for an hour", 300.0, 700.0),
        whole.clone(),
    ];
    assert!(!divides(&beside));
    let above = [
        run_at("held at a fixed tempera-", 72.0, 700.0),
        run_at("ture for an hour", 72.0, 714.0),
        whole.clone(),
    ];
    assert!(!divides(&above));
    let capital = [
        run_at("held at a fixed tempera-", 72.0, 700.0),
        run_at("Ture for an hour", 72.0, 686.0),
        whole,
    ];
    assert!(!divides(&capital));
}

fn drawn_mid_line(spans: &[crate::layout::TextSpan]) -> std::collections::HashSet<String> {
    let mut words = std::collections::HashSet::new();
    hyphenated_words_drawn_mid_line(spans, &mut words);
    words
}

/// A run with a width for each character: its words' glyphs 6 pt each,
/// each space `space` points wide and the one after word `wide` (counted
/// from 0) `wide_pt` points.
fn spaced_run(text: &str, space: f32, wide: usize, wide_pt: f32) -> crate::layout::TextSpan {
    let mut words = 0;
    let mut was_space = false;
    let char_widths = text
        .chars()
        .map(|c| {
            if c == ' ' {
                let w = if words == wide && !was_space {
                    wide_pt
                } else {
                    space
                };
                if !was_space {
                    words += 1;
                }
                was_space = true;
                w
            } else {
                was_space = false;
                6.0
            }
        })
        .collect();
    crate::layout::TextSpan {
        char_widths,
        ..run_at(text, 54.0, 700.0)
    }
}

/// A word between two word spaces of one run is drawn whole there, even
/// with the spaces widened to justify the line; a word just past a gap
/// wider than an em begins the line of the next column the run was
/// joined across, and is not taken for a word drawn whole. The word
/// before the gap ends its column's line, and is.
#[test]
fn test_a_word_past_a_gutter_in_a_run_is_not_a_word_drawn_whole() {
    let key = |w: &str| format!("{STANDALONE_WORD_PREFIX}{w}");
    let justified = drawn_mid_line(&[spaced_run("the linen ing the cart", 8.0, 1, 8.0)]);
    assert!(justified.contains(&key("ing")), "word spaces: {justified:?}");
    let gutter = drawn_mid_line(&[spaced_run("the linen ing the cart", 2.5, 1, 15.0)]);
    assert!(!gutter.contains(&key("ing")), "past the gutter: {gutter:?}");
    assert!(gutter.contains(&key("linen")), "before the gutter: {gutter:?}");
    assert!(gutter.contains(&key("the")), "the line's other words stay: {gutter:?}");
    let no_widths = drawn_mid_line(&[run_at("the linen ing the cart", 54.0, 700.0)]);
    assert!(no_widths.contains(&key("ing")), "no widths, no gaps read: {no_widths:?}");
}

/// The head of the next column is a seam: higher than the line that broke
/// and right of where it began. The next line of the same column is not,
/// and neither is a run further down the page.
#[test]
fn test_column_seam_is_the_head_of_the_next_column() {
    let at = |x: f32, y: f32| crate::layout::TextSpan {
        text: "words".to_string(),
        bbox: crate::geometry::Rect::new(x, y, 210.0, 10.0),
        font_size: 10.0,
        ..Default::default()
    };
    let foot = at(72.0, 100.0);
    let head = at(320.0, 700.0);
    let page = [at(72.0, 700.0), foot.clone(), head.clone(), at(320.0, 90.0)];
    assert!(column_seam(&foot, &head, 10.0, &page));
    assert!(!column_seam(&foot, &at(72.0, 86.0), 10.0, &page), "the next line below");
    assert!(!column_seam(&foot, &at(72.0, 700.0), 10.0, &page), "the top of the same column");
    assert!(!column_seam(&foot, &at(320.0, 90.0), 10.0, &page), "lower on the page");
    // A run above it in its column: `next` is not the column's head.
    let mid = at(320.0, 500.0);
    assert!(!column_seam(&foot, &mid, 10.0, &page));
    // A run below `prev` in its column: `prev` is not the column's foot.
    let not_foot = [at(72.0, 60.0)];
    assert!(!column_seam(&foot, &head, 10.0, &not_foot));
    // Past the run cap the page is not scanned and the seam stays open.
    let crowded: Vec<_> = (0..=MAX_SEAM_PAGE_RUNS)
        .map(|_| at(1000.0, 400.0))
        .collect();
    assert!(!column_seam(&foot, &head, 10.0, &crowded));
}

/// A compound the document draws with its hyphen mid-line keeps the
/// hyphen where it wraps: the document's own spelling is the oracle.
#[test]
fn test_a_compound_drawn_mid_line_keeps_its_hyphen_at_a_wrap() {
    let words = drawn_mid_line(&[
        line_span("For the sub-extremal grid, we space cells"),
        line_span("the out-of-scope case"),
    ]);
    assert_eq!(
        hyphenated_wrap_len("evolving the sub-", "extremal Q0 = 0.999", &words, false),
        Some(WrapClose::KeepHyphen)
    );
    assert_eq!(
        hyphenated_wrap_len("those are out-", "of-scope.", &words, false),
        Some(WrapClose::KeepHyphen)
    );
}

/// A wrap inside a web address keeps the address's hyphen, in plain text
/// as in Markdown; a compound the document draws as two parts of a longer
/// one keeps its hyphen where it wraps.
#[test]
fn test_a_wrap_in_an_address_or_a_drawn_longer_compound_keeps_its_hyphen() {
    let text = crate::converters::whitespace::cleanup_plain_text_with_words(
        "see https://www.example.org/guidance-regulatory-\ninformation-notes for more",
        false,
        None,
    );
    assert!(text.contains("guidance-regulatory-information-notes"), "{text}");
    let words = drawn_mid_line(&[line_span(
        "the call (store-garden-state) returns the parts of the value",
    )]);
    assert!(matches!(
        hyphenated_wrap_len("(fetch-garden-", "state)) of the store", &words, false),
        Some(WrapClose::KeepHyphen)
    ));
    let text = crate::converters::whitespace::cleanup_plain_text_with_words(
        "(fetch-garden-\nstate)) of the store",
        false,
        Some(&words),
    );
    assert!(text.contains("(fetch-garden-state))"), "{text}");
    // A syllable break with no such evidence still closes.
    assert!(matches!(
        hyphenated_wrap_len("the con-", "trollers of the line", &words, false),
        Some(WrapClose::StripMarker(_))
    ));
}

/// A word broken at a line-end hyphen whose two halves the document also
/// sets as words of their own is still one word: the halves being words
/// is no evidence the hyphen is the compound's (`every-` / `one` is
/// `everyone`). Only the compound drawn with its hyphen mid-line is.
#[test]
fn test_a_wrap_between_two_words_of_the_document_is_joined() {
    let words = drawn_mid_line(&[
        line_span("every reader has one copy and one more on every shelf"),
        line_span("the out-of-scope case"),
    ]);
    assert!(matches!(
        hyphenated_wrap_len("for every-", "one of them", &words, false),
        Some(WrapClose::StripMarker(_))
    ));
    let text = crate::converters::whitespace::cleanup_plain_text_with_words(
        "for every-\none of them",
        false,
        Some(&words),
    );
    assert_eq!(text.trim(), "for everyone of them");
}

/// After a wrap hyphen, a run a fifth smaller or more continues no word;
/// one in the line's own size, a blank run or an OCR layer's estimate
/// does.
#[test]
fn test_a_wrap_run_of_another_size_is_told() {
    let run = |text: &str, fs: f32, mode: u8| TextSpan {
        text: text.to_string(),
        font_size: fs,
        render_mode: mode,
        ..Default::default()
    };
    let none: [&TextSpan; 0] = [];
    let line = run("close at hand-", 10.0, 0);
    assert!(wrap_run_of_another_size(&line, &run("index", 7.2, 0), none));
    assert!(!wrap_run_of_another_size(&line, &run("ful of tools", 10.0, 0), none));
    assert!(!wrap_run_of_another_size(&line, &run(" ", 12.0, 0), none));
    assert!(!wrap_run_of_another_size(&run("hand-", 10.0, 3), &run("ful", 7.0, 3), none));
    // A line that ends on no hyphen is not judged.
    let unbroken = run("close at hand", 10.0, 0);
    assert!(!wrap_run_of_another_size(&unbroken, &run("index", 7.2, 0), none));
    // A lone number in the margin: the next run with ink is measured.
    let at = |text: &str, x: f32, fs: f32| TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, 700.0, 4.0 * text.len() as f32, fs),
        font_size: fs,
        ..Default::default()
    };
    let broken = at("every combi-", 110.0, 11.0);
    let number = at("1", 50.0, 7.0);
    assert!(!wrap_run_of_another_size(&broken, &number, [&at("nation", 72.0, 11.0)]));
    assert!(wrap_run_of_another_size(&broken, &number, [&at("a small note", 72.0, 7.0)]));
    // A marker inside the column is measured itself.
    let marker = at("1", 72.0, 6.0);
    assert!(wrap_run_of_another_size(&broken, &marker, [&at("a note", 76.5, 7.0)]));
}

/// A space the next run is drawn over: a short run with a real width
/// table, the next run starting inside its space. A fallback width table
/// (one advance for every glyph) or a run starting after the space is no
/// such case.
#[test]
fn test_a_trailing_space_drawn_over_is_told() {
    let run = |text: &str, x: f32, w: f32, widths: Vec<f32>| TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, 700.0, w, 10.0),
        font_size: 10.0,
        char_widths: widths,
        // The runs before the space in one subset, those after in another.
        font_name: if text.ends_with(' ') {
            "AAAAAA+Face"
        } else {
            "BBBBBB+Face"
        }
        .to_string(),
        ..Default::default()
    };
    let value = run("5k ", 110.0, 13.34, vec![5.56, 5.0, 2.78]);
    assert!(trailing_space_drawn_over(&value, &run("W", 120.56, 9.4, vec![9.4])));
    assert!(!trailing_space_drawn_over(&value, &run("W", 123.34, 9.4, vec![9.4])));
    let fallback = run("I ", 110.0, 11.0, vec![5.5, 5.5]);
    assert!(!trailing_space_drawn_over(&fallback, &run("am", 112.0, 11.0, vec![5.5, 5.5])));
    // A space widened by word spacing reaches over the next word, which
    // starts a word space past the last inked glyph: the space stands.
    let widened = run("to ", 100.0, 12.8, vec![2.78, 5.56, 4.46]);
    assert!(!trailing_space_drawn_over(
        &widened,
        &run("the", 110.5, 15.0, vec![2.78, 5.56, 5.56])
    ));
    // Drawn against the ink, the next run still takes the space back.
    assert!(trailing_space_drawn_over(
        &widened,
        &run("the", 108.5, 15.0, vec![2.78, 5.56, 5.56])
    ));
    // In the same font, an overdrawn space is that font's word boundary.
    let mut same = run("the", 108.5, 15.0, vec![2.78, 5.56, 5.56]);
    same.font_name = widened.font_name.clone();
    assert!(!trailing_space_drawn_over(&widened, &same));
    // Drawn into the previous word's letters in the same font.
    let mut into = run("the", 106.5, 15.0, vec![2.78, 5.56, 5.56]);
    into.font_name = widened.font_name.clone();
    // Drawn text keeps it: a label set against the next word.
    assert!(!trailing_space_drawn_over(&widened, &into));
    // An invisible text layer's pieces (render mode 3) are one word.
    let mut ocr_prev = widened.clone();
    ocr_prev.render_mode = 3;
    let mut ocr_next = into.clone();
    ocr_next.render_mode = 3;
    assert!(trailing_space_drawn_over(&ocr_prev, &ocr_next));
    // Drawn back over the space only, just past the last letter's ink:
    // the space the layer wrote stands, as a scanner's layer that starts
    // each word a little early over the space before it is read.
    let mut over_space = same.clone();
    over_space.render_mode = 3;
    assert!(!trailing_space_drawn_over(&ocr_prev, &over_space));
    // A word space or more past the ink, it is the next word.
    let mut next_word = run("the", 110.5, 15.0, vec![2.78, 5.56, 5.56]);
    next_word.font_name = widened.font_name.clone();
    next_word.render_mode = 3;
    assert!(!trailing_space_drawn_over(&ocr_prev, &next_word));
    // A rule of underscores after the word keeps the space.
    let mut rule = ocr_next.clone();
    rule.text = "__".to_string();
    assert!(!trailing_space_drawn_over(&ocr_prev, &rule));
    // Another face (a roman word, then an italic one) keeps the space too.
    let mut italic = run("the", 108.5, 15.0, vec![2.78, 5.56, 5.56]);
    italic.font_name = "Times-Italic".to_string();
    let mut roman = widened.clone();
    roman.font_name = "Times-Roman".to_string();
    assert!(!trailing_space_drawn_over(&roman, &italic));
}

/// A blank run under a run of ink on its line lies under it; one past
/// the run's end, or on another line, does not.
#[test]
fn test_a_blank_run_under_a_run_of_ink_lies_under_it() {
    let run = |text: &str, x: f32, y: f32, w: f32, fs: f32| TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, y, w, fs),
        font_size: fs,
        ..Default::default()
    };
    let ink = run("a step that our plan takes with little e", 97.8, 269.1, 312.7, 10.0);
    assert!(blank_run_lies_under(&ink, &run(" ", 204.1, 267.5, 2.2, 9.0), None));
    assert!(!blank_run_lies_under(&ink, &run(" ", 410.5, 269.1, 2.5, 10.0), None));
    assert!(!blank_run_lies_under(&ink, &run(" ", 204.1, 255.0, 2.2, 10.0), None));
    assert!(!blank_run_lies_under(&ink, &run("ff", 204.1, 269.1, 6.0, 10.0), None));
}

/// A blank run drawn over a line's last glyph, with nothing after it on
/// the line, is the word space at the line's end: it does not lie under
/// the run. One whose next run goes on from the ink's end does.
#[test]
fn test_a_blank_run_over_the_last_glyph_does_not_lie_under_it() {
    let run = |text: &str, x: f32, w: f32| TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, 278.8, w, 9.5),
        font_size: 9.5,
        ..Default::default()
    };
    let line = run("a task of a member on its own or in a", 107.3, 284.0);
    let blank = run(" ", 388.5, 2.4);
    assert!(!blank_run_lies_under(&line, &blank, None));
    // The next line's first run, under the line: still the word space.
    let mut below = run("(group of tasks", 123.9, 60.0);
    below.bbox.y = 268.1;
    assert!(!blank_run_lies_under(&line, &blank, Some(&below)));
    // A run going on from the ink's end on its baseline: the blank lies
    // under the word it splits (`relev` + ` ` + `ant`).
    let on = run("ant", 391.2, 11.0);
    assert!(blank_run_lies_under(&line, &blank, Some(&on)));
    // A second blank right after the ink is the word space itself: the
    // first lies under the word (one space, not two).
    let space = run(" ", 391.3, 2.4);
    assert!(blank_run_lies_under(&line, &blank, Some(&space)));
    // The next word a gap past the ink's end (a seventh of an em): the
    // blank before it is the space between the two words.
    let next_word = run("ant", 392.6, 11.0);
    assert!(!blank_run_lies_under(&line, &blank, Some(&next_word)));
    // Ink of the run itself after the blank.
    assert!(blank_run_lies_under(&line, &run(" ", 200.0, 2.4), None));
}

/// A sign after a smaller run is measured in its own size when the
/// smaller run can be its script; a sign many times larger (a brace
/// drawn across lines) is measured in the smaller run.
#[test]
fn test_a_brace_across_lines_is_measured_in_the_smaller_run() {
    let run = |text: &str, y: f32, fs: f32| TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(100.0, y, 10.0, fs),
        font_size: fs,
        ..Default::default()
    };
    // A brace drawn across lines, its baseline 18 pt over the word's.
    assert_eq!(sign_size_after(&run("form.", 566.9, 9.0), &run("}", 585.2, 108.0)), 9.0);
    // A display formula's large delimiter on its line after a subscript.
    assert_eq!(sign_size_after(&run("i", 698.0, 7.0), &run(")", 700.0, 24.0)), 24.0);
    // A subscript whose box stands 8 pt under a 36 pt delimiter's
    // baseline, drawn 2 pt higher than its box (a snap moved it): on the
    // baselines it was drawn on, one line.
    let mut snapped = run("i", 697.0, 7.0);
    snapped.snap_shift = 2.0;
    assert_eq!(sign_size_after(&snapped, &run(")", 705.0, 36.0)), 36.0);
    // A closing parenthesis after a script, a little larger.
    assert_eq!(sign_size_after(&run("n", 703.0, 7.0), &run(")", 700.0, 10.0)), 10.0);
}

/// Words joined by a slash are prose, not an address: a syllable break in
/// the last of them closes like any other, in plain text and in Markdown.
/// A host before the slash, a scheme or a root slash still marks one.
#[test]
fn test_a_wrap_in_words_joined_by_a_slash_is_closed() {
    let text = crate::converters::whitespace::cleanup_plain_text_with_words(
        "the paired input/out-\nput of the sample",
        false,
        None,
    );
    assert!(text.contains("input/output of"), "{text}");
    let words = drawn_mid_line(&[line_span("a plain line of text")]);
    assert!(matches!(
        hyphenated_wrap_len("a handheld/desk-", "top unit", &words, false),
        Some(WrapClose::StripMarker(_))
    ));
    assert!(!word_is_an_address("input/out"));
    assert!(!word_is_an_address("(input/out"));
    assert!(word_is_an_address("example.org/guidance"));
    assert!(word_is_an_address("/usr/local/share"));
    assert!(word_is_an_address("https://example"));
    assert!(word_is_an_address("src/main_loop"));
    assert!(word_is_an_address("docs/v2"));
    assert!(word_is_an_address("a/b/c"));
    assert!(!word_is_an_address("e.g./two"));
    assert!(!word_is_an_address("U.S./east"));
}

/// One mid-line sighting of a hyphenated spelling does not outweigh the
/// document drawing the word whole: a printer's slip must not turn every
/// wrap of a common word into the slip.
/// The wrap's own hyphen is the last: one inside the head stays.
#[test]
fn test_a_compound_with_a_hyphen_of_its_own_is_divided_at_its_wrap() {
    let attested: std::collections::HashSet<String> = [
        "well-in-formation".to_string(),
        "well-information".to_string(),
    ]
    .into_iter()
    .collect();
    assert!(!compound_attested_at_wrap("the well-in", "formation here", &attested));
}

#[test]
fn test_a_compound_drawn_mid_line_gives_way_to_the_word_drawn_whole() {
    let words = drawn_mid_line(&[
        line_span("the official under-standing or testimony"),
        line_span("all the information held here today"),
    ]);
    assert!(matches!(
        hyphenated_wrap_len("for the in-", "formation requested", &words, false),
        Some(WrapClose::StripMarker(_))
    ));
    let text = crate::converters::whitespace::cleanup_plain_text_with_words(
        "for the in-\nformation requested",
        false,
        Some(&words),
    );
    assert_eq!(text.trim(), "for the information requested");
}

/// **The oracle cannot vouch for itself.** Span assembly joins some
/// wraps, so a span may hold `sin-gular` that the page broke across two
/// lines (the page draws only `sin-` and `gular`). Such a
/// span is two lines tall and is no evidence; a hyphen at a span's edge is
/// none either.
#[test]
fn test_a_span_two_lines_tall_attests_nothing() {
    let joined = crate::layout::TextSpan {
        bbox: crate::geometry::Rect::new(0.0, 0.0, 200.0, 22.0),
        ..line_span("the smallest sin-gular value")
    };
    let words = drawn_mid_line(&[joined, line_span("a broken sin-"), line_span("-gular")]);
    assert!(
        words.iter().all(|w| w.starts_with(STANDALONE_WORD_PREFIX)),
        "no hyphenated word is attested: {words:?}"
    );
    assert_eq!(
        hyphenated_wrap_len("the smallest sin-", "gular value", &words, false),
        Some(WrapClose::StripMarker(1))
    );
}

/// One character before the hyphen is never a hyphenation point.
///
/// §14.8.2.2.3's break is offered *inside* a word, and there is no inside
/// after one glyph. The sweep found `G-equivariant`, `m-charges` and
/// `N-effects` all corrupted this way; the first two are the subject terms
/// of their own papers.
#[test]
fn test_single_letter_before_the_hyphen_keeps_it() {
    for (head, tail) in [
        ("the monoid of G-", "equivariant functions"),
        ("little 𝛼-fractional 𝑚-", "charges ch𝑚"),
        ("the N-", "effects of fertilization"),
    ] {
        assert_eq!(wrap(head, tail), Some(WrapClose::KeepHyphen), "{head:?} + {tail:?}");
    }
}

/// A digit before the hyphen, same reasoning.
#[test]
fn test_digit_before_the_hyphen_keeps_it() {
    assert_eq!(
        wrap("both with a two- and a 3-", "axis spectrometer"),
        Some(WrapClose::KeepHyphen)
    );
}

/// A URL's hyphens are address, not typography.
///
/// A file whose whole content is one URL had a hyphen deleted from its
/// path, so the link no longer resolved.
#[test]
fn test_url_keeps_every_hyphen() {
    assert_eq!(
        wrap("https://example.com/garden/tool-shed-", "catalogue"),
        Some(WrapClose::KeepHyphen)
    );
    assert_eq!(wrap("see www.harbour-", "gazette.example/news"), Some(WrapClose::KeepHyphen));
}

/// **The control.** A genuine line-break hyphenation must still close, or
/// the guard has simply disabled the feature the release added.
///
/// `origi-` is not a word and appears nowhere unbroken, so nothing in the
/// guard fires and the marker goes — which is the case the feature
/// exists for.
#[test]
fn test_real_wrap_still_closes_with_the_guard_in_place() {
    let attested = drawn_mid_line(&[
        line_span("the sub-extremal grid and the well-known data-driven method"),
        line_span("another sub-extremal data-driven well-known line"),
    ]);
    for (head, tail) in [
        ("the origi-", "nal document"),
        ("in-", "formation about"),
        ("classifica-", "tion of the"),
        ("Na-", "tional Library"),
    ] {
        assert_eq!(
            hyphenated_wrap_len(head, tail, &attested, false),
            Some(WrapClose::StripMarker(1)),
            "{head:?} + {tail:?} is a real hyphenation and must close"
        );
    }
}

/// A content hyphen inside a line never reaches this predicate, because
/// the line does not end there — asserted so a future caller cannot pass
/// one in and have it silently deleted.
#[test]
fn test_content_hyphen_mid_line_is_not_a_wrap() {
    assert_eq!(wrap("a state-of-the-art review", "of every"), None);
}
