use super::*;

#[test]
fn test_search_options_default() {
    let opts = SearchOptions::default();
    assert!(!opts.case_insensitive);
    assert!(!opts.literal);
    assert!(!opts.whole_word);
    assert_eq!(opts.max_results, 0);
    assert!(opts.page_range.is_none());
}

#[test]
fn test_search_options_builder() {
    let opts = SearchOptions::new()
        .with_case_insensitive(true)
        .with_literal(true)
        .with_whole_word(true)
        .with_max_results(10)
        .with_page_range(0, 5);

    assert!(opts.case_insensitive);
    assert!(opts.literal);
    assert!(opts.whole_word);
    assert_eq!(opts.max_results, 10);
    assert_eq!(opts.page_range, Some((0, 5)));
}

#[test]
fn test_build_regex_simple() {
    let opts = SearchOptions::default();
    let regex = TextSearcher::build_regex("hello", &opts).unwrap();
    assert!(regex.is_match("hello world"));
    assert!(!regex.is_match("HELLO world"));
}

#[test]
fn test_build_regex_case_insensitive() {
    let opts = SearchOptions::case_insensitive();
    let regex = TextSearcher::build_regex("hello", &opts).unwrap();
    assert!(regex.is_match("hello world"));
    assert!(regex.is_match("HELLO world"));
    assert!(regex.is_match("HeLLo world"));
}

#[test]
fn test_build_regex_literal() {
    let opts = SearchOptions::new().with_literal(true);
    let regex = TextSearcher::build_regex("a.b", &opts).unwrap();
    assert!(regex.is_match("a.b"));
    assert!(!regex.is_match("axb")); // Without literal, . would match any char
}

#[test]
fn test_build_regex_whole_word() {
    let opts = SearchOptions::new().with_whole_word(true);
    let regex = TextSearcher::build_regex("cat", &opts).unwrap();
    assert!(regex.is_match("the cat sat"));
    assert!(!regex.is_match("category"));
    assert!(!regex.is_match("concatenate"));
}

#[test]
fn test_whole_word_applies_to_every_alternative_of_a_regex() {
    let opts = SearchOptions::new().with_whole_word(true);
    let regex = TextSearcher::build_regex("cat|dog", &opts).unwrap();
    assert!(regex.is_match("a cat sat"));
    assert!(regex.is_match("a dog sat"));
    assert!(!regex.is_match("category"));
    assert!(!regex.is_match("hotdog"));
}

#[test]
fn test_build_text_with_positions() {
    let spans = vec![
        TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            past_pen: Vec::new(),
            text_rise: 0.0,
            artifact_type: None,
            text: "Hello".to_string(),
            bbox: Rect::new(0.0, 0.0, 50.0, 12.0),
            font_name: "Arial".to_string(),
            font_size: 12.0,
            font_weight: crate::layout::FontWeight::Normal,
            is_italic: false,
            is_monospace: false,
            color: crate::layout::Color {
                r: 0.0,
                g: 0.0,
                b: 0.0,
            },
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
        TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            past_pen: Vec::new(),
            text_rise: 0.0,
            artifact_type: None,
            text: "World".to_string(),
            bbox: Rect::new(55.0, 0.0, 105.0, 12.0),
            font_name: "Arial".to_string(),
            font_size: 12.0,
            font_weight: crate::layout::FontWeight::Normal,
            is_italic: false,
            is_monospace: false,
            color: crate::layout::Color {
                r: 0.0,
                g: 0.0,
                b: 0.0,
            },
            mcid: None,
            mcid_scope: None,
            sequence: 1,
            bdc_seq: 0,
            split_boundary_before: false,
            offset_semantic: false,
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
    ];

    let (text, positions) = TextSearcher::build_text_with_positions(&spans);

    assert_eq!(text, "Hello World");
    assert_eq!(positions.len(), 2);
    assert_eq!(positions[0], (0, 5, 0)); // "Hello" at 0-5
    assert_eq!(positions[1], (6, 11, 1)); // "World" at 6-11 (after space)
}

/// A run at `x` on the baseline y = 100, 12 pt high, `width` wide.
fn run(text: &str, x: f32, width: f32, offsets: Vec<f32>, widths: Vec<f32>) -> TextSpan {
    TextSpan {
        text: text.to_string(),
        bbox: Rect::new(x, 100.0, width, 12.0),
        font_size: 12.0,
        char_x_offsets: offsets,
        char_widths: widths,
        ..TextSpan::default()
    }
}

/// The overall box and the per-run boxes of the match `start..end` (byte
/// offsets into the page text) on a page of `spans`.
fn match_boxes(spans: &[TextSpan], start: usize, end: usize) -> (Rect, Vec<Rect>) {
    let (bbox, boxes, _) = measured(spans, start, end);
    (bbox, boxes)
}

/// [`match_boxes`], and whether every box was measured from glyphs.
fn measured(spans: &[TextSpan], start: usize, end: usize) -> (Rect, Vec<Rect>, bool) {
    let index = SearchPageIndex::from_spans(spans);
    TextSearcher::compute_match_bbox(start, end, &index, spans)
}

fn spans_x(r: &Rect) -> (f32, f32) {
    (r.x, r.x + r.width)
}

fn assert_spans_x(r: &Rect, left: f32, right: f32) {
    let (l, rt) = spans_x(r);
    assert!(
        (l - left).abs() < 0.001 && (rt - right).abs() < 0.001,
        "expected {left}..{right}, got {l}..{rt}"
    );
}

/// `cd` in `ab cd ef`: its glyphs stand where the run recorded them, 6 pt
/// apart, although their nominal widths are 5 — a prefix sum of the
/// widths would put `c` at 25, the origins at 28.
#[test]
fn test_a_match_box_runs_from_its_first_glyph_origin_to_its_last_glyph_advance() {
    let offsets = (0..8).map(|i| 10.0 + 6.0 * i as f32).collect();
    let spans = [run("ab cd ef", 10.0, 48.0, offsets, vec![5.0; 8])];
    let (bbox, boxes) = match_boxes(&spans, 3, 5);
    assert_spans_x(&bbox, 28.0, 40.0);
    assert_eq!(boxes.len(), 1);
    assert_spans_x(&boxes[0], 28.0, 40.0);
    assert_eq!((bbox.y, bbox.height), (100.0, 12.0), "the run's baseline and height");
}

/// A run's glyph origins five points apart from `x`.
fn origins(x: f32, n: usize) -> Vec<f32> {
    (0..n).map(|i| x + 5.0 * i as f32).collect()
}

/// Without recorded origins the nominal widths say nothing of the TJ
/// adjustments, spacing and scaling the glyphs were drawn with
/// (§9.4.4), so a box summed from them could cover other text: the run
/// keeps its whole box and the result says so.
#[test]
fn test_a_run_with_only_nominal_widths_keeps_its_box_and_says_so() {
    let spans = [run(
        "ab cd",
        0.0,
        23.0,
        Vec::new(),
        vec![5.0, 5.0, 3.0, 5.0, 5.0],
    )];
    let (bbox, _, from_glyphs) = measured(&spans, 3, 5);
    assert_spans_x(&bbox, 0.0, 23.0);
    assert!(!from_glyphs);
}

/// Match offsets are bytes; glyphs are characters. `Wert` after the
/// two-byte `ö` and `ß` is the seventh glyph, at 30.
#[test]
fn test_a_match_after_multibyte_characters_is_measured_by_character() {
    let text = "Größe Wert";
    let spans = [run(text, 0.0, 50.0, origins(0.0, 10), vec![5.0; 10])];
    let start = text.find("Wert").unwrap();
    let (bbox, _) = match_boxes(&spans, start, start + "Wert".len());
    assert_spans_x(&bbox, 30.0, 50.0);
}

/// `cd ef` across the runs `ab cd` and `ef gh`: a box for each run, each
/// covering only its matched glyphs, and their union.
#[test]
fn test_a_match_across_two_runs_has_a_box_for_the_matched_glyphs_of_each() {
    let spans = [
        run("ab cd", 0.0, 25.0, origins(0.0, 5), vec![5.0; 5]),
        run("ef gh", 40.0, 25.0, origins(40.0, 5), vec![5.0; 5]),
    ];
    let (bbox, boxes) = match_boxes(&spans, 3, 8);
    assert_eq!(boxes.len(), 2);
    assert_spans_x(&boxes[0], 15.0, 25.0);
    assert_spans_x(&boxes[1], 40.0, 50.0);
    assert_spans_x(&bbox, 15.0, 50.0);
}

/// A right-to-left run read back in logical order: its first logical
/// glyph was drawn at the right, so its recorded origins, or any sum
/// from its left edge, do not follow the text. It keeps its whole box
/// and the result says so, whether its order was settled from the
/// glyphs or turned from visual order.
#[test]
fn test_a_right_to_left_run_keeps_its_box_and_says_so() {
    let text = "\u{5e9}\u{5dc}\u{5d5}\u{5dd} \u{5e2}\u{5d5}\u{5dc}\u{5dd}";
    let visual: Vec<f32> = origins(0.0, 9).into_iter().rev().collect();
    for (offsets, visual_order) in [(visual.clone(), false), (Vec::new(), true)] {
        let mut span = run(text, 0.0, 45.0, offsets, vec![5.0; 9]);
        span.visual_order = visual_order;
        let (bbox, _, from_glyphs) = measured(&[span], 0, "\u{5e9}\u{5dc}".len());
        assert_spans_x(&bbox, 0.0, 45.0);
        assert!(!from_glyphs);
    }
}

/// A run that records no per-glyph positions keeps its whole box, and
/// the result says the box was not measured from the glyphs.
#[test]
fn test_a_run_without_glyph_positions_keeps_its_box_and_says_so() {
    let spans = [run("ab cd", 0.0, 25.0, Vec::new(), Vec::new())];
    let (bbox, _, from_glyphs) = measured(&spans, 3, 5);
    assert_spans_x(&bbox, 0.0, 25.0);
    assert!(!from_glyphs);
    let spans = [run("ab cd", 0.0, 25.0, origins(0.0, 5), vec![5.0; 5])];
    assert!(measured(&spans, 3, 5).2);
}

/// A rotated run's glyph origins do not run along the page's x, so its
/// box is the whole run's, flagged as such.
#[test]
fn test_a_rotated_run_keeps_its_box_and_says_so() {
    let mut span = run("ab cd", 0.0, 25.0, Vec::new(), vec![5.0; 5]);
    span.rotation_degrees = 90.0;
    let (bbox, _, from_glyphs) = measured(&[span], 3, 5);
    assert_spans_x(&bbox, 0.0, 25.0);
    assert!(!from_glyphs);
}

/// `TextSpan::to_chars` places each character where the search measures it.
#[test]
fn test_characters_stand_where_the_search_measures_their_glyphs() {
    let offsets = (0..8).map(|i| 10.0 + 6.0 * i as f32).collect();
    let span = run("ab cd ef", 10.0, 48.0, offsets, vec![5.0; 8]);
    let advances = span.glyph_advances().expect("measured");
    for (ch, (x, w)) in span.to_chars().iter().zip(advances) {
        assert_eq!((ch.origin_x, ch.advance_width), (x, w));
    }
}

/// The cached index holds the page's text and one box per run, not a
/// position for every character: it is kept for every page searched,
/// and per-character data would multiply its size several times.
#[test]
fn test_the_search_index_holds_no_per_character_positions() {
    let text = "word ".repeat(20_000);
    let n = text.chars().count();
    let span = run(&text, 0.0, 5.0 * n as f32, origins(0.0, n), vec![5.0; n]);
    let index = SearchPageIndex::from_spans(std::slice::from_ref(&span));
    let beyond_text = index.heap_bytes() - index.full_text.capacity();
    assert!(beyond_text < 1024, "{beyond_text} bytes beside the text");
}

/// Spans that are not the ones the index was built from (another read
/// of the page) say nothing of the index's runs: the match keeps their
/// boxes and says so.
#[test]
fn test_spans_other_than_the_indexed_ones_measure_nothing() {
    let indexed = [run("ab cd", 0.0, 25.0, origins(0.0, 5), vec![5.0; 5])];
    let other = [run("ab ce", 0.0, 25.0, origins(0.0, 5), vec![5.0; 5])];
    let index = SearchPageIndex::from_spans(&indexed);
    let (bbox, _, from_glyphs) = TextSearcher::compute_match_bbox(3, 5, &index, &other);
    assert_spans_x(&bbox, 0.0, 25.0);
    assert!(!from_glyphs);
    let (_, _, from_glyphs) = TextSearcher::compute_match_bbox(3, 5, &index, &[]);
    assert!(!from_glyphs);
}

/// A run holding a replacement text (`/ActualText`, §14.9.4) is not one
/// the extractor measured glyph by glyph: its characters stand for the
/// glyphs of a whole sequence, given positions spread evenly over them,
/// one per character that no glyph drew; a join may have given them
/// widths as well. It keeps its whole box and the result says so.
#[test]
fn test_a_run_holding_a_replacement_text_keeps_its_box_and_says_so() {
    let mut span = run("WXYZ", 0.0, 20.0, origins(0.0, 4), vec![5.0; 4]);
    span.replacement_text = true;
    let spans = [span];
    let (bbox, _, from_glyphs) = measured(&spans, 1, 2);
    assert_spans_x(&bbox, 0.0, 20.0);
    assert!(!from_glyphs);
}

/// The place of a match is found among the spans in order, not by a look at every span of
/// the page for each match.
#[test]
fn test_a_match_looks_only_at_its_spans() {
    let spans: Vec<TextSpan> = (0..500)
        .map(|n| run("ab", n as f32, 1.0, vec![n as f32, n as f32 + 0.5], vec![0.5; 2]))
        .collect();
    let index = SearchPageIndex::from_spans(&spans);
    crate::work::reset();
    for n in 0..500 {
        // The `b` of a span and the `a` of the next; the last has no next one.
        let (_, boxes, from_glyphs) =
            TextSearcher::compute_match_bbox(3 * n + 1, 3 * n + 4, &index, &spans);
        let x = n as f32;
        let mut expected = vec![(x + 0.5, x + 1.0), (x + 1.0, x + 1.5)];
        expected.truncate(500 - n);
        assert_eq!(boxes.iter().map(spans_x).collect::<Vec<_>>(), expected, "match {n}");
        assert!(from_glyphs);
    }
    assert!(crate::work::count(crate::work::Work::SpansSearched) <= 1500);
}

/// The places of a replacement text besides its box are listed for each match in it, until
/// there are too many; then the box around them stands for them.
#[test]
fn test_very_many_matches_in_a_replacement_text_share_a_box() {
    let others = [Rect::new(0.0, 0.0, 1.0, 1.0), Rect::new(5.0, 7.0, 1.0, 1.0)];
    let mut measures = Measures::new();
    assert_eq!(measures.boxes_to_list(0, &others), others);
    measures.boxes_left = 1;
    let around = [Rect::new(0.0, 0.0, 6.0, 8.0)];
    assert_eq!(measures.boxes_to_list(0, &others), around);
    assert_eq!(measures.boxes_to_list(1, &[]), []);
    assert_eq!(measures.boxes_to_list(0, &others), around);
}
