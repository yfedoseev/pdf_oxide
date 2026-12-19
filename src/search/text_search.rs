//! Text search implementation with regex support.
//!
//! Provides text search functionality that tracks positions, allowing
//! matches to be highlighted or processed with their bounding boxes.

use crate::document::PdfDocument;
use crate::error::{Error, Result};
use crate::geometry::Rect;
use crate::layout::TextSpan;
use regex::{Regex, RegexBuilder};

/// A search result with position information.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SearchResult {
    /// Page number (0-indexed) where the match was found
    pub page: usize,
    /// The matched text
    pub text: String,
    /// Bounding box of the match on the page: the union of `span_boxes`.
    pub bbox: Rect,
    /// Start index in the extracted text
    pub start_index: usize,
    /// End index in the extracted text
    pub end_index: usize,
    /// One box for each text run the match touches, in reading order: from
    /// the origin of the run's first matched glyph to the end of its last
    /// matched glyph's advance (ISO 32000-1:2008 §9.4.4), across the run
    /// box's vertical extent (its `y` and `height`). Every box lies on one
    /// line, so a match that crosses lines has a box on each.
    pub span_boxes: Vec<Rect>,
    /// Whether every box was measured from the matched glyphs' recorded
    /// positions. `false` when a run the match touches has none recorded for
    /// every glyph (its text was replaced, as by `/ActualText`, or rebuilt),
    /// holds right-to-left text, or is rotated, vertical or mirrored: that
    /// run's box is then the whole run's box, which covers more than the
    /// match.
    pub bbox_from_glyphs: bool,
}

/// Options for text search.
#[derive(Debug, Clone, Default, serde::Deserialize)]
pub struct SearchOptions {
    /// Case insensitive search
    pub case_insensitive: bool,
    /// Treat pattern as literal text (not regex)
    pub literal: bool,
    /// Match whole words only
    pub whole_word: bool,
    /// Maximum number of results (0 = unlimited)
    pub max_results: usize,
    /// Page range to search (None = all pages)
    pub page_range: Option<(usize, usize)>,
}

impl SearchOptions {
    /// Create new default search options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Enable case-insensitive search.
    pub fn case_insensitive() -> Self {
        Self {
            case_insensitive: true,
            ..Default::default()
        }
    }

    /// Set case sensitivity.
    pub fn with_case_insensitive(mut self, value: bool) -> Self {
        self.case_insensitive = value;
        self
    }

    /// Treat pattern as literal text (escape regex special characters).
    pub fn with_literal(mut self, value: bool) -> Self {
        self.literal = value;
        self
    }

    /// Match whole words only.
    pub fn with_whole_word(mut self, value: bool) -> Self {
        self.whole_word = value;
        self
    }

    /// Limit the number of results.
    pub fn with_max_results(mut self, max: usize) -> Self {
        self.max_results = max;
        self
    }

    /// Search only within a page range (inclusive).
    pub fn with_page_range(mut self, start: usize, end: usize) -> Self {
        self.page_range = Some((start, end));
        self
    }
}

/// Lightweight per-page search index: page text plus per-span bounding
/// boxes, no font names or per-character positions.
///
/// Finding a match needs only the text, so this projection is what stays
/// cached for every page across repeated `search()` calls on the same
/// document (see `PdfDocument::search_index`). The glyph positions a match
/// is measured by are read from the page's spans when a match is found.
pub(crate) struct SearchPageIndex {
    full_text: String,
    span_positions: Vec<(usize, usize, usize)>,
    span_boxes: Vec<Rect>,
}

impl SearchPageIndex {
    /// The approximate heap this index holds, for its cache's byte budget.
    pub(crate) fn heap_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.full_text.capacity()
            + self.span_positions.capacity() * std::mem::size_of::<(usize, usize, usize)>()
            + self.span_boxes.capacity() * std::mem::size_of::<Rect>()
    }

    pub(crate) fn from_spans(spans: &[TextSpan]) -> Self {
        let (full_text, span_positions) = TextSearcher::build_text_with_positions(spans);
        let span_boxes = spans.iter().map(|s| s.bbox).collect();
        Self {
            full_text,
            span_positions,
            span_boxes,
        }
    }
}

/// Each glyph's left and right edge along the span's baseline, from the
/// origins the extractor recorded for every glyph
/// ([`TextSpan::recorded_glyph_advances`]), or `None` when it did not.
///
/// Nothing less is a measurement. A prefix sum of the nominal widths leaves
/// out the TJ adjustments, spacing and scaling the glyphs were drawn with
/// (§9.4.3, §9.4.4). A right-to-left run read back in logical order has its
/// first logical glyph at its right edge, and its positions no longer follow
/// its text once the order is turned. The edges run along the page's x only
/// for an upright, horizontal, unmirrored run whose box is still in the
/// content's own frame, and only for a run with no replacement text in it. Any
/// other run is measured as a whole.
fn glyph_extents(span: &TextSpan) -> Option<Vec<(f32, f32)>> {
    let right_to_left = span.visual_order
        || span.bidi_settled
        || span.rtl_draw_logical
        || span.text.chars().any(crate::text::bidi::is_strong_rtl);
    // A replacement text (`/ActualText`, §14.9.4) stands for the glyphs of a
    // whole marked-content sequence, not each character for a glyph: the
    // positions its characters are given, spread evenly over the glyphs it
    // replaces, are ones no glyph has. The mark survives the joins that give
    // such a run widths like any other.
    if right_to_left
        || span.replacement_text
        || span.rotation_degrees != 0.0
        || span.wmode != 0
        || span.mirrored
        || span.page_rotation_applied != 0
    {
        return None;
    }
    let extents: Vec<(f32, f32)> = span
        .recorded_glyph_advances()?
        .into_iter()
        .map(|(x, w)| (x.min(x + w), x.max(x + w)))
        .collect();
    extents
        .iter()
        .all(|&(l, r)| l.is_finite() && r.is_finite())
        .then_some(extents)
}

/// Text searcher for PDF documents.
pub struct TextSearcher;

impl TextSearcher {
    /// Search for text in a PDF document.
    ///
    /// # Arguments
    ///
    /// * `doc` - The PDF document to search
    /// * `pattern` - The regex pattern to search for
    /// * `options` - Search options
    ///
    /// # Returns
    ///
    /// Vector of search results with positions.
    pub fn search(
        doc: &PdfDocument,
        pattern: &str,
        options: &SearchOptions,
    ) -> Result<Vec<SearchResult>> {
        // Build the regex pattern
        let regex = Self::build_regex(pattern, options)?;

        // Determine page range
        let page_count = doc.page_count()?;
        let (start_page, end_page) = options
            .page_range
            .unwrap_or((0, page_count.saturating_sub(1)));

        let end_page = end_page.min(page_count.saturating_sub(1));

        let mut results = Vec::new();

        for page in start_page..=end_page {
            let page_results = Self::search_page(doc, page, &regex, options)?;
            results.extend(page_results);

            // Check result limit
            if options.max_results > 0 && results.len() >= options.max_results {
                results.truncate(options.max_results);
                break;
            }
        }

        Ok(results)
    }

    /// Search for text on a specific page.
    pub fn search_page(
        doc: &PdfDocument,
        page: usize,
        regex: &Regex,
        options: &SearchOptions,
    ) -> Result<Vec<SearchResult>> {
        // Reuse the page's cached search index (page text + span boxes) if a
        // prior search() built it, instead of re-extracting the page.
        let index = doc.search_page_index(page)?;

        let mut results = Vec::new();
        // The spans the index was built from, read once a match needs its
        // glyph positions.
        let mut spans: Option<std::sync::Arc<Vec<TextSpan>>> = None;
        // Each span's glyph extents, measured once however many matches it
        // holds.
        let mut extents = std::collections::HashMap::new();

        for mat in regex.find_iter(&index.full_text) {
            let start = mat.start();
            let end = mat.end();
            let matched_text = mat.as_str().to_string();

            // Measure the match on the spans that hold it
            let spans = match &spans {
                Some(spans) => spans,
                None => spans.insert(doc.page_spans(page)?),
            };
            let (bbox, span_boxes, bbox_from_glyphs) =
                Self::compute_match_bbox_with(start, end, &index, spans, &mut extents);

            results.push(SearchResult {
                page,
                text: matched_text,
                bbox,
                start_index: start,
                end_index: end,
                span_boxes,
                bbox_from_glyphs,
            });

            // Check result limit
            if options.max_results > 0 && results.len() >= options.max_results {
                break;
            }
        }

        Ok(results)
    }

    /// Build regex from pattern and options.
    fn build_regex(pattern: &str, options: &SearchOptions) -> Result<Regex> {
        let mut pattern_str = if options.literal {
            regex::escape(pattern)
        } else {
            pattern.to_string()
        };

        if options.whole_word {
            pattern_str = format!(r"\b(?:{})\b", pattern_str);
        }

        RegexBuilder::new(&pattern_str)
            .case_insensitive(options.case_insensitive)
            .build()
            .map_err(|e| Error::InvalidPdf(format!("Invalid regex pattern: {}", e)))
    }

    /// Build concatenated text with position tracking.
    ///
    /// Returns the full text and a vector of (start_pos, end_pos, span_index)
    /// for each span.
    fn build_text_with_positions(spans: &[TextSpan]) -> (String, Vec<(usize, usize, usize)>) {
        let mut full_text = String::new();
        let mut positions = Vec::new();

        for (idx, span) in spans.iter().enumerate() {
            let start = full_text.len();
            full_text.push_str(&span.text);
            let end = full_text.len();
            positions.push((start, end, idx));

            // Add space between spans if needed
            if idx < spans.len() - 1 && !span.text.ends_with(' ') {
                full_text.push(' ');
            }
        }

        (full_text, positions)
    }

    /// The boxes of a match: one for each span it touches, the part of that
    /// span's glyphs the match covers, and their union; and whether every
    /// box was measured from glyphs rather than taken whole from its span.
    ///
    /// `spans` are the spans `index` was built from; a span that is not the
    /// one the index recorded at its place (another read of the page) is
    /// measured as a whole. Search measures through
    /// [`Self::compute_match_bbox_with`], which keeps each span's glyph
    /// extents across matches; this form is for tests.
    #[cfg(test)]
    fn compute_match_bbox(
        match_start: usize,
        match_end: usize,
        index: &SearchPageIndex,
        spans: &[TextSpan],
    ) -> (Rect, Vec<Rect>, bool) {
        Self::compute_match_bbox_with(
            match_start,
            match_end,
            index,
            spans,
            &mut std::collections::HashMap::new(),
        )
    }

    /// [`Self::compute_match_bbox`], keeping each span's glyph extents in
    /// `extents` (by the span's place in the index) for the page's later
    /// matches.
    fn compute_match_bbox_with(
        match_start: usize,
        match_end: usize,
        index: &SearchPageIndex,
        spans: &[TextSpan],
        extents: &mut std::collections::HashMap<usize, Option<Vec<(f32, f32)>>>,
    ) -> (Rect, Vec<Rect>, bool) {
        let mut matched_boxes = Vec::new();
        let mut combined_bbox: Option<Rect> = None;
        let mut from_glyphs = true;

        for &(span_start, span_end, span_idx) in &index.span_positions {
            if span_start >= match_end || span_end <= match_start {
                continue;
            }
            let span_box = index.span_boxes[span_idx];
            let text = &index.full_text[span_start..span_end];
            let lo = match_start.max(span_start) - span_start;
            let hi = match_end.min(span_end) - span_start;
            let glyphs = extents.entry(span_idx).or_insert_with(|| {
                spans
                    .get(span_idx)
                    .filter(|s| s.text == text && s.bbox == span_box)
                    .and_then(glyph_extents)
            });
            let measured = glyphs.as_deref().and_then(|glyphs| {
                let first = text[..lo].chars().count();
                let last = first + text[lo..hi].chars().count();
                let matched = glyphs.get(first..last).filter(|g| !g.is_empty())?;
                let left = matched.iter().map(|g| g.0).fold(f32::INFINITY, f32::min);
                let right = matched
                    .iter()
                    .map(|g| g.1)
                    .fold(f32::NEG_INFINITY, f32::max);
                Some(Rect::new(left, span_box.y, right - left, span_box.height))
            });
            let bbox = measured.unwrap_or_else(|| {
                from_glyphs = false;
                span_box
            });
            matched_boxes.push(bbox);
            combined_bbox = Some(match combined_bbox {
                Some(combined) => combined.union(&bbox),
                None => bbox,
            });
        }

        let from_glyphs = from_glyphs && !matched_boxes.is_empty();
        (
            combined_bbox.unwrap_or_else(|| Rect::new(0.0, 0.0, 0.0, 0.0)),
            matched_boxes,
            from_glyphs,
        )
    }
}

#[cfg(test)]
mod tests {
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
}
