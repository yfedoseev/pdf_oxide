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
#[path = "_tests/text_search__tests.rs"]
mod tests;
