//! Per-page font statistics derived from extracted text spans.
//!
//! Every layout heuristic in the multi-column / reading-order pipeline
//! used to depend on hardcoded absolute thresholds (a 100 pt minimum
//! column width, a 6 pt column-boundary gutter, etc.). That breaks on
//! documents whose body font isn't 12 pt — a 6 pt fax sets one set of
//! gutter sizes, a 24 pt poster sets another, and a hardcoded threshold
//! is necessarily wrong on at least one of them.
//!
//! [`PageFontStats`] holds the four measurements every downstream
//! threshold should be derived from. They are computed once per page in
//! a single pass over the spans and passed by reference into the
//! layout heuristics that need them.
//!
//! ```ignore
//! use pdf_oxide::layout::{PageFontStats, TextSpan};
//! let stats = PageFontStats::from_spans(&spans);
//! let body_em = stats.dominant_em;          // ≈ font size of the body text
//! let line_h  = stats.dominant_line_height;  // baseline-to-baseline distance
//! ```

use super::{TextChar, TextSpan};

/// The characters set at each font size of a page, in quarter-point bins.
///
/// The page statistics' measure of which size a page's body is set in: each
/// run's size is set by `Tf` (ISO 32000-1 §9.3.1), and the body is the size
/// most of the page's characters are set in. `PageFontStats` reads it, over
/// runs and over glyphs, and `DocumentProperties` takes its body size from
/// there.
#[derive(Debug, Default, Clone)]
pub(crate) struct SizeMass {
    /// Quarter-point bin → characters set at that size.
    bins: std::collections::BTreeMap<u32, usize>,
}

impl SizeMass {
    /// Count `chars` characters set at `size`. Empty runs and sizes that are
    /// not a positive number count nothing.
    pub(crate) fn add(&mut self, size: f32, chars: usize) {
        if chars == 0 || !size.is_finite() || size <= 0.0 {
            return;
        }
        // Quarter-point bins: 11.97, 12.00 and 12.03, from one nominal 12 pt
        // body, are one size. `u32` so a 200 pt display size cannot saturate.
        *self.bins.entry((size * 4.0).round() as u32).or_insert(0) += chars;
    }

    /// The size most characters are set in; `None` when nothing was counted.
    ///
    /// A tie resolves to the LARGER size. Under character-mass weighting the
    /// tie a real page produces is not body against a heading — headings are a
    /// few words — but body against its footnotes, references or captions,
    /// which are the smaller size. Resolving to the smaller one picked 8 pt on
    /// a page of 600 characters at 10 pt and 600 at 8 pt, and a genuine
    /// two-column page failed the multi-column gate and interleaved. The pick
    /// is explicit, not `max_by_key`, which returns the last maximal element.
    pub(crate) fn body_size(&self) -> Option<f32> {
        self.bins
            .iter()
            .max_by(|(a_bin, a), (b_bin, b)| a.cmp(b).then_with(|| a_bin.cmp(b_bin)))
            .map(|(bin, _)| *bin as f32 / 4.0)
    }
}

/// Per-page font statistics. Computed in O(n) over the spans.
#[derive(Debug, Clone, PartialEq)]
pub struct PageFontStats {
    /// Mode of `font_size` weighted by character count. The "1 em"
    /// for the page's body text. Defaults to 12.0 on an empty page.
    pub dominant_em: f32,

    /// Median baseline-to-baseline distance for adjacent same-column
    /// same-font spans. Approximates the page's set leading. Defaults
    /// to `1.2 × dominant_em` when fewer than two same-font spans are
    /// available to derive it.
    pub dominant_line_height: f32,

    /// Average advance width per character in the dominant font. Used
    /// to convert "N characters wide" thresholds into points. Defaults
    /// to `0.5 × dominant_em` (Helvetica's per-em mean width).
    pub dominant_char_width: f32,

    /// Identifier of the font used by the largest share of characters
    /// on the page. Used by region-distinctness heuristics (caption
    /// vs body) to detect font-discontinuity boundaries.
    pub body_font_name: String,
}

impl Default for PageFontStats {
    fn default() -> Self {
        Self {
            dominant_em: 12.0,
            dominant_line_height: 14.4,
            dominant_char_width: 6.0,
            body_font_name: String::new(),
        }
    }
}

impl PageFontStats {
    /// Compute font statistics from a slice of spans.
    ///
    /// Empty input → returns [`PageFontStats::default`].
    pub fn from_spans(spans: &[TextSpan]) -> Self {
        Self::of(spans)
    }

    /// The same statistics measured over glyphs: each glyph is one character
    /// of the size mass, the line height is read from the body glyphs'
    /// baselines and the character width is the body glyphs' mean width.
    /// Empty input → returns [`PageFontStats::default`].
    pub(crate) fn of_chars(chars: &[TextChar]) -> Self {
        let mut size_mass = SizeMass::default();
        let mut font_buckets: std::collections::BTreeMap<&str, usize> =
            std::collections::BTreeMap::new();
        for c in chars {
            if !c.font_size.is_finite() || c.font_size <= 0.0 {
                continue;
            }
            size_mass.add(c.font_size, 1);
            *font_buckets.entry(c.font_name.as_str()).or_insert(0) += 1;
        }
        let Some(dominant_em) = size_mass.body_size() else {
            return Self::default();
        };
        let body_font_name = font_buckets
            .iter()
            .max_by(|(a_name, a_count), (b_name, b_count)| {
                a_count.cmp(b_count).then_with(|| b_name.cmp(a_name))
            })
            .map(|(name, _)| (*name).to_string())
            .unwrap_or_default();
        // The body's glyphs that set ink: a space's box says nothing of the
        // type's width, and its baseline nothing a letter's does not.
        let body = |c: &&TextChar| {
            !c.char.is_whitespace()
                && c.font_name == body_font_name
                && (c.font_size - dominant_em).abs() <= 0.25
        };
        let ys: Vec<f32> = chars
            .iter()
            .filter(body)
            .filter(|c| c.bbox.y.is_finite())
            .map(|c| c.bbox.y)
            .collect();
        let dominant_line_height = line_height_of(ys, dominant_em).unwrap_or(dominant_em * 1.2);
        let (width, count) = chars
            .iter()
            .filter(body)
            .filter(|c| c.bbox.width > 0.0)
            .fold((0.0_f64, 0_usize), |(w, n), c| (w + c.bbox.width as f64, n + 1));
        let dominant_char_width = if count > 0 {
            (width / count as f64) as f32
        } else {
            dominant_em * 0.5
        };
        Self {
            dominant_em,
            dominant_line_height,
            dominant_char_width,
            body_font_name,
        }
    }

    /// [`Self::from_spans`] over owned or borrowed runs: a caller testing a
    /// page gathered from several lists passes references and copies no run.
    pub(crate) fn of<S: std::borrow::Borrow<TextSpan>>(spans: &[S]) -> Self {
        if spans.is_empty() {
            return Self::default();
        }

        // Mode of font_size weighted by character count (see `SizeMass`).
        let mut size_mass = SizeMass::default();
        let mut font_buckets: std::collections::HashMap<&str, usize> =
            std::collections::HashMap::new();
        for s in spans.iter().map(std::borrow::Borrow::borrow) {
            let chars = s.text.chars().count();
            if chars == 0 || !s.font_size.is_finite() || s.font_size <= 0.0 {
                continue;
            }
            size_mass.add(s.font_size, chars);
            *font_buckets.entry(s.font_name.as_str()).or_insert(0) += chars;
        }
        // The mode feeds the column-shape gate in `is_multi_column_page`
        // (`cluster_gap`), which selects the reading-order branch in
        // `assemble_text_from_spans`: its tie-break (`SizeMass::mode`) is
        // explicit so the same page reads alike in every process. The font
        // name's tie resolves to the lexicographically smaller name.
        let Some(dominant_em) = size_mass.body_size() else {
            return Self::default();
        };

        let body_font_name = font_buckets
            .iter()
            .max_by(|(a_name, a_count), (b_name, b_count)| {
                a_count.cmp(b_count).then_with(|| b_name.cmp(a_name))
            })
            .map(|(name, _)| (*name).to_string())
            .unwrap_or_default();

        // Dominant line height: median of baseline-to-baseline distances
        // between vertically-adjacent same-font same-size spans.
        // Sort spans by (font_name, x_center, y descending) and walk
        // adjacent pairs.
        let dominant_line_height =
            compute_line_height(spans, &body_font_name, dominant_em).unwrap_or(dominant_em * 1.2);

        // Dominant char width: total width of dominant-font spans
        // divided by their total character count. Falls back to
        // 0.5 × em when no dominant-font spans have positive width.
        let mut total_width = 0.0_f64;
        let mut total_chars = 0_usize;
        let dominant_size_min = dominant_em - 0.25;
        let dominant_size_max = dominant_em + 0.25;
        for s in spans.iter().map(std::borrow::Borrow::borrow) {
            if s.font_name == body_font_name
                && s.font_size >= dominant_size_min
                && s.font_size <= dominant_size_max
                && s.bbox.width > 0.0
            {
                let chars = s.text.chars().count();
                if chars > 0 {
                    total_width += s.bbox.width as f64;
                    total_chars += chars;
                }
            }
        }
        let dominant_char_width = if total_chars > 0 {
            (total_width / total_chars as f64) as f32
        } else {
            dominant_em * 0.5
        };

        Self {
            dominant_em,
            dominant_line_height,
            dominant_char_width,
            body_font_name,
        }
    }
}

fn compute_line_height<S: std::borrow::Borrow<TextSpan>>(
    spans: &[S],
    body_font: &str,
    dominant_em: f32,
) -> Option<f32> {
    // Collect y-baselines of dominant-font spans only.
    let ys: Vec<f32> = spans
        .iter()
        .map(std::borrow::Borrow::borrow)
        .filter(|s: &&TextSpan| {
            s.font_name == body_font
                && (s.font_size - dominant_em).abs() < 0.5
                && s.bbox.y.is_finite()
        })
        .map(|s| s.bbox.y)
        .collect();
    line_height_of(ys, dominant_em)
}

/// The set leading of body text whose baselines are `ys`, at `dominant_em`:
/// the median gap between consecutive distinct baselines within half an em
/// to three em. `None` with fewer than four baselines or no such gap.
fn line_height_of(mut ys: Vec<f32>, dominant_em: f32) -> Option<f32> {
    if ys.len() < 4 {
        return None;
    }

    // Sort descending (highest y = top of page first in PDF coords).
    ys.sort_by(|a, b| crate::utils::safe_float_cmp(*b, *a));

    // Deduplicate baselines within 0.5 pt: multiple spans on the same
    // text line (bold run, mixed font) would otherwise inject zero-gaps.
    ys.dedup_by(|later, earlier| (*earlier - *later).abs() < 0.5);

    // Measure consecutive baseline gaps. Accept only values in the
    // plausible set-leading range [0.5em, 3em]: narrower gaps are
    // subscript/inline-math overlaps; wider are paragraph or section
    // breaks. This filter makes the column-grouping heuristic
    // unnecessary — cross-column gaps are almost always > 3em.
    let mut gaps: Vec<f32> = ys
        .windows(2)
        .map(|w| w[0] - w[1])
        .filter(|&g| g >= dominant_em * 0.5 && g <= dominant_em * 3.0)
        .collect();

    if gaps.is_empty() {
        return None;
    }
    Some(crate::utils::median_upper(&mut gaps))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Rect;

    /// The body size is the size most characters are set in, whatever the
    /// count of runs, and a tie goes to the larger size.
    #[test]
    fn test_the_body_size_is_the_size_most_characters_are_set_in() {
        let mut mass = SizeMass::default();
        for _ in 0..5 {
            mass.add(14.0, 7);
        }
        for _ in 0..3 {
            mass.add(10.0, 40);
        }
        assert_eq!(mass.body_size(), Some(10.0));
        let mut tie = SizeMass::default();
        tie.add(8.0, 6);
        tie.add(10.0, 6);
        assert_eq!(tie.body_size(), Some(10.0));
        assert_eq!(SizeMass::default().body_size(), None);
    }

    fn span(text: &str, x: f32, y: f32, font: &str, size: f32) -> TextSpan {
        TextSpan {
            text: text.to_string(),
            bbox: Rect::new(x, y, text.chars().count() as f32 * size * 0.5, size),
            font_name: font.to_string(),
            font_size: size,
            ..Default::default()
        }
    }

    #[test]
    fn empty_spans_returns_default() {
        let stats = PageFontStats::from_spans(&[]);
        assert_eq!(stats.dominant_em, 12.0);
        assert_eq!(stats.dominant_line_height, 14.4);
        assert_eq!(stats.dominant_char_width, 6.0);
        assert!(stats.body_font_name.is_empty());
    }

    #[test]
    fn single_uniform_block_picks_size_and_font() {
        let mut spans = Vec::new();
        let mut y = 720.0;
        for i in 0..20 {
            spans.push(span(&format!("body line {i:02}"), 72.0, y, "Helvetica", 12.0));
            y -= 14.4;
        }
        let stats = PageFontStats::from_spans(&spans);
        assert_eq!(stats.dominant_em, 12.0);
        assert_eq!(stats.body_font_name, "Helvetica");
        // Line height derived from the actual 14.4 pt baseline gap.
        assert!(
            (stats.dominant_line_height - 14.4).abs() < 0.01,
            "expected ~14.4, got {}",
            stats.dominant_line_height
        );
        // Char width ≈ size × 0.5 by our synthetic bbox formula.
        assert!(
            (stats.dominant_char_width - 6.0).abs() < 0.01,
            "expected ~6.0, got {}",
            stats.dominant_char_width
        );
    }

    // A tie in the size histogram must resolve the same way every run. Both
    // sizes carry exactly 50 characters, so `max_by_key` over the backing
    // `HashMap` would return whichever bucket the per-process-randomized
    // iteration order visited last — this test failed roughly half the time
    // before the explicit tie-break. The direction is the LARGER bucket
    //the body is larger than its footnotes and references, which
    // are the sizes it ties with under character-mass weighting.
    #[test]
    fn size_histogram_tie_resolves_to_larger_bucket() {
        let mut spans = Vec::new();
        let mut y = 720.0;
        for _ in 0..10 {
            spans.push(span("abcde", 72.0, y, "Helvetica", 10.0));
            y -= 12.0;
        }
        for _ in 0..10 {
            spans.push(span("abcde", 300.0, y, "Helvetica", 14.0));
            y -= 16.0;
        }
        let stats = PageFontStats::from_spans(&spans);
        assert_eq!(
            stats.dominant_em, 14.0,
            "50 chars at 10 pt vs 50 chars at 14 pt must resolve to the larger em"
        );
    }

    // Same defect on the font histogram: equal character mass in two fonts
    // must resolve to the lexicographically smaller name.
    #[test]
    fn font_histogram_tie_resolves_to_lexicographically_smaller_name() {
        let mut spans = Vec::new();
        let mut y = 720.0;
        for _ in 0..10 {
            spans.push(span("abcde", 72.0, y, "Helvetica", 12.0));
            spans.push(span("vwxyz", 300.0, y, "Arial", 12.0));
            y -= 14.4;
        }
        let stats = PageFontStats::from_spans(&spans);
        assert_eq!(
            stats.body_font_name, "Arial",
            "equal character mass in two fonts must resolve to the smaller name"
        );
    }

    // The tie-break must not disturb the ordinary case: a clear winner is
    // still the clear winner, whichever side of the tie-break it sits on.
    #[test]
    fn unique_mode_is_unaffected_by_tie_break_direction() {
        let mut spans = Vec::new();
        let mut y = 720.0;
        // Larger size holds strictly more character mass, so it must win even
        // though ties resolve toward the smaller bucket.
        for _ in 0..4 {
            spans.push(span("ab", 72.0, y, "Helvetica", 9.0));
            y -= 11.0;
        }
        for _ in 0..10 {
            spans.push(span("abcdefghij", 300.0, y, "Helvetica", 18.0));
            y -= 21.0;
        }
        let stats = PageFontStats::from_spans(&spans);
        assert_eq!(stats.dominant_em, 18.0);
    }

    #[test]
    fn mode_not_mean_when_outliers_present() {
        // 30 chars of 12 pt body + 1 char of 72 pt heading.
        // Mean would be skewed up; mode-by-char-count stays at 12.
        let mut spans: Vec<TextSpan> = (0..15)
            .map(|i| span("two body line", 72.0, 720.0 - i as f32 * 14.4, "Helvetica", 12.0))
            .collect();
        spans.push(span("X", 72.0, 720.0, "Helvetica", 72.0));
        let stats = PageFontStats::from_spans(&spans);
        assert_eq!(stats.dominant_em, 12.0);
    }

    #[test]
    fn body_font_is_majority_by_char_count() {
        // Body in Helvetica (lots of chars), captions in Times (few chars).
        let mut spans: Vec<TextSpan> = (0..15)
            .map(|i| span("body line text", 72.0, 720.0 - i as f32 * 14.4, "Helvetica", 12.0))
            .collect();
        spans.push(span("Fig 1", 200.0, 400.0, "Times", 9.0));
        spans.push(span("Fig 2", 200.0, 300.0, "Times", 9.0));
        let stats = PageFontStats::from_spans(&spans);
        assert_eq!(stats.body_font_name, "Helvetica");
    }

    #[test]
    fn quantized_size_bucket_collapses_near_duplicates() {
        // Sizes 11.97, 12.00, 12.03 should all bucket to 12.0.
        let spans = vec![
            span("aaaaa", 72.0, 720.0, "Helvetica", 11.97),
            span("bbbbb", 72.0, 706.0, "Helvetica", 12.00),
            span("ccccc", 72.0, 692.0, "Helvetica", 12.03),
            span("ddddd", 72.0, 678.0, "Helvetica", 12.00),
        ];
        let stats = PageFontStats::from_spans(&spans);
        assert!(
            (stats.dominant_em - 12.0).abs() < 0.05,
            "expected 12.0, got {}",
            stats.dominant_em
        );
    }

    #[test]
    fn line_height_falls_back_to_1_2_em_when_unmeasurable() {
        // Single span has no neighbour to measure baseline gap from.
        let spans = vec![span("solo", 72.0, 720.0, "Helvetica", 12.0)];
        let stats = PageFontStats::from_spans(&spans);
        assert!(
            (stats.dominant_line_height - 14.4).abs() < 0.01,
            "fallback expected, got {}",
            stats.dominant_line_height
        );
    }

    #[test]
    fn char_width_uses_dominant_font_only() {
        // Body 12 pt Helvetica with char-width 6.0; an outlier Times
        // span at 9 pt should NOT pull the dominant_char_width away.
        let mut spans: Vec<TextSpan> = (0..15)
            .map(|i| span("body line", 72.0, 720.0 - i as f32 * 14.4, "Helvetica", 12.0))
            .collect();
        spans.push(span("CAPTION CAPTION CAPTION", 200.0, 400.0, "Times", 9.0));
        let stats = PageFontStats::from_spans(&spans);
        assert!(
            (stats.dominant_char_width - 6.0).abs() < 0.01,
            "expected ~6.0, got {}",
            stats.dominant_char_width
        );
    }

    #[test]
    fn wide_column_line_height_measured_correctly() {
        // Spans across a 500pt-wide column. The old x-center sweep with
        // bucket_w = 72pt would split this into ~7 buckets, each with
        // 2-3 spans, producing unreliable gap measurements. The new
        // y-only approach handles it correctly regardless of span width.
        let mut spans = Vec::new();
        let mut y = 720.0f32;
        for i in 0..20 {
            // Varying widths (10-400 pt) all starting at x=72 — same column.
            let w = 10.0 + (i as f32 * 20.0);
            spans.push(TextSpan {
                text: format!("line {i:02}"),
                bbox: crate::geometry::Rect::new(72.0, y, w, 12.0),
                font_name: "Helvetica".into(),
                font_size: 12.0,
                ..Default::default()
            });
            y -= 14.4;
        }
        let stats = PageFontStats::from_spans(&spans);
        assert!(
            (stats.dominant_line_height - 14.4).abs() < 0.5,
            "wide-column line height must be ~14.4, got {}",
            stats.dominant_line_height
        );
    }

    #[test]
    fn two_column_line_height_measured_correctly() {
        // Two columns at x=72 and x=320, same 14.4 pt leading.
        // Cross-column gaps would be paragraph-break sized (> 3em) and
        // must NOT pollute the line-height measurement.
        let mut spans = Vec::new();
        for col_x in [72.0_f32, 320.0] {
            let mut y = 720.0;
            for i in 0..10 {
                spans.push(TextSpan {
                    text: format!("col{col_x:.0} line {i:02}"),
                    bbox: crate::geometry::Rect::new(col_x, y, 100.0, 12.0),
                    font_name: "Helvetica".into(),
                    font_size: 12.0,
                    ..Default::default()
                });
                y -= 14.4;
            }
        }
        let stats = PageFontStats::from_spans(&spans);
        assert!(
            (stats.dominant_line_height - 14.4).abs() < 0.5,
            "two-column line height must be ~14.4, got {}",
            stats.dominant_line_height
        );
    }

    #[test]
    fn ignores_non_finite_or_zero_size() {
        let spans = vec![
            span("ok", 72.0, 720.0, "Helvetica", 12.0),
            span("zero", 72.0, 700.0, "Helvetica", 0.0),
            TextSpan {
                text: "nan".into(),
                bbox: Rect::new(72.0, 680.0, 10.0, 12.0),
                font_name: "Helvetica".into(),
                font_size: f32::NAN,
                ..Default::default()
            },
        ];
        let stats = PageFontStats::from_spans(&spans);
        // Only the valid 12.0 span counts → dominant_em = 12.
        assert_eq!(stats.dominant_em, 12.0);
    }

    /// An equal-mass tie between two sizes resolves to the LARGER one
    /// (case 2).
    ///
    /// `dominant_em` is meant to be the body em. Headings are larger than the
    /// body, but footnotes, bibliographies and captions are smaller, and under
    /// character-mass weighting the tie a real page produces is the second
    /// kind: 600 characters of 10 pt body beside 600 of 8 pt references.
    /// Resolving it to 8 pt tightened `cluster_gap` in `is_multi_column_page`
    /// so the genuine two-column page failed the gate and interleaved. The
    /// DOCX heading vote already resolves its tie to the larger size; the two
    /// paths now agree.
    #[test]
    fn an_equal_mass_size_tie_resolves_to_the_larger_size() {
        let body = "x".repeat(600);
        let notes = "y".repeat(600);
        let spans = vec![
            span(&body, 50.0, 700.0, "Body", 10.0),
            span(&notes, 320.0, 700.0, "Body", 8.0),
        ];
        let stats = PageFontStats::from_spans(&spans);
        assert_eq!(stats.dominant_em, 10.0, "the body em is the larger of two equal masses");
        // And an unequal mass still wins outright, whichever size carries it.
        let spans = vec![
            span(&"x".repeat(200), 50.0, 700.0, "Body", 10.0),
            span(&"y".repeat(900), 320.0, 700.0, "Body", 8.0),
        ];
        assert_eq!(PageFontStats::from_spans(&spans).dominant_em, 8.0);
    }
}
