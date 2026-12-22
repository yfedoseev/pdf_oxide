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
#[path = "_tests/font_stats__tests.rs"]
mod tests;
