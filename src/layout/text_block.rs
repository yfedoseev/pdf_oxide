//! Text block representation for layout analysis.
//!
//! This module defines structures for representing text elements in a PDF document
//! with their geometric and styling information.

use crate::geometry::{Point, Rect};
use std::collections::HashMap;

// The text model lives below every layer (`crate::model`); these are its
// public paths here as before.
pub(crate) use crate::model::text::{is_zero_f32, DEFAULT_ASCENT_EM, DEFAULT_DESCENT_EM};
pub use crate::model::text::{Color, FontCaps, FontWeight, TextChar, TextSpan};

/// Complete text extraction result for a single page.
///
/// Single-call API that provides spans, per-character data, and page dimensions.
/// The `chars` field is derived from spans via `TextSpan::to_chars()`, using
/// font-metric widths when available for accurate per-glyph bounding boxes.
#[derive(Debug, Clone, serde::Serialize)]
#[cfg_attr(feature = "wasm", serde(rename_all = "camelCase"))]
pub struct PageText {
    /// Text spans in reading order.
    pub spans: Vec<TextSpan>,
    /// Per-character data derived from spans (uses font metric widths when available).
    pub chars: Vec<TextChar>,
    /// Page width in PDF points.
    pub page_width: f32,
    /// Page height in PDF points.
    pub page_height: f32,
}

/// A text block (word, line, or paragraph).
#[derive(Debug, Clone, serde::Serialize)]
#[cfg_attr(feature = "wasm", serde(rename_all = "camelCase"))]
pub struct TextBlock {
    /// Characters in this block
    pub chars: Vec<TextChar>,
    /// Bounding box of the entire block
    pub bbox: Rect,
    /// Text content
    pub text: String,
    /// Average font size
    pub avg_font_size: f32,
    /// Dominant font name
    pub dominant_font: String,
    /// Whether the block contains bold text
    pub is_bold: bool,
    /// Whether the block contains italic text
    pub is_italic: bool,
    /// Marked Content ID (for Tagged PDFs)
    pub mcid: Option<u32>,
    /// Content-stream emission order of the originating span(s) — lets
    /// callers tell "drawn consecutively in the content stream" apart
    /// from "merely spatially close" (e.g. table cells vs. overlays).
    /// `from_chars` has no span to draw this from, so it defaults to 0;
    /// word-assembly call sites that build a block from a single span
    /// set it explicitly from that span's `sequence`.
    pub sequence: usize,
    /// [`TextSpan::bdc_seq`] of the originating span. 0 when unknown.
    #[serde(default)]
    pub bdc_seq: u32,
    /// Rotation of the block's glyph run in degrees, snapped to a quadrant
    /// (`0` / `90` / `180` / `-90`), from the composed text-rendering
    /// matrix (ISO 32000-1:2008 §9.4.4). `90` means the text reads
    /// bottom-to-top on an unrotated page — a landscape table typeset on a
    /// portrait page. Lets consumers transform coordinates into the
    /// reading frame instead of guessing from bbox aspect.
    /// Derived in `from_chars` from the constituent chars.
    #[serde(skip_serializing_if = "is_zero_f32", default)]
    pub rotation_degrees: f32,
    /// Page rotation (`/Rotate`) already folded into [`Self::bbox`], in degrees
    /// clockwise — `0` unless span postprocessing mapped this block into a
    /// rotated page's displayed frame.
    ///
    /// **This travels with `bbox`, not with `rotation_degrees`.** The pair says
    /// which frame the rectangle is expressed in; `rotation_degrees` stays raw
    /// because downstream passes select on it. A consumer rebuilding a
    /// [`TextSpan`] from a block must carry both, or
    /// [`TextSpan::page_bbox`] re-rotates a rectangle that was already mapped —
    /// which is what `table_extractor` did, hardcoding `0` while copying a
    /// displayed-frame `bbox`. That is the failure the field exists to
    /// prevent, and it is silent: the cell lands somewhere plausible and wrong.
    ///
    /// Added in 0.3.79 as a required field on a public struct that is not
    /// `#[non_exhaustive]`, matching the two added to [`TextSpan`] earlier in
    /// this line. The alternative was to leave the pair separable, and a field
    /// that cannot be dropped is worth the break in a pre-1.0 line — an
    /// `Option` or a defaulted field would let the same bug back in, since the
    /// bug *is* the missing half.
    #[serde(skip_serializing_if = "is_zero_i32", default)]
    pub page_rotation_applied: i32,
}

/// `serde` skip predicate for a rotation that is not applied.
fn is_zero_i32(v: &i32) -> bool {
    *v == 0
}

impl TextBlock {
    /// Create a text block from a collection of characters.
    ///
    /// This computes the bounding box, text content, average font size,
    /// and dominant font from the character data.
    ///
    /// # Panics
    ///
    /// Panics if the `chars` vector is empty.
    pub fn from_chars(chars: Vec<TextChar>) -> Self {
        assert!(!chars.is_empty(), "Cannot create TextBlock from empty chars");

        // Collect text directly
        let text: String = chars.iter().map(|c| c.char).collect();

        // Compute bounding box as union of all character bboxes
        let bbox = chars
            .iter()
            .map(|c| c.bbox)
            .fold(chars[0].bbox, |acc, r| acc.union(&r));

        let avg_font_size = chars.iter().map(|c| c.font_size).sum::<f32>() / chars.len() as f32;

        // Find dominant font (most common)
        let mut font_counts = HashMap::new();
        for c in &chars {
            *font_counts.entry(c.font_name.as_str()).or_insert(0) += 1;
        }
        // Explicit tie-break, not `max_by_key`: it returns the LAST maximal
        // element, and over a `HashMap` that is the per-process-randomized
        // iteration order. A block whose two fonts carry the same character
        // count would otherwise pick a different dominant font per process.
        // Ties resolve to the lexicographically smaller font name.
        let dominant_font = font_counts
            .iter()
            .max_by(|(a_font, a_count), (b_font, b_count)| {
                a_count.cmp(b_count).then_with(|| b_font.cmp(a_font))
            })
            .map(|(font, _)| font.to_string())
            .unwrap_or_default();

        let is_bold = chars.iter().any(|c| c.font_weight.is_bold());
        let is_italic = chars.iter().any(|c| c.is_italic);

        // Determine MCID for the block
        let mcid = chars
            .first()
            .and_then(|c| c.mcid)
            .filter(|&first_mcid| chars.iter().all(|c| c.mcid == Some(first_mcid)));

        // A word's glyphs share one text-rendering matrix in practice; take
        // the rotation all chars agree on, and fall back to upright when a
        // block mixes rotations (no single frame describes it).
        let rotation_degrees = chars
            .first()
            .map(|c| c.rotation_degrees)
            .filter(|&r| chars.iter().all(|c| c.rotation_degrees == r))
            .unwrap_or(0.0);

        Self {
            chars,
            bbox,
            text,
            avg_font_size,
            dominant_font,
            is_bold,
            is_italic,
            mcid,
            sequence: 0,
            bdc_seq: 0,
            rotation_degrees,
            // `bbox` here is the union of the chars' own boxes, and span
            // postprocessing's `/Rotate` remap rewrites spans, not chars — so
            // this block is in the raw frame and no page rotation is folded in.
            page_rotation_applied: 0,
        }
    }

    /// Append `other`'s glyphs to this block, growing the bbox to their union
    /// and re-deriving the aggregate attributes.
    ///
    /// Incremental by design: O(len(other)) per call, so folding a run of `k`
    /// blocks costs O(total_chars) instead of the O(n²) of rebuilding through
    /// [`Self::from_chars`] at every step.
    ///
    /// Attribute rules, which are NOT the same as rebuilding from the
    /// concatenated chars: `avg_font_size` becomes the glyph-count-weighted
    /// mean, `dominant_font` follows the larger side, the style flags OR
    /// together, and a differing `mcid` collapses to `None` (the union no
    /// longer belongs to one marked-content sequence). `sequence` and
    /// `rotation_degrees` are left as this block's — callers fold blocks from
    /// a single run, where both already agree.
    pub(crate) fn absorb(&mut self, other: TextBlock) {
        let self_n = self.chars.len() as f32;
        let other_n = other.chars.len() as f32;
        self.bbox = self.bbox.union(&other.bbox);
        // Both sides can be chars-empty (several call sites build blocks with
        // no chars); a plain weighted mean would divide 0.0 by 0.0 and poison
        // the font size with NaN, which then propagates into every downstream
        // gap threshold.
        if self_n + other_n > 0.0 {
            self.avg_font_size =
                (self.avg_font_size * self_n + other.avg_font_size * other_n) / (self_n + other_n);
        }
        if other_n > self_n {
            self.dominant_font = other.dominant_font;
        }
        self.is_bold |= other.is_bold;
        self.is_italic |= other.is_italic;
        if self.mcid != other.mcid {
            self.mcid = None;
        }
        self.text.push_str(&other.text);
        self.chars.extend(other.chars);
    }

    /// Get the center point of the text block.
    pub fn center(&self) -> Point {
        self.bbox.center()
    }

    /// Check if this block is horizontally aligned with another block.
    pub fn is_horizontally_aligned(&self, other: &TextBlock, tolerance: f32) -> bool {
        (self.bbox.y - other.bbox.y).abs() < tolerance
    }

    /// Check if this block is vertically aligned with another block.
    pub fn is_vertically_aligned(&self, other: &TextBlock, tolerance: f32) -> bool {
        (self.bbox.x - other.bbox.x).abs() < tolerance
    }
}

/// A word is a semantic unit of text (alias for TextBlock).
pub type Word = TextBlock;

/// A line of text containing multiple words.
#[derive(Debug, Clone, serde::Serialize)]
#[cfg_attr(feature = "wasm", serde(rename_all = "camelCase"))]
pub struct TextLine {
    /// Words in this line
    pub words: Vec<Word>,
    /// Bounding box of the entire line
    pub bbox: Rect,
    /// Complete text content of the line (words joined by spaces)
    pub text: String,
}

impl TextLine {
    /// Create a new TextLine from a list of words.
    ///
    /// # Panics
    ///
    /// Panics if the `words` vector is empty.
    pub fn new(words: Vec<Word>) -> Self {
        assert!(!words.is_empty(), "Cannot create TextLine from empty words");

        // Compute bounding box as union of all word bboxes
        let bbox = words
            .iter()
            .map(|w| w.bbox)
            .fold(words[0].bbox, |acc, r| acc.union(&r));

        // Join word text with spaces
        let text = words
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");

        Self { words, bbox, text }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_font_caps_come_from_the_descriptor_flags() {
        assert_eq!(FontCaps::from_flags(32), FontCaps::None);
        assert_eq!(FontCaps::from_flags(32 | (1 << 17)), FontCaps::SmallCap);
        assert_eq!(FontCaps::from_flags(1 << 16), FontCaps::AllCap);
        assert_eq!(FontCaps::from_flags((1 << 16) | (1 << 17)), FontCaps::SmallCap);
    }

    /// The run's box reaches past its last glyph by the advance of the spaces
    /// it ends on when word spacing has stretched the last one.
    #[test]
    fn test_trailing_space_advance_is_the_width_of_the_stretched_spaces_a_run_ends_on() {
        let run = TextSpan {
            text: "ab  ".to_string(),
            char_widths: vec![5.0, 5.0, 2.5, 9.0],
            font_size: 10.0,
            ..Default::default()
        };
        assert_eq!(run.trailing_space_advance(), 11.5);
        // Plain spaces, a font's own width: drawn as meant.
        let plain = TextSpan {
            char_widths: vec![5.0, 5.0, 2.5, 2.5],
            ..run.clone()
        };
        assert_eq!(plain.trailing_space_advance(), 0.0);
        let no_space = TextSpan {
            text: "ab".to_string(),
            char_widths: vec![5.0, 9.0],
            font_size: 10.0,
            ..Default::default()
        };
        assert_eq!(no_space.trailing_space_advance(), 0.0);
        // Advances not known glyph by glyph: nothing to measure.
        let unknown = TextSpan {
            text: "ab ".to_string(),
            font_size: 10.0,
            ..Default::default()
        };
        assert_eq!(unknown.trailing_space_advance(), 0.0);
        // Turned text, vertical writing and right-to-left text do not end on
        // the right of their box with their last space.
        let turned = TextSpan {
            rotation_degrees: 90.0,
            ..run.clone()
        };
        assert_eq!(turned.trailing_space_advance(), 0.0);
        let vertical = TextSpan {
            wmode: 1,
            ..run.clone()
        };
        assert_eq!(vertical.trailing_space_advance(), 0.0);
        let rtl = TextSpan {
            text: "\u{5d0}\u{5d1} ".to_string(),
            char_widths: vec![5.0, 5.0, 9.0],
            font_size: 10.0,
            ..Default::default()
        };
        assert_eq!(rtl.trailing_space_advance(), 0.0);
    }

    use super::*;

    // The provenance fact reaches every JSON/serde binding (WASM, Go, Ruby,
    // Java's structured extraction, ...) through span serialization: present as
    // a stable label when known, omitted when absent so existing output is
    // byte-identical.
    #[test]
    fn provenance_serializes_as_stable_label_and_omits_when_absent() {
        let mut span = TextSpan {
            text: "x".to_string(),
            ..TextSpan::default()
        };
        span.provenance = Some(crate::fonts::MappingProvenance::Fallback);
        let json = serde_json::to_string(&span).unwrap();
        assert!(json.contains("\"provenance\":\"fallback\""), "got {json}");

        let plain = TextSpan {
            text: "y".to_string(),
            ..TextSpan::default()
        };
        let json = serde_json::to_string(&plain).unwrap();
        assert!(!json.contains("provenance"), "absent provenance must be omitted: {json}");
    }

    fn mock_char(c: char, x: f32, y: f32) -> TextChar {
        let bbox = Rect::new(x, y, 10.0, 12.0);
        TextChar {
            synthetic: false,
            sequence: 0,
            char: c,
            bbox,
            font_name: "Times".to_string(),
            font_size: 12.0,
            font_weight: FontWeight::Normal,
            is_italic: false,
            is_monospace: false,
            color: Color::black(),
            stroke_color: None,
            render_mode: 0,
            mcid: None,
            origin_x: bbox.x,
            origin_y: bbox.y,
            rotation_degrees: 0.0,
            advance_width: bbox.width,
            rendered_advance: bbox.width,
            ascent: crate::layout::text_block::DEFAULT_ASCENT_EM * 12.0,
            font_ascent: None,
            font_descent: None,
            descent: crate::layout::text_block::DEFAULT_DESCENT_EM * 12.0,
            matrix: None,
            clipped: false,
        }
    }

    // A block whose two fonts carry equal character counts must resolve to the
    // lexicographically smaller name, every run. `max_by_key` over the backing
    // `HashMap` returned whichever entry the per-process-randomized iteration
    // order visited last, so this assertion failed roughly half the time before
    // the explicit tie-break.
    #[test]
    fn dominant_font_tie_resolves_to_lexicographically_smaller_name() {
        let mut chars = Vec::new();
        for (i, c) in "abcd".chars().enumerate() {
            let mut ch = mock_char(c, i as f32 * 10.0, 0.0);
            ch.font_name = "Times".to_string();
            chars.push(ch);
        }
        for (i, c) in "efgh".chars().enumerate() {
            let mut ch = mock_char(c, 40.0 + i as f32 * 10.0, 0.0);
            ch.font_name = "Courier".to_string();
            chars.push(ch);
        }
        let block = TextBlock::from_chars(chars);
        assert_eq!(
            block.dominant_font, "Courier",
            "4 chars of Times vs 4 of Courier must resolve to the smaller name"
        );
    }

    // The tie-break must not disturb the ordinary case.
    #[test]
    fn dominant_font_unique_winner_is_unaffected_by_tie_break() {
        let mut chars = Vec::new();
        for (i, c) in "abcdef".chars().enumerate() {
            let mut ch = mock_char(c, i as f32 * 10.0, 0.0);
            ch.font_name = "Times".to_string();
            chars.push(ch);
        }
        for (i, c) in "gh".chars().enumerate() {
            let mut ch = mock_char(c, 60.0 + i as f32 * 10.0, 0.0);
            ch.font_name = "Courier".to_string();
            chars.push(ch);
        }
        let block = TextBlock::from_chars(chars);
        assert_eq!(block.dominant_font, "Times");
    }

    #[test]
    fn test_text_block_from_chars() {
        let chars = vec![
            mock_char('H', 0.0, 0.0),
            mock_char('e', 10.0, 0.0),
            mock_char('l', 20.0, 0.0),
            mock_char('l', 30.0, 0.0),
            mock_char('o', 40.0, 0.0),
        ];

        let block = TextBlock::from_chars(chars);
        assert_eq!(block.text, "Hello");
        assert_eq!(block.avg_font_size, 12.0);
    }

    #[test]
    fn test_text_span_is_monospace_default() {
        let span = TextSpan::default();
        assert!(!span.is_monospace, "Default spans should not be monospace");
    }

    #[test]
    fn test_text_span_is_monospace_set() {
        let span = TextSpan {
            is_monospace: true,
            text: "AB".to_string(),
            bbox: Rect::new(0.0, 0.0, 20.0, 12.0),
            ..TextSpan::default()
        };
        assert!(span.is_monospace);

        // to_chars should propagate is_monospace
        let chars = span.to_chars();
        for c in &chars {
            assert!(c.is_monospace, "TextChar should inherit is_monospace from span");
        }
    }

    /// Modes 3 and 7 neither fill nor stroke (ISO 32000-1:2008 Table 106);
    /// every other mode paints the glyph.
    #[test]
    fn test_text_char_is_visible_unless_its_mode_paints_nothing() {
        for mode in 0u8..=7 {
            let c = TextChar {
                render_mode: mode,
                ..TextChar::default()
            };
            assert_eq!(c.is_visible(), !matches!(mode, 3 | 7), "mode {mode}");
        }
        // The initial graphics state: mode 0 and a black stroke (Table 52).
        let d = TextChar::default();
        assert_eq!(d.render_mode, 0);
        assert_eq!(d.stroke_color, Some(Color::black()));
    }

    /// A span does not record its stroke colour, so a character built from
    /// one says so rather than reporting black; it keeps the span's mode.
    #[test]
    fn test_char_built_from_a_span_has_the_span_mode_and_no_stroke_colour() {
        let span = TextSpan {
            text: "ab".to_string(),
            render_mode: 3,
            ..TextSpan::default()
        };
        let chars = span.to_chars();
        assert_eq!(chars.len(), 2);
        for c in &chars {
            assert_eq!(c.render_mode, 3);
            assert_eq!(c.stroke_color, None);
            assert!(!c.is_visible());
        }
    }

    #[test]
    fn test_text_char_is_monospace() {
        let c = TextChar {
            synthetic: false,
            sequence: 0,
            char: 'A',
            bbox: Rect::new(0.0, 0.0, 10.0, 12.0),
            font_name: "Courier".to_string(),
            font_size: 12.0,
            font_weight: FontWeight::Normal,
            is_italic: false,
            is_monospace: true,
            color: Color::black(),
            stroke_color: None,
            render_mode: 0,
            mcid: None,
            origin_x: 0.0,
            origin_y: 0.0,
            rotation_degrees: 0.0,
            advance_width: 10.0,
            rendered_advance: 10.0,
            ascent: crate::layout::text_block::DEFAULT_ASCENT_EM * 12.0,
            font_ascent: None,
            font_descent: None,
            descent: crate::layout::text_block::DEFAULT_DESCENT_EM * 12.0,
            matrix: None,
            clipped: false,
        };
        assert!(c.is_monospace);
    }

    #[test]
    fn test_to_chars_carry_their_spans_sequence() {
        for (text, offsets) in [("AB", vec![]), ("AB", vec![10.0, 20.0])] {
            let span = TextSpan {
                text: text.to_string(),
                bbox: Rect::new(10.0, 20.0, 30.0, 12.0),
                char_x_offsets: offsets,
                sequence: 7,
                ..TextSpan::default()
            };
            let chars = span.to_chars();
            assert_eq!(chars.len(), 2);
            assert!(chars.iter().all(|c| c.sequence == 7));
        }
    }

    #[test]
    fn test_to_chars_uses_char_widths_when_available() {
        let span = TextSpan {
            text: "AB".to_string(),
            bbox: Rect::new(10.0, 20.0, 30.0, 12.0),
            char_widths: vec![10.0, 20.0],
            char_x_offsets: Vec::new(),
            ..TextSpan::default()
        };
        let chars = span.to_chars();
        assert_eq!(chars.len(), 2);
        // First char: x=10, width=10
        assert!((chars[0].bbox.x - 10.0).abs() < 0.001);
        assert!((chars[0].bbox.width - 10.0).abs() < 0.001);
        assert!((chars[0].advance_width - 10.0).abs() < 0.001);
        // Second char: x=20, width=20
        assert!((chars[1].bbox.x - 20.0).abs() < 0.001);
        assert!((chars[1].bbox.width - 20.0).abs() < 0.001);
        assert!((chars[1].advance_width - 20.0).abs() < 0.001);
    }

    #[test]
    fn test_to_chars_falls_back_to_uniform_when_no_widths() {
        let span = TextSpan {
            text: "AB".to_string(),
            bbox: Rect::new(10.0, 20.0, 30.0, 12.0),
            // char_widths left empty (default)
            ..TextSpan::default()
        };
        let chars = span.to_chars();
        assert_eq!(chars.len(), 2);
        // Uniform division: 30.0 / 2 = 15.0 each
        assert!((chars[0].bbox.width - 15.0).abs() < 0.001);
        assert!((chars[1].bbox.width - 15.0).abs() < 0.001);
        assert!((chars[0].bbox.x - 10.0).abs() < 0.001);
        assert!((chars[1].bbox.x - 25.0).abs() < 0.001);
    }

    #[test]
    fn test_to_chars_handles_mismatched_widths_gracefully() {
        let span = TextSpan {
            text: "ABC".to_string(),
            bbox: Rect::new(0.0, 0.0, 30.0, 12.0),
            char_widths: vec![5.0, 10.0], // only 2 widths for 3 chars
            ..TextSpan::default()
        };
        let chars = span.to_chars();
        assert_eq!(chars.len(), 3);
        // Should fall back to uniform: 30.0 / 3 = 10.0 each
        assert!((chars[0].bbox.width - 10.0).abs() < 0.001);
        assert!((chars[1].bbox.width - 10.0).abs() < 0.001);
        assert!((chars[2].bbox.width - 10.0).abs() < 0.001);
    }

    #[test]
    fn test_to_chars_prefers_char_x_offsets_over_widths() {
        // char_x_offsets carry positions that DIVERGE from a prefix-sum of
        // char_widths (simulating TJ-kerning drift). to_chars honours the
        // offsets for origin_x / bbox.x — and now for the width too.
        //
        // This asserted that widths still came from `char_widths`. The
        // divergence in this very fixture is the argument against it: the
        // glyph at 10.0 is followed by one at 25.0, so it advances 15, whatever
        // `char_widths` records. Trusting the bookkeeping over the measurement
        // shifted widths off their glyphs wherever the two drifted, opening
        // phantom gaps that the word-gap clusterer split on.
        let span = TextSpan {
            text: "AB".to_string(),
            bbox: Rect::new(10.0, 20.0, 30.0, 12.0),
            char_widths: vec![10.0, 20.0],
            char_x_offsets: vec![10.0, 25.0], // NOT 10.0, 20.0 (prefix-sum)
            ..TextSpan::default()
        };
        let chars = span.to_chars();
        assert_eq!(chars.len(), 2);
        // Positions come from char_x_offsets, not the prefix-sum of widths.
        assert!((chars[0].origin_x - 10.0).abs() < 0.001);
        assert!((chars[0].bbox.x - 10.0).abs() < 0.001);
        assert!((chars[1].origin_x - 25.0).abs() < 0.001);
        assert!((chars[1].bbox.x - 25.0).abs() < 0.001);
        // The first glyph's width is the measured distance to the next origin.
        assert!((chars[0].bbox.width - 15.0).abs() < 0.001);
        // The last has no next origin, so it keeps its nominal width.
        assert!((chars[1].bbox.width - 20.0).abs() < 0.001);
    }

    #[test]
    fn test_to_chars_empty_offsets_is_byte_identical_fallback() {
        // Empty char_x_offsets (the default) must produce exactly the legacy
        // char_widths path — same positions and widths.
        let with_offsets = TextSpan {
            text: "AB".to_string(),
            bbox: Rect::new(10.0, 20.0, 30.0, 12.0),
            char_widths: vec![10.0, 20.0],
            char_x_offsets: Vec::new(),
            ..TextSpan::default()
        };
        let legacy = TextSpan {
            text: "AB".to_string(),
            bbox: Rect::new(10.0, 20.0, 30.0, 12.0),
            char_widths: vec![10.0, 20.0],
            char_x_offsets: Vec::new(),
            ..TextSpan::default()
        };
        let a = with_offsets.to_chars();
        let b = legacy.to_chars();
        assert_eq!(a.len(), b.len());
        for (ca, cb) in a.iter().zip(b.iter()) {
            assert!((ca.origin_x - cb.origin_x).abs() < 1e-6);
            assert!((ca.bbox.x - cb.bbox.x).abs() < 1e-6);
            assert!((ca.bbox.width - cb.bbox.width).abs() < 1e-6);
        }
        // And it matches the documented legacy positions.
        assert!((a[0].bbox.x - 10.0).abs() < 0.001);
        assert!((a[1].bbox.x - 20.0).abs() < 0.001);
    }

    #[test]
    fn test_to_chars_offset_count_mismatch_falls_back() {
        // Offsets that do not cover every glyph must be ignored (legacy path).
        let span = TextSpan {
            text: "ABC".to_string(),
            bbox: Rect::new(0.0, 0.0, 30.0, 12.0),
            char_widths: vec![10.0, 10.0, 10.0],
            char_x_offsets: vec![0.0, 15.0], // 2 offsets for 3 chars
            ..TextSpan::default()
        };
        let chars = span.to_chars();
        assert_eq!(chars.len(), 3);
        // Falls through to char_widths prefix-sum: 0, 10, 20.
        assert!((chars[0].bbox.x - 0.0).abs() < 0.001);
        assert!((chars[1].bbox.x - 10.0).abs() < 0.001);
        assert!((chars[2].bbox.x - 20.0).abs() < 0.001);
    }

    #[test]
    fn test_to_chars_out_of_bounds_offsets_fall_back_to_span_geometry() {
        let span = TextSpan {
            text: "1".to_string(),
            bbox: Rect::new(216.0, 315.0, 4.0, 7.0),
            char_widths: vec![4.0],
            // A repeated digit elsewhere on the same baseline was incorrectly
            // stamped onto this superscript run.
            char_x_offsets: vec![252.0],
            ..TextSpan::default()
        };

        let chars = span.to_chars();

        assert_eq!(chars.len(), 1);
        assert!((chars[0].origin_x - 216.0).abs() < 0.001);
        assert!((chars[0].bbox.width - 4.0).abs() < 0.001);
    }

    /// A glyph's width comes from the distance to the next measured origin,
    /// not from `char_widths` — because the two can drift apart and the
    /// offsets are the measurement.
    ///
    /// On a table-of-contents line containing an em dash the widths ran two
    /// entries out of step with the text, so `C` was paired with a 2.67 pt
    /// advance where its own is 5.83 while its offset was exactly right. The
    /// phantom gaps that opens are what the word-gap clusterer splits on:
    /// `Coast Guard, Department` came out as `C|o|ast G|u|ard, D|e|partm|ent`.
    #[test]
    fn test_char_takes_its_width_from_the_next_offset() {
        // Offsets are correct and evenly 6 pt apart; the widths are nonsense.
        let span = TextSpan {
            text: "Cat".to_string(),
            bbox: Rect::new(100.0, 200.0, 18.0, 8.0),
            char_widths: vec![2.0, 2.0, 2.0],
            char_x_offsets: vec![100.0, 106.0, 112.0],
            font_size: 8.0,
            ..TextSpan::default()
        };

        let chars = span.to_chars();

        assert_eq!(chars.len(), 3);
        assert!(
            (chars[0].bbox.width - 6.0).abs() < 0.001,
            "expected the measured 6.0 pt advance, got {}",
            chars[0].bbox.width
        );
        assert!((chars[1].bbox.width - 6.0).abs() < 0.001);
        // The final glyph has no next offset, so it keeps its nominal width.
        assert!((chars[2].bbox.width - 2.0).abs() < 0.001);
    }

    /// A zero-length step is not an advance either. A combining mark shares
    /// its base glyph's origin — the case the previous comment called the
    /// "Indic-guarded model" — so those keep the nominal width rather than
    /// collapsing to zero.
    #[test]
    fn test_zero_offset_step_keeps_the_nominal_width() {
        let span = TextSpan {
            text: "ka".to_string(),
            bbox: Rect::new(100.0, 200.0, 6.0, 8.0),
            char_widths: vec![6.0, 0.0],
            char_x_offsets: vec![100.0, 100.0],
            font_size: 8.0,
            ..TextSpan::default()
        };

        let chars = span.to_chars();

        assert_eq!(chars.len(), 2);
        assert!(
            (chars[0].bbox.width - 6.0).abs() < 0.001,
            "a combining mark at the base glyph's origin must not zero its \
             width, got {}",
            chars[0].bbox.width
        );
    }

    /// A backward step is not an advance. Visually-stored RTL and mirrored
    /// runs place successive glyphs at decreasing x, and subtracting there
    /// would give a negative width — those keep the nominal value.
    #[test]
    fn test_backward_offset_step_keeps_the_nominal_width() {
        let span = TextSpan {
            text: "ab".to_string(),
            bbox: Rect::new(100.0, 200.0, 12.0, 8.0),
            char_widths: vec![5.0, 5.0],
            char_x_offsets: vec![106.0, 100.0],
            font_size: 8.0,
            ..TextSpan::default()
        };

        let chars = span.to_chars();

        assert_eq!(chars.len(), 2);
        assert!(
            (chars[0].bbox.width - 5.0).abs() < 0.001,
            "a decreasing offset pair must fall back to char_widths, got {}",
            chars[0].bbox.width
        );
    }

    #[test]
    fn text_rise_zero_serde_omitted() {
        // A default (on-baseline) span must NOT serialize a `text_rise` key, so
        // existing fixtures stay byte-identical now that the field exists.
        let span = TextSpan {
            text: "x".to_string(),
            ..TextSpan::default()
        };
        // The key is snake_case, camelCase with the `wasm` feature.
        let key = if cfg!(feature = "wasm") {
            "textRise"
        } else {
            "text_rise"
        };
        let json = serde_json::to_string(&span).unwrap();
        assert!(
            !json.contains(key),
            "zero text_rise must be omitted from serialized output: {json}"
        );

        // A non-zero rise IS serialized (the rejoin signal must survive a round-trip).
        let raised = TextSpan {
            text: "2".to_string(),
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            text_rise: 0.33,
            ..TextSpan::default()
        };
        let json = serde_json::to_string(&raised).unwrap();
        assert!(json.contains(key), "non-zero text_rise must be serialized: {json}");
    }
}
