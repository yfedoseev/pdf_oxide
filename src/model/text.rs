//! The text model: a run of text as the content stream shows it, the glyphs
//! in it, and their styling — the types every layer passes around. They
//! depend on no layer that reads or lays out a page.

use crate::geometry::Rect;
use crate::model::{ArtifactType, McidScope};

/// A text span (complete string from a Tj/TJ operator).
///
/// This represents text as the PDF specification provides it - complete strings
/// from text showing operators, not individual characters. This is the correct
/// approach per PDF spec ISO 32000-1:2008.
///
/// Extracting complete strings instead of individual characters:
/// - Avoids overlapping character issues
/// - Preserves PDF's text positioning intent
/// - Matches industry best practices
/// - More robust for complex layouts
#[derive(Debug, Clone, serde::Serialize)]
#[cfg_attr(feature = "wasm", serde(rename_all = "camelCase"))]
pub struct TextSpan {
    /// The complete text string
    pub text: String,
    /// Bounding box of the entire span in PDF coordinates (points)
    pub bbox: Rect,
    /// Font name/family
    pub font_name: String,
    /// Font size in points
    pub font_size: f32,
    /// Font weight (normal or bold)
    pub font_weight: FontWeight,
    /// Font style: italic or normal
    pub is_italic: bool,
    /// Whether the font is monospaced (from PDF font descriptor FixedPitch flag)
    pub is_monospace: bool,
    /// Text color
    pub color: Color,
    /// Marked Content ID (for Tagged PDFs)
    pub mcid: Option<u32>,
    /// Content-stream scope of [`Self::mcid`] (ISO 32000-1:2008 §14.7.4.3).
    ///
    /// MCIDs are scoped to a single content stream — page, Form
    /// XObject, or Tiling Pattern — not to a page globally. When this
    /// span's `mcid` was emitted inside a Form XObject's content
    /// stream, `mcid_scope` is `Form(<form_ref>)`; inside a Tiling
    /// Pattern, `Pattern(<pattern_ref>)`; otherwise `Page(page_index)`
    /// for the page that owns the top-level content stream the span
    /// came from.
    ///
    /// The struct-tree `/ActualText` applier keys lookups by
    /// `(mcid_scope, mcid)` so two Form XObjects on the same page that
    /// each carry MCID 0 do not collide and overwrite each other's
    /// replacements.
    ///
    /// `None` for spans extracted before page-index attribution
    /// completes (e.g. mid-extraction internal spans) or for synthetic
    /// test fixtures.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub mcid_scope: Option<McidScope>,
    /// Extraction sequence number
    pub sequence: usize,
    /// Marked-content sequence this span belongs to for `/MCID` ownership.
    ///
    /// This is the `BDC` that declared `/MCID` (ISO 32000-1:2008 §14.7.4.2),
    /// not the innermost `BMC`/`BDC`. Nested tags without their own `/MCID`
    /// inherit that sequence; a later `BDC` that redeclares the same number
    /// is a different sequence and a table cell must not take it.
    #[serde(default)]
    pub bdc_seq: u32,
    /// If true, this span was created by splitting fused words
    pub split_boundary_before: bool,
    /// If true, this span was created by the TJ processor as a space
    pub offset_semantic: bool,
    /// Character spacing (Tc parameter)
    pub char_spacing: f32,
    /// Word spacing (Tw parameter)
    pub word_spacing: f32,
    /// Horizontal scaling (Tz parameter)
    pub horizontal_scaling: f32,
    /// If true, was created by WordBoundaryDetector primary detection.
    pub primary_detected: bool,
    /// Artifact type classification for filtered content (PDF Spec Section 14.8.2.2)
    pub artifact_type: Option<ArtifactType>,
    /// Per-character advance widths in user-space points.
    /// When non-empty and matching text length, to_chars() uses these
    /// for accurate per-glyph bounding boxes instead of uniform division.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub char_widths: Vec<f32>,
    /// Per-glyph baseline x-origins (user-space points): where the text
    /// position stood when each glyph was drawn (ISO 32000-1:2008 §9.4.4),
    /// set as the run is read and kept by the passes that edit its characters.
    ///
    /// When non-empty and matching `text.chars().count()`, [`Self::to_chars`]
    /// uses these directly for each glyph's `origin_x` / `bbox.x` instead of
    /// prefix-summing `char_widths` from `bbox.x`. Empty where the run's widths
    /// do not say where its glyphs are (a vertical or turned run, an
    /// ActualText replacement, a run moved along its line without a width),
    /// and the prefix-sum path is taken.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub char_x_offsets: Vec<f32>,
    /// Heading level (1-6) when this span belongs to a document heading.
    /// Populated either from the source PDF's structure tree
    /// (`StructRole::Heading(n)`) or from a font-size-ratio heuristic when
    /// the PDF is untagged. Layout-preserving DOCX export uses this to
    /// emit `<w:pStyle w:val="HeadingN"/>` so the output document
    /// preserves heading semantics for accessibility, navigation, and
    /// outline panes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heading_level: Option<u8>,
    /// Display rotation of the run in degrees, from `atan2(b, a)` of the composed
    /// text rendering matrix (`T_m × CTM`, ISO 32000-1 §9.4.4), normalised so a
    /// near-quadrant angle snaps to `0` / `90` / `180` / `-90`. `0.0` for ordinary
    /// horizontal text. Reading order segregates non-zero-rotation runs out of the
    /// horizontal flow so they are ordered as their own blocks rather than
    /// interleaved (the axis-aligned assumptions in the row-band / XY-cut sort do
    /// not hold for rotated text).
    #[serde(skip_serializing_if = "is_zero_f32", default)]
    pub rotation_degrees: f32,
    /// Whether the run's right-to-left order was settled from its glyphs'
    /// positions at extraction (`detect_visual_order_run` returned a verdict,
    /// and the text is in logical order as a result). A later pass that
    /// guesses direction from code points alone — the pre-shaped-Arabic
    /// reversal in `extract_text` — must leave such a span as it is.
    #[serde(skip, default)]
    pub bidi_settled: bool,
    /// Writing mode under which the glyphs in this span were emitted.
    ///
    /// `0` = horizontal (the overwhelming default), `1` = vertical (tategaki
    /// / lateral CJK). Set from `GraphicsState::text_wmode` when the span
    /// is constructed, so each span carries its own writing-mode metadata
    /// even on mixed-mode pages (e.g. horizontal headings above vertical
    /// body copy). The reading-order sort consults this to advance
    /// downward-then-right-to-left within blocks of vertical spans while
    /// leaving horizontal spans on their existing top-to-bottom,
    /// left-to-right path.
    #[serde(skip_serializing_if = "is_zero_u8", default)]
    pub wmode: u8,
    /// The text rendering mode the run was shown with (`Tr`, ISO 32000-1
    /// §9.3.6, Table 106): 0 fill, 1 stroke, 2 fill and stroke, 3 invisible
    /// (neither: an OCR layer under a scan, or hidden text), 4–7 the same
    /// adding the text to the clipping path. A span reports an invisible mode
    /// (`3`, `7`) only when all its text is invisible (an OCR layer, hidden
    /// text), so a caller can keep or drop it; invisible text adjacent to
    /// inked text on a line joins the inked span, as its reading order does.
    #[serde(skip_serializing_if = "is_zero_u8", default)]
    pub render_mode: u8,
    /// Baseline shift of this run as a ratio of font size (`Ts ÷ font_size`),
    /// from the text-rise text-state parameter (ISO 32000-1 §9.3.7). `Ts > 0`
    /// raises the baseline (superscript), `Ts < 0` lowers it (subscript); `0.0`
    /// for ordinary on-baseline text. Stored as a ratio (rather than raw points)
    /// so it is independent of the text/CTM scale and directly comparable to the
    /// font-size-ratio used by the sub/superscript rejoin. Reading order uses a
    /// non-zero value as the authoritative, untagged-available signal that the
    /// run is an off-baseline super/subscript to be rejoined inline rather than
    /// split onto its own line by the row-band sort.
    #[serde(skip_serializing_if = "is_zero_f32", default)]
    pub text_rise: f32,
    /// How far the superscript snap moved the run's baseline down onto its
    /// base's line, in points; `0.0` when it did not move it. The baseline the
    /// run was drawn on is `bbox.y + snap_shift`: a stack's tests (a fraction's
    /// numerator over its denominator) measure the drawn geometry, which the
    /// snap rewrites. Runtime metadata only, not serialized.
    #[serde(skip)]
    pub snap_shift: f32,
    /// Where parts of the run were drawn, when a reading pass put the run's
    /// box on a row other than its own or joined it with text drawn on
    /// another baseline: see [`DrawnPart`]. Empty when the run's drawn box is
    /// `bbox` with `y + snap_shift`. Runtime metadata only, not serialized.
    #[doc(hidden)]
    #[serde(skip)]
    pub drawn_parts: Vec<DrawnPart>,
    /// The boxes of the glyphs of the run that the pen went back over after
    /// drawing them (ISO 32000-1 §9.4.3), whose advance does not tell how far
    /// they reach. [`Self::bbox`] may not have the last of them: it ends where
    /// the pen was left, by which rows and columns are told apart. Each is in
    /// the frame of `bbox`. Runtime metadata only, not serialized.
    #[doc(hidden)]
    #[serde(skip)]
    pub past_pen: Vec<Rect>,
    /// True when this span's glyphs were drawn **right-to-left** — successive
    /// glyphs placed at decreasing x (the producer stored RTL text in LOGICAL
    /// order and positioned each glyph individually, ISO 32000-1 §14.8.2.3.3
    /// method 1). Such a span's characters are already in logical order, so the
    /// structure-path `push_span_text_bidi` must NOT apply its visual→logical
    /// character reversal to it. Detected from raw draw geometry before any
    /// reading-order sort (`detect_rtl_draw_direction`) and OR-ed through
    /// `merge_adjacent_spans`. Default `false` = VISUAL storage (glyphs drawn
    /// left-to-right, the common case), kept byte-identical. The draw direction
    /// is the only signal that separates logical- from visual-stored RTL when
    /// both use base-form characters (no presentation forms, no `/ReversedChars`).
    #[serde(skip_serializing_if = "is_false", default)]
    pub rtl_draw_logical: bool,
    /// Whether the run holds right-to-left letters in visual order (left to
    /// right as they stand on the page): runs of one glyph each, drawn one
    /// at a time and joined by x, which no pen direction or verdict put in
    /// logical order. The plain-text pass turns such a run to logical order
    /// once, with its line (`reverse_rtl_visual_order_runs`); a pass that
    /// reverses unflagged right-to-left runs already reads it as visual.
    #[serde(skip, default)]
    pub visual_order: bool,
    /// True when the composed text rendering matrix has a negative
    /// determinant — the run is mirrored, so its glyph-up axis is the writing
    /// axis *reflected*, not rotated (`snap_run_rotation` likewise refuses to
    /// snap these so they are never confused with a clean rotation).
    /// [`Self::page_bbox`] reflects the across-axis for such runs instead of
    /// rotating it. Runtime metadata — deliberately not serialized.
    #[serde(skip)]
    pub mirrored: bool,
    /// Clockwise page `/Rotate` (`0`/`90`/`180`/`270`) already folded into
    /// [`Self::bbox`] by span postprocessing; `0` means `bbox` is raw user
    /// space. On a `/Rotate`d page rotated-content bboxes are rewritten into
    /// the displayed frame while `rotation_degrees` keeps the raw content
    /// angle (it is the marker the reading-order passes select on), so
    /// [`Self::page_bbox`] needs this to reconstruct the run frame without
    /// double-transforming. Runtime metadata — deliberately not
    /// serialized.
    #[serde(skip)]
    pub page_rotation_applied: i32,
    /// Provenance of this span's Unicode text — which ISO 32000-1 §9.10.2
    /// mapping tier the font offered, as a
    /// [`MappingProvenance`](crate::model::MappingProvenance). `None` when the
    /// span was not produced by the extractor (synthetic/test spans). A
    /// [`Fallback`](crate::model::MappingProvenance::Fallback) value means the
    /// font carried no mapping resource, so the text is a fabricated glyph-index
    /// echo, not read from the file. Runtime metadata only — deliberately not
    /// serialized (kept out of span JSON so existing output is byte-identical);
    /// bindings surface it through explicit accessors.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub provenance: Option<crate::model::MappingProvenance>,
    /// Whether some of the run's text is an `/ActualText` replacement
    /// (ISO 32000-1:2008 §14.9.4): characters that stand for the glyphs of a
    /// whole marked-content sequence, not each for a glyph of its own, so no
    /// glyph position belongs to one of them. Kept through the merges that
    /// join the run with its neighbours. Runtime metadata, not serialized.
    #[serde(skip)]
    pub replacement_text: bool,
    /// Whether the run's font is a small-caps or an all-caps face, from its
    /// font descriptor's `/Flags` (ISO 32000-1:2008 Table 123: `SmallCap`, bit
    /// 18, and `AllCap`, bit 17). The text is as the codes map it; this says
    /// how it is drawn (§14.8.2.4.3, Table 332: an HTML conversion's
    /// `FontVariant` "shall be SmallCaps if the SmallCap flag is set").
    #[serde(skip_serializing_if = "FontCaps::is_none", default)]
    pub caps: FontCaps,
    /// Whether a clip hides the run: the marks it lays down lie (but for a sliver) outside a
    /// form XObject's `/BBox` (ISO 32000-1 Table 95) or a rectangular
    /// clipping path (§8.5.4) in force where it is drawn. Such text is left
    /// out of a page's reading unless
    /// [`crate::page_read_options::ClippedText::Keep`] keeps it.
    #[serde(skip_serializing_if = "std::ops::Not::not", default)]
    pub clipped: bool,
    /// Tells apart the fonts of a page that name themselves nowhere: `0` for a
    /// font with a name, which [`Self::font_name`] tells apart; for a font held
    /// under the unnamed-font placeholder (one with no `/BaseFont` and no
    /// name of its own, as a Type 3 font with neither a descriptor nor a
    /// `/Name`, ISO 32000-1:2008 Table 112) a number its runs
    /// on the page share and no other such font's runs have. Read when two runs
    /// are judged one face; not written out.
    #[doc(hidden)]
    #[serde(skip)]
    pub font_key: u32,
}

/// How a font draws its letters, from the font descriptor's `/Flags`
/// (ISO 32000-1:2008 Table 123).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum FontCaps {
    /// Neither flag: letters as their codes show them.
    #[default]
    None,
    /// `SmallCap` (bit 18): lowercase codes are drawn as small capitals.
    SmallCap,
    /// `AllCap` (bit 17): the font has no lowercase letters; every letter is
    /// drawn as a capital.
    AllCap,
}

impl FontCaps {
    /// The flag a font descriptor's `/Flags` value sets; `SmallCap` when both
    /// are set (the more specific of the two).
    pub fn from_flags(flags: i32) -> Self {
        if flags & (1 << 17) != 0 {
            FontCaps::SmallCap
        } else if flags & (1 << 16) != 0 {
            FontCaps::AllCap
        } else {
            FontCaps::None
        }
    }

    /// Whether neither flag is set.
    pub fn is_none(&self) -> bool {
        *self == FontCaps::None
    }
}

/// serde skip helper: omit a `false` flag (the common case) from serialized output.
pub(crate) fn is_false(v: &bool) -> bool {
    !*v
}

/// serde skip helper: omit a `0` writing mode (horizontal, the common case)
/// from serialized output so existing fixtures stay unchanged.
pub(crate) fn is_zero_u8(v: &u8) -> bool {
    *v == 0
}

/// serde skip helper: omit a `0.0` rotation (the overwhelming common case) from
/// serialized output so existing fixtures stay unchanged.
pub(crate) fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

/// Where part of a run was drawn: from `rect.x` along the run, the glyphs
/// stand on `rect.y`, `rect.height` tall, at `font_size` (ISO 32000-1 §9.4.4,
/// the text rendering matrix). Reading passes move a script's box onto its
/// base's row and join runs drawn on different baselines; these parts keep
/// what was painted, so the public spans can report it.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrawnPart {
    /// The drawn box of this part, in PDF user space.
    pub rect: Rect,
    /// The font size the part was drawn at.
    pub font_size: f32,
}

impl Default for TextSpan {
    fn default() -> Self {
        Self {
            clipped: false,
            font_key: 0,
            text: String::new(),
            bbox: Rect::default(),
            font_name: "Helvetica".to_string(),
            font_size: 12.0,
            font_weight: FontWeight::Normal,
            is_italic: false,
            is_monospace: false,
            color: Color::black(),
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
            artifact_type: None,
            char_widths: Vec::new(),
            char_x_offsets: Vec::new(),
            heading_level: None,
            rotation_degrees: 0.0,
            bidi_settled: false,
            wmode: 0,
            render_mode: 0,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            past_pen: Vec::new(),
            text_rise: 0.0,
            rtl_draw_logical: false,
            visual_order: false,
            mirrored: false,
            page_rotation_applied: 0,
            provenance: None,
            replacement_text: false,
            caps: FontCaps::None,
        }
    }
}

impl TextSpan {
    /// The heap the span holds: its text and font name, its per-character
    /// widths and origins and its parts, by their allocated capacity.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.text.capacity()
            + self.font_name.capacity()
            + std::mem::size_of::<f32>()
                * (self.char_widths.capacity() + self.char_x_offsets.capacity())
            + std::mem::size_of::<DrawnPart>() * self.drawn_parts.capacity()
            + std::mem::size_of::<Rect>() * self.past_pen.capacity()
    }

    /// The span's own drawn part when [`Self::drawn_parts`] is empty: its box
    /// with the baseline it was drawn on (`bbox.y + snap_shift`).
    pub(crate) fn drawn_part_of_self(&self) -> DrawnPart {
        DrawnPart {
            rect: Rect::new(
                self.bbox.x,
                self.bbox.y + self.snap_shift,
                self.bbox.width,
                self.bbox.height,
            ),
            font_size: self.font_size,
        }
    }

    /// The parts a merge records for this span: its explicit parts, or its
    /// own drawn part when it has none.
    pub(crate) fn drawn_parts_or_own(&self) -> Vec<DrawnPart> {
        if self.drawn_parts.is_empty() {
            vec![self.drawn_part_of_self()]
        } else {
            self.drawn_parts.clone()
        }
    }

    /// Whether the two runs advance the same way: the same angle (within a
    /// degree, whole turns aside), the same writing mode and the same
    /// mirroring. Two runs from one origin in different directions are two
    /// drawings, each along its own text-space axis (ISO 32000-1 §9.4.4),
    /// however alike their boxes, which are kept in each run's own frame.
    pub(crate) fn advances_like(&self, other: &TextSpan) -> bool {
        let turn = (self.rotation_degrees - other.rotation_degrees).rem_euclid(360.0);
        turn.min(360.0 - turn) < 1.0 && self.wmode == other.wmode && self.mirrored == other.mirrored
    }

    /// Whether a reading pass moved this span's box off where it was drawn:
    /// the snap shifted it, or it already holds drawn parts.
    pub(crate) fn drawn_elsewhere(&self) -> bool {
        self.snap_shift != 0.0 || !self.drawn_parts.is_empty()
    }

    /// Record, before `other` is merged into this span, where both were
    /// drawn. The parts exist to undo what the reading passes moved, so
    /// they are recorded only when one side was moved: a merge of runs
    /// that stand where they were drawn (the common case, however their
    /// baselines differ by a fraction of a point) records nothing and
    /// allocates nothing, and the merged span is returned whole, as before.
    pub(crate) fn join_drawn(&mut self, other: &TextSpan) {
        if !self.drawn_elsewhere() && !other.drawn_elsewhere() {
            return;
        }
        if other.drawn_parts.is_empty() {
            self.join_drawn_parts(&[other.drawn_part_of_self()]);
        } else {
            self.join_drawn_parts(&other.drawn_parts);
        }
    }

    /// As [`Self::join_drawn`], given the other span's parts (from
    /// [`Self::drawn_parts_or_own`]), for a merge that cannot borrow it.
    pub(crate) fn join_drawn_parts(&mut self, incoming: &[DrawnPart]) {
        if self.drawn_parts.is_empty() {
            let own = self.drawn_part_of_self();
            // Runs drawn on one baseline need no parts, whatever their
            // sizes: the merged span reports them as it always has.
            if incoming
                .iter()
                .all(|p| (p.rect.y - own.rect.y).abs() <= 0.01)
            {
                return;
            }
            self.drawn_parts.push(own);
        }
        for part in incoming {
            let at = self
                .drawn_parts
                .partition_point(|p| p.rect.x <= part.rect.x);
            // A part that continues the last one on the same baseline at the
            // same size extends it: the list grows only where the baseline
            // changes, and a merge appending from the right stays O(1).
            let appends = at == self.drawn_parts.len();
            if let Some(prev) = self.drawn_parts.last_mut().filter(|_| appends) {
                if (prev.rect.y - part.rect.y).abs() <= 0.01
                    && (prev.font_size - part.font_size).abs() <= 0.01
                {
                    let right = (prev.rect.x + prev.rect.width).max(part.rect.x + part.rect.width);
                    prev.rect.height = prev.rect.height.max(part.rect.height);
                    prev.rect.width = right - prev.rect.x;
                    continue;
                }
            }
            self.drawn_parts.insert(at, *part);
        }
    }

    /// The advance of the spaces the run ends on when word spacing has
    /// stretched its last one (ISO 32000-1 §9.3.3: `Tw` widens each
    /// single-byte code 32): how far [`Self::bbox`] reaches past the run's
    /// last glyph. A justified line's last space is stretched with the rest,
    /// so the run's box can reach the next column on its baseline while its
    /// ink ends a gutter short of it.
    ///
    /// A space is stretched when it is wider than three quarters of the
    /// run's em: a font's own word space is a quarter to a third of an em,
    /// and a monospace font's three fifths. A run padded with plain spaces
    /// (a producer that lays a line out by spaces) draws them as it means
    /// them and gives 0, as does a run whose box's right edge is not where
    /// its last space ends: advances not known glyph by glyph, text that is
    /// not upright and horizontal (its advances do not run along the page's
    /// x), or right-to-left text (its logical last space need not stand at
    /// the right).
    pub(crate) fn trailing_space_advance(&self) -> f32 {
        self.trailing_space_advance_known(
            self.text.chars().count(),
            self.text.chars().any(crate::text::bidi::is_strong_rtl),
        )
    }

    /// [`Self::trailing_space_advance`], given the run's character count and
    /// whether it holds a strong right-to-left character: a caller that keeps
    /// those for a growing run does not read its whole text again.
    pub(crate) fn trailing_space_advance_known(&self, chars: usize, strong_rtl: bool) -> f32 {
        const STRETCHED_SPACE_MIN_EM: f32 = 0.75;
        if self.char_widths.len() != chars
            || self.rotation_degrees != 0.0
            || self.wmode != 0
            || strong_rtl
        {
            return 0.0;
        }
        let last_is_stretched = self
            .text
            .chars()
            .next_back()
            .zip(self.char_widths.last())
            .is_some_and(|(c, &w)| {
                c.is_whitespace() && w > STRETCHED_SPACE_MIN_EM * self.font_size.max(1.0)
            });
        if !last_is_stretched {
            return 0.0;
        }
        self.text
            .chars()
            .rev()
            .zip(self.char_widths.iter().rev())
            .take_while(|(c, _)| c.is_whitespace())
            .map(|(_, w)| *w)
            .sum()
    }

    /// How far the spaces the run starts with, and those it ends with, advance:
    /// by the widths of its characters, or in equal parts of its box where
    /// those are not known.
    pub(crate) fn advance_of_outer_spaces(&self) -> (f32, f32) {
        let is_space = |c: &char| c.is_whitespace();
        let before = self.text.chars().take_while(is_space).count();
        let chars = self.text.chars().count();
        if before == chars {
            return (0.0, 0.0);
        }
        let after = self.text.chars().rev().take_while(is_space).count();
        if self.char_widths.len() == chars {
            let sum = |widths: &[f32]| widths.iter().sum::<f32>();
            (sum(&self.char_widths[..before]), sum(&self.char_widths[chars - after..]))
        } else {
            let each = self.bbox.width / chars as f32;
            (each * before as f32, each * after as f32)
        }
    }

    /// Where the run physically sits on the page.
    ///
    /// [`Self::bbox`] carries the run's own extents: `width` is the advance
    /// along the writing axis and `height` the font size, whatever the
    /// rotation. That is the right frame for measuring the text, and it is the
    /// frame every existing consumer already reads, so it is left alone — but
    /// it means a run drawn with `Tm [0 1 -1 0]` reports a wide, short box for
    /// text that is physically tall and narrow.
    ///
    /// This rotates those extents about the run origin into the same frame
    /// `bbox` lives in. At `rotation_degrees == 0` it returns `bbox`
    /// unchanged, so upright pages cannot move; free angles get the
    /// axis-aligned hull of the rotated box. On a `/Rotate`d page, where span
    /// postprocessing already rewrote `bbox` into the displayed frame
    /// ([`Self::page_rotation_applied`]), the hull is built in that displayed
    /// frame rather than re-rotating the already-mapped rect.
    ///
    /// Mirrors [`crate::elements::PathContent::rendered_bbox`]: a derived accessor
    /// rather than a second stored rectangle that could drift out of sync.
    pub fn page_bbox(&self) -> Rect {
        // An unrotated, unmirrored run's stored box is already its displayed
        // box, so nothing on an ordinary page can move.
        //
        // `mirrored` has to be part of that test, not just `rotation_degrees`.
        // A run drawn with `Tm [1 0 0 -1]` is *reflected*, not rotated:
        // `atan2(0, 1)` is 0, so this returned early and the flag was dead in
        // exactly the case it was added for. Measured at 72 dpi, such a
        // run paints its glyphs entirely below its baseline while the box
        // reported the span above it — the empty half of the page. The x-flip
        // `[-1 0 0 1]` reached the code below only because its angle is 180,
        // and it was correct there, which is what says the reflection handling
        // itself was never the problem.
        if self.rotation_degrees == 0.0 && !self.mirrored {
            return self.bbox;
        }
        // Conjugate the run frame by the clockwise page rotation already
        // applied to `bbox`: the run origin's image is a fixed, known corner
        // of the mapped rect; a rotation conjugates to itself, a mirror to
        // `θ - 2·rot`.
        let rot = self.page_rotation_applied.rem_euclid(360);
        let theta = if self.mirrored {
            self.rotation_degrees - 2.0 * rot as f32
        } else {
            self.rotation_degrees
        }
        .to_radians();
        let (sin, cos) = theta.sin_cos();
        // Writing axis and the across-line axis, the same pair the assembler
        // resolves displacements onto (ISO 32000-1 §9.4.4). A mirrored run
        // (negative determinant) carries its across-axis on the clockwise
        // side of the baseline: v is reflected, not rotated.
        let (ux, uy) = (cos, sin);
        let (vx, vy) = if self.mirrored {
            (sin, -cos)
        } else {
            (-sin, cos)
        };
        let b = self.bbox;
        // Image of the run origin under the applied page rotation — the
        // anchor the run frame pivots about in `bbox`'s current frame.
        let (px, py) = match rot {
            90 => (b.x, b.y + b.height),
            180 => (b.x + b.width, b.y + b.height),
            270 => (b.x + b.width, b.y),
            _ => (b.x, b.y),
        };
        let corners = [
            (b.x, b.y),
            (b.x + b.width, b.y),
            (b.x, b.y + b.height),
            (b.x + b.width, b.y + b.height),
        ]
        .map(|(cx, cy)| {
            let (dx, dy) = (cx - px, cy - py);
            (px + dx * ux + dy * vx, py + dx * uy + dy * vy)
        });

        let min_x = corners.iter().map(|c| c.0).fold(f32::INFINITY, f32::min);
        let max_x = corners
            .iter()
            .map(|c| c.0)
            .fold(f32::NEG_INFINITY, f32::max);
        let min_y = corners.iter().map(|c| c.1).fold(f32::INFINITY, f32::min);
        let max_y = corners
            .iter()
            .map(|c| c.1)
            .fold(f32::NEG_INFINITY, f32::max);
        Rect::new(min_x, min_y, max_x - min_x, max_y - min_y)
    }

    /// Each glyph's x-origin and advance along the baseline, as the span
    /// records them, or `None` when it records neither per-glyph origins nor
    /// per-glyph widths for every glyph.
    ///
    /// [`Self::to_chars`] places its characters by this.
    pub(crate) fn glyph_advances(&self) -> Option<Vec<(f32, f32)>> {
        self.recorded_glyph_advances().or_else(|| {
            // Per-character widths, prefix-summed from the box's left edge.
            (self.char_widths.len() == self.text.chars().count()).then(|| {
                let mut x = self.bbox.x;
                self.char_widths
                    .iter()
                    .map(|&w| {
                        let char_x = x;
                        x += w;
                        (char_x, w)
                    })
                    .collect()
            })
        })
    }

    /// Each glyph's x-origin and advance from the origins the extractor
    /// recorded for every glyph (`char_x_offsets`), or `None` when it did
    /// not record them all.
    ///
    /// Only these follow the TJ adjustments, spacing and scaling the glyphs
    /// were drawn with (§9.4.3, §9.4.4): text search measures a match by
    /// them and by nothing less.
    pub(crate) fn recorded_glyph_advances(&self) -> Option<Vec<(f32, f32)>> {
        self.recorded_advances_up_to(self.bbox.x + self.bbox.width)
    }

    /// [`Self::recorded_glyph_advances`] for a reader that knows of the glyphs
    /// past the pen ([`Self::past_pen`]), one of which may begin there.
    pub(crate) fn recorded_advances_past_the_pen(&self) -> Option<Vec<(f32, f32)>> {
        let ends = self.past_pen.iter().map(|glyph| glyph.x + glyph.width);
        self.recorded_advances_up_to(ends.fold(self.bbox.x + self.bbox.width, f32::max))
    }

    /// Those of [`Self::past_pen`] that are not in [`Self::bbox`]. A turned
    /// run's box lies along its baseline, unturned about its origin.
    pub(crate) fn boxes_past_the_end(&self) -> Vec<Rect> {
        const BOX_ROUNDING: f32 = 0.01;
        let own = self.bbox;
        // The box of vertical writing is not laid along the baseline.
        let angle = if self.wmode == 0 {
            self.rotation_degrees
        } else {
            0.0
        };
        let (sin, cos) = angle.to_radians().sin_cos();
        let is_within = |from: f32, length: f32, whole: f32| {
            from.min(from + length) >= whole.min(0.0) - BOX_ROUNDING
                && from.max(from + length) <= whole.max(0.0) + BOX_ROUNDING
        };
        let is_in = |glyph: &Rect| {
            let (dx, dy) = (glyph.x - own.x, glyph.y - own.y);
            is_within(dx * cos + dy * sin, glyph.width, own.width)
                && is_within(dy * cos - dx * sin, glyph.height, own.height)
        };
        let glyphs = self.past_pen.iter().copied();
        glyphs.filter(|glyph| !is_in(glyph)).collect()
    }

    /// Each box of [`Self::past_pen`] with the glyph that drew it, by the
    /// `origins` of the run's characters: the one that begins where the box
    /// does, the first of several that do but a combining mark only where no
    /// letter does, or else the nearest. In the order of the characters.
    pub(crate) fn past_pen_of(&self, origins: &[f32]) -> Vec<(usize, Rect)> {
        /// Glyphs looked at of many that begin in one place.
        const MOST_IN_PLACE: usize = 8;
        if self.past_pen.is_empty() || origins.is_empty() {
            return Vec::new();
        }
        let mut by_place: Vec<usize> = (0..origins.len()).collect();
        by_place.sort_by(|&a, &b| origins[a].total_cmp(&origins[b]));
        let mut boxes: Vec<usize> = (0..self.past_pen.len()).collect();
        boxes.sort_by(|&a, &b| self.past_pen[a].x.total_cmp(&self.past_pen[b].x));
        let is_mark: Vec<bool> = self
            .text
            .chars()
            .map(unicode_normalization::char::is_combining_mark)
            .collect();
        let is_mark = |of: usize| is_mark.get(of).copied().unwrap_or(false);
        let mut is_taken = vec![false; origins.len()];
        let mut found = Vec::with_capacity(boxes.len());
        let mut at = 0;
        for index in boxes {
            let glyph = self.past_pen[index];
            while at < by_place.len() && origins[by_place[at]] < glyph.x - Self::IN_PLACE {
                at += 1;
            }
            let begin_there = by_place[at..]
                .iter()
                .take_while(|&&of| origins[of] <= glyph.x + Self::IN_PLACE)
                .take(MOST_IN_PLACE);
            let free = begin_there.copied().filter(|&of| !is_taken[of]);
            let first = free.min_by_key(|&of| (is_mark(of), of));
            let of = first.unwrap_or_else(|| {
                let (before, after) = (at.saturating_sub(1), at.min(by_place.len() - 1));
                let distance = |place: usize| (origins[by_place[place]] - glyph.x).abs();
                let is_before = distance(before) < distance(after);
                by_place[if is_before { before } else { after }]
            });
            is_taken[of] = true;
            while at < by_place.len() && is_taken[by_place[at]] {
                at += 1;
            }
            found.push((of, index, glyph));
        }
        found.sort_unstable_by_key(|&(of, index, _)| (of, index));
        let boxes = found.into_iter();
        boxes.map(|(of, _, glyph)| (of, glyph)).collect()
    }

    /// How far apart the origin of a glyph and its box may be by rounding.
    pub(crate) const IN_PLACE: f32 = 0.02;

    fn recorded_advances_up_to(&self, end: f32) -> Option<Vec<(f32, f32)>> {
        let char_count = self.text.chars().count();

        // Preferred path: accurate per-glyph x-origins captured from the
        // spec-aligned char extractor (ISO 32000-1:2008 §9.4.3 / §9.4.4). These
        // carry the real text-space positions, so they do not accumulate the
        // TJ-kerning drift that prefix-summing `char_widths` from `bbox.x`
        // produces. Only taken when the offsets cover every glyph exactly.
        const OFFSET_BBOX_TOLERANCE: f32 = 0.5;
        let offsets_fit_bbox = self.char_x_offsets.iter().all(|&x| {
            x.is_finite()
                && x >= self.bbox.x - OFFSET_BBOX_TOLERANCE
                && x <= end + OFFSET_BBOX_TOLERANCE
        });
        if self.char_x_offsets.len() == char_count && offsets_fit_bbox {
            let has_widths = self.char_widths.len() == char_count;
            let offsets = &self.char_x_offsets;
            let advances: Vec<(f32, f32)> = self
                .text
                .chars()
                .enumerate()
                .map(|(i, _)| {
                    let char_x = offsets[i];
                    // Width preference: the gap to the next offset, then
                    // nominal `char_widths`, then the remainder of the span
                    // bbox for the final glyph.
                    //
                    // The offsets are measured glyph origins, so the distance
                    // between two of them *is* the first one's advance.
                    // `char_widths` is meant to be the same quantity, and when
                    // the two disagree it is the bookkeeping that has drifted:
                    // on a table-of-contents line containing an em dash the
                    // widths ran two entries out of step with the text, pairing
                    // `C` with a 2.67 pt advance where its own is 5.83 while
                    // its offset was exactly right. Those phantom gaps are what
                    // the word-gap clusterer splits on, and
                    // `Coast Guard, Department` came out as
                    // `C|o|ast G|u|ard, D|e|partm|ent`.
                    //
                    // A non-increasing pair is not an advance — visually-stored
                    // RTL and mirrored runs backtrack — so those fall through to
                    // the nominal width unchanged.
                    //
                    // The distance to the next origin is the first glyph's
                    // advance only while the two glyphs are consecutive on one
                    // run. A `Tm` that repositions inside the text object puts
                    // the next origin an arbitrary distance away, and taking
                    // that as an advance makes the glyph before it as wide as
                    // the jump — which closes the gap the word clusterer splits
                    // on. Two footer words set 40 pt apart came out as one word.
                    //
                    // ISO 32000-1:2008 §9.4.4 makes the advance the glyph's own
                    // displacement, and a glyph's displacement is bounded by its
                    // design width: an em is the widest ordinary advance, and
                    // even a stretched inter-word space on justified text stays
                    // well inside `MAX_ADVANCE_EM`. Beyond it the distance is
                    // not an advance, so the nominal width stands.
                    const MAX_ADVANCE_EM: f32 = 1.5;
                    let advance_ceiling = self.font_size * MAX_ADVANCE_EM;
                    let next_gap = if i + 1 < char_count {
                        let d = offsets[i + 1] - char_x;
                        (d.is_finite() && d > 0.0 && d <= advance_ceiling).then_some(d)
                    } else {
                        None
                    };
                    let w = match (next_gap, has_widths) {
                        (Some(d), _) => d,
                        (None, true) => self.char_widths[i],
                        (None, false) => (self.bbox.x + self.bbox.width - char_x).max(0.0),
                    };
                    (char_x, w)
                })
                .collect();
            return Some(advances);
        }
        None
    }

    /// Give each of `chars`, this span's own ([`Self::to_chars`]), the baseline
    /// it was drawn on as its origin, where a reading pass put the span on a
    /// row other than that one. The boxes stay on the row.
    pub(crate) fn mark_drawn_baselines(&self, chars: &mut [TextChar]) {
        // On a quarter-turned page the shift lies along x, and a turned run's
        // box is not on a page line: neither has a row of this kind.
        if !self.drawn_elsewhere()
            || self.rotation_degrees != 0.0
            || matches!(self.page_rotation_applied, 90 | 270)
        {
            return;
        }
        let own = [self.drawn_part_of_self()];
        let parts: &[DrawnPart] = match self.drawn_parts.as_slice() {
            [] => &own,
            // A drop cap is read as a letter of the line it opens, at that
            // line's size: it has no box on its own baseline to go back to.
            [one] if (one.font_size - self.font_size).abs() > 0.01 * self.font_size.abs() => {
                return;
            },
            parts => parts,
        };
        for c in chars {
            let part = parts
                .partition_point(|p| p.rect.x <= c.bbox.x + 0.01)
                .saturating_sub(1);
            c.origin_y = parts[part].rect.y;
        }
    }

    /// Decompose the span into individual characters.
    pub fn to_chars(&self) -> Vec<TextChar> {
        let char_count = self.text.chars().count();
        if char_count == 0 {
            return Vec::new();
        }

        crate::work::add(crate::work::Work::SpanCharsBuilt, char_count);

        // Measured origins and advances when the span has them
        // ([`Self::glyph_advances`]); otherwise uniform division of the box
        // (backward compatible).
        if let Some(advances) = self.glyph_advances() {
            self.text
                .chars()
                .zip(advances)
                .map(|(c, (char_x, w))| TextChar {
                    synthetic: false,
                    sequence: self.sequence,
                    char: c,
                    bbox: Rect::new(char_x, self.bbox.y, w, self.bbox.height),
                    font_name: self.font_name.clone(),
                    font_size: self.font_size,
                    font_weight: self.font_weight,
                    is_italic: self.is_italic,
                    is_monospace: self.is_monospace,
                    color: self.color,
                    stroke_color: None,
                    render_mode: self.render_mode,
                    mcid: self.mcid,
                    origin_x: char_x,
                    origin_y: self.bbox.y,
                    rotation_degrees: self.rotation_degrees,
                    advance_width: w,
                    rendered_advance: w,
                    ascent: DEFAULT_ASCENT_EM * self.font_size,
                    font_ascent: None,
                    font_descent: None,
                    descent: DEFAULT_DESCENT_EM * self.font_size,
                    matrix: Some([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
                    clipped: self.clipped,
                })
                .collect()
        } else {
            let char_width = self.bbox.width / (char_count as f32);
            self.text
                .chars()
                .enumerate()
                .map(|(i, c)| TextChar {
                    synthetic: false,
                    sequence: self.sequence,
                    char: c,
                    bbox: Rect::new(
                        self.bbox.x + (i as f32) * char_width,
                        self.bbox.y,
                        char_width,
                        self.bbox.height,
                    ),
                    font_name: self.font_name.clone(),
                    font_size: self.font_size,
                    font_weight: self.font_weight,
                    is_italic: self.is_italic,
                    is_monospace: self.is_monospace,
                    color: self.color,
                    stroke_color: None,
                    render_mode: self.render_mode,
                    mcid: self.mcid,
                    origin_x: self.bbox.x + (i as f32) * char_width,
                    origin_y: self.bbox.y,
                    rotation_degrees: self.rotation_degrees,
                    advance_width: char_width,
                    rendered_advance: char_width,
                    ascent: DEFAULT_ASCENT_EM * self.font_size,
                    font_ascent: None,
                    font_descent: None,
                    descent: DEFAULT_DESCENT_EM * self.font_size,
                    matrix: Some([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
                    clipped: self.clipped,
                })
                .collect()
        }
    }
}

/// The ascent, in em, given a character whose font supplies no metrics: no
/// font descriptor `/Ascent` (ISO 32000-1:2008 §9.8.1, Table 122) and no AFM
/// values for a standard 14 font. a common reader default; with
/// [`DEFAULT_DESCENT_EM`] it makes a line box of 1.30 em. Every place that
/// builds a character box or font metrics without them uses this pair, so the
/// boxes agree.
pub(crate) const DEFAULT_ASCENT_EM: f32 = 0.95;
/// The descent, in em, given a character whose font supplies no metrics (see
/// `DEFAULT_ASCENT_EM`).
pub(crate) const DEFAULT_DESCENT_EM: f32 = -0.35;

/// A single character with its position and styling.
///
/// NOTE: This is kept for backward compatibility and special use cases.
/// For normal text extraction, prefer TextSpan which represents complete
/// text strings as the PDF provides them.
///
/// ## Transformation Properties (v0.3.1+)
///
/// TextChar now includes transformation information for precise text positioning:
/// - `origin_x`, `origin_y`: Baseline position (where the character sits)
/// - `rotation_degrees`: Text rotation angle
/// - `advance_width`: Distance to the next character along the text's direction
/// - `matrix`: Full 6-element transformation matrix for advanced use cases
///
/// These properties match industry standards.
#[derive(Debug, Clone, serde::Serialize)]
#[cfg_attr(feature = "wasm", serde(rename_all = "camelCase"))]
pub struct TextChar {
    /// The character itself
    pub char: char,
    /// Where the character stands: from its origin along the line by its
    /// advance, and from its baseline up by the font size. It is not the box
    /// of the glyph's ink, which descends below the baseline or ends lower.
    pub bbox: Rect,
    /// Font name/family
    pub font_name: String,
    /// Font size in points
    pub font_size: f32,
    /// Font weight (normal or bold)
    pub font_weight: FontWeight,
    /// Font style: italic or normal
    pub is_italic: bool,
    /// Whether the font is monospaced (from PDF font descriptor FixedPitch flag)
    pub is_monospace: bool,
    /// Text color: the nonstroking (fill) colour in effect when the glyph
    /// was shown, as RGB.
    pub color: Color,
    /// The stroking colour in effect when the glyph was shown (`RG`, `G`,
    /// `K`, `SC`/`SCN`; ISO 32000-1:2008 §8.6.8), as RGB like `color`. It is
    /// the colour a stroked glyph is painted in: rendering modes 1, 2, 5 and
    /// 6 stroke (Table 106), so for mode 1 it is the only ink and `color` is
    /// never painted.
    ///
    /// `None` for a character built from a span ([`TextSpan::to_chars`]),
    /// which does not record it.
    pub stroke_color: Option<Color>,
    /// The text rendering mode `Tr` the glyph was shown with (ISO
    /// 32000-1:2008 §9.3.6, Table 106): 0 fill, 1 stroke, 2 fill then stroke,
    /// 3 neither (invisible, as an OCR layer under a scan), 4–7 the same and
    /// add the glyph to the clipping path. See [`Self::is_visible`]. A
    /// character built from a span carries the span's mode.
    pub render_mode: u8,
    /// Marked Content ID (for Tagged PDFs)
    ///
    /// This field stores the MCID if this character was extracted within
    /// a marked content sequence in a Tagged PDF.
    pub mcid: Option<u32>,

    /// `true` for a character the library inserted rather than read from the
    /// content stream: the space that [`crate::PdfDocument::extract_chars`]
    /// adds where a `TJ` offset makes a word gap. `false` for every character
    /// the stream shows. An inserted character keeps the position, size and
    /// font of the gap it stands for.
    pub synthetic: bool,

    /// The character's place in the content stream: 0 for the first one the
    /// page draws, counting into the form XObjects in the order they are
    /// invoked, and including the spaces the library inserts. The default
    /// order of [`crate::PdfDocument::extract_chars`] is top to bottom;
    /// sorting by this field restores the order the page was drawn in.
    /// A character built later from a span ([`TextSpan::to_chars`]) carries
    /// that span's `sequence` instead, the place of the span's run.
    pub sequence: usize,

    // === Transformation properties (v0.3.1, Issue #27) ===
    /// Baseline origin X coordinate.
    ///
    /// This is the X position where the character's baseline starts,
    /// which is the standard reference point for text positioning in PDFs.
    /// Unlike bbox.x which is the left edge of the glyph, origin_x is
    /// the typographic origin point.
    pub origin_x: f32,

    /// Baseline origin Y coordinate.
    ///
    /// This is the Y position of the character's baseline. For horizontal
    /// text, this is where the bottom of letters like 'a', 'x' sit, while
    /// letters with descenders like 'g', 'y' extend below this line.
    pub origin_y: f32,

    /// Rotation angle in degrees (0-360, clockwise from horizontal).
    ///
    /// Calculated from the text transformation matrix using atan2(b, a).
    /// - 0° = normal horizontal text (left to right)
    /// - 90° = vertical text (top to bottom)
    /// - 180° = upside down text
    /// - 270° = vertical text (bottom to top)
    pub rotation_degrees: f32,

    /// Advance width along the writing direction, whichever way the text runs
    /// on the page.
    ///
    /// Glyph advance width from font metrics (device space).
    ///
    /// This is the advance for the glyph shape only — it does **not** include
    /// character spacing (Tc), word spacing (Tw), or TJ array adjustments.
    /// For word-boundary detection and the full cursor advance including all
    /// spacing, use [`Self::rendered_advance`].
    pub advance_width: f32,

    /// Actual rendered advance to the next character's origin (device space).
    ///
    /// This is the per-glyph cursor advance including character spacing (Tc)
    /// and word spacing (Tw for U+0020), per the PDF spec Tx formula:
    /// `(w0 × Tfs / 1000 + Tc + Tw) × Th` converted to device space.
    ///
    /// TJ array adjustments between strings are **not** folded into this
    /// field.  They are emitted as separate synthetic-space [`TextChar`]s
    /// inserted between the glyphs they affect, so the overall cursor
    /// displacement is correctly represented by walking the full char list.
    ///
    /// The displacement a renderer draws the glyph with, along the writing
    /// direction: the distance between the two origins at any text angle.
    ///
    /// For the last character on a line this falls back to `advance_width`.
    /// Use this field (not `advance_width`) to detect word boundaries:
    /// a gap `next.origin_x − (this.origin_x + this.rendered_advance) > threshold`
    /// reliably identifies inter-word spacing in upright text written left to
    /// right; measure turned or vertical text along its own direction.
    pub rendered_advance: f32,

    /// Distance from the baseline to the top of the typographic glyph box (device space).
    ///
    /// From the font descriptor `/Ascent`; falls back to Adobe AFM values for the 14
    /// standard PDF fonts, then to `DEFAULT_ASCENT_EM` × font_size (a common reader default).
    ///
    /// `bbox.height` is the full em square and does not reflect the font's actual cap
    /// height. Use `origin_y + ascent` for the glyph's true top edge.
    pub ascent: f32,

    /// Distance from the baseline to the bottom of the typographic glyph box (device space, negative).
    ///
    /// From the font descriptor `/Descent`; falls back to Adobe AFM values for the 14
    /// standard PDF fonts, then to −0.35 × font_size (a common reader default).
    ///
    /// `bbox` does not represent the descender region at all (its origin is the
    /// baseline). Use `origin_y + descent` for the glyph's true bottom edge.
    pub descent: f32,

    /// The font's own ascent as a fraction of the em: its descriptor's
    /// `/Ascent` ÷ 1000, or a standard 14 font's built-in metric. `None`
    /// when the font gives neither, so [`Self::ascent`] is the library's
    /// default rather than a value the font declares.
    pub font_ascent: Option<f32>,

    /// The font's own descent as a fraction of the em: its descriptor's
    /// `/Descent` ÷ 1000 as written, or a standard 14 font's built-in metric.
    /// `None` when the font gives neither, so [`Self::descent`] is the
    /// library's default rather than a value the font declares.
    pub font_descent: Option<f32>,

    /// Full transformation matrix [a, b, c, d, e, f].
    ///
    /// The composed text matrix (CTM × Tm) that transforms this character
    /// from text space to device space. Provides complete transformation
    /// info for advanced use cases like re-rendering or precise positioning.
    ///
    /// Matrix layout:
    /// ```text
    /// [ a  b  0 ]
    /// [ c  d  0 ]
    /// [ e  f  1 ]
    /// ```
    /// Where (a,d) = scaling, (b,c) = rotation/skew, (e,f) = translation.
    pub matrix: Option<[f32; 6]>,
    /// Whether a clip hides the glyph: its box lies (but for a sliver) outside a
    /// form XObject's `/BBox` (ISO 32000-1 Table 95) or a rectangular
    /// clipping path (§8.5.4) in force where it is drawn. Such text is left
    /// out of a page's reading unless
    /// [`crate::page_read_options::ClippedText::Keep`] keeps it.
    #[serde(skip_serializing_if = "std::ops::Not::not", default)]
    pub clipped: bool,
}

impl Default for TextChar {
    fn default() -> Self {
        Self {
            clipped: false,
            synthetic: false,
            sequence: 0,
            char: ' ',
            bbox: Rect::default(),
            font_name: "Helvetica".to_string(),
            font_size: 12.0,
            font_weight: FontWeight::Normal,
            is_italic: false,
            is_monospace: false,
            color: Color::black(),
            // The initial graphics state (Table 52): black stroke, mode 0.
            stroke_color: Some(Color::black()),
            render_mode: 0,
            mcid: None,
            origin_x: 0.0,
            origin_y: 0.0,
            rotation_degrees: 0.0,
            advance_width: 0.0,
            rendered_advance: 0.0,
            ascent: DEFAULT_ASCENT_EM * 12.0,
            font_ascent: None,
            font_descent: None,
            descent: DEFAULT_DESCENT_EM * 12.0,
            matrix: Some([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        }
    }
}

impl TextChar {
    /// Whether the glyph is painted: every rendering mode but 3 and 7, which
    /// neither fill nor stroke (ISO 32000-1:2008 Table 106). Invisible text
    /// is still text — an OCR layer under a scan is read through it.
    pub fn is_visible(&self) -> bool {
        !matches!(self.render_mode, 3 | 7)
    }

    /// How far along the line the slant of the text carries the top of the
    /// glyph: nothing for text that is not slanted.
    fn lean(&self) -> (f32, f32) {
        let Some(matrix) = self.matrix else {
            return (0.0, 0.0);
        };
        let [a, b, c, d, ..] = matrix.map(f64::from);
        let (along, area) = (a.hypot(b), (a * d - b * c).abs());
        // The size of the glyph is across the line, and is negative for one
        // that hangs from it.
        let lean = f64::from(self.font_size) * (a * c + b * d) / area;
        let (dx, dy) = ((lean * a / along) as f32, (lean * b / along) as f32);
        if dx.is_finite() && dy.is_finite() {
            (dx, dy)
        } else {
            (0.0, 0.0)
        }
    }

    /// `bbox`, moved.
    fn moved_box(&self, dx: f32, dy: f32) -> crate::geometry::Rect {
        crate::geometry::Rect {
            x: self.bbox.x + dx,
            y: self.bbox.y + dy,
            ..self.bbox
        }
    }

    /// The box of the glyph's marks on the page as it is drawn, for a caller
    /// that asks what the glyph may cover: `bbox`, and for a slanted glyph,
    /// whose top stands beside its box, as far as the top reaches.
    pub(crate) fn marks(&self) -> crate::geometry::Rect {
        let (dx, dy) = self.lean();
        self.bbox.union(&self.moved_box(dx, dy))
    }

    /// [`Self::marks`] of a character whose box may have been turned with a
    /// page that is read upside down, which its matrix is not: the slant
    /// counts both ways.
    #[cfg(feature = "signatures")]
    pub(crate) fn marks_either_way(&self) -> crate::geometry::Rect {
        let (dx, dy) = self.lean();
        self.marks().union(&self.moved_box(-dx, -dy))
    }

    /// Get the rotation angle in radians.
    pub fn rotation_radians(&self) -> f32 {
        self.rotation_degrees.to_radians()
    }

    /// Check if this character is rotated (non-zero rotation).
    pub fn is_rotated(&self) -> bool {
        self.rotation_degrees.abs() > 0.01
    }

    /// Set the transformation matrix and update derived values.
    ///
    /// This method sets the full transformation matrix and automatically
    /// calculates the rotation angle and origin from the matrix components.
    ///
    /// # Arguments
    ///
    /// * `matrix` - A 6-element transformation matrix [a, b, c, d, e, f]
    pub fn with_matrix(mut self, matrix: [f32; 6]) -> Self {
        self.matrix = Some(matrix);
        // Extract origin from translation components
        self.origin_x = matrix[4];
        self.origin_y = matrix[5];
        // Calculate rotation from matrix: atan2(b, a)
        self.rotation_degrees = matrix[1].atan2(matrix[0]).to_degrees();
        self
    }

    /// Get the transformation matrix, computing from basic values if not stored.
    ///
    /// If the matrix was stored during extraction, returns it directly.
    /// Otherwise, reconstructs a basic matrix from origin and rotation.
    ///
    /// # Returns
    ///
    /// A 6-element transformation matrix [a, b, c, d, e, f]
    pub fn get_matrix(&self) -> [f32; 6] {
        if let Some(m) = self.matrix {
            m
        } else {
            // Reconstruct matrix from rotation and origin
            let rad = self.rotation_radians();
            let cos_r = rad.cos();
            let sin_r = rad.sin();
            [cos_r, sin_r, -sin_r, cos_r, self.origin_x, self.origin_y]
        }
    }

    /// Create a simple TextChar with default transformation values.
    ///
    /// This is a convenience constructor for creating TextChar instances
    /// when transformation data is not available (e.g., programmatic creation).
    /// The origin defaults to the bbox position, rotation to 0, and
    /// advance_width to the bbox width.
    pub fn simple(char: char, bbox: Rect, font_name: String, font_size: f32) -> Self {
        Self {
            clipped: false,
            synthetic: false,
            sequence: 0,
            char,
            bbox,
            font_name,
            font_size,
            font_weight: FontWeight::Normal,
            is_italic: false,
            is_monospace: false,
            color: Color::black(),
            stroke_color: Some(Color::black()),
            render_mode: 0,
            mcid: None,
            origin_x: bbox.x,
            origin_y: bbox.y,
            rotation_degrees: 0.0,
            advance_width: bbox.width,
            rendered_advance: bbox.width,
            ascent: DEFAULT_ASCENT_EM * font_size,
            font_ascent: None,
            font_descent: None,
            descent: DEFAULT_DESCENT_EM * font_size,
            matrix: None,
        }
    }
}

/// Font weight classification following PDF spec numeric scale.
///
/// PDF Spec: ISO 32000-1:2008, Table 122 - FontDescriptor
/// Values: 100-900 where 400 = normal, 700 = bold
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, Default)]
#[repr(u16)]
pub enum FontWeight {
    /// Thin (100)
    Thin = 100,
    /// Extra Light (200)
    ExtraLight = 200,
    /// Light (300)
    Light = 300,
    /// Normal (400) - default weight
    #[default]
    Normal = 400,
    /// Medium (500)
    Medium = 500,
    /// Semi Bold (600)
    SemiBold = 600,
    /// Bold (700) - standard bold weight
    Bold = 700,
    /// Extra Bold (800)
    ExtraBold = 800,
    /// Black (900) - heaviest weight
    Black = 900,
}

impl FontWeight {
    /// Check if this weight is considered bold (>= 600).
    ///
    /// Per PDF spec, weights 600+ are semi-bold or bolder.
    pub fn is_bold(&self) -> bool {
        *self as u16 >= 600
    }

    /// Create FontWeight from PDF numeric value.
    ///
    /// Rounds to nearest standard weight value.
    pub fn from_pdf_value(value: i32) -> Self {
        match value {
            ..=150 => FontWeight::Thin,
            151..=250 => FontWeight::ExtraLight,
            251..=350 => FontWeight::Light,
            351..=450 => FontWeight::Normal,
            451..=550 => FontWeight::Medium,
            551..=650 => FontWeight::SemiBold,
            651..=750 => FontWeight::Bold,
            751..=850 => FontWeight::ExtraBold,
            851.. => FontWeight::Black,
        }
    }

    /// Get the numeric PDF value for this weight.
    pub fn to_pdf_value(&self) -> u16 {
        *self as u16
    }
}

/// RGB color representation.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, Default)]
pub struct Color {
    /// Red channel (0.0 - 1.0)
    pub r: f32,
    /// Green channel (0.0 - 1.0)
    pub g: f32,
    /// Blue channel (0.0 - 1.0)
    pub b: f32,
}

impl From<(f32, f32, f32)> for Color {
    /// An `(r, g, b)` triple, as the graphics state keeps a colour.
    fn from((r, g, b): (f32, f32, f32)) -> Self {
        Self { r, g, b }
    }
}

impl Color {
    /// Create a new color.
    pub fn new(r: f32, g: f32, b: f32) -> Self {
        Self { r, g, b }
    }

    /// Create a black color.
    pub fn black() -> Self {
        Self::new(0.0, 0.0, 0.0)
    }

    /// Create a white color.
    pub fn white() -> Self {
        Self::new(1.0, 1.0, 1.0)
    }
}

/// The spans as the library returns them to a caller: each in the geometry it
/// was drawn in (ISO 32000-1 §9.3.7, §9.4.4).
///
/// Inside the library a script's box stands on its base's row, and a merge
/// may join runs drawn on different baselines; the reading passes group by
/// that row. Here each span gets back its drawn baseline, and a span whose
/// parts were drawn on different baselines is cut into one span per part,
/// each with its own box, height and size. The text and its order are kept;
/// only the boxes, and the number of spans, change.
pub(crate) fn into_drawn_frame(spans: Vec<TextSpan>) -> Vec<TextSpan> {
    let mut out = Vec::with_capacity(spans.len());
    for mut span in spans {
        if span.drawn_parts.is_empty() {
            span.bbox.y += span.snap_shift;
            span.snap_shift = 0.0;
            out.push(span);
            continue;
        }
        let parts = std::mem::take(&mut span.drawn_parts);
        span.snap_shift = 0.0;
        debug_assert!(
            parts
                .windows(2)
                .all(|w| w[0].rect.x.partial_cmp(&w[1].rect.x) != Some(std::cmp::Ordering::Greater)),
            "drawn parts out of x order: {parts:?}"
        );
        if parts.len() == 1 {
            // One part (a drop cap, a turned run): its baseline, height and
            // size come back, over the part of it the span covers. A drop
            // cap's box, widened to its line by the reading, shrinks back to
            // its glyph; a span cut from a larger run keeps its own x.
            let part = parts[0].rect;
            let left = span.bbox.x.max(part.x);
            let right = (span.bbox.x + span.bbox.width).min(part.x + part.width);
            // On a quarter-turned page the snap's shift lies along the
            // displayed x, so the row box and the drawn part disagree in x:
            // the drawn part comes back whole.
            let quarter_turned = matches!(span.page_rotation_applied, 90 | 270);
            span.bbox = if quarter_turned {
                part
            } else if right > left {
                Rect::new(left, part.y, right - left, part.height)
            } else {
                Rect::new(span.bbox.x, part.y, span.bbox.width, part.height)
            };
            if parts[0].font_size != 0.0 {
                span.font_size = parts[0].font_size;
            }
            out.push(span);
            continue;
        }
        let chars: Vec<char> = span.text.chars().collect();
        let advances = if span.past_pen.is_empty() {
            span.glyph_advances()
        } else {
            let recorded = span.recorded_advances_past_the_pen();
            recorded.or_else(|| span.glyph_advances())
        };
        let origins: Vec<(f32, f32)> = advances.unwrap_or_else(|| {
            let per = span.bbox.width / chars.len().max(1) as f32;
            (0..chars.len())
                .map(|i| (span.bbox.x + per * i as f32, per))
                .collect()
        });
        if origins.len() != chars.len() {
            // Every glyph needs a place to be cut at; without one the span
            // is returned whole on its first part rather than guessed at.
            debug_assert!(
                false,
                "span {:?} has {} glyph origins for {} chars",
                span.text,
                origins.len(),
                chars.len()
            );
            log::error!(
                "a span drawn on several baselines could not be cut: {} origins for {} chars",
                origins.len(),
                chars.len()
            );
            span.bbox.y = parts[0].rect.y;
            out.push(span);
            continue;
        }
        let part_of = |x: f32| {
            parts
                .partition_point(|p| p.rect.x <= x + 0.01)
                .saturating_sub(1)
        };
        // The text and the per-glyph lists are taken out once, so each piece
        // copies only its own slice of them, not the whole run's.
        let char_widths = std::mem::take(&mut span.char_widths);
        let char_x_offsets = std::mem::take(&mut span.char_x_offsets);
        let drawn_by = if span.past_pen.is_empty() {
            Vec::new()
        } else {
            let origins: Vec<f32> = origins.iter().map(|origin| origin.0).collect();
            span.past_pen_of(&origins)
        };
        span.past_pen = Vec::new();
        span.text = String::new();
        let widths_in_step = char_widths.len() == chars.len();
        let offsets_in_step = char_x_offsets.len() == chars.len();
        let mut start = 0;
        while start < chars.len() {
            let part = if chars[start].is_whitespace() && start > 0 {
                part_of(origins[start - 1].0)
            } else {
                part_of(origins[start].0)
            };
            let mut end = start + 1;
            while end < chars.len() {
                let next = if chars[end].is_whitespace() {
                    part
                } else {
                    part_of(origins[end].0)
                };
                if next != part {
                    break;
                }
                end += 1;
            }
            let mut piece = span.clone();
            piece.text = chars[start..end].iter().collect();
            if widths_in_step {
                piece.char_widths = char_widths[start..end].to_vec();
            }
            if offsets_in_step {
                piece.char_x_offsets = char_x_offsets[start..end].to_vec();
            }
            // The piece's extent over its glyphs, whichever way they advance
            // (a run drawn right to left has its origins decreasing).
            let left = origins[start..end]
                .iter()
                .map(|o| o.0.min(o.0 + o.1))
                .fold(f32::INFINITY, f32::min);
            let right = origins[start..end]
                .iter()
                .map(|o| o.0.max(o.0 + o.1))
                .fold(f32::NEG_INFINITY, f32::max);
            let drawn = parts[part];
            piece.past_pen = of_glyphs(&drawn_by, start..end);
            piece.bbox = Rect::new(left, drawn.rect.y, (right - left).max(0.0), drawn.rect.height);
            if drawn.font_size != 0.0 {
                piece.font_size = drawn.font_size;
            }
            out.push(piece);
            start = end;
        }
    }
    out
}

/// The boxes of the glyphs in `range`, of those [`TextSpan::past_pen_of`] gave.
pub(crate) fn of_glyphs(boxes: &[(usize, Rect)], range: std::ops::Range<usize>) -> Vec<Rect> {
    let before = |end: usize| boxes.partition_point(|&(of, _)| of < end);
    let of_range = &boxes[before(range.start)..before(range.end)];
    of_range.iter().map(|&(_, glyph)| glyph).collect()
}

#[cfg(test)]
#[path = "_tests/text__past_pen_tests.rs"]
mod past_pen_tests;
