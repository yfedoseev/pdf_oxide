//! Text extraction from PDF content streams.
//!
//! This module executes content stream operators to extract positioned
//! text characters with their Unicode mappings, font information,
//! bounding boxes.

#![forbid(unsafe_code)]

use super::replaced_text::{ReplacedRun, ReplacedText};
use super::separate_accents::{combining_form, is_over_the_next_letter};
use super::trailing_spacing::{NotedSpacing, TrailingSpacing};
use crate::cache::{BoundedEntryCache, MutexExt};
use crate::color::cmyk_to_rgb;
use crate::config::ExtractionProfile;
use crate::content::graphics_state::{GraphicsStateStack, Matrix};
use crate::content::operators::{Operator, TextElement};
use crate::content::parse_and_execute_text_only;
use crate::error::Result;
use crate::extract_log_debug;
use crate::fonts::unicode_decode::{DecodePolicy, TextCharIter};
use crate::fonts::FontInfo;
use crate::geometry::Rect;
use crate::layout::text_block::{DEFAULT_ASCENT_EM, DEFAULT_DESCENT_EM};
use crate::limits::Allowance;

/// The gap, in thousandths of an em, a `TJ` number must leave between two
/// glyphs of a tracked run, once the tracking is given back, to part words:
/// a tenth of an em, the word margin other PDF readers use.
const TJ_VISIBLE_WORD_GAP: f32 = 100.0;

/// Decode a show string the way extraction reads it.
///
/// Extraction keeps an unmapped code when the caller asked for it, leaves
/// ligatures whole for `ligature_processor` to expand, and writes a question
/// mark for a code no table resolves.
fn decode_text_to_unicode(bytes: &[u8], font: Option<&FontInfo>) -> String {
    crate::fonts::unicode_decode::decode_text_to_unicode(bytes, font, extraction_decode_policy())
}

/// [`decode_text_to_unicode`], plus which character code gave each `char`.
fn decode_text_with_origins(
    bytes: &[u8],
    font: Option<&FontInfo>,
) -> (String, Vec<crate::fonts::unicode_decode::CharOrigin>) {
    crate::fonts::unicode_decode::decode_text_with_origins(bytes, font, extraction_decode_policy())
}

fn extraction_decode_policy() -> DecodePolicy {
    DecodePolicy {
        preserve_unmapped: preserve_unmapped_glyphs(),
        decompose_ligatures: false,
        question_mark_for_invalid: true,
    }
}
use crate::model::{Color, FontWeight, TextChar, TextSpan};
use crate::object::{Object, ObjectRef};
use crate::pipeline::config::WordBoundaryMode;
use crate::text::{BoundaryContext, CharacterInfo, DocumentScript, WordBoundaryDetector};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Global flag controlling whether glyph-decode sites emit `U+FFFD`
/// (REPLACEMENT CHARACTER) into `extract_text` / `extract_words` /
/// `extract_spans` output.
///
/// The historical default is to silently drop `U+FFFD` chars, which
/// is preserved here for back-compat. Setting `true` makes the
/// high-level accessors consistent with `extract_chars` (which
/// always preserves FFFD) so callers can detect unmapped-glyph
/// pages without diffing the two accessors' outputs.
///
/// `Ordering::Relaxed` is sufficient because every read is gated on
/// `Acquire`-style writes from the setter, and the flag is a single
/// boolean with no other state dependencies.
static PRESERVE_UNMAPPED_GLYPHS: AtomicBool = AtomicBool::new(false);

/// Set the global U+FFFD preservation flag. When `true`, the high-level
/// text accessors (`extract_text` / `extract_words` / `extract_spans`)
/// emit U+FFFD chars for glyphs that map to the REPLACEMENT
/// CHARACTER, matching the behaviour of `extract_chars` which has
/// always preserved them. Returns the previous flag value.
///
/// Resolves the filter divergence where the high-level accessors
/// silently drop FFFD while `extract_chars` keeps them, producing
/// empty `extract_text` output on pages whose visible glyphs all
/// map to FFFD (e.g. the MSAM10 math-symbol font).
///
/// The default is `false` to preserve historical fixture output
/// byte-identical for the no-FFFD-glyph case; downstream callers
/// that want to surface unmapped glyphs to the user opt in by
/// setting `true`.
pub fn set_preserve_unmapped_glyphs(preserve: bool) -> bool {
    PRESERVE_UNMAPPED_GLYPHS.swap(preserve, Ordering::SeqCst)
}

/// Whether a colour that `plan`, the space the resource `name` names, did not
/// convert leaves the reported colour as it was: always for a space with no
/// colour of its own (the `/None` colorant, a Pattern: §8.6.6.4, §8.6.6.5),
/// and for any space the resources define, whose colour the engine could not
/// give exactly — said once — rather than guessed from the component count.
/// A device space keeps its own reading by component count.
fn keeps_colour(
    name: &str,
    plan: &Option<std::sync::Arc<crate::extractors::text_color::ColorSpacePlan>>,
) -> bool {
    use crate::extractors::text_color::ColorSpacePlan;
    match plan.as_deref() {
        Some(ColorSpacePlan::NoColour) => true,
        Some(ColorSpacePlan::Space(_))
            if !matches!(name, "DeviceGray" | "DeviceRGB" | "DeviceCMYK") =>
        {
            crate::extractors::warnings::report_content_skipped(format!(
                "a text colour in colour space /{name} cannot be converted exactly (ISO \
                 32000-1:2008 §8.6); the colour reported is left as it was"
            ));
            true
        },
        _ => false,
    }
}

/// True if the high-level accessors should preserve `U+FFFD` glyphs.
#[inline]
pub(crate) fn preserve_unmapped_glyphs() -> bool {
    PRESERVE_UNMAPPED_GLYPHS.load(Ordering::Relaxed)
}

/// Source of a space decision in the unified pipeline.
///
/// This enum tracks why a space was inserted (or not), which helps with
/// debugging and understanding the text extraction behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceSource {
    /// Space triggered by TJ offset value (negative offset > threshold)
    /// Confidence: 0.95 (explicit PDF positioning signal)
    TjOffset,

    /// Space triggered by geometric gap between spans
    /// Confidence: 0.8 (heuristic based on font metrics)
    GeometricGap,

    /// Space triggered by character transition heuristic (e.g., CamelCase, number->letter)
    /// Confidence: 0.6 (pattern-based heuristic)
    CharacterHeuristic,

    /// Space already present in boundary (no insertion needed)
    /// Confidence: 1.0 (deterministic)
    AlreadyPresent,

    /// No space inserted
    /// Confidence: varies (default when no rule matches)
    NoSpace,

    /// No space: suppressed specifically by the intra-word kerning guard
    /// (a lowercase↔lowercase gap below 0.75× the space-glyph advance). Kept
    /// distinct from `NoSpace` so the per-line bimodal rescue can override
    /// ONLY this purely-geometric suppression, never the semantic ones
    /// (complex-script, CJK, ligature) that also return no-space.
    IntraWordKerning,

    /// Space triggered by WordBoundaryDetector analysis
    /// Confidence: 0.85 (combines TJ offset, geometric, and CJK signals per PDF Spec 9.4.4)
    WordBoundaryAnalysis,
}

/// Result of unified space decision process.
///
/// This struct is the single source of truth for whether a space should be inserted
/// between two text spans. It combines all available signals:
/// - TJ offset values from PDF content stream
/// - Geometric gaps between spans
/// - Character transition heuristics
/// - Existing boundary whitespace
///
/// Per PDF Spec ISO 32000-1:2008, Section 9.4.4 NOTE 6:
/// "The identification of what constitutes a word is unrelated to how the text
/// happens to be grouped into show strings... text strings should be as long as possible."
#[derive(Debug, Clone)]
pub struct SpaceDecision {
    /// Whether a space should be inserted
    pub insert_space: bool,

    /// Source/reason for this decision
    pub source: SpaceSource,

    /// Confidence score (0.0-1.0) indicating certainty
    pub confidence: f32,
}

impl SpaceDecision {
    /// Create a decision to insert a space from a specific source.
    pub fn insert(source: SpaceSource, confidence: f32) -> Self {
        Self {
            insert_space: true,
            source,
            confidence: confidence.clamp(0.0, 1.0),
        }
    }

    /// Create a decision to not insert a space.
    pub fn no_space(source: SpaceSource, confidence: f32) -> Self {
        Self {
            insert_space: false,
            source,
            confidence: confidence.clamp(0.0, 1.0),
        }
    }
}

/// Configuration for text extraction heuristics.
///
/// PDF spec does not define explicit rules for many spacing scenarios.
/// These configurable thresholds allow tuning extraction behavior.
///
/// # PDF Spec Reference
///
/// ISO 32000-1:2008, Section 9.4.4 - Text Positioning operators (TJ, Tj)
/// The spec defines how positioning works but NOT when a position offset
/// represents a word boundary vs. tight kerning.
#[derive(Debug, Clone)]
pub struct TextExtractionConfig {
    /// Extraction profile with document-type-specific thresholds
    ///
    /// When set, this profile overrides individual threshold settings and provides
    /// pre-tuned parameters optimized for specific document types (Academic, Policy,
    /// Government, Form, ScannedOCR, etc.).
    ///
    /// **Default**: None (uses legacy individual thresholds for backward compatibility)
    pub profile: Option<ExtractionProfile>,

    /// Threshold for inserting space characters in TJ arrays.
    ///
    /// **DEPRECATED**: Consider using `profile` with an `ExtractionProfile` or
    /// `word_margin_ratio` with `use_adaptive_tj_threshold` enabled for geometry-based
    /// adaptive thresholds. This field is used as a fallback when font metrics are
    /// unavailable or adaptive thresholds are disabled, and when profile is not set.
    ///
    /// **HEURISTIC**: When a TJ array contains a negative offset (in text space units),
    /// and that offset exceeds this threshold, a space character is inserted.
    ///
    /// In vertical writing a positive offset opens the gap, and is compared
    /// negated.
    ///
    /// **Default**: -120.0 units ≈ 0.12em
    /// - Typical word space: 0.25-0.33em (250-330 units)
    /// - Typical letter kerning: <0.1em (<100 units)
    ///
    /// **Lower values** (e.g., -80): More sensitive, inserts more spaces (may add spurious spaces)
    /// **Higher values** (e.g., -200): Less sensitive, inserts fewer spaces (may miss word boundaries)
    ///
    /// Set to `f32::NEG_INFINITY` to disable space insertion entirely.
    pub space_insertion_threshold: f32,

    /// Word margin ratio for geometry-based adaptive TJ threshold.
    ///
    /// When `use_adaptive_tj_threshold` is true and font metrics are available,
    /// the TJ offset threshold is calculated as:
    /// ```text
    /// adaptive_threshold = -(average_glyph_width * word_margin_ratio)
    /// ```
    ///
    /// This approach adapts to different font sizes and families by using the
    /// actual glyph metrics instead of a static value. This matches pdfplumber's
    /// `word_margin` parameter (default 0.1).
    ///
    /// **Default**: 0.1 (10% of average glyph width)
    ///
    /// **Typical values**:
    /// - 0.05: Tighter spacing (fewer spaces inserted, better for narrow fonts)
    /// - 0.1: Standard word spacing (default, matches pdfplumber)
    /// - 0.15: Looser spacing (more spaces inserted, better for wide fonts)
    ///
    /// **Note**: If font metrics are unavailable, falls back to `space_insertion_threshold`.
    ///
    /// # PDF Spec Reference
    ///
    /// ISO 32000-1:2008, Section 9.4.4 - TJ offsets are in thousandths of em.
    /// Average glyph width is also in thousandths of em, making this ratio
    /// dimensionally correct.
    pub word_margin_ratio: f32,

    /// Enable adaptive TJ threshold based on font geometry.
    ///
    /// When true, uses font metrics to calculate the TJ offset threshold dynamically:
    /// `adaptive_threshold = -(average_glyph_width * word_margin_ratio)`
    ///
    /// This replaces the static `space_insertion_threshold` with a value that adapts
    /// to different font sizes, families, and document layouts.
    ///
    /// **Default**: false (the static `space_insertion_threshold` is used).
    ///
    /// Set to `true` to derive the threshold from the font's glyph widths and
    /// `word_margin_ratio`, with [`TextExtractionConfig::set_adaptive_tj_threshold`]
    /// or [`TextExtractionConfig::with_word_margin_ratio`].
    ///
    /// # Benefits
    ///
    /// - Handles font size variations (8pt vs 24pt documents)
    /// - Adapts to different character widths (serif vs sans-serif, monospace vs proportional)
    /// - Reduces spurious spaces in policy documents with tight kerning
    /// - Maintains word boundary detection in academic documents
    pub use_adaptive_tj_threshold: bool,

    /// Word boundary detection mode for TJ array processing
    ///
    /// Controls whether WordBoundaryDetector is used as:
    /// - Tiebreaker: Only when TJ and geometric signals conflict (default)
    /// - Primary: Before creating TextSpans from tj_character_array
    ///
    /// **Default**: WordBoundaryMode::Tiebreaker (backward compatible)
    pub word_boundary_mode: WordBoundaryMode,
}

impl Default for TextExtractionConfig {
    fn default() -> Self {
        Self {
            profile: None,
            // Default -120.0 (conservative; matches existing
            // ExtractionProfile::CONSERVATIVE for byte-identical
            // back-compat). Callers handling TJ-heavy PDFs that
            // produce `Loremipsumdolorsitamet`-style merged
            // paragraphs can override via
            // `TextExtractionConfig::with_space_threshold(-100.0)` or
            // via the `TJ_HEAVY` extraction profile (see
            // config/extraction_profiles.rs). The default stays at
            // -120 to keep existing output byte-identical.
            //
            // Per-document calibration via gap_statistics is the
            // ideal root-cause fix; it requires a calibration set of
            // documents to validate the threshold against without
            // regressing other inputs.
            space_insertion_threshold: -120.0,
            word_margin_ratio: 0.1,
            use_adaptive_tj_threshold: false,
            word_boundary_mode: WordBoundaryMode::default(),
        }
    }
}

impl TextExtractionConfig {
    /// Create a new configuration with default values.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::extractors::TextExtractionConfig;
    ///
    /// let config = TextExtractionConfig::new();
    /// assert_eq!(config.space_insertion_threshold, -120.0);
    /// ```
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a configuration with custom space insertion threshold.
    ///
    /// # Arguments
    ///
    /// * `threshold` - Negative offset threshold for space insertion (in text space units)
    ///
    /// **Note**: This uses the static threshold. For better results, consider using
    /// `with_word_margin_ratio()` with adaptive thresholds enabled.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::extractors::TextExtractionConfig;
    ///
    /// // More aggressive space insertion
    /// let config = TextExtractionConfig::with_space_threshold(-80.0);
    ///
    /// // Disable space insertion entirely
    /// let no_spaces = TextExtractionConfig::with_space_threshold(f32::NEG_INFINITY);
    /// ```
    pub fn with_space_threshold(threshold: f32) -> Self {
        Self {
            profile: None,
            space_insertion_threshold: threshold,
            word_margin_ratio: 0.1,
            use_adaptive_tj_threshold: false, // Static threshold mode
            word_boundary_mode: WordBoundaryMode::default(),
        }
    }

    /// Create a configuration with custom word margin ratio for adaptive TJ thresholds.
    ///
    /// # Arguments
    ///
    /// * `ratio` - Word margin ratio as fraction of average glyph width (typically 0.05-0.15)
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::extractors::TextExtractionConfig;
    ///
    /// // Standard adaptive thresholds (matches pdfplumber)
    /// let config = TextExtractionConfig::with_word_margin_ratio(0.1);
    ///
    /// // More aggressive (wider thresholds, more spaces)
    /// let aggressive = TextExtractionConfig::with_word_margin_ratio(0.15);
    ///
    /// // More conservative (narrower thresholds, fewer spaces)
    /// let conservative = TextExtractionConfig::with_word_margin_ratio(0.05);
    /// ```
    pub fn with_word_margin_ratio(ratio: f32) -> Self {
        Self {
            profile: None,
            space_insertion_threshold: -120.0, // Fallback value
            word_margin_ratio: ratio,
            use_adaptive_tj_threshold: true, // Adaptive threshold mode
            word_boundary_mode: WordBoundaryMode::default(),
        }
    }

    /// Set the word margin ratio on an existing configuration (builder pattern).
    ///
    /// # Arguments
    ///
    /// * `ratio` - Word margin ratio as fraction of average glyph width
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::extractors::TextExtractionConfig;
    ///
    /// let config = TextExtractionConfig::new()
    ///     .set_word_margin_ratio(0.15);
    /// ```
    pub fn set_word_margin_ratio(mut self, ratio: f32) -> Self {
        self.word_margin_ratio = ratio;
        self.use_adaptive_tj_threshold = true;
        self
    }

    /// Enable or disable adaptive TJ thresholds (builder pattern).
    ///
    /// # Arguments
    ///
    /// * `enabled` - Whether to use adaptive thresholds based on font metrics
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::extractors::TextExtractionConfig;
    ///
    /// // Use static threshold only
    /// let config = TextExtractionConfig::new()
    ///     .set_adaptive_tj_threshold(false);
    /// ```
    pub fn set_adaptive_tj_threshold(mut self, enabled: bool) -> Self {
        self.use_adaptive_tj_threshold = enabled;
        self
    }

    /// Set the extraction profile and apply its threshold configuration (builder pattern).
    ///
    /// This applies the profile's thresholds to the configuration, selecting document-type-specific
    /// parameters for better text extraction quality.
    ///
    /// # Arguments
    ///
    /// * `profile` - An extraction profile (e.g., ACADEMIC, POLICY, FORM)
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::extractors::TextExtractionConfig;
    /// use pdf_oxide::config::ExtractionProfile;
    ///
    /// // Use ACADEMIC profile for research papers
    /// let config = TextExtractionConfig::new()
    ///     .with_profile(ExtractionProfile::ACADEMIC);
    /// ```
    pub fn with_profile(mut self, profile: ExtractionProfile) -> Self {
        // Extract profile settings before moving profile
        let tj_offset = profile.tj_offset_threshold;
        let word_margin = profile.word_margin_ratio;
        let use_adaptive = profile.use_adaptive_threshold;

        // Set profile and apply its thresholds
        self.profile = Some(profile);
        self.space_insertion_threshold = tj_offset;
        self.word_margin_ratio = word_margin;
        self.use_adaptive_tj_threshold = use_adaptive;
        self
    }
}

/// Configuration for span merging behavior.
///
/// These settings control how adjacent text spans are merged together. All
/// thresholds are in PDF points (1/72 inch).
///
/// # Which fields the extractor reads
///
/// Only `column_boundary_threshold_pt`, `severe_overlap_threshold_pt` and
/// `merge_tm_tj_runs` change the result. The word-gap decision is made from
/// the page's own geometry and TJ offsets (ISO 32000-1:2008 §9.4.4) and reads
/// none of `space_threshold_em_ratio`, `conservative_threshold_pt`,
/// `use_adaptive_threshold`, `adaptive_config` or the deprecated email and
/// citation fields: setting them has no effect. They are kept so existing
/// code keeps compiling.
///
/// # Rationale
///
/// PDF content streams don't explicitly mark word boundaries - text can be rendered
/// with arbitrary gaps. These configurable thresholds allow tuning extraction to
/// different document types:
/// - Academic papers: tight column spacing, small gaps between words
/// - Documents with tables: larger gaps to preserve structure
/// - Dense grids (author lists): very small gaps that are still word boundaries
///
/// # References
///
/// Typography standards: word spacing typically 0.25-0.33em (25-33% of font size)
#[derive(Clone, Debug, PartialEq)]
pub struct SpanMergingConfig {
    /// Minimum gap (in multiples of font size) to trigger space insertion.
    ///
    /// **Not read by the extractor; setting it has no effect.**
    ///
    /// When the gap between two spans exceeds this threshold, a space is inserted.
    /// Expressed as a ratio of font size (em).
    ///
    /// **Default**: 0.25
    /// - Based on typography standards: typical word spacing is 0.25-0.33em
    /// - For 12pt font: 0.25em * 12pt = 3pt
    /// - For 10pt font: 0.25em * 10pt = 2.5pt
    ///
    /// **Tuning guidance**:
    /// - Lower values (0.15-0.20): More aggressive space insertion, catches dense layouts
    /// - Higher values (0.33-0.50): Conservative, only clear word boundaries
    pub space_threshold_em_ratio: f32,

    /// Conservative threshold for font transitions (in points).
    ///
    /// **Not read by the extractor; setting it has no effect.** The text below
    /// describes the rule it once controlled.
    ///
    /// Below this gap, don't insert a space even if gap > 0, to avoid spurious spaces
    /// from font metric changes or very tight kerning.
    ///
    /// **Default**: 0.1
    /// - Avoids spaces from font metric alignment issues (very tight threshold)
    /// - Smaller than typical letter spacing in justified text
    /// - Catches actual overlaps/reversals while preserving character adjacency
    ///
    /// **Note**: Changed from 0.3 to 0.1 after regression testing revealed
    /// that 0.3pt was too conservative for policy documents (0.1-0.3pt word spacing),
    /// causing word fusion. Adaptive threshold analysis recommended for future improvement.
    ///
    /// **Tuning guidance**:
    /// - Lower values (0.1-0.2): More aggressive, inserts more spaces
    /// - Higher values (0.5-1.0): Conservative, only clear separations
    pub conservative_threshold_pt: f32,

    /// Column boundary threshold (in points).
    ///
    /// Gaps larger than this indicate column separation and prevent span merging.
    /// Used to preserve document structure (e.g., multi-column layouts, tables).
    ///
    /// **Default**: 5.0
    /// - Typical character width for 10-12pt font: 4-6pt
    /// - Word spacing: 2-4pt
    /// - Column gaps in academic papers: 5-15pt
    /// - Table column gaps: 10-50pt
    ///
    /// **Tuning guidance**:
    /// - Lower values (3.0-4.0): Merge more spans, risk merging across columns
    /// - Higher values (8.0-10.0): Keep columns separate, preserve structure
    pub column_boundary_threshold_pt: f32,

    /// Negative gap threshold for severe overlaps (in points).
    ///
    /// When gaps are negative (spans overlap), values more severe than this
    /// indicate genuine overlap and should prevent merging.
    ///
    /// **Default**: -0.5
    /// - Typical font metric variations: 0 to -0.3pt
    /// - Small overlaps from kerning: -0.3 to -0.5pt
    /// - Real overlap errors: worse than -0.5pt
    ///
    /// **Tuning guidance**:
    /// - Less negative (-0.2, -0.1): More conservative on overlaps
    /// - More negative (-1.0, -2.0): Allow some overlap to merge adjacent text
    pub severe_overlap_threshold_pt: f32,

    /// Enable adaptive threshold analysis (default: true).
    ///
    /// **Not read by the extractor; setting it has no effect.** It once chose
    /// between a fixed `conservative_threshold_pt` and one computed from the
    /// document's gap distribution; neither is consulted now, so
    /// `SpanMergingConfig::legacy()` gives the same word gaps as the default.
    ///
    /// **Default**: true
    ///
    /// # Performance
    ///
    /// Adaptive analysis adds minimal overhead (O(n log n) for gap analysis where n = spans).
    /// Expected overhead: <5% of total extraction time.
    pub use_adaptive_threshold: bool,

    /// Configuration for adaptive threshold analysis.
    ///
    /// **Not read by the extractor; setting it has no effect.**
    ///
    /// Allows fine-tuning the adaptive analysis for specific document types:
    /// - `AdaptiveThresholdConfig::policy_documents()` - For tight spacing
    /// - `AdaptiveThresholdConfig::academic()` - For standard spacing
    /// - `AdaptiveThresholdConfig::aggressive()` - For dense layouts
    /// - `AdaptiveThresholdConfig::conservative()` - For formal documents
    pub adaptive_config: Option<crate::extractors::gap_statistics::AdaptiveThresholdConfig>,

    /// Enable email pattern detection for spacing decisions.
    ///
    /// When true, detects email-like patterns in surrounding text
    /// (e.g., "user@domain" separated by spaces) and applies special spacing rules
    /// to preserve email addresses.
    ///
    /// Per PDF Spec ISO 32000-1:2008 Section 9.10, only extracted text patterns
    /// are used - no domain-specific semantics.
    ///
    /// **Default**: false
    #[deprecated(
        since = "0.3.80",
        note = "word boundaries are not decided by the shape of the text (an address or a link); this has no effect"
    )]
    pub detect_email_patterns: bool,

    /// Multiplier for email pattern threshold detection.
    ///
    /// Controls how aggressively email patterns are detected by adjusting the gap threshold.
    /// A multiplier > 1.0 makes detection more lenient (allows larger gaps to be considered email context).
    /// A multiplier < 1.0 makes detection stricter.
    ///
    /// Calculated as: `email_threshold = geometric_threshold * email_threshold_multiplier`
    ///
    /// **Default**: 2.5
    /// - At 2.5×, handles typical email address separations with spaces
    /// - Typical gap between email parts: 4-8pt (after @, before TLD)
    #[deprecated(
        since = "0.3.80",
        note = "word boundaries are not decided by the shape of the text (an address or a link); this has no effect"
    )]
    pub email_threshold_multiplier: f32,

    /// Enable citation marker detection for spacing decisions.
    ///
    /// When true, detects superscript citation markers (typically smaller font size)
    /// and adjusts spacing rules to preserve citation formatting.
    ///
    /// Per PDF Spec ISO 32000-1:2008 Section 9.10, font size ratios from extracted content
    /// are used for detection.
    ///
    /// **Default**: false
    #[deprecated(
        since = "0.3.80",
        note = "a smaller, raised run is decided by the same word-gap rule as any other; this has no effect"
    )]
    pub detect_citation_markers: bool,

    /// Font size ratio for citation marker detection.
    ///
    /// **Not read by the extractor; setting it has no effect.**
    ///
    /// Citation markers typically have font size between this ratio and 1.0 of the base text.
    /// Values below this ratio are considered citation markers.
    ///
    /// **Default**: 0.75
    /// - Typical citation markers: 70-80% of text font size
    /// - Superscript usually: 50-80% of base font
    #[deprecated(
        since = "0.3.80",
        note = "a smaller, raised run is decided by the same word-gap rule as any other; this has no effect"
    )]
    pub citation_font_size_ratio: f32,

    /// When `false`, each `Tm` operator starts a fresh span regardless of position.
    /// Use this to preserve column boundaries for callers that need per-positioned-run spans
    /// (e.g. pdftotext `-bbox-layout` parity).
    ///
    /// # Warning
    /// Disabling this on character-by-character-positioned PDFs (common in academic typesetting)
    /// can produce very large span counts per page (100× or more).
    ///
    /// Default: `true` (existing behaviour preserved).
    ///
    /// Reference: ISO 32000-1 §9.4.2 / §9.4.4 NOTE 6.
    pub merge_tm_tj_runs: bool,
}

#[allow(deprecated)] // initialises the fields kept for compatibility
impl Default for SpanMergingConfig {
    fn default() -> Self {
        Self {
            space_threshold_em_ratio: 0.25,
            conservative_threshold_pt: 0.1, // Reverted from 0.3 after regression testing
            column_boundary_threshold_pt: 5.0,
            severe_overlap_threshold_pt: -0.5,
            use_adaptive_threshold: true, // Enabled by default for better quality
            adaptive_config: None,
            detect_email_patterns: false,
            email_threshold_multiplier: 2.5,
            detect_citation_markers: false,
            citation_font_size_ratio: 0.75,
            merge_tm_tj_runs: true,
        }
    }
}

#[allow(deprecated)] // initialises the fields kept for compatibility
impl SpanMergingConfig {
    /// Create a new configuration with default values.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::extractors::SpanMergingConfig;
    ///
    /// let config = SpanMergingConfig::new();
    /// assert_eq!(config.space_threshold_em_ratio, 0.25);
    /// ```
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a configuration with aggressive space insertion (for dense layouts).
    ///
    /// Records lower spacing thresholds:
    /// - space_threshold_em_ratio: 0.15 (instead of 0.25)
    /// - conservative_threshold_pt: 0.1 (instead of 0.3)
    ///
    /// The extractor reads neither (see the struct documentation), so the word
    /// gaps are the same as the default's.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::extractors::SpanMergingConfig;
    ///
    /// let config = SpanMergingConfig::aggressive();
    /// ```
    pub fn aggressive() -> Self {
        Self {
            space_threshold_em_ratio: 0.15,
            conservative_threshold_pt: 0.1,
            column_boundary_threshold_pt: 5.0,
            severe_overlap_threshold_pt: -0.5,
            use_adaptive_threshold: false,
            adaptive_config: None,
            detect_email_patterns: false,
            email_threshold_multiplier: 2.5,
            detect_citation_markers: false,
            citation_font_size_ratio: 0.75,
            merge_tm_tj_runs: true,
        }
    }

    /// Create a configuration with conservative space insertion (for formal documents).
    ///
    /// Records higher spacing thresholds:
    /// - space_threshold_em_ratio: 0.33 (instead of 0.25)
    /// - conservative_threshold_pt: 0.3 (instead of 0.1)
    ///
    /// The extractor reads neither (see the struct documentation), so the word
    /// gaps are the same as the default's.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::extractors::SpanMergingConfig;
    ///
    /// let config = SpanMergingConfig::conservative();
    /// ```
    pub fn conservative() -> Self {
        Self {
            space_threshold_em_ratio: 0.33,
            conservative_threshold_pt: 0.3, // Reduced from 0.5 (was too aggressive for policy docs)
            column_boundary_threshold_pt: 5.0,
            severe_overlap_threshold_pt: -0.5,
            use_adaptive_threshold: false,
            adaptive_config: None,
            detect_email_patterns: false,
            email_threshold_multiplier: 2.5,
            detect_citation_markers: false,
            citation_font_size_ratio: 0.75,
            merge_tm_tj_runs: true,
        }
    }

    /// Create a configuration with custom thresholds.
    ///
    /// # Arguments
    ///
    /// * `space_threshold_em` - Space threshold as em ratio (recorded, not read)
    /// * `conservative_pt` - Conservative gap threshold in points (recorded, not read)
    /// * `column_boundary_pt` - Column boundary threshold in points
    /// * `overlap_pt` - Severe overlap threshold in points
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::extractors::SpanMergingConfig;
    ///
    /// let config = SpanMergingConfig::custom(0.2, 0.2, 6.0, -0.3);
    /// ```
    pub fn custom(
        space_threshold_em: f32,
        conservative_pt: f32,
        column_boundary_pt: f32,
        overlap_pt: f32,
    ) -> Self {
        Self {
            space_threshold_em_ratio: space_threshold_em,
            conservative_threshold_pt: conservative_pt,
            column_boundary_threshold_pt: column_boundary_pt,
            severe_overlap_threshold_pt: overlap_pt,
            use_adaptive_threshold: false,
            adaptive_config: None,
            detect_email_patterns: false,
            email_threshold_multiplier: 2.5,
            detect_citation_markers: false,
            citation_font_size_ratio: 0.75,
            merge_tm_tj_runs: true,
        }
    }

    /// Create a configuration with adaptive threshold enabled (default settings).
    ///
    /// Sets `use_adaptive_threshold` and `adaptive_config`, which the extractor
    /// does not read (see the struct documentation), so the word gaps are the
    /// same as the default's. Values recorded:
    /// - space_threshold_em_ratio: 0.25
    /// - conservative_threshold_pt: 0.1
    /// - column_boundary_threshold_pt: 5.0
    /// - severe_overlap_threshold_pt: -0.5
    /// - adaptive_config: AdaptiveThresholdConfig::default()
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::extractors::SpanMergingConfig;
    ///
    /// let config = SpanMergingConfig::adaptive();
    /// assert!(config.use_adaptive_threshold);
    /// ```
    pub fn adaptive() -> Self {
        Self {
            space_threshold_em_ratio: 0.25,
            conservative_threshold_pt: 0.1,
            column_boundary_threshold_pt: 5.0,
            severe_overlap_threshold_pt: -0.5,
            use_adaptive_threshold: true,
            adaptive_config: Some(
                crate::extractors::gap_statistics::AdaptiveThresholdConfig::default(),
            ),
            detect_email_patterns: false,
            email_threshold_multiplier: 2.5,
            detect_citation_markers: false,
            citation_font_size_ratio: 0.75,
            merge_tm_tj_runs: true,
        }
    }

    /// Create a configuration with adaptive threshold and custom settings.
    ///
    /// # Arguments
    ///
    /// * `adaptive_config` - Custom adaptive threshold configuration
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::extractors::{SpanMergingConfig, AdaptiveThresholdConfig};
    ///
    /// let config = SpanMergingConfig::adaptive_with_config(
    ///     AdaptiveThresholdConfig::policy_documents()
    /// );
    /// assert!(config.use_adaptive_threshold);
    /// ```
    pub fn adaptive_with_config(
        adaptive_config: crate::extractors::gap_statistics::AdaptiveThresholdConfig,
    ) -> Self {
        Self {
            space_threshold_em_ratio: 0.25,
            conservative_threshold_pt: 0.1,
            column_boundary_threshold_pt: 5.0,
            severe_overlap_threshold_pt: -0.5,
            use_adaptive_threshold: true,
            adaptive_config: Some(adaptive_config),
            detect_email_patterns: false,
            email_threshold_multiplier: 2.5,
            detect_citation_markers: false,
            citation_font_size_ratio: 0.75,
            merge_tm_tj_runs: true,
        }
    }

    /// Create a configuration using the legacy fixed-threshold approach.
    ///
    /// The extractor reads neither the fixed threshold nor the adaptive switch
    /// (see the struct documentation), so this gives the same word gaps as
    /// `SpanMergingConfig::default()`; it differs only in the fields recorded.
    ///
    /// **Default values**:
    /// - space_threshold_em_ratio: 0.25 (standard word spacing)
    /// - conservative_threshold_pt: 0.1 (tight font metric threshold)
    /// - column_boundary_threshold_pt: 5.0 (standard column separation)
    /// - severe_overlap_threshold_pt: -0.5 (standard overlap tolerance)
    /// - use_adaptive_threshold: false (no automatic adjustment)
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::extractors::SpanMergingConfig;
    ///
    /// let config = SpanMergingConfig::legacy();
    /// assert!(!config.use_adaptive_threshold);
    /// assert_eq!(config.conservative_threshold_pt, 0.1);
    /// ```
    pub fn legacy() -> Self {
        Self {
            space_threshold_em_ratio: 0.25,
            conservative_threshold_pt: 0.1,
            column_boundary_threshold_pt: 5.0,
            severe_overlap_threshold_pt: -0.5,
            use_adaptive_threshold: false, // Fixed thresholds, no adaptive
            adaptive_config: None,
            detect_email_patterns: false,
            email_threshold_multiplier: 2.5,
            detect_citation_markers: false,
            citation_font_size_ratio: 0.75,
            merge_tm_tj_runs: true,
        }
    }
}

/// Unified space decision function - SINGLE SOURCE OF TRUTH for space insertion.
///
/// This function consolidates all space insertion logic into one place per the
/// design principle in the comprehensive plan. It evaluates multiple signals
/// returns a definitive decision about whether to insert a space between spans.
///
/// # Rules (in priority order)
///
/// **Rule 0**: Check if boundary space already exists (from trailing/leading whitespace)
/// - If preceding text ends with space OR following text starts with space, don't insert
/// - Confidence: 1.0 (deterministic)
///
/// **Rule 1**: TJ offset triggered flag
/// - If the TJ processor set the flag due to negative offset > threshold, insert space
/// - This is explicit PDF positioning information
/// - Confidence: 0.95 (highest, explicit signal)
///
/// **Rule 2**: Dual threshold (PDFBox pattern) with document-type adjustment
/// - Calculate both space-width-based and char-width-based thresholds
/// - Adjust thresholds based on document type (Academic/Policy/Mixed)
/// - Use MINIMUM of the two for robustness
/// - If gap exceeds this threshold, insert space
/// - Confidence: 0.8 (geometric measurement)
///
/// **Rule 3**: Character heuristic (CamelCase, number->letter, etc.)
/// - Detect character transitions indicating word boundaries
/// - If heuristic fires, insert space
/// - Confidence: 0.6 (pattern-based)
///
/// **Rule 4**: Conservative threshold (document-type aware)
/// - If gap exceeds conservative threshold (very small), insert space
/// - Catches small intentional gaps that are still word boundaries
/// - Adaptive to document type (Policy uses lower threshold, Academic uses higher)
/// - Confidence: 0.5 (conservative)
///
/// **Default**: No space inserted
///
/// # Document Type Adjustment
///
/// When document_type is provided, thresholds are adjusted:
/// - **Academic** (1.4x multiplier): Higher thresholds for loose spacing
/// - **Policy** (0.6x multiplier): Lower thresholds for tight justified text
/// - **Mixed** (1.0x multiplier): Default/balanced approach
///
/// This matches research findings from LA-PDFText, pdfminer.six, PDFBox, and iText
/// that adaptive thresholds provide better results than fixed values.
///
/// # PDF Spec Reference
///
/// ISO 32000-1:2008, Section 9.4.4 NOTE 6:
/// "The identification of what constitutes a word is unrelated to how the text
/// happens to be grouped into show strings... text strings should be as long as possible."
/// Recover an honest inter-glyph gap for the space-insertion decision.
///
/// Per ISO 32000-1:2008 §9.4.4, the spacing between two glyphs is the
/// text-space displacement between their origins; a word space exists when
/// that displacement reaches the font's space advance. We measure it from
/// the bounding boxes (`raw_gap = next.x − prev.right_edge`).
///
/// When the previous span's font has no explicit `/Widths` array,
/// `FontInfo` substitutes a fixed fallback advance (~0.55 em) that
/// systematically OVER-reports proportional Latin glyphs. That inflates
/// `bbox.width`, pushing `prev.right_edge` past the real glyph end so it can
/// swallow a true word gap and drive `raw_gap` NEGATIVE — glyphs that do not
/// actually overlap appear to. Only in that overlap case do we
/// divide out the fallback inflation (0.55 em ÷ 0.45 em ≈ 1.22) to restore a
/// believable gap.
///
/// Crucially, the correction is applied ONLY when `raw_gap < 0`. When the
/// glyphs do not overlap (`raw_gap ≥ 0`) the layout is already honest
/// must not be second-guessed: inflating a non-overlapping gap manufactures
/// a phantom word space and splits single words that were positioned
/// edge-to-edge — e.g. a CamelCase brand "SalesForce" emitted as
/// "SalesF" + "orce" with `raw_gap == 0` would otherwise be torn into
/// "SalesF orce". (`bbox.width × (1 − 1/1.22)` is the algebraic form of
/// `next.x − (prev.x + width/1.22)` once `raw_gap` is substituted in.)
fn corrected_space_gap(
    raw_gap: f32,
    reliable_widths: bool,
    bbox_width: f32,
    text_empty: bool,
) -> f32 {
    if !reliable_widths && raw_gap < 0.0 && bbox_width > 0.0 && !text_empty {
        raw_gap + bbox_width * (1.0 - 1.0 / 1.22)
    } else {
        raw_gap
    }
}

/// A font name without its subset tag (`QQPMQK+Impact` → `Impact`).
fn strip_subset_tag(name: &str) -> &str {
    if name.len() > 7
        && name.as_bytes()[6] == b'+'
        && name[..6].chars().all(|c| c.is_ascii_uppercase())
    {
        &name[7..]
    } else {
        name
    }
}

/// The most subsets of one family whose cmaps are compared for a donor;
/// a family with more lends none.
const FAMILY_DONOR_CAP: usize = 16;

/// The font of a family whose cmap its subsets agree on: the widest, ties
/// to the smallest name; `None` when two of them read one glyph
/// differently, or when there are more than [`FAMILY_DONOR_CAP`] to compare.
///
/// Each cmap is merged once into one glyph → character map, so the check
/// grows with the entries of the family, not with its pairs.
fn agreed_family_donor(
    family: &str,
    donors: &[Arc<FontInfo>],
    warned: &mut std::collections::HashSet<String>,
) -> Option<Arc<FontInfo>> {
    // Only a program's own Unicode cmap lends: a cmap lent on an earlier
    // pass is no evidence of its own, and a symbol or Mac-roman table reads
    // codes, not characters.
    let mut cmaps: Vec<(&Arc<FontInfo>, &crate::fonts::TrueTypeCMap)> = donors
        .iter()
        .filter(|d| d.embedded_program_has_cmap())
        .filter_map(|d| d.truetype_cmap().map(|c| (d, c)))
        .filter(|(_, c)| c.has_unicode_subtable())
        .collect();
    if cmaps.len() > FAMILY_DONOR_CAP {
        if !warned.insert(family.to_string()) {
            return None;
        }
        log::warn!(
            "{} subsets of '{family}' carry a cmap, more than the {FAMILY_DONOR_CAP} compared; \
             none lends its cmap",
            cmaps.len()
        );
        return None;
    }
    let mut seen: crate::fonts::int_hash::IntMap<u16, char> = Default::default();
    for (_, cmap) in &cmaps {
        crate::work::add(crate::work::Work::FamilyCmapEntries, cmap.len());
        for (gid, c) in cmap.glyph_chars() {
            if *seen.entry(gid).or_insert(c) != c {
                return None;
            }
        }
    }
    cmaps.sort_by(|(a, _), (b, _)| b.base_font.cmp(&a.base_font));
    cmaps
        .into_iter()
        .max_by_key(|(_, c)| c.len())
        .map(|(d, _)| Arc::clone(d))
}

/// Whether `donor`, the font its family's subsets agree on
/// ([`agreed_family_donor`]), reads the codes `recipient`'s /ToUnicode
/// leaves out.
///
/// A subset numbers its glyphs on its own (ISO 32000-1:2008 §9.6.4), so a
/// cmap of another subset is evidence of nothing by itself. It serves only
/// a font whose program can say nothing of its glyphs (no names; it has no
/// cmap, or it would not be asked) and that kept the numbering of the face
/// it was cut from: its program numbers as many glyphs as the donor's, most
/// of its slots left empty, the glyphs it dropped. A subset numbered afresh
/// is compact, and its glyph numbers name other glyphs than the donor's.
/// The recipient's /ToUnicode must then confirm the donor
/// (`FontInfo::tounicode_confirms_glyph_numbering`). Anything less leaves
/// the codes unread rather than read as plausible but unconfirmed letters.
fn family_donor_confirmed(recipient: &FontInfo, donor: &FontInfo) -> bool {
    if !recipient.is_truetype_font || recipient.embedded_program_names_a_character() {
        return false;
    }
    let (Some(own), Some(lent)) = (recipient.embedded_glyph_slots(), donor.embedded_glyph_slots())
    else {
        return false;
    };
    if !own.kept_face_numbering() || own.glyphs != lent.glyphs {
        return false;
    }
    // The donor comes from `agreed_family_donor`, which lends only a
    // program's own Unicode cmap.
    donor
        .truetype_cmap()
        .is_some_and(|cmap| recipient.tounicode_confirms_glyph_numbering(cmap))
}

/// detect whether a glyph's mapped text
/// represents an AGL Latin ligature (`/ff` / `/fi` / `/fl` / `/ffi` /
/// `/ffl`). When the upstream space-emission heuristic processes a
/// glyph adjacent to a ligature, the small intra-word kerning that
/// surrounds the ligature glyph can trigger spurious space
/// insertion (producing `di ff cult` for `difficult`). The detection
/// here lets the heuristic suppress space insertion at ligature
/// boundaries.
///
/// Returns true when the text *is* a bare AGL ligature glyph — a
/// single codepoint in the Latin Ligatures block (U+FB00..U+FB06) or
/// the multi-char ASCII fallback ("ff"/"fi"/"fl"/"ffi"/"ffl"). The
/// suppression at the call site targets the pdfTeX-style emission
/// pattern where the ligature is its own cluster between two
/// intra-word fragments (e.g. "di"→"ﬃ"→"cult" or "di"→"ffi"→"cult").
/// A multi-char cluster that merely starts with a ligature
/// (e.g. "ﬂuid" or "ffective") is a full word whose boundary with the
/// previous span is a legitimate space, so we return false in that
/// case.
#[inline]
pub(crate) fn starts_with_agl_ligature(text: &str) -> bool {
    let mut chars = text.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    // Bare single-codepoint ligature glyph from the Latin Ligatures
    // block.
    if ('\u{FB00}'..='\u{FB06}').contains(&first) && chars.next().is_none() {
        return true;
    }
    // Multi-character AGL outputs from non-PUA fallbacks — match only
    // when the cluster IS the ligature, never when it just begins
    // with one.
    matches!(text, "ff" | "fi" | "fl" | "ffi" | "ffl")
}

/// True for codepoints in the main emoji / pictographic blocks.
///
/// Used only as a word-spacing hint — ISO 32000-1:2008 §9.10 leaves word
/// segmentation to the reader. Deliberately **excludes** arrows
/// (U+2190–U+21FF) and the math-operator blocks so symbolic/technical text is
/// unaffected; restricted to clearly pictographic ranges plus the VS16 emoji
/// presentation selector.
pub(crate) fn is_pictographic(c: char) -> bool {
    matches!(c as u32,
        0x1F300..=0x1FAFF   // Misc & Supplemental Symbols and Pictographs, Ext-A
        | 0x1F000..=0x1F0FF // Mahjong / Dominoes / Playing cards
        | 0x2600..=0x27BF   // Misc Symbols + Dingbats
        | 0xFE0F) // VS16 emoji presentation selector
}

/// Whether `c` belongs to text written without spaces between words: a CJK
/// ideograph, kana, or a CJK or full-width punctuation mark. Hangul is not:
/// Korean is written with spaces between words.
pub(crate) fn is_spaceless_script_char(c: char) -> bool {
    crate::text::script_class::is_spaceless_script_char(c)
}

/// Stands for the gap between two cells of a table in the text a page is
/// read into, where the gap falls between an ideograph and a figure, until
/// [`strip_cjk_digit_boundary_spaces`] has run: a Unicode noncharacter, never
/// a character of a document's text.
pub(crate) const CELL_GAP: char = '\u{FDD0}';

/// Whether [`strip_cjk_digit_boundary_spaces`] drops a space set between `p`
/// and `n`: an ideograph or kana beside an ASCII digit, or a CJK or Hangul
/// character beside an ASCII bracket, either way round.
fn strip_joins(p: char, n: char) -> bool {
    let is_cjk = crate::text::script_class::is_cjk_ideograph_or_kana;
    let is_cjk_or_hangul = crate::text::script_class::is_cjk_or_hangul;
    let is_hug_bracket = |c: char| matches!(c, '(' | ')' | '[' | ']' | '{' | '}');
    (is_cjk(p) && n.is_ascii_digit())
        || (p.is_ascii_digit() && is_cjk(n))
        || (is_cjk_or_hangul(p) && is_hug_bracket(n))
        || (is_hug_bracket(p) && is_cjk_or_hangul(n))
}

/// `table_text` (a table written as text, its cells set two spaces apart or
/// more) with each such gap that [`strip_cjk_digit_boundary_spaces`] would
/// close — an ideograph before a cell opening with a figure, say — written
/// as one [`CELL_GAP`]: the two cells are not a number set in a sentence. A
/// single space is a space inside a cell and is left as it is.
pub(crate) fn mark_cjk_digit_cell_gaps(table_text: &str) -> String {
    let chars: Vec<char> = table_text.chars().collect();
    let mut out = String::with_capacity(table_text.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == ' ' && i > 0 {
            let mut j = i;
            while j < chars.len() && chars[j] == ' ' {
                j += 1;
            }
            if j - i >= 2 && j < chars.len() && strip_joins(chars[i - 1], chars[j]) {
                out.push(CELL_GAP);
            } else {
                out.extend(&chars[i..j]);
            }
            i = j;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Mark the space `text` ends in, before `span` is written after `prev`, as
/// a [`CELL_GAP`] when the two runs stand on one line an em apart or more and
/// the characters either side of the space are ones the strip would join: a
/// column gap of a table set without rules (a label of ideographs, then its
/// value), where a word space in running text is a fraction of an em.
pub(crate) fn mark_wide_script_seam(text: &mut String, prev: &TextSpan, span: &TextSpan) {
    let kept = text.trim_end_matches(' ').len();
    if kept == text.len() || kept == 0 {
        return;
    }
    let (Some(p), Some(n)) =
        (text[..kept].chars().next_back(), span.text.trim_start().chars().next())
    else {
        return;
    };
    if !strip_joins(p, n) {
        return;
    }
    let em = prev.font_size.min(span.font_size).max(1.0);
    let gap = span.bbox.x - (prev.bbox.x + prev.bbox.width);
    let same_line = (span.bbox.y - prev.bbox.y).abs() < 0.5 * em;
    if same_line && gap >= em {
        text.truncate(kept);
        text.push(CELL_GAP);
    }
}

/// `text` with each [`CELL_GAP`], and the spaces around it, one space again.
pub(crate) fn restore_cell_gaps(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == CELL_GAP {
            while out.ends_with(' ') {
                out.pop();
            }
            while chars.peek() == Some(&' ') || chars.peek() == Some(&CELL_GAP) {
                chars.next();
            }
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    out
}

/// Remove an ASCII space sitting directly between a CJK ideograph/kana and an
/// ASCII digit (either direction). In Chinese and Japanese an embedded number
/// attaches to the surrounding ideographs with no space (e.g. "公元前1000年",
/// "10,000年"); some producers — notably headless-browser print-to-PDF — emit a
/// stray space glyph at that script transition. CJK↔CJK and CJK↔letter spacing
/// is left untouched, so genuine word/term spacing is preserved.
///
/// Hangul is deliberately EXCLUDED: Korean, unlike Chinese/Japanese, is written
/// with inter-word spaces, so a space between a Korean syllable and a number is
/// a real word boundary (e.g. "14 예" = "14 cases", "7 예중") — stripping it
/// corrupts the text. Only the space-less scripts (CJK ideographs + kana) are
/// treated as number-adjacent.
pub(crate) fn strip_cjk_digit_boundary_spaces(text: &str) -> String {
    if !text.contains(' ') {
        return text.to_string();
    }
    let is_cjk = |c: char| crate::text::script_class::is_cjk_ideograph_or_kana(c);
    // A bracket hugs its content in every script, so a space between a CJK or
    // Hangul character and an adjacent bracket is a layout artifact, not a word
    // break (e.g. Korean "고양이(학명: …)" / "카투스[*]" — the paren and the
    // reference marker sit flush against the syllable). Hangul IS included here,
    // unlike the digit case above: the digit boundary is a real Korean word
    // break, but the bracket boundary never is. Full-width CJK brackets carry
    // their own spacing and are left alone.
    let is_cjk_or_hangul = crate::text::script_class::is_cjk_or_hangul;
    let is_hug_bracket = |c: char| matches!(c, '(' | ')' | '[' | ']' | '{' | '}');
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == ' ' && i > 0 && i + 1 < chars.len() {
            let (p, n) = (chars[i - 1], chars[i + 1]);
            if (is_cjk(p) && n.is_ascii_digit()) || (p.is_ascii_digit() && is_cjk(n)) {
                i += 1; // drop the artifact space
                continue;
            }
            if (is_cjk_or_hangul(p) && is_hug_bracket(n))
                || (is_hug_bracket(p) && is_cjk_or_hangul(n))
            {
                i += 1; // drop the artifact space hugging a bracket
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

/// Remove an ASCII space that the geometric word-break heuristic injected inside
/// a prime-notation number, e.g. `0′′.28` → `0′′ .28` or `0′′. 28`.
///
/// Arc-second / arc-minute values attach their decimal fraction to the prime
/// without a break (`0′′.28`, `1′′.47`). A prime glyph's metric advance (w0,
/// ISO 32000-1 §9.4.4) is narrow relative to its inked form, so the gap to the
/// following `.NN` reads as wider than a space and the heuristic splits the
/// token. Two artifact positions are repaired:
///   • prime → `.`   (`′ .` → `′.`)
///   • `.` → digit, when the `.` directly follows a prime (`′. 2` → `′.2`)
///
/// Feet-and-inches like `5′ 6″` are left untouched: the space there sits between
/// a prime and a *digit* (not a `.`), which is a genuine measurement boundary.
pub(crate) fn strip_prime_decimal_boundary_spaces(text: &str) -> String {
    if !text.contains(' ') {
        return text.to_string();
    }
    let is_prime = |c: char| matches!(c, '\u{2032}' | '\u{2033}' | '\u{2034}');
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == ' ' && i > 0 && i + 1 < chars.len() {
            let (p, n) = (chars[i - 1], chars[i + 1]);
            // `′ .28` — space between the prime and the decimal point.
            if is_prime(p) && n == '.' {
                i += 1;
                continue;
            }
            // `′. 28` — space between the prime's decimal point and its digits.
            if p == '.' && n.is_ascii_digit() && i >= 2 && is_prime(chars[i - 2]) {
                i += 1;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

/// True when a *full intervening glyph* occupies the horizontal gap between
/// `left` and `right` — e.g. a subscript drawn between a variable and the next
/// symbol (`λᵢr…`), which inflates the `λ`→`r` gap though both share a
/// baseline. It requires an ink box to
/// cover a substantial fraction (>= 35%) of the gap width, so a mere
/// descender/ascender edge of an adjacent glyph clipping the gap band does NOT
/// count. Used by the narrow-word-gap rescue to suppress splitting a math
/// sub/superscript from its base while still recovering ordinary prose word
/// gaps (whose gaps are empty of intervening ink).
#[cfg(test)]
fn gap_has_intervening_glyph(ink_boxes: &[Rect], left: &Rect, right: &Rect) -> bool {
    InkIndex::new(ink_boxes).gap_has_intervening_glyph(left, right)
}

/// The boxes filed in a level's cells, flat: the filled cells in order, each
/// with the end of its boxes in `filed`.
struct InkCells {
    cells: Vec<((i64, i64), u32)>,
    filed: Vec<u32>,
}

impl InkCells {
    /// From `(cell, box)` pairs, in the order the boxes were filed; a cell's
    /// boxes go widest first, boxes of one width in that order.
    fn new(mut entries: Vec<((i64, i64), u32)>, boxes: &[Rect]) -> Self {
        entries.sort_unstable_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| {
                    boxes[b.1 as usize]
                        .width
                        .total_cmp(&boxes[a.1 as usize].width)
                })
                .then_with(|| a.1.cmp(&b.1))
        });
        let mut cells: Vec<((i64, i64), u32)> = Vec::new();
        let mut filed = Vec::with_capacity(entries.len());
        for (cell, i) in entries {
            filed.push(i);
            match cells.last_mut() {
                Some((last, end)) if *last == cell => *end += 1,
                _ => cells.push((cell, filed.len() as u32)),
            }
        }
        Self { cells, filed }
    }

    fn len(&self) -> usize {
        self.cells.len()
    }

    fn boxes_of_cell_at(&self, at: usize) -> &[u32] {
        let start = at.checked_sub(1).map_or(0, |p| self.cells[p].1) as usize;
        &self.filed[start..self.cells[at].1 as usize]
    }

    fn get(&self, cell: &(i64, i64)) -> Option<&[u32]> {
        self.cells
            .binary_search_by(|(c, _)| c.cmp(cell))
            .ok()
            .map(|at| self.boxes_of_cell_at(at))
    }

    /// The filled cells in order, each with its boxes.
    fn iter(&self) -> impl Iterator<Item = (&(i64, i64), &[u32])> {
        self.cells
            .iter()
            .enumerate()
            .map(|(at, (cell, _))| (cell, self.boxes_of_cell_at(at)))
    }
}

/// The page's ink boxes, filed in grids by size, so the test for ink in a gap
/// looks only at the boxes near that gap. Asked of every word gap on the
/// page, the test over all boxes cost the product of the two counts.
///
/// Each box is filed at the level whose cells are at least as large as the
/// box, so it lands in at most four cells: the index holds a few entries per
/// box however large the boxes are. The work all the gap tests of a page may
/// do is budgeted in proportion to the box count; past it, a gap is taken to
/// hold no glyph and a warning says so.
struct InkIndex {
    boxes: Vec<Rect>,
    /// Per level, the boxes filed in each cell, widest first.
    levels: Vec<(u32, InkCells)>,
    budget: std::cell::Cell<u64>,
}

impl InkIndex {
    /// Cell side at level 0, in points: a few glyphs wide, a few lines tall.
    const INK_CELL_SIDE: f64 = 32.0;
    /// Work allowed per box over all the gap tests of a page. A gap test on a
    /// dense page of small type reads a few hundred cell entries, about one
    /// test per box; the budget leaves room for ten times that.
    const WORK_PER_BOX: u64 = 4096;

    fn cell_side(level: u32) -> f64 {
        Self::INK_CELL_SIDE * 2f64.powi(level as i32)
    }

    fn cell(v: f32, side: f64) -> i64 {
        (f64::from(v) / side)
            .floor()
            .clamp(i64::MIN as f64, i64::MAX as f64) as i64
    }

    fn new(ink_boxes: &[Rect]) -> Self {
        // Finite boxes only, each once: a pile of runs at one spot is one
        // box to the test, and must not be checked once per run.
        let mut boxes: Vec<Rect> = ink_boxes
            .iter()
            .filter(|b| {
                b.x.is_finite() && b.y.is_finite() && b.width.is_finite() && b.height.is_finite()
            })
            .copied()
            .collect();
        boxes.sort_by(|a, b| {
            (a.x.to_bits(), a.y.to_bits(), a.width.to_bits(), a.height.to_bits()).cmp(&(
                b.x.to_bits(),
                b.y.to_bits(),
                b.width.to_bits(),
                b.height.to_bits(),
            ))
        });
        boxes.dedup_by(|a, b| a == b);
        let mut by_level: Vec<(u32, Vec<((i64, i64), u32)>)> = Vec::new();
        for (i, b) in boxes.iter().enumerate() {
            let extent = f64::from(b.width.max(b.height).max(0.0));
            let mut level = 0;
            while Self::cell_side(level) < extent {
                level += 1;
            }
            let side = Self::cell_side(level);
            let (x0, x1) = (Self::cell(b.x, side), Self::cell(b.x + b.width.max(0.0), side));
            let (y0, y1) = (Self::cell(b.y, side), Self::cell(b.y + b.height.max(0.0), side));
            let at = match by_level.binary_search_by_key(&level, |(l, _)| *l) {
                Ok(at) => at,
                Err(at) => {
                    by_level.insert(at, (level, Vec::new()));
                    at
                },
            };
            // A box no larger than a cell meets at most two cells a side.
            for cx in x0..=x1.min(x0.saturating_add(1)) {
                for cy in y0..=y1.min(y0.saturating_add(1)) {
                    by_level[at].1.push(((cx, cy), i as u32));
                }
            }
        }
        let budget = (boxes.len() as u64 + 1).saturating_mul(Self::WORK_PER_BOX);
        let levels = by_level
            .into_iter()
            .map(|(level, entries)| (level, InkCells::new(entries, &boxes)))
            .collect();
        Self {
            boxes,
            levels,
            budget: std::cell::Cell::new(budget),
        }
    }

    /// Take `n` units of work from the page's budget; false once it is spent.
    fn spend(&self, n: u64) -> bool {
        let left = self.budget.get();
        if left == 0 {
            return false;
        }
        if left <= n {
            self.budget.set(0);
            let message = "the page's ink boxes took more work than the budget for word-gap \
                           tests; the remaining gaps are taken to hold no intervening glyph"
                .to_string();
            log::warn!("text: {message}");
            crate::extractors::warnings::push_global_warning(
                crate::extractors::warnings::Warning {
                    category: crate::extractors::warnings::WarningCategory::OperatorCapExceeded,
                    page: None,
                    message,
                    spec_section: None,
                },
            );
            return false;
        }
        self.budget.set(left - n);
        true
    }

    /// True when a *full intervening glyph* occupies the horizontal gap
    /// between `left` and `right` — e.g. a subscript drawn between a variable
    /// and the next symbol (`λᵢr…`), which inflates the `λ`→`r` gap though
    /// both share a baseline. It requires an ink box to cover a substantial
    /// fraction (>= 35%) of the gap width, so a mere descender/ascender edge
    /// of an adjacent glyph clipping the gap band does NOT count. Used by the
    /// narrow-word-gap rescue to suppress splitting a math sub/superscript
    /// from its base while still recovering ordinary prose word gaps (whose
    /// gaps are empty of intervening ink).
    fn gap_has_intervening_glyph(&self, left: &Rect, right: &Rect) -> bool {
        self.gap_has_intervening_glyph_from(left, right, f32::NEG_INFINITY)
    }

    /// As [`Self::gap_has_intervening_glyph`], counting only ink whose box
    /// starts at or above `floor`.
    fn gap_has_intervening_glyph_from(&self, left: &Rect, right: &Rect, floor: f32) -> bool {
        let gap_start = left.x + left.width;
        let gap_end = right.x;
        let gap_w = gap_end - gap_start;
        if gap_w.is_nan() || gap_w <= 0.5 {
            return false;
        }
        let band_bottom = left.y.min(right.y);
        let band_top = (left.y + left.height).max(right.y + right.height);
        if band_top.is_nan() || band_bottom.is_nan() || band_top <= band_bottom {
            return false;
        }
        let need = gap_w * 0.35;
        let hit = |b: &Rect| {
            let overlap = (b.x + b.width).min(gap_end) - b.x.max(gap_start);
            overlap > need && b.y < band_top && b.y + b.height > band_bottom && b.y >= floor
        };
        // Widest first: once a box is no wider than the overlap the gap
        // needs, no later box in the cell can supply it.
        let scan = |list: &[u32]| -> Option<bool> {
            let mut seen = 0u64;
            let mut found = false;
            for &i in list {
                let b = &self.boxes[i as usize];
                seen += 1;
                if b.width <= need {
                    break;
                }
                if hit(b) {
                    found = true;
                    break;
                }
            }
            self.spend(seen).then_some(found)
        };
        for (level, cells) in &self.levels {
            let side = Self::cell_side(*level);
            let (x0, x1) = (Self::cell(gap_start, side), Self::cell(gap_end, side));
            let (y0, y1) = (Self::cell(band_bottom, side), Self::cell(band_top, side));
            // Boxes are filed in up to two cells a side, so a box meeting the
            // gap sits in a cell of the gap's range or the one before it.
            let (x0, y0) = (x0.saturating_sub(1), y0.saturating_sub(1));
            let span = |a: i64, b: i64| (b as i128 - a as i128 + 1).max(0) as u128;
            if span(x0, x1) * span(y0, y1) <= cells.len() as u128 {
                for cx in x0..=x1 {
                    for cy in y0..=y1 {
                        if !self.spend(1) {
                            return false;
                        }
                        let Some(list) = cells.get(&(cx, cy)) else {
                            continue;
                        };
                        match scan(list) {
                            Some(true) => return true,
                            Some(false) => {},
                            None => return false,
                        }
                    }
                }
            } else {
                // The gap covers more cells than the level fills: visit the
                // filled ones.
                if !self.spend(cells.len() as u64) {
                    return false;
                }
                for (&(cx, cy), list) in cells.iter() {
                    if (x0..=x1).contains(&cx) && (y0..=y1).contains(&cy) {
                        match scan(list) {
                            Some(true) => return true,
                            Some(false) => {},
                            None => return false,
                        }
                    }
                }
            }
        }
        false
    }
}

/// The text of `run` from its first letter on, and how far that letter stands
/// after the run's start, where the letter carries an accent drawn before it as
/// a glyph of its own; the whole text and 0 otherwise. The two are composed once
/// the runs are joined, so the gap before the run is the one before the letter.
fn from_the_accented_letter(run: &TextSpan) -> (&str, f32) {
    let whole = (run.text.as_str(), 0.0);
    let mut chars = run.text.chars();
    // Read as in a monospaced font: a backtick before a word is a quotation mark
    // more often than an accent. A combining mark, its own combining form, goes
    // on the letter before the run.
    let is_accent = |c| combining_form(c, true).is_some_and(|mark| mark != c);
    if !chars.next().is_some_and(is_accent) || !chars.as_str().starts_with(char::is_alphabetic) {
        return whole;
    }
    if run.char_x_offsets.len() != run.text.chars().count() {
        return (chars.as_str(), 0.0);
    }
    match run.char_x_offsets[..] {
        [accent, letter, ..] if is_over_the_next_letter(run, 0) => {
            (chars.as_str(), letter - accent)
        },
        _ => whole,
    }
}

/// How much wider than a letter-spaced line's tracking a gap must be to be
/// a word gap: poppler's factor for a line of one-character words.
const LETTER_SPACED_WORD_GAP_RATIO: f32 = 1.3;

/// The widest tracking, in em, a letter-spaced line is taken to have; a
/// wider even spacing is a row of one-character cells, a character chart's
/// or a table's (poppler's bound for a line of one-character words).
const LETTER_SPACED_MAX_TRACKING_EM: f32 = 0.4;

/// [`should_insert_space_with_digit_bar`] at the default configuration's bar.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn should_insert_space(
    preceding_text: &str,
    following_text: &str,
    gap_pt: f32,
    font_size: f32,
    font_name: &str,
    fonts: &std::collections::HashMap<String, std::sync::Arc<crate::fonts::FontInfo>>,
    tj_offset_triggered: bool,
    config: &SpanMergingConfig,
    prev_bbox: Option<&crate::geometry::Rect>,
    next_bbox: Option<&crate::geometry::Rect>,
    prev_font_size: f32,
    next_font_size: f32,
) -> SpaceDecision {
    let default_tj = TextExtractionConfig::default().space_insertion_threshold;
    should_insert_space_with_digit_bar(
        preceding_text,
        following_text,
        gap_pt,
        font_size,
        font_name,
        fonts,
        tj_offset_triggered,
        config,
        prev_bbox,
        next_bbox,
        prev_font_size,
        next_font_size,
        digit_pair_bar_pt(default_tj, font_size, 100.0),
        None,
    )
}

/// The gap in user space below which two digits are one number: the displacement
/// of the `TJ` adjustment read as a word gap, `threshold`, which §9.4.4 scales by
/// the font size and the horizontal scaling. A glyph placed by a new text object
/// reads as one placed at the same spot by `TJ`.
fn digit_pair_bar_pt(threshold: f32, font_size: f32, horizontal_scaling: f32) -> f32 {
    threshold.abs() / 1000.0 * font_size.abs() * (horizontal_scaling / 100.0).abs()
}

/// Whether a space belongs between two runs, `digit_bar_pt` being the gap below
/// which two digits are one number ([`digit_pair_bar_pt`]).
#[allow(clippy::too_many_arguments)]
fn should_insert_space_with_digit_bar(
    preceding_text: &str,
    following_text: &str,
    gap_pt: f32,
    font_size: f32,
    font_name: &str,
    fonts: &std::collections::HashMap<String, std::sync::Arc<crate::fonts::FontInfo>>,
    tj_offset_triggered: bool,
    // No switch of the merging config changes a word-gap decision any more
    // (the email and citation rules are gone); kept for the callers.
    _config: &SpanMergingConfig,
    prev_bbox: Option<&crate::geometry::Rect>,
    next_bbox: Option<&crate::geometry::Rect>,
    prev_font_size: f32,
    next_font_size: f32,
    digit_bar_pt: f32,
    // The characters of `preceding_text` where the caller keeps the count;
    // counted here otherwise.
    preceding_chars: Option<usize>,
) -> SpaceDecision {
    // Two digits within the `TJ` bar are one number, whatever the width of the font's
    // space glyph, and however the second was placed (see `digit_pair_bar_pt`).
    let is_digit =
        |c: Option<char>| c.is_some_and(|c| crate::text::numerals::digit_value(c).is_some());
    if !tj_offset_triggered
        && gap_pt <= digit_bar_pt
        && is_digit(preceding_text.chars().next_back())
        && is_digit(following_text.chars().next())
    {
        return SpaceDecision::no_space(SpaceSource::NoSpace, 1.0);
    }

    // PHASE 10: PDF Spec-Compliant Space Detection
    // Per ISO 32000-1:2008 Section 9.4.3 and 9.4.4
    //
    // Text positioning is determined by the text matrix and glyph positioning.
    // Only spec-defined signals are used; linguistic heuristics are excluded.
    //
    // Allowed signals (from PDF Spec):
    // 1. Boundary whitespace: spaces already present in text strings
    // 2. TJ array offsets: negative offsets < -100 thousandths of em
    // 3. Geometric gaps: gaps between character bounding boxes vs font metrics

    // Rule 0: Boundary Space (Section 9.4.3 - Text Showing)
    // Spaces already present in text strings should not be duplicated
    if has_boundary_space(preceding_text, following_text) {
        return SpaceDecision::no_space(SpaceSource::AlreadyPresent, 1.0);
    }

    // Rule 0.3: inside a grapheme cluster or syllable. A combining mark, a
    // joiner, or a letter after its script's own vowel sign, virama or tone
    // mark continues the word: the mark carries its own advance, so the
    // geometric gap and consensus paths below would otherwise emit a
    // spurious word space (the dominant matra→consonant error for Tamil,
    // Bengali and Devanagari). The test is the characters' Unicode
    // properties, alike for every script (`continues_cluster`).
    if let (Some(pc), Some(nc)) =
        (preceding_text.chars().next_back(), following_text.chars().next())
    {
        let base = crate::text::script_class::base_before_last(preceding_text);
        if crate::text::script_class::continues_cluster(base, pc, nc, gap_pt / font_size.max(1.0)) {
            return SpaceDecision::no_space(SpaceSource::NoSpace, 0.9);
        }
        // The danda and double danda close a sentence and hug the word
        // before them, as a full stop does; the span assembler judges them
        // so too.
        if matches!(nc, '\u{0964}' | '\u{0965}')
            && crate::text::complex_script_detector::detect_complex_script(pc as u32).is_some()
        {
            return SpaceDecision::no_space(SpaceSource::NoSpace, 0.9);
        }
    }

    // Rule 0.35: text written without spaces between words (Chinese,
    // Japanese, Thai, Khmer, …). The gap between two such characters is
    // inter-character spacing unless it is most of a full-width cell
    // (`UNSPACED_SEPARATION_EM`): a separation the producer meant within a
    // phrase is drawn as a glyph (the ideographic space, U+3000) and is
    // caught by Rule 0, and one wider than a cell — a tab, a cell, a column
    // on one baseline — sets two tokens apart. Measured against a Latin
    // space of a quarter em, letter-spaced text — a text layer that places
    // every glyph on its own, on a pitch wider than the glyphs — took a
    // space between every pair. The converters' line assembly makes the
    // same judgement for runs it joins (`has_horizontal_gap`).
    if preceding_text
        .chars()
        .next_back()
        .is_some_and(is_spaceless_script_char)
        && following_text
            .chars()
            .next()
            .is_some_and(is_spaceless_script_char)
        && gap_pt <= font_size * crate::text::script_class::UNSPACED_SEPARATION_EM
    {
        return SpaceDecision::no_space(SpaceSource::NoSpace, 0.9);
    }

    // Rule 0.4: Emoji / pictographic → letter boundary.
    // A wide pictographic glyph (e.g. 📄) advances far, so the residual gap to
    // the next token falls below the proportional-font space threshold and the
    // inter-token space would otherwise be dropped (`📄README` instead of
    // `📄 README`). In practice the emoji glyph's right edge abuts the next
    // token (gap ≈ 0). Word boundaries are reader latitude (§9.10), so when an
    // emoji is immediately followed by a letter, keep the space. The
    // `is_alphabetic` requirement on the following char already excludes combined
    // ZWJ/VS emoji sequences (whose next char is a selector or another pictograph,
    // never a letter), so a non-negative gap is the correct gate.
    if gap_pt >= 0.0
        && preceding_text
            .chars()
            .next_back()
            .is_some_and(is_pictographic)
        && following_text
            .chars()
            .next()
            .is_some_and(char::is_alphabetic)
    {
        return SpaceDecision::insert(SpaceSource::GeometricGap, 0.85);
    }

    // Line Break Handling
    // ==============================================================================
    // Line breaks are detected using bbox Y-coordinates (vertical positioning).
    //
    // **No clause is cited here, deliberately.** This read "Per ISO 32000-1:2008
    // Section 5.2 (geometric positioning)", a number the standard does not
    // have. Nothing in ISO 32000-1 specifies how to recover line breaks: §9.4.4
    // gives the glyph displacement that produces the coordinates, and §14.8.2.5
    // says explicitly that identifying word breaks is not specified. The rule
    // below is ours, and citing a clause for it would claim an authority it
    // does not have.
    // Words split across lines need special handling:
    // - Soft hyphen breaks: Previous text ends with '-' → NO space (word continuation)
    // - Hard line breaks: Normal breaks → INSERT space (new word on next line)
    //
    // Spec Reference: Section 5.2 states coordinates are in user space units.
    // Font size is used as reference for vertical gap detection threshold.

    if let (Some(prev_box), Some(next_box)) = (prev_bbox, next_bbox) {
        // Calculate vertical positioning for line break detection.
        // Use Y-coordinate difference (not bottom-to-top gap) to detect actual line breaks.
        // Two spans on the same line have nearly identical Y positions regardless of height.
        let y_diff = (prev_box.y - next_box.y).abs();

        // Line break threshold: if Y positions differ by more than 0.5× font size
        let line_break_threshold = font_size * 0.5;
        let is_line_break = y_diff > line_break_threshold;

        if is_line_break {
            // Verify same-column layout: X-positions within 2× font width
            let same_column = (prev_box.left() - next_box.left()).abs() < (font_size * 2.0);

            if same_column {
                log::debug!(
                    "Detected line break: y_diff={:.2}pt > {:.2}pt threshold, same_column=true",
                    y_diff,
                    line_break_threshold
                );

                // Check if previous text ends with hyphen (soft line break)
                if preceding_text.ends_with('-') {
                    log::debug!(
                        "Soft hyphen detected: '{}' ends with '-', suppressing space insertion",
                        preceding_text
                    );
                    return SpaceDecision::no_space(SpaceSource::NoSpace, 1.0);
                } else {
                    log::debug!("Hard line break detected: inserting space for word continuation");
                    return SpaceDecision::insert(SpaceSource::GeometricGap, 0.9);
                }
            }
        }
    }

    // Consensus-Based Spacing Logic
    // ==============================================================================
    // Per ISO 32000-1:2008 Section 9.4.4 and 9.10:
    // "Determining word boundaries is not specified by PDF."
    // TJ offsets are typographic hints only, not definitive word boundaries.
    //
    // Solution: Require CONSENSUS between multiple PDF-spec-defined signals:
    // - TJ offset signal (explicit typography positioning)
    // - Geometric signal (bounding box analysis)
    // - Strong geometric signal alone is sufficient (gap > 2× threshold)

    // Rule 1: TJ Offset Signal (Section 9.4.3) - PDF-spec explicit signal
    // Calculate font-aware geometric threshold for consensus checking
    let geometric_threshold = if let Some(font_info) = fonts.get(font_name) {
        // Font found: use space glyph width for calculation
        let space_width_units = font_info.get_space_glyph_width(); // in 1000ths of em
        let space_width_pt = (space_width_units / 1000.0) * font_size;
        let mut word_margin_ratio = 0.5; // 50% of space width
                                         // when prev_font_size
                                         // next_font_size differ significantly, we're at a font-run
                                         // boundary (italic → roman, bold → regular, or a font-family
                                         // switch). PdfTeX-typeset titles like
                                         // `Astronomy & Astrophysicsmanuscript no.` exhibit this when
                                         // the writer doesn't emit an explicit space-glyph at the font
                                         // switch. Reduce the threshold by 30% at boundaries so a
                                         // smaller gap suffices to trigger space insertion. The full
                                         // fix (font-name plumbing for italic→roman within same size)
                                         // is tracked in — many italic transitions
                                         // share font_size, so this only catches the size-changing
                                         // subset.
        if (prev_font_size - next_font_size).abs() > 0.5 {
            word_margin_ratio *= 0.7;
        }
        let threshold = space_width_pt * word_margin_ratio;

        log::debug!(
            "Font-aware spacing for '{}' @ {:.1}pt: space_width={:.1}pt, threshold={:.1}pt",
            font_name,
            font_size,
            space_width_pt,
            threshold,
        );

        threshold
    } else {
        // Font not found: fallback to fixed 0.25em threshold
        log::debug!(
            "Font '{}' not found in font map, using default 0.25em threshold for {:.1}pt",
            font_name,
            font_size
        );
        font_size * 0.25
    };

    // suppress space insertion at AGL-
    // ligature boundaries. When the preceding or following text
    // starts with one of the Latin ligature codepoints (U+FB00..U+FB04)
    // or matches the multi-char AGL ligature names, the small kerning
    // gap that surrounds the ligature glyph is NOT a word boundary —
    // it's an intra-word position artefact from pdfTeX-style ligature
    // emission. Inflating the threshold by 1.5× at these positions
    // catches the `di ff cult` → `difficult` repro from issue .
    let ligature_boundary = starts_with_agl_ligature(following_text)
        || preceding_text
            .chars()
            .last()
            .map(|c| ('\u{FB00}'..='\u{FB06}').contains(&c))
            .unwrap_or(false);
    let geometric_threshold = if ligature_boundary {
        geometric_threshold * 1.5
    } else {
        geometric_threshold
    };

    let geometric_suggests_space = gap_pt > geometric_threshold;

    // / B8b: Intra-word kerning guard (letter-letter branch).
    //
    // On TJ-heavy producers (LaTeX, MS Word → PDF) the Primary
    // word-boundary detector hands `should_insert_space` two adjacent
    // clusters like "cha"→"nge", "diffe"→"rent", "equivalen"→"t"
    // whose gap sits just above `geometric_threshold` (= 0.5 ×
    // space-glyph width) but well below a real word gap. The
    // consensus rule below would then emit a spurious space mid-word.
    // Real word gaps in real producers reach one full space-glyph
    // width or sit next to punctuation/digits, both of which fall
    // through this guard.
    //
    // The guard fires regardless of `tj_offset_triggered` because the
    // gap can also be geometric-only (when WordBoundaryDetector splits
    // the cluster but no explicit TJ offset crossed the threshold).
    // See the sibling guard in `process_tj_array_tiebreaker` for the
    // upstream space-as-span insertion path.
    //
    // Ceiling = 1.5 × `geometric_threshold` (= 0.75 × space-glyph width,
    // ≈ 0.2 em for a typical 0.25-em space). Inter-letter kerning is a
    // property of font size — realistic microtype / Word letter-spacing
    // is a few percent of the em and sits just above the 0.5-space-width
    // threshold, never far beyond it. The previous 2.4× ceiling
    // (≈ 1.2 × a full space-glyph advance, ≈ 0.33 em for Helvetica) was
    // far wider than any real kerning and swallowed genuine *tight* word
    // gaps between lowercase words — the dominant cause of
    // "MasterofScience" / "Resultsdriven" gluing on resume-style PDFs
    // that position words via small Td offsets. 1.5× still clears
    // worst-case ~0.19-em intra-word kerning (including the ~0.15-em
    // LaTeX/microtype letter-spacing case) while letting a
    // 0.2-em-and-wider word gap through to the consensus path — the same
    // ~0.18-0.2-em word-break point PyMuPDF / poppler use. Gaps in the
    // overlap zone (wide letter-tracking in titles, ~0.28 em) are not
    // separable from real word gaps by magnitude alone and fall through.
    //
    // Only fires when the font is available so the threshold is
    // computed from the font's own space-glyph advance — the no-font
    // fallback (`font_size * 0.25`) is a wider, deliberately
    // conservative value that already separates real word gaps from
    // kerning at the consensus level.
    let kerning_guard_threshold = if fonts.contains_key(font_name) {
        Some(geometric_threshold * 1.5)
    } else {
        None
    };
    if let Some(thr) = kerning_guard_threshold {
        if gap_pt < thr {
            let prev_last = preceding_text.chars().last();
            let next_first = following_text.chars().next();
            if let (Some(pc), Some(nc)) = (prev_last, next_first) {
                // Both letters and neither a capital: intra-word kerning sits
                // between the letters of a word in any script, Arabic, Thai or
                // Devanagari letters (which have no case) as much as
                // lowercase Latin. Word boundaries in professional PDFs often
                // involve a capital (headings, abbreviations, proper nouns) —
                // those fall through to the consensus path, avoiding
                // word-gluing like "APPENDIXA" or "OLIVERA.".
                let inside_a_word =
                    |c: char| c.is_alphabetic() && !c.is_uppercase() && !c.is_numeric();
                if inside_a_word(pc) && inside_a_word(nc) {
                    log::debug!(
                        "intra-word kerning guard: suppressing space between '{pc}' and '{nc}' (gap={gap_pt:.2}pt < {thr:.2}pt, threshold = 0.75× space-glyph width)"
                    );
                    return SpaceDecision::no_space(SpaceSource::IntraWordKerning, 0.9);
                }
            }
        }
    }

    // Consensus checking
    // Only insert space if BOTH signals agree OR geometric signal is very strong
    // This reduces false positives in justified text where TJ offsets are arbitrary
    if tj_offset_triggered && geometric_suggests_space {
        // HIGH CONFIDENCE: Both TJ and geometric signals agree
        log::debug!(
            "Space decision: CONSENSUS - both TJ and geometric signals triggered (gap={:.2}pt > {:.2}pt) - inserting space",
            gap_pt,
            geometric_threshold
        );
        return SpaceDecision::insert(SpaceSource::TjOffset, 1.0);
    }

    // TJ offset with relaxed geometric confirmation
    // In tight typesetting (e.g., LaTeX academic papers), word gaps are narrower than
    // the standard 50% space-width threshold. When the PDF producer explicitly encoded
    // a TJ offset, accept a lower geometric bar (25% of space width).
    if tj_offset_triggered && gap_pt > geometric_threshold * 0.5 {
        log::debug!(
            "Space decision: TJ + relaxed geometric (gap={:.2}pt > {:.2}pt relaxed threshold) - inserting space",
            gap_pt,
            geometric_threshold * 0.5
        );
        return SpaceDecision::insert(SpaceSource::TjOffset, 0.9);
    }

    // WordBoundaryDetector tiebreaker when TJ and geometric signals conflict
    // Per ISO 32000-1:2008 Section 9.4.4, use multiple signals to determine word boundaries
    if tj_offset_triggered != geometric_suggests_space {
        if let (Some(prev_box), Some(next_box)) = (prev_bbox, next_bbox) {
            let (characters, context) = build_boundary_characters(
                preceding_text,
                following_text,
                prev_box,
                next_box,
                font_size,
                tj_offset_triggered,
                preceding_chars,
            );

            // Use WordBoundaryDetector with geometric gap ratio matching our threshold
            // OPTIMIZATION: Detect document script profile to skip unnecessary detectors
            let script = DocumentScript::detect_from_characters(&characters);
            let detector = WordBoundaryDetector::new()
                .with_document_script(script)
                .with_geometric_gap_ratio(0.5);
            let boundaries = detector.detect_word_boundaries(&characters, &context);

            if !boundaries.is_empty() {
                log::debug!(
                    "Space decision: WordBoundaryDetector resolved conflict (TJ={}, geo={}) - inserting space",
                    tj_offset_triggered,
                    geometric_suggests_space
                );
                return SpaceDecision::insert(SpaceSource::WordBoundaryAnalysis, 0.85);
            }
        }
    }

    // Strong geometric signal alone.
    //
    // `geometric_threshold` is already `space_width_pt * 0.5`. A gap that
    // clears this threshold is >= 50 % of the font's own space-glyph
    // advance, which is what pdfium (Chrome/pypdfium2) uses as the
    // word-break heuristic in its default text-extraction path —
    // the reason pdf_oxide was glueing adjacent words like
    // "atBirmingham", "LIFESCIENCESRESEARCH", "STATIONFREEDOM",
    // "proteincrystals" before this change. The previous 2× multiplier
    // required gaps >= 100 % of a full space glyph, which is stricter
    // than the gaps modern tightly-kerned typesetters emit between
    // real words (often 60-80 % of a space glyph).
    //
    // Intra-word kerning and letter-spacing adjustments are well below
    // 50 % of a space glyph (typically under 5 % of font-size), so
    // lowering this threshold does not produce false word breaks
    // inside words. Pure digit-digit sequences are separately protected
    // in the value/token branch below via `digit_digit_gap_ok`.

    if gap_pt > geometric_threshold {
        log::debug!(
            "Space decision: STRONG GEOMETRIC - gap={:.2}pt > {:.2}pt threshold - inserting space",
            gap_pt,
            geometric_threshold
        );
        return SpaceDecision::insert(SpaceSource::GeometricGap, 0.95);
    }

    // Separate token detection: when two spans have a positive gap and look like
    // distinct values (not fragments of the same word), insert a space.
    //
    // This catches adjacent table cell values like "$0.00" "$0.00" that have small
    // gaps (1-2pt) which fall below the standard geometric threshold but are clearly
    // separate tokens. Word fragments within the same word have zero or near-zero
    // gaps; any meaningful positive gap between non-fragment tokens indicates a
    // word boundary.
    //
    // Heuristic: gap > 0 AND spans look like separate tokens based on boundary characters.
    // Use near-zero threshold for currency boundaries (any positive gap = separate)
    let min_token_gap = 0.01; // Essentially any positive gap triggers token check
    if gap_pt > min_token_gap {
        let prev_last = preceding_text.chars().last();
        let next_first = following_text.chars().next();

        if let (Some(pc), Some(nc)) = (prev_last, next_first) {
            // Separate value tokens: digit/currency/punctuation boundaries that
            // indicate two distinct values rather than fragments of one word.
            // Examples: "$0.00" + "$0.00", "100" + "200", "Subtotal" + "$500.00"
            // Digits of any script (`100`, `١٠٠`, `१००`), not the CJK
            // numerals, which are letters inside running text.
            let digit = |c: char| crate::text::numerals::digit_value(c).is_some();
            let prev_is_value_end = digit(pc) || pc == '%' || pc == ')' || pc == ']';

            // Pure digit→digit boundaries require a larger gap than the
            // global `min_token_gap`: a long number emitted as multiple
            // spans (e.g. due to glyph-level kerning, TJ positioning
            // rounding or letter-spacing) can have a small positive gap
            // between adjacent digit spans, which must NOT become "123 456".
            let digit_digit = digit(nc) && digit(pc);
            let digit_digit_gap_ok = !digit_digit || gap_pt > digit_bar_pt;

            let next_is_value_start = nc == '$'
                || nc == '('
                || nc == '['
                || (nc == '-' && following_text.len() > 1)
                || (digit(nc) && prev_is_value_end && digit_digit_gap_ok);

            // Also detect: any text followed by currency symbol
            // e.g., "Subtotal" + "$500.00" or "49" + "$0.00"
            let text_then_currency =
                (pc.is_alphabetic() || digit(pc)) && (nc == '$' || nc == '€' || nc == '£');

            if (prev_is_value_end && next_is_value_start) || text_then_currency {
                log::debug!(
                    "Space decision: SEPARATE VALUES - gap={:.2}pt > {:.2}pt min, prev='{}', next='{}' - inserting space",
                    gap_pt,
                    min_token_gap,
                    crate::utils::safe_suffix(preceding_text, 5),
                    crate::utils::safe_prefix(following_text, 5),
                );
                return SpaceDecision::insert(SpaceSource::GeometricGap, 0.85);
            }
        }
    }

    // Default: No space
    // Per ISO 32000-1:2008 Section 9.10, when PDF doesn't encode a clear word boundary,
    // we cannot reliably recover it. Requiring consensus prevents false positives in justified text.
    log::trace!(
        "Space decision: Insufficient consensus (TJ={}, gap={:.2}pt <= {:.2}pt) - no space",
        tj_offset_triggered,
        gap_pt,
        geometric_threshold
    );
    SpaceDecision::no_space(SpaceSource::NoSpace, 1.0)
}

/// Check if a boundary between spans already has whitespace.
///
/// Returns true if:
/// - The preceding text ends with whitespace, OR
/// - The following text starts with whitespace
///
/// This prevents double-spacing when text already contains space characters.
fn has_boundary_space(preceding: &str, following: &str) -> bool {
    // Use ends_with/starts_with patterns instead of .chars().last() to avoid
    // O(n) iteration over the entire accumulated text
    let has_trailing_space = preceding.ends_with(|c: char| c.is_whitespace());
    let has_leading_space = following.starts_with(|c: char| c.is_whitespace());

    has_trailing_space || has_leading_space
}

/// The page's Default* colour space (§8.6.5.6) that stands in for the device
/// space `space`, as a resource name; `None` for any other space.
fn default_space_key(space: &str) -> Option<&'static str> {
    match space {
        "DeviceGray" => Some("DefaultGray"),
        "DeviceRGB" => Some("DefaultRGB"),
        "DeviceCMYK" => Some("DefaultCMYK"),
        _ => None,
    }
}

/// Build CharacterInfo for word boundary analysis between two text segments.
///
/// Creates minimal character info for the last character of the preceding text
/// and the first character of the following text. This allows WordBoundaryDetector
/// to determine if a word boundary exists between two spans.
///
/// Per ISO 32000-1:2008 Section 9.4.4, word boundaries can be identified through:
/// - TJ array offsets (passed via tj_offset_triggered)
/// - Geometric gaps between glyphs (calculated from bbox positions)
/// - Space characters in the text stream
/// - CJK character transitions
fn build_boundary_characters(
    prev_text: &str,
    next_text: &str,
    prev_bbox: &Rect,
    next_bbox: &Rect,
    font_size: f32,
    tj_offset_triggered: bool,
    // `prev_text`'s characters where the caller keeps the count.
    prev_chars: Option<usize>,
) -> (Vec<CharacterInfo>, BoundaryContext) {
    let prev_last_char = prev_text.chars().last().unwrap_or(' ');
    let next_first_char = next_text.chars().next().unwrap_or(' ');

    // Each glyph's advance, estimated from the run's box and its number of
    // characters. A count of bytes made an ideograph (three bytes) a third
    // of its drawn advance and inflated the gap after it into a word break.
    let prev_char_count = prev_chars.unwrap_or_else(|| {
        crate::work::add(crate::work::Work::MergeChars, prev_text.len());
        prev_text.chars().count()
    });
    let prev_char_count = prev_char_count.max(1) as f32;
    let prev_char_width = prev_bbox.width / prev_char_count;
    let prev_last_x = prev_bbox.x + prev_bbox.width - prev_char_width;

    let next_char_count = next_text.chars().count().max(1) as f32;
    let next_char_width = next_bbox.width / next_char_count;

    // Build CharacterInfo for boundary analysis
    let characters = vec![
        CharacterInfo {
            code: prev_last_char as u32,
            glyph_id: None,
            width: prev_char_width,
            x_position: prev_last_x,
            // Convert TJ trigger to offset value: -200 indicates word boundary
            tj_offset: if tj_offset_triggered {
                Some(-200)
            } else {
                None
            },
            font_size,
            is_ligature: false, // Not relevant for tiebreaker mode
            original_ligature: None,
            protected_from_split: false,
        },
        CharacterInfo {
            code: next_first_char as u32,
            glyph_id: None,
            width: next_char_width,
            x_position: next_bbox.x,
            tj_offset: None,
            font_size,
            is_ligature: false, // Not relevant for tiebreaker mode
            original_ligature: None,
            protected_from_split: false,
        },
    ];

    let context = BoundaryContext {
        font_size,
        horizontal_scaling: 100.0, // Default; actual value not available at span level
        word_spacing: 0.0,
        char_spacing: 0.0,
    };

    (characters, context)
}

/// Buffer for accumulating text from TJ array elements into a single span.
///
/// Per PDF Spec ISO 32000-1:2008, Section 9.4.4 NOTE 6:
/// "The performance of text searching (and other text extraction operations) is
/// significantly better if the text strings are as long as possible."
///
/// This buffer accumulates consecutive string elements from TJ arrays into
/// a single logical text span, only breaking on explicit word boundaries.
#[derive(Debug, Clone)]
struct TjBuffer {
    /// Accumulated Unicode text
    unicode: String,
    /// Text matrix at the start of this buffer
    start_matrix: Matrix,
    /// Font name when buffer started
    font_name: Option<String>,
    /// Fill color RGB when buffer started
    fill_color_rgb: (f32, f32, f32),
    /// Character spacing (Tc) when buffer started
    char_space: f32,
    /// Font size (`Tf` operand, text space) when the buffer started.
    tf_size: f32,
    /// Sub-threshold TJ offsets folded into the advance of the character at
    /// the given index, in text space (see `fold_offset_into_buffer`).
    folded_offsets: Vec<(usize, f32)>,
    /// Moves of the text position along the run made without a glyph (a `Tm`
    /// that continues it), in text space: each with the index of the character
    /// after it. `accumulated_width` has them, `char_widths` does not.
    moves: Vec<(usize, f32)>,
    /// Word spacing (Tw) when buffer started
    word_space: f32,
    /// Horizontal scaling (Th) when buffer started
    horizontal_scaling: f32,
    /// MCID when buffer started
    mcid: Option<u32>,
    /// Accumulated width from advance_position_for_string calls.
    /// Avoids redundant per-byte width recalculation in flush.
    accumulated_width: f32,
    /// Cached font reference — avoids per-Tj HashMap lookup in append.
    /// Set once at buffer creation, never changes (font change flushes buffer).
    cached_font: Option<Arc<FontInfo>>,
    /// Pre-computed effective font size (CTM × text_matrix scaling × font_size).
    /// Computed once at buffer creation to avoid matrix multiply + sqrt per flush.
    effective_font_size: f32,
    /// Pre-computed font weight from cached font reference.
    font_weight: FontWeight,
    /// Pre-computed italic flag from cached font reference.
    is_italic: bool,
    /// Whether the font is monospaced (from FixedPitch flag or name heuristic).
    is_monospace: bool,
    /// The font descriptor's `SmallCap` / `AllCap` flag (Table 123).
    caps: crate::model::FontCaps,
    /// Whether the run holds an `/ActualText` replacement (§14.9.4), whose
    /// characters stand for no glyph each; see `TextSpan::replacement_text`.
    replacement: bool,
    /// A move by a `TJ` number (§9.4.3) not yet part of the replacement's
    /// extent: it is once a later string of the sequence draws a glyph,
    /// from this or a later show operator, and is dropped with the run.
    pending_move: f32,
    /// Per-character advance widths in text-space units (before user_h_scale).
    char_widths: Vec<f32>,
    /// Per character, in step with `char_widths`: the part of its advance that
    /// is spacing and not glyph — the character spacing (`Tc`) in force when
    /// it was shown, the word spacing (`Tw`) on a single-byte space, a folded
    /// `TJ` adjustment (§9.4.4), and the whole of a space standing for a `Tm`
    /// skip. Kept per glyph because `Tc` may change while the run is open.
    char_extras: Vec<f32>,
    /// Whether a show string of this run was declared reversed
    /// (`ReversedChars`, §14.8.2.3.3) and put back in order: its direction is
    /// settled, and no detector reorders it again.
    reversed: bool,
    /// Whether some of the run's widths are a string's advance spread evenly
    /// over its characters (characters and glyphs could not be paired), so
    /// the widths do not say where each glyph is drawn.
    widths_spread: bool,
    /// Pre-computed user-space position (CTM applied to text matrix origin).
    /// Avoids two transform_point calls per flush.
    user_pos_x: f32,
    user_pos_y: f32,
    /// Pre-computed horizontal scale factor (CTM × text_matrix).
    /// Used to convert accumulated_width from text space to user space for bbox.
    user_h_scale: f32,
    /// Display rotation of this run in degrees, snapped to a quadrant when near
    /// one; `0.0` for ordinary horizontal text (see `snap_run_rotation`).
    rotation_degrees: f32,
    /// Negative determinant of the composed matrix — mirrored text (see
    /// `run_is_mirrored`), carried onto the emitted span so `page_bbox`
    /// reflects rather than rotates its across-axis.
    mirrored: bool,
    /// The directions the run advances and rises along on the page (see
    /// [`run_axes`]), for judging it against a clip.
    run_axes: Option<[f32; 4]>,
    /// Writing mode (0 = horizontal, 1 = vertical) captured from the
    /// graphics state when the buffer started, so each emitted span
    /// carries the wmode it was rendered under. A font change flushes the
    /// buffer, so a single buffer never spans mixed writing modes.
    wmode: u8,
    /// Baseline shift as a ratio of font size (`Ts ÷ Tf size`, ISO 32000-1
    /// §9.3.7), captured from the graphics state when the buffer started.
    /// `> 0` superscript, `< 0` subscript, `0.0` on-baseline. Stored as a
    /// ratio so it is text/CTM-scale-independent and directly comparable to a
    /// font-size fraction by the sub/superscript rejoin.
    text_rise: f32,
    /// Text render mode (`Tr`, ISO 32000-1 §9.3.6), captured from the
    /// graphics state when the buffer started. `3`/`7` (invisible — neither
    /// filled nor stroked) means this run has no rendering-correctness
    /// pressure: an OCR-sandwich producer has no visual reason to mirror
    /// already-logical RTL glyph positions the way a *visible*-text
    /// producer would, so the geometric visual/logical detector's ascending-
    /// x signal is uninformative here — see `bidi::apply_rtl_verdict`.
    render_mode: u8,
    /// The lowest and highest point of the ink of the run's glyphs, in ems
    /// of the font (`FontInfo::ink_extent`), noted only for a font whose
    /// declared glyph box hangs below the baseline (`hanging_glyph_shift`).
    hanging_ink: Option<(f32, f32)>,
}

/// Whether a text rendering mode lays no ink (§9.3.6, Table 106): 3
/// (invisible) and 7 (invisible, added to the clip).
fn is_invisible_mode(mode: u8) -> bool {
    matches!(mode, 3 | 7)
}

/// Snap a run's display rotation (from the composed `T_m × CTM` rotation block,
/// `θ = atan2(b, a)`) to the nearest of `0 / 90 / 180 / -90` when it is within
/// `SNAP_TOL_DEG` of one, and treat everything within tolerance of `0` as exactly
/// horizontal (`0.0`). Mirrored text (negative matrix determinant) is reported as
/// its raw angle, not snapped, so it is never confused with a clean rotation.
fn snap_run_rotation(combined: &Matrix) -> f32 {
    const SNAP_TOL_DEG: f32 = 5.0;
    let (a, b, c, d) = (combined.a, combined.b, combined.c, combined.d);
    // Pure horizontal/180° fast path: b and c ~ 0 covers both 0° (a,d > 0)
    // and 180° (a,d < 0) — sin(0°) and sin(180°) are both 0, so the
    // off-diagonal terms alone can't tell them apart. Check the sign of
    // `a` (cos(0°)=1, cos(180°)=-1) to disambiguate.
    if b.abs() < 1e-4 && c.abs() < 1e-4 {
        return if a < 0.0 { 180.0 } else { 0.0 };
    }
    let mut deg = combined.rotation_degrees();
    // Normalise to (-180, 180].
    while deg > 180.0 {
        deg -= 360.0;
    }
    while deg <= -180.0 {
        deg += 360.0;
    }
    // Mirror (det < 0): leave the raw angle; the reading-order path treats any
    // non-zero rotation as a separate block regardless, and snapping a mirror to
    // a quadrant would misrepresent it.
    let det = a * d - b * c;
    if det < 0.0 {
        return if deg.abs() < SNAP_TOL_DEG { 0.0 } else { deg };
    }
    for &q in &[0.0_f32, 90.0, 180.0, -90.0] {
        if (deg - q).abs() <= SNAP_TOL_DEG {
            return q;
        }
    }
    deg
}

/// Negative determinant of the composed text rendering matrix: the run is
/// mirrored, so `rotation_degrees` alone cannot describe its frame (a mirrored
/// 90° run and a clean 90° run carry the same angle but opposite across-axes).
fn run_is_mirrored(combined: &Matrix) -> bool {
    combined.a * combined.d - combined.b * combined.c < 0.0
}

/// The widest gap inside a run that takes no space, where the font's space
/// glyph advances by `space`: half of it, and at least a quarter em.
fn widest_seam(space: f32, font_size: f32) -> f32 {
    (space * 0.5).max(font_size * 0.25)
}

/// The narrowest space glyph that is a word space, in ems: a condensed face's
/// is about a fifth. A font that declares less gives its words no measure.
const NARROWEST_WORD_SPACE_EM: f32 = 0.2;

/// The least slant that reads as italic: the distance a glyph's top leans
/// forward for each unit of its height. The obliques of the standard fonts
/// lean 0.21 (Helvetica, Courier: 12°), and a word processor's made-up italic
/// about a third; less than a tenth (6°) is a skewed scan or rounding.
const ITALIC_SLANT: f32 = 0.1;

/// Whether `combined` (`T_m × CTM`) leans glyphs forward as an italic face
/// does: its `(c, d)` row, the direction glyphs rise in, tilts towards the
/// `(a, b)` row they advance along (ISO 32000-1:2008 §8.3.3 calls it a skew).
/// Turning and scaling lean nothing.
fn leans_as_italic(combined: &Matrix) -> bool {
    let along = combined.a.hypot(combined.b);
    let forward = (combined.a * combined.c + combined.b * combined.d) / along;
    let rise = (combined.a * combined.d - combined.b * combined.c).abs() / along;
    // A degenerate matrix compares false.
    rise > 0.0 && forward >= ITALIC_SLANT * rise
}

/// The directions a run of glyphs drawn under `combined` (`T_m × CTM`)
/// advances along and rises along on the page, each of unit length:
/// `[ux, uy, vx, vy]`. A turned, skewed or mirrored matrix turns, skews or
/// mirrors them; `None` for a degenerate matrix.
fn run_axes(combined: &Matrix) -> Option<[f32; 4]> {
    let (lu, lv) = (combined.a.hypot(combined.b), combined.c.hypot(combined.d));
    (lu > 0.0 && lv > 0.0 && lu.is_finite() && lv.is_finite()).then_some([
        combined.a / lu,
        combined.b / lu,
        combined.c / lv,
        combined.d / lv,
    ])
}

/// [`run_axes`] of the box a character is given: along the writing direction,
/// and at right angles to it on the side the glyphs rise. A slant (an italic
/// made by the text matrix) moves no origin and changes no advance (ISO
/// 32000-1:2008 §9.4.4), so it does not widen the box over the next character.
fn box_axes(combined: &Matrix) -> Option<[f32; 4]> {
    let [ux, uy, ..] = run_axes(combined)?;
    let side = if run_is_mirrored(combined) { -1.0 } else { 1.0 };
    Some([ux, uy, -uy * side, ux * side])
}

/// Whether text under `combined` stands upright on the page, neither turned
/// nor mirrored nor sheared.
fn is_upright(combined: &Matrix) -> bool {
    combined.b.abs() <= 1e-4 && combined.c.abs() <= 1e-4 && combined.a > 0.0 && combined.d > 0.0
}

/// The page-space box of the marks a run of glyphs lays down, for the clip
/// test: `bbox` gives its origin (`x`, `y`), its advance (`width`) and its
/// size (`height`) as an upright box does; `axes` (see [`run_axes`]) carry
/// them along the directions the run is actually drawn in, and the box is
/// the bound of the parallelogram they span. An upright run's box is its
/// own; a turned or skewed run's is where its glyphs are, which an upright
/// box of the same advance can put a run's length away.
fn run_extent(bbox: &Rect, axes: Option<[f32; 4]>) -> Rect {
    let Some([ux, uy, vx, vy]) = axes else {
        return *bbox;
    };
    let (w, h) = (bbox.width, bbox.height);
    let xs = [0.0, w * ux, h * vx, w * ux + h * vx];
    let ys = [0.0, w * uy, h * vy, w * uy + h * vy];
    let (x0, x1) = (
        xs.iter().cloned().fold(f32::INFINITY, f32::min),
        xs.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
    );
    let (y0, y1) = (
        ys.iter().cloned().fold(f32::INFINITY, f32::min),
        ys.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
    );
    Rect::new(bbox.x + x0, bbox.y + y0, x1 - x0, y1 - y0)
}

/// Counts, on this thread, the forms a glyph-recording walk replayed from the
/// span cache, for the tests that must reach that path.
#[cfg(test)]
#[path = "_tests/text__form_replay_probe.rs"]
pub(crate) mod form_replay_probe;
#[cfg(test)]
#[path = "_tests/text__run_reach_tests.rs"]
mod run_reach_tests;

/// The most bytes of text a page's forms and its property lists' texts add:
/// either may be written once and named any number of times.
const MAX_REPEATED_TEXT_BYTES: usize = 256 * 1024 * 1024;

/// A form XObject's spans as the form-span cache keeps them: numbered relative
/// to the form's entry, so a replay can number them where it is drawn.
///
/// Spans are stamped with a reading-order `sequence` and the marked-content
/// sequence they belong to as they are flushed. Replaying the stamps from the
/// first execution put a form, drawn again on another page, at the place in
/// reading order it had there, and numbered what followed as if the form had
/// produced nothing.
#[derive(Clone)]
pub(crate) struct CachedFormSpans {
    /// `sequence` relative to the counter at the form's entry.
    spans: Vec<TextSpan>,
    /// Per span: the offset of the marked-content sequence it belongs to among
    /// the ones the form opened, or `None` when it inherited the caller's.
    own_bdc: Vec<Option<u32>>,
    sequence_advance: usize,
    bdc_advance: u32,
    /// The spacing records of the form's runs, `sequence` relative as the
    /// spans' are: a replayed run is cut where a page glyph stands in its gap
    /// as a run read afresh is.
    spacing: Vec<SpacingRecord>,
    /// The codes the form showed that no method maps, and those read by
    /// guess: a page that replays the form shows them too.
    code_mapping: CodeMapping,
    /// The (XObject, CTM) pairs the form drew, which a page replaying it has
    /// drawn too.
    nested: Vec<(ObjectRef, [i64; 6])>,
    /// Per span, the font it was drawn with, from the form's own resources:
    /// a page replaying the form has the page's fonts loaded, which may name
    /// another font by the same resource name.
    fonts: Vec<Option<Arc<FontInfo>>>,
    /// Whether instructions of the form, or of one it draws, were not read.
    is_read_in_part: bool,
}

impl CachedFormSpans {
    /// The heap the entry holds, fonts aside: they are shared.
    pub(crate) fn heap_bytes(entry: &Arc<Self>) -> usize {
        use std::mem::size_of_val;

        let extras: usize = entry.spacing.iter().map(|r| r.extras.capacity()).sum();
        crate::document::span_list_bytes(&entry.spans)
            + extras * std::mem::size_of::<f32>()
            + size_of_val(entry.spacing.as_slice())
            + size_of_val(entry.own_bdc.as_slice())
            + size_of_val(entry.nested.as_slice())
            + size_of_val(entry.fonts.as_slice())
    }

    fn record(
        spans: &[TextSpan],
        sequence_at_entry: usize,
        sequence_at_exit: usize,
        bdc_at_entry: u32,
        bdc_at_exit: u32,
    ) -> Self {
        let own_bdc = spans
            .iter()
            .map(|s| (s.bdc_seq > bdc_at_entry).then(|| s.bdc_seq - bdc_at_entry))
            .collect();
        let spans = spans
            .iter()
            .map(|s| {
                let mut s = s.clone();
                s.sequence = s.sequence.saturating_sub(sequence_at_entry);
                s
            })
            .collect();
        Self {
            spans,
            own_bdc,
            sequence_advance: sequence_at_exit.saturating_sub(sequence_at_entry),
            bdc_advance: bdc_at_exit.saturating_sub(bdc_at_entry),
            spacing: Vec::new(),
            code_mapping: CodeMapping::default(),
            nested: Vec::new(),
            fonts: Vec::new(),
            is_read_in_part: false,
        }
    }
}

/// Where a run has glyphs along its line, in text space (see [`TjBuffer::reach`]).
#[derive(Default)]
struct Reach {
    /// The least and the greatest place of its glyphs, where its box is to have them
    /// rather than end at the pen; the greatest first where the glyphs go back.
    drawn: Option<(f32, f32)>,
    /// The same of each glyph the pen went back over, in the order they were drawn.
    past: Vec<(f32, f32)>,
}

impl ReplacedRun {
    fn of(run: &TjBuffer) -> Self {
        let is_negative = |value: f32| run.wmode == 0 && value < 0.0;
        let bbox = run.whole_box();
        let hangs = is_negative(run.effective_font_size);
        Self {
            goes_back: hangs != is_negative(run.horizontal_scaling),
            hangs,
            bbox: Rect::new(bbox.x, bbox.y, bbox.width, bbox.height),
            rotation_degrees: run.rotation_degrees,
            mirrored: run.mirrored,
        }
    }
}

impl TjBuffer {
    /// Create a new empty buffer with current state.
    fn new(
        state: &crate::content::graphics_state::GraphicsState,
        mcid: Option<u32>,
        cached_font: Option<Arc<FontInfo>>,
    ) -> Self {
        // Pre-compute effective font size from the text rendering matrix's
        // scaling. §9.4.2: that matrix is `Tm × CTM` — the text matrix, then
        // the CTM. The other order gives the opposite direction for a rotated
        // run under a flipped CTM, which does not commute with the rotation.
        let combined = state.text_matrix.multiply(&state.ctm);
        // The glyph height and the advance scale are the matrix's two axes,
        // across and along the writing direction: an anisotropic rotated
        // matrix (`Tm [0 10.62 -17.4 0]`, a drawing tool's tall labels) has
        // them the other way round from an upright one, and reading the
        // x-components for one and the y-components for the other swapped
        // them, making every rotated label 1.64× too long.
        // A Type 3 font's own em, where its matrix sets one (§9.6.5).
        let effective_font_size = {
            let size = state.font_size * combined.across_axis_scale();
            cached_font
                .as_deref()
                .map_or(size, |f| f.drawn_size(state.font_size, size))
        };
        // Pre-compute horizontal scale for converting text-space widths to user space
        let user_h_scale = combined.writing_axis_scale();
        let font_weight = match &cached_font {
            Some(f) if f.is_bold() => FontWeight::Bold,
            _ => FontWeight::Normal,
        };
        let is_italic =
            cached_font.as_ref().is_some_and(|f| f.is_italic()) || leans_as_italic(&combined);
        // Invisible text (Tr 3/7, ISO 32000-1 §9.3.6) is never real visible
        // monospace content — it's an OCR text-sandwich layer sitting under
        // a scanned page image, or deliberately hidden text. Such layers
        // commonly use a synthetic font (conventionally named
        // "GlyphLessFont" by ocrmypdf/Tesseract and similar tools) whose
        // FontDescriptor sets the FixedPitch flag purely for positioning
        // simplicity — the glyphs are never rendered, so "monospace" has no
        // visual meaning to categorize by. Downstream markdown conversion
        // uses `is_monospace` to fence a line/paragraph as a code block; an
        // OCR'd scanned novel's dialogue tripping this on FixedPitch alone
        // fences narrative prose as code.
        let is_invisible_or_glyphless = state.render_mode == 3
            || state.render_mode == 7
            || cached_font
                .as_ref()
                .is_some_and(|f| f.name_flags().glyphless);
        let caps = cached_font
            .as_ref()
            .and_then(|f| f.flags)
            .map_or(crate::model::FontCaps::None, crate::model::FontCaps::from_flags);
        let is_monospace = !is_invisible_or_glyphless
            && cached_font.as_ref().is_some_and(|f| {
                if f.flags.is_some_and(|flags| flags & 1 != 0) {
                    return true;
                }
                f.name_flags().monospace_name
            });
        let rotation_degrees = snap_run_rotation(&combined);
        // Pre-compute user-space position: text_matrix origin → CTM transform.
        // §9.3.7 (`docs/spec/pdf.md:17127`): text rise "shall specify the
        // distance, in unscaled text space units, to move the baseline up or
        // down from its default location ... regardless of the writing mode",
        // and §9.4.2 names T_rise alongside T_m as determining the text-space
        // to user-space transform. So the rise is the text-space y, not a
        // decoration: passing 0.0 here reported every raised run on its
        // unraised baseline, disagreeing with the rasterizer, which passes
        // `(0.0, gs.text_rise)` at each of its own sites.
        let text_pos = state.text_matrix.transform_point(0.0, state.text_rise);
        let user_pos = state.ctm.transform_point(text_pos.x, text_pos.y);
        Self {
            unicode: String::new(),
            start_matrix: state.text_matrix,
            font_name: state.font_name.clone(),
            fill_color_rgb: state.fill_color_rgb,
            char_space: state.char_space,
            tf_size: state.font_size,
            folded_offsets: Vec::new(),
            moves: Vec::new(),
            word_space: state.word_space,
            horizontal_scaling: state.horizontal_scaling,
            mcid,
            accumulated_width: 0.0,
            cached_font,
            effective_font_size,
            font_weight,
            is_italic,
            is_monospace,
            caps,
            char_widths: Vec::new(),
            char_extras: Vec::new(),
            user_pos_x: user_pos.x,
            user_pos_y: user_pos.y,
            user_h_scale,
            rotation_degrees,
            mirrored: run_is_mirrored(&combined),
            run_axes: run_axes(&combined),
            wmode: state.text_wmode,
            text_rise: if state.font_size > 0.0 {
                state.text_rise / state.font_size
            } else {
                0.0
            },
            render_mode: state.render_mode,
            hanging_ink: None,
            reversed: false,
            widths_spread: false,
            replacement: false,
            pending_move: 0.0,
        }
    }

    /// Reverse the characters of the show string just appended, the ones
    /// past byte `bytes_before` (and their widths past `widths_before`):
    /// §14.8.2.3.3, "only the individual characters within each string".
    fn reverse_appended_string(&mut self, bytes_before: usize, widths_before: usize) {
        let byte_at = bytes_before.min(self.unicode.len());
        if !self.unicode.is_char_boundary(byte_at) {
            return;
        }
        let tail: String = self.unicode[byte_at..].chars().rev().collect();
        // A string of one character reads the same either way and says
        // nothing of the run's direction; the detectors still decide it.
        // So do right-to-left strings, which are left to the bidi pass: the one producer of
        // the tag seen in practice splits each word between strings and /ActualText pieces
        // in visual order, which no per-string reversal reads correctly. Where no detector
        // applies, left-to-right text, the declaration is the only sign there is.
        if tail.chars().nth(1).is_none()
            || tail
                .chars()
                .any(|c| crate::text::rtl_detector::is_rtl_text(c as u32))
        {
            return;
        }
        self.unicode.truncate(byte_at);
        self.unicode.push_str(&tail);
        if self.char_widths.len() >= widths_before {
            self.char_widths[widths_before..].reverse();
        }
        if self.char_extras.len() >= widths_before {
            self.char_extras[widths_before..].reverse();
        }
        self.reversed = true;
    }

    /// Check if the buffer is empty.
    fn is_empty(&self) -> bool {
        self.unicode.is_empty()
    }

    /// The run's glyph origins in user space: the text position advanced by
    /// each glyph's displacement (§9.4.4), which `char_widths` holds with
    /// character and word spacing, horizontal scaling and folded `TJ` kerns
    /// in it. One per character of `text`, on a horizontal run drawn upright;
    /// none where a glyph and a character cannot be paired (an ActualText
    /// replacement, a vertical or turned run).
    fn drawn_origins(&self, text: &str) -> Vec<f32> {
        if self.replacement || self.wmode != 0 || self.rotation_degrees != 0.0 {
            return Vec::new();
        }
        // The widths and moves say where the glyphs are only where they add up
        // to the pen's advance and stand in drawing order: a glyph that gave
        // no character, strings drawn reversed, or a string's advance spread
        // evenly over its characters leave them saying otherwise, and the run
        // carries no origins rather than wrong ones.
        if self.reversed || self.widths_spread {
            return Vec::new();
        }
        let moved: f32 = self.moves.iter().map(|&(_, by)| by).sum();
        let sum = self.char_widths.iter().sum::<f32>() + moved;
        if (sum - self.accumulated_width).abs() > 1e-3 * (1.0 + self.accumulated_width.abs()) {
            return Vec::new();
        }
        if text.chars().count() != self.char_widths.len() {
            return Vec::new();
        }
        let mut x = 0.0f32;
        let mut moves = self.moves.iter().peekable();
        self.char_widths
            .iter()
            .enumerate()
            .map(|(i, w)| {
                while let Some(&(_, by)) = moves.next_if(|&&(at, _)| at <= i) {
                    x += by;
                }
                let o = self.user_pos_x + x * self.user_h_scale;
                x += w;
                o
            })
            .collect()
    }

    /// The box of the run, in the frame it is drawn in, and those of the glyphs the pen
    /// went back over ([`TextSpan::past_pen`]).
    fn boxes(&self) -> (Rect, Vec<Rect>) {
        let reach = self.reach();
        let past = reach.past.iter();
        let past = past.map(|&(from, to)| self.box_between(from, to));
        (self.run_box(&reach), past.collect())
    }

    /// The box over all glyphs of the run, in the frame it is drawn in.
    fn whole_box(&self) -> Rect {
        let reach = self.reach();
        if reach.past.is_empty() {
            return self.run_box(&reach);
        }
        let (from, to) = reach.drawn.unwrap_or((0.0, self.accumulated_width));
        let around = (from.min(to), from.max(to));
        let past = reach.past.iter();
        let (low, high) =
            past.fold(around, |over, &(a, b)| (over.0.min(a).min(b), over.1.max(a).max(b)));
        // A box that goes back begins at its greatest place.
        if self.wmode == 0 && to < from {
            return self.box_between(high, low);
        }
        self.box_between(low, high)
    }

    fn run_box(&self, reach: &Reach) -> Rect {
        if let Some((low, high)) = reach.drawn {
            return self.box_between(low, high);
        }
        let advance = self.accumulated_width * self.user_h_scale;
        run_box(self.user_pos_x, self.user_pos_y, advance, self.effective_font_size, self.wmode)
    }

    /// The box of the run from `low` to `high` along its line, in text space. In horizontal
    /// writing it begins at the first of them, which may be the greater.
    fn box_between(&self, low: f32, high: f32) -> Rect {
        let advance = (high - low) * self.user_h_scale;
        let (x, y) = if self.wmode == 0 {
            let start = low * self.user_h_scale;
            let (sin, cos) = self.rotation_degrees.to_radians().sin_cos();
            (self.user_pos_x + start * cos, self.user_pos_y + start * sin)
        } else {
            // The box of vertical writing hangs from its highest glyph, and the pen
            // goes down the page from the start of the run.
            (self.user_pos_x, self.user_pos_y + high * self.user_h_scale)
        };
        run_box(x, y, advance, self.effective_font_size, self.wmode)
    }

    /// Where the run has glyphs that are not between its start and the pen: a `TJ` number,
    /// character spacing or a move may take the pen back over glyphs it had drawn, which
    /// stay where they are (§9.4.3).
    ///
    /// A run that ends by taking the pen back over no more than its last glyph, as some
    /// producers close each run, ends where the pen does, and blanks are not looked at:
    /// rows and columns are told apart by where runs end. That glyph, and blanks, are told
    /// of beside ([`Reach::past`]), for who takes the text away.
    fn reach(&self) -> Reach {
        let pen = self.accumulated_width;
        // The glyphs of vertical writing advance by negative amounts (§9.7.4.3).
        let forward = if self.wmode == 0 { 1.0 } else { -1.0 };
        let extras =
            (self.char_extras.len() == self.char_widths.len()).then_some(&self.char_extras);
        // A negative font size or scale advances each glyph against the line (§9.4.4).
        let onward = match extras {
            Some(extras) => {
                let own = self.char_widths.iter().zip(extras);
                let advance: f32 = own.map(|(width, extra)| width - extra).sum();
                if advance == 0.0 {
                    forward
                } else {
                    advance.signum()
                }
            },
            None => forward,
        };
        let goes_back = self.char_widths.iter().any(|w| w * onward < 0.0)
            || self.moves.iter().any(|&(_, by)| by * onward < 0.0);
        // A step back over no more than the glyph before it leaves that one an advance
        // of nothing, or of what rounding makes of it.
        if !goes_back && !self.char_extras.iter().any(|by| by * onward < 0.0) {
            return Reach::default();
        }
        // Characters are told blank only where each has a width of its own.
        let tells_blanks = self.unicode.chars().count() == self.char_widths.len();
        let mut moves = self.moves.iter().peekable();
        let mut chars = self.unicode.chars();
        let (mut at, mut is_outside) = (0.0f32, false);
        let (mut glyphs, mut is_last_outside) = (0usize, false);
        const NOTHING: (f32, f32) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut drawn, mut past) = (NOTHING, Vec::new());
        let (mut widest, mut together) = (0.0f32, 0.0f32);
        let widen = |over: &mut (f32, f32), from: f32, to: f32| {
            *over = (over.0.min(from.min(to)), over.1.max(from.max(to)));
        };
        for (i, width) in self.char_widths.iter().enumerate() {
            while let Some(&(_, by)) = moves.next_if(|&&(before, _)| before <= i) {
                at += by;
            }
            let end = at
                + match extras {
                    Some(extras) => width - extras[i],
                    None => (width * forward).max(0.0) * forward,
                };
            let is_out =
                |from: f32, to: f32| from.max(to) <= pen.min(0.0) || from.min(to) >= pen.max(0.0);
            let middle = (at + end) / 2.0;
            let is_blank = chars.next().is_some_and(char::is_whitespace) && tells_blanks;
            let is_stepped_over = !is_blank && (at + width - middle) * onward < 0.0;
            if end != at && (is_stepped_over || is_out(middle, middle)) {
                // From where it begins, which in vertical writing is its upper edge.
                let is_downward = self.wmode != 0 && end < at;
                past.push(if is_downward { (end, at) } else { (at, end) });
            }
            if !is_blank {
                is_outside |= is_last_outside;
                is_last_outside = is_out(at, end);
                glyphs += 1;
                widest = widest.max((end - at).abs());
                together += (end - at).abs();
                widen(&mut drawn, at, end);
            }
            at += width;
        }
        // Glyphs drawn one over the other, as a mark made bold is, take the room of one. The
        // run is as wide as its pen went, which tells it from text beside it; `past` has
        // those of them that are for the most part outside of that.
        let extent = drawn.1 - drawn.0;
        let is_pile = glyphs > 1 && extent < 1.5 * widest && together > 1.25 * extent;
        let is_drawn_outside =
            goes_back && !is_pile && (is_outside || (is_last_outside && glyphs == 1));
        // The box of a run that goes back begins at its start as well.
        let is_backward = self.wmode == 0 && onward < 0.0;
        let drawn = if is_backward {
            (drawn.1, drawn.0)
        } else {
            drawn
        };
        let drawn = is_drawn_outside.then_some(drawn);
        Reach { drawn, past }
    }

    /// Turn the one-width-per-glyph entries a composite font's string pushed
    /// (from `widths_before`) into one width per character, as every other
    /// decode path keeps them.
    ///
    /// A glyph may stand for several characters — a ligature its ToUnicode
    /// CMap maps to `fi` (ISO 32000-1:2008 §9.10.2) — or for none. Each
    /// glyph's advance (§9.4.4) is shared evenly by the characters it gave,
    /// which is where character mode places them, so the run's glyph origins
    /// and its pieces stay in step with its text. Only when the decode cannot
    /// say which glyph gave which character is the string's advance spread
    /// evenly, and the run then carries no origins.
    fn widths_per_character(
        &mut self,
        text: &[u8],
        font: &FontInfo,
        text_before: usize,
        widths_before: usize,
        w_sum: f32,
    ) {
        let glyph_widths: Vec<f32> = self.char_widths.drain(widths_before..).collect();
        // The codes were decoded and counted when shown (`append`); this
        // second look, for the glyph each character came from, counts nothing.
        let (decoded, origins) = {
            let _second_look = crate::fonts::font_dict::CidGuessScope::begin();
            decode_text_with_origins(text, Some(font))
        };
        let added = &self.unicode[text_before..];
        if decoded == added && origins.iter().all(|o| o.index < glyph_widths.len()) {
            let mut shares = vec![0u32; glyph_widths.len()];
            for o in &origins {
                shares[o.index] += 1;
            }
            let mut widths: Vec<f32> = origins
                .iter()
                .map(|o| glyph_widths[o.index] / shares[o.index] as f32)
                .collect();
            // A glyph that gives no character (a code read as nothing) still
            // advances the text position (§9.4.4): its advance goes to the
            // character before it, so the characters after it keep their
            // places. One before every character is left out: the first
            // character's origin is not the run's start then, so the widths
            // fall short and the run carries no origins (see `drawn_origins`).
            // The characters come in glyph order, so one cursor walks both in
            // a single pass.
            let mut next = 0usize;
            for (g, &w) in glyph_widths.iter().enumerate() {
                while next < origins.len() && origins[next].index < g {
                    next += 1;
                }
                if shares[g] == 0 && next > 0 {
                    widths[next.saturating_sub(1)] += w;
                }
            }
            self.char_widths.extend(widths);
        } else {
            let chars = added.chars().count();
            let per_char = w_sum / chars.max(1) as f32;
            self.widths_spread = true;
            self.char_widths.extend((0..chars).map(|_| per_char));
        }
    }

    /// The advance of the font's space glyph at `font_size`; half an em where
    /// the run has no font or the font no such advance.
    fn space_advance(&self, font_size: f32) -> f32 {
        self.cached_font
            .as_ref()
            .map(|font| font.get_space_glyph_width() / 1000.0 * font_size)
            .filter(|w| *w > 0.0)
            .unwrap_or(font_size * 0.5)
    }

    /// The spacing after the run's last glyph, in text space.
    fn trailing_spacing(&self, font_size: f32) -> TrailingSpacing {
        if self.char_extras.len() == self.char_widths.len() {
            TrailingSpacing::of(&self.unicode, &self.char_extras, font_size)
        } else {
            TrailingSpacing::default()
        }
    }

    /// End the run at its last glyph where the next is placed `along` it, back
    /// inside the spacing after that glyph.
    fn end_at_the_last_glyph(&mut self, along: f32, font_size: f32) {
        let spacing = self.trailing_spacing(font_size);
        let gap = along - self.accumulated_width;
        if self.wmode != 0 || spacing.gap_from_the_glyph(gap, font_size).is_none() {
            return;
        }
        if let (Some(width), Some(extra)) =
            (self.char_widths.last_mut(), self.char_extras.last_mut())
        {
            *width -= spacing.after_last;
            *extra = 0.0;
            self.accumulated_width -= spacing.after_last;
        }
    }

    /// Drop the spacing after the run's last glyph when the run takes back
    /// the spacing after each of its other glyphs.
    ///
    /// Character spacing (`Tc`, ISO 32000-1:2008 §9.3.2) is added to the
    /// advance of every glyph, the last one too, and a `TJ` adjustment
    /// (§9.4.4) may move the pen back by as much after each glyph: the glyphs
    /// then stand at their natural advance, and the spacing after the last,
    /// which no adjustment follows, is no part of what the run draws. Left
    /// in, the run's box reached past its last glyph by that spacing. A run
    /// whose spacing stands (tracking, a spread run) keeps its advance.
    fn trim_taken_back_trailing_spacing(&mut self) {
        let n = self.char_widths.len();
        // Without an adjustment folded in, nothing was taken back: most runs
        // stop here.
        if self.folded_offsets.is_empty() || self.wmode != 0 || n < 2 || self.char_extras.len() != n
        {
            return;
        }
        let trail = self.char_extras[n - 1];
        // NaN is not positive.
        if trail.is_nan() || trail <= 0.0 {
            return;
        }
        // The adjustments, folded in glyph order, are walked beside the
        // glyphs; one folded after the last glyph already moved the pen back.
        let folded = &self.folded_offsets;
        let mut next = 0usize;
        let mut chars = self.unicode.chars();
        let mut any = false;
        for i in 0..n {
            let Some(c) = chars.next() else {
                return;
            };
            let mut back = 0.0f32;
            while let Some(&(at, adv)) = folded.get(next) {
                if at < i {
                    // Not in glyph order: no judgement.
                    return;
                }
                if at > i {
                    break;
                }
                back += adv;
                next += 1;
            }
            if i == n - 1 {
                if c.is_whitespace() || back != 0.0 {
                    return;
                }
            } else if !c.is_whitespace() {
                // The spacing a glyph was shown with is its extra less the
                // adjustment folded into it; taken back, at most half of it
                // is left.
                let shown = self.char_extras[i] - back;
                let taken_back = shown > 0.0 && self.char_extras[i] <= 0.5 * shown;
                if !taken_back {
                    return;
                }
                any = true;
            }
        }
        if !any || chars.next().is_some() {
            return;
        }
        self.char_widths[n - 1] -= trail;
        self.char_extras[n - 1] = 0.0;
        self.accumulated_width -= trail;
    }

    /// The run cut where the displacement a glyph adds beyond its own width
    /// leaves a gap of at least one space glyph, or `None` when it has no such
    /// gap.
    ///
    /// ISO 32000-1:2008 §9.4.4: each glyph's displacement is its width plus
    /// the character spacing `Tc`, plus the word spacing `Tw` for the
    /// single-byte code 32, plus any `TJ` adjustment after it. A `TJ` offset
    /// that wide already ends the run; the same displacement made by `Tc` (a
    /// table generator spreading a row's cells with one string) is a gap of
    /// the same size and ends it too. Whether a space is written between the
    /// pieces is left to the span merge, which judges every gap alike.
    /// Tracking — the same spacing after every glyph, whether a few hundredths
    /// of an em or wide enough to spread a heading — cuts nothing: only a run
    /// that also keeps some pairs tight has gaps that stand out as words.
    fn split_at_wide_gaps(&mut self) -> Option<Vec<TjBuffer>> {
        if self.wmode != 0 || self.rotation_degrees != 0.0 || self.mirrored {
            return None;
        }
        let font = self.cached_font.as_ref()?;
        let hs = self.horizontal_scaling / 100.0;
        let space = font.get_space_glyph_width() * self.tf_size * font.font_matrix_a * hs;
        // Only character or word spacing makes a gap here: a `TJ` offset is
        // judged by the offset threshold where it is read, and its kerning,
        // folded into the advance, may only cancel the spacing (a tight pair).
        // NaN is not positive.
        let positive = |v: f32| v > 0.0;
        if !positive(space) || !self.char_extras.iter().any(|&e| positive(e)) {
            return None;
        }
        let chars: Vec<char> = self.unicode.chars().collect();
        if chars.len() < 2
            || chars.len() != self.char_widths.len()
            || self.char_extras.len() != self.char_widths.len()
        {
            return None;
        }
        // Folded offsets are recorded in character order, so one pass sums
        // them per character.
        let mut folded = vec![0.0f32; chars.len()];
        for &(i, adv) in &self.folded_offsets {
            if let Some(f) = folded.get_mut(i) {
                *f += adv;
            }
        }
        // The spacing each glyph was shown with, not the run's first: a `Tc`
        // set while the run is open changes the spacing of the glyphs after
        // it only. A widening `TJ` number is judged where it is read, so only
        // the part of a folded adjustment that tightens the pair counts here.
        let extra_after = |i: usize| self.char_extras[i] - folded[i].max(0.0);
        let pairs = || {
            (0..chars.len() - 1)
                .filter(|&i| !chars[i].is_whitespace() && !chars[i + 1].is_whitespace())
        };
        // The same wide spacing after every glyph is tracking — a heading
        // spread to fill its box — and marks no word: a gap stands out as a
        // boundary only beside pairs the producer kept tight.
        //
        // A row of digits tracked past the widest a letter-spaced line is set
        // is a row of one-character cells (`LETTER_SPACED_MAX_TRACKING_EM`): a
        // figure's matrix drawn as one string. A digit is no letter of a word.
        let em = self.tf_size.abs() * 1000.0 * font.font_matrix_a * hs;
        let cells = pairs().all(|i| {
            extra_after(i) >= LETTER_SPACED_MAX_TRACKING_EM * em
                && crate::text::numerals::digit_value(chars[i]).is_some()
                && crate::text::numerals::digit_value(chars[i + 1]).is_some()
        });
        if cells {
            // One run still, its cells apart by the spacing their digits are drawn
            // with: a row of a matrix in a formula is no set of runs to lay out.
            // A space goes only between two cells; one already written stays as it is.
            let cut: Vec<bool> = (0..chars.len())
                .map(|i| {
                    i + 1 < chars.len()
                        && !chars[i].is_whitespace()
                        && !chars[i + 1].is_whitespace()
                })
                .collect();
            let mut unicode = String::with_capacity(chars.len() * 2);
            let mut widths = Vec::with_capacity(chars.len() * 2);
            let mut extras = Vec::with_capacity(chars.len() * 2);
            let mut index = Vec::with_capacity(chars.len());
            for (i, &c) in chars.iter().enumerate() {
                index.push(widths.len());
                unicode.push(c);
                let width = self.char_widths[i];
                if cut[i] {
                    let extra = extra_after(i);
                    unicode.push(' ');
                    widths.push(width - extra);
                    widths.push(extra);
                    extras.push(self.char_extras[i] - extra);
                    extras.push(extra);
                } else {
                    widths.push(width);
                    extras.push(self.char_extras[i]);
                }
            }
            self.unicode = unicode;
            self.char_widths = widths;
            self.char_extras = extras;
            for offset in self.folded_offsets.iter_mut().chain(&mut self.moves) {
                // One after the last glyph stays after it.
                offset.0 = index
                    .get(offset.0)
                    .copied()
                    .unwrap_or(self.char_widths.len());
            }
            return None;
        }
        // A gap within rounding of a space glyph is one: producers round
        // `Tc` and the `TJ` numbers that cancel it to thousandths of the em,
        // so a word gap made of the two can fall a hair short of the space's
        // own advance (225.6 against 226). Pairs under that bar are the
        // tight ones a word gap stands out from; with none, the spacing is
        // tracking, however near a space it comes.
        let word_gap = 0.95 * space;
        if !pairs().any(|i| extra_after(i) < word_gap) {
            return None;
        }
        let cuts: Vec<usize> = pairs()
            .filter(|&i| extra_after(i) >= word_gap)
            .map(|i| i + 1)
            .collect();
        if cuts.is_empty() {
            return None;
        }
        let trims: Vec<f32> = cuts.iter().map(|&c| extra_after(c - 1)).collect();
        // Move the per-character records out once; each piece clones only the
        // buffer's fixed fields, so cutting after every glyph stays linear.
        let widths = std::mem::take(&mut self.char_widths);
        let extras = std::mem::take(&mut self.char_extras);
        let offsets = std::mem::take(&mut self.folded_offsets);
        let moves = std::mem::take(&mut self.moves);
        let mut next_move = 0usize;
        self.unicode.clear();
        let mut parts = Vec::with_capacity(cuts.len() + 1);
        let (mut start, mut cursor, mut next_offset) = (0usize, 0.0f32, 0usize);
        let last = chars.len();
        for (k, end) in cuts
            .iter()
            .copied()
            .chain(std::iter::once(last))
            .enumerate()
        {
            let mut part = self.clone();
            part.unicode = chars[start..end].iter().collect();
            part.char_widths = widths[start..end].to_vec();
            part.char_extras = extras[start..end].to_vec();
            let advance: f32 = part.char_widths.iter().sum();
            // A move before the piece's first glyph places the piece; one
            // within it belongs to it.
            let mut moved = 0.0f32;
            while let Some(&(at, by)) = moves.get(next_move).filter(|m| m.0 < end) {
                if at <= start {
                    cursor += by;
                } else {
                    part.moves.push((at - start, by));
                    moved += by;
                }
                next_move += 1;
            }
            // A piece cut at a gap ends at its last glyph: the gap is the
            // space between the pieces, not part of either.
            if let (Some(trim), Some(w), Some(e)) =
                (trims.get(k), part.char_widths.last_mut(), part.char_extras.last_mut())
            {
                *w -= trim;
                *e -= trim;
            }
            part.accumulated_width = part.char_widths.iter().sum::<f32>() + moved;
            part.user_pos_x = self.user_pos_x + cursor * self.user_h_scale;
            while next_offset < offsets.len() && offsets[next_offset].0 < end {
                let (i, a) = offsets[next_offset];
                if i >= start {
                    part.folded_offsets.push((i - start, a));
                }
                next_offset += 1;
            }
            cursor += advance + moved;
            parts.push(part);
            start = end;
        }
        Some(parts)
    }

    /// Append a text string to the buffer.
    fn append(&mut self, bytes: &[u8]) -> Result<()> {
        let font = self.cached_font.as_deref();

        // No length bound: a show string is a slice of the decoded content
        // stream, so it is no longer than that. Annex C's 32,767 bytes (Table
        // C.1) is a floor readers should accommodate, not a cut.

        // Fast path: OneByte fonts push chars directly into buffer via lookup table.
        // Avoids String allocation in decode_text_to_unicode (2 allocations per call).
        if let Some(font) = font {
            if font.subtype != "Type0" {
                // UTF-8-in-simple-font detection — see long comment in
                // `append_advance_buffer`. Some producers emit UTF-8 byte
                // sequences inside PDF string literals for fonts that only
                // declare a Latin encoding with no ToUnicode CMap. When the
                // entire byte slice is valid UTF-8 whose decoded chars
                // include at least one non-Latin-1 codepoint, treat it as
                // UTF-8 so we recover Cyrillic / Greek / CJK instead of
                // Latin-1 mojibake.
                // A simple font whose /BaseFont declares a GB codepage has
                // multi-byte content bytes, whatever its /Encoding claims.
                //
                // A Chinese document draws Chinese through /Subtype /TrueType
                // fonts with /Encoding /WinAnsiEncoding, so the 256-entry byte
                // table below turns `B9 D8 D3 DA` into "¹ØÓÚ" instead of
                // "关于". poppler does the same; MuPDF recovers the Chinese, so
                // the target here is MuPDF specifically rather than a panel
                // consensus.
                //
                // The evidence is the font's own name — an explicit `GB2312`
                // tag, or a name whose bytes are themselves GBK — not a guess
                // about the string, which is the distinction that matters after
                // a guess about the string overrode an explicit /Differences
                // just below.
                if crate::fonts::unicode_decode::font_declares_gb_codepage(font) {
                    let (decoded, _, had_errors) = encoding_rs::GBK.decode(bytes);
                    if !had_errors && !decoded.contains('\u{FFFD}') {
                        for ch in decoded.chars() {
                            self.unicode.push(ch);
                        }
                        return Ok(());
                    }
                }

                // ...unless the font's own /Encoding already says what these
                // codes mean. §9.6.6.1 makes a /Differences array explicit
                // evidence, and an EBCDIC-through-glyph-names one collides with
                // this heuristic by construction: `C9 86 40` is `I`, `f`,
                // `space` there and also a well-formed UTF-8 pair for U+0246
                // followed by `@`, so the recovery turned `If ` into `Ɇ@`.
                if font.to_unicode.is_none()
                    && bytes.len() >= 2
                    && !font.encoding_explains_every_byte(bytes)
                {
                    let has_high = bytes.iter().any(|&b| b >= 0x80);
                    if has_high {
                        if let Ok(decoded) = std::str::from_utf8(bytes) {
                            if decoded.chars().any(|c| c as u32 > 0xFF) {
                                for ch in decoded.chars() {
                                    self.unicode.push(ch);
                                }
                                return Ok(());
                            }
                        }
                    }
                }

                for &byte in bytes {
                    // Decoded on first show (see `FontInfo::byte_char`).
                    let c = font.byte_char(byte);
                    if c != '\0' {
                        self.unicode.push(c);
                    } else {
                        // Rare: multi-char mapping or unmapped byte
                        if let Some(s) = font.char_to_unicode_str(byte as u32) {
                            if s != "\u{FFFD}" || preserve_unmapped_glyphs() {
                                for ch in s.chars() {
                                    if ch >= '\x20' || ch == '\t' || ch == '\n' || ch == '\r' {
                                        self.unicode.push(ch);
                                    }
                                }
                            }
                        } else {
                            let fb = font.text_of_unmapped_code(byte as u32);
                            if fb != "\u{FFFD}" || preserve_unmapped_glyphs() {
                                for ch in fb.chars() {
                                    if ch >= '\x20' || ch == '\t' || ch == '\n' || ch == '\r' {
                                        self.unicode.push(ch);
                                    }
                                }
                            }
                        }
                    }
                }
                return Ok(());
            }
        }

        // Slow path: Type0 (CID) fonts or no font — use full decode function
        let unicode_text = decode_text_to_unicode(bytes, font);
        self.unicode.push_str(&unicode_text);

        Ok(())
    }
}

pub use crate::model::{ArtifactType, PaginationSubtype};

/// What a marked-content sequence inherits from itself and the sequences
/// enclosing it. See `TextExtractor::mark_inherit`.
#[derive(Debug, Clone, Copy, Default)]
struct MarkInherit {
    artifact: bool,
    excluded_layer: bool,
    /// Stack index of the nearest sequence declaring an `/MCID`.
    mcid_owner: Option<usize>,
    /// Stack index of the outermost sequence carrying `/ActualText`: its
    /// replacement stands for the sequences nested in it too (§14.9.4).
    actual_text_owner: Option<usize>,
    /// Stack index of the nearest sequence classifying an artifact.
    artifact_type_owner: Option<usize>,
}

/// Context for marked content sequences (per PDF Spec Section 14.6)
///
/// Tracks nested marked content tags to implement artifact filtering.
/// When content is marked as `/Artifact`, it should be excluded from text extraction.
#[allow(dead_code)]
#[derive(Debug, Clone, Default)]
struct MarkedContentContext {
    tag: String,
    is_artifact: bool,
    /// Artifact type classification for filtered content (PDF Spec Section 14.8.2.2)
    artifact_type: Option<ArtifactType>,
    /// The artifact is pagination that names no role: no `/Subtype`, and no
    /// single top or bottom edge in `/Attached` (or an optional-content
    /// group whose usage calls it a header or footer). Each run in it is a
    /// header or a footer by where it is drawn on the page (see
    /// [`TextExtractor::set_pagination_page_box`]).
    pagination_by_position: bool,
    /// ActualText for marked content (PDF Spec Section 14.9.4)
    /// Used to replace extracted text with correct representation
    /// e.g., ligatures (fi, fl, ffi, ffl), decorated glyphs
    actual_text: Option<Arc<str>>,
    /// True once an ActualText replacement has been emitted from this
    /// MC scope. Per ISO 32000-1:2008 §14.9.4 the `/ActualText` of a
    /// marked-content sequence is the replacement for the ENTIRE
    /// sequence — even if it contains multiple `Tj` / `TJ` operators
    /// the replacement is emitted ONCE. The first Tj inside a scope
    /// flips this flag; subsequent Tj operators see it and skip the
    /// replacement path.
    actual_text_emitted: bool,
    /// Expansion text for abbreviations (PDF Spec Section 14.9.5)
    /// The /E entry provides the expansion of an abbreviation or acronym.
    /// e.g., "PDF" might expand to "Portable Document Format"
    expansion: Option<String>,
    /// Whether this marked content context is an excluded Optional Content Group (layer).
    ///
    /// Set when tag is "OC" and the OCG /Name matches one of the excluded layers.
    is_excluded_layer: bool,
    /// Instance id of this marked-content sequence (`BDC`/`BMC`).
    bdc_seq: u32,
    /// MCID declared by this BDC (only BDC; BMC carries no /MCID).
    ///
    /// Stored here so EMC can restore the outer scope's MCID instead
    /// of blanking `current_mcid` unconditionally. A `Tj` issued
    /// AFTER an inner EMC must still attribute to its enclosing
    /// MCID-bearing scope (the PDF spec specifies marked-content
    /// nesting at §14.6).
    own_mcid: Option<u32>,
}

/// How the codes one extraction showed mapped to Unicode (ISO 32000-1:2008
/// §9.10.2): the codes no method gives a value, and the codes read as Unicode
/// code points by guess. A code a method maps is counted in neither.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CodeMapping {
    /// Codes no method maps; each is extracted as U+FFFD.
    pub unmapped: u32,
    /// Codes read as Unicode code points by guess.
    pub guessed: u32,
}

std::thread_local! {
    /// Whether the walk running on this thread keeps the text a clip hides
    /// whatever the read options say (see [`with_clipped_text_kept`]).
    static KEEP_CLIPPED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether a walk on this thread left out text a clip hides since this
    /// was last taken (see [`take_clipped_text_left_out`]).
    static CLIPPED_LEFT_OUT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` with every walk on this thread keeping the text a clip hides,
/// flagged: the reading of a page's spans and characters, which carry it.
pub(crate) fn with_clipped_text_kept<T>(f: impl FnOnce() -> T) -> T {
    let before = KEEP_CLIPPED.with(|k| k.replace(true));
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            KEEP_CLIPPED.with(|k| k.set(self.0));
        }
    }
    let _restore = Restore(before);
    f()
}

/// Whether a walk on this thread left out text a clip hides since the last
/// call, and forget it.
pub(crate) fn take_clipped_text_left_out() -> bool {
    CLIPPED_LEFT_OUT.with(|c| c.replace(false))
}

/// How many path operators' points a path holds unmeasured before they are
/// folded into its clip box (see `extend_clip_path_bounds`).
const CLIP_POINTS_HELD: usize = 4_096;

/// The most rectangles the region visible to text is followed in: past
/// this a further clip is not intersected, so the region is never smaller
/// than the clips make it.
const MAX_TEXT_CLIP_RECTS: usize = 64;

/// How far past a clip's edge a glyph's box may lie and still be shown:
/// float rounding only, far below any margin a page sets.
const CLIP_EDGE_TOLERANCE: f32 = 1.0;

/// The share of a mark's box that must lie in the region the clips leave
/// visible for the mark to be read: below it the box only grazes the region.
const CLIP_VISIBLE_SHARE: f32 = 0.1;

/// The page-space box of the rectangle `x y w h re` under `ctm`, when the
/// CTM keeps it upright (no turn or shear), so that box is the rectangle
/// itself; `None` otherwise.
fn clip_rect_on_page(ctm: &Matrix, x: f32, y: f32, w: f32, h: f32) -> Option<Rect> {
    let upright = ctm.b.abs() <= 1e-6 * ctm.a.abs().max(ctm.d.abs())
        && ctm.c.abs() <= 1e-6 * ctm.a.abs().max(ctm.d.abs());
    if !upright {
        return None;
    }
    let p = ctm.transform_point(x, y);
    let q = ctm.transform_point(x + w, y + h);
    let (x0, x1) = (p.x.min(q.x), p.x.max(q.x));
    let (y0, y1) = (p.y.min(q.y), p.y.max(q.y));
    [x0, x1, y0, y1]
        .iter()
        .all(|v| v.is_finite())
        .then(|| Rect::new(x0, y0, x1 - x0, y1 - y0))
}

/// The overlap of two boxes, `None` when they do not overlap.
fn rect_intersection(a: &Rect, b: &Rect) -> Option<Rect> {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = (a.x + a.width).min(b.x + b.width);
    let y1 = (a.y + a.height).min(b.y + b.height);
    (x1 >= x0 && y1 >= y0).then(|| Rect::new(x0, y0, x1 - x0, y1 - y0))
}

/// Whether any two of `rects` overlap with positive area.
fn rects_overlap(rects: &[Rect]) -> bool {
    rects.iter().enumerate().any(|(i, a)| {
        rects[i + 1..]
            .iter()
            .any(|b| rect_intersection(a, b).is_some_and(|r| r.width > 0.0 && r.height > 0.0))
    })
}

/// Text extractor that processes content streams.
///
/// This structure maintains the graphics state stack and font information
/// while processing operators to extract positioned text.
///
/// The extractor can work in two modes:
/// - **Span mode** (default): Extracts complete text strings as PDF provides them (PDF spec compliant)
/// - **Character mode**: Extracts individual characters (for special use cases)
#[derive(Debug)]
pub struct TextExtractor<'doc> {
    /// Graphics state stack for handling q/Q operators
    state_stack: GraphicsStateStack,
    /// The rectangles of the current path, in the page's user space, for
    /// the clip a `W` may make of it.
    clip_path_rects: Vec<Rect>,
    /// See [`TextExtractor::charge_font_names`].
    font_name_bytes_read: usize,
    /// Whether the current path holds anything but upright rectangles: then
    /// a clip made of it is judged by its bounding box alone.
    clip_path_other: bool,
    /// The page-space box of every point of the current path, control
    /// points included, which encloses whatever region the path bounds.
    clip_path_bounds: Option<Rect>,
    /// The current path's points under the CTM each was given in, recorded
    /// as the path is built and transformed only if the path becomes a clip
    /// (`W`, §8.5.4): a painted or ended path is never measured. Cleared,
    /// keeping its room, when the path ends.
    clip_path_points: Vec<(Matrix, [(f32, f32); 4], u8)>,
    /// Whether the current path has a current point (§8.5.2: a path begins
    /// with `m` or `re`), and whether a segment came while it had none: a
    /// path read from inside, whose start this reader never saw, bounds no
    /// region it can judge, and a clip made of it is not followed.
    clip_path_begun: bool,
    clip_path_unbegun_segment: bool,
    /// The clip that `W` or `W*` asked for, made of the path that the next painting operator
    /// ends (§8.5.4): whether it is under the even-odd rule.
    clip_asked_for: Option<bool>,
    /// Loaded fonts (name -> FontInfo). Arc-wrapped to avoid deep cloning across pages.
    fonts: HashMap<String, Arc<FontInfo>>,
    /// For each form with resources of its own being drawn, innermost last:
    /// the fonts as they were before the form changed them, one entry per
    /// name (`None`: the name was not there). Leaving the form puts them
    /// back, so the page's fonts stay visible inside the form and return
    /// unchanged after it, without a copy of the whole table per draw.
    font_undo: Vec<Vec<(String, Option<Arc<FontInfo>>, Option<ObjectRef>)>>,
    /// Fonts a resource dictionary names that no content has selected yet:
    /// each is built from its object on first selection ([`Self::font_named`])
    /// and then moves to `fonts`. A page names fonts it may never use.
    pending_fonts: HashMap<String, ObjectRef>,
    /// The `/BaseFont` of each named font's dictionary, read once: a font
    /// object's content is fixed within the document.
    pending_base_names: HashMap<ObjectRef, Option<String>>,
    /// Bumped whenever `pending_fonts` changes, so [`Self::named_base_names`]
    /// is listed again only then: a form drawn many times changes nothing.
    pending_version: u64,
    /// The last listing of the named fonts and the version it was made at.
    named_listing: Option<(u64, Arc<Vec<(String, String)>>)>,
    /// For the `TJ` word-boundary pre-pass, each simple font's character and
    /// width for a one-byte code, decoded the first time the code is shown in
    /// span mode. Both depend on the font and the code alone; reading them
    /// again for every glyph decoded and measured each one a second time, by
    /// the slow route. Keyed by the font's address, the font kept alive with
    /// its entry so the address cannot pass to another font.
    tj_prepass_memo: HashMap<usize, (Arc<FontInfo>, Box<[Option<(u32, f32)>; 256]>)>,
    /// Extracted text spans (complete strings from Tj/TJ operators)
    spans: Vec<TextSpan>,
    /// Extracted characters (for backward compatibility)
    chars: Vec<TextChar>,
    /// Resources dictionary (for accessing XObjects and fonts)
    /// Shared with the document's object cache and with the forms that
    /// restore it: setting or saving it copies a pointer, not the dictionary.
    resources: Option<std::sync::Arc<Object>>,
    /// The transform a DeviceCMYK colour goes through for the current
    /// resources (`None` inside: the ink model), resolved once per resources.
    device_cmyk_transform: Option<Option<std::sync::Arc<crate::color::Transform>>>,
    /// The transforms built for `/DefaultCMYK` ICC streams, by the stream's
    /// object, and the output intent's: each profile is parsed and built
    /// once however many forms name it.
    cmyk_profile_transforms: std::collections::HashMap<
        crate::object::ObjectRef,
        Option<std::sync::Arc<crate::color::Transform>>,
    >,
    output_intent_transform: Option<Option<std::sync::Arc<crate::color::Transform>>>,
    /// Colour space plans by resource name for `resources`, cleared whenever
    /// `resources` changes.
    color_space_plans: std::collections::HashMap<
        String,
        Option<std::sync::Arc<crate::extractors::text_color::ColorSpacePlan>>,
    >,
    /// The resource name the current resources' `/Font` gives each font a
    /// graphics state sets (`None` when it names none), cleared with
    /// `color_space_plans` whenever `resources` changes.
    ext_gstate_font_names: std::collections::HashMap<ObjectRef, Option<String>>,
    /// Reference to the document (for loading XObjects)
    document: Option<&'doc crate::document::PdfDocument>,
    /// Set of processed XObject references to avoid duplicates.
    /// Key is `(ObjectRef, ctm_key)` where `ctm_key` is the CTM at the time of
    /// the `Do` operator call, encoded as 6 millipoint-rounded i64 values.
    /// Using the CTM as part of the key allows the same Form XObject to be
    /// processed multiple times when invoked with different transformation
    /// matrices (e.g., the same XObject stamped at different positions on a page),
    /// while still preventing infinite recursion (same ref + same CTM).
    /// Each (XObject, CTM) drawn on this page, with the order it was first
    /// drawn in.
    processed_xobjects: HashMap<(ObjectRef, [i64; 6]), usize>,
    /// Families whose cmaps were too many to compare, warned of once.
    warned_cap_families: std::collections::HashSet<String>,
    /// The same pairs in the order they were drawn: the pair drawn n-th is
    /// at index n - 1, so what a form drew is the tail from where it began.
    xobject_draw_order: Vec<(ObjectRef, [i64; 6])>,
    /// The draw order of each text-bearing XObject skipped on this page as
    /// already drawn, and 0 for one skipped at the depth or decode cap. A
    /// form read while one drawn before it was skipped, or while a cap cut it
    /// short, holds less than it shows on another page, so it is not cached
    /// for other pages; a skip of what the form itself drew first is the same
    /// on every page.
    xobject_skips: Vec<usize>,
    /// The bytes of text that what the page names again and again, its forms
    /// and its property lists' texts, may still add.
    repeated_text: Allowance,
    /// Whether instructions of a form were left out at the page's limit.
    is_text_of_forms_cut: bool,
    /// Cached XObject name → ObjectRef mapping for current resources context.
    /// Avoids expensive repeated resolution of the resources/XObject dict chain.
    cached_xobject_refs: HashMap<String, Option<ObjectRef>>,
    /// Current XObject recursion depth (0 = page level)
    /// Whether a resource cap has already been reported by this extractor, so
    /// the diagnostic is raised once rather than once per skipped XObject.
    xobject_limit_reported: bool,
    /// Font resource names a `Tf` selected that the resources do not carry,
    /// each reported once. The run is still extracted — the string
    /// operands are on the page — but its advances come from no font, so
    /// the recovery is not silent.
    unresolved_fonts_reported: HashSet<String>,
    /// The page being extracted, for diagnostics. Set by the page entry
    /// points; the marked-content scope stack stands in when it is not.
    diagnostic_page: Option<usize>,
    /// The form XObject whose resources are being loaded, by the name the
    /// drawing resources give it, so a font that fails to load is reported
    /// against the dictionary that names it.
    resource_scope_form: Option<String>,
    /// How many unreadable resources this extractor has met, so a form
    /// extracted around one is not cached for reuse by another page.
    resource_failures: u32,
    /// The first unreadable resource met, kept for a document in strict
    /// mode to return from the page entry point.
    strict_failure: Option<crate::error::Error>,
    /// Whether text shown before any `Tf` has been reported for this page.
    text_before_tf_reported: bool,
    /// How many `ReversedChars` sequences are open on the marked-content
    /// stack, kept as the stack is pushed and popped so each show string
    /// asks in constant time.
    reversed_chars_depth: usize,
    /// Fonts an ExtGState's `/Font` names by reference, parsed once each
    /// (`None` when the font could not be read), so a content stream that
    /// repeats `gs` does not parse the font again each time.
    ext_gstate_fonts: HashMap<ObjectRef, Option<Arc<FontInfo>>>,
    xobject_depth: u32,
    /// Number of XObjects decoded on this page (for budget limiting)
    xobject_decode_count: u32,
    /// The decoded bytes of the content of the forms being read.
    open_form_content: usize,
    /// Configuration for text extraction heuristics
    config: TextExtractionConfig,
    /// Configuration for span merging behavior
    merging_config: SpanMergingConfig,
    /// Current marked content ID (for Tagged PDFs)
    ///
    /// Tracks the MCID of the currently active marked content sequence.
    /// Used to associate extracted text with structure tree elements.
    current_mcid: Option<u32>,
    /// Next marked-content sequence instance id (incremented on BDC/BMC).
    next_bdc_seq: u32,
    /// Set of MCIDs whose BDC carried inline `/ActualText` on this
    /// page.
    ///
    /// Populated by the BDC handler whenever it observes
    /// `/ActualText` on the properties dictionary. The struct-tree-
    /// scope ActualText applier (in `document.rs`) uses this set to
    /// honour MC-scope-wins precedence: an ancestor StructElem's
    /// `/ActualText` must NOT override an MCID whose in-stream
    /// /ActualText has already been applied at extraction time
    /// (ISO 32000-1:2008 §14.6, §14.9.4).
    mc_actualtext_mcids: HashSet<u32>,
    /// The codes this extraction showed that no §9.10.2 method maps, and
    /// those read as Unicode code points by guess, across its fonts.
    code_mapping: CodeMapping,
    /// Stack of marked content contexts (per PDF Spec Section 14.6)
    ///
    /// Tracks nested marked content tags to enable artifact filtering.
    /// When content is marked as `/Artifact`, it should be excluded from text extraction.
    marked_content_stack: Vec<MarkedContentContext>,
    /// The depth of `marked_content_stack` when the innermost form now being
    /// walked was entered, and whether the form's own EMCs have closed a
    /// sequence opened outside it: such a form's spans depend on the marked
    /// content around it, and under layer filters are not recorded.
    form_mc_floor: usize,
    /// Whether the walk of the form now being drawn closed a marked-content
    /// sequence it did not open (see [`Self::form_mc_floor`]).
    form_mc_breached: bool,
    /// Whether the walk of the form now being drawn hid characters outside
    /// its /BBox: the warning it raises is reported once per page, so its
    /// spans are not recorded for a replay that would raise none.
    form_hid_outside_bbox: bool,
    /// A digest of the layers and inks left out (none: 0), part of the
    /// form-span cache key when there are any.
    filter_digest: u64,
    /// What each open marked-content sequence inherits from those around it,
    /// one per entry of `marked_content_stack`. Every sequence boundary and
    /// every text-showing operator used to search the whole stack for these,
    /// so n nested sequences cost O(n²); kept here they cost O(1) each. Brought
    /// back in step with the stack by [`Self::sync_mark_inherit`], which runs
    /// on every push and pop.
    mark_inherit: Vec<MarkInherit>,
    /// True once a `/ReversedChars` marked-content sequence (ISO 32000-1
    /// §14.8.2.3.3) has been seen on this page. Such producers draw RTL glyphs
    /// individually with explicit positioning and mark real word boundaries with
    /// explicit space glyphs — so oxide must NOT additionally insert geometric
    /// word spaces between cursively-adjacent Arabic letters (which would shatter
    /// words, e.g. `إسبريسو` → `إس بر يسو`).
    saw_reversed_chars: bool,
    /// Whether we're currently inside an /Artifact marked content context
    ///
    /// Per PDF Spec Section 14.6, artifact content should be excluded from text extraction.
    /// This flag is true when any ancestor in the marked_content_stack has is_artifact=true.
    inside_artifact: bool,
    /// The page's visible box, against which a run of pagination that names
    /// no role is placed (see [`Self::set_pagination_page_box`]).
    pagination_page_box: Option<(crate::geometry::Rect, i32)>,
    /// Layer names (Optional Content Groups) to exclude from extraction.
    ///
    /// When a BDC operator with tag "OC" references an OCG whose /Name matches
    /// one of these entries, all content within that marked content scope is suppressed.
    excluded_layers: HashSet<String>,
    /// Whether we're currently inside an excluded OCG layer.
    ///
    /// True when any ancestor in the marked_content_stack has is_excluded_layer=true.
    inside_excluded_layer: bool,
    /// Clips this walk did not follow because their path was read from its
    /// middle (see [`Self::apply_clip_path`]), reported at the walk's end.
    clips_unfollowed: usize,
    /// Index ranges of the active layer (spans, or characters in character
    /// mode) holding text outside a form's `/BBox` that the form kept and
    /// reported; an enclosing form does not count them again.
    bbox_judged: Vec<(usize, usize)>,
    /// The forms whose out-of-box text was reported on this page.
    bbox_reported: HashSet<ObjectRef>,
    /// Ink / separation names to exclude from extraction.
    ///
    /// When a `cs` operator sets a Separation or DeviceN color space whose ink name(s)
    /// match one of these entries, subsequent text is suppressed until the color space changes.
    excluded_inks: HashSet<String>,
    /// Whether every font is read as one with no `/ToUnicode`.
    ignores_to_unicode: bool,
    /// The fonts read so far as if they had no `/ToUnicode`, by the address
    /// of the font each was made from: one that many forms name is made once.
    fonts_without_to_unicode: BoundedEntryCache<usize, crate::document::FontWithoutToUnicode>,
    /// Whether the current fill color space is an excluded ink.
    ///
    /// Set when SetFillColorSpace resolves to a Separation or DeviceN color space
    /// whose ink name(s) intersect with `excluded_inks`.
    inside_excluded_ink: bool,
    /// Extraction mode: true for spans, false for characters
    extract_spans: bool,
    /// Whether span extraction keeps the runs as drawn (see
    /// [`Self::keep_stream_order`]).
    keep_stream_order: bool,
    /// Buffer for accumulating consecutive Tj operators into single spans
    ///
    /// Per PDF Spec ISO 32000-1:2008 Section 9.4.4 NOTE 6, text strings should
    /// be as long as possible. This buffer accumulates consecutive Tj operators
    /// until a positioning command or state change is encountered.
    tj_span_buffer: Option<TjBuffer>,
    /// The depth of the marked-content scope whose `/ActualText` replacement
    /// `tj_span_buffer` holds, while it is open: the replacement stands for
    /// the whole sequence (§14.9.4), so nested marked content inside it does
    /// not flush it; the scope's own `EMC` does.
    actual_text_run_depth: Option<usize>,
    /// The glyphs each `/ActualText` of the page stands for, where asked for
    /// ([`Self::extract_replaced_text`]), which reads characters.
    replaced_text: Option<Vec<ReplacedText>>,
    /// Sequence counter for TextSpan ordering
    ///
    /// Used as a tie-breaker when sorting spans by Y-coordinate. Ensures
    /// that spans with identical Y-coordinates maintain extraction order.
    span_sequence_counter: usize,
    /// The font each span was drawn with, by its `sequence`: the font its
    /// glyphs were decoded with, the one the last `Tf` selected (a form's
    /// own resources apply to the `Tf` inside it, and a form that selects
    /// none draws in the font current at its `Do`, ISO 32000-1:2008 §8.10.1,
    /// §9.3.1). Read when the spans are named for their fonts, after the
    /// forms have ended.
    span_fonts: Vec<Option<Arc<FontInfo>>>,
    /// The fonts merged spans took from the run glued into them: by the
    /// merged span's `sequence`, the alias it took and that run's font. The
    /// pieces a run is cut into share its `sequence`, so a glue that recorded
    /// the font by `sequence` alone would rename every piece; the alias tells
    /// the merged piece from the others. `None`: the glued run's font was
    /// not recorded, and the merged span is looked up by its alias.
    glued_span_fonts: HashMap<usize, Vec<(String, Option<Arc<FontInfo>>)>>,
    /// The spacing in the advances of the page's runs, per run that has any:
    /// read by `cut_spread_runs_at_other_glyphs` once every run exists.
    spacing_records: Vec<SpacingRecord>,

    /// The spacing after the last glyph of each run that ends in some, by the
    /// run's `TextSpan::sequence`; of a run that was cut, of its last piece.
    /// Read by the merge, once every pass that may cut a run is done.
    trailing_spacing: HashMap<usize, NotedSpacing>,
    /// History of TJ array offsets for statistical analysis
    ///
    /// Tracks TJ offset values to detect justified vs. normal text through
    /// statistical distribution analysis (coefficient of variation).
    /// Used to dynamically adjust spacing thresholds per ISO 32000-1:2008 Section 9.4.4.
    tj_offset_history: Vec<f32>,
    /// Running sum / sum-of-squares so `analyze_tj_distribution` is O(1) rather
    /// than re-scanning the offset history (called once per TJ offset → O(n²)
    /// per page). `tj_stats_len` is the history length they cover; if the
    /// history is replaced wholesale, `analyze` recomputes once. f64 for precision.
    tj_sum: f64,
    tj_sum_sq: f64,
    tj_stats_len: usize,
    /// Character-level tracking for word boundary detection
    ///
    /// Collects CharacterInfo for each character during TJ array processing.
    /// This provides character-level positioning, width, and TJ offset data
    /// to WordBoundaryDetector for primary word boundary detection.
    /// Per ISO 32000-1:2008 Section 9.4.4, character-level analysis improves accuracy.
    tj_character_array: Vec<CharacterInfo>,
    /// Current X position in text space for character tracking
    ///
    /// Updated as each character in a TJ array is processed. Used to calculate
    /// x_position for CharacterInfo entries (not used after character collection).
    current_x_position: f32,
    /// Word boundary detection mode
    ///
    /// Controls whether WordBoundaryDetector is used as:
    /// - Tiebreaker: Only when TJ and geometric signals conflict (default)
    /// - Primary: Before creating TextSpans from tj_character_array
    word_boundary_mode: WordBoundaryMode,
    /// Cached current font (updated on Tf). Avoids per-Tj HashMap lookup
    /// in advance_position_for_string.
    cached_current_font: Option<Arc<FontInfo>>,
    /// The font object current at each `q` whose state the stack stored, by
    /// the depth that save made: `Q` restores it with the rest of the
    /// graphics state (ISO 32000-1:2008 §8.4.2, the text font is part of it,
    /// §9.3.1), so inside a form whose resources name another font as the
    /// saved one was named, the restored font is the saved one, not the one
    /// its name selects in the form.
    saved_fonts: Vec<(usize, Option<Arc<FontInfo>>)>,
    /// Stack of MCID content-stream scopes (ISO 32000-1:2008 §14.7.4.3).
    ///
    /// Bottom of the stack is the page's own content-stream scope
    /// (`McidScope::Page(page_index)`). Each entry into a Form XObject
    /// via `Do` pushes a `McidScope::Form(form_ref)`; the matching
    /// pop restores the outer scope. The top of the stack stamps every
    /// `TextSpan` emitted while it is active. Tiling-Pattern walks are
    /// not currently traversed by the extractor (patterns rasterize
    /// independently); the spec-strict three-variant scope still
    /// covers `Pattern(_)` in the data model so future pattern-content
    /// walks can populate it.
    mcid_scope_stack: Vec<crate::structure::McidScope>,
}

/// The stroke colour `K` sets before it is converted to RGB: converted when
/// read (`TextExtractor::resolve_stroke_colour`). The three channels are the
/// NaN bit pattern no conversion gives.
const STROKE_NOT_CONVERTED: (f32, f32, f32) = (
    f32::from_bits(0x7fc0_dead),
    f32::from_bits(0x7fc0_dead),
    f32::from_bits(0x7fc0_dead),
);

fn is_stroke_not_converted(rgb: (f32, f32, f32)) -> bool {
    [rgb.0, rgb.1, rgb.2]
        .iter()
        .all(|v| v.to_bits() == 0x7fc0_dead)
}

/// What [`TextExtractor::merge_adjacent_spans`] keeps of the run it is
/// building, as runs are appended to it: reading them off its whole text at
/// every step made joining a line of L glyphs drawn one per show O(L²).
struct GrowingRun {
    /// Characters in the run's text.
    chars: usize,
    /// Whether every character has an advance a standard font lists.
    all_listed: bool,
    /// Whether the text holds an Arabic letter.
    arabic: bool,
    /// Whether the text holds a strong right-to-left character.
    strong_rtl: bool,
    /// The sum of the run's first `.0` widths, `.1`, added in order from the
    /// start as `Iterator::sum` adds them; `None` until asked, and dropped
    /// whenever the widths before `.0` may have changed. The width after
    /// them is not kept in it: the merge stretches that one (the separator
    /// before the merged-in text) after summing.
    width_prefix: Option<(usize, f32)>,
}

impl GrowingRun {
    fn arabic(t: &str) -> bool {
        !t.is_ascii()
            && t.chars().any(|c| {
                ('\u{0600}'..='\u{06FF}').contains(&c)
                    || ('\u{0750}'..='\u{077F}').contains(&c)
                    || ('\u{08A0}'..='\u{08FF}').contains(&c)
            })
    }

    fn of(text: &str) -> Self {
        crate::work::add(crate::work::Work::MergeChars, text.len());
        Self {
            chars: text.chars().count(),
            all_listed: text.chars().all(crate::fonts::FontInfo::has_listed_advance),
            arabic: Self::arabic(text),
            strong_rtl: text.chars().any(crate::text::bidi::is_strong_rtl),
            width_prefix: None,
        }
    }

    /// The run's text grew by `added`.
    fn extend(&mut self, added: &str) {
        crate::work::add(crate::work::Work::MergeChars, added.len());
        self.chars += added.chars().count();
        self.all_listed = self.all_listed
            && added
                .chars()
                .all(crate::fonts::FontInfo::has_listed_advance);
        self.arabic = self.arabic || Self::arabic(added);
        self.strong_rtl = self.strong_rtl || added.chars().any(crate::text::bidi::is_strong_rtl);
    }

    /// The last of the run's `count` widths is another one now: a sum of
    /// widths before it still holds.
    fn last_width_changed(&mut self, count: usize) {
        self.width_prefix = self.width_prefix.filter(|&(summed, _)| summed < count);
    }

    /// `widths[..end].iter().sum()` for `end >= 1`, adding only the widths
    /// past those summed last time, and the last one afresh.
    fn sum_widths(&mut self, widths: &[f32], end: usize) -> f32 {
        let last = end - 1;
        let (from, mut sum) = match self.width_prefix {
            Some((k, s)) if k <= last => (k, s),
            _ => (0, std::iter::empty::<f32>().sum::<f32>()),
        };
        crate::work::add(crate::work::Work::MergeChars, last - from + 1);
        for w in &widths[from..last] {
            sum += *w;
        }
        self.width_prefix = Some((last, sum));
        sum + widths[last]
    }
}

/// How far apart, per channel, two fill colours may be and still be one
/// ink. A scanned page's text layer and an OCR'd form set each glyph in
/// the grey its scan sampled — near-blacks a tenth apart that the eye reads
/// as one black — while text set apart by colour (red, blue, a mid grey
/// against black) differs by a quarter of the range or more.
const INK_TOLERANCE: f32 = 0.2;

/// How many characters at the end of a run are looked through for the letter
/// that tells its direction: a number or a date after a word is shorter.
const NEUTRALS_LOOKED_THROUGH: usize = 32;

/// Whether two fill colours (RGB, 0–1) are one ink for splitting runs: no
/// channel differs by more than [`INK_TOLERANCE`]. Layout heuristic.
fn same_ink(a: (f32, f32, f32), b: (f32, f32, f32)) -> bool {
    (a.0 - b.0).abs() <= INK_TOLERANCE
        && (a.1 - b.1).abs() <= INK_TOLERANCE
        && (a.2 - b.2).abs() <= INK_TOLERANCE
}

impl<'doc> TextExtractor<'doc> {
    /// Fraction of a glyph's advance width considered "overlap" for
    /// duplicate detection. Used by both `deduplicate_overlapping_chars`
    /// and `deduplicate_overlapping_spans`.
    ///
    /// 0.30 comfortably catches real render-pass duplicates
    /// (stroke+fill, bold shadow, outline+fill) which sit well under
    /// 5 % of one advance apart, while staying below typical heaviest
    /// kerning (≤ 20 % of advance) so legitimate narrow-glyph
    /// neighbours (`ll`, `rr`, `II`, `ii`) are preserved.
    const DEDUP_OVERLAP_RATIO: f32 = 0.30;

    /// Absolute cap on the overlap window (in PDF points).
    ///
    /// Preserves pre-ratio v0.3.x behaviour for pathologically
    /// oversized advance values (drop-caps, large display text) where
    /// 30 % of the advance would swallow legitimate neighbours.
    const DEDUP_OVERLAP_CAP_PT: f32 = 2.0;

    /// The furthest apart, in points, two baselines may be for two runs on
    /// them to be one drawing; for text smaller than 4 pt, half its size.
    const DEDUP_SAME_LINE_PT: f32 = 2.0;

    /// Create a new text extractor with default configuration.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::extractors::TextExtractor;
    ///
    /// let extractor = TextExtractor::new();
    /// ```
    pub fn new() -> Self {
        Self::with_config(TextExtractionConfig::default())
    }

    /// Counts the names of `font_dict`, all of which are read each time its fonts are put
    /// in place: a page may paint a form any number of times.
    ///
    /// # Errors
    /// [`Error::Font`] for a large dictionary once those of the page were read for too long.
    pub(crate) fn charge_font_names(&mut self, font_dict: &HashMap<String, Object>) -> Result<()> {
        /// What an entry costs besides its name.
        const FONT_ENTRY_BYTES: usize = 32;
        /// What any form may name, however often it is painted: some hundred fonts.
        const FEW_FONT_NAME_BYTES: usize = 4096;
        /// The most for the larger dictionaries of a page.
        const MAX_FONT_NAME_BYTES_READ: usize = 1 << 28;
        let entries = font_dict.len().saturating_mul(FONT_ENTRY_BYTES);
        let is_spent = self.font_name_bytes_read > MAX_FONT_NAME_BYTES_READ;
        if !(is_spent && entries > FEW_FONT_NAME_BYTES) {
            let names: usize = font_dict.keys().map(String::len).sum();
            let bytes = names.saturating_add(entries);
            if bytes <= FEW_FONT_NAME_BYTES {
                return Ok(());
            }
            self.font_name_bytes_read = self.font_name_bytes_read.saturating_add(bytes);
            if !is_spent {
                return Ok(());
            }
        }
        Err(crate::error::Error::Font(format!(
            "the names of the fonts of large resource dictionaries were read for more than \
             {MAX_FONT_NAME_BYTES_READ} bytes on one page; no more of them are"
        )))
    }

    /// Create a new text extractor with custom configuration.
    ///
    /// # Arguments
    ///
    /// * `config` - Configuration for text extraction heuristics
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::extractors::{TextExtractor, TextExtractionConfig};
    ///
    /// // Use custom space threshold
    /// let config = TextExtractionConfig::with_space_threshold(-80.0);
    /// let extractor = TextExtractor::with_config(config);
    /// ```
    pub fn with_config(config: TextExtractionConfig) -> Self {
        let word_boundary_mode = config.word_boundary_mode;
        Self {
            state_stack: GraphicsStateStack::new(),
            clip_path_rects: Vec::new(),
            font_name_bytes_read: 0,
            clip_path_other: false,
            clip_path_begun: false,
            clip_asked_for: None,
            clip_path_unbegun_segment: false,
            clip_path_bounds: None,
            clip_path_points: Vec::new(),
            fonts: HashMap::new(),
            font_undo: Vec::new(),
            pending_fonts: HashMap::new(),
            pending_base_names: HashMap::new(),
            pending_version: 0,
            named_listing: None,
            tj_prepass_memo: HashMap::new(),
            spans: Vec::new(),
            chars: Vec::new(),
            resources: None,
            color_space_plans: std::collections::HashMap::new(),
            ext_gstate_font_names: std::collections::HashMap::new(),
            device_cmyk_transform: None,
            cmyk_profile_transforms: std::collections::HashMap::new(),
            output_intent_transform: None,
            document: None,
            processed_xobjects: HashMap::new(),
            warned_cap_families: std::collections::HashSet::new(),
            xobject_draw_order: Vec::new(),
            xobject_skips: Vec::new(),
            repeated_text: Allowance::of(MAX_REPEATED_TEXT_BYTES),
            is_text_of_forms_cut: false,
            cached_xobject_refs: HashMap::new(),
            xobject_limit_reported: false,
            unresolved_fonts_reported: HashSet::new(),
            diagnostic_page: None,
            resource_scope_form: None,
            resource_failures: 0,
            strict_failure: None,
            text_before_tf_reported: false,
            reversed_chars_depth: 0,
            ext_gstate_fonts: HashMap::new(),
            xobject_depth: 0,
            xobject_decode_count: 0,
            open_form_content: 0,
            config,
            merging_config: SpanMergingConfig::default(),
            current_mcid: None,
            mc_actualtext_mcids: HashSet::new(),
            code_mapping: CodeMapping::default(),
            extract_spans: true, // Default to span mode (PDF spec compliant)
            keep_stream_order: false,
            tj_span_buffer: None, // No buffer initially
            actual_text_run_depth: None,
            replaced_text: None,
            spacing_records: Vec::new(),
            trailing_spacing: HashMap::new(),
            span_sequence_counter: 0, // Initialize sequence counter
            span_fonts: Vec::new(),
            glued_span_fonts: HashMap::new(),
            next_bdc_seq: 0,
            marked_content_stack: Vec::new(), // Track marked content contexts
            form_mc_floor: 0,
            form_mc_breached: false,
            form_hid_outside_bbox: false,
            filter_digest: 0,
            mark_inherit: Vec::new(),
            saw_reversed_chars: false,
            inside_artifact: false, // Track artifact state
            pagination_page_box: None,
            excluded_layers: HashSet::new(),
            inside_excluded_layer: false,
            clips_unfollowed: 0,
            bbox_judged: Vec::new(),
            bbox_reported: HashSet::new(),
            excluded_inks: HashSet::new(),
            ignores_to_unicode: false,
            fonts_without_to_unicode: BoundedEntryCache::new(512),
            inside_excluded_ink: false,
            tj_offset_history: Vec::with_capacity(1000), // Track TJ offsets for statistical analysis
            tj_sum: 0.0,
            tj_sum_sq: 0.0,
            tj_stats_len: 0,
            tj_character_array: Vec::new(), // Character tracking for word boundaries
            current_x_position: 0.0,        // Start at origin
            word_boundary_mode,             // Word boundary detection mode
            cached_current_font: None,      // Set on first Tf
            saved_fonts: Vec::new(),
            // Default to Page(0); `set_page_index` overrides before
            // extraction. Form XObject `Do` invocations push their
            // own scope on top.
            mcid_scope_stack: vec![crate::structure::McidScope::Page(0)],
        }
    }

    /// The page's visible box (the crop box within the media box) and its
    /// `/Rotate`. A run of pagination that names no role (no `/Subtype`, no
    /// `/Attached`, ISO 32000-1:2008 §14.8.2.2.2, Table 330) is placed
    /// against it as the page is displayed: wholly in the upper half of the
    /// box a header, wholly in the lower half a footer; an artifact that
    /// gives its own `/BBox` is placed by that extent. Without the box such
    /// a run stays pagination of no role.
    pub fn set_pagination_page_box(&mut self, page_box: crate::geometry::Rect, rotate: i32) {
        self.pagination_page_box = Some((page_box, rotate));
    }

    /// Stamp this extractor with the page index it is processing.
    ///
    /// Used so spans (and the lookup keys for `/ActualText`) carry the
    /// correct `McidScope::Page(page_index)` when the extractor is not
    /// currently inside a Form XObject.
    pub fn set_page_index(&mut self, page_index: u32) {
        // The first entry is always the page scope (Form scopes are
        // pushed on top by `Do` and popped before the extractor
        // finishes); update it in place.
        if let Some(first) = self.mcid_scope_stack.first_mut() {
            *first = crate::structure::McidScope::Page(page_index);
        } else {
            self.mcid_scope_stack
                .push(crate::structure::McidScope::Page(page_index));
        }
    }

    /// Whether a form draw under `key` was seen once before. The first
    /// sighting is noted and answers `false`: a form drawn once is never
    /// replayed, so its spans are not copied into the replay cache until a
    /// second draw shows it repeats (`PdfDocument::xobject_spans_seen`).
    fn seen_before(doc: &crate::document::PdfDocument, key: (ObjectRef, [i64; 6], u64)) -> bool {
        let mut seen = doc.xobject_spans_seen.lock_or_recover();
        if seen.contains_key(&key) {
            seen.remove(&key);
            true
        } else {
            seen.insert(key, ());
            false
        }
    }

    /// Current MCID scope (top of the stack) — what should be stamped
    /// on every new `TextSpan`.
    /// What a form drawn here inherits that its spans record: the text and
    /// colour state, the marked-content context, and whether content is
    /// suppressed. Part of the form-span cache key, so a form drawn under one
    /// context is never served spans recorded under another.
    fn inherited_span_context(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let st = self.state_stack.current();
        st.font_name.hash(&mut h);
        // The font object the name selects here, which a form that selects
        // none draws in: one name can select different fonts on different
        // pages. Its address is its identity while the font is alive, and a
        // cache entry whose spans were drawn in it holds it alive (their
        // recorded fonts), so no other font can take that address while the
        // entry could be served.
        self.cached_current_font
            .as_ref()
            .map(|f| Arc::as_ptr(f) as usize)
            .hash(&mut h);
        for v in [
            st.font_size,
            st.char_space,
            st.word_space,
            st.horizontal_scaling,
            st.text_rise,
            st.fill_color_rgb.0,
            st.fill_color_rgb.1,
            st.fill_color_rgb.2,
        ] {
            v.to_bits().hash(&mut h);
        }
        st.render_mode.hash(&mut h);
        st.text_wmode.hash(&mut h);
        self.current_mcid.hash(&mut h);
        format!("{:?}", self.current_artifact_type()).hash(&mut h);
        self.is_content_suppressed().hash(&mut h);
        // Under layer or ink filters, which content the form's walk hides
        // depends on them: its spans are kept apart for each set. Without
        // filters the key is as it always was.
        if self.filter_digest != 0 {
            self.filter_digest.hash(&mut h);
            // An ink filter is judged by the fill colour space's name, which
            // a form's own `q … Q` reads again against its resources.
            if !self.excluded_inks.is_empty() {
                st.fill_color_space.hash(&mut h);
            }
        }
        // The clips in force decide which of the form's glyphs are hidden.
        if let Some(region) = &st.text_clip {
            for r in region.iter() {
                for v in [r.x, r.y, r.width, r.height] {
                    ((v * 1000.0).round() as i64).hash(&mut h);
                }
            }
        }
        h.finish()
    }

    /// Append a cached form's spans as executing the form here would have:
    /// numbered from the current counters, marked-content sequences the form
    /// opened renumbered after the caller's, the ones it inherited taken from
    /// the caller, and both counters advanced past the form.
    /// Record `key` as drawn on this page and return its draw order (1 for
    /// the first pair drawn).
    fn mark_xobject_drawn(&mut self, key: (ObjectRef, [i64; 6])) -> usize {
        self.xobject_draw_order.push(key);
        let order = self.xobject_draw_order.len();
        self.processed_xobjects.insert(key, order);
        order
    }

    fn replay_cached_form_spans(&mut self, cached: &CachedFormSpans) {
        // The form's codes are shown again without being decoded again; they
        // count in the open scope, so a form enclosing this one counts them.
        crate::fonts::font_dict::add_to_open_scope(
            cached.code_mapping.unmapped,
            cached.code_mapping.guessed,
        );
        let sequence_base = self.span_sequence_counter;
        let bdc_base = self.next_bdc_seq;
        let inherited_bdc = self.current_bdc_seq();
        for (k, (span, own_bdc)) in cached.spans.iter().zip(&cached.own_bdc).enumerate() {
            let mut span = span.clone();
            span.sequence += sequence_base;
            if let Some(Some(font)) = cached.fonts.get(k) {
                self.note_span_font(span.sequence, Arc::clone(font));
            }
            span.bdc_seq = match own_bdc {
                Some(offset) => bdc_base.saturating_add(*offset),
                None => inherited_bdc,
            };
            self.keep_span(span);
        }
        self.spacing_records
            .extend(cached.spacing.iter().map(|r| SpacingRecord {
                sequence: r.sequence + sequence_base,
                ..r.clone()
            }));
        self.span_sequence_counter += cached.sequence_advance;
        self.next_bdc_seq = self.next_bdc_seq.saturating_add(cached.bdc_advance);
    }

    fn current_bdc_seq(&self) -> u32 {
        // A table cell owns the BDC that declared `/MCID`, not the innermost
        // BMC/BDC. Nested `/Span BMC` inside `/TD << /MCID n >> BDC` inherits
        // that sequence (§14.7.4.2); a later BDC that redeclares the same
        // number is a different sequence and must not join the cell.
        if let Some(top) = self.mark_inherit_top() {
            return top
                .and_then(|m| m.mcid_owner)
                .and_then(|i| self.marked_content_stack.get(i))
                .or_else(|| self.marked_content_stack.last())
                .map_or(0, |c| c.bdc_seq);
        }
        self.marked_content_stack
            .iter()
            .rev()
            .find(|c| c.own_mcid.is_some())
            .or_else(|| self.marked_content_stack.last())
            .map(|c| c.bdc_seq)
            .unwrap_or(0)
    }

    /// End the buffered run when the fill colour in force is not the ink it
    /// began in ([`same_ink`]), whichever operator changed it (`rg`, `g`, `k`,
    /// `sc`, `scn`, or a restored graphics state): a span's colour is its
    /// first glyph's, and all its text is within [`INK_TOLERANCE`] of it.
    fn flush_tj_span_buffer_if_fill_changed(&mut self) -> Result<()> {
        let now = self.state_stack.current().fill_color_rgb;
        if self
            .tj_span_buffer
            .as_ref()
            .is_some_and(|b| !same_ink(b.fill_color_rgb, now))
        {
            self.flush_tj_span_buffer()?;
        }
        Ok(())
    }

    fn current_mcid_scope(&self) -> crate::structure::McidScope {
        self.mcid_scope_stack
            .last()
            .cloned()
            .unwrap_or(crate::structure::McidScope::Page(0))
    }

    /// Create a new text extractor with custom merging configuration.
    ///
    /// This allows fine-tuning how adjacent spans are merged and when spaces
    /// are inserted, useful for documents with unusual spacing patterns.
    ///
    /// # Arguments
    ///
    /// * `merging_config` - Configuration for span merging thresholds
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::extractors::{TextExtractor, SpanMergingConfig};
    ///
    /// // Use aggressive space insertion for dense layouts
    /// let config = SpanMergingConfig::aggressive();
    /// let extractor = TextExtractor::new().with_merging_config(config);
    /// ```
    pub fn with_merging_config(mut self, merging_config: SpanMergingConfig) -> Self {
        self.merging_config = merging_config;
        self
    }

    /// Set the resources dictionary for this extractor.
    ///
    /// This allows the extractor to access XObjects and fonts during extraction.
    pub fn set_resources(&mut self, resources: Object) {
        self.set_resources_shared(std::sync::Arc::new(resources));
    }

    /// [`set_resources`](Self::set_resources) with a dictionary the caller
    /// shares (from the object cache): nothing is copied.
    pub(crate) fn set_resources_shared(&mut self, resources: std::sync::Arc<Object>) {
        self.resources = Some(resources);
        self.color_space_plans.clear();
        self.ext_gstate_font_names.clear();
        self.device_cmyk_transform = None;
    }

    /// Set the document reference for loading XObjects.
    pub fn set_document(&mut self, document: &'doc crate::document::PdfDocument) {
        self.document = Some(document);
    }

    /// Take ownership of the set of MCIDs whose marked-content
    /// sequence carried an inline `/ActualText` property on this
    /// extraction.
    ///
    /// The set is observed by the BDC handler; this method drains it
    /// out so the document layer can stash it on a per-page side
    /// channel for the struct-tree-scope ActualText applier.
    pub fn take_mc_actualtext_mcids(&mut self) -> HashSet<u32> {
        std::mem::take(&mut self.mc_actualtext_mcids)
    }

    /// How this extraction's codes mapped to Unicode, drained so the
    /// document keeps it with the page.
    pub(crate) fn take_code_mapping(&mut self) -> CodeMapping {
        std::mem::take(&mut self.code_mapping)
    }

    /// Whether this extraction leaves layers or inks out, so shows less than
    /// the page does.
    pub(crate) fn leaves_content_out(&self) -> bool {
        self.has_emission_filter()
    }

    /// Read every font as one with no `/ToUnicode`: by the other methods of
    /// ISO 32000-1:2008 §9.10.2 and the font program's own tables.
    pub(crate) fn ignore_to_unicode(&mut self) {
        self.ignores_to_unicode = true;
    }

    /// Whether [`Self::ignore_to_unicode`] was asked for: the fonts here are
    /// then not the ones the document keeps for its other reads.
    pub(crate) fn ignores_to_unicode(&self) -> bool {
        self.ignores_to_unicode
    }

    /// Set layer names (Optional Content Groups) to exclude from extraction.
    ///
    /// Content within BDC/EMC scopes tagged "OC" whose OCG /Name matches one of
    /// the provided names will be suppressed during text extraction.
    pub fn set_excluded_layers(&mut self, layers: HashSet<String>) {
        self.excluded_layers = layers;
        self.filter_digest = self.digest_of_filters();
    }

    /// The layers and inks left out, as one digest (none: 0): the names
    /// sorted, so a set is one digest in whatever order it was given.
    fn digest_of_filters(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        if self.excluded_layers.is_empty() && self.excluded_inks.is_empty() {
            return 0;
        }
        let mut layers: Vec<&String> = self.excluded_layers.iter().collect();
        layers.sort();
        let mut inks: Vec<&String> = self.excluded_inks.iter().collect();
        inks.sort();
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (layers, inks).hash(&mut h);
        h.finish() | 1
    }

    /// Set ink / separation names to exclude from extraction.
    ///
    /// When the fill color space is a Separation or DeviceN whose ink name(s)
    /// intersect with any of the provided names, subsequent text is suppressed
    /// until the color space changes to a non-excluded one.
    ///
    /// **DeviceN behavior:** For DeviceN color spaces (e.g.
    /// `[/DeviceN [/Cyan /SpotGold] ...]`), text is suppressed if ANY ink in
    /// the array matches — even process colors sharing the DeviceN definition.
    /// This is because tint values are not evaluated during extraction.
    pub fn set_excluded_inks(&mut self, inks: HashSet<String>) {
        self.excluded_inks = inks;
        self.filter_digest = self.digest_of_filters();
    }

    // ========================================================================
    // Debug/profiling helpers — exposed for examples/debug_katalog.rs
    // ========================================================================

    /// Convenience wrapper: identical to `set_document`.
    pub fn set_document_ptr(&mut self, doc: &'doc crate::document::PdfDocument) {
        self.set_document(doc);
    }

    /// Prepare for span extraction mode (same setup as extract_text_spans preamble).
    pub fn prepare_for_span_extraction(&mut self) {
        self.extract_spans = true;
        self.spans.clear();
        self.span_sequence_counter = 0;
        self.span_fonts.clear();
        self.glued_span_fonts.clear();
        self.spacing_records.clear();
    }

    /// Runs one operator, for tests that drive the extractor operator by
    /// operator.
    #[cfg(test)]
    pub(crate) fn execute_operator_public(&mut self, op: crate::content::Operator) -> Result<()> {
        self.execute_operator(op)
    }

    /// Flushes the buffered `TJ` span, for the same tests.
    #[cfg(test)]
    pub(crate) fn flush_public(&mut self) -> Result<()> {
        self.flush_tj_span_buffer()
    }

    /// A `TJ` number as horizontal writing states it: a negative one opens a
    /// gap. Down a vertical line it is a positive one that does (ISO
    /// 32000-1:2008 §9.4.3, Table 109).
    fn tj_number_along_line(&self, offset: f32) -> f32 {
        if self.state_stack.current().text_wmode == 0 {
            offset
        } else {
            -offset
        }
    }

    /// A `TJ` number as the value the word-space test weighs, in thousandths
    /// of an em: a stand-in for the decision, not a gap. ISO 32000-1:2008
    /// §9.4.4 moves the pen after each glyph by its width less the number,
    /// plus `Tc`. In a run tracked by a negative `Tc`, the gap a number leaves
    /// is the number less the tracking given back, and the run's own space is
    /// narrower by as much (§9.3.2 tracks every glyph): that gap is weighed
    /// against the space as the run sets it, so a number that only undoes the
    /// tracking is no word space and a tight heading keeps its word gaps. The
    /// number alone also sets one gap apart from the letter gaps beside it,
    /// all pulled back alike: where it leaves the letters at least a tenth of
    /// an em apart (the word margin other readers use), it is weighed as it
    /// stands, so a lightly tracked line keeps a word gap the threshold
    /// passes. A positive `Tc` is the run's own letter spacing, opened
    /// between every glyph alike, and is not counted. Down a vertical line a
    /// positive `Tc` draws the glyphs together (§9.3.2), and so it does where
    /// the size is negative.
    fn tj_offset_gap(&self, offset: f32) -> f32 {
        let state = self.state_stack.current();
        let offset = self.tj_number_along_line(offset);
        let spacing_em = if state.text_wmode == 0 {
            state.char_space / state.font_size
        } else {
            -state.char_space / state.font_size
        };
        if !spacing_em.is_finite() || !offset.is_finite() {
            return offset;
        }
        let tracking = -1000.0 * spacing_em.min(0.0);
        if tracking <= 0.0 {
            return offset;
        }
        let space = state
            .font_name
            .as_ref()
            .and_then(|name| self.fonts.get(name))
            .map(|font| font.get_space_glyph_width())
            .filter(|w| w.is_finite() && *w > 0.0)
            .unwrap_or(250.0);
        let tracked_space = space - tracking;
        let left = offset + tracking;
        let weighed = if tracked_space < 0.25 * space {
            left
        } else {
            left * space / tracked_space
        };
        if left <= -TJ_VISIBLE_WORD_GAP {
            weighed.min(offset)
        } else {
            weighed
        }
    }

    /// Calculate adaptive TJ offset threshold based on font size and text justification.
    ///
    /// When `use_adaptive_tj_threshold` is enabled, this method calculates the TJ offset
    /// threshold dynamically using the formula:
    ///
    /// ```text
    /// adaptive_threshold = -(space_width * font_size * margin_ratio) / 1000
    /// ```
    ///
    /// Where `margin_ratio` is adjusted based on justified vs normal text detection:
    /// - **Justified text** (high CV > 0.5): Uses 3× the normal ratio (conservative)
    ///   to prevent false space insertions from arbitrary TJ offsets
    /// - **Normal text** (low CV ≤ 0.5): Uses the default ratio (aggressive)
    ///
    /// # Adaptive Threshold Enhancement
    ///
    /// Per ISO 32000-1:2008 Section 9.4.4, justified text uses arbitrary TJ offsets to
    /// distribute whitespace. This method detects justified text through statistical
    /// analysis (coefficient of variation) and adapts the threshold accordingly.
    ///
    /// # Fallback Behavior
    ///
    /// If adaptive thresholds are disabled, this method returns the static
    /// `space_insertion_threshold` from the configuration.
    ///
    /// # PDF Spec Compliance
    ///
    /// Per Section 9.10: "Determining word boundaries is not specified by PDF."
    /// This method uses only spec-defined TJ values and geometric positions.
    fn calculate_adaptive_tj_threshold(&self) -> f32 {
        // Check if adaptive thresholds are enabled
        if !self.config.use_adaptive_tj_threshold {
            return self.config.space_insertion_threshold;
        }

        // Get current text state
        let state = self.state_stack.current();

        // ==============================================================================
        // FONT-AWARE ADAPTIVE THRESHOLD WITH JUSTIFIED TEXT DETECTION
        // (ISO 32000-1:2008 Section 9.4.4, 9.6.3, 9.10)
        // ==============================================================================

        let font_size = state.font_size;

        // Get font from current text state to access space glyph width
        // ISO 32000-1:2008 Section 9.6.3: Font metrics (glyph widths)
        let space_width_units = state
            .font_name
            .as_ref()
            .and_then(|name| self.fonts.get(name))
            .map(|font| font.get_space_glyph_width())
            .unwrap_or(250.0); // Fallback: Times-Roman typical space width

        // Detect justified vs normal text
        let (is_justified, cv) = self.analyze_tj_distribution();

        // Adjust margin ratio based on text justification
        // Justified text: use 3× conservative ratio (reduce false spaces)
        // Normal text: use default ratio
        let margin_ratio = if is_justified {
            self.config.word_margin_ratio * 3.0 // Conservative for justified
        } else {
            self.config.word_margin_ratio // Normal for non-justified
        };

        // Calculate threshold: negative offset required to trigger space insertion
        // Normalized by 1000 (PDF spec font units are 1/1000em)
        let adaptive_threshold = -((space_width_units * font_size * margin_ratio) / 1000.0);

        log::debug!(
            "TJ threshold: {} (justified={}, cv={:.2}, margin_ratio={:.3}, ISO 32000-1 §9.4.4)",
            adaptive_threshold,
            is_justified,
            cv,
            margin_ratio
        );

        adaptive_threshold
    }

    /// Analyze TJ offset distribution to detect justified vs normal text.
    ///
    /// This method performs statistical analysis on collected TJ offsets to determine
    /// if the document uses justified alignment. Justified text has high variance in TJ
    /// offsets (to distribute whitespace), while normally-spaced text has low variance.
    ///
    /// # Returns
    ///
    /// A tuple `(is_justified: bool, coefficient_of_variation: f32)` where:
    /// - `is_justified`: true if CV > 0.5 (high variance = justified text)
    /// - `coefficient_of_variation`: standard deviation / mean (normalized spread)
    ///
    /// # Algorithm
    ///
    /// Per ISO 32000-1:2008 Section 9.4.4, TJ array offsets are in font-relative units
    /// (1/1000 of text space). The distribution is analyzed as:
    ///
    /// 1. Calculate mean of all TJ offsets
    /// 2. Calculate variance: average of squared deviations from mean
    /// 3. Calculate standard deviation: sqrt(variance)
    /// 4. Calculate coefficient of variation: std_dev / |mean|
    ///
    /// # Thresholds
    ///
    /// - CV > 0.5: Justified text (high variance in offsets)
    /// - CV ≤ 0.5: Normal text (consistent spacing)
    ///
    /// # PDF Spec Compliance
    ///
    /// Per ISO 32000-1:2008 Section 9.10 ("Extraction of Text Content"):
    /// "Determining word boundaries is not specified by PDF." This method uses only
    /// spec-defined TJ offset values to infer text characteristics, not semantic assumptions.
    fn analyze_tj_distribution(&self) -> (bool, f32) {
        let n = self.tj_offset_history.len();
        if n == 0 {
            return (false, 0.0);
        }

        // Use the accumulators when current; recompute from the slice if the
        // history was replaced wholesale (same sum order → same result).
        let (sum, sum_sq) = if self.tj_stats_len == n {
            (self.tj_sum, self.tj_sum_sq)
        } else {
            let mut s = 0.0f64;
            let mut sq = 0.0f64;
            for &x in &self.tj_offset_history {
                let x = x as f64;
                s += x;
                sq += x * x;
            }
            (s, sq)
        };

        let nf = n as f64;
        let mean = sum / nf;
        // Variance from accumulators: E[x²] − E[x]². Clamp to ≥0 to absorb
        // floating-point cancellation when the spread is tiny.
        let variance = ((sum_sq / nf) - mean * mean).max(0.0);
        let std_dev = variance.sqrt();

        // Coefficient of variation (normalized spread); guard zero mean.
        let cv = if mean.abs() > 0.001 {
            (std_dev / mean.abs()) as f32
        } else {
            0.0
        };

        let is_justified = cv > 0.5;

        log::debug!(
            "TJ distribution analysis: mean={:.2}, std_dev={:.2}, cv={:.2}, justified={}",
            mean,
            std_dev,
            cv,
            is_justified
        );

        (is_justified, cv)
    }

    /// Update the artifact state based on the marked content stack.
    ///
    /// This method computes whether we're currently inside an artifact region
    /// by checking if any ancestor in the marked_content_stack has is_artifact=true.
    /// Per PDF Spec Section 14.6, artifact content should be excluded from text extraction.
    ///
    /// # Performance
    ///
    /// This is O(n) where n is the depth of the marked content stack (typically 1-5).
    /// Called each time a marked content boundary is crossed (BMC/BDC/EMC).
    fn update_artifact_state(&mut self) {
        // True if ANY ancestor in the stack is an artifact
        self.sync_mark_inherit();
        self.inside_artifact = self.mark_inherit.last().is_some_and(|m| m.artifact);
    }

    /// Bring `mark_inherit` back in step with `marked_content_stack` after a
    /// push or pop: drop the entries of closed sequences and derive the new
    /// ones from their parents.
    fn sync_mark_inherit(&mut self) {
        let stack = &self.marked_content_stack;
        self.mark_inherit.truncate(stack.len());
        while self.mark_inherit.len() < stack.len() {
            let i = self.mark_inherit.len();
            let ctx = &stack[i];
            let parent = self.mark_inherit.last().copied().unwrap_or_default();
            self.mark_inherit.push(MarkInherit {
                artifact: parent.artifact || ctx.is_artifact,
                excluded_layer: parent.excluded_layer || ctx.is_excluded_layer,
                mcid_owner: if ctx.own_mcid.is_some() {
                    Some(i)
                } else {
                    parent.mcid_owner
                },
                actual_text_owner: parent
                    .actual_text_owner
                    .or(ctx.actual_text.is_some().then_some(i)),
                artifact_type_owner: if ctx.artifact_type.is_some() {
                    Some(i)
                } else {
                    parent.artifact_type_owner
                },
            });
        }
    }

    /// The innermost sequence's inheritance, when `mark_inherit` is in step
    /// with the stack (it is after every push and pop; a test that pushes
    /// onto the stack directly reads through the scan instead).
    fn mark_inherit_top(&self) -> Option<Option<&MarkInherit>> {
        (self.mark_inherit.len() == self.marked_content_stack.len())
            .then(|| self.mark_inherit.last())
    }

    /// Update the excluded-layer state based on the marked content stack.
    ///
    /// True if any ancestor in the stack is an excluded OCG layer.
    /// Called each time a marked content boundary is crossed (BMC/BDC/EMC).
    fn update_layer_state(&mut self) {
        self.sync_mark_inherit();
        let top = self.mark_inherit.last();
        self.inside_excluded_layer = top.is_some_and(|m| m.excluded_layer);
    }

    /// Whether content emission should be suppressed.
    ///
    /// Returns true when the current graphics/marked-content state means
    /// extracted text should be discarded. Currently checks:
    /// - Inside an excluded OCG layer (`inside_excluded_layer`)
    /// - Inside an excluded ink / separation color space (`inside_excluded_ink`)
    ///
    /// Note: artifact filtering is handled separately via span metadata and
    /// downstream filtering, so `inside_artifact` is intentionally not checked here.
    fn is_content_suppressed(&self) -> bool {
        self.inside_excluded_layer || self.inside_excluded_ink
    }

    /// Add `span` to the page's spans unless content is suppressed. `font`:
    /// the font its glyphs were decoded with (for a synthetic space, the
    /// current font), recorded for naming it; `None`, no font loaded, records
    /// the font its alias selects here.
    fn push_span_unless_suppressed(
        &mut self,
        mut span: TextSpan,
        axes: Option<[f32; 4]>,
        font: Option<Arc<FontInfo>>,
    ) {
        // A vertical run's box is laid out along its column already.
        let axes = if span.wmode == 0 { axes } else { None };
        // White space lays down no ink a clip could hide: it is never
        // judged, and the line and block breaks it carries stay.
        span.clipped =
            !span.text.trim().is_empty() && self.is_clipped(&run_extent(&span.bbox, axes));
        if let Some(role) = self.pagination_role_by_position(&span) {
            span.artifact_type = Some(ArtifactType::Pagination(role));
        }
        if !self.is_content_suppressed() {
            if let Some(font) = font.or_else(|| self.fonts.get(&span.font_name).cloned()) {
                self.note_span_font(span.sequence, font);
            }
            self.keep_span(span);
        }
    }

    /// Adds `span` to the page's. One read from a form's content counts
    /// against what the page's forms may add; those replayed from the cache
    /// are bounded with it.
    fn keep_span(&mut self, span: TextSpan) {
        if self.xobject_depth > 0 {
            self.repeated_text
                .take(std::mem::size_of::<TextSpan>() + span.heap_bytes());
        }
        self.spans.push(span);
    }

    /// Say that clips were not followed because their path was read from its
    /// middle: the text they bound is kept, and may include text they hide.
    fn report_clips_unfollowed(&mut self) {
        let count = std::mem::take(&mut self.clips_unfollowed);
        if count == 0 {
            return;
        }
        let page = match self.mcid_scope_stack.first() {
            Some(crate::structure::McidScope::Page(p)) => Some(*p as usize),
            _ => None,
        };
        let warning = crate::extractors::warnings::Warning {
            category: crate::extractors::warnings::WarningCategory::ContentSkipped,
            page,
            message: format!(
                "{count} clipping path(s) were not applied to the text: the path was read \
                 from its middle, without the point it begins at, so its shape is unknown; \
                 the text it bounds is kept"
            ),
            spec_section: Some("8.5.2"),
        };
        match self.document {
            Some(doc) => doc.push_structured_warning(warning),
            None => crate::extractors::warnings::push_global_warning(warning),
        }
    }

    /// Parse artifact type and subtype from artifact properties dictionary.
    ///
    /// Per PDF Spec Section 14.8.2.2, artifacts have optional /Type and /Subtype entries:
    /// - /Type: Pagination, Layout, Page, or Background
    /// - /Subtype: For Pagination artifacts: Header, Footer, Watermark, etc.
    ///
    /// # Arguments
    ///
    /// * `props_dict` - The properties dictionary from BDC operator
    ///
    /// # Returns
    ///
    /// The classified artifact type, or None if no type is specified
    fn parse_artifact_type(props_dict: &HashMap<String, Object>) -> Option<ArtifactType> {
        // Extract /Type entry (PDF Spec Section 14.8.2.2)
        let artifact_type_name = props_dict
            .get("Type")
            .and_then(|obj| obj.as_name())
            .map(|s| s.to_lowercase());

        // Extract /Subtype entry for Pagination artifacts
        let subtype_name = props_dict
            .get("Subtype")
            .and_then(|obj| obj.as_name())
            .map(|s| s.to_lowercase());

        match artifact_type_name.as_deref() {
            Some("pagination") => {
                let subtype = match subtype_name.as_deref() {
                    Some("header") => PaginationSubtype::Header,
                    Some("footer") => PaginationSubtype::Footer,
                    Some("watermark") => PaginationSubtype::Watermark,
                    Some("pagenumber") | Some("page") => PaginationSubtype::PageNumber,
                    // No /Subtype: the edge the artifact is attached to says
                    // which it is (Table 330: /Attached names the page edges
                    // the artifact is attached to). One edge, top or bottom,
                    // is a header or a footer; two edges or a side name no
                    // single role.
                    None => Self::subtype_from_attached_edges(props_dict),
                    _ => PaginationSubtype::Other,
                };
                Some(ArtifactType::Pagination(subtype))
            },
            Some("layout") => Some(ArtifactType::Layout),
            Some("page") => Some(ArtifactType::Page),
            Some("background") => Some(ArtifactType::Background),
            None => {
                // No /Type specified - check if /Subtype alone indicates pagination
                // Some PDFs use /Subtype without /Type
                match subtype_name.as_deref() {
                    Some("header") => Some(ArtifactType::Pagination(PaginationSubtype::Header)),
                    Some("footer") => Some(ArtifactType::Pagination(PaginationSubtype::Footer)),
                    Some("watermark") => {
                        Some(ArtifactType::Pagination(PaginationSubtype::Watermark))
                    },
                    _ => None,
                }
            },
            _ => None, // Unknown type
        }
    }

    /// Whether a pagination artifact's property list says nothing of its
    /// role: no `/Subtype` and no `/Attached` (Table 330). One attached to a
    /// side edge, or to both the top and the bottom, says where it belongs
    /// and keeps no single role; only one that names no edge is placed by
    /// where it stands.
    fn pagination_names_no_role(props_dict: &HashMap<String, Object>) -> bool {
        props_dict
            .get("Subtype")
            .and_then(Object::as_name)
            .is_none()
            && props_dict
                .get("Attached")
                .and_then(Object::as_array)
                .is_none_or(|edges| edges.is_empty())
    }

    /// The artifact's own `/BBox` (Table 330: its extent, in default user
    /// space), when it is four finite numbers.
    fn artifact_bbox(props_dict: &HashMap<String, Object>) -> Option<crate::geometry::Rect> {
        let a = props_dict.get("BBox").and_then(Object::as_array)?;
        if a.len() != 4 {
            return None;
        }
        let n: Vec<f32> = a
            .iter()
            .map(|o| match o {
                Object::Integer(i) => Some(*i as f32),
                Object::Real(r) => Some(*r as f32),
                _ => None,
            })
            .collect::<Option<Vec<f32>>>()?;
        if n.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let (x0, x1) = (n[0].min(n[2]), n[0].max(n[2]));
        let (y0, y1) = (n[1].min(n[3]), n[1].max(n[3]));
        Some(crate::geometry::Rect::new(x0, y0, x1 - x0, y1 - y0))
    }

    /// The role a run of pagination that names none takes from where it is
    /// drawn on the page as the page is displayed (`rotate`, the page's
    /// `/Rotate`, turns it clockwise, §7.7.3.3): wholly in the upper half
    /// a header, wholly in the lower half a footer, across the middle (a
    /// line up the side margin) neither.
    fn pagination_role_at(
        bbox: &crate::geometry::Rect,
        page: &crate::geometry::Rect,
        rotate: i32,
    ) -> Option<PaginationSubtype> {
        // The page axis that runs from the displayed foot to the displayed
        // head, and whether the head is at its high end: unturned, the head
        // is at the top; turned a quarter clockwise, the left edge is.
        let (a, b, lo, len, head_high) = match rotate.rem_euclid(360) {
            90 => (bbox.x, bbox.x + bbox.width, page.x, page.width, false),
            180 => (bbox.y, bbox.y + bbox.height, page.y, page.height, false),
            270 => (bbox.x, bbox.x + bbox.width, page.x, page.width, true),
            _ => (bbox.y, bbox.y + bbox.height, page.y, page.height, true),
        };
        if !a.is_finite() || !b.is_finite() || !lo.is_finite() || !len.is_finite() {
            return None;
        }
        let middle = lo + len / 2.0;
        let (high, low) = if head_high {
            (PaginationSubtype::Header, PaginationSubtype::Footer)
        } else {
            (PaginationSubtype::Footer, PaginationSubtype::Header)
        };
        if a.min(b) >= middle {
            Some(high)
        } else if a.max(b) <= middle {
            Some(low)
        } else {
            None
        }
    }

    /// Mark the runs a form drew from `from` on as the page element its
    /// optional-content group declares it (Table 102): a header or footer,
    /// placed as role-less pagination is; artwork, read as an overlay. A run
    /// already classified, or one the structure tree claims, keeps what it
    /// has.
    fn mark_form_page_element(
        &mut self,
        from: usize,
        element: crate::optional_content::PageElement,
    ) {
        use crate::optional_content::PageElement;
        let page = self.pagination_page_box;
        for span in self.spans.iter_mut().skip(from) {
            if span.artifact_type.is_some() || span.mcid.is_some() {
                continue;
            }
            span.artifact_type = Some(match element {
                PageElement::HeaderFooter => ArtifactType::Pagination(
                    page.and_then(|(b, r)| Self::pagination_role_at(&span.page_bbox(), &b, r))
                        .unwrap_or(PaginationSubtype::Other),
                ),
                PageElement::Artwork => ArtifactType::InferredOverlay,
            });
        }
    }

    /// The pagination role of the open artifact `span` is drawn in, when
    /// that artifact names none and the page's box is known.
    fn pagination_role_by_position(&self, span: &TextSpan) -> Option<PaginationSubtype> {
        if span.artifact_type != Some(ArtifactType::Pagination(PaginationSubtype::Other)) {
            return None;
        }
        let (page, rotate) = self.pagination_page_box?;
        if !self.current_artifact_owner()?.pagination_by_position {
            return None;
        }
        // The box the run covers on the page: a run drawn up the side
        // margin covers the page's height, not its baseline's length.
        Self::pagination_role_at(&span.page_bbox(), &page, rotate)
    }

    /// The pagination role an artifact's `/Attached` array names when it has
    /// no `/Subtype` (ISO 32000-1:2008 §14.8.2.2.2, Table 330): exactly the
    /// top edge is a header, exactly the bottom edge a footer, anything else
    /// (both, a side, nothing) is a pagination artifact of no single role.
    fn subtype_from_attached_edges(props_dict: &HashMap<String, Object>) -> PaginationSubtype {
        let Some(edges) = props_dict.get("Attached").and_then(Object::as_array) else {
            return PaginationSubtype::Other;
        };
        let mut top = false;
        let mut bottom = false;
        let mut other = false;
        for edge in edges.iter().take(8) {
            match edge.as_name() {
                Some("Top") => top = true,
                Some("Bottom") => bottom = true,
                _ => other = true,
            }
        }
        match (top, bottom, other) {
            (true, false, false) => PaginationSubtype::Header,
            (false, true, false) => PaginationSubtype::Footer,
            _ => PaginationSubtype::Other,
        }
    }

    /// Decode a PDF text string (handles UTF-16BE/LE with BOM and PDFDocEncoding).
    ///
    /// Thin delegate to [`crate::optional_content::decode_pdf_text_string`] — that
    /// module owns the canonical implementation shared with the rendering path
    /// (UTF-16BE/LE with BOM, PDFDocEncoding fallback per ISO 32000-1:2008 §7.9.2).
    fn decode_pdf_text_string(bytes: &[u8]) -> String {
        crate::optional_content::decode_pdf_text_string(bytes)
    }

    /// Resolve BDC properties: can be an inline dictionary or a name referencing /Properties resource.
    ///
    /// Thin delegate to `crate::optional_content::resolve_bdc_properties_at`.
    /// Passing `self.document` as `Option` lets the inline-dict fast path work
    /// even on a freshly-constructed extractor with no document attached (used
    /// by unit tests).
    fn resolve_bdc_properties<'a>(
        &self,
        properties: &'a Object,
        resources: Option<&'a Object>,
    ) -> Option<crate::document::Resolved<'a>> {
        crate::optional_content::resolve_bdc_properties_at(properties, resources, self.document)
            .map(|(found, _)| found)
    }

    /// The colour space a `cs`/`CS` operand names: a device family (or its
    /// Table 93 abbreviation) as itself, any other name looked up in the
    /// current `/ColorSpace` resources (§8.6.3, §7.8.3) — an array, or a name
    /// such as `/DeviceRGB` that a resource aliases.
    fn color_space_for(&self, name: &str) -> Option<Object> {
        match name {
            "DeviceGray" | "DeviceRGB" | "DeviceCMYK" | "Pattern" | "G" | "RGB" | "CMYK" => {
                Some(Object::Name(name.to_string()))
            },
            _ => self.resolve_color_space_object(name),
        }
    }

    /// A DeviceCMYK colour as the RGB the renderer paints it: through the
    /// current resources' `/DefaultCMYK` when it is an ICC profile (§8.6.5.6,
    /// which takes precedence), else the document's CMYK output intent
    /// (§14.11.5), else the process-ink model.
    fn device_cmyk_rgb(&mut self, c: f32, m: f32, y: f32, k: f32) -> (f32, f32, f32) {
        // §8.6.5.6: a DefaultCMYK space of any family replaces DeviceCMYK,
        // resolved as the renderer resolves it.
        if let Some(colour) = self
            .default_space_plan("DefaultCMYK")
            .and_then(|plan| plan.convert(self.document, &[c, m, y, k]))
        {
            return colour.rgb;
        }
        self.device_cmyk_rgb_by_document(c, m, y, k)
    }

    /// Convert the current stroke colour if `K` left it for when it is read
    /// (see [`STROKE_NOT_CONVERTED`]).
    fn resolve_stroke_colour(&mut self) {
        let state = self.state_stack.current();
        if !is_stroke_not_converted(state.stroke_color_rgb) {
            return;
        }
        let Some((c, m, y, k)) = state.stroke_color_cmyk else {
            return;
        };
        let rgb = self.device_cmyk_rgb_by_document(c, m, y, k);
        self.state_stack.current_mut().stroke_color_rgb = rgb;
    }

    /// [`Self::device_cmyk_rgb`] where the resources set no `/DefaultCMYK`:
    /// through the document's output intent or the process-ink model, the
    /// same whichever resources are current.
    fn device_cmyk_rgb_by_document(&mut self, c: f32, m: f32, y: f32, k: f32) -> (f32, f32, f32) {
        if self.device_cmyk_transform.is_none() {
            // Through the document's cache: building one costs far more than
            // reading a page, and every page and walk of a page asks for it.
            let document = self.document;
            let build = |p: std::sync::Arc<crate::color::IccProfile>| match document {
                Some(doc) => doc
                    .text_colour_caches()
                    .transform_of(&p, crate::color::RenderingIntent::default()),
                None => std::sync::Arc::new(crate::color::Transform::new_srgb_target(
                    p,
                    crate::color::RenderingIntent::default(),
                )),
            };
            // `[/ICCBased <stream>]`: a stream is an indirect object, so its
            // reference keys the memo.
            let default = self.color_space_for("DefaultCMYK").and_then(|space| {
                let key = space.as_array()?.get(1)?.as_reference()?;
                if let Some(t) = self.cmyk_profile_transforms.get(&key) {
                    return t.clone();
                }
                let t = crate::extractors::images::resolve_icc_profile_from_obj(
                    self.document,
                    &space,
                    None,
                )
                .map(build);
                self.cmyk_profile_transforms.insert(key, t.clone());
                t
            });
            let transform = match default {
                Some(t) => Some(t),
                None => {
                    if self.output_intent_transform.is_none() {
                        self.output_intent_transform = Some(
                            self.document
                                .and_then(|d| d.output_intent_cmyk_profile())
                                .map(build),
                        );
                    }
                    self.output_intent_transform.clone().flatten()
                },
            };
            self.device_cmyk_transform = Some(transform);
        }
        match self.device_cmyk_transform.as_ref().and_then(Option::as_ref) {
            Some(t) => {
                let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                let [r, g, b] = t.convert_cmyk_pixel(q(c), q(m), q(y), q(k));
                (r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0)
            },
            None => cmyk_to_rgb(c, m, y, k),
        }
    }

    /// The page's Default* colour space `key` (`DefaultGray`, `DefaultRGB`
    /// or `DefaultCMYK`) as a plan, when the current resources give one as an
    /// array (§8.6.5.6; a device name there is the family it would replace).
    /// Resolved once per resources; inside it no Default* space applies.
    fn default_space_plan(
        &mut self,
        key: &str,
    ) -> Option<std::sync::Arc<crate::extractors::text_color::ColorSpacePlan>> {
        // The cache keys a Default* space by its name behind a slash, apart
        // from the spaces `cs` names; the three keys asked here are constants,
        // so a lookup builds no string.
        let slot: std::borrow::Cow<'static, str> = match key {
            "DefaultGray" => "/DefaultGray".into(),
            "DefaultRGB" => "/DefaultRGB".into(),
            "DefaultCMYK" => "/DefaultCMYK".into(),
            other => {
                crate::work::add(crate::work::Work::ColourStrings, 1);
                format!("/{other}").into()
            },
        };
        if let Some(plan) = self.color_space_plans.get(slot.as_ref()) {
            return plan.clone();
        }
        let plan = self
            .resolve_color_space_object(key)
            .filter(|space| space.as_array().is_some())
            .and_then(|space| {
                crate::extractors::text_color::ColorSpacePlan::build(self.document, &space)
            })
            .map(std::sync::Arc::new);
        crate::work::add(crate::work::Work::ColourStrings, 1);
        self.color_space_plans
            .insert(slot.into_owned(), plan.clone());
        plan
    }

    /// A DeviceGray or DeviceRGB colour as the page paints it: through the
    /// page's Default* space for the family when it has one (§8.6.5.6), else
    /// as given.
    fn device_rgb(&mut self, key: &str, components: &[f32]) -> (f32, f32, f32) {
        let given = match *components {
            [g] => (g, g, g),
            [r, g, b, ..] => (r, g, b),
            _ => (0.0, 0.0, 0.0),
        };
        self.default_space_plan(key)
            .and_then(|plan| plan.convert(self.document, components))
            .map_or(given, |c| c.rgb)
    }

    /// The colour `components` give in the current fill (`fill`) or stroke
    /// space when it is a device space the page has a Default* space for;
    /// `None` for any other space, or when there is no such default. The
    /// space's name is read where it is, not copied for the call.
    fn current_device_default_colour(
        &mut self,
        fill: bool,
        components: &[f32],
    ) -> Option<crate::extractors::text_color::ReportedColor> {
        let state = self.state_stack.current();
        let space = if fill {
            &state.fill_color_space
        } else {
            &state.stroke_color_space
        };
        let key = default_space_key(space)?;
        self.default_space_plan(key)?
            .convert(self.document, components)
    }

    /// The plan for the colour space a `cs`/`CS` operand names, resolved once
    /// per name for the current resources and shared after: a stream that
    /// sets the same space many times prepares its tint transform and
    /// palette once.
    fn color_space_plan(
        &mut self,
        name: &str,
    ) -> Option<std::sync::Arc<crate::extractors::text_color::ColorSpacePlan>> {
        if let Some(plan) = self.color_space_plans.get(name) {
            return plan.clone();
        }
        // §8.6.5.6: a device family named inside this space — a Separation
        // alternate, an Indexed base — is the page's Default* space for it.
        let defaults = ["DefaultGray", "DefaultRGB", "DefaultCMYK"]
            .map(|key| self.resolve_color_space_object(key));
        let plan = self
            .color_space_for(name)
            .and_then(|space| {
                crate::extractors::text_color::ColorSpacePlan::build_in(
                    self.document,
                    &space,
                    defaults,
                )
            })
            .map(std::sync::Arc::new);
        self.color_space_plans
            .insert(name.to_string(), plan.clone());
        plan
    }

    /// What `read` makes of the colour space that the current `/ColorSpace` resources have
    /// under `name`, read where it is.
    fn with_color_space<T>(&self, name: &str, read: impl FnOnce(&Object) -> T) -> Option<T> {
        // Read where they are: the resources and their /ColorSpace
        // dictionary are shared from the object cache, not copied per lookup.
        let resources = self.resources.as_deref()?;
        let loaded_resources;
        let res_dict = if let Some(res_ref) = resources.as_reference() {
            loaded_resources = self.document?.load_object_shared(res_ref).ok()?;
            &*loaded_resources
        } else {
            resources
        };
        let res_dict = res_dict.as_dict()?;
        let cs_dict_obj = res_dict.get("ColorSpace")?;
        let loaded_cs_dict;
        let cs_dict = if let Some(r) = cs_dict_obj.as_reference() {
            loaded_cs_dict = self.document?.load_object_shared(r).ok()?;
            &*loaded_cs_dict
        } else {
            cs_dict_obj
        };
        let cs_dict = cs_dict.as_dict()?;
        let cs_obj = cs_dict.get(name)?;
        match (cs_obj.as_reference(), self.document) {
            (Some(at), document) => Some(read(&*document?.load_object_shared(at).ok()?)),
            (None, _) => Some(read(cs_obj)),
        }
    }

    /// A copy of the colour space that the current `/ColorSpace` resources have under `name`.
    fn resolve_color_space_object(&self, name: &str) -> Option<Object> {
        self.with_color_space(name, Object::clone)
    }

    /// Check if a color space name refers to an excluded ink.
    ///
    /// Resolves the color space from resources and checks:
    /// - `[/Separation /InkName /AlternateCS /TintTransform]` — single ink name
    /// - `[/DeviceN [/Ink1 /Ink2 ...] /AlternateCS /TintTransform]` — multiple ink names
    ///
    /// Returns true if any ink name in the color space matches `excluded_inks`.
    ///
    /// **Note:** For DeviceN, this is all-or-nothing — if any ink matches, the
    /// entire color space is treated as excluded. Tint values are not evaluated.
    fn is_excluded_ink_color_space(&self, name: &str) -> bool {
        if self.excluded_inks.is_empty() {
            return false;
        }
        let is_excluded = |ink: &Object| {
            ink.as_name()
                .is_some_and(|ink| self.excluded_inks.contains(ink))
        };
        self.with_color_space(name, |space| {
            let Some([family, inks, ..]) = space.as_array().map(Vec::as_slice) else {
                return false;
            };
            // §7.3.10: the name or names may be an object of their own, which several
            // spaces share. This is asked at every `Q`, so they are not copied.
            let of_reference = match (inks.as_reference(), self.document) {
                (Some(at), Some(document)) => document.load_object_shared(at).ok(),
                _ => None,
            };
            let inks = of_reference.as_deref().unwrap_or(inks);
            match family.as_name() {
                Some("Separation") => is_excluded(inks),
                // No more of them than a space may have (Annex C).
                Some("DeviceN") => inks.as_array().is_some_and(|inks| {
                    inks.iter()
                        .take(crate::limits::MAX_COLOUR_COMPONENTS)
                        .any(is_excluded)
                }),
                _ => false,
            }
        })
        .unwrap_or(false)
    }

    /// Get current ActualText from marked content stack (PDF Spec Section 14.9.4).
    ///
    /// The outermost marked-content context carrying one: its replacement
    /// stands for the sequences nested in it too. If no ActualText is
    /// defined, returns None.
    ///
    /// ActualText provides the exact text representation for content that's
    /// represented non-standardly, such as ligatures (fi, fl, ffi, ffl) or
    /// decorated glyphs.
    #[cfg(test)]
    fn get_current_actual_text(&self) -> Option<Arc<str>> {
        self.peek_current_actual_text().0
    }

    /// Return the outermost active `/ActualText`, alongside a flag
    /// indicating whether it has ALREADY been emitted in the current
    /// MC scope.
    ///
    /// Per ISO 32000-1:2008 §14.9.4 the `/ActualText` of a marked-
    /// content sequence replaces the ENTIRE sequence — even if the
    /// sequence contains multiple `Tj` / `TJ` operators the replacement
    /// is emitted ONCE.
    ///
    /// Returns `(text, already_emitted)`:
    /// - `(Some(text), false)` on the FIRST show-text inside a scope
    ///   that carries `/ActualText` — the caller should emit `text`
    ///   AND mark the scope's `actual_text_emitted` via
    ///   [`Self::mark_actual_text_emitted`].
    /// - `(Some(text), true)` on subsequent show-text operators inside
    ///   the same scope — the caller must suppress emission entirely
    ///   (no raw glyphs, no replacement). The text matrix advance
    ///   still runs so positioning stays consistent.
    /// - `(None, _)` when no `/ActualText` is active.
    fn peek_current_actual_text(&self) -> (Option<Arc<str>>, bool) {
        if let Some(top) = self.mark_inherit_top() {
            return top
                .and_then(|m| m.actual_text_owner)
                .and_then(|i| self.marked_content_stack.get(i))
                .and_then(|ctx| Some((ctx.actual_text.clone()?, ctx.actual_text_emitted)))
                .map_or((None, false), |(text, emitted)| (Some(text), emitted));
        }
        for ctx in &self.marked_content_stack {
            if let Some(ref text) = ctx.actual_text {
                return (Some(Arc::clone(text)), ctx.actual_text_emitted);
            }
        }
        (None, false)
    }

    /// Mark the outermost scope's `/ActualText` as emitted. See
    /// [`Self::peek_current_actual_text`].
    fn mark_actual_text_emitted(&mut self) {
        if let Some(texts) = &mut self.replaced_text {
            texts.push(ReplacedText::default());
        }
        self.set_actual_text_emitted(true);
    }

    /// Set whether the outermost scope's `/ActualText` has been emitted: the
    /// scope [`Self::peek_current_actual_text`] reads.
    fn set_actual_text_emitted(&mut self, emitted: bool) {
        if let Some(owner) = self
            .mark_inherit_top()
            .map(|top| top.and_then(|m| m.actual_text_owner))
        {
            if let Some(ctx) = owner.and_then(|i| self.marked_content_stack.get_mut(i)) {
                ctx.actual_text_emitted = emitted;
            }
            return;
        }
        for ctx in &mut self.marked_content_stack {
            if ctx.actual_text.is_some() {
                ctx.actual_text_emitted = emitted;
                return;
            }
        }
    }

    /// Calculate the average glyph width for a font.
    ///
    /// Computes the mean width of printable ASCII characters (codes 32-126)
    /// in the given font, expressed in thousandths of em.
    ///
    /// # Fallback
    ///
    /// If the font doesn't have a widths array, uses the font's default width.
    ///
    /// # Performance
    ///
    /// This is relatively efficient, typically iterating over 95 ASCII characters.
    /// In practice, most fonts have widths arrays, so this completes quickly.
    #[allow(dead_code)]
    fn calculate_average_glyph_width(&self, font: &FontInfo) -> f32 {
        const PRINTABLE_ASCII_START: u32 = 32; // Space
        const PRINTABLE_ASCII_END: u32 = 126; // Tilde

        // If no widths array, use default width
        let Some(ref widths) = font.widths else {
            return font.default_width;
        };

        // We need FirstChar and LastChar to map character codes to width indices
        let Some(first_char) = font.first_char else {
            return font.default_width;
        };
        let Some(last_char) = font.last_char else {
            return font.default_width;
        };

        // Collect widths for all printable ASCII characters
        let mut total_width = 0.0;
        let mut count = 0;

        for char_code in PRINTABLE_ASCII_START..=PRINTABLE_ASCII_END {
            if char_code >= first_char && char_code <= last_char {
                // This character is in the widths array
                let index = (char_code - first_char) as usize;
                if index < widths.len() {
                    total_width += widths[index];
                    count += 1;
                }
            }
        }

        // Return average if we found any widths
        if count > 0 {
            total_width / count as f32
        } else {
            // Fallback if no widths in range
            font.default_width
        }
    }

    /// Select font resource `font` at `size`, as `Tf` does (§9.3.1).
    fn select_font(&mut self, font: String, size: f32) -> Result<()> {
        // Skip the flush and the reports when the same font is selected again
        // at the same size: many PDFs repeat a Tf (after q/Q, per line). The
        // same name is the same font only in the same resources: a form's
        // fonts may give the name the page last selected to another font, and
        // the name selects that one there (ISO 32000-1:2008 §9.3.1, §7.8.3).
        let named = self.font_named(&font)?;
        let same_font = {
            let state = self.state_stack.current();
            state.font_size == size
                && state.font_name.as_deref() == Some(font.as_str())
                && match (&named, &self.cached_current_font) {
                    (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                    (None, None) => true,
                    _ => false,
                }
        };
        if !same_font {
            // Flush Tj buffer before changing font — the buffer decodes bytes
            // using the font set at creation time, so a font change requires a
            // new buffer to avoid decoding with the wrong ToUnicode CMap.
            self.flush_tj_span_buffer()?;

            // Cache font reference for advance_position_for_string
            self.cached_current_font = named;
            match self.cached_current_font.as_deref() {
                None => self.report_unresolved_font(&font),
                Some(info) if info.codes_have_no_unicode() => {
                    let base = info.base_font.clone();
                    self.report_font_without_unicode(&font, &base);
                },
                Some(_) => {},
            }
            // Cache wmode on the graphics state so the advance hot
            // path branches on a single primitive read instead of
            // dereferencing the FontInfo every glyph.
            let new_wmode = self
                .cached_current_font
                .as_deref()
                .map(|f| f.wmode)
                .unwrap_or(0);

            let state = self.state_stack.current_mut();
            state.font_name = Some(crate::limits::name_in_state(font));
            state.font_size = size;
            state.text_wmode = new_wmode;
        }
        Ok(())
    }

    /// The name under which the font dictionary `font_ref` is held: the
    /// resource name the current resources give it, or else its /BaseFont,
    /// parsed once on first use. `None` when it cannot be loaded.
    fn font_name_for_ref(&mut self, font_ref: ObjectRef) -> Option<String> {
        let doc = self.document?;
        let named = match self.ext_gstate_font_names.get(&font_ref) {
            Some(named) => named.clone(),
            None => {
                crate::work::add(crate::work::Work::FontResourceScans, 1);
                let fonts = self
                    .resources
                    .as_deref()
                    .and_then(|r| r.as_dict()?.get("Font").cloned())
                    .and_then(|f| doc.resolve_object(&f).ok());
                let named = fonts.as_ref().and_then(|f| {
                    f.as_dict()?
                        .iter()
                        .find(|(_, v)| v.as_reference() == Some(font_ref))
                        .map(|(k, _)| k.clone())
                });
                self.ext_gstate_font_names.insert(font_ref, named.clone());
                named
            },
        };
        if let Some(name) = named {
            if self.font_named(&name).ok().flatten().is_some() {
                return Some(name);
            }
        }
        let mut load_failure: Option<String> = None;
        let ignores_to_unicode = self.ignores_to_unicode;
        let info = self
            .ext_gstate_fonts
            .entry(font_ref)
            .or_insert_with(|| {
                match doc
                    .load_object(font_ref)
                    .and_then(|f| FontInfo::from_dict(&f, doc))
                {
                    Ok(mut info) => {
                        if ignores_to_unicode {
                            info.forget_to_unicode();
                        }
                        Some(Arc::new(info))
                    },
                    Err(e) => {
                        log::warn!("ExtGState /Font {font_ref}: {e}");
                        load_failure = Some(e.to_string());
                        None
                    },
                }
            })
            .clone();
        if let Some(reason) = load_failure {
            let resource = format!("ExtGState font {font_ref}");
            doc.note_resource_failure(
                self,
                crate::extractors::warnings::WarningCategory::FontLoadFailed,
                &resource,
                &reason,
                format!(
                    "the font {font_ref} an ExtGState selects could not be loaded ({reason}); \
                     text drawn with it has no widths or encoding of its own"
                ),
                "7.8.3",
            );
        }
        let info = info?;
        let mut name = info.base_font.clone();
        // A resource font already holds the name, built or only named: the
        // graphics state's font takes a name of its own.
        if self
            .fonts
            .get(&name)
            .is_some_and(|f| !Arc::ptr_eq(f, &info))
            || self.pending_fonts.contains_key(&name)
        {
            name = format!("{name}#{}", font_ref.id);
        }
        self.set_font(name.clone(), info);
        Some(name)
    }

    /// Add a font to the extractor.
    ///
    /// Fonts must be added before processing content streams that reference them.
    ///
    /// # Arguments
    ///
    /// * `name` - The font resource name (e.g., "F1", "TT1")
    /// * `font` - The font information
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use pdf_oxide::extractors::TextExtractor;
    /// # use pdf_oxide::fonts::FontInfo;
    /// # fn example(font: FontInfo) {
    /// let mut extractor = TextExtractor::new();
    /// extractor.add_font("F1".to_string(), font);
    /// # }
    /// ```
    pub fn add_font(&mut self, name: String, mut font: FontInfo) {
        if self.ignores_to_unicode {
            font.forget_to_unicode();
        }
        self.set_font(name, Arc::new(font));
    }

    /// Add a pre-shared font (Arc-wrapped) to the extractor. Avoids deep cloning.
    pub(crate) fn add_font_shared(&mut self, name: String, font: Arc<FontInfo>) {
        self.set_font(name, font);
    }

    /// `font`, which has a `/ToUnicode`, as it would be with none.
    fn font_without_to_unicode(&mut self, font: &Arc<FontInfo>) -> Arc<FontInfo> {
        let key = Arc::as_ptr(font) as usize;
        if let Some(kept) = self.fonts_without_to_unicode.get(&key) {
            return Arc::clone(&kept.made);
        }
        let Some(doc) = self.document else {
            let mut made = FontInfo::clone(font);
            made.forget_to_unicode();
            return Arc::new(made);
        };
        let entry = doc.font_without_to_unicode(font);
        let made = Arc::clone(&entry.made);
        self.fonts_without_to_unicode.insert(key, entry);
        made
    }

    /// Every change to the font table goes through here or
    /// [`note_font_change`](Self::note_font_change), so that a form's changes
    /// are undone when it ends.
    fn set_font(&mut self, name: String, font: Arc<FontInfo>) {
        let font = if self.ignores_to_unicode && font.to_unicode.is_some() {
            self.font_without_to_unicode(&font)
        } else {
            font
        };
        self.note_font_change(&name);
        if self.pending_fonts.remove(&name).is_some() {
            self.pending_version += 1;
        }
        self.fonts.insert(name, font);
    }

    /// Name `font_ref` under `name`, to be built when content first selects
    /// it. The font that is current now is built at once: text drawn with it
    /// by name, without a `Tf` of its own (a form inheriting the page's text
    /// state), reads it under its new resources.
    pub(crate) fn add_pending_font(&mut self, name: &str, font_ref: ObjectRef) -> Result<()> {
        if self.pending_fonts.get(name) == Some(&font_ref) && !self.fonts.contains_key(name) {
            return Ok(());
        }
        self.note_font_change(name);
        self.fonts.remove(name);
        self.pending_fonts.insert(name.to_string(), font_ref);
        self.pending_version += 1;
        let current = self.state_stack.current().font_name.as_deref() == Some(name);
        if current {
            self.font_named(name)?;
        }
        Ok(())
    }

    /// The font `name` selects: a built one, or one named and not yet built,
    /// which is built now (through the document's font caches) and kept.
    /// `None` for a name the resources do not hold or a font that cannot be
    /// built, which the build reports.
    fn font_named(&mut self, name: &str) -> Result<Option<Arc<FontInfo>>> {
        if let Some(font) = self.fonts.get(name) {
            return Ok(Some(Arc::clone(font)));
        }
        let Some(font) = self.build_named(name)? else {
            return Ok(None);
        };
        // A composite font built now that may take a cmap does so from the
        // fonts beside it, as the fonts built with the set did (the pass
        // builds the named ones it wants). A font that can only give one is
        // left alone: every font that wants it built it in its own pass, and
        // the set's pass at each load reads the fonts built since.
        if self.may_take_a_cmap(&font) {
            self.share_truetype_cmaps();
            return Ok(self.fonts.get(name).cloned());
        }
        Ok(Some(font))
    }

    /// Whether `font` is one `share_truetype_cmaps` may give a cmap to,
    /// decided without parsing its own: an Identity composite font with no
    /// TrueType program, or with one while another font carries its name,
    /// or its family's name when its /ToUnicode may confirm that font.
    fn may_take_a_cmap(&mut self, font: &FontInfo) -> bool {
        let identity = matches!(&font.encoding, crate::fonts::Encoding::Identity)
            || matches!(&font.encoding, crate::fonts::Encoding::Standard(ref n) if n.contains("Identity"));
        if font.subtype != "Type0" || !identity {
            return false;
        }
        let own_truetype = font.is_truetype_font
            && font
                .embedded_font_data
                .as_deref()
                .is_some_and(|d| !d.is_empty());
        if !own_truetype {
            return true;
        }
        let built_namesakes = self
            .fonts
            .values()
            .filter(|f| f.base_font == font.base_font)
            .count();
        if built_namesakes > 1
            || self
                .named_base_names()
                .iter()
                .any(|(_, b)| *b == font.base_font)
        {
            return true;
        }
        // Or, with a /ToUnicode that may confirm one, a font of its family.
        if font.to_unicode.is_none() {
            return false;
        }
        let family = strip_subset_tag(&font.base_font);
        let built_family = self
            .fonts
            .values()
            .filter(|f| strip_subset_tag(&f.base_font) == family)
            .count();
        built_family > 1
            || self
                .named_base_names()
                .iter()
                .any(|(_, b)| strip_subset_tag(b) == family)
    }

    /// The fonts named and not yet built, each with the `/BaseFont` its
    /// dictionary gives, sorted by name; each dictionary is read once.
    fn named_base_names(&mut self) -> Arc<Vec<(String, String)>> {
        if let Some((version, listing)) = &self.named_listing {
            if *version == self.pending_version {
                return Arc::clone(listing);
            }
        }
        let Some(doc) = self.document else {
            return Arc::default();
        };
        let mut entries: Vec<(String, ObjectRef)> = self
            .pending_fonts
            .iter()
            .map(|(k, r)| (k.clone(), *r))
            .collect();
        entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let listing = entries
            .into_iter()
            .filter_map(|(key, font_ref)| {
                let base = self
                    .pending_base_names
                    .entry(font_ref)
                    .or_insert_with(|| doc.font_base_name(font_ref))
                    .clone()?;
                Some((key, base))
            })
            .collect::<Vec<_>>();
        let listing = Arc::new(listing);
        self.named_listing = Some((self.pending_version, Arc::clone(&listing)));
        listing
    }

    /// Build the font `name` names and keep it under that name; `None` when
    /// it is not a named font or cannot be built.
    fn build_named(&mut self, name: &str) -> Result<Option<Arc<FontInfo>>> {
        let (Some(&font_ref), Some(doc)) = (self.pending_fonts.get(name), self.document) else {
            return Ok(None);
        };
        let Some(font) = doc.build_named_font(self, name, font_ref) else {
            // Reported by the build. The name is dropped through the undo log,
            // so a form that dropped it gives it back when it ends.
            self.note_font_change(name);
            self.pending_fonts.remove(name);
            self.pending_version += 1;
            return Ok(None);
        };
        // Noted before the named entry goes: a font of the page's built while
        // a form runs is put back as the page's when the form ends.
        self.set_font(name.to_string(), font);
        Ok(self.fonts.get(name).cloned())
    }

    /// Build every font the extractor names and has not built, for a caller
    /// that reads the whole font set. Each build that fails is reported.
    pub(crate) fn build_named_fonts(&mut self, doc: &crate::document::PdfDocument) {
        let mut named: Vec<(String, ObjectRef)> = self
            .pending_fonts
            .iter()
            .map(|(k, r)| (k.clone(), *r))
            .collect();
        named.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        for (name, font_ref) in named {
            match doc.build_named_font(self, &name, font_ref) {
                Some(font) => self.set_font(name, font),
                None => {
                    self.note_font_change(&name);
                    self.pending_fonts.remove(&name);
                    self.pending_version += 1;
                },
            }
        }
        self.share_truetype_cmaps();
    }

    /// The fonts under `names`, those the extractor holds and the ones it names to
    /// build, for a font set the document caches.
    pub(crate) fn font_slots(
        &self,
        names: Vec<String>,
    ) -> Vec<(String, crate::document::FontSlot)> {
        use crate::document::FontSlot;
        names
            .into_iter()
            .filter_map(|name| {
                let built = self.fonts.get(&name).cloned().map(FontSlot::Built);
                let slot = built
                    .or_else(|| self.pending_fonts.get(&name).copied().map(FontSlot::Named))?;
                Some((name, slot))
            })
            .collect()
    }

    /// Put a cached font set back: built fonts where they are not already
    /// in place, named ones to be built on selection.
    pub(crate) fn add_font_slots(
        &mut self,
        slots: &[(String, crate::document::FontSlot)],
    ) -> Result<()> {
        for (name, slot) in slots {
            match slot {
                crate::document::FontSlot::Built(font) => self.add_font_unless_in_place(name, font),
                crate::document::FontSlot::Named(font_ref) => {
                    self.add_pending_font(name, *font_ref)?
                },
            }
        }
        Ok(())
    }

    /// Remember the font `name` names now, the first time an open form
    /// changes it.
    fn note_font_change(&mut self, name: &str) {
        if let Some(log) = self.font_undo.last_mut() {
            if !log.iter().any(|(k, _, _)| k == name) {
                log.push((
                    name.to_string(),
                    self.fonts.get(name).cloned(),
                    self.pending_fonts.get(name).copied(),
                ));
            }
        }
    }

    /// Open an undo log for a form with fonts of its own.
    fn begin_form_fonts(&mut self) {
        self.font_undo.push(Vec::new());
    }

    /// Put back the fonts the innermost open form changed.
    fn end_form_fonts(&mut self) {
        let Some(log) = self.font_undo.pop() else {
            return;
        };
        for (name, before, named) in log.into_iter().rev() {
            match before {
                Some(font) => {
                    self.fonts.insert(name.clone(), font);
                },
                None => {
                    self.fonts.remove(&name);
                },
            }
            match named {
                Some(font_ref) => {
                    self.pending_fonts.insert(name, font_ref);
                },
                None => {
                    self.pending_fonts.remove(&name);
                },
            }
            self.pending_version += 1;
        }
    }

    /// Put `font` under `name`, unless `name` already selects that very font:
    /// a cached font set put back on every draw of a form then leaves the
    /// fonts already in place alone, with no copy of their names, and the
    /// table ends as it would after putting them back.
    pub(crate) fn add_font_unless_in_place(&mut self, name: &str, font: &Arc<FontInfo>) {
        if self.fonts.get(name).is_some_and(|f| Arc::ptr_eq(f, font)) {
            return;
        }
        self.set_font(name.to_string(), Arc::clone(font));
    }

    /// Return the current font set for caching purposes.
    pub fn get_font_set(&self) -> Vec<(String, Arc<FontInfo>)> {
        self.fonts
            .iter()
            .map(|(k, v)| (k.clone(), Arc::clone(v)))
            .collect()
    }

    /// Share TrueType cmap tables between fonts with matching base font names.
    /// When a CIDFontType2 Identity-H font has no truetype_cmap, borrow from
    /// another font on the same page: a whole font with no program from any
    /// font of its family name (ignoring a subset prefix).
    ///
    /// A font that embeds its own program, or that is a subset, takes a cmap
    /// only from a font of the very same name, subset tag included: a subset
    /// is a font of its own with its own glyph numbering (ISO 32000-1:2008
    /// §9.6.4), so glyph 3 of one subset is an unrelated glyph of another,
    /// and its codes are read through its own resources (§9.10.2). The tag
    /// names the subset, so two fonts of one tagged name — a producer may
    /// embed one subset both as a simple and as a composite font — number
    /// their glyphs alike.
    ///
    /// Of another tag, a subset takes a family font's cmap only as a last
    /// resort, and only on evidence: its program has no cmap and names none
    /// of its glyphs, so the codes its /ToUnicode leaves out would have no
    /// value; it kept the numbering of the face it was cut from (as many
    /// glyphs as the donor, most slots empty); its /ToUnicode confirms the
    /// donor's numbering
    /// (`FontInfo::tounicode_confirms_glyph_numbering`); and every font of
    /// the family that has a cmap agrees with the others on the glyphs they
    /// share. The borrowed cmap is read only for codes the /ToUnicode leaves
    /// out, so it never overrides a mapping the font gives.
    pub fn share_truetype_cmaps(&mut self) {
        let strip_subset = strip_subset_tag;

        // How many fonts carry each full name, subset tag included: a font
        // with a TrueType program of its own can only take the cmap of a font
        // of its very name, so with no other such font there is no donor, and
        // its own cmap is not read to find out whether it lacks one.
        let composite_identity = |font: &FontInfo| {
            font.subtype == "Type0"
                && (matches!(&font.encoding, crate::fonts::Encoding::Identity)
                    || matches!(&font.encoding, crate::fonts::Encoding::Standard(ref n) if n.contains("Identity")))
        };
        if !self.fonts.values().any(|f| composite_identity(f)) {
            return;
        }
        // The fonts named and not yet built, by the name their dictionary
        // gives: candidates too, built below only if a recipient wants one.
        let named = self.named_base_names();
        let mut names: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        #[expect(
            clippy::iter_over_hash_type,
            reason = "a count per name does not depend on visit order"
        )]
        for font in self.fonts.values() {
            *names.entry(font.base_font.as_str()).or_default() += 1;
        }
        for (_, base) in named.iter() {
            *names.entry(base.as_str()).or_default() += 1;
        }
        // How many fonts carry each family name, subset tag stripped.
        let mut families: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        #[expect(
            clippy::iter_over_hash_type,
            reason = "a count per name does not depend on visit order"
        )]
        for font in self.fonts.values() {
            *families.entry(strip_subset(&font.base_font)).or_default() += 1;
        }
        for (_, base) in named.iter() {
            *families.entry(strip_subset(base)).or_default() += 1;
        }

        // The fonts that may take a cmap: CIDFontType2 Identity-H fonts
        // without one of their own. Only their own cmaps are read here, and
        // the donors' only when one of them needs it: reading a cmap parses
        // the font program, which a page's text may never ask for.
        // Each with whether it numbers its own glyphs, and whether a family
        // font's cmap its /ToUnicode confirms may serve it.
        let mut recipients: Vec<(String, bool, bool)> = Vec::new();
        #[expect(
            clippy::iter_over_hash_type,
            reason = "the recipients are each served by their own name below"
        )]
        for (key, font) in &self.fonts {
            if font.subtype != "Type0" {
                continue;
            }
            if !composite_identity(font) {
                continue;
            }
            let own_truetype = font.is_truetype_font
                && font
                    .embedded_font_data
                    .as_deref()
                    .is_some_and(|d| !d.is_empty());
            // A font with its own program, or a subset, numbers its own
            // glyphs: only a font of its very name, tag included, describes
            // them. A whole font with no program takes the family's.
            let own_numbering = font.embedded_font_data.is_some()
                || strip_subset(&font.base_font) != font.base_font;
            // Or a family font its /ToUnicode confirms, when there is one.
            let confirmable = own_numbering
                && font.to_unicode.is_some()
                && families
                    .get(strip_subset(&font.base_font))
                    .copied()
                    .unwrap_or(0)
                    >= 2;
            if own_truetype
                && names.get(font.base_font.as_str()).copied().unwrap_or(0) < 2
                && !confirmable
            {
                continue;
            }
            if font.truetype_cmap().is_some() {
                continue;
            }
            recipients.push((key.clone(), own_numbering, confirmable));
        }
        if recipients.is_empty() {
            return;
        }
        let mut wanted_same: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut wanted_family: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut wanted_confirmed: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        for (key, own_numbering, confirmable) in &recipients {
            let name = &self.fonts[key].base_font;
            if *own_numbering {
                wanted_same.insert(name.clone());
            } else {
                wanted_family.insert(strip_subset(name).to_string());
            }
            if *confirmable {
                wanted_confirmed.insert(strip_subset(name).to_string());
            }
        }
        // A named font a recipient may borrow from is built now, so the donor
        // is chosen from the same fonts as when every font was built at once.
        for (key, base) in named.iter() {
            if wanted_same.contains(base)
                || wanted_family.contains(strip_subset(base))
                || wanted_confirmed.contains(strip_subset(base))
            {
                // A font that cannot be built is reported by the build, and
                // is no donor.
                let _ = self.build_named(key);
            }
        }

        // Collect the BEST available TrueType cmap for each stripped base font name
        // a recipient asks for. When multiple subset variants of the same font exist
        // (e.g., ABCDEF+Arial, GHIJKL+Arial), pick the cmap with the most glyph
        // mappings — it has the best Unicode coverage. On equal coverage, prefer the
        // lexicographically smallest base_font name as a deterministic tie-breaker
        // (HashMap iteration order is randomized per-process). The donor font is
        // kept with its cmap, so what a recipient becomes is known by both.
        let mut best_cmaps: std::collections::HashMap<String, (usize, String, Arc<FontInfo>)> =
            std::collections::HashMap::new();
        // The donor of each full name, subset tag included.
        let mut same_name_cmaps: std::collections::HashMap<String, (usize, Arc<FontInfo>)> =
            std::collections::HashMap::new();
        // Every font with a cmap of each family a confirmable recipient
        // belongs to; the choice among them is by a total order.
        let mut family_donors: std::collections::HashMap<String, Vec<Arc<FontInfo>>> =
            std::collections::HashMap::new();
        #[expect(
            clippy::iter_over_hash_type,
            reason = "the donor is chosen by a total order (cmap size, then name), not by visit order"
        )]
        for font in self.fonts.values() {
            let stripped = strip_subset(&font.base_font);
            let same = wanted_same.contains(&font.base_font);
            let family = wanted_family.contains(stripped);
            let confirmed = wanted_confirmed.contains(stripped);
            if !same && !family && !confirmed {
                continue;
            }
            let Some(cmap) = font.truetype_cmap() else {
                continue;
            };
            if confirmed {
                family_donors
                    .entry(stripped.to_string())
                    .or_default()
                    .push(Arc::clone(font));
            }
            if !same && !family {
                continue;
            }
            let len = cmap.len();
            if same
                && same_name_cmaps
                    .get(&font.base_font)
                    .is_none_or(|(existing, _)| len > *existing)
            {
                same_name_cmaps.insert(font.base_font.clone(), (len, Arc::clone(font)));
            }
            let dominated = family
                && best_cmaps
                    .get(stripped)
                    .is_none_or(|(existing, existing_name, _)| match len.cmp(existing) {
                        std::cmp::Ordering::Greater => true,
                        std::cmp::Ordering::Equal => font.base_font < *existing_name,
                        std::cmp::Ordering::Less => false,
                    });
            if dominated {
                best_cmaps
                    .insert(stripped.to_string(), (len, font.base_font.clone(), Arc::clone(font)));
            }
        }

        // The font each family's subsets agree on, found once per family.
        let mut agreed: std::collections::HashMap<String, Option<Arc<FontInfo>>> =
            std::collections::HashMap::new();

        for (key, own_numbering, confirmable) in recipients {
            let Some(recipient) = self.fonts.get(&key) else {
                continue;
            };
            let donor = if own_numbering {
                same_name_cmaps
                    .get(&recipient.base_font)
                    .map(|(_, d)| Arc::clone(d))
                    .or_else(|| {
                        if !confirmable {
                            return None;
                        }
                        let family = strip_subset(&recipient.base_font);
                        let donors = family_donors.get(family)?;
                        agreed
                            .entry(family.to_string())
                            .or_insert_with(|| {
                                agreed_family_donor(family, donors, &mut self.warned_cap_families)
                            })
                            .clone()
                            .filter(|donor| family_donor_confirmed(recipient, donor))
                    })
            } else {
                best_cmaps
                    .get(strip_subset(&recipient.base_font))
                    .map(|(_, _, d)| Arc::clone(d))
            };
            self.note_font_change(&key);
            let Some(donor) = donor else {
                continue;
            };
            let document = self.document;
            let Some(font_arc) = self.fonts.get_mut(&key) else {
                continue;
            };
            let donor = &donor;
            let Some(donor_cmap) = donor.truetype_cmap() else {
                continue;
            };
            log::info!(
                "Sharing TrueType cmap ({} entries) to '{}' (Identity-H)",
                donor_cmap.len(),
                font_arc.base_font
            );
            // The recipient with the donor's cmap is made once for the
            // document and shared by every page that loads the two fonts.
            match document {
                Some(doc) => *font_arc = doc.font_with_borrowed_cmap(font_arc, donor),
                None => {
                    // Copy-on-write: the font set's other holders keep theirs.
                    Arc::make_mut(font_arc).set_truetype_cmap(Some(donor_cmap.clone()));
                },
            }
        }
    }

    /// Extract text from a content stream.
    ///
    /// Parses the content stream and executes operators to extract positioned
    /// characters with Unicode mappings and font information.
    ///
    /// # Arguments
    ///
    /// * `content_stream` - The raw content stream data (should be decoded first)
    ///
    /// # Returns
    ///
    /// A vector of TextChar structures containing positioned characters.
    ///
    /// # Errors
    ///
    /// Returns an error if the content stream cannot be parsed.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use pdf_oxide::extractors::TextExtractor;
    /// # fn example(content_data: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    /// let mut extractor = TextExtractor::new();
    /// let chars = extractor.extract(content_data)?;
    /// println!("Extracted {} characters", chars.len());
    /// # Ok(())
    /// # }
    /// ```
    /// Extract text as complete spans (PDF spec compliant).
    ///
    /// This is the recommended method for text extraction. It extracts complete
    /// text strings as the PDF provides them via Tj/TJ operators, following the
    /// PDF specification ISO 32000-1:2008.
    ///
    /// # Benefits
    /// - Avoids overlapping character issues
    /// - Preserves PDF's text positioning intent
    /// - More robust for complex layouts
    /// - Matches industry best practices
    ///
    /// # Arguments
    ///
    /// * `content_stream` - The PDF content stream data
    ///
    /// # Returns
    ///
    /// Vector of TextSpan objects in reading order
    pub fn extract_text_spans(&mut self, content_stream: &[u8]) -> Result<Vec<TextSpan>> {
        // Enable span extraction mode
        self.extract_spans = true;
        self.spans.clear();
        self.spacing_records.clear();
        self.span_sequence_counter = 0; // Reset sequence counter for this page
        self.span_fonts.clear();
        self.glued_span_fonts.clear();
        self.clips_unfollowed = 0;
        self.bbox_judged.clear();
        self.bbox_reported.clear();

        extract_log_debug!("Parsing content stream for text extraction");
        // The codes this extraction reads by guess, whatever another
        // document sharing a cached font read before.
        let guesses = crate::fonts::font_dict::CidGuessScope::begin();
        self.run_content_stream(content_stream)?;

        // Flush any remaining Tj buffer at end of content stream
        self.flush_tj_span_buffer()?;
        self.drop_clipped_text_unless_kept();
        self.report_clips_unfollowed();
        self.report_cid_unicode_guesses(guesses.finish());
        self.report_cut_tounicode_cmaps();

        // Detect RTL glyph DRAW DIRECTION on the raw stream order, BEFORE the
        // reading-order sort destroys it (ISO 32000-1 §14.8.2.3.3 method 1).
        self.detect_rtl_draw_direction();

        // Sort spans by reading order (top-to-bottom, left-to-right)
        if log::log_enabled!(log::Level::Debug) {
            let space_spans = self
                .spans
                .iter()
                .filter(|s| s.text.chars().all(|c| c.is_whitespace()))
                .count();
            let offset_semantic = self.spans.iter().filter(|s| s.offset_semantic).count();
            log::debug!(
                "Before sort_spans_by_reading_order(): {} spans total, {} space-only, {} offset_semantic=true",
                self.spans.len(),
                space_spans,
                offset_semantic
            );
        }

        // Snap super/subscript glyph spans onto the baseline of an
        // adjacent base span BEFORE row-aware sorting. PDFs raise
        // or lower the text matrix via the `Ts` (text-rise) operator
        // for super/subscripts (§9.3.7); the rendered glyphs end up
        // at a Y offset of typically 0.3–0.5 × font_size from the
        // baseline. Without the snap, sorting groups all raised
        // glyphs into a separate Y-band above the body, producing
        // output like `"1,2 ★ 3,4 5 / Chibueze, …"` instead of
        // `"Chibueze,1,2★ Caleb,3,4† …"`.

        // A C0 control must not reach output as text. Done here,
        // beside the sub-resolution filter and for the same reason: one
        // decision, before the surfaces diverge.
        self.drop_control_characters();

        // Runs drawn below any resolution a reader could see are not text
        //. Done here — before the sort, the dedup and the merge — so
        // every surface agrees, and so a 1,200-character blob cannot be merged
        // into a real neighbour and become impossible to separate later.
        self.drop_subresolution_spans();

        self.note_trailing_spacing();
        if self.keep_stream_order {
            let trailing = std::mem::take(&mut self.trailing_spacing);
            for span in &mut self.spans {
                Self::spacing_after(&trailing, span).trim_finished(span);
            }
            self.spans.sort_by_key(|s| s.sequence);
            self.resolve_span_fonts();
            return Ok(std::mem::take(&mut self.spans));
        }

        // An accent drawn as a glyph of its own goes on the letter under it
        // while the spans are still in content-stream order — before the
        // sort, the snap and the merge, and before any row is built — so it
        // never stands as a run of its own that a line's row can be seeded
        // from (`Let ˆ denoteD`).
        let mut accented_ends =
            super::separate_accents::attach_separately_drawn_accents(&mut self.spans);

        // Turned text drawn a glyph at a time becomes the runs it spells,
        // while the spans are still in content-stream order.
        super::glyph_chains::join_rotated_glyph_chains(&mut self.spans);

        // A run spread over the glyphs of others is cut there, once every run
        // of the page exists: the runs drawn in its gaps come after it.
        self.cut_spread_runs_at_other_glyphs(&mut accented_ends);

        self.snap_superscript_baselines(&accented_ends);

        self.sort_spans_by_reading_order();

        // Deduplicate overlapping spans
        self.deduplicate_overlapping_spans();

        // Merge adjacent spans on the same line to reconstruct complete words
        self.merge_adjacent_spans();
        // The same text drawn twice at one place, once in other pieces: a
        // copy set a word at a time over a line set whole (a placed galley
        // over its own text) is caught glyph by glyph.
        self.drop_runs_drawn_over_glyph_for_glyph();
        // After the merge, which joins each bound's runs on its own baseline,
        // and after the overlap dedupe, which would take the two bounds' `.`
        // at one place for one glyph drawn twice.
        self.snap_stacked_bounds();

        self.resolve_span_fonts();

        Ok(std::mem::take(&mut self.spans))
    }

    /// Name each span's font by its `/BaseFont` and attach the mapping
    /// provenance of its font.
    /// Record that the span of `sequence` was drawn with `font`.
    fn note_span_font(&mut self, sequence: usize, font: Arc<FontInfo>) {
        if self.span_fonts.len() <= sequence {
            self.span_fonts.resize(sequence + 1, None);
        }
        self.span_fonts[sequence] = Some(font);
    }

    /// Record that the merged span of `sequence`, drawn under the alias
    /// `own`, takes the font `font` of a run glued into it under `alias`.
    /// The pieces a run is cut into share its sequence and its alias, so the
    /// font is recorded by sequence and alias, and only where the alias tells
    /// the merged piece from the others: `false`, and nothing is taken, when
    /// `alias` is the piece's own but names another font (a form's font and
    /// the page's of one name), or when another piece of the run already
    /// took a different font under `alias`.
    fn note_glued_span_font(
        &mut self,
        sequence: usize,
        own: &str,
        alias: &str,
        font: Option<Arc<FontInfo>>,
    ) -> bool {
        let same = |a: Option<&Arc<FontInfo>>, b: Option<&Arc<FontInfo>>| match (a, b) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        if alias == own {
            return same(self.span_font(sequence), font.as_ref());
        }
        let glued = self.glued_span_fonts.entry(sequence).or_default();
        match glued.iter().find(|(taken, _)| taken == alias) {
            Some((_, taken)) => same(taken.as_ref(), font.as_ref()),
            None => {
                glued.push((alias.to_string(), font));
                true
            },
        }
    }

    /// The font the span of `sequence` was drawn with, if recorded.
    fn span_font(&self, sequence: usize) -> Option<&Arc<FontInfo>> {
        self.span_fonts.get(sequence).and_then(Option::as_ref)
    }

    fn resolve_span_fonts(&mut self) {
        // Name each span for the font it was drawn with (its resource alias,
        // e.g. "F1", becomes the /BaseFont, e.g. "Helvetica", "CIDFont+F1") so
        // extract_spans / extract_words / extract_text_lines report the font
        // extract_chars does (`font.base_font`). The font is the one the
        // alias selected where the span was drawn (`span_fonts`): inside a
        // form with resources of its own that is the form's, which the page's
        // fonts, put back when the form ended, may name by the same alias.
        // A span merged with a run of another font is named for the font it
        // took (`glued_span_fonts`, by sequence and alias: the other pieces
        // of its run keep theirs). A span with no recorded font is looked up
        // by its alias here. Run
        // AFTER merging so span reconstruction still keys off the raw alias.
        // The assembled text, Markdown and HTML read these names: a change of
        // font is a word boundary there (they compare faces, `same_face`).
        //
        // The §9.10.2 mapping provenance is that same font's: the tier it
        // offered, or `Fallback` when it carries no mapping resource (the text
        // is then a fabricated glyph-index echo, not read from the file).
        // `None` when the font is unresolvable.
        // The fonts that name themselves nowhere, numbered in the order the page
        // first shows them: their runs are told apart by this, not by the
        // placeholder they are named for.
        let mut unnamed_keys: HashMap<usize, u32> = HashMap::new();
        for span in self.spans.iter_mut() {
            let glued = self.glued_span_fonts.get(&span.sequence).and_then(|glued| {
                glued
                    .iter()
                    .find(|(alias, _)| *alias == span.font_name)
                    .map(|(_, font)| font.as_ref())
            });
            let font = match glued {
                Some(glued) => glued,
                None => self.span_fonts.get(span.sequence).and_then(Option::as_ref),
            }
            .or_else(|| self.fonts.get(&span.font_name));
            span.provenance = font.map(|f| f.best_mapping_provenance());
            if let Some(f) = font.filter(|f| !f.base_font.is_empty()) {
                span.font_name.clone_from(&f.base_font);
                if f.base_font == crate::fonts::font_dict::UNNAMED_FONT {
                    let next = unnamed_keys.len() as u32 + 1;
                    span.font_key = *unnamed_keys.entry(Arc::as_ptr(f) as usize).or_insert(next);
                }
            }
        }
    }

    /// Feed a content stream's operators to `execute_operator`.
    ///
    /// The single parser dispatch for every extraction mode (chars, spans,
    /// Form XObject recursion). The modes must differ only in how
    /// `execute_operator` handles the show-text operators, never in which
    /// operators reach it: char and span mode once used different parsers
    /// (`parse_content_stream_text_only` vs `parse_and_execute_text_only`),
    /// which reconstruct the graphics state around a text region by different
    /// routes, so they could agree on every text operator and still hand the
    /// extractor a different CTM. On a government report's chart page that
    /// cost a 90°-rotated chart axis: char mode returned every glyph at
    /// rotation 0 and fewer of them, where span mode saw the axis at 90°.
    /// Whether this extraction carries an **emission filter** — a caller
    /// decision about what to leave out of the result.
    ///
    /// Every such filter is evaluated against interpreted state that the
    /// text-only parser's >256 KB prescan route does not deliver: it keeps
    /// only `BT..ET`/`Do` regions and discards everything between them.
    /// Ink filtering needs the colour operators (`cs`, `rg`, `g`, `k`); layer
    /// exclusion needs the `BDC`/`EMC` pairs that carry optional-content
    /// membership. Both must therefore take the full parser.
    ///
    /// This is one predicate rather than a condition per filter because the
    /// list had already been forgotten once: the gate tested inks alone, so
    /// `set_excluded_layers()` was silently ignored above the threshold — the
    /// caller asked for exclusion, got no error, and got the content. A new
    /// filter is added here, with its reason, or it inherits the same defect.
    ///
    /// This localises the class; it does not close it. ISO 32000-1:2008
    /// §8.11.3 requires that when optional content is hidden "the content
    /// shall not be drawn" while "graphics state operations … shall still be
    /// applied", so visibility is a decision about marking the page, taken
    /// after interpretation — never a licence to stop parsing. The structural
    /// answer is one sequential interpreter with suppression at emission,
    /// which retires this predicate along with the prescan branch.
    fn has_emission_filter(&self) -> bool {
        !self.excluded_inks.is_empty() || !self.excluded_layers.is_empty()
    }

    /// Run `op`, unless it is a form's and the page's text is at its limit: a
    /// form may draw itself, moved, before it shows its own text. What the
    /// form opened around its text is still closed: a hidden layer left open
    /// would hide the page's own text after it.
    fn execute_within_limit(&mut self, op: Operator) -> Result<()> {
        let is_bracket = matches!(
            op,
            Operator::BeginMarkedContent { .. }
                | Operator::BeginMarkedContentDict { .. }
                | Operator::EndMarkedContent
                | Operator::SaveState
                | Operator::RestoreState
        );
        if self.xobject_depth > 0 && !is_bracket && self.is_text_of_forms_spent() {
            return Ok(());
        }
        self.execute_operator(op)
    }

    fn run_content_stream(&mut self, content_stream: &[u8]) -> Result<()> {
        // A filtered walk takes the full parser, an unfiltered one the text
        // parser (see `parse_and_execute_text_only`).
        if self.has_emission_filter() {
            // Run as parsed, unless the stream may reach the operator bound:
            // its warning is then raised before the first operator runs, as
            // when the stream was read into a list first.
            if !crate::content::parser::may_reach_operator_bound(content_stream.len()) {
                crate::content::parser::each_operator(content_stream, |op| {
                    self.execute_within_limit(op)
                })?;
                return Ok(());
            }
            let operators = crate::content::parser::parse_content_stream(content_stream)?;
            crate::work::add(crate::work::Work::OperatorsCollected, operators.len());
            for op in operators {
                self.execute_within_limit(op)?;
            }
            Ok(())
        } else {
            parse_and_execute_text_only(content_stream, |op| self.execute_within_limit(op))
        }
    }

    /// Extract individual characters from a PDF content stream.
    ///
    /// This is a low-level method that extracts characters one by one.
    /// For most use cases, prefer using `extract_text_spans()` which groups
    /// characters into text spans according to PDF semantics.
    pub fn extract(&mut self, content_stream: &[u8]) -> Result<Vec<TextChar>> {
        self.extract_into_self(content_stream)?;
        Ok(self.chars.clone())
    }

    /// Run the character extraction and leave the result in `self.chars`.
    fn extract_into_self(&mut self, content_stream: &[u8]) -> Result<()> {
        // Enable character extraction mode
        self.extract_spans = false;
        self.chars.clear();
        self.spans.clear(); // Ensure spans are clear so they don't poison xobject_spans_cache
        self.clips_unfollowed = 0;
        self.bbox_judged.clear();
        self.bbox_reported.clear();

        // Characters report the codes they read as spans do.
        let guesses = crate::fonts::font_dict::CidGuessScope::begin();
        self.run_content_stream(content_stream)?;
        self.drop_clipped_text_unless_kept();
        self.report_clips_unfollowed();
        self.report_cid_unicode_guesses(guesses.finish());
        self.report_cut_tounicode_cmaps();

        self.finish_chars();
        Ok(())
    }

    /// What character mode does to the characters a walk drew: number them in
    /// drawing order, put them in reading order and drop overlapping copies.
    fn finish_chars(&mut self) {
        // The characters stand in the order the page draws them: record it
        // before the sort below puts them in reading order.
        for (at, c) in self.chars.iter_mut().enumerate() {
            c.sequence = at;
        }

        // Sort characters by reading order (top-to-bottom, left-to-right)
        // PDF content streams are in rendering order, not reading order.
        // PDF Y coordinates increase upward, so higher Y = top of page.
        // We need to sort by Y descending (top first), then X ascending (left to right).
        self.sort_by_reading_order();

        // Deduplicate overlapping characters
        // Some PDFs render text multiple times (for effects like boldness, shadowing).
        // This causes characters to appear at very close X positions (< 2pt).
        // We deduplicate by keeping only the first character when multiple chars
        // at the same Y position have X positions within 2pt of each other.
        self.deduplicate_overlapping_chars();
    }

    /// Make [`Self::extract_text_spans`] return the runs as the content
    /// stream draws them: in `sequence` order, with no reading-order sort and
    /// no joining of neighbouring runs (accents, rotated glyph chains,
    /// overlaps, touching runs).
    pub(crate) fn keep_stream_order(&mut self) {
        self.keep_stream_order = true;
    }

    /// Same extraction as [`Self::extract`], but hands the buffer over instead
    /// of copying it. Every `TextChar` owns a `font_name` String, so `extract`'s
    /// clone re-allocates once per glyph — measurable on long documents. Leaves
    /// `self.chars` empty, so callers that read `char_count`/`chars` afterwards
    /// must keep using [`Self::extract`].
    pub fn extract_owned(&mut self, content_stream: &[u8]) -> Result<Vec<TextChar>> {
        self.extract_into_self(content_stream)?;
        Ok(std::mem::take(&mut self.chars))
    }

    /// The glyphs that each `/ActualText` of the content stands for, in the order of their
    /// text.
    pub(crate) fn extract_replaced_text(
        &mut self,
        content_stream: &[u8],
    ) -> Result<Vec<ReplacedText>> {
        self.replaced_text = Some(Vec::new());
        self.extract_owned(content_stream)?;
        Ok(self.replaced_text.take().unwrap_or_default())
    }

    /// Deduplicate overlapping characters on the same line.
    ///
    /// Some PDFs render text multiple times at slightly different X positions
    /// (e.g., for bold effect or shadowing). This causes garbled text output when
    /// all renders are extracted. We keep only one character when multiple chars
    /// at nearly the same position exist.
    ///
    /// Heuristic: If two consecutive characters on the same line (Y rounded to
    /// integer) overlap by a fraction of their own advance width, keep only the
    /// first one.
    ///
    /// The threshold is expressed as a fraction of the glyph's `advance_width`
    /// (see [`Self::DEDUP_OVERLAP_RATIO`]) rather than an absolute point
    /// value. Real rendering duplicates (stroke+fill, bold shadow,
    /// outline+fill) sit at nearly identical positions — well under 30 % of
    /// one advance apart. Legitimate adjacent doublets of narrow glyphs
    /// (`ll`, `rr`, `II`, `ii` at small font sizes) are separated by one
    /// full advance; an absolute threshold of e.g. 2 pt would wrongly
    /// collapse them on fonts where a narrow glyph's advance drops below
    /// ~2 pt (e.g. Helvetica at ≤ 9 pt).
    ///
    /// Capped at [`Self::DEDUP_OVERLAP_CAP_PT`] to preserve the existing
    /// behaviour for pathologically oversized advance values, and falls
    /// back to `bbox.width` when `advance_width` is missing from the font
    /// dictionary.
    fn deduplicate_overlapping_chars(&mut self) {
        if self.chars.is_empty() {
            return;
        }

        let before = self.chars.len();
        let mut prev_y_rounded: Option<i32> = None;
        let mut prev_x: Option<f32> = None;
        let mut prev_char: Option<char> = None;

        // Retained in place: the predicate only looks back at the previously
        // KEPT glyph, which `retain`'s in-order visit preserves. Building a
        // second Vec instead deep-cloned every glyph — and `TextChar` owns a
        // `font_name` String, so that was one malloc per glyph, per page.
        self.chars.retain(|ch| {
            let y_rounded = ch.bbox.y.round() as i32;
            let x = ch.bbox.x;

            // Check if this char overlaps with the previous one
            let should_skip = if let (Some(prev_y), Some(prev_x_val), Some(prev_ch)) =
                (prev_y_rounded, prev_x, prev_char)
            {
                // Reference width: advance_width if known, else bbox.width,
                // else the legacy cap (keeps behaviour for pathological
                // inputs without advance metrics).
                // Its share along the page's x axis, which `x` is compared on.
                let across = ch.advance_width * ch.rotation_degrees.to_radians().cos().abs();
                let ref_width = if across > 1e-3 {
                    across
                } else if ch.bbox.width > 0.0 {
                    ch.bbox.width
                } else {
                    Self::DEDUP_OVERLAP_CAP_PT
                };
                let threshold =
                    (ref_width * Self::DEDUP_OVERLAP_RATIO).min(Self::DEDUP_OVERLAP_CAP_PT);
                // Same character, same line, and within `threshold` horizontally
                ch.char == prev_ch && y_rounded == prev_y && (x - prev_x_val).abs() < threshold
            } else {
                false
            };

            if !should_skip {
                prev_y_rounded = Some(y_rounded);
                prev_x = Some(x);
                prev_char = Some(ch.char);
            } else {
                log::trace!(
                    "Deduplicating overlapping char '{}' at X={:.1}, Y={:.1} (too close to previous)",
                    ch.char,
                    x,
                    ch.bbox.y
                );
            }
            !should_skip
        });

        log::debug!(
            "Deduplicated {} overlapping characters ({} -> {} chars)",
            before - self.chars.len(),
            before,
            self.chars.len()
        );
    }

    /// Snap super/subscript glyph spans onto the baseline of an
    /// adjacent base span so downstream row-aware sorting keeps
    /// them inline.
    ///
    /// PDF §9.3.7 defines text rise (`Ts`) as a per-text-state
    /// vertical offset added to the rendering position; the
    /// resulting glyphs sit above (super) or below (sub) the
    /// surrounding baseline. The raw extracted bbox preserves
    /// that offset, so sorting by Y descending interprets a
    /// superscript line of affiliation markers (`1,2 ★ 3,4 …`)
    /// as a row that precedes the author names that they actually
    /// annotate. Snapping each candidate's Y to the matched base
    /// puts them back in the same Y-band.
    ///
    /// A span is a snap candidate when:
    /// - its font_size is < 85 % of a nearby larger-font span,
    /// - its Y is above that base by ≤ 50 % of the base's font_size
    ///   (or below it by the same — covers subscript too), and
    /// - its X falls between the base's right edge and one base
    ///   font_size beyond (the position a superscript would
    ///   appear when typeset directly after the base).
    fn snap_superscript_baselines(&mut self, accented_ends: &[bool]) {
        // How far over its base's baseline a superscript of a base ending in
        // an accented letter may sit, in the base's em (see the snapshot).
        const ACCENTED_BASE_REACH_EM: f32 = 0.75;
        // How many ems of its own type a raised run beside a large glyph runs
        // when it is a line of text set beside it rather than its script.
        const LINE_BESIDE_INITIAL_EMS: f32 = 8.0;
        // How far over its baseline the centre of a bullet's dot stands, in
        // its em.
        const BULLET_CENTRE_EM: f32 = 0.38;
        let n = self.spans.len();
        if n < 2 {
            return;
        }

        // Snapshot the read-side fields we need so the borrow checker
        // lets us mutate `self.spans[i].bbox.y` inside the loop.
        //
        // The fifth element is the span's text rise **in points**, recovered
        // from the `Ts / font_size` ratio the extractor stores. Now that
        // §9.3.7's rise reaches `bbox.y` (it used to be dropped, so every
        // raised run reported its unraised baseline), a superscript sits a
        // rise above its base rather than on it — and the `bfs * 0.5` window
        // below is half an em, so a rise larger than that would push a genuine
        // superscript out of range and strand it in a band of its own. Only
        // the positive part is taken: the gate below already declines to snap
        // lowered glyphs, so a subscript's rise must stay in `sy`.
        //
        // The sixth is the span's writing-axis rotation, because a base and
        // its superscript are drawn on the same axis and the geometry below
        // cannot tell otherwise. See the rotation gate in the candidate loop.
        //
        // The seventh is whether the run ends in a letter that an accent drawn
        // as a glyph of its own was attached to (`accented_ends`, from
        // `separate_accents`), set above it. TeX raises a script over an
        // accented nucleus by the nucleus's height, accent included, so
        // `\hat k'` and `\tilde\imath_0^*` set their superscript up to about
        // 0.7 em over the line rather than the usual half em. The accent used
        // to be a run of its own the script found within reach; attached to
        // its letter, the letter's reach has to include it. Only those runs:
        // a precomposed `é` in a font that has one is drawn as one glyph and
        // says nothing about how its scripts were set.
        let snapshot: Vec<SnapRun> = self
            .spans
            .iter()
            .enumerate()
            .map(|(k, s)| {
                (
                    s.bbox.x,
                    s.bbox.y,
                    s.bbox.width,
                    s.font_size,
                    (s.text_rise * s.font_size).max(0.0),
                    s.rotation_degrees,
                    accented_ends.get(k).copied().unwrap_or(false),
                )
            })
            .collect();

        // A valid base candidate `j` always has `y_offset = sy - by` in
        // `[0, bfs*0.75]` (see the gates below; 0.5 unless accented), so `by`
        // lies in `[sy - bfs*0.75, sy] ⊆ [sy - max_fs*0.75, sy]`. Sort span indices by
        // Y once and, per candidate, binary-search that Y-window instead of
        // rescanning all spans — this turns the previous O(n²) double loop
        // (which hung for >30 s on archive.org / Google-Books pages whose
        // invisible hOCR layer emits thousands of spans) into roughly
        // O(n log n + n·window). The window is a strict superset of the
        // acceptable bases, so the result is identical to the full scan.
        let max_fs = snapshot.iter().map(|s| s.3).fold(0.0f32, f32::max);
        let max_half_em = max_fs * ACCENTED_BASE_REACH_EM;
        let mut by_order: Vec<usize> = (0..n).collect();
        by_order.sort_by(|&a, &b| crate::utils::safe_float_cmp(snapshot[a].1, snapshot[b].1));
        let ys_sorted: Vec<f32> = by_order.iter().map(|&idx| snapshot[idx].1).collect();
        // The same index split by size. A base is more than 1.15 times its
        // run's size, so a run need only search the groups that can hold one,
        // each over a window as deep as that group's own largest em: one
        // large heading no longer widens every small run's search to many
        // lines of type of its own size. Groups are a quarter apart in size
        // on a log scale; a size that is not a number is kept in a group of
        // its own that every run searches over the page-wide window, as it
        // was. The candidates are then visited in the page-wide index's
        // order, so ties resolve as before.
        let bases = SizeGroups::new(&by_order, |k| (snapshot[k].1, snapshot[k].3));
        let mut window: Vec<usize> = Vec::new();

        // Each raised run's chosen base: (run, base, base baseline).
        let mut claims: Vec<(usize, usize, f32)> = Vec::new();
        // Runs that hang under a base another run's claim would part them from.
        let mut subscripts: Vec<(usize, usize)> = Vec::new();
        let mut under_a_script: Vec<Option<usize>> = vec![None; n];
        for i in 0..n {
            let (sx, sy, _sw, sfs, srise, srot, _) = snapshot[i];
            if sfs <= 0.0 {
                continue;
            }
            // The baseline this span would sit on with no rise applied. That
            // is what the base search below is keyed on: a superscript and its
            // base share a default baseline, and the rise is exactly the gap.
            let sy_default = sy - srise;
            // The advances compared below run along the page's x only for
            // upright text.
            let upright = srot.abs() <= 0.5;
            // Find the closest base candidate (in Y) that satisfies
            // the super/subscript geometry. Pick the smallest |y_offset|
            // tie-breaker so a candidate sandwiched between two body
            // lines snaps onto the nearer one.
            let mut best_base: Option<(usize, f32)> = None;
            let mut best_abs_offset = f32::MAX;
            let mut best_dx = f32::MAX;
            // Candidates have `by ∈ [sy - bfs * 0.75, sy]` and
            // `bfs > sfs * 1.15`; restrict the scan to those slices of the
            // size groups' Y-sorted indices.
            bases.window(sfs * 1.15, sy_default, ACCENTED_BASE_REACH_EM, max_half_em, &mut window);
            for &j in &window {
                if i == j {
                    continue;
                }
                let (bx, by, bw, bfs, _brise, brot, accented) = snapshot[j];
                // A base and its superscript are drawn on the same writing
                // axis. ISO 32000-1:2008 §9.4.4 puts a glyph's displacement in
                // text space, so a run at another angle advances along a
                // different page axis: its `bbox.width` is an extent along its
                // OWN baseline, and the x arithmetic below has nothing to
                // compare it against.
                //
                // Without this, a paper's rotated margin stamp — 20 pt, drawn
                // at 90° — claimed a body fragment as its superscript. Its
                // size cleared the 1.15× gate; its width, an advance along its
                // own vertical baseline, put a nominal "right edge" a few
                // points from a fragment far away on the page; and half of its
                // 20 pt em was just wide enough to admit the baseline
                // difference. The fragment was moved onto the stamp's baseline
                // — a value no glyph on the page is drawn at — and then banded
                // with the following line, so the tail of a citation was
                // spliced into the middle of the next sentence on all three
                // surfaces.
                if (brot - srot).abs() > 0.5 {
                    continue;
                }
                if bfs <= sfs * 1.15 {
                    continue;
                }
                let y_offset = sy_default - by;
                let reach = if accented {
                    ACCENTED_BASE_REACH_EM
                } else {
                    0.5
                };
                let half_em = bfs * reach;
                if y_offset.abs() > half_em {
                    continue;
                }
                // Skip subscripts (lowered glyphs). The document-level
                // pass `apply_super_sub_script_substitutions` needs to
                // see them at their original lowered baseline so it can
                // substitute ASCII digits with U+2080..U+2089 (e.g.
                // H2O -> H\u{2082}O). Snapping them onto the base
                // baseline would defeat that substitution.
                if y_offset < 0.0 {
                    continue;
                }
                // X adjacency: the candidate's left edge must sit
                // near the base's right edge — within one base
                // font_size to the right and a small slack to the
                // left for kerning. Combining diacritics are
                // excluded by the size-ratio gate above (they
                // typically share font_size with their base
                // letter, failing `bfs > sfs * 1.15`).
                let base_right = bx + bw;
                let dx = sx - base_right;
                if dx < -bfs * 0.25 || dx > bfs {
                    continue;
                }
                // The nearest base in height; of bases on one baseline, the one
                // whose advance ends nearest the run's start: a script is set
                // where its base's advance ends (§9.4.4), so a glyph before
                // that base (the `−` of `(−1)`) is not its base.
                let abs_off = y_offset.abs();
                let same_height = upright && (abs_off - best_abs_offset).abs() <= 0.05 * sfs;
                if (abs_off < best_abs_offset && !same_height)
                    || (same_height && dx.abs() < best_dx.abs())
                {
                    best_abs_offset = abs_off;
                    best_dx = dx;
                    best_base = Some((j, by));
                }
            }
            // A run that starts where a base ends and is lowered from that
            // base's baseline by less than it stands over the claimed one's is
            // a subscript of it: the index set of `I` beside a fraction's
            // denominator is no exponent of the denominator. The base is
            // of the other's size: a smaller one is a script itself, and
            // goes where its own base does with all that hangs on it. A run
            // with nothing under it to claim hangs on such a base of any size:
            // the index of a script goes with the script.
            // Each size of base is searched over its own reach, as above, so
            // one glyph of huge type widens no small run's search; a run that
            // claims a base looks no farther up than it stands over that one.
            let (reach_em, at_most) = match best_base {
                Some(_) => (f32::INFINITY, best_abs_offset - 0.1 * sfs),
                None => (0.5, f32::INFINITY),
            };
            if upright {
                let over = sy_default + 0.05 * sfs;
                bases.window_over(sfs * 1.15, over, reach_em, at_most, &mut window);
            } else {
                window.clear();
            }
            let away = |k: usize| (sx - (snapshot[k].0 + snapshot[k].2)).abs();
            // A run beside a script nearer than the base it claims is under
            // that script (the limit of a sum in an exponent): the base's line
            // is where both go, and what carries the run on goes with it.
            under_a_script[i] = window.iter().copied().find(|&k| {
                let (_, _, _, bfs, _, brot, _) = snapshot[k];
                best_base.is_some()
                    && k != i
                    && (brot - srot).abs() <= 0.5
                    && bfs > sfs * 1.15
                    && away(k) <= 0.1 * sfs
                    && away(k) < best_dx.abs()
                    && !self.spans[k].text.trim().is_empty()
            });
            let lowered = window
                .iter()
                .copied()
                .filter(|&k| {
                    let (bx, by, bw, bfs, _, brot, _) = snapshot[k];
                    let dx = sx - (bx + bw);
                    let nearer = match best_base {
                        Some((j, _)) => {
                            bfs >= 0.9 * snapshot[j].3 && dx.abs() + 0.1 * sfs < best_dx.abs()
                        },
                        None => by - sy_default <= 0.5 * bfs && dx <= bfs * 0.25,
                    };
                    k != i
                        && (brot - srot).abs() <= 0.5
                        && bfs > sfs * 1.15
                        && dx >= -bfs * 0.25
                        && nearer
                        && !self.spans[k].text.trim().is_empty()
                })
                .min_by(|&a, &b| crate::utils::safe_float_cmp(away(a), away(b)));
            match (lowered, best_base) {
                (Some(k), _) => subscripts.push((i, k)),
                (None, Some((j, by))) => claims.push((i, j, by)),
                (None, None) => {},
            }
        }
        // A base claimed by runs stacked a line apart or more, from one left
        // edge in one size, is an oversized initial the lines beside it run
        // past (a drop cap set several lines deep), not a glyph with a
        // script: a script is raised by part of its base's em, and two
        // scripts on one base stand within a line of each other. Those
        // lines keep their baselines.
        claims.sort_by_key(|c| c.1);
        // Where the runs set beside no larger glyph stand, from the left, by
        // the baseline, size and angle of their lines.
        let line_key = |i: usize| {
            let (_, y, _, fs, _, rot, _) = snapshot[i];
            ((y * 4.0).round() as i64, (fs * 4.0).round() as i64, rot.round() as i64)
        };
        let mut claiming = vec![false; n];
        for &(i, _, _) in &claims {
            claiming[i] = true;
        }
        let mut lines_of_text: std::collections::HashMap<(i64, i64, i64), Vec<(f32, f32)>> =
            std::collections::HashMap::new();
        // From the left, so that each line's runs are too.
        let mut from_left: Vec<usize> = (0..n).collect();
        from_left.sort_by(|&a, &b| crate::utils::safe_float_cmp(snapshot[a].0, snapshot[b].0));
        for i in from_left {
            let (x, _, w, _, _, _, _) = snapshot[i];
            if !claiming[i] && !self.spans[i].text.trim().is_empty() {
                lines_of_text
                    .entry(line_key(i))
                    .or_default()
                    .push((x, x + w));
            }
        }
        // Whether such a run stands no farther than `reach` from `x0..x1`, on
        // either side. Only the neighbours are looked at.
        let text_beside = |key: &(i64, i64, i64), x0: f32, x1: f32, reach: f32| {
            lines_of_text.get(key).is_some_and(|on_line| {
                let next = on_line.partition_point(|r| r.0 < x0);
                on_line.get(next).is_some_and(|r| r.0 - x1 <= reach)
                    || next > 0 && x0 - on_line[next - 1].1 <= reach
            })
        };
        let mut rest_of_scripts: Vec<(usize, usize, f32)> = Vec::new();
        // The base each run was moved to the line of.
        let mut moved_with: Vec<Option<usize>> = vec![None; n];
        // The initials and marks set on the line beside them.
        let mut initials: Vec<usize> = Vec::new();
        for group in claims.chunk_by(|a, b| a.1 == b.1) {
            let base_y = snapshot[group[0].1].1;
            // Only the raised claimants: a run on the base's own baseline
            // (the body run after a large operator) needs no snapping and
            // says nothing of how the others stand.
            let raised: Vec<usize> = group
                .iter()
                .map(|c| c.0)
                .filter(|&i| snapshot[i].1 - base_y > 0.05 * snapshot[i].3)
                .collect();
            let raised_y = |f: fn(f32, f32) -> f32, init: f32| {
                raised.iter().map(|&i| snapshot[i].1).fold(init, f)
            };
            let (lowest, highest) =
                (raised_y(f32::min, f32::INFINITY), raised_y(f32::max, f32::NEG_INFINITY));
            let smallest = group
                .iter()
                .map(|c| snapshot[c.0].3)
                .fold(f32::INFINITY, f32::min);
            let largest = group.iter().map(|c| snapshot[c.0].3).fold(0.0f32, f32::max);
            let left = group
                .iter()
                .map(|c| snapshot[c.0].0)
                .fold(f32::INFINITY, f32::min);
            // Raised runs a line apart or more cannot all be scripts of one
            // base: they are lines beside a large glyph (a drop cap, a word
            // set large in a scanned page's text layer), and keep their
            // baselines. Nor is a raised run many times the glyph's width
            // and under half its size — a line of text beside a drop cap two
            // lines tall, where it is the only raised run. A limit is a glyph
            // or two wide; a script, however long (`2,select`), is at least
            // half its base's size. A script is set where its base's advance
            // ends (§9.4.4): one starting there that is three of the glyph's
            // widths but a few of its own ems (a second-level script beside a
            // tall bracket or integral sign) is no line of text. A run set a
            // word space or more off the glyph (the words beside a caution
            // mark) is a line beside it however short. A run is measured
            // with the runs that carry its line on (`raised_line_extent`): a
            // line beside a drop cap that its word gaps split into runs is as
            // long as the line, where a script stays a few glyphs wide.
            let (base_x, _, base_w, base_fs, _, _, _) = snapshot[group[0].1];
            let wide_line = base_w > 0.0
                && raised.iter().any(|&i| {
                    let (x, _, _, fs, _, _, _) = snapshot[i];
                    let w = raised_line_extent(&snapshot, &by_order, &ys_sorted, i);
                    let set_off = x - (base_x + base_w) >= 0.25 * base_fs;
                    w >= 3.0 * base_w
                        && fs < 0.5 * base_fs
                        && (w >= LINE_BESIDE_INITIAL_EMS * fs || set_off)
                });
            // Nor has a list's bullet a script: small type beside a large one,
            // however short, is the line the bullet marks.
            // A few glyphs set where the bullet's advance ends are its script
            // all the same (a footnote's mark on a table's dot): a line stands
            // a space off its bullet, or goes on within two of the bullet's
            // ems on its baseline in the same type (a row's label before the
            // bullet). Small type farther off is another cell's or column's.
            let bullet_text = self.spans[group[0].1].text.trim();
            let bullet = matches!(bullet_text, "·" | "∙")
                || crate::pipeline::converters::is_bullet_span(bullet_text);
            let its_script = |i: usize| {
                let (x, _, w, fs, _, _, _) = snapshot[i];
                let (y, size, rot) = line_key(i);
                let (from, to) = (x.min(base_x), (x + w).max(base_x + base_w));
                x - (base_x + base_w) < 0.25 * fs
                    && !(y.saturating_sub(1)..=y.saturating_add(1))
                        .any(|y| text_beside(&(y, size, rot), from, to, 2.0 * base_fs))
                    && raised_line_extent(&snapshot, &by_order, &ys_sorted, i) < 3.0 * fs
            };
            let marks_a_line =
                bullet && largest < 0.5 * base_fs && raised.iter().any(|&i| !its_script(i));
            let lines_beside =
                (raised.len() >= 2 && highest - lowest >= smallest) || wide_line || marks_a_line;
            // From one left edge in one size they are a drop cap's lines.
            // Beside a bullet they can be the pieces its line was drawn in.
            let one_edge = marks_a_line || group.iter().all(|c| snapshot[c.0].0 - left <= smallest);
            // And they begin where the initial ends, within an em of their
            // own type: a title set large beside a column the width of a
            // gutter away is no initial of that column, and is read as a line
            // of its own on its own baseline.
            let set_beside = left - (base_x + base_w) <= smallest;
            // A sign or mark with no letter or figure in it (a caution icon's
            // `!`) is no title of its own: set a little way off a paragraph's
            // lines, it is still read at the start of the first of them.
            let mark = !self.spans[group[0].1]
                .text
                .chars()
                .any(char::is_alphanumeric);
            if lines_beside && !(one_edge && largest <= smallest * 1.15 && (set_beside || mark)) {
                continue;
            }
            if lines_beside {
                // The initial begins its paragraph's first line: the
                // topmost line from the same edge within its height. Set
                // on that line, it is read at that line's start, not on
                // the line its baseline happens to share.
                let (_, by, _, bfs, _, _, _) = snapshot[group[0].1];
                // Only the runs within the initial's height, from the same
                // y-sorted index the base search uses: no rescan of the page.
                // A bullet can stand on its own line's baseline already.
                let own = if marks_a_line { 0.05 * bfs.abs() } else { 0.0 };
                let lo = if marks_a_line {
                    ys_sorted.partition_point(|&y| y < by - own)
                } else {
                    ys_sorted.partition_point(|&y| y <= by)
                };
                // A negative or non-finite size (a crafted `Tf`) leaves the
                // window empty, never inverted.
                let hi = ys_sorted.partition_point(|&y| y <= by + bfs * 0.75).max(lo);
                // A bullet set in large type is the mark of the line its dot
                // stands beside, about two fifths of its em over its baseline,
                // not of the topmost line that em reaches.
                let dot = by + BULLET_CENTRE_EM * bfs;
                let first_line = by_order[lo..hi]
                    .iter()
                    .copied()
                    .filter(|&k| k != group[0].1)
                    .filter(|&k| {
                        let (kx, ky, _, kfs, _, _, _) = snapshot[k];
                        (kx - left).abs() <= smallest
                            && (ky > by || marks_a_line && ky >= by - own)
                            && ky <= by + bfs * 0.75
                            && kfs <= largest * 1.15
                            && (!marks_a_line || (ky - 0.25 * kfs..=ky + kfs).contains(&dot))
                    })
                    .fold(None::<usize>, |best, k| {
                        // The line whose own middle is nearest the dot, for a
                        // bullet; the topmost for an initial.
                        let off = |k: usize| {
                            (snapshot[k].1 + BULLET_CENTRE_EM * snapshot[k].3 - dot).abs()
                        };
                        match best {
                            Some(t) if marks_a_line && off(t) <= off(k) => Some(t),
                            Some(t) if !marks_a_line && snapshot[t].1 >= snapshot[k].1 => Some(t),
                            _ => Some(k),
                        }
                    });
                // An initial letter is part of that line: it takes the
                // line's size and line box as well as its baseline, and its
                // box reaches to where the line's text begins, the space it
                // was set in. Kept at its own size, the line it opens was
                // read as one run of the initial's size, a heading, with a
                // box reaching the lines above it. A large numeral or sign
                // (a figure's `1`, a caution mark) opens no word of the
                // line, and keeps its size.
                if let Some(k) = first_line {
                    let line = &self.spans[k];
                    let (x, y, size, height) =
                        (line.bbox.x, line.bbox.y, line.font_size, line.bbox.height);
                    let initial = &mut self.spans[group[0].1];
                    // The initial's own box and size, which the rewrite below
                    // gives the line's: kept as where it was drawn.
                    if initial.drawn_parts.is_empty() {
                        initial.drawn_parts.push(initial.drawn_part_of_self());
                    }
                    initial.snap_shift += initial.bbox.y - y;
                    initial.bbox.y = y;
                    initials.push(group[0].1);
                    let letter = initial
                        .text
                        .chars()
                        .find(|c| c.is_alphanumeric())
                        .is_some_and(char::is_alphabetic);
                    // An initial is one letter (an opening quotation mark
                    // may stand with it): a run of several letters or
                    // figures set large beside the lines (a form's name, a
                    // word set large) opens the line on its baseline but
                    // keeps its own size and box, so the gap it was set
                    // with still parts it from the line's first word.
                    let one_glyph =
                        initial.text.chars().filter(|c| c.is_alphanumeric()).count() == 1;
                    // A bullet's em is mostly blank over and under its dot:
                    // on its line it stands as tall as the line, not into
                    // the lines above and the ones beside them in the next
                    // column.
                    if marks_a_line {
                        initial.bbox.height = height;
                    }
                    if letter && one_glyph {
                        initial.font_size = size;
                        initial.bbox.height = height;
                        // Its box reaches the line's text only when the
                        // line goes on from it: a drop cap is tucked within
                        // a narrow gutter of its word (`T`, `he …`), while
                        // an initial set half an em of the line's type or
                        // more away is a word of its own (`A`, then the
                        // line), and the gap it was set with stays.
                        if x - (initial.bbox.x + initial.bbox.width) < 0.5 * size {
                            initial.bbox.width = initial.bbox.width.max(x - initial.bbox.x);
                        }
                    }
                }
                continue;
            }
            for &(i, base, by) in group {
                // The first run of a line beside a drop cap: a run of its own size
                // goes on from it, and another of that size stands under them on the
                // initial's baseline. A script ends where its base's line resumes;
                // a numerator alone over its denominator goes on to nothing.
                let (px, py, pw, pfs, _, prot, _) = snapshot[i];
                let goes_on = snapshot
                    .get(i + 1)
                    .is_some_and(|&(kx, ky, _, kfs, _, krot, _)| {
                        krot == prot
                            && (kfs - pfs).abs() <= 0.05 * pfs
                            && (ky - py).abs() <= 0.05 * pfs
                            && kx - (px + pw) >= -0.25 * pfs
                            && kx - (px + pw) <= pfs
                    });
                if py > by && goes_on {
                    let (kx, _, kw, ..) = snapshot[i + 1];
                    let blank = |k: usize| self.spans[k].text.trim().is_empty();
                    if Self::run_stands_under(
                        &snapshot,
                        base,
                        i..i + 2,
                        kx + kw,
                        (&by_order, &ys_sorted),
                        &blank,
                    ) {
                        continue;
                    }
                }
                let moved = &mut self.spans[i];
                moved.snap_shift += moved.bbox.y - by;
                moved.bbox.y = by;
                moved_with[i] = Some(base);
                rest_of_scripts.extend(
                    self.rest_of_script(&snapshot, i, base, (&by_order, &ys_sorted))
                        .into_iter()
                        .map(|(k, y)| (k, base, y)),
                );
            }
        }
        // After every claim: a piece's own script claimed that piece's old place.
        // Claims go by base in drawing order, so the outermost script is first, and
        // it decides for a run that is also the rest of a script of its own.
        for &(k, base, y) in rest_of_scripts.iter().rev() {
            let moved = &mut self.spans[k];
            moved.snap_shift += moved.bbox.y - y;
            moved.bbox.y = y;
            moved_with[k] = Some(base);
        }
        // What hangs on a base goes where the base went. A subscript goes onto
        // the line its base was moved to (a numerator set on the line of its
        // fraction), and the runs that carry it on with it (the `=1` of a
        // limit drawn after its `i`): left where they were drawn they stood
        // over the base, on the line above. A superscript was set on its
        // base's old line and follows it on (the `c` over a `B` that is an
        // index itself). A base is larger than its script, so in order of size
        // every base stands where it stays before its scripts are asked. What
        // stands under an initial or a bullet set on its first line is that
        // paragraph's next line, and stays.
        let mut under: Vec<Option<usize>> = vec![None; n];
        for &(i, base) in &subscripts {
            under[i] = Some(base);
        }
        let mut is_initial = vec![false; n];
        for &k in &initials {
            is_initial[k] = true;
        }
        let mut hanging: Vec<usize> = (0..n)
            .filter(|&k| moved_with[k].or(under[k]).is_some())
            .collect();
        hanging.sort_by(|&a, &b| crate::utils::safe_float_cmp(snapshot[b].3, snapshot[a].3));
        let stands_alone = |i: usize| {
            let (x, y, w, fs, _, rot, _) = snapshot[i];
            let touches = |k: Option<usize>| {
                k.and_then(|k| snapshot.get(k))
                    .is_some_and(|&(kx, ky, kw, kfs, _, krot, _)| {
                        krot == rot
                            && (kfs - fs).abs() <= 0.05 * fs
                            && (ky - y).abs() <= 0.05 * fs
                            && kx.max(x) - (kx + kw).min(x + w) <= 0.5 * fs
                    })
            };
            w <= 4.0 * fs && !touches(i.checked_sub(1)) && !touches(Some(i + 1))
        };
        let is_stacked = |i: usize| {
            let (x, y, w, fs, _, rot, _) = snapshot[i];
            let fs = fs.max(0.0);
            let band = |to: f32| ys_sorted.partition_point(|&at| at < to);
            by_order[band(y - 1.5 * fs)..band(y + 1.5 * fs)]
                .iter()
                .any(|&k| {
                    let (kx, ky, kw, kfs, _, krot, _) = snapshot[k];
                    k != i
                        && krot == rot
                        && (kfs - fs).abs() <= 0.05 * fs
                        && (ky - y).abs() >= 0.5 * fs
                        && (kx + kw).min(x + w) - kx.max(x) >= 0.5 * kw.min(w)
                        && kw.max(w) <= 4.0 * fs
                })
        };
        for i in hanging {
            let Some(base) = moved_with[i].or(under[i]) else {
                continue;
            };
            let shift = self.spans[base].bbox.y - snapshot[base].1;
            let claimed = moved_with[i].is_some();
            // Under a script of the same base, and moved with it.
            let of_a_script = claimed
                && under_a_script[i].is_some_and(|k| {
                    moved_with[k] == moved_with[i] && self.spans[k].bbox.y != snapshot[k].1
                });
            if is_initial[base] || shift == 0.0 && !of_a_script {
                continue;
            }
            // A script of a script is a glyph or a few, alone on its baseline:
            // words beside a figure, or one piece of a numerator, stay.
            if claimed && !of_a_script && !stands_alone(i) {
                continue;
            }
            // `1` over `6` in an exponent, the two limits of a sum: a glyph
            // over or under another of its size is on neither's line.
            let stacked = is_stacked(i);
            if stacked && !claimed {
                continue;
            }
            let set = |spans: &mut [TextSpan], k: usize, y: f32| {
                spans[k].snap_shift += spans[k].bbox.y - y;
                spans[k].bbox.y = y;
            };
            // One already set on the line stays there, and its rest joins it.
            let y = if stacked {
                self.spans[i].bbox.y
            } else if claimed {
                self.spans[i].bbox.y + shift
            } else {
                self.spans[base].bbox.y
            };
            if !claimed && self.spans[i].bbox.y != snapshot[i].1 {
                continue;
            }
            set(&mut self.spans, i, y);
            if claimed && !of_a_script {
                continue;
            }
            let (x, sy, w, fs, _, rot, _) = snapshot[i];
            let mut right = x + w;
            for k in i + 1..n {
                let (kx, ky, kw, kfs, _, krot, _) = snapshot[k];
                let goes_on = krot == rot
                    && (kfs - fs).abs() <= 0.05 * fs
                    && (ky - sy).abs() <= 0.05 * fs
                    && kx - right >= -0.25 * fs
                    && kx - right <= 0.5 * fs
                    && self.spans[k].bbox.y == ky
                    && moved_with[k].is_none();
                if !goes_on {
                    break;
                }
                set(&mut self.spans, k, y);
                right = kx + kw;
            }
        }
    }

    /// An upper bound over a lower bound set beside one base (a measured
    /// value's `+0.42` over `−0.31`), both drawn in pieces, is put on the
    /// base's line whole: the upper bound's first runs were moved there as
    /// the base's superscript, and its rest and the lower bound are moved
    /// with them. Each run keeps the baseline it was drawn on in
    /// `snap_shift`, which the row reader uses to read the stack upper bound
    /// first, then lower. Left in part where they were drawn, the upper bound
    /// was split across two baselines and the lower bound read on a line of
    /// its own.
    ///
    /// The lower bound is a run in the upper bound's size starting at its left
    /// edge, under the base's baseline by less than its em; each bound goes on
    /// in runs that begin where the one before ends, on one baseline.
    fn snap_stacked_bounds(&mut self) {
        let n = self.spans.len();
        // Runs by left edge, to find a run starting at an x without a scan.
        let mut by_x: Vec<usize> = (0..n)
            .filter(|&k| self.spans[k].bbox.x.is_finite())
            .collect();
        by_x.sort_by(|&a, &b| {
            crate::utils::safe_float_cmp(self.spans[a].bbox.x, self.spans[b].bbox.x)
        });
        let starting_near = |spans: &[TextSpan], x: f32, tol: f32| -> std::ops::Range<usize> {
            let lo = by_x.partition_point(|&k| spans[k].bbox.x < x - tol);
            let hi = by_x.partition_point(|&k| spans[k].bbox.x <= x + tol);
            lo..hi
        };
        let mut moves: Vec<(usize, f32)> = Vec::new();
        let mut taken = vec![false; n];
        for i in 0..n {
            let s = &self.spans[i];
            // Upright runs only: the row reader orders a stack on an upright
            // row (`reading_x_in_rows` leaves turned runs by their left edge).
            if s.snap_shift <= 0.0 || taken[i] || s.font_size <= 0.0 || s.rotation_degrees != 0.0 {
                continue;
            }
            let (sx, sfs, line_y, srot) = (s.bbox.x, s.font_size, s.bbox.y, s.rotation_degrees);
            let drawn_y = line_y + s.snap_shift;
            let same_kind = |o: &TextSpan| {
                (o.font_size - sfs).abs() <= 0.05 * sfs
                    && (o.rotation_degrees - srot).abs() <= 0.5
                    && !o.text.trim().is_empty()
            };
            let lower = by_x[starting_near(&self.spans, sx, 0.15 * sfs)]
                .iter()
                .copied()
                .find(|&k| {
                    let o = &self.spans[k];
                    k != i
                        && !taken[k]
                        && o.snap_shift == 0.0
                        && same_kind(o)
                        && o.bbox.y < line_y - 0.05 * sfs
                        && o.bbox.y > line_y - sfs
                });
            let Some(lower) = lower else { continue };
            // Both bounds are signed: the upper one opens with a plus sign,
            // the lower one with a minus (`+0.42` over `−0.31`). A subscript
            // under a superscript, or a fraction's pieces at one left edge,
            // open with no sign.
            let opens_signed = |t: &str| {
                t.trim_start().chars().next().is_some_and(|c| {
                    matches!(
                        c,
                        '+' | '-'
                            | '\u{2212}'
                            | '\u{2012}'
                            | '\u{2013}'
                            | '±'
                            | '∓'
                            | '\u{FE62}'
                            | '\u{FE63}'
                            | '\u{FF0B}'
                            | '\u{FF0D}'
                            | '\u{207A}'
                            | '\u{207B}'
                    )
                })
            };
            if !opens_signed(&self.spans[i].text) || !opens_signed(&self.spans[lower].text) {
                continue;
            }
            // And each bound begins with its run: no run of its size on its
            // baseline ends where it starts (`−β` after the `α` of a
            // fraction's numerator `α−β` is the middle of a piece).
            let begins_its_bound = |k: usize, y: f32| {
                let x = self.spans[k].bbox.x;
                let before = by_x.partition_point(|&o| self.spans[o].bbox.x < x - 4.0 * sfs);
                !by_x[before..]
                    .iter()
                    .copied()
                    .take_while(|&o| self.spans[o].bbox.x < x)
                    .any(|o| {
                        // A run up to the bound's size near its baseline (a
                        // larger run there is its base, which a bound follows).
                        let r = &self.spans[o];
                        o != k
                            && r.font_size <= 1.15 * sfs
                            && !r.text.trim().is_empty()
                            && ((r.bbox.y + r.snap_shift) - y).abs() <= 0.5 * sfs
                            && ((r.bbox.x + r.bbox.width) - x).abs() <= 0.3 * sfs
                    })
            };
            if !begins_its_bound(i, drawn_y) || !begins_its_bound(lower, self.spans[lower].bbox.y) {
                continue;
            }
            // A bound's runs: from its first run on, each beginning where the
            // one before ends, on that run's baseline and in its size. A bound
            // is a few runs: the chain stops at `MAX_BOUND_RUNS`, and each step
            // looks at the runs starting within a third of an em of the end.
            const MAX_BOUND_RUNS: usize = 16;
            let chain = |spans: &[TextSpan], taken: &[bool], first: usize, y: f32| -> Vec<usize> {
                let mut runs = vec![first];
                let mut end = spans[first].bbox.x + spans[first].bbox.width;
                while runs.len() < MAX_BOUND_RUNS {
                    let next = by_x[starting_near(spans, end, 0.3 * sfs)]
                        .iter()
                        .copied()
                        .find(|&k| {
                            let o = &spans[k];
                            !taken[k]
                                && !runs.contains(&k)
                                && same_kind(o)
                                && ((o.bbox.y + o.snap_shift) - y).abs() <= 0.1 * sfs
                                && o.bbox.x >= end - 0.1 * sfs
                        });
                    let Some(next) = next else { break };
                    let next_end = spans[next].bbox.x + spans[next].bbox.width;
                    if next_end <= end {
                        break;
                    }
                    end = next_end;
                    runs.push(next);
                }
                runs
            };
            let upper_runs = chain(&self.spans, &taken, i, drawn_y);
            // Only an upper bound moved in part: its first runs on the base's
            // line, its rest left raised. A superscript moved whole, or set
            // as one run, reads on its line with its subscript where drawn.
            let split = upper_runs.iter().any(|&k| self.spans[k].snap_shift == 0.0);
            if !split {
                continue;
            }
            let lower_runs = chain(&self.spans, &taken, lower, self.spans[lower].bbox.y);
            for k in upper_runs.into_iter().chain(lower_runs) {
                taken[k] = true;
                if (self.spans[k].bbox.y - line_y).abs() > f32::EPSILON {
                    moves.push((k, line_y));
                }
            }
        }
        for (k, y) in moves {
            let moved = &mut self.spans[k];
            moved.snap_shift += moved.bbox.y - y;
            moved.bbox.y = y;
        }
    }

    /// The runs after raised run `i` that are the rest of its script: a citation
    /// whose numbers and dash differ in colour, a long exponent drawn in pieces.
    /// Past its base's reach, each is next to the piece before it, on that piece's
    /// baseline in that piece's size, a script of its own on one of them, or blank.
    ///
    /// None for a run set too small to be a script of `base`, a run drawn with more
    /// than blanks between it and `base`, and a script that shares its place: the
    /// run after its last piece steps back over it (a superscript over a subscript
    /// on one base), or a run on the base's own baseline stands under it (the next
    /// line beside a drop cap). A script stands clear of the base's line, and those
    /// pieces moved onto one line would read through whatever stands there.
    fn rest_of_script(
        &self,
        snapshot: &[(f32, f32, f32, f32, f32, f32, bool)],
        i: usize,
        base: usize,
        lines: (&[usize], &[f32]),
    ) -> Vec<(usize, f32)> {
        let (px, py, pw, pfs, _, prot, _) = snapshot[i];
        let (_, base_y, _, base_fs, _, _, _) = snapshot[base];
        // The script comes down by its rise; a run of its own size goes onto the
        // base's line with it, and a script of its own keeps its height over it.
        let drop = py - base_y;
        let blank = |k: usize| self.spans[k].text.trim().is_empty();
        let mut rest = Vec::new();
        if py <= base_y
            || base >= i
            || pfs < crate::utils::SCRIPT_MIN_SIZE_RATIO * base_fs
            || !(base + 1..i).all(blank)
        {
            return rest;
        }
        let mut right = px + pw;
        let mut next = i + 1;
        while let Some(&(kx, ky, kw, kfs, _, krot, _)) = snapshot.get(next) {
            let adjacent = krot == prot && kx - right >= -0.25 * pfs && kx - right <= pfs;
            let piece = (kfs - pfs).abs() <= 0.05 * pfs && (ky - py).abs() <= 0.05 * pfs;
            // Raised over the pieces, or lowered from them by less than the
            // lower one of a stack is (the `₁` of `4δ₁−1`).
            let its_script = kfs < 0.87 * pfs
                && (ky > py && ky - py <= 0.5 * pfs || ky < py && py - ky <= 0.35 * pfs);
            if !adjacent || !(piece || its_script || blank(next)) {
                break;
            }
            rest.push((next, if piece { base_y } else { ky - drop }));
            right = kx + kw;
            next += 1;
        }
        if rest.is_empty() {
            return rest;
        }
        let steps_back = snapshot
            .get(next)
            .is_some_and(|&(kx, ky, _, _, _, krot, _)| {
                krot == prot
                    && kx < right
                    && kx >= px - 0.25 * pfs
                    && (ky - base_y).abs() <= 2.0 * pfs
            });
        let stands_under = Self::run_stands_under(snapshot, base, i..next, right, lines, &blank);
        // A run stepping back under the script is the script's partner in a
        // stack, and the script's rest keeps its height: the subscript under
        // a superscript, a lower bound under an upper one, both set from one
        // left edge. Centred under the script and not from its left edge, it
        // is a fraction's denominator under its numerator, and the numerator
        // is moved onto its line whole: moved in part, its first pieces were
        // read on the line and the rest with the line above. Not over a
        // denominator with a script of its own (`x²`): with the numerator on
        // the line, that script stands where a subscript of the numerator
        // would, and was read inside it.
        let fraction = steps_back
            && Self::stacks_as_a_fraction(snapshot, i, right, next)
            && !Self::carries_a_script(snapshot, next, lines);
        if (steps_back && !fraction) || stands_under {
            rest.clear();
        }
        rest
    }

    /// The runs going on from run `k` in its size and on its baseline, each
    /// starting within a quarter of its em of the last one's end: their left
    /// edge, right edge and each one's end.
    fn chain_from(
        snapshot: &[(f32, f32, f32, f32, f32, f32, bool)],
        k: usize,
    ) -> (f32, f32, Vec<f32>) {
        let (kx, ky, _, kfs, _, krot, _) = snapshot[k];
        let mut ends: Vec<f32> = Vec::new();
        let mut at = k;
        while let Some(&(x, y, w, fs, _, rot, _)) = snapshot.get(at) {
            let joins = at == k
                || (rot == krot
                    && (fs - kfs).abs() <= 0.05 * kfs
                    && (y - ky).abs() <= 0.05 * kfs
                    && ends.last().is_some_and(|&e| (x - e).abs() <= 0.25 * kfs));
            if !joins {
                break;
            }
            ends.push(x + w);
            at += 1;
        }
        let right = ends.iter().copied().fold(kx, f32::max);
        (kx, right, ends)
    }

    /// Whether the raised runs from `i` to `right` and the run `k` under them
    /// stand as a fraction: `k`'s pieces centred under the raised pieces
    /// (their own run back to where it begins), within a tenth of the wider
    /// one's width and a twentieth of an em, in their size, and not set from
    /// one left edge as a script stack is. A fraction whose numerator and
    /// denominator are as wide as each other also starts both at one edge;
    /// the bar between them that would tell it from a script stack is a
    /// painted path, which this pass does not see, so such a fraction keeps
    /// the reading it had (tracked as a known limit). A layout heuristic:
    /// ISO 32000-1 places the glyphs (§9.4.4) and says nothing of fractions.
    fn stacks_as_a_fraction(
        snapshot: &[(f32, f32, f32, f32, f32, f32, bool)],
        i: usize,
        right: f32,
        k: usize,
    ) -> bool {
        let (_, py, _, pfs, _, prot, _) = snapshot[i];
        // The raised run from where it begins: its pieces before `i`.
        let mut first = i;
        while first > 0 {
            let (x, y, w, fs, _, rot, _) = snapshot[first - 1];
            let (nx, ..) = snapshot[first];
            if rot != prot
                || (fs - pfs).abs() > 0.05 * pfs
                || (y - py).abs() > 0.05 * pfs
                || (nx - (x + w)).abs() > 0.25 * pfs
            {
                break;
            }
            first -= 1;
        }
        // A denominator is set in its numerator's size; a larger run under
        // an upper limit (a sum sign drawn after it) is none.
        if (snapshot[k].3 - pfs).abs() > 0.05 * pfs {
            return false;
        }
        let left = snapshot[first].0;
        let (dl, dr, _) = Self::chain_from(snapshot, k);
        let wider = (right - left).max(dr - dl);
        ((left + right) / 2.0 - (dl + dr) / 2.0).abs() <= 0.1 * wider + 0.05 * pfs
            && (dl - left).abs() > 0.1 * pfs
    }

    /// Whether run `k`, with the runs that go on from it in its size and on
    /// its baseline, carries a script: a smaller run starting where one of
    /// them ends, raised over their baseline.
    fn carries_a_script(
        snapshot: &[(f32, f32, f32, f32, f32, f32, bool)],
        k: usize,
        lines: (&[usize], &[f32]),
    ) -> bool {
        let Some(&(_, ky, _, kfs, _, krot, _)) = snapshot.get(k) else {
            return false;
        };
        let (_, _, ends) = Self::chain_from(snapshot, k);
        let (by_order, ys_sorted) = lines;
        let lo = ys_sorted.partition_point(|&y| y < ky + 0.1 * kfs);
        let hi = ys_sorted.partition_point(|&y| y <= ky + 0.75 * kfs).max(lo);
        by_order[lo..hi].iter().any(|&m| {
            let (mx, _, _, mfs, _, mrot, _) = snapshot[m];
            mrot == krot && mfs < 0.87 * kfs && ends.iter().any(|&e| (mx - e).abs() <= 0.25 * kfs)
        })
    }

    /// Whether a run in the size of the raised runs `script`, which end at `right`,
    /// stands under them on `base`'s own baseline: the next line beside a drop cap.
    /// The body of a formula under a script is in the base's larger size. The runs on
    /// that baseline come from the page's y-sorted index.
    fn run_stands_under(
        snapshot: &[(f32, f32, f32, f32, f32, f32, bool)],
        base: usize,
        script: std::ops::Range<usize>,
        right: f32,
        lines: (&[usize], &[f32]),
        blank: &dyn Fn(usize) -> bool,
    ) -> bool {
        let (px, _, _, pfs, _, prot, _) = snapshot[script.start];
        let base_y = snapshot[base].1;
        let (by_order, ys_sorted) = lines;
        let tolerance = 0.05 * pfs;
        let lo = ys_sorted.partition_point(|&y| y < base_y - tolerance);
        let hi = ys_sorted.partition_point(|&y| y <= base_y + tolerance);
        by_order[lo..hi].iter().any(|&k| {
            let (kx, _, kw, kfs, _, krot, _) = snapshot[k];
            k != base
                && !script.contains(&k)
                && krot == prot
                && (kfs - pfs).abs() <= 0.05 * pfs
                && !blank(k)
                && kx < right
                && kx + kw > px
        })
    }

    /// Sort extracted text spans by reading order (top-to-bottom, left-to-right).
    fn sort_spans_by_reading_order(&mut self) {
        if self.spans.is_empty() {
            return;
        }

        // Vertical-mode (tategaki) routing. Each span carries the writing
        // mode it was emitted under (`wmode == 1` for vertical text). When
        // the page is *predominantly* vertical we apply column-aware
        // top-to-bottom + right-to-left ordering. When the page is
        // predominantly horizontal we fall through to the existing
        // horizontal sort; the rare mixed-mode case stays governed by the
        // dominant mode here. Per-span wmode is preserved on every span
        // either way, so downstream consumers (export, search) can still
        // distinguish them.
        let vertical_count = self.spans.iter().filter(|s| s.wmode == 1).count();
        let total = self.spans.len();
        if total > 0
            && vertical_count * 2 >= total
            && !vertical_glyphs_laid_in_rows(self.spans.iter())
        {
            log::trace!(
                "Reading order: {}/{} spans are vertical — using tategaki sort",
                vertical_count,
                total
            );
            self.sort_spans_vertical_tategaki();
            return;
        }

        // Detect columns first
        let columns = self.detect_span_columns();

        log::trace!(
            "Column detection: found {} columns from {} spans",
            columns.len(),
            self.spans.len()
        );
        for (i, (left, right)) in columns.iter().enumerate() {
            log::trace!(
                "  Column {}: X range [{:.1}, {:.1}] (width: {:.1})",
                i,
                left,
                right,
                right - left
            );
        }

        if columns.len() <= 1 {
            // Single column or no columns detected: use simple sort
            log::trace!("Using simple Y-then-X sorting (single column)");
            self.simple_sort_spans();
        } else {
            // Multi-column layout: sort within each column, then across columns
            log::trace!("Using column-aware sorting ({} columns)", columns.len());
            self.sort_spans_by_columns(&columns);
        }
    }

    /// Sort spans in vertical writing (tategaki) order: right-to-left
    /// across columns, top-to-bottom within each column. See
    /// `crate::utils::sort_vertical_columns` for the column-clustering
    /// algorithm and the total-order rationale.
    fn sort_spans_vertical_tategaki(&mut self) {
        let spans = std::mem::take(&mut self.spans);
        let left_to_right = crate::utils::vertical_columns_run_left_to_right(
            spans
                .iter()
                .filter(|s| s.wmode == 1)
                .map(|s| s.text.as_str()),
        );
        self.spans = crate::utils::sort_vertical_columns(spans, |s| &s.bbox, left_to_right);
    }

    /// The y a run is sorted by: its baseline with the text rise taken
    /// back out. `Ts` (ISO 32000-1 §9.3.7) shifts a run's baseline for a
    /// superscript or subscript without moving it to another line, and a
    /// producer that animates a heading's letters up and down does it with
    /// `Ts` too — a heading set one glyph per run with rises walking up a few
    /// points and back. Sorted by the risen y, every rise level was its own
    /// row and the words came out in pieces on the converters. The
    /// span's `text_rise` is the ratio `Ts ÷ font size`.
    fn baseline_y(s: &TextSpan) -> f32 {
        s.bbox.y - s.text_rise * s.font_size
    }

    /// Simple Y-then-X sorting for single-column layouts.
    fn simple_sort_spans(&mut self) {
        self.spans.sort_by(|a, b| {
            // Round Y coordinates for stable comparison
            let a_y_rounded = Self::baseline_y(a).round() as i32;
            let b_y_rounded = Self::baseline_y(b).round() as i32;

            match b_y_rounded.cmp(&a_y_rounded) {
                std::cmp::Ordering::Equal => {
                    // Same line: sort by X ascending (left to right)
                    crate::utils::safe_float_cmp(a.bbox.x, b.bbox.x)
                },
                other => other,
            }
        });
    }

    /// Detect columns by analyzing X-coordinate distribution.
    ///
    /// Returns column boundaries as (left_x, right_x) pairs, sorted left-to-right.
    fn detect_span_columns(&self) -> Vec<(f32, f32)> {
        if self.spans.is_empty() {
            return vec![];
        }

        // Find page bounds
        let min_x = self
            .spans
            .iter()
            .map(|s| s.bbox.x)
            .fold(f32::INFINITY, f32::min);
        let max_x = self
            .spans
            .iter()
            .map(|s| s.bbox.x + s.bbox.width)
            .fold(f32::NEG_INFINITY, f32::max);

        let page_width = max_x - min_x;

        // Build X-coordinate histogram to find vertical gaps
        let bins = 100;
        let bin_width = page_width / bins as f32;
        let mut histogram = vec![0; bins];

        for span in &self.spans {
            let start_bin = ((span.bbox.x - min_x) / bin_width) as usize;
            let end_bin = ((span.bbox.x + span.bbox.width - min_x) / bin_width) as usize;

            for i in start_bin..=end_bin.min(bins - 1) {
                histogram[i] += 1;
            }
        }

        // Find gaps (bins with zero or very low content)
        let avg_density: f32 = histogram.iter().sum::<i32>() as f32 / bins as f32;
        let gap_threshold = (avg_density * 0.2).max(1.0); // 20% of average or at least 1

        let mut gaps = vec![];
        let mut in_gap = false;
        let mut gap_start = 0;

        for (i, &count) in histogram.iter().enumerate() {
            if count as f32 <= gap_threshold {
                if !in_gap {
                    gap_start = i;
                    in_gap = true;
                }
            } else if in_gap {
                // End of gap - record if significant
                // Use 2% of page width OR absolute 15pt minimum (catches narrow column gutters)
                let gap_width = (i - gap_start) as f32 * bin_width;
                if gap_width > (page_width * 0.02).max(15.0) {
                    let gap_x = min_x + gap_start as f32 * bin_width;
                    gaps.push(gap_x);
                }
                in_gap = false;
            }
        }

        // No significant gaps found - single column
        if gaps.is_empty() {
            return vec![(min_x, max_x)];
        }

        // Build column boundaries from gaps
        let mut columns = vec![];
        let mut left = min_x;

        for gap_x in gaps {
            columns.push((left, gap_x));
            left = gap_x;
        }
        columns.push((left, max_x));

        log::debug!("Detected {} columns: {:?}", columns.len(), columns);

        columns
    }

    /// Sort spans by column-aware reading order.
    ///
    /// Process columns in the page's reading direction (right to left on a
    /// page of right-to-left script), and within each column, top-to-bottom.
    fn sort_spans_by_columns(&mut self, columns: &[(f32, f32)]) {
        // Assign each span to a column: the column of every span first, so
        // that each column's list is made at its size, not grown push by push.
        let column_of: Vec<usize> = self
            .spans
            .iter()
            .map(|span| {
                let span_center_x = span.bbox.x + span.bbox.width / 2.0;
                columns
                    .iter()
                    .position(|&(left, right)| span_center_x >= left && span_center_x <= right)
                    .unwrap_or(0) // Default to first column if not found
            })
            .collect();
        let mut counts = vec![0usize; columns.len()];
        for &col_idx in &column_of {
            counts[col_idx] += 1;
        }
        let mut column_spans: Vec<Vec<TextSpan>> =
            counts.into_iter().map(Vec::with_capacity).collect();
        for (span, col_idx) in self.spans.drain(..).zip(column_of) {
            column_spans[col_idx].push(span);
        }

        // Sort within each column (top-to-bottom, then left-to-right)
        for col_spans in &mut column_spans {
            col_spans.sort_by(|a, b| {
                let a_y_rounded = Self::baseline_y(a).round() as i32;
                let b_y_rounded = Self::baseline_y(b).round() as i32;

                match b_y_rounded.cmp(&a_y_rounded) {
                    std::cmp::Ordering::Equal => crate::utils::safe_float_cmp(a.bbox.x, b.bbox.x),
                    other => other,
                }
            });
        }

        // Reassemble: columns in the page's reading direction — right to left
        // on a page of right-to-left script, left to right otherwise.
        let rtl = crate::text::rtl_detector::is_rtl_dominant(
            column_spans.iter().flatten().map(|s| s.text.as_str()),
        );
        if rtl {
            column_spans.reverse();
        }
        for col_spans in column_spans {
            self.spans.extend(col_spans);
        }
    }

    /// Deduplicate overlapping text spans on the same line.
    ///
    /// Uses hybrid geometric + content-based deduplication:
    /// - Geometric check (same Y, X within a fraction of the span's per-glyph
    ///   advance) — catches identical positions
    /// - Content check (same text, same line Y, different X) — catches
    ///   duplicates across columns
    ///
    /// The geometric threshold is expressed as a fraction of the span's
    /// per-glyph width (bbox.width / char_count), capped by
    /// [`Self::DEDUP_OVERLAP_CAP_PT`] and scaled by
    /// [`Self::DEDUP_OVERLAP_RATIO`]. An absolute threshold would wrongly
    /// collapse legitimate single-glyph spans of adjacent narrow glyphs
    /// (`ll`, `rr`, `II`, `ii` at small font sizes) in PDFs that emit text
    /// glyph-by-glyph with kerning.
    /// Drop a run that another run repeats from the same origin.
    ///
    /// Two runs that begin at one point on one baseline are painted over each
    /// other, so at most one of them is legible. When the later run's text
    /// begins with the whole of the earlier one's, the earlier is that
    /// prefix painted a second time and carries nothing the later does not.
    ///
    /// Scoped tightly, because a repeated prefix is otherwise ordinary text:
    /// the two must share a baseline and an origin to within a fraction of a
    /// glyph, so `in` followed by `index` further along the line is untouched.
    fn drop_overprinted_prefix_spans(&mut self) {
        if self.spans.len() < 2 {
            return;
        }
        // A third of the shorter run's own advance, the same shape of bound
        // `deduplicate_overlapping_chars` uses on a glyph's advance.
        const ORIGIN_TOLERANCE_RATIO: f32 = 0.34;
        let mut drop = vec![false; self.spans.len()];
        for i in 0..self.spans.len() - 1 {
            let (a, b) = (&self.spans[i], &self.spans[i + 1]);
            if a.text.is_empty() || a.text.len() >= b.text.len() || !b.text.starts_with(&a.text) {
                continue;
            }
            if a.rotation_degrees != b.rotation_degrees || a.wmode != b.wmode {
                continue;
            }
            let em = a.font_size.max(b.font_size).max(1.0);
            // The baselines they were drawn on: `n` over and `n+1` under a
            // base may since have been moved onto one line.
            let drawn_y = |s: &TextSpan| s.bbox.y + s.snap_shift;
            let same_baseline = (drawn_y(a) - drawn_y(b)).abs() <= em * 0.1;
            let width = if a.bbox.width > 0.0 { a.bbox.width } else { em };
            let same_origin = (a.bbox.x - b.bbox.x).abs() <= width * ORIGIN_TOLERANCE_RATIO;
            if same_baseline && same_origin {
                drop[i] = true;
            }
        }
        if drop.iter().any(|d| *d) {
            let mut keep = drop.iter();
            self.spans.retain(|_| !*keep.next().unwrap_or(&false));
        }
    }

    fn deduplicate_overlapping_spans(&mut self) {
        if self.spans.is_empty() {
            return;
        }

        // Phase 0 (B7): same-text overlapping spans from stroke+fill render
        // passes. Maps (newspaper / poster) frequently draw every label
        // twice — once stroked for outline, once filled — and both passes
        // land at essentially the same CTM. Without this up-front filter,
        // the merge step later concatenates them into "EverestEverest" /
        // "CentralCentral". We bucket by lowercased text and compare each
        // new span's bbox against prior entries via IoU; any later span
        // whose bbox overlaps an earlier one by >= 70 % is dropped.
        self.dedup_stroke_fill_overlap();
        // A run whose characters are a guess, drawn over a line whose
        // characters are known, is a copy of that line, not more text.
        self.drop_guessed_copies_over_known_text();

        // A run that repeats, from the same origin, the text a following run
        // begins with. `deduplicate_overlapping_chars` has this rule at glyph
        // level — same character, same line, within a fraction of its advance
        // — and the span path never received it.
        //
        // A producer emits a word's first letter alone, returns to the line
        // origin with `0 0 TD`, and paints the whole word from that letter.
        // §9.4.2 makes `TD` behave as `tx ty Td`, and `Td` premultiplies the
        // line matrix by a translation, so `0 0` leaves it unchanged and the
        // pen is back where the letter was just drawn. Both glyphs land at one
        // x and only one of them is visible; the page reads `calibrator` and
        // we read `callibrator`.
        //
        // Five existing guards decline it: the two same-text phases below need
        // `span.text == prev_text` and `"librator" != "l"`;
        // `dedup_stroke_fill_overlap` declines a one-character span; and the
        // assembler's overlaid-pair guard needs a gap under `-3 em` where this
        // one is `-0.3 em`.
        self.drop_overprinted_prefix_spans();

        // Each run is decided while the texts are read where they are (the
        // last kept run by its index, the map keyed by the runs' own text),
        // and the kept runs are then moved out: no run's text is copied.
        let old_len = self.spans.len();
        let spans = std::mem::take(&mut self.spans);
        let mut keep = vec![false; old_len];
        let mut prev_y_rounded: Option<i32> = None;
        let mut prev_x: Option<f32> = None;
        let mut prev_text: Option<usize> = None;
        let mut prev_rotation: f32 = 0.0;
        // Two runs drawn from one origin in different directions are
        // different text, not one drawn twice.
        let same_direction = |a: f32, b: f32| {
            let d = (a - b).rem_euclid(360.0);
            d < 1.0 || d > 359.0
        };
        // Every place a given string has been kept, not merely the last one.
        //
        // One slot per string cannot see an overprint. A page that draws each
        // glyph twice — a grey pass and a black pass a fraction of a point
        // apart, the usual way of faking a bold — yields single-glyph spans, so
        // a title like `SICHERHEITS` stores `S` at its first position and then
        // overwrites it with the `S` at the end of the same word. The second
        // pass then compares its `S` against the wrong one and finds no
        // duplicate.
        const MAX_TRACKED_POSITIONS: usize = 32;
        let mut seen_content: std::collections::HashMap<&str, Vec<(f32, f32, f32)>> =
            std::collections::HashMap::new();

        let mut geometric_skips = 0;
        let mut content_skips = 0;
        let mut prev_y_exact: Option<f32> = None;
        // The baseline a run was painted on: of a base with the same figure
        // over and under it, both are put on its line, at one place.
        let drawn_y = |s: &TextSpan| s.bbox.y + s.snap_shift;

        for (index, span) in spans.iter().enumerate() {
            let y_rounded = span.bbox.y.round() as i32;
            let x = span.bbox.x;

            // PHASE 1: Geometric deduplication — require BOTH position AND text match
            // Two copies of one run lie on one baseline: within half the
            // run's size of it, so a line of small text set less than the
            // fixed distance below its neighbour is a line of its own.
            let size = span.font_size.abs().max(span.bbox.height.abs()).max(0.1);
            let line_reach = Self::DEDUP_SAME_LINE_PT.min(0.5 * size);
            let geometric_duplicate = if let (Some(prev_y), Some(prev_x_val), Some(prev_index)) =
                (prev_y_rounded, prev_x, prev_text)
            {
                let prev_txt = &spans[prev_index].text;
                // Threshold scales with the span's per-glyph advance so that
                // single-glyph narrow spans (`l`, `r`, `I`) are never wrongly
                // treated as overlapping with their legitimate neighbour.
                let char_count = span.text.chars().count().max(1) as f32;
                let per_glyph_width = (span.bbox.width / char_count).max(0.1);
                let threshold =
                    (per_glyph_width * Self::DEDUP_OVERLAP_RATIO).min(Self::DEDUP_OVERLAP_CAP_PT);
                y_rounded == prev_y
                    && prev_y_exact.is_some_and(|py: f32| (drawn_y(span) - py).abs() < line_reach)
                    && (x - prev_x_val).abs() < threshold
                    && span.text == *prev_txt
                    && same_direction(span.rotation_degrees, prev_rotation)
            } else {
                false
            };

            // PHASE 2: Content-based deduplication — require positions to OVERLAP
            //
            // Short runs are included. They were excluded because a five-byte
            // floor is a cheap stand-in for "this string is distinctive enough
            // that repeating it at one position means a duplicate", but it also
            // exempts every overprinted glyph, and PHASE 1 cannot cover them:
            // it compares against the immediately preceding span only, and the
            // sort that decides adjacency uses the same integer-rounded row key
            // that the overprint's sub-point offset straddles, so the two
            // copies are never neighbours — a page's whole grey pass is emitted
            // before its black pass begins.
            //
            // What replaces the floor for a short run is a tighter bar on
            // position: the same per-glyph advance PHASE 1 uses, so two
            // legitimate repeats of one letter — the `ll` in `callibrator`, an
            // `SS` — stand a full advance apart and are never confused with a
            // pair that differs by a fraction of one.
            let content_duplicate = {
                let char_count = span.text.chars().count().max(1) as f32;
                let per_glyph_width = (span.bbox.width / char_count).max(0.1);
                let x_bar = if span.text.chars().count() >= 5 {
                    5.0
                } else {
                    (per_glyph_width * Self::DEDUP_OVERLAP_RATIO).min(Self::DEDUP_OVERLAP_CAP_PT)
                };
                seen_content.get(span.text.as_str()).is_some_and(|seen| {
                    seen.iter().any(|(prev_x_val, prev_y_val, prev_rot)| {
                        (drawn_y(span) - prev_y_val).abs() < line_reach
                            && (span.bbox.x - prev_x_val).abs() < x_bar
                            && same_direction(span.rotation_degrees, *prev_rot)
                    })
                })
            };

            if geometric_duplicate {
                geometric_skips += 1;
            } else if content_duplicate {
                content_skips += 1;
            } else {
                prev_y_rounded = Some(y_rounded);
                prev_y_exact = Some(drawn_y(span));
                prev_x = Some(x);
                prev_text = Some(index);
                prev_rotation = span.rotation_degrees;

                // Track content for duplicate detection. Bounded, so a page
                // repeating one string thousands of times cannot grow this
                // without limit; the positions that matter for an overprint are
                // the recent ones.
                let at = seen_content.entry(span.text.as_str()).or_default();
                if at.len() < MAX_TRACKED_POSITIONS {
                    at.push((span.bbox.x, drawn_y(span), span.rotation_degrees));
                }
                keep[index] = true;
            }
        }
        drop(seen_content);
        let mut deduplicated = Vec::with_capacity(old_len - geometric_skips - content_skips);
        deduplicated.extend(
            spans
                .into_iter()
                .zip(keep)
                .filter_map(|(span, kept)| kept.then_some(span)),
        );

        log::debug!(
            "Deduplicated {} spans (geometric: {}, content: {}) ({} -> {} spans)",
            geometric_skips + content_skips,
            geometric_skips,
            content_skips,
            old_len,
            deduplicated.len()
        );

        self.spans = deduplicated;
    }

    /// Drops a run every glyph of which another run on its baseline already
    /// draws: the same character, at the same size, at the same place. A
    /// line drawn twice in different pieces (a copy set a word at a time over
    /// the line set whole) leaves runs whose texts differ, so the same-text
    /// pass above cannot pair them; compared glyph by glyph, each piece of
    /// the copy lies on glyphs of the whole line. The longer run is kept, and
    /// of two runs of the same glyphs the one drawn first.
    fn drop_runs_drawn_over_glyph_for_glyph(&mut self) {
        self.drop_runs_drawn_over_within(MAX_OVERDRAWN_GLYPH_STEPS);
    }

    /// [`Self::drop_runs_drawn_over_glyph_for_glyph`] in at most `most` comparisons.
    fn drop_runs_drawn_over_within(&mut self, most: usize) {
        if self.spans.len() < 2 {
            return;
        }
        // Each run's glyphs as (character, baseline x origin), built only for
        // a run that has another on its line to be compared with: a page of
        // lines apart keeps no list for any (they were ~a quarter of the
        // heap at a long stream's peak). The characters are the text's, so
        // whether a run has ink is read from its text.
        let glyphs: Vec<std::cell::OnceCell<Vec<(char, f32)>>> = (0..self.spans.len())
            .map(|_| std::cell::OnceCell::new())
            .collect();
        let glyphs_of = |i: usize| -> &Vec<(char, f32)> {
            glyphs[i].get_or_init(|| {
                crate::work::add(crate::work::Work::GlyphListsBuilt, 1);
                span_glyph_origins(&self.spans[i])
            })
        };
        // Runs by baseline band, so a run is compared only with those on its
        // line: a band of half the size, and the neighbouring bands.
        let band = |s: &TextSpan| -> i64 {
            let h = (s.font_size.abs() * 0.5).max(0.5);
            let b = (s.bbox.y / h).floor();
            if b.is_finite() {
                (b as i64).clamp(-(1 << 40), 1 << 40)
            } else {
                0
            }
        };
        let mut by_band: std::collections::BTreeMap<i64, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (i, s) in self.spans.iter().enumerate() {
            if s.text.chars().any(|c| !c.is_whitespace()) {
                by_band.entry(band(s)).or_default().push(i);
            }
        }
        // What most pairs are told apart by, side by side: thousands of runs in one place
        // are compared with each other.
        struct Looks {
            left: f32,
            right: f32,
            baseline: f32,
            size: f32,
            inked: usize,
            /// A bit for each inked character, which some characters share.
            characters: u64,
        }
        let looks: Vec<Looks> = self
            .spans
            .iter()
            .map(|s| Looks {
                left: s.bbox.x,
                right: s.bbox.x + s.bbox.width,
                baseline: s.bbox.y,
                size: s.font_size.abs(),
                inked: s.text.chars().filter(|c| !c.is_whitespace()).count(),
                characters: s
                    .text
                    .chars()
                    .filter(|c| !c.is_whitespace())
                    .fold(0, |bits, c| bits | 1 << (c as u32 % 64)),
            })
            .collect();
        let steps = std::cell::Cell::new(0usize);
        let mut drop = vec![false; self.spans.len()];
        for (i, b) in self.spans.iter().enumerate() {
            if steps.get() > most {
                break;
            }
            let key = band(b);
            // Alone on its line (no other inked run in its band or the
            // neighbouring ones): nothing can cover it.
            let has_neighbour = (key - 1..=key + 1)
                .filter_map(|k| by_band.get(&k))
                .flatten()
                .any(|&j| j != i);
            if !has_neighbour {
                continue;
            }
            let inked: Vec<(char, f32)> = glyphs_of(i)
                .iter()
                .copied()
                .filter(|&(c, _)| !c.is_whitespace())
                .collect();
            if inked.is_empty() {
                continue;
            }
            let size = b.font_size.abs().max(0.5);
            let tol = 0.15 * size;
            let covered_by = |j: usize| -> bool {
                steps.set(steps.get() + 1);
                let (a, own) = (&looks[j], &looks[i]);
                if j == i
                    || (a.size - size).abs() > 0.05 * size
                    || (a.baseline - own.baseline).abs() > 0.1 * size
                    || a.left > own.left + tol
                    || a.right < own.right - tol
                    // The longer run stays; of two equal ones, the first drawn.
                    || a.inked < own.inked
                    || (a.inked == own.inked && j > i)
                    || own.characters & !a.characters != 0
                    || drop[j]
                    || !self.spans[j].advances_like(b)
                {
                    return false;
                }
                let theirs = glyphs_of(j);
                // Most often the next glyph is drawn over the next one.
                let mut next = 0;
                inked.iter().all(|&(c, x)| {
                    let is_same = |k: usize| {
                        let (d, y) = theirs[k];
                        // Within a quarter of the glyph's own advance: a
                        // glyph drawn again lies on itself, while the next
                        // dot of a leader is a whole advance away.
                        let adv = theirs.get(k + 1).map_or(4.0 * tol, |&(_, n)| (n - y).abs());
                        d == c && (x - y).abs() <= tol.min(0.25 * adv)
                    };
                    let looked_at = std::cell::Cell::new(0);
                    let same = (next..theirs.len()).chain(0..next).find(|&k| {
                        looked_at.set(looked_at.get() + 1);
                        is_same(k)
                    });
                    next = same.map_or(0, |k| k + 1);
                    // Reaching another run's glyphs costs more than comparing one.
                    steps.set(steps.get() + 8 + looked_at.get());
                    same.is_some() && steps.get() <= most
                })
            };
            let found = (key - 1..=key + 1)
                .filter_map(|k| by_band.get(&k))
                .flatten()
                .any(|&j| covered_by(j));
            if found {
                drop[i] = true;
            }
        }
        if steps.get() > most {
            crate::extractors::warnings::push_global_warning(
                crate::extractors::warnings::Warning {
                    category: crate::extractors::warnings::WarningCategory::Layout,
                    page: None,
                    message: format!(
                        "too many runs of text are drawn in one place: after {most} comparisons, \
                         runs drawn over others of the same glyphs are kept"
                    ),
                    spec_section: None,
                },
            );
        }
        if drop.iter().any(|&d| d) {
            let mut k = 0;
            self.spans.retain(|_| {
                k += 1;
                !drop[k - 1]
            });
        }
    }

    /// Drop each run whose font read its codes by guess (an Identity
    /// composite font nothing identifies: no /ToUnicode, no font program,
    /// its CIDs taken as Unicode code points) when it lies over a run whose
    /// characters are known: a placed copy of the page's own text, drawn
    /// in glyph ids. §9.10.2 gives such codes no Unicode value; the
    /// code-point reading is kept only where it is the page's only reading
    /// of that place.
    fn drop_guessed_copies_over_known_text(&mut self) {
        let guessed = |sp: &TextSpan, fonts: &[Option<Arc<FontInfo>>]| {
            fonts
                .get(sp.sequence)
                .and_then(Option::as_ref)
                .is_some_and(|f| f.cid_unicode_guessed.get().is_some())
        };
        if !self.spans.iter().any(|sp| guessed(sp, &self.span_fonts)) {
            return;
        }
        // Known runs bucketed by the grid cells their boxes cover, so each
        // guessed run looks only at runs near it.
        const GUESSED_COPY_CELL: f32 = 32.0;
        let cell = |v: f32| (v / GUESSED_COPY_CELL).floor() as i32;
        let mut grid: std::collections::HashMap<(i32, i32), Vec<usize>> =
            std::collections::HashMap::new();
        for (k, sp) in self.spans.iter().enumerate() {
            if guessed(sp, &self.span_fonts) || sp.text.trim().is_empty() {
                continue;
            }
            let b = sp.page_bbox();
            if !(b.x.is_finite() && b.y.is_finite() && b.width.is_finite() && b.height.is_finite())
                || b.width < 0.0
                || b.height < 0.0
            {
                continue;
            }
            let (x0, x1, y0, y1) =
                (cell(b.x), cell(b.x + b.width), cell(b.y), cell(b.y + b.height));
            // A box over more than 256 cells (some 512 points square) is no
            // line of text, and would cost the grid its size. Each side is
            // bounded first, so the product cannot overflow.
            let (dx, dy) = (i64::from(x1) - i64::from(x0) + 1, i64::from(y1) - i64::from(y0) + 1);
            if dx > 256 || dy > 256 || dx * dy > 256 {
                continue;
            }
            for gx in x0..=x1 {
                for gy in y0..=y1 {
                    grid.entry((gx, gy)).or_default().push(k);
                }
            }
        }
        let mut drop = vec![false; self.spans.len()];
        for (k, sp) in self.spans.iter().enumerate() {
            if !guessed(sp, &self.span_fonts) || sp.text.trim().is_empty() {
                continue;
            }
            let b = sp.page_bbox();
            let (cx, cy) = (cell(b.x + b.width * 0.5), cell(b.y + b.height * 0.5));
            drop[k] = grid.get(&(cx, cy)).is_some_and(|near| {
                near.iter().any(|&o| {
                    let other = &self.spans[o];
                    // One turn to within half a degree: a matrix product rounds.
                    // Measured around the circle, so a half turn and a run a
                    // hair short of it (180 and -179.9) are one turn.
                    let apart = (other.rotation_degrees - sp.rotation_degrees).rem_euclid(360.0);
                    apart.min(360.0 - apart) < 0.5 && lies_mostly_inside(&b, &other.page_bbox())
                })
            });
        }
        if drop.iter().any(|&d| d) {
            let mut k = 0;
            self.spans.retain(|_| {
                k += 1;
                !drop[k - 1]
            });
        }
    }

    /// Drop same-text spans whose bounding boxes overlap heavily with an
    /// earlier span. This is the canonical stroke+fill pattern on maps,
    /// posters, and marketing materials: a label is drawn twice (once
    /// stroked for the outline, once filled for the glyph) at identical
    /// positions. Both passes surface as distinct spans; without this
    /// filter the downstream merge pass concatenates them.
    ///
    /// Boxes overlap that heavily only when they are of about one size and stand
    /// at about one place, so a span is compared with those of its text whose
    /// size and centre are near its own ([`OverlapCell`]). The text is compared
    /// itself: two labels are not taken for one by their hash.
    fn dedup_stroke_fill_overlap(&mut self) {
        use super::overlap::{hash_ignoring_ascii_case, overlap_share, OverlapCell};
        use crate::fonts::int_hash::IntHashBuilder;
        use std::collections::HashMap;

        if self.spans.len() < 2 {
            return;
        }
        let old_len = self.spans.len();
        let spans = std::mem::take(&mut self.spans);
        let hasher = IntHashBuilder::default();
        let mut seen: HashMap<(u64, OverlapCell), Vec<usize>, IntHashBuilder> = HashMap::default();
        let mut kept: Vec<TextSpan> = Vec::with_capacity(old_len);
        let mut skipped = 0usize;
        for span in spans {
            let trimmed = span.text.trim();
            if trimmed.chars().count() < 2 {
                kept.push(span);
                continue;
            }
            let text_hash = hash_ignoring_ascii_case(&hasher, trimmed);
            // Compare where runs sit on the page, not their run-frame boxes:
            // §9.4.4 turns a run's advance and height with its text matrix, so
            // a quarter-turned run is tall and one line wide, and two
            // neighbouring rotated rows laid along x would overlap as one
            // label drawn twice. And where they were drawn: a figure over a
            // base and the same under it may since stand on one line.
            let drawn = |s: &TextSpan| {
                let mut b = s.page_bbox();
                b.y += s.snap_shift;
                b
            };
            let b = drawn(&span);
            let rotation = span.rotation_degrees;
            let Some(cell) = OverlapCell::of(&b, rotation) else {
                // An empty box overlaps nothing.
                kept.push(span);
                continue;
            };
            let is_dup = OverlapCell::near(&b, rotation)
                .filter_map(|near| seen.get(&(text_hash, near)))
                .flatten()
                .any(|&k| {
                    let earlier = &kept[k];
                    earlier.text.trim().eq_ignore_ascii_case(trimmed)
                        && earlier.rotation_degrees == rotation
                        && overlap_share(&b, &drawn(earlier)) >= OverlapCell::SHARE
                });
            if is_dup {
                skipped += 1;
            } else {
                seen.entry((text_hash, cell)).or_default().push(kept.len());
                kept.push(span);
            }
        }
        if skipped > 0 {
            log::debug!("Stroke+fill dedup: dropped {skipped} duplicate spans of {old_len}");
        }
        self.spans = kept;
    }

    /// Merge adjacent text spans on the same line to reconstruct complete words.
    ///
    /// PDF content streams often break words into multiple Tj operators for precise
    /// kerning/positioning. This causes word fragmentation like "Intr oduction" instead
    /// of "Introduction". We merge spans that are:
    /// - On the same line (Y coordinates within 1pt)
    /// - Very close horizontally (gap < 3pt, approximately average char width)
    ///
    /// Mark spans whose RTL glyphs were drawn **right-to-left** — the producer
    /// stored the text in LOGICAL order and positioned each glyph individually at
    /// decreasing x (ISO 32000-1 §14.8.2.3.3 method 1). Such spans' characters are
    /// already logical and must NOT be character-reversed by the structure-path
    /// `push_span_text_bidi`. VISUAL storage (glyphs drawn left-to-right) is never
    /// marked, so it keeps the default character-reversal and stays byte-identical.
    ///
    /// MUST run on the raw stream order (right after the content stream is parsed),
    /// before `sort_spans_by_reading_order`, which reorders the spans into
    /// left-to-right and erases the draw direction.
    ///
    /// The draw direction is the only signal that separates logical-stored RTL
    /// from visual-stored RTL when both use base-form characters with no Arabic
    /// presentation forms and no `/ReversedChars` (the two are otherwise
    /// indistinguishable yet need opposite treatment).
    fn detect_rtl_draw_direction(&mut self) {
        use crate::text::rtl_detector::is_rtl_text;
        fn is_rtl_span(s: &TextSpan) -> bool {
            let mut rtl = false;
            for c in s.text.chars() {
                if crate::text::bidi::is_strong_ltr(c) {
                    return false;
                }
                if is_rtl_text(c as u32) {
                    rtl = true;
                }
            }
            rtl
        }
        let n = self.spans.len();
        // Index of the previous RTL span in stream order; a pure-whitespace span
        // between two RTL glyphs (a word break) does not break the run.
        let mut prev: Option<usize> = None;
        for i in 0..n {
            if self.spans[i].text.chars().all(char::is_whitespace) {
                continue;
            }
            if !is_rtl_span(&self.spans[i]) {
                prev = None;
                continue;
            }
            if let Some(p) = prev {
                let same_line = (self.spans[i].bbox.y - self.spans[p].bbox.y).abs()
                    < self.spans[p].font_size.max(1.0) * 0.6;
                // The incoming glyph sits to the LEFT of the previous one on the
                // same baseline ⇒ right-to-left placement ⇒ logical storage.
                if same_line && self.spans[i].bbox.x < self.spans[p].bbox.x - 0.5 {
                    self.spans[i].rtl_draw_logical = true;
                    self.spans[p].rtl_draw_logical = true;
                }
            }
            prev = Some(i);
        }
    }

    /// The tracking of each letter-spaced line, indexed to `spans`: a line
    /// of three gaps or more whose every run is a single glyph — a code
    /// listing or a text layer that places each glyph on its own, on a pitch
    /// wider than the glyphs — and most of whose gaps are at that pitch has
    /// its smallest gap as its tracking, if that is no more than 0.4 em. Such a line sets that room after every glyph
    /// whatever the font or script, so it is no word gap however it compares
    /// with the font's space; a word gap is clearly wider
    /// (`LETTER_SPACED_WORD_GAP_RATIO`), as poppler decides for a line of
    /// one-character words. Other lines get `None`.
    fn letter_spaced_line_tracking(spans: &[TextSpan]) -> Vec<Option<f32>> {
        let n = spans.len();
        let mut out = vec![None; n];
        let mut i = 0;
        while i < n {
            let mut j = i;
            while j + 1 < n && (spans[j].bbox.y - spans[j + 1].bbox.y).abs() < 1.0 {
                j += 1;
            }
            let glyphs: Vec<usize> = (i..=j)
                .filter(|&k| !spans[k].text.trim().is_empty())
                .collect();
            // Four runs at least, each a single grapheme: a second grapheme is
            // asked for, not every one counted.
            let single = glyphs.len() >= 4
                && glyphs.iter().all(|&k| {
                    use unicode_segmentation::UnicodeSegmentation;
                    let mut graphemes = spans[k].text.trim().graphemes(true);
                    graphemes.next();
                    graphemes.next().is_none()
                });
            if single {
                let gaps: Vec<f32> = glyphs
                    .windows(2)
                    .map(|w| spans[w[1]].bbox.x - (spans[w[0]].bbox.x + spans[w[0]].bbox.width))
                    .collect();
                let tracking = gaps
                    .iter()
                    .copied()
                    .filter(|&g| g > 0.0)
                    .fold(f32::INFINITY, f32::min);
                // A pitch, not marks scattered along a baseline: most gaps
                // are the tracking.
                let at_pitch = gaps
                    .iter()
                    .filter(|&&g| g > 0.0 && g <= tracking * LETTER_SPACED_WORD_GAP_RATIO)
                    .count();
                // Letter-spacing, not cells: glyphs set further apart are a
                // row of one-character cells.
                let fs = glyphs
                    .iter()
                    .map(|&k| spans[k].font_size)
                    .fold(0.0f32, f32::max)
                    .max(1.0);
                if tracking.is_finite()
                    && tracking <= fs * LETTER_SPACED_MAX_TRACKING_EM
                    && at_pitch * 2 > gaps.len()
                {
                    for slot in out.iter_mut().take(j + 1).skip(i) {
                        *slot = Some(tracking);
                    }
                }
            }
            i = j + 1;
        }
        out
    }

    /// Whether each span's line draws any white space, indexed to `spans`: a
    /// line of consecutive spans on one baseline whose text holds no space
    /// glyph sets its words apart by position alone. A space the extractor
    /// made for a wide `TJ` offset is no glyph the line draws: a line set
    /// with `TJ` offsets sets its narrower word gaps by position too.
    fn lines_drawing_white_space(spans: &[TextSpan]) -> Vec<bool> {
        let n = spans.len();
        let mut out = vec![true; n];
        let mut i = 0;
        while i < n {
            let mut j = i;
            while j + 1 < n && (spans[j].bbox.y - spans[j + 1].bbox.y).abs() < 1.0 {
                j += 1;
            }
            let draws = spans[i..=j]
                .iter()
                .any(|s| !s.offset_semantic && s.text.chars().any(char::is_whitespace));
            for slot in out.iter_mut().take(j + 1).skip(i) {
                *slot = draws;
            }
            i = j + 1;
        }
        out
    }

    /// Per-line bimodal word-gap thresholds for the narrow-space rescue.
    ///
    /// The fixed intra-word kerning guard in `should_insert_space`
    /// (0.75× the space-glyph advance) suppresses genuine but *narrow* word
    /// gaps on condensed/tracked lines — a bold heading or a running footer
    /// typeset with NO space glyph, whose inter-word gaps are ~0.18 em, just
    /// under the guard. A fixed magnitude cannot separate a 0.18 em word gap
    /// from ~0.15 em intra-word kerning. But within one line the intra-word
    /// glyph gaps cluster near zero (tight/slightly-overlapping side-bearings)
    /// while the inter-word gaps form a distinct larger cluster: a clean
    /// bimodal split that pins the word boundary *regardless of absolute
    /// magnitude*.
    ///
    /// This walks the content-order span list, groups it into baseline runs,
    /// and for each run whose inter-span gaps are clearly bimodal returns the
    /// gap value separating the two clusters (indexed per span). Spans on
    /// unimodal or too-short lines get `None` and keep the default guard. The
    /// merge loop uses a returned threshold only to *rescue* a suppressed word
    /// gap — it never removes a space the default logic already inserts.
    /// On a line that draws a space glyph it reads only gaps of half the
    /// font's space or more (`narrow_gap_rescue_applies`): a narrower gap
    /// there is tracking.
    fn bimodal_line_gap_thresholds(spans: &[TextSpan]) -> Vec<Option<f32>> {
        let n = spans.len();
        let mut out = vec![None; n];
        let mut i = 0;
        while i < n {
            // Extend a run of consecutive same-baseline spans.
            let mut j = i;
            while j + 1 < n && (spans[j].bbox.y - spans[j + 1].bbox.y).abs() < 1.0 {
                j += 1;
            }
            if j > i {
                let fs = spans[i..=j]
                    .iter()
                    .map(|s| s.font_size)
                    .fold(0.0f32, f32::max)
                    .max(1.0);
                // ALL consecutive gaps (intra-word gaps are near-zero or
                // slightly negative, so they must be kept, not filtered) — but
                // ONLY between glyphs sharing a baseline. A super/subscript sits
                // at a baseline shift (~0.15 em) and its horizontal gap to the
                // base is the same ~0.10 em magnitude as a condensed footer's
                // word gap; including it would let the narrow-gap rescue split a
                // math subscript from its variable (`λᵢ` → `λ i`), which the
                // advance-aware extractors correctly do NOT do. Excluding
                // baseline-shifted pairs keeps the footer word gap (same
                // baseline) while leaving dense math untouched.
                let gaps: Vec<f32> = (i..j)
                    .filter(|&k| (spans[k].bbox.y - spans[k + 1].bbox.y).abs() < fs * 0.04)
                    .map(|k| spans[k + 1].bbox.x - (spans[k].bbox.x + spans[k].bbox.width))
                    .collect();
                if let Some(split) = Self::bimodal_gap_split(&gaps, fs) {
                    for slot in out.iter_mut().take(j + 1).skip(i) {
                        *slot = Some(split);
                    }
                }
            }
            i = j + 1;
        }
        out
    }

    /// Given the consecutive inter-span gaps of one baseline run, return the
    /// threshold separating an intra-word cluster from an inter-word cluster
    /// when the distribution is clearly bimodal, else `None`. `fs` is the
    /// run's font size; all bounds are expressed as em fractions so headings
    /// and body calibrate independently.
    fn bimodal_gap_split(gaps: &[f32], fs: f32) -> Option<f32> {
        // A malformed run's width may not be a number (an infinite advance times
        // a zero scale): such a gap says nothing about spacing.
        let mut sorted: Vec<f32> = gaps.iter().copied().filter(|g| g.is_finite()).collect();
        if sorted.len() < 3 {
            return None;
        }
        sorted.sort_by(f32::total_cmp);
        // Return the LOWEST cluster border, not the widest jump: walking the
        // sorted gaps from the bottom, the first jump that leaves the intra-word
        // cluster for a real word gap. A qualifying border needs
        //   * an intra-word-sized low side (< 0.10 em — kerning, tight
        //     side-bearings, or overlap),
        //   * a high side that is a real (if narrow) word gap (>= 0.09 em) —
        //     reaching the ~0.10 em gaps of condensed running footers that
        //     pymupdf/pdfplumber's fixed thresholds miss (an explicit positive
        //     advance IS a word-boundary signal, ISO 32000-1 §9.4.4), and
        //   * a real separation between them (>= 0.08 em), not a smooth spread.
        // Taking the LOWEST such border handles a *multi-level* condensed line —
        // tight intra-word gaps, a narrow ~0.10 em word gap, AND a wide real
        // space glyph — splitting at every level above intra-word, matching the
        // advance-aware extractors (pdfminer, poppler). A single-word line (all
        // gaps low) yields no qualifying border and returns None. The caller
        // feeds only SAME-BASELINE gaps, so a math subscript gap of the same
        // magnitude (which sits at a baseline shift) never enters this
        // distribution and is not split.
        for w in sorted.windows(2) {
            let (lo, hi) = (w[0], w[1]);
            if lo < fs * 0.10 && hi >= fs * 0.09 && (hi - lo) >= fs * 0.08 {
                return Some((lo + hi) * 0.5);
            }
        }
        None
    }

    /// Whether the narrow-gap rescue may read a gap the kerning guard took
    /// for kerning as a word space (`bimodal_line_gap_thresholds`).
    ///
    /// On a line that draws no space glyph, the line sets its words apart by
    /// position alone, and its gaps are the only evidence. A line that draws
    /// a space glyph may still set some words apart by position, and there a
    /// gap of at least half the font's space (the geometric word threshold,
    /// ISO 32000-1:2008 §9.4.4 metrics) is still read; a narrower one is
    /// tracking — a justified line's letter spacing, seen where a vowel from
    /// another font subset breaks a word into runs. Not on a page of reversed characters (that guard owns its
    /// spaces), not across a change of baseline, and not where another
    /// glyph's ink sits in the gap (a script between a symbol and the next);
    /// `ink_in_gap` is asked last, as it is the costly test.
    fn narrow_gap_rescue_applies(
        source: SpaceSource,
        line_draws_space: bool,
        under_half_a_space: bool,
        reversed_chars: bool,
        same_baseline: bool,
        ink_in_gap: impl FnOnce() -> bool,
    ) -> bool {
        source == SpaceSource::IntraWordKerning
            && !(line_draws_space && under_half_a_space)
            && !reversed_chars
            && same_baseline
            && !ink_in_gap()
    }

    /// The runs `spans` were painted in, where one covers another.
    pub(crate) fn painted_layers<S: std::borrow::Borrow<TextSpan>>(
        spans: &[S],
    ) -> Option<crate::layout::overdrawn::Layers> {
        let pieces: Vec<crate::layout::overdrawn::Piece> = spans
            .iter()
            .map(std::borrow::Borrow::borrow)
            .map(|s| {
                // Where it was painted: a reading pass puts a superscript and
                // the subscript under it on one row, and there they would
                // stand over each other.
                let mut bbox = match s.drawn_parts.as_slice() {
                    [] => s.drawn_part_of_self().rect,
                    _ => s.bbox,
                };
                if s.rotation_degrees != 0.0 || s.wmode != 0 {
                    bbox.width = 0.0;
                }
                // Spaces paint nothing: a run set over to its place by them
                // stands over nothing on the way there.
                let (before, after) = s.advance_of_outer_spaces();
                bbox.x += before;
                bbox.width = (bbox.width - before - after).max(0.0);
                crate::layout::overdrawn::Piece {
                    bbox,
                    sequence: s.sequence,
                    size: s.font_size,
                    text: &s.text,
                    parts: &s.drawn_parts,
                }
            })
            .collect();
        crate::layout::overdrawn::of_page(&pieces)
    }

    /// Fill `trailing_spacing` from the page's spacing records.
    fn note_trailing_spacing(&mut self) {
        self.trailing_spacing.clear();
        // Few runs end in spacing, and most pages have none.
        let ending_in_spacing: HashMap<usize, &[f32]> = self
            .spacing_records
            .iter()
            .filter(|r| r.extras.last().is_some_and(|&e| e > 0.0))
            .map(|r| (r.sequence, r.extras.as_slice()))
            .collect();
        if ending_in_spacing.is_empty() {
            return;
        }
        for span in &self.spans {
            let Some(&extras) = ending_in_spacing.get(&span.sequence) else {
                continue;
            };
            let trailing = TrailingSpacing::of(&span.text, extras, span.font_size);
            if extras.len() == span.char_widths.len() && !trailing.is_none() {
                self.trailing_spacing
                    .insert(span.sequence, NotedSpacing::of_a_run(extras.len(), trailing));
            }
        }
    }

    /// The spacing `noted` for the run `span` was made of. Of the pieces of a
    /// run that was cut only the last has a note, that of its own characters.
    fn spacing_after(noted: &HashMap<usize, NotedSpacing>, span: &TextSpan) -> TrailingSpacing {
        noted
            .get(&span.sequence)
            .map(|note| note.after(span))
            .unwrap_or_default()
    }

    /// This matches the behavior of industry-standard PDF tools.
    fn merge_adjacent_spans(&mut self) {
        let trailing_spacing = std::mem::take(&mut self.trailing_spacing);
        // The page's direction: a right-to-left line holding a word of
        // another direction is put in reading order only on a page that
        // reads right to left.
        let page_rtl =
            crate::text::bidi::page_reads_right_to_left(self.spans.iter().map(|s| s.text.as_str()));
        if self.spans.is_empty() {
            return;
        }

        // Take ownership of spans to avoid cloning during iteration
        let old_len = self.spans.len();
        let mut spans = std::mem::take(&mut self.spans);
        // Text painted over text of its line is read whole, after the text
        // it covers, and is no part of the words it stands among.
        let mut parted = Vec::new();
        if let Some(layers) = Self::painted_layers(&spans) {
            let order = layers.order();
            parted = std::iter::once(false)
                .chain(order.windows(2).map(|w| layers.part(w[0], w[1])))
                .collect();
            let mut given: Vec<Option<TextSpan>> = spans.into_iter().map(Some).collect();
            spans = order.iter().filter_map(|&k| given[k].take()).collect();
        }
        // Geometry of every drawn (non-whitespace) glyph run, captured
        // before the fold consumes the list. The decimal-merge branch below
        // needs it: a separator glyph between two digit runs — the comma of
        // a subscript index pair like `P_{1,0}` — is often drawn elsewhere
        // in the content stream, so the fold sees the digits as adjacent
        // and only a geometric test over ALL runs can spot the ink sitting
        // in the gap.
        let ink_boxes: Vec<Rect> = spans
            .iter()
            .filter(|s| !s.text.trim().is_empty())
            .map(|s| s.bbox)
            .collect();
        let ink_index = InkIndex::new(&ink_boxes);
        // M2: per-line bimodal word-gap thresholds, indexed to `spans`,
        // used below to rescue a narrow word gap the fixed kerning guard
        // suppressed. Computed before the fold consumes the list.
        let line_thresholds = Self::bimodal_line_gap_thresholds(&spans);
        let line_tracking = Self::letter_spaced_line_tracking(&spans);
        let line_draws_space = Self::lines_drawing_white_space(&spans);
        // The run texts are kept aside only to re-join a right-to-left line
        // (`rejoin_rtl_pieces`), which leaves a line without a right-to-left
        // letter as it is: a page without one keeps none.
        let keep_pieces = spans.iter().any(|s| {
            s.text.chars().any(|c| {
                crate::text::rtl_detector::is_rtl_text(c as u32)
                    || crate::text::bidi::is_strong_rtl(c)
            })
        });
        // Not sized for every run: merging folds runs into far fewer spans,
        // and a list reserved for all of them leaves that room behind in the
        // allocator even once it is shrunk (every page's list is held at once
        // by the document-wide pass). Grown as spans are kept instead.
        let mut merged = Vec::new();
        let mut current_span: Option<TextSpan> = None;
        // What is known of `current_span`'s text and widths as it grows.
        let mut run = GrowingRun::of("");
        // The runs `current_span` was merged from, in x order, so a
        // right-to-left line can be re-joined in reading order when it is
        // complete (see `rejoin_rtl_pieces`).
        let mut pieces: Vec<String> = Vec::new();

        // The content-stream order of the run iterated last: the last part
        // of the current run.
        let mut previous_sequence: Option<usize> = None;
        // The spacing after the current run's last glyph.
        let mut trailing = TrailingSpacing::default();
        // For each span, where the next inked span after it starts: a blank's
        // box is a quarter em plus the word spacing wide, not the `TJ` move
        // it stands for, so its extent is cut short where the next ink begins
        // (never widened past its box).
        let mut next_ink_x = vec![f32::INFINITY; spans.len()];
        let mut ahead = f32::INFINITY;
        for (k, s) in spans.iter().enumerate().rev() {
            next_ink_x[k] = ahead;
            if !s.text.trim().is_empty() {
                ahead = s.bbox.x;
            }
        }
        for (span_idx, span) in spans.into_iter().enumerate() {
            // Drawn by the next show operation after the current run's last
            // part (or split from the same one).
            let drawn_next =
                previous_sequence.is_none_or(|p| span.sequence >= p && span.sequence - p <= 1);
            previous_sequence = Some(span.sequence);
            let current_trailing =
                std::mem::replace(&mut trailing, Self::spacing_after(&trailing_spacing, &span));
            if current_span.is_none() {
                // First span — move, no clone needed
                pieces.clear();
                if keep_pieces {
                    #[cfg(test)]
                    piece_probe::kept();
                    pieces.push(span.text.clone());
                }
                run = GrowingRun::of(&span.text);
                current_span = Some(span);
                continue;
            }

            // Take ownership of current to avoid borrow checker issues.
            // Safety: checked is_none() above which continues, so this is always Some.
            let mut current = match current_span.take() {
                Some(s) => s,
                None => {
                    pieces.clear();
                    if keep_pieces {
                        #[cfg(test)]
                        piece_probe::kept();
                        pieces.push(span.text.clone());
                    }
                    run = GrowingRun::of(&span.text);
                    current_span = Some(span);
                    continue;
                },
            };

            // Spans drawn under different writing modes must never merge,
            // even when their baselines coincide. A horizontal (`wmode=0`)
            // span advances along x; a vertical (`wmode=1`) span advances
            // along y. The text-level merge semantics (same word, same line,
            // gap small enough to glue) all assume a single advance axis,
            // and the bbox-extension at the end of the merge branch grows
            // a horizontal bbox even if the right-hand side was a vertical
            // column. Fold per-span wmode into the line-equality test
            // up-front so all downstream merge variants (same-font,
            // cross-font glue, small-caps, decimal-merge) inherit the
            // gate. Without this, `BT 100 700 Td /F1 12 Tf (A) Tj
            // /F2 12 Tf (B) Tj ET` with F1 horizontal + F2 vertical glues
            // the two glyphs into a single horizontal span and clobbers
            // the wmode metadata for the vertical glyph.
            let wmode_compatible = current.wmode == span.wmode;
            // ±90°-rotated runs (text matrix rotation, not wmode) advance
            // along Y with their line axis on X, so the portrait same-line
            // test below reads PERPENDICULAR geometry for them: two runs
            // from adjacent rotated lines share a baseline-Y and sit a
            // word-gap apart in X, which glued words from different lines
            // of a rotated table into one span ("row" + "row" → "row row",
            //). Runs in a rotated frame never merge here; each
            // stays per-literal and the rotated-frame reading order and
            // word assembly handle them downstream.
            // "Never merge here" per the comment above means exactly that —
            // any non-zero rotation on either side stays per-literal, not
            // just the ±90° (vertical-quadrant) case. A 180°-rotated run
            // previously slipped through this gate (only ±90° was checked),
            // letting two upside-down lines' runs glue together under the
            // portrait same-line test below even though 180° text advances
            // in the opposite X direction.
            let rotation_compatible =
                current.rotation_degrees == 0.0 && span.rotation_degrees == 0.0;
            let y_diff = (span.bbox.y - current.bbox.y).abs();
            let same_line = y_diff < 1.0
                && wmode_compatible
                && rotation_compatible
                && !parted.get(span_idx).copied().unwrap_or(false);

            // Gap between end of current span and start of next span
            let mut current_end_x = current.bbox.x + current.bbox.width;
            let mut gap = span.bbox.x - current_end_x;
            // A run set back inside the spacing after the last glyph is as far
            // from that glyph as it was placed; one drawn elsewhere, or on
            // another line, leaves a run that ends at its last glyph.
            let from_glyph = current_trailing.gap_from_the_glyph(gap, current.font_size);
            let at_the_pen = same_line && TrailingSpacing::is_at_the_pen(gap, current.font_size);
            if same_line && from_glyph.is_some() {
                current_trailing.trim(&mut current);
                run.last_width_changed(current.char_widths.len());
                current_end_x = current.bbox.x + current.bbox.width;
                gap = span.bbox.x - current_end_x;
            }
            // Fallback-width correction: When the previous
            // span's font has no explicit `/Widths` array, every glyph in
            // that span reports the 500/550/600-thousandths-of-em fallback
            // from `FontInfo::new`. For proportional Latin fonts whose
            // real glyphs are narrower than that fallback (`SR` in the
            // NASA Apollo report is a concrete example), the span's
            // `bbox.width` is systematically inflated and `current_end_x`
            // overshoots the actual end of the rendered text — often by
            // enough to swallow the real inter-word gap entirely, turning
            // the visible word boundary into a negative `gap` value
            // tripping merge logic that then glues the words without a
            // space.
            //
            // `space_gap` is a corrected gap value used ONLY for the
            // space-insertion decision below. The original `gap` is left
            // unchanged so the merge-vs-column decision, the decimal-merge
            // heuristic, and any downstream branch that reasons about the
            // actual bbox layout still see the real layout and don't
            // suddenly reclassify legitimate adjacent words as column
            // boundaries. In other words: the merge still happens exactly
            // as before on fallback-width fonts, but once we're inside the
            // merge branch we consult a more honest gap to decide whether
            // a space is warranted.
            let reliable_widths = self
                .fonts
                .get(&current.font_name)
                .map(|f| f.advances_are_exact_given(|| run.all_listed))
                .unwrap_or(true);
            let space_gap = corrected_space_gap(
                gap,
                reliable_widths,
                current.bbox.width,
                current.text.is_empty(),
            );

            // Column-boundary gap, font-size-aware. The same 6pt gap is
            // a column gutter at 11pt body text but normal word kerning
            // at a 36pt title; use 0.5em as a floor above the configured
            // absolute threshold.
            let font_size_ref = current.font_size.max(span.font_size);
            let column_threshold = self
                .merging_config
                .column_boundary_threshold_pt
                .max(font_size_ref * 0.5);
            // A run that ends on a word space reaches past its last glyph by
            // that space's advance, word spacing included (ISO 32000-1
            // §9.3.3: Tw widens each single-byte code 32). A justified
            // column's line ends on such a space, stretched to fill the
            // measure, and the stretch can carry the run to the next
            // column's first glyph on the same baseline. Against a run drawn
            // elsewhere in the content stream, an em or more of white from
            // the last glyph is a gutter; the parts of one line drawn one
            // after another keep the gap they have.
            let trailing_space_advance = if drawn_next {
                0.0
            } else {
                current.trailing_space_advance_known(run.chars, run.strong_rtl)
            };
            let large_gap_indicates_column = gap > column_threshold
                || gap + trailing_space_advance > column_threshold.max(font_size_ref);

            // SPLIT BOUNDARY CHECK: Respect boundaries from CamelCase splitting
            // If a span has split_boundary_before=true, it represents a word boundary
            // from a split operation (e.g., "the" + "General" from "theGeneral")
            // These should always be merged WITH a space, never without.
            let has_split_boundary = span.split_boundary_before;

            // Font identity: same base font AND same size AND same styling.
            let is_same_font = current.font_name == span.font_name
                && (current.font_size - span.font_size).abs() < 0.01
                && current.font_weight == span.font_weight
                && current.is_italic == span.is_italic
                && current.caps == span.caps;

            // MCID identity: per ISO 32000-1:2008 §14.6, two adjacent
            // Tj operators that sit in different marked-content
            // sequences belong to different *structure elements*.
            // Merging them would silently fuse their identities (the
            // merged span keeps `current.mcid`) and lose the
            // boundary that downstream consumers — structure-tree
            // reading order, tree-scope ActualText suppression,
            // table-cell membership — rely on. Adjacent spans whose
            // MCIDs differ (including one `None` ↔ one `Some(_)`)
            // are kept separate. So are runs in other inks and a run
            // drawn back over this one's last space.
            let may_merge = current.mcid == span.mcid
                // A run drawn back over the space this one ends in stays a
                // span of its own: the page's reading joins the two pieces
                // without that space (`trailing_space_drawn_over`), which it
                // cannot do once the space is inside one run (`Le ` and `ad`
                // of an OCR layer in two shades read `Le ad`).
                && !crate::pipeline::converters::trailing_space_drawn_over(&current, &span)
                // A run in another ink ([`same_ink`]) is a span of its own, so
                // all of a span's text is within the tolerance of its colour;
                // white space has none.
                && (same_ink(
                    (current.color.r, current.color.g, current.color.b),
                    (span.color.r, span.color.g, span.color.b),
                )
                    || current.text.trim().is_empty()
                    || span.text.trim().is_empty());

            // Cross-font word glue: same-baseline spans in different
            // fonts/weights, tight gap (<0.25em), both sides alphabetic,
            // and one side is a single character. Targets the drop-cap /
            // single-letter-small-caps typography pattern where per-
            // letter emphasis runs would corrupt proper nouns.
            //
            // CJK ideographs satisfy
            // `is_alphabetic()` per Unicode, so a CJK→Latin (or Latin→CJK)
            // transition between adjacent characters in different fonts —
            // the standard mixed-script PDF layout pattern — was triggering
            // cross-font glue and concatenating "花园公司" + "Z" into
            // "花园公司Z" with no separator. Word-F1 against pdftotext
            // ground truth (which inserts a space at every CJK↔non-CJK
            // boundary) then loses both the trailing CJK token and the
            // leading Latin/digit token. Skip cross-font glue when the
            // boundary crosses CJK / non-CJK scripts.
            //
            // EXCLUDES fullwidth ASCII (U+FF01..FF5E) and CJK Symbols
            // Punctuation (U+3000..303F) — those operator-style glyphs sit
            // inline with adjacent Latin/digit in CJK technical writing
            // (e.g. "60000≤Q＜80000"). Treating them as a CJK
            // boundary would split the compound token.
            let is_cjk_char = |c: char| crate::text::script_class::is_cjk_or_hangul(c);
            let prev_tail_char = current.text.chars().last();
            let curr_head_char = span.text.chars().next();
            let crosses_cjk_boundary = match (prev_tail_char, curr_head_char) {
                (Some(p), Some(c)) => is_cjk_char(p) != is_cjk_char(c),
                _ => false,
            };
            // Drop-caps / single-letter emphasis sit TIGHT against their word
            // (gap ~0, often overlapping). A gap in word-space territory
            // (≥~0.15em) across a font change is a genuine token boundary —
            // typically a word followed by a single-letter math variable in a
            // math-italic run (`solution` → `U`). Gluing those drops the space
            // poppler/PDFium keep. The 0.12em ceiling is the valley between
            // drop-cap kerning (~0) and a word space (≥~0.2em). (Previously
            // 0.25em, which is itself a full word space: the v0.3.75
            // advance-fold made per-glyph advance accurate enough that these
            // ~0.24em gaps — formerly inflated above 0.25em by the advance
            // undershoot — dropped under the ceiling and began gluing.)
            // A drop cap two lines tall or more stands beside several lines,
            // and its baseline is the last one's: its word opens the first.
            // Glued to the word on its baseline, the cap pulled that word up
            // to the first line with it. It is a run of its own; the drop-cap
            // rule reads it where its first line begins. What tells it from a
            // raised initial (as large, on one line, nothing beside it) is
            // the text drawn beside it above its baseline, within its height.
            let spans_lines = {
                let (big, small) = if current.font_size >= span.font_size {
                    (&current, &span)
                } else {
                    (&span, &current)
                };
                let em = small.font_size.max(0.1);
                big.font_size > 2.0 * em && {
                    let right = big.bbox.x + big.bbox.width;
                    let (base, top) = (big.bbox.y, big.bbox.y + big.bbox.height);
                    // Measured on the neighbours' baselines (the bottom of
                    // their boxes): a run on the cap's own baseline, a little
                    // raised or drifted, is no line beside it.
                    ink_boxes.iter().any(|b| {
                        b.y > base + 0.5 * em
                            && b.y < top
                            && b.x >= right - em
                            && b.x <= right + 4.0 * em
                    })
                }
            };
            let cross_font_word_glue = !is_same_font
                && !spans_lines
                && same_line
                && gap > -1.0
                && gap < font_size_ref * 0.12
                && !current.text.is_empty()
                && !span.text.is_empty()
                && !crosses_cjk_boundary
                && prev_tail_char.is_some_and(|c| c.is_alphabetic())
                && curr_head_char.is_some_and(|c| c.is_alphabetic())
                && (run.chars == 1 || span.text.chars().count() == 1);

            // Small-caps / drop-cap glue: same base font and same
            // weight/italic flags but different font_size, adjacent
            // on the same baseline, both alphabetic. PDFs simulate
            // small-caps by rendering the capital initial at body
            // font size and the remaining letters at a reduced
            // size in the same font, emitted as separate Tj runs
            // with zero gap between them. The strict `is_same_font`
            // gate rejects the merge because of the size mismatch,
            // and the single-character drop-cap glue above doesn't
            // help when both runs are multi-character (an initial
            // run of several full-size capitals followed by a
            // reduced-size remainder). Spec basis: PDF §9.3.1
            // treats font_size as a graphics-state parameter that
            // may change between Tj operators; nothing in §9.4
            // makes such a change a word boundary.
            let small_caps_glue = !is_same_font
                && !spans_lines
                && current.font_name == span.font_name
                && current.font_weight == span.font_weight
                && current.is_italic == span.is_italic
                && same_line
                && gap.abs() < 1.0
                && !current.text.is_empty()
                && !span.text.is_empty()
                && !crosses_cjk_boundary
                && prev_tail_char.is_some_and(|c| c.is_alphabetic())
                && curr_head_char.is_some_and(|c| c.is_alphabetic());

            // Merge threshold: Use configured values
            // Negative gaps: use severe_overlap_threshold_pt (default -0.5pt)
            // Positive gaps: use a threshold that allows for justified text but
            // avoids merging across clear column boundaries.
            // Same-font spans are merged more aggressively to reconstruct words.
            let merge_threshold_pt = if is_same_font {
                column_threshold.max(3.0)
            } else {
                // Different fonts: only merge if they are effectively overlapping
                // to handle minor kerning/rounding issues, but generally keep separate.
                0.5
            };

            // A run that ends in a space the extractor drew for a skipped
            // `TJ` offset ends where a nominal quarter-em space would, not
            // where the offset did; a kern narrower than that puts the next
            // word's start inside the space by the difference (0.9 pt on a
            // 17.6 pt title whose word kerns are 0.2 em). Such an overlap is
            // no collision of ink — the space has none — so behind a
            // trailing space the run may be overlapped by up to a quarter
            // em, where a run of glyphs may be overlapped by half a point.
            // Not before a lone symbol after punctuation or an operator: the
            // allowance is for a heading whose word kerns are narrower than
            // the nominal space drawn for them, and there the run before the
            // space ends in a word. On a line of mathematics the space follows
            // a comma or an operator and the next run is a single symbol with
            // scripts around it; taking `, ` and `τ` into one run left `τ`'s
            // scripts without a host, and the `+` after them lost its space
            // (`τi2+ sℓ−1` for `τi2 + sℓ−1`). A longer run after an
            // operator (`× ` then `10`) is still taken, as a table cell needs.
            let lone_symbol_after_punctuation = !current
                .text
                .trim_end()
                .chars()
                .next_back()
                .is_some_and(char::is_alphanumeric)
                && span.text.chars().count() == 1;
            // Nor between the glyphs of a letter-spaced word: a chain of single
            // glyphs a space apart, three or more, whatever else stands on its
            // line (a listing that spaces out some of its words). The glyph
            // joining two such glyphs already behind it gets no allowance:
            // taken into one run with the spaces drawn between them, a
            // listing's spaced words made runs that stood across the page's
            // columns. Two glyphs a word gap apart are no chain, nor is a
            // pair of glyphs set as one script (`ij` under its base), even on
            // a baseline of such pairs set at one pitch.
            let lone_glyphs_behind = || {
                let mut behind = current.text.split_whitespace().rev().take(2);
                behind.clone().count() == 2 && behind.all(|t| t.chars().count() == 1)
            };
            let letter_spaced = span.text.chars().count() == 1
                && current.text.ends_with(char::is_whitespace)
                && lone_glyphs_behind();
            let overlap_floor = if current.text.ends_with(char::is_whitespace)
                && !lone_symbol_after_punctuation
                && !letter_spaced
            {
                self.merging_config
                    .severe_overlap_threshold_pt
                    .min(-0.25 * font_size_ref)
            } else {
                self.merging_config.severe_overlap_threshold_pt
            };
            // A run between the two in x that the row order put elsewhere — a
            // subscript or superscript on its own baseline, drawn between the
            // symbol and the rest of the line — is in the gap: merging across
            // it would make the merged box cover it, and every later stage
            // would emit it after the merged text.
            // Text shown and text not shown (§9.3.6: modes 3 and 7 paint
            // nothing) are never one run: a caller that leaves invisible text
            // out must find it in a span of its own. White space hides
            // nothing, and an invisible space between two inked words (a
            // common producer pattern) joins them as any space would.
            let same_visibility = is_invisible_mode(current.render_mode)
                == is_invisible_mode(span.render_mode)
                || current.text.trim().is_empty()
                || span.text.trim().is_empty();
            // A blank — a `TJ` move shown as a space (§9.4.4 sets it as a
            // displacement, no glyph) — is a gap the runs on either side
            // stand apart across, as an open gap is: another run's ink
            // inside it (a subscript drawn in the move, after the line)
            // keeps them apart. The blank's own extent is asked about, from
            // the run before it to the nearer of its far edge and the next
            // inked run's start: the blank is no ink, and the runs either
            // side stand outside that extent.
            //
            // Asked last, where every cheaper test lets the runs merge.
            let ink_in_blank = || {
                if !span.text.is_empty() && span.text.trim().is_empty() {
                    // Ink of this line only: a box starting within half the
                    // line's height under its baseline (a script dropped into the
                    // gap), not a word of the next line, which starts a line
                    // lower though its ascenders reach up into this line's box.
                    let far = crate::geometry::Rect::new(
                        (span.bbox.x + span.bbox.width).min(next_ink_x[span_idx]),
                        span.bbox.y,
                        0.0,
                        span.bbox.height,
                    );
                    ink_index.gap_has_intervening_glyph_from(
                        &current.bbox,
                        &far,
                        current.bbox.y - 0.5 * current.bbox.height,
                    )
                } else {
                    false
                }
            };
            let should_merge = same_visibility
                && ((same_line
                    && is_same_font
                    && may_merge
                    && (overlap_floor..merge_threshold_pt).contains(&gap)
                    && !large_gap_indicates_column
                    && !ink_in_blank()
                    && !ink_index.gap_has_intervening_glyph(&current.bbox, &span.bbox))
                    || (same_line && has_split_boundary && may_merge)
                    || (cross_font_word_glue && may_merge)
                    || (small_caps_glue && may_merge));

            // Snapshot the pre-merge shape for the positional `char_widths`
            // maintenance below: the merged text is `current + [separator] +
            // span`, so each contribution's widths must land at the same
            // position its chars occupy. (Captured before any branch mutates
            // `current.text` / `current.bbox`.)
            let current_chars_before = run.chars;
            let span_char_count = span.text.chars().count();
            let text_len_before = current.text.len();

            // The text is appended only to a span that is merged: the merge
            // below is `should_merge || cross_font_word_glue` of one
            // visibility, and
            // `should_merge` takes small-caps glue only within one
            // marked-content sequence. Appending on `small_caps_glue` alone
            // wrote a raised mark of another sequence into the word's run and
            // then emitted it again as its own (`WebSMSM`).
            if (cross_font_word_glue && same_visibility) || (small_caps_glue && should_merge) {
                // Mid-word font/weight change: concatenate without any space
                // or space-heuristic — these are same-word character runs.
                //
                // `small_caps_glue` belongs here for the same reason, and
                // reaching the space heuristic instead is what put a space
                // inside a small-capitals caption: it admitted the merge, then
                // the heuristic it fell through to inserted a space anyway, so
                // `TABLE 66.01-11(5)-COORDINATES OF CHROMATICITY` came out as
                // `...-C OORDINATES...`. The predicate already establishes that
                // the two runs share a font, a weight, a slant and a baseline
                // and sit within a point of each other; ISO 32000-1:2008 §9.3.1
                // makes the size a graphics-state parameter that may change
                // between show operators, and nothing in §9.4 makes such a
                // change a word boundary.
                current.text.push_str(&span.text);
            } else if should_merge {
                // PHASE 1 FIX: Check if next span is entirely whitespace-only OR marked as offset_semantic space
                // If either is true, never insert an additional space - just concatenate directly
                // This prevents double-space issue when TJ processor creates space spans
                let next_is_whitespace_only = span.text.chars().all(|c| c.is_whitespace());
                let next_is_offset_semantic_space = span.offset_semantic && next_is_whitespace_only;

                // Merge spans: append text in-place using push_str (O(n) total vs O(n²) with format!)
                if next_is_whitespace_only {
                    // Next span is already space-only: just concatenate without adding more space
                    log::debug!(
                        "Merging with whitespace-only span: '{}' + '{}' (whitespace, offset_semantic={})",
                        current.text,
                        span.text.escape_default(),
                        span.offset_semantic
                    );
                    current.text.push_str(&span.text);
                } else {
                    let tj_offset_triggered_override = has_split_boundary;
                    let (opening, to_its_letter) = from_the_accented_letter(&span);
                    let mut space_decision = should_insert_space_with_digit_bar(
                        &current.text,
                        opening,
                        space_gap + to_its_letter,
                        current.font_size,
                        &current.font_name,
                        &self.fonts,
                        tj_offset_triggered_override,
                        &self.merging_config,
                        Some(&current.bbox),
                        Some(&span.bbox),
                        current.font_size,
                        span.font_size,
                        // The configured threshold. With the adaptive threshold on,
                        // the `TJ` path asks the text state at the offset, which is
                        // gone by now; the bar takes the static threshold that mode
                        // falls back to, so the two encodings can then differ.
                        digit_pair_bar_pt(
                            self.config.space_insertion_threshold,
                            current.font_size,
                            current.horizontal_scaling,
                        ),
                        Some(run.chars),
                    );

                    // M2: narrow-word-gap rescue. The fixed intra-word
                    // kerning guard suppresses genuine word gaps on condensed/
                    // tracked lines with no space glyph (bold headings, running
                    // footers). When this line's own gap distribution is clearly
                    // bimodal and this gap sits in the inter-word cluster, honor
                    // the boundary. Only ever ADDS a space (never removes one),
                    // and ONLY when the suppression came from the purely-
                    // geometric intra-word kerning guard — never the semantic
                    // no-space rules (complex-script/Brahmic, CJK, ligature),
                    // else Bengali/Devanagari syllables shatter into fragments.
                    // RTL is excluded too — the ReversedChars guard below owns
                    // that decision.
                    // Two guards keep the narrow-gap rescue off dense math, whose
                    // sub/superscript gaps are the same ~0.10 em magnitude as a
                    // condensed footer's word gap:
                    //   * same-baseline: never rescue directly across a
                    //     super/subscript baseline shift, and
                    //   * empty-gap: never rescue when another glyph's ink sits
                    //     inside the gap — a subscript drawn between a variable
                    //     and the next symbol (`λᵢ r…`) inflates the `λ`→`r` gap
                    //     though both share the baseline; the ink in the gap marks
                    //     it as not-a-word-boundary. A genuine footer word gap is
                    //     empty. (`λᵢ` must not become `λ i`.)
                    let same_baseline = (current.bbox.y - span.bbox.y).abs()
                        < current.font_size.max(span.font_size).max(1.0) * 0.04;
                    // Half the font's space advance: the geometric word
                    // threshold, before the kerning guard's adjustments for a
                    // change of size or a ligature.
                    let under_half_a_space = self.fonts.get(&current.font_name).is_none_or(|f| {
                        gap < f.get_space_glyph_width() / 1000.0 * current.font_size * 0.5
                    });
                    if Self::narrow_gap_rescue_applies(
                        space_decision.source,
                        line_draws_space.get(span_idx).copied().unwrap_or(true),
                        under_half_a_space,
                        self.saw_reversed_chars,
                        same_baseline,
                        || ink_index.gap_has_intervening_glyph(&current.bbox, &span.bbox),
                    ) {
                        // Split only when the PER-LINE bimodal threshold fires.
                        // A uniform per-pair advance floor (the way pdfminer/
                        // poppler decide word boundaries) would catch a few more
                        // footer instances this adaptive test misses, but a fixed
                        // magnitude cannot tell a 0.10 em condensed word gap from
                        // 0.10 em loose intra-word tracking, so it also splits
                        // real words on loosely-set/scanned lines
                        // (`walking` → `wa lking`) — exactly the over-splitting
                        // pdfminer exhibits. The per-line bimodal only fires when
                        // the intra-word cluster is genuinely tight, so it never
                        // over-splits, at the cost of the handful of footer
                        // instances whose gap distribution is not cleanly bimodal.
                        if let Some(thr) = line_thresholds.get(span_idx).copied().flatten() {
                            if gap > thr {
                                space_decision =
                                    SpaceDecision::insert(SpaceSource::GeometricGap, 0.9);
                            }
                        }
                    }

                    // ReversedChars Arabic word-shatter guard (ISO 32000-1
                    // §14.8.2.3.3). On a page that draws RTL glyphs individually
                    // under /ReversedChars, real word boundaries are marked with
                    // explicit space glyphs (preserved above as whitespace-only
                    // spans). A GEOMETRIC space between two cursively-adjacent
                    // Arabic letters is therefore a positioning artifact, not a
                    // word break — suppress it so words stay whole (إسبريسو, not
                    // إس بر يسو). Only fires on ReversedChars pages, so ordinary
                    // geometric-spaced Arabic producers are unaffected.
                    if self.saw_reversed_chars && space_decision.insert_space {
                        use crate::text::rtl_detector::is_arabic_letter;
                        let prev_ar = current
                            .text
                            .chars()
                            .next_back()
                            .is_some_and(|c| is_arabic_letter(c as u32));
                        let next_ar = span
                            .text
                            .chars()
                            .next()
                            .is_some_and(|c| is_arabic_letter(c as u32));
                        if prev_ar && next_ar {
                            space_decision.insert_space = false;
                        }
                    }

                    // On a line that draws no space glyph at all, words are set
                    // apart by position alone, and a gap in the line's upper
                    // group (`bimodal_line_gap_thresholds`) is a word space —
                    // after a vowel sign or other mark too, where the cluster
                    // rule otherwise reads no break (`continues_cluster`): its
                    // run's advances measure nothing on a line whose words are
                    // separated by glyphs, but here the gap is the separator.
                    if !space_decision.insert_space
                        && !line_draws_space.get(span_idx).copied().unwrap_or(true)
                        && current
                            .text
                            .chars()
                            .next_back()
                            .is_some_and(unicode_normalization::char::is_combining_mark)
                        && span.text.chars().next().is_some_and(|c| {
                            c.is_alphabetic() && !unicode_normalization::char::is_combining_mark(c)
                        })
                    {
                        if let Some(thr) = line_thresholds.get(span_idx).copied().flatten() {
                            if gap > thr {
                                space_decision =
                                    SpaceDecision::insert(SpaceSource::GeometricGap, 0.85);
                            }
                        }
                    }

                    // On a letter-spaced line, every glyph placed on its own, the
                    // smallest gap is the line's tracking, and only a gap clearly
                    // wider is a word gap (`letter_spaced_line_tracking`).
                    // Not where text written without word spaces meets text
                    // written with them (ideographs beside a Latin word): that
                    // seam is a word boundary whatever the pitch.
                    let spaceless = crate::text::script_class::is_spaceless_script_char;
                    let crosses_script_seam = current.text.chars().next_back().map(spaceless)
                        != span.text.chars().next().map(spaceless);
                    if let Some(tracking) = line_tracking.get(span_idx).copied().flatten() {
                        if space_decision.insert_space
                            && !crosses_script_seam
                            && gap <= tracking * LETTER_SPACED_WORD_GAP_RATIO
                        {
                            space_decision.insert_space = false;
                        }
                    }

                    log::debug!(
                        "Span merge decision: gap={:.2}pt, decision={:?}, source={:?}, confidence={:.2}, offset_semantic={}",
                        gap,
                        space_decision.insert_space,
                        space_decision.source,
                        space_decision.confidence,
                        span.offset_semantic
                    );

                    if space_decision.insert_space {
                        // Space insertion triggered by unified decision
                        // But SKIP if this span is already a TJ-offset space (would create double space)
                        if next_is_offset_semantic_space {
                            log::debug!(
                                "Suppressing space insertion: next span is already TJ-offset space"
                            );
                            current.text.push_str(&span.text);
                        } else {
                            // Prevent double-space edge case
                            let would_create_double_space =
                                current.text.ends_with(' ') && span.text.starts_with(' ');

                            if would_create_double_space {
                                log::debug!(
                                    "Preventing double-space: current ends with space, next starts with space"
                                );
                                current.text.push_str(&span.text);
                            } else {
                                log::trace!("Space via {:?}", space_decision.source);
                                current.text.push(' ');
                                current.text.push_str(&span.text);
                            }
                        }
                    } else {
                        // No space: adjacent characters within same word
                        log::trace!(
                            "No space insertion: decision source={:?}",
                            space_decision.source
                        );
                        current.text.push_str(&span.text);
                    }
                }
            }

            if should_merge || (cross_font_word_glue && same_visibility) {
                // A merged span is logical-draw RTL if any of its glyph runs was
                // drawn right-to-left (see `detect_rtl_draw_direction`) — a run
                // of two glyphs or more. One glyph reads the same in either
                // order, so its flag says nothing of the merged text, which the
                // merge lays out in x order: runs of one glyph each, drawn right
                // to left, join in visual order, and taking them for logical
                // left a word half reversed.
                let logical_part = |s: &TextSpan, chars: usize| s.rtl_draw_logical && chars >= 2;
                current.rtl_draw_logical = logical_part(&current, current_chars_before)
                    || logical_part(&span, span_char_count);
                // A run of white space takes the visibility of the text it
                // joins.
                if current.text.trim().is_empty() && !span.text.trim().is_empty() {
                    current.render_mode = span.render_mode;
                }
                current.bidi_settled |= span.bidi_settled;
                // A replacement keeps its mark through the join: its
                // characters still stand for no glyph each.
                current.replacement_text |= span.replacement_text;
                current.past_pen.extend_from_slice(&span.past_pen);
                // Where both parts were drawn, kept before the box joins
                // them on one row (see `TextSpan::drawn_parts`).
                current.join_drawn(&span);
                // A run moved by the superscript snap merged with one it did
                // not move (a script glued to its base) was drawn on two
                // baselines; the merged run keeps a shift only where both
                // parts share it, or where the part joined is a script of the
                // run: `φi` stands where its `φ` was drawn.
                if (current.snap_shift - span.snap_shift).abs() > 0.01 {
                    let script = |a: &TextSpan, b: &TextSpan| a.font_size < 0.87 * b.font_size;
                    current.snap_shift = if script(&span, &current) {
                        current.snap_shift
                    } else {
                        0.0
                    };
                }
                // Extend bounding box to include both spans
                let new_width = (span.bbox.x + span.bbox.width) - current.bbox.x;
                let new_height = current.bbox.height.max(span.bbox.height);

                current.bbox.width = new_width;
                current.bbox.height = new_height;

                // Keep `char_widths` in POSITIONAL lockstep with the merged
                // text. The downstream width-based splitters
                // `is_column_spanning_decimal`
                // (document.rs) fire when `char_widths.len() < char_count`, and
                // `TextSpan::to_chars` pairs each glyph's accurate
                // `char_x_offsets` origin with `char_widths[i]` — so every
                // width entry must sit at the same index as its char, not
                // merely make the lengths match. A trailing `resize` after a
                // width-less contribution (e.g. a TJ-offset space span merging
                // FIRST) shifted every later width one slot left, pairing each
                // glyph with its neighbor's advance and opening phantom
                // intra-word gaps that the word-gap clusterer split on
                // (`module` → `m|odu|le`). Maintain the merged
                // vector as `current + [separator] + span`, normalizing each
                // contribution at its own position instead.
                let pad = if current.font_size > 0.0 {
                    current.font_size * 0.25
                } else {
                    1.0
                };
                // 1. Normalize the accumulated widths to the pre-merge char
                //    count. A width-less contribution is split uniformly
                //    across its bbox (matching `to_chars`' uniform fallback);
                //    a partially-populated one keeps the legacy tail-pad.
                // A resize may shorten or rewrite the widths summed so far.
                if current.char_widths.len() != current_chars_before {
                    run.width_prefix = None;
                }
                if current.char_widths.is_empty() && current_chars_before > 0 {
                    let old_width = (current_end_x - current.bbox.x).max(0.0);
                    current
                        .char_widths
                        .resize(current_chars_before, old_width / current_chars_before as f32);
                } else if current.char_widths.len() != current_chars_before {
                    current.char_widths.resize(current_chars_before, pad);
                }
                // 2. Inserted separator ('.' or ' ') widths land at the
                //    separator's own position: the real geometric gap the
                //    separator stands in for, with the legacy pad as the
                //    fallback for overlapping/degenerate layouts.
                run.extend(&current.text[text_len_before..]);
                let merged_char_count = run.chars;
                let separator_count =
                    merged_char_count.saturating_sub(current_chars_before + span_char_count);
                if separator_count > 0 {
                    let sep_gap = span.bbox.x - current_end_x;
                    let sep_width = if sep_gap.is_finite() && sep_gap > 0.0 {
                        sep_gap / separator_count as f32
                    } else {
                        pad
                    };
                    current
                        .char_widths
                        .resize(current_chars_before + separator_count, sep_width);
                }
                // 3. Append the merged-in span's widths, normalized the same
                //    way at its position.
                if span.char_widths.is_empty() && span_char_count > 0 {
                    let per_char = (span.bbox.width / span_char_count as f32).max(0.0);
                    current
                        .char_widths
                        .extend(std::iter::repeat_n(per_char, span_char_count));
                } else {
                    current.char_widths.extend_from_slice(&span.char_widths);
                    current.char_widths.resize(merged_char_count, pad);
                }
                debug_assert_eq!(
                    current.char_widths.len(),
                    merged_char_count,
                    "char_widths must stay in lockstep with merged text"
                );
                // The glyph origins follow the same shape, `current + [separator]
                // + span`: each separator stands at `current`'s end, spread over
                // the gap the widths give it, and the merged-in run keeps the
                // origins it was drawn at. A side that carries none, or not one
                // per character, leaves the merged run with none.
                if current.char_x_offsets.len() == current_chars_before
                    && span.char_x_offsets.len() == span_char_count
                    && current_chars_before + separator_count + span_char_count == merged_char_count
                {
                    let mut x = current_end_x;
                    for k in 0..separator_count {
                        current.char_x_offsets.push(x);
                        x += current.char_widths[current_chars_before + k];
                    }
                    current
                        .char_x_offsets
                        .extend_from_slice(&span.char_x_offsets);
                } else {
                    current.char_x_offsets.clear();
                }

                // Preserve the merged-in glyph's TRUE origin for scrambled-RTL
                // producers (e.g. /ReversedChars + per-glyph /ActualText Arabic,
                // ISO 32000-1 §14.8.2.3.3 / §14.9.4). Such producers reposition
                // glyphs out of advance-order, so the appended raw advances collapse
                // the merged span to advance-flow and `to_chars()` loses each glyph's
                // true x — the RTL visual-order sort (`merge_rtl_line_to_visual_span`)
                // then mis-places zero-width marks (القهوة → قالهوة). After the
                // char_widths are in lockstep with the (possibly space-inserted) text,
                // stretch the advance leading into the merged-in span's LAST glyph so
                // `to_chars()` reconstructs it at `span.bbox.x`. Gated to Arabic so
                // Latin/CJK output stays byte-identical.
                let n = current.char_widths.len();
                let span_chars = span_char_count;
                // `run.arabic` already holds the merged-in text's letters.
                if n >= 2 && span_chars >= 1 && span_chars < n && run.arabic {
                    // Index of the merged-in span's FIRST glyph in the (possibly
                    // space-inserted) merged text, and its target relative x.
                    let first_idx = n - span_chars;
                    let prefix: f32 = run.sum_widths(&current.char_widths, first_idx);
                    let want = span.bbox.x - current.bbox.x;
                    let adjust = want - prefix;
                    if adjust.abs() > 0.01 {
                        // Put the gap into the advance leading into that glyph.
                        current.char_widths[first_idx - 1] += adjust;
                    }
                }

                // A space the merge sits between two runs stands for the gap
                // between them (a TJ offset's synthetic space is a quarter em
                // wide whatever the offset): give it the width that puts the
                // merged-in run's first glyph at its own x, so the widths add
                // up to the box and place every character where the words and
                // characters of the page place it. Only a space is stretched.
                {
                    let n = current.char_widths.len();
                    let span_chars = span_char_count;
                    if n >= 2 && span_chars >= 1 && span_chars < n {
                        let first_idx = n - span_chars;
                        // Every merge appends the merged-in text last, and
                        // there is one width a character, so the character
                        // at `first_idx - 1` is the one before that text.
                        // Read from the nearer end of the run: the character
                        // `k` from the front is `run.chars - 1 - k` from the
                        // back, and the merged-in text is at the back, so a
                        // line joined one show at a time is not rescanned.
                        let k = first_idx - 1;
                        crate::work::add(
                            crate::work::Work::MergeChars,
                            k.min(run.chars.saturating_sub(k)),
                        );
                        let before_span = if k >= run.chars {
                            None
                        } else if run.chars - 1 - k < k {
                            current.text.chars().rev().nth(run.chars - 1 - k)
                        } else {
                            current.text.chars().nth(k)
                        };
                        let sep_is_space = before_span.is_some_and(char::is_whitespace);
                        if sep_is_space {
                            let prefix: f32 = run.sum_widths(&current.char_widths, first_idx);
                            let want = span.bbox.x - current.bbox.x;
                            let adjust = want - prefix;
                            if adjust > 0.01 && adjust.is_finite() {
                                current.char_widths[first_idx - 1] += adjust;
                            }
                        }
                    }
                }

                // After a cross-font glue, adopt the longer run's font
                // metadata. The single-letter side was typographic
                // decoration, not semantic emphasis, so the dominant-run
                // style should win.
                if cross_font_word_glue {
                    let span_chars = span_char_count;
                    let current_chars_before = run.chars - span_chars;
                    let font = self.span_font(span.sequence).cloned();
                    if span_chars > current_chars_before
                        && self.note_glued_span_font(
                            current.sequence,
                            &current.font_name,
                            &span.font_name,
                            font,
                        )
                    {
                        current.font_name = span.font_name.clone();
                        current.font_weight = span.font_weight;
                        current.is_italic = span.is_italic;
                    }
                }

                log::trace!(
                    "Merged span: appended '{}' (gap={:.1}pt, now {} chars)",
                    span.text,
                    gap,
                    current.text.len()
                );

                // Put modified current back
                if keep_pieces {
                    #[cfg(test)]
                    piece_probe::kept();
                    pieces.push(span.text.clone());
                }
                current_span = Some(current);
            } else {
                // Not mergeable: save current and start new span
                if same_line {
                    if span.split_boundary_before {
                        log::trace!(
                            "Not merging spans (split boundary): '{}' | '{}'",
                            current.text,
                            span.text
                        );
                    } else {
                        log::trace!(
                            "Not merging spans (gap={:.1}pt > 3pt): '{}' | '{}'",
                            gap,
                            current.text,
                            span.text
                        );
                    }
                }
                if !at_the_pen && !(same_line && from_glyph.is_some()) {
                    current_trailing.trim_finished(&mut current);
                }
                Self::rejoin_rtl_pieces(&mut current, &pieces, page_rtl);
                merged.push(current);
                pieces.clear();
                if keep_pieces {
                    #[cfg(test)]
                    piece_probe::kept();
                    pieces.push(span.text.clone());
                }
                run = GrowingRun::of(&span.text);
                current_span = Some(span);
            }
        }

        // Don't forget the last span
        if let Some(mut last) = current_span {
            trailing.trim_finished(&mut last);
            Self::rejoin_rtl_pieces(&mut last, &pieces, page_rtl);
            merged.push(last);
        }

        log::debug!("Merged adjacent spans: {} -> {} spans", old_len, merged.len());

        // The list was sized for every run before merging; a page's spans
        // are kept (by the document-wide pass, the page caches), so keep
        // only the room the merged spans use.
        merged.shrink_to_fit();
        self.spans = merged;
    }

    /// Re-join a merged right-to-left line in reading order.
    ///
    /// `merge_adjacent_spans` runs after the reading-order sort, so it sees a
    /// line's runs left to right and concatenates them in that order. For a
    /// left-to-right line that is the reading order. For a right-to-left
    /// line it is the reverse of it: a word processor draws such a line word
    /// by word, the last word at the left margin, and each word's letters
    /// have already been put in logical order at the flush (a short word by
    /// the advance-sign fallback, a long one by the geometric detector) — so
    /// every word was right and the line came out word-reversed, on every
    /// surface. `شمشه و شمشال توليد شده به روش ريخته گری` read
    /// `گری ريخته روش به شده توليد شمشال و شمشه`.
    ///
    /// When a merged span was built from two or more pieces, every piece
    /// holds right-to-left letters or none, and none holds a Latin letter,
    /// the pieces are re-joined rightmost first. What lies between two words
    /// — the seams the merge inserted, pieces without letters — was drawn in
    /// visual order and is reversed with the line (UAX #9 N1/N2: a visual
    /// `<space><comma>` is a logical `<comma><space>`), except a number,
    /// whose digits read left to right inside a right-to-left line (L2) and
    /// keep their order. The re-joined span's direction is
    /// settled: its letters and its words are both in reading order, and no
    /// later code-point pass may reverse it again. Its `char_widths`
    /// no longer line up with the text and are dropped; the downstream
    /// readers fall back to the box.
    /// [`rejoin_rtl_pieces`](Self::rejoin_rtl_pieces) for a right-to-left
    /// line that holds a word of a left-to-right script (`المدينة Москва
    /// والنهر`): the pieces and the seams between them, in the page's order,
    /// take the line's logical order from the bidirectional algorithm
    /// (`bidi::logical_order_of_line`) — its right-to-left words reversed, a
    /// left-to-right word or number kept whole in its place. Pieces must be
    /// words, as there.
    fn rejoin_mixed_rtl_pieces(span: &mut TextSpan, pieces: &[String]) {
        use crate::text::rtl_detector::is_rtl_text;
        let letters = |t: &str| t.chars().filter(|c| is_rtl_text(*c as u32)).count();
        let words = pieces.iter().filter(|t| letters(t) >= 2).count();
        let single = pieces.iter().filter(|t| letters(t) == 1).count();
        if words == 0 || words <= single {
            return;
        }
        let merged = span.text.as_str();
        let mut visual: Vec<&str> = Vec::with_capacity(pieces.len() * 2);
        let mut cursor = 0usize;
        for (i, piece) in pieces.iter().enumerate() {
            let Some(at) = merged[cursor..].find(piece.as_str()) else {
                return;
            };
            if i > 0 && at > 0 {
                visual.push(&merged[cursor..cursor + at]);
            }
            visual.push(piece.as_str());
            cursor += at + piece.len();
        }
        let Some(order) = crate::text::bidi::logical_order_of_line_on_page(&visual, Some(true))
        else {
            return;
        };
        span.text = order.iter().map(|&i| visual[i]).collect();
        span.char_widths.clear();
        span.char_x_offsets.clear();
        span.bidi_settled = true;
    }

    fn rejoin_rtl_pieces(span: &mut TextSpan, pieces: &[String], page_rtl: bool) {
        use crate::text::rtl_detector::is_rtl_text;
        if pieces.len() < 2 || span.wmode != 0 {
            return;
        }
        let has_rtl = |t: &str| t.chars().any(|c| is_rtl_text(c as u32));
        if pieces
            .iter()
            .any(|t| t.chars().any(crate::text::bidi::is_strong_ltr))
        {
            if page_rtl {
                Self::rejoin_mixed_rtl_pieces(span, pieces);
            }
            return;
        }
        // The pieces must be WORDS — runs whose letters a verdict or the
        // advance-sign fallback has already put in reading order — not
        // glyphs. A producer that draws one glyph per run (a browser's print
        // of an Arabic page) hands the merge single letters in visual order,
        // and those are the province of the per-glyph passes downstream,
        // which reverse a whole visual line at once; re-joining them here
        // would hand those passes a line half logical and half visual. So
        // pieces of two or more letters must outnumber the single-letter
        // ones, and there must be at least two of them — `و` ("and") is a
        // one-letter word and rides along with the words around it.
        // A mark rides on its letter: `بُ` is one glyph, not a two-letter word.
        let letters = |t: &str| {
            t.chars()
                .filter(|c| crate::text::bidi::is_strong_rtl(*c))
                .count()
        };
        let words = pieces.iter().filter(|t| letters(t) >= 2).count();
        let single = pieces.iter().filter(|t| letters(t) == 1).count();
        // One word and one lone letter is a word a producer drew in two runs
        // (its last letter set back against the rest), not a line of glyphs:
        // a glyph-per-run producer has no multi-letter piece at all.
        let word_and_letter = pieces.len() == 2 && words == 1 && single == 1;
        // Runs of one letter each — a mark riding on one — joined into one
        // span stand in x order, which for right-to-left letters is visual
        // order whichever way the producer drew them. The text is left as it
        // stands, its widths in step; the run is marked so that the
        // plain-text pass turns it to logical order with its line, and the
        // passes that reverse unflagged runs read it as visual already.
        let one_letter_each = pieces.len() >= 2 && pieces.iter().all(|t| letters(t) == 1);
        if one_letter_each && !span.rtl_draw_logical && !span.bidi_settled {
            span.visual_order = true;
            return;
        }
        if !word_and_letter && (words < 2 || words <= single) {
            return;
        }
        // The seam the merge put between each piece and the next — a space
        // or nothing — read back from the merged text, so the re-joined line
        // keeps the merge's own word-break decisions (`اميد` + `نامه` is one
        // word and stays one).
        let merged = span.text.as_str();
        let mut seams: Vec<&str> = Vec::with_capacity(pieces.len());
        let mut cursor = 0usize;
        for (i, piece) in pieces.iter().enumerate() {
            let Some(at) = merged[cursor..].find(piece.as_str()) else {
                return; // the merge rewrote a piece; leave the span alone
            };
            if i > 0 {
                seams.push(&merged[cursor..cursor + at]);
            }
            cursor += at + piece.len();
        }
        // Segments in page order: each right-to-left word on its own, and
        // everything between two words — the seams the merge inserted, and
        // pieces without letters — gathered into one neutral segment.
        let mut segments: Vec<(String, bool)> = Vec::new();
        let push_neutral = |segments: &mut Vec<(String, bool)>, t: &str| {
            if t.is_empty() {
                return;
            }
            match segments.last_mut() {
                Some((n, true)) => n.push_str(t),
                _ => segments.push((t.to_string(), true)),
            }
        };
        for (i, piece) in pieces.iter().enumerate() {
            // A seam is kept only between two words: it is the merge's
            // word-break decision, and it holds either way the line is
            // read. Next to a letterless piece it is the merge's
            // left-to-right guess about punctuation — a space after a comma
            // — made on a line whose comma stands before its word, and the
            // piece's own spaces say where the breaks are.
            if i > 0 && has_rtl(piece) && has_rtl(&pieces[i - 1]) {
                push_neutral(&mut segments, seams[i - 1]);
            }
            if has_rtl(piece) {
                segments.push((piece.clone(), false));
            } else {
                push_neutral(&mut segments, piece);
            }
        }
        let mut text = String::with_capacity(merged.len());
        for (segment, neutral) in segments.iter().rev() {
            if *neutral && !segment.chars().any(|c| c.is_ascii_digit()) {
                // Punctuation and spaces between two right-to-left words were
                // drawn in visual order; they inherit the line's direction
                // (UAX #9 N1/N2), so their logical order is the reverse — a
                // visual `<space><comma>` is a logical `<comma><space>`, and
                // the comma re-attaches to the word it follows. A number keeps
                // its digits in order (L2).
                text.extend(segment.chars().rev());
            } else {
                text.push_str(segment);
            }
        }
        span.text = text;
        span.char_widths.clear();
        span.char_x_offsets.clear();
        span.bidi_settled = true;
    }

    /// Sort extracted characters by reading order (top-to-bottom, left-to-right).
    ///
    /// This is critical for proper text extraction as PDF content streams are
    /// organized for rendering efficiency, not reading order.
    fn sort_by_reading_order(&mut self) {
        self.chars.sort_by(|a, b| {
            // Handle NaN/Inf values - treat them as at the end
            if !a.bbox.y.is_finite() {
                return if b.bbox.y.is_finite() {
                    std::cmp::Ordering::Greater
                } else {
                    std::cmp::Ordering::Equal
                };
            }
            if !b.bbox.y.is_finite() {
                return std::cmp::Ordering::Less;
            }

            // Sort by Y descending (top first), then by X ascending (left to right)
            // Round Y coordinates to ensure transitivity of the comparison function
            let a_y_rounded = a.bbox.y.round() as i32;
            let b_y_rounded = b.bbox.y.round() as i32;

            match b_y_rounded.cmp(&a_y_rounded) {
                std::cmp::Ordering::Equal => {
                    // Same line: sort by X ascending (left to right)
                    if !a.bbox.x.is_finite() {
                        return if b.bbox.x.is_finite() {
                            std::cmp::Ordering::Greater
                        } else {
                            std::cmp::Ordering::Equal
                        };
                    }
                    if !b.bbox.x.is_finite() {
                        return std::cmp::Ordering::Less;
                    }

                    if a.bbox.x < b.bbox.x {
                        std::cmp::Ordering::Less
                    } else if a.bbox.x > b.bbox.x {
                        std::cmp::Ordering::Greater
                    } else {
                        std::cmp::Ordering::Equal
                    }
                },
                other => other,
            }
        });
    }

    /// Execute a single operator.
    ///
    /// Updates the graphics state and extracts text as appropriate.
    fn execute_operator(&mut self, op: Operator) -> Result<()> {
        // Which colour (fill or stroke) a colour operator sets: a DeviceCMYK
        // colour it leaves is then given the RGB the document's CMYK means.
        let colour = match &op {
            Operator::SetFillColor { .. }
            | Operator::SetFillColorN { .. }
            | Operator::SetFillColorSpace { .. } => Some(true),
            Operator::SetStrokeColor { .. }
            | Operator::SetStrokeColorN { .. }
            | Operator::SetStrokeColorSpace { .. } => Some(false),
            _ => None,
        };
        self.execute_operator_inner(op)?;
        if let Some(fill) = colour {
            self.resolve_device_cmyk_colour(fill);
        }
        Ok(())
    }

    /// The current fill (or stroke) colour, when it is a DeviceCMYK colour set
    /// by the operator's name, given the RGB [`Self::device_cmyk_rgb`]
    /// resolves; a space named through the resources keeps the colour the
    /// colour-space engine gave it.
    fn resolve_device_cmyk_colour(&mut self, fill: bool) {
        let state = self.state_stack.current();
        // A resource naming a space — even one that is DeviceCMYK — was
        // resolved by the colour-space engine with the page's Default*
        // spaces and the output intent already, as the renderer paints it.
        let (name, cmyk) = if fill {
            (&state.fill_color_space, state.fill_color_cmyk)
        } else {
            (&state.stroke_color_space, state.stroke_color_cmyk)
        };
        let device = matches!(name.as_str(), "DeviceCMYK" | "CMYK");
        let Some((c, m, y, k)) = cmyk.filter(|_| device) else {
            return;
        };
        let rgb = self.device_cmyk_rgb(c, m, y, k);
        let state = self.state_stack.current_mut();
        if fill {
            state.fill_color_rgb = rgb;
        } else {
            state.stroke_color_rgb = rgb;
        }
    }

    fn execute_operator_inner(&mut self, op: Operator) -> Result<()> {
        if matches!(
            op,
            Operator::Tj { .. }
                | Operator::TJ { .. }
                | Operator::Quote { .. }
                | Operator::DoubleQuote { .. }
        ) && self.state_stack.current().font_name.is_none()
        {
            self.report_text_before_tf();
        }
        match op {
            // Text state operators
            Operator::Tf { font, size } => {
                self.select_font(font, size)?;
            },

            // Text positioning operators
            Operator::Tm { a, b, c, d, e, f } => {
                // Optimization: batch character-by-character Tm+Tj patterns.
                // Many PDFs position each character with individual Tm+Tj operators.
                // If the new Tm is on the same line with the same transform,
                // keep accumulating into the existing buffer instead of flushing
                // (avoids creating thousands of 1-char TextSpans per page).
                // When merge_tm_tj_runs is false, every Tm always starts a fresh span.
                //
                // Glyph-jitter tolerance. Microsoft Word emits each
                // glyph in its own `BT Tm Tj ET` block with ±2.5–5pt
                // sinusoidal baseline jitter for broken-image placeholder
                // text. ISO 32000-1 §9.4 leaves logical reading order to
                // the extractor, so a baseline delta far smaller than the
                // line's own height is the SAME visual line — only a
                // delta on the order of the font size is a real line
                // break (body leading ≳ 1.0× font size). The previous
                // `f.round() as i32 ==` check tolerated only ±0.5pt
                // split jittered glyphs into separate Y-banded spans that
                // the reading-order sort then scrambled. Tolerance is
                // scale-relative (0.5× the text-space glyph height, ≥0.5pt
                // floor) so it is correct at any font size and still
                // splits genuine line breaks.
                //
                // The `f`/`e` tests below only mean "same line" and "forward"
                // while the run advances along +x; under a rotated matrix the
                // two axes swap. The added conjunct re-checks both along the
                // run's own writing axis (ISO 32000-1 §9.4.4).
                let cur_font_size = self.state_stack.current().font_size;
                // A run is contiguous glyphs, so the new origin must not skip
                // an em of empty space past the run's own advance. `Td`, `TD`
                // and `T*` all end the run outright; without a bound here `Tm`
                // alone accepted an arbitrary forward jump, so two show
                // operations positioned in different columns were glued into
                // one span carrying no separator and a width spanning the void
                // between them. ISO 32000-1:2008 §9.4.2, Table 108 gives `Tm`
                // and `Td` the same effect on the text and text-line matrices,
                // so a displacement that ends a run for one must end it for the
                // other: continuity is a property of the resulting pen
                // position, not of the operator that moved the pen.
                //
                // The bound is a column gap, not a word space. A producer can
                // leave an intra-word repositioning seam WIDER than the same
                // font's declared space advance, so no word-space constant
                // separates a seam from a space; only the source-order
                // evidence the span merger reads (a space glyph occupies a
                // character position, a seam is pure repositioning) tells them
                // apart. Everything narrower is therefore left to the merger,
                // and this rule speaks only to gaps wide enough that the line
                // grouping would already call them a column boundary — the
                // same `max(3 x font size, 30 pt)` it uses, so the two levels
                // cannot disagree about what separates text.
                // Text drawn invisibly (render mode 3 or 7, an OCR layer's).
                let invisible = matches!(self.state_stack.current().render_mode, 3 | 7);
                let is_continuation = self.merging_config.merge_tm_tj_runs
                    && match self.tj_span_buffer {
                        Some(ref mut buffer)
                            if !buffer.is_empty()
                                && a == buffer.start_matrix.a
                                && b == buffer.start_matrix.b
                                && c == buffer.start_matrix.c
                                && d == buffer.start_matrix.d
                                // The raw-matrix band and forward test are kept
                                // ANDed with the frame-correct rule rather than
                                // replaced by it. Substituting reads better and
                                // is what the writing-axis helper was built for,
                                // but it changes what a quarter-turn run does:
                                // the raw band collapses to its 0.5 pt floor
                                // there, so rotated runs never merge today, and
                                // letting them merge concatenates them in
                                // content-stream order. That defeats the
                                // writing-axis ordering the rotated line
                                // grouping performs — a chart label drawing its
                                // subscript last reads "H02" instead of "H2O".
                                // Merging rotated runs is worth doing (a run set
                                // glyph by glyph yields one span per glyph), but
                                // only together with an ordering rule that
                                // survives it, which is not this change.
                                && Self::on_the_runs_line(
                                    buffer.wmode,
                                    &buffer.start_matrix,
                                    e,
                                    f,
                                    cur_font_size,
                                ) =>
                        {
                            match Self::run_continuation_along(
                                buffer.start_matrix,
                                buffer.wmode,
                                e,
                                f,
                                cur_font_size,
                                buffer.accumulated_width,
                            ) {
                                // An invisible layer's piece placed back over
                                // the space the run ends in, into or past its
                                // last letter, is a piece of its own: the
                                // span merger reads the two as one word
                                // without that space
                                // (`trailing_space_drawn_over`), which it
                                // cannot once the space is inside the run.
                                Some(along)
                                    if invisible
                                        && buffer.wmode == 0
                                        && buffer.unicode.ends_with(' ')
                                        && along
                                            < (buffer.accumulated_width
                                                - 0.5
                                                    * buffer
                                                        .char_widths
                                                        .last()
                                                        .copied()
                                                        .unwrap_or(0.0))
                                                * (buffer.start_matrix.a
                                                    * buffer.start_matrix.a
                                                    + buffer.start_matrix.b
                                                        * buffer.start_matrix.b)
                                                    .sqrt() =>
                                {
                                    false
                                },
                                Some(along)
                                    if Self::skips_a_word_gap(buffer, along, cur_font_size) =>
                                {
                                    false
                                },
                                // Same line, same transform, forward along the
                                // run → carry the visual extent forward.
                                Some(along) => {
                                    // Carrying the extent forward is not the
                                    // whole story: a `Tm` that lands further
                                    // along than the run has advanced
                                    // continues the LINE, but the distance it
                                    // skipped is a separation, and appending
                                    // the next show-string to the buffer
                                    // silently swallowed it.
                                    //
                                    // The bound above is `max(3 x font size,
                                    // 30 pt)` — three ems at 10 pt type, six
                                    // word spaces — and every gap under it was
                                    // concatenated with nothing between. An OCR
                                    // layer positions each word with its own
                                    // `Tm`, so an entire magazine page came out
                                    // as `In1804,aspartofanerraticplot`, and
                                    // spaces survived only where a line join
                                    // put one there. The comment above says
                                    // such gaps are "left to the merger", and
                                    // they never reached it: continuing the
                                    // buffer is what kept them from it.
                                    //
                                    // Half a space-glyph advance is the same
                                    // bar `should_insert_space` applies when it
                                    // does get to see a seam, so the two levels
                                    // agree about what a word space is.
                                    let axis = (buffer.start_matrix.a * buffer.start_matrix.a
                                        + buffer.start_matrix.b * buffer.start_matrix.b)
                                        .sqrt()
                                        .max(1e-6);
                                    let space_pt = buffer.space_advance(cur_font_size);
                                    // Floored at a quarter em, the same
                                    // conservative bar `should_insert_space`
                                    // falls back to when it has no font. A
                                    // font may declare an unusually narrow
                                    // space glyph — 0.17 em in the fixture at
                                    // `tests/table_cell_word_seam.rs` — and
                                    // half of that is narrower than the
                                    // repositioning seams inside its own
                                    // words, so a bar derived from it alone
                                    // splits `Credit` into `Cre d it`. That
                                    // fixture is the proof no magnitude can
                                    // separate the two cases in general: its
                                    // intra-word seam is 1.75 pt and its real
                                    // word space 1.53 pt, the seam being the
                                    // WIDER of the two. What this rule may
                                    // decide is only the case that carries no
                                    // space glyph at all, and there a quarter
                                    // em is the floor that leaves such seams
                                    // alone.
                                    let word_space = widest_seam(space_pt, cur_font_size) * axis;
                                    // Horizontal runs only. ISO 32000-1:2008
                                    // §9.7.4.3 gives vertical writing mode an
                                    // axis convention the `(a, b)` row does not
                                    // describe, and `run_continuation_along`
                                    // already returns a raw `e` displacement
                                    // there rather than a displacement along
                                    // the writing axis — a quantity this
                                    // threshold does not describe. A tategaki
                                    // column set one `Tm` per glyph steps a
                                    // full em between glyphs, so measuring it
                                    // as a horizontal gap put a space between
                                    // every one of them.
                                    //
                                    // `along` is the displacement along Tm's
                                    // `(a, b)` row, in the same units as Tm's
                                    // translation — user space when the CTM is
                                    // identity (§9.4.2, `pdf.md:17262`).
                                    // `accumulated_width` is text space, the
                                    // unit glyph advances accumulate in
                                    // (§9.4.4). `axis = |(a, b)|` is the scale
                                    // that maps one onto the other. Comparing
                                    // them raw treated every continuation on a
                                    // `12 0 0 12 tx ty Tm` run (font size in
                                    // the matrix, `/F 1 Tf`) as a word space,
                                    // so a justified split of `for` came out
                                    // `fo r`. Assigning `along` back into
                                    // `accumulated_width` then mixed the
                                    // units for every later glyph too.
                                    buffer.end_at_the_last_glyph(along / axis, cur_font_size);
                                    let skipped = along - buffer.accumulated_width * axis;
                                    if buffer.wmode == 0
                                        && skipped > word_space
                                        && !buffer.unicode.is_empty()
                                        && !buffer.unicode.ends_with(char::is_whitespace)
                                    {
                                        buffer.unicode.push(' ');
                                        // The space stands for the skipped
                                        // distance, and `char_widths` carries
                                        // one entry per character of the text
                                        // (§9.4.4) — a space with no width
                                        // left the array a glyph short, and
                                        // every glyph after it was paired
                                        // with its neighbour's advance.
                                        buffer.char_widths.push(skipped / axis);
                                        // All of it is spacing: no glyph.
                                        buffer
                                            .char_extras
                                            .resize(buffer.char_widths.len() - 1, 0.0);
                                        buffer.char_extras.push(skipped / axis);
                                    } else if buffer.wmode == 0 && skipped != 0.0 {
                                        let next = buffer.char_widths.len();
                                        buffer.moves.push((next, skipped / axis));
                                    }
                                    // A vertical run's extent runs down the
                                    // column and is negative, as the glyph
                                    // advances added to it are (w1 < 0).
                                    buffer.accumulated_width = if buffer.wmode == 0 {
                                        along / axis
                                    } else {
                                        -along
                                    };
                                    true
                                },
                                None => false,
                            }
                        },
                        _ => false,
                    };

                if !is_continuation {
                    self.flush_tj_span_buffer()?;
                }

                let state = self.state_stack.current_mut();
                state.text_matrix = Matrix { a, b, c, d, e, f };
                state.text_line_matrix = state.text_matrix;
            },
            Operator::Td { tx, ty } => {
                // Flush Tj buffer before changing text position
                self.flush_tj_span_buffer()?;
                let state = self.state_stack.current_mut();
                // Per ISO 32000-1:2008 §9.4.2, Table 108:
                // Tlm_new = T(tx,ty) × Tlm_old
                // The translation is in text-line space, so it must be
                // pre-multiplied to be scaled by the existing Tlm transform.
                let tm = Matrix::translation(tx, ty);
                state.text_line_matrix = tm.multiply(&state.text_line_matrix);
                state.text_matrix = state.text_line_matrix;
            },
            Operator::TD { tx, ty } => {
                // Flush Tj buffer before changing text position
                self.flush_tj_span_buffer()?;

                // TD is like Td but also sets leading
                let state = self.state_stack.current_mut();
                state.leading = -ty;
                // Per ISO 32000-1:2008 §9.4.2: Tlm_new = T(tx,ty) × Tlm_old
                let tm = Matrix::translation(tx, ty);
                state.text_line_matrix = tm.multiply(&state.text_line_matrix);
                state.text_matrix = state.text_line_matrix;
            },
            Operator::TStar => {
                // Flush Tj buffer before moving to next line
                self.flush_tj_span_buffer()?;

                // Move to start of next line (using leading)
                let leading = self.state_stack.current().leading;
                let state = self.state_stack.current_mut();
                // Per ISO 32000-1:2008 §9.4.2: Tlm_new = T(0,-TL) × Tlm_old
                let tm = Matrix::translation(0.0, -leading);
                state.text_line_matrix = tm.multiply(&state.text_line_matrix);
                state.text_matrix = state.text_line_matrix;
            },

            // Text showing operators
            Operator::Tj { text } => {
                // Note: We do NOT skip /Artifact content here.
                // Many PDFs incorrectly mark page content as artifacts.
                // For tagged PDFs, the structure tree already excludes artifacts
                // via MCID mapping, so no filtering is needed at extractor level.
                self.show_string(&text)?;
            },
            Operator::TJ { array } => {
                self.show_text_array(&array)?;
            },
            Operator::Quote { text } => {
                // ' operator: Move to next line (T*) and show text (Tj)
                // Flush any pending span buffer before line break
                self.flush_tj_span_buffer()?;

                let leading = self.state_stack.current().leading;
                {
                    let state = self.state_stack.current_mut();
                    // Per ISO 32000-1:2008 §9.4.2: Tlm_new = T(0,-TL) × Tlm_old
                    let tm = Matrix::translation(0.0, -leading);
                    state.text_line_matrix = tm.multiply(&state.text_line_matrix);
                    state.text_matrix = state.text_line_matrix;
                }

                // Then shown as `Tj` shows it (Table 109), an enclosing
                // ActualText included (§14.9.4).
                self.show_string(&text)?;
            },
            Operator::DoubleQuote {
                word_space,
                char_space,
                text,
            } => {
                // " operator: Set spacing, move to next line (T*), and show text (Tj)
                // Flush any pending span buffer before line break
                self.flush_tj_span_buffer()?;

                {
                    let state = self.state_stack.current_mut();
                    state.word_space = word_space;
                    state.char_space = char_space;
                    let leading = state.leading;
                    // Per ISO 32000-1:2008 §9.4.2: Tlm_new = T(0,-TL) × Tlm_old
                    let tm = Matrix::translation(0.0, -leading);
                    state.text_line_matrix = tm.multiply(&state.text_line_matrix);
                    state.text_matrix = state.text_line_matrix;
                }

                // Then shown as `Tj` shows it (Table 109), an enclosing
                // ActualText included (§14.9.4).
                self.show_string(&text)?;
            },

            // Text state parameters
            Operator::Tc { char_space } => {
                self.state_stack.current_mut().char_space = char_space;
            },
            Operator::Tw { word_space } => {
                self.state_stack.current_mut().word_space = word_space;
            },
            Operator::Tz { scale } => {
                self.state_stack.current_mut().horizontal_scaling = scale;
            },
            Operator::TL { leading } => {
                self.state_stack.current_mut().leading = leading;
            },
            Operator::Ts { rise } => {
                self.state_stack.current_mut().text_rise = rise;
            },
            Operator::Tr { render } => {
                // A run is not split where its rendering mode changes between
                // inked modes (§9.3.6, fill, stroke, clip): splitting broke
                // runs whose glyphs alternate them into pieces that reading
                // order then interleaved with neighbouring text. Where text
                // turns visible or invisible (modes 3 and 7 paint nothing),
                // the run ends: shown and hidden text are never one span, so
                // a caller that leaves invisible text out finds it apart (the
                // span merge joins white space back across the seam).
                let buffered = self.tj_span_buffer.as_ref().map(|b| b.render_mode);
                if buffered.is_some_and(|m| is_invisible_mode(m) != is_invisible_mode(render)) {
                    self.flush_tj_span_buffer()?;
                }
                self.state_stack.current_mut().render_mode = render;
            },

            // Graphics state operators
            Operator::SaveState => {
                // Flush the Tj span buffer before pushing graphics state.
                // q/Q wraps a graphics-state block; restoring after Q can
                // re-set the CTM to an earlier value, leaving the
                // captured user_pos inside the buffer out of sync with
                // the active CTM. Flush so each q/Q block emits its
                // own clean cluster.
                self.flush_tj_span_buffer()?;
                let stored = !self.state_stack.at_save_bound();
                self.state_stack.save();
                if stored {
                    self.saved_fonts
                        .push((self.state_stack.depth(), self.cached_current_font.clone()));
                }
            },
            Operator::RestoreState => {
                self.flush_tj_span_buffer()?;
                self.state_stack.restore();
                // A clip that no path was given for is not one of the state outside.
                self.clip_asked_for = None;
                // The font object saved with the restored state. A `Q` the
                // floor refuses, or one of a level past the stack's bound,
                // restores no state, and the font stays as it is.
                let depth = self.state_stack.depth();
                while self
                    .saved_fonts
                    .last()
                    .is_some_and(|(level, _)| *level > depth)
                {
                    if let Some((_, font)) = self.saved_fonts.pop() {
                        self.cached_current_font = font;
                    }
                }
                // Re-evaluate ink exclusion for the restored color space
                if !self.excluded_inks.is_empty() {
                    let cs = self.state_stack.current().fill_color_space.clone();
                    self.inside_excluded_ink = self.is_excluded_ink_color_space(&cs);
                }
            },
            Operator::Cm { a, b, c, d, e, f } => {
                // Flush the Tj span buffer before changing the CTM.
                // The buffer captured `user_pos_x`/`user_pos_y` and
                // `user_h_scale` from the CTM in effect when it was
                // created (TjBuffer::new at the first Tj after BT).
                // Non-conforming PDFs can issue cm operators inside
                // a text object — typically when figure / chart text
                // runs alternate `cm` for position with text
                // operators in the same BT/ET block. Without a
                // flush, subsequent Tj chars get a position derived
                // from the new CTM while the buffer still reports
                // the stale `user_pos`, dropping the cluster off
                // the page in the worst case. Flushing here emits
                // the current cluster at its captured position and
                // the next Tj creates a fresh buffer under the new
                // CTM. Spec basis: §9.4 lists cm as general
                // graphics state, not formally allowed inside
                // BT/ET, but conforming readers must process it.
                self.flush_tj_span_buffer()?;
                let state = self.state_stack.current_mut();
                let new_ctm = Matrix { a, b, c, d, e, f };
                // PDF spec ISO 32000-1:2008 §8.3.4: cm concatenates as M_cm × CTM
                state.ctm = new_ctm.multiply(&state.ctm);
            },

            // Color operators
            Operator::SetFillRgb { r, g, b } => {
                // rg operator implicitly sets DeviceRGB — a process color.
                self.inside_excluded_ink = false;
                // A run in another ink ([`same_ink`]) is a span of its own.
                let rgb = self.device_rgb("DefaultRGB", &[r, g, b]);
                if !same_ink(self.state_stack.current().fill_color_rgb, rgb) {
                    self.flush_tj_span_buffer()?;
                }
                self.state_stack.current_mut().fill_color_rgb = rgb;
            },
            Operator::SetStrokeRgb { r, g, b } => {
                let rgb = self.device_rgb("DefaultRGB", &[r, g, b]);
                self.state_stack.current_mut().stroke_color_rgb = rgb;
            },
            Operator::SetFillGray { gray } => {
                // g operator implicitly sets DeviceGray — a process color,
                // so clear any active ink exclusion.
                self.inside_excluded_ink = false;
                let rgb = self.device_rgb("DefaultGray", &[gray]);
                if !same_ink(self.state_stack.current().fill_color_rgb, rgb) {
                    self.flush_tj_span_buffer()?;
                }
                self.state_stack.current_mut().fill_color_rgb = rgb;
            },
            Operator::SetStrokeGray { gray } => {
                let rgb = self.device_rgb("DefaultGray", &[gray]);
                self.state_stack.current_mut().stroke_color_rgb = rgb;
            },
            Operator::SetFillCmyk { c, m, y, k } => {
                // k operator implicitly sets DeviceCMYK — a process color.
                self.inside_excluded_ink = false;
                let rgb = self.device_cmyk_rgb(c, m, y, k);
                if !same_ink(self.state_stack.current().fill_color_rgb, rgb) {
                    self.flush_tj_span_buffer()?;
                }
                let state = self.state_stack.current_mut();
                state.fill_color_cmyk = Some((c, m, y, k));
                state.fill_color_rgb = rgb;
            },
            Operator::SetStrokeCmyk { c, m, y, k } => {
                // Text reads the stroke colour only for a glyph it sets with
                // its colours (a synthetic space, a replacement text), so
                // where no `/DefaultCMYK` makes it depend on the resources
                // it is converted when read: converting it here built the
                // output intent's colour transform for a page that strokes
                // only rules.
                let rgb = if self.default_space_plan("DefaultCMYK").is_some() {
                    self.device_cmyk_rgb(c, m, y, k)
                } else {
                    STROKE_NOT_CONVERTED
                };
                let state = self.state_stack.current_mut();
                state.stroke_color_cmyk = Some((c, m, y, k));
                state.stroke_color_rgb = rgb;
            },

            // Color space operators
            Operator::SetFillColorSpace { name } => {
                // Check for excluded ink before mutating state (needs &self)
                let ink_excluded = self.is_excluded_ink_color_space(&name);
                self.inside_excluded_ink = ink_excluded;
                if ink_excluded {
                    log::debug!(
                        "Fill color space {:?} matches excluded ink, suppressing text",
                        name
                    );
                }

                // §8.6.8: setting a colour space sets its initial colour —
                // black in a device or CIE-based space, the full tint of a
                // Separation or DeviceN space, index 0 of an Indexed one.
                let space = self.color_space_plan(&name);
                let initial = space.as_deref().and_then(|s| s.initial(self.document));
                let state = self.state_stack.current_mut();
                state.fill_color_space = name.clone();
                state.fill_color_space_resolved = space;
                state.fill_color_rgb = initial.map_or((0.0, 0.0, 0.0), |c| c.rgb);
                state.fill_color_cmyk = initial.and_then(|c| c.cmyk);
            },
            Operator::SetStrokeColorSpace { name } => {
                let space = self.color_space_plan(&name);
                let initial = space.as_deref().and_then(|s| s.initial(self.document));
                let state = self.state_stack.current_mut();
                state.stroke_color_space = name.clone();
                state.stroke_color_space_resolved = space;
                state.stroke_color_rgb = initial.map_or((0.0, 0.0, 0.0), |c| c.rgb);
                state.stroke_color_cmyk = initial.and_then(|c| c.cmyk);
            },
            Operator::SetFillColor { components } => {
                // Set fill color using components in current fill color space
                // §8.6.5.6: a device colour is in the page's Default* space.
                let device_default = self.current_device_default_colour(true, &components);
                let state = self.state_stack.current_mut();
                // A space the page defines converts by its own definition
                // (§8.6.5, §8.6.6): the resource's name says nothing of its
                // family, so a space named `Lab` or `Separation` is not
                // converted by that name.
                let own_conversion = if matches!(
                    state.fill_color_space.as_str(),
                    "DeviceGray" | "DeviceRGB" | "DeviceCMYK"
                ) {
                    device_default
                } else {
                    let resolved = state.fill_color_space_resolved.clone();
                    resolved
                        .as_deref()
                        .and_then(|space| space.convert(self.document, &components))
                };
                if let Some(color) = own_conversion {
                    state.fill_color_rgb = color.rgb;
                    state.fill_color_cmyk = color.cmyk;
                } else if keeps_colour(&state.fill_color_space, &state.fill_color_space_resolved) {
                    // No colour of its own, or none the engine gives exactly:
                    // the colour is left as it was rather than guessed.
                } else {
                    match state.fill_color_space.as_str() {
                        "DeviceGray" | "CalGray" if components.len() == 1 => {
                            let gray = components[0];
                            state.fill_color_rgb = (gray, gray, gray);
                        },
                        "DeviceRGB" | "CalRGB" if components.len() == 3 => {
                            state.fill_color_rgb = (components[0], components[1], components[2]);
                        },
                        "Lab" if components.len() == 3 => {
                            // CIE L*a*b* color space
                            // For now, treat as RGB (proper conversion requires whitepoint)
                            // L* is lightness (0-100), a* and b* are color opponents
                            // Simplified conversion: normalize and treat as RGB
                            let l = components[0] / 100.0;
                            state.fill_color_rgb = (l, l, l); // Simplified grayscale approximation
                            log::debug!(
                            "Lab color space simplified to grayscale (full conversion not yet implemented)"
                        );
                        },
                        "DeviceCMYK" if components.len() == 4 => {
                            state.fill_color_cmyk =
                                Some((components[0], components[1], components[2], components[3]));
                            state.fill_color_rgb = cmyk_to_rgb(
                                components[0],
                                components[1],
                                components[2],
                                components[3],
                            );
                        },
                        "ICCBased" => {
                            // ICC profile-based color space
                            // For now, assume RGB and use components directly
                            if components.len() == 3 {
                                state.fill_color_rgb =
                                    (components[0], components[1], components[2]);
                            } else if components.len() == 1 {
                                let gray = components[0];
                                state.fill_color_rgb = (gray, gray, gray);
                            } else if components.len() == 4 {
                                // Treat as CMYK
                                state.fill_color_cmyk = Some((
                                    components[0],
                                    components[1],
                                    components[2],
                                    components[3],
                                ));
                                state.fill_color_rgb = cmyk_to_rgb(
                                    components[0],
                                    components[1],
                                    components[2],
                                    components[3],
                                );
                            }
                            log::debug!(
                            "ICCBased color space using simplified conversion (ICC profile not processed)"
                        );
                        },
                        "Separation" if components.len() == 1 => {
                            // Separation color space (spot color)
                            // Component is tint value (0.0 = no ink, 1.0 = full ink)
                            // For now, treat as grayscale
                            let tint = components[0];
                            let gray = 1.0 - tint; // Inverted (0 tint = white, 1 tint = black)
                            state.fill_color_rgb = (gray, gray, gray);
                            log::debug!("Separation color space simplified to grayscale");
                        },
                        "DeviceN" if !components.is_empty() => {
                            // DeviceN color space (multiple colorants)
                            // For now, use simplified conversion
                            if components.len() == 4 {
                                state.fill_color_cmyk = Some((
                                    components[0],
                                    components[1],
                                    components[2],
                                    components[3],
                                ));
                                state.fill_color_rgb = cmyk_to_rgb(
                                    components[0],
                                    components[1],
                                    components[2],
                                    components[3],
                                );
                            } else {
                                // Use first component as grayscale
                                let gray = 1.0 - components[0];
                                state.fill_color_rgb = (gray, gray, gray);
                            }
                            log::debug!("DeviceN color space using simplified conversion");
                        },
                        _ => {
                            // A resource name resolved through /ColorSpace converts by
                            // its family (§8.6.3); the component count is the fallback.
                            let resolved = state.fill_color_space_resolved.clone();
                            let converted = resolved
                                .as_deref()
                                .and_then(|space| space.convert(self.document, &components));
                            if let Some(color) = converted {
                                state.fill_color_rgb = color.rgb;
                                state.fill_color_cmyk = color.cmyk;
                            } else {
                                // Named color space reference (e.g. "Cs1") or unknown —
                                // fall back by component count to avoid warn spam.
                                match components.len() {
                                    1 => {
                                        let gray = components[0];
                                        state.fill_color_rgb = (gray, gray, gray);
                                    },
                                    3 => {
                                        state.fill_color_rgb =
                                            (components[0], components[1], components[2]);
                                    },
                                    4 => {
                                        state.fill_color_cmyk = Some((
                                            components[0],
                                            components[1],
                                            components[2],
                                            components[3],
                                        ));
                                        state.fill_color_rgb = cmyk_to_rgb(
                                            components[0],
                                            components[1],
                                            components[2],
                                            components[3],
                                        );
                                    },
                                    _ => {},
                                }
                                log::debug!(
                                    "Unknown fill color space {:?} with {} components; \
                                 applied component-count fallback",
                                    state.fill_color_space,
                                    components.len()
                                );
                            }
                        },
                    }
                }
            },
            Operator::SetStrokeColor { components } => {
                // Set stroke color using components in current stroke color space
                // §8.6.5.6: a device colour is in the page's Default* space.
                let device_default = self.current_device_default_colour(false, &components);
                let state = self.state_stack.current_mut();
                // A space the page defines converts by its own definition
                // (§8.6.5, §8.6.6), whatever its resource is named, as the
                // fill colour does.
                let own_conversion = if matches!(
                    state.stroke_color_space.as_str(),
                    "DeviceGray" | "DeviceRGB" | "DeviceCMYK"
                ) {
                    device_default
                } else {
                    let resolved = state.stroke_color_space_resolved.clone();
                    resolved
                        .as_deref()
                        .and_then(|space| space.convert(self.document, &components))
                };
                if let Some(color) = own_conversion {
                    state.stroke_color_rgb = color.rgb;
                    state.stroke_color_cmyk = color.cmyk;
                } else if keeps_colour(
                    &state.stroke_color_space,
                    &state.stroke_color_space_resolved,
                ) {
                    // No colour of its own, or none the engine gives exactly:
                    // the colour is left as it was rather than guessed.
                } else {
                    match state.stroke_color_space.as_str() {
                        "DeviceGray" | "CalGray" if components.len() == 1 => {
                            let gray = components[0];
                            state.stroke_color_rgb = (gray, gray, gray);
                        },
                        "DeviceRGB" | "CalRGB" if components.len() == 3 => {
                            state.stroke_color_rgb = (components[0], components[1], components[2]);
                        },
                        "Lab" if components.len() == 3 => {
                            let l = components[0] / 100.0;
                            state.stroke_color_rgb = (l, l, l);
                            log::debug!("Lab stroke color space simplified to grayscale");
                        },
                        "DeviceCMYK" if components.len() == 4 => {
                            state.stroke_color_cmyk =
                                Some((components[0], components[1], components[2], components[3]));
                            state.stroke_color_rgb = cmyk_to_rgb(
                                components[0],
                                components[1],
                                components[2],
                                components[3],
                            );
                        },
                        "ICCBased" => {
                            if components.len() == 3 {
                                state.stroke_color_rgb =
                                    (components[0], components[1], components[2]);
                            } else if components.len() == 1 {
                                let gray = components[0];
                                state.stroke_color_rgb = (gray, gray, gray);
                            } else if components.len() == 4 {
                                state.stroke_color_cmyk = Some((
                                    components[0],
                                    components[1],
                                    components[2],
                                    components[3],
                                ));
                                state.stroke_color_rgb = cmyk_to_rgb(
                                    components[0],
                                    components[1],
                                    components[2],
                                    components[3],
                                );
                            }
                            log::debug!("ICCBased stroke color using simplified conversion");
                        },
                        "Separation" if components.len() == 1 => {
                            let tint = components[0];
                            let gray = 1.0 - tint;
                            state.stroke_color_rgb = (gray, gray, gray);
                            log::debug!("Separation stroke color simplified to grayscale");
                        },
                        "DeviceN" if !components.is_empty() => {
                            if components.len() == 4 {
                                state.stroke_color_cmyk = Some((
                                    components[0],
                                    components[1],
                                    components[2],
                                    components[3],
                                ));
                                state.stroke_color_rgb = cmyk_to_rgb(
                                    components[0],
                                    components[1],
                                    components[2],
                                    components[3],
                                );
                            } else {
                                let gray = 1.0 - components[0];
                                state.stroke_color_rgb = (gray, gray, gray);
                            }
                            log::debug!("DeviceN stroke color using simplified conversion");
                        },
                        _ => {
                            // A resource name resolved through /ColorSpace converts by
                            // its family (§8.6.3); the component count is the fallback.
                            let resolved = state.stroke_color_space_resolved.clone();
                            let converted = resolved
                                .as_deref()
                                .and_then(|space| space.convert(self.document, &components));
                            if let Some(color) = converted {
                                state.stroke_color_rgb = color.rgb;
                                state.stroke_color_cmyk = color.cmyk;
                            } else {
                                match components.len() {
                                    1 => {
                                        let gray = components[0];
                                        state.stroke_color_rgb = (gray, gray, gray);
                                    },
                                    3 => {
                                        state.stroke_color_rgb =
                                            (components[0], components[1], components[2]);
                                    },
                                    4 => {
                                        state.stroke_color_cmyk = Some((
                                            components[0],
                                            components[1],
                                            components[2],
                                            components[3],
                                        ));
                                        state.stroke_color_rgb = cmyk_to_rgb(
                                            components[0],
                                            components[1],
                                            components[2],
                                            components[3],
                                        );
                                    },
                                    _ => {},
                                }
                                log::debug!(
                                    "Unknown stroke color space {:?} with {} components; \
                                 applied component-count fallback",
                                    state.stroke_color_space,
                                    components.len()
                                );
                            }
                        },
                    }
                }
            },
            Operator::SetFillColorN { components, name } => {
                // Like SetFillColor, but also supports pattern color spaces
                if name.is_some() {
                    // Pattern color space - for now, just log and ignore
                    log::debug!("Pattern fill color not yet supported: {:?}", name);
                } else {
                    // Same logic as SetFillColor - supports all color spaces
                    // §8.6.5.6: a device colour is in the page's Default* space.
                    let device_default = self.current_device_default_colour(true, &components);
                    let state = self.state_stack.current_mut();
                    // A space the page defines converts by its own definition
                    // (§8.6.5, §8.6.6), whatever its resource is named.
                    let own_conversion = if matches!(
                        state.fill_color_space.as_str(),
                        "DeviceGray" | "DeviceRGB" | "DeviceCMYK"
                    ) {
                        device_default
                    } else {
                        let resolved = state.fill_color_space_resolved.clone();
                        resolved
                            .as_deref()
                            .and_then(|space| space.convert(self.document, &components))
                    };
                    if let Some(color) = own_conversion {
                        state.fill_color_rgb = color.rgb;
                        state.fill_color_cmyk = color.cmyk;
                    } else if keeps_colour(
                        &state.fill_color_space,
                        &state.fill_color_space_resolved,
                    ) {
                        // No colour of its own, or none the engine gives exactly:
                        // the colour is left as it was rather than guessed.
                    } else {
                        match state.fill_color_space.as_str() {
                            "DeviceGray" | "CalGray" if components.len() == 1 => {
                                let gray = components[0];
                                state.fill_color_rgb = (gray, gray, gray);
                            },
                            "DeviceRGB" | "CalRGB" if components.len() == 3 => {
                                state.fill_color_rgb =
                                    (components[0], components[1], components[2]);
                            },
                            "Lab" if components.len() == 3 => {
                                let l = components[0] / 100.0;
                                state.fill_color_rgb = (l, l, l);
                            },
                            "DeviceCMYK" if components.len() == 4 => {
                                state.fill_color_cmyk = Some((
                                    components[0],
                                    components[1],
                                    components[2],
                                    components[3],
                                ));
                                state.fill_color_rgb = cmyk_to_rgb(
                                    components[0],
                                    components[1],
                                    components[2],
                                    components[3],
                                );
                            },
                            "ICCBased" => {
                                if components.len() == 3 {
                                    state.fill_color_rgb =
                                        (components[0], components[1], components[2]);
                                } else if components.len() == 1 {
                                    let gray = components[0];
                                    state.fill_color_rgb = (gray, gray, gray);
                                } else if components.len() == 4 {
                                    state.fill_color_cmyk = Some((
                                        components[0],
                                        components[1],
                                        components[2],
                                        components[3],
                                    ));
                                    state.fill_color_rgb = cmyk_to_rgb(
                                        components[0],
                                        components[1],
                                        components[2],
                                        components[3],
                                    );
                                }
                            },
                            "Separation" if components.len() == 1 => {
                                let tint = components[0];
                                let gray = 1.0 - tint;
                                state.fill_color_rgb = (gray, gray, gray);
                            },
                            "DeviceN" if !components.is_empty() => {
                                if components.len() == 4 {
                                    state.fill_color_cmyk = Some((
                                        components[0],
                                        components[1],
                                        components[2],
                                        components[3],
                                    ));
                                    state.fill_color_rgb = cmyk_to_rgb(
                                        components[0],
                                        components[1],
                                        components[2],
                                        components[3],
                                    );
                                } else {
                                    let gray = 1.0 - components[0];
                                    state.fill_color_rgb = (gray, gray, gray);
                                }
                            },
                            _ => {
                                // A resource name resolved through /ColorSpace converts by
                                // its family (§8.6.3); the component count is the fallback.
                                let resolved = state.fill_color_space_resolved.clone();
                                let converted = resolved
                                    .as_deref()
                                    .and_then(|space| space.convert(self.document, &components));
                                if let Some(color) = converted {
                                    state.fill_color_rgb = color.rgb;
                                    state.fill_color_cmyk = color.cmyk;
                                } else {
                                    match components.len() {
                                        1 => {
                                            let gray = components[0];
                                            state.fill_color_rgb = (gray, gray, gray);
                                        },
                                        3 => {
                                            state.fill_color_rgb =
                                                (components[0], components[1], components[2]);
                                        },
                                        4 => {
                                            state.fill_color_cmyk = Some((
                                                components[0],
                                                components[1],
                                                components[2],
                                                components[3],
                                            ));
                                            state.fill_color_rgb = cmyk_to_rgb(
                                                components[0],
                                                components[1],
                                                components[2],
                                                components[3],
                                            );
                                        },
                                        _ => {},
                                    }
                                    log::debug!(
                                        "Unknown fill color space {:?} with {} components; \
                                     applied component-count fallback",
                                        state.fill_color_space,
                                        components.len()
                                    );
                                }
                            },
                        }
                    }
                }
            },
            Operator::SetStrokeColorN { components, name } => {
                // Like SetStrokeColor, but also supports pattern color spaces
                if name.is_some() {
                    // Pattern color space - for now, just log and ignore
                    log::debug!("Pattern stroke color not yet supported: {:?}", name);
                } else {
                    // Same logic as SetStrokeColor - supports all color spaces
                    // §8.6.5.6: a device colour is in the page's Default* space.
                    let device_default = self.current_device_default_colour(false, &components);
                    let state = self.state_stack.current_mut();
                    // A space the page defines converts by its own definition
                    // (§8.6.5, §8.6.6), whatever its resource is named.
                    let own_conversion = if matches!(
                        state.stroke_color_space.as_str(),
                        "DeviceGray" | "DeviceRGB" | "DeviceCMYK"
                    ) {
                        device_default
                    } else {
                        let resolved = state.stroke_color_space_resolved.clone();
                        resolved
                            .as_deref()
                            .and_then(|space| space.convert(self.document, &components))
                    };
                    if let Some(color) = own_conversion {
                        state.stroke_color_rgb = color.rgb;
                        state.stroke_color_cmyk = color.cmyk;
                    } else if keeps_colour(
                        &state.stroke_color_space,
                        &state.stroke_color_space_resolved,
                    ) {
                        // No colour of its own, or none the engine gives exactly:
                        // the colour is left as it was rather than guessed.
                    } else {
                        match state.stroke_color_space.as_str() {
                            "DeviceGray" | "CalGray" if components.len() == 1 => {
                                let gray = components[0];
                                state.stroke_color_rgb = (gray, gray, gray);
                            },
                            "DeviceRGB" | "CalRGB" if components.len() == 3 => {
                                state.stroke_color_rgb =
                                    (components[0], components[1], components[2]);
                            },
                            "Lab" if components.len() == 3 => {
                                let l = components[0] / 100.0;
                                state.stroke_color_rgb = (l, l, l);
                            },
                            "DeviceCMYK" if components.len() == 4 => {
                                state.stroke_color_cmyk = Some((
                                    components[0],
                                    components[1],
                                    components[2],
                                    components[3],
                                ));
                                state.stroke_color_rgb = cmyk_to_rgb(
                                    components[0],
                                    components[1],
                                    components[2],
                                    components[3],
                                );
                            },
                            "ICCBased" => {
                                if components.len() == 3 {
                                    state.stroke_color_rgb =
                                        (components[0], components[1], components[2]);
                                } else if components.len() == 1 {
                                    let gray = components[0];
                                    state.stroke_color_rgb = (gray, gray, gray);
                                } else if components.len() == 4 {
                                    state.stroke_color_cmyk = Some((
                                        components[0],
                                        components[1],
                                        components[2],
                                        components[3],
                                    ));
                                    state.stroke_color_rgb = cmyk_to_rgb(
                                        components[0],
                                        components[1],
                                        components[2],
                                        components[3],
                                    );
                                }
                            },
                            "Separation" if components.len() == 1 => {
                                let tint = components[0];
                                let gray = 1.0 - tint;
                                state.stroke_color_rgb = (gray, gray, gray);
                            },
                            "DeviceN" if !components.is_empty() => {
                                if components.len() == 4 {
                                    state.stroke_color_cmyk = Some((
                                        components[0],
                                        components[1],
                                        components[2],
                                        components[3],
                                    ));
                                    state.stroke_color_rgb = cmyk_to_rgb(
                                        components[0],
                                        components[1],
                                        components[2],
                                        components[3],
                                    );
                                } else {
                                    let gray = 1.0 - components[0];
                                    state.stroke_color_rgb = (gray, gray, gray);
                                }
                            },
                            _ => {
                                // A resource name resolved through /ColorSpace converts by
                                // its family (§8.6.3); the component count is the fallback.
                                let resolved = state.stroke_color_space_resolved.clone();
                                let converted = resolved
                                    .as_deref()
                                    .and_then(|space| space.convert(self.document, &components));
                                if let Some(color) = converted {
                                    state.stroke_color_rgb = color.rgb;
                                    state.stroke_color_cmyk = color.cmyk;
                                } else {
                                    match components.len() {
                                        1 => {
                                            let gray = components[0];
                                            state.stroke_color_rgb = (gray, gray, gray);
                                        },
                                        3 => {
                                            state.stroke_color_rgb =
                                                (components[0], components[1], components[2]);
                                        },
                                        4 => {
                                            state.stroke_color_cmyk = Some((
                                                components[0],
                                                components[1],
                                                components[2],
                                                components[3],
                                            ));
                                            state.stroke_color_rgb = cmyk_to_rgb(
                                                components[0],
                                                components[1],
                                                components[2],
                                                components[3],
                                            );
                                        },
                                        _ => {},
                                    }
                                    log::debug!(
                                        "Unknown stroke color space {:?} with {} components; \
                                     applied component-count fallback",
                                        state.stroke_color_space,
                                        components.len()
                                    );
                                }
                            },
                        }
                    }
                }
            },

            // Line style operators
            Operator::SetLineCap { cap_style } => {
                self.state_stack.current_mut().line_cap = cap_style;
            },
            Operator::SetLineJoin { join_style } => {
                self.state_stack.current_mut().line_join = join_style;
            },
            Operator::SetMiterLimit { limit } => {
                self.state_stack.current_mut().miter_limit = limit;
            },
            Operator::SetRenderingIntent { intent } => {
                self.state_stack.current_mut().rendering_intent = intent.clone();
            },
            Operator::SetFlatness { tolerance } => {
                self.state_stack.current_mut().flatness = tolerance;
            },
            Operator::SetExtGState { dict_name } => {
                // ISO 32000-1:2008 §8.4.5, Table 58: `gs` sets every
                // parameter the dictionary names. Text reads only its font
                // (`/Font [font size]` is `Tf`); the stroke parameters, the
                // dash and the rest change no text, so they are not read.
                let font = match (self.document, self.resources.as_deref()) {
                    (Some(doc), Some(resources)) => {
                        crate::content::ext_gstate::ext_gstate_dict(resources, &dict_name, doc)
                            .and_then(|d| {
                                d.as_dict()
                                    .and_then(|d| crate::content::ext_gstate::font_of(d, doc))
                            })
                    },
                    _ => None,
                };
                if let Some((font_ref, size)) = font {
                    if let Some(name) = self.font_name_for_ref(font_ref) {
                        self.select_font(name, size)?;
                    }
                }
            },
            Operator::PaintShading { name } => {
                // Shading operator - paint gradient/shading pattern
                // PDF Spec: ISO 32000-1:2008, Section 8.7.4.3
                //
                // Shading patterns define smooth color gradients and can be:
                // Type 1: Function-based shading
                // Type 2: Axial shading (linear gradient)
                // Type 3: Radial shading (circular gradient)
                // Type 4-7: Mesh-based shadings (Gouraud, Coons patch, tensor-product)
                //
                // For text extraction, shading patterns don't affect text content.
                // Full implementation would require rendering the gradient for visual output.
                log::debug!(
                    "Shading pattern '{}' referenced (gradients not rendered in text extraction)",
                    name
                );
            },
            Operator::InlineImage { dict, data } => {
                // Inline image operator - embedded image in content stream
                // PDF Spec: ISO 32000-1:2008, Section 8.9.7 - Inline Images
                //
                // Inline images are small images embedded directly in the content stream
                // using the BI...ID...EI sequence, rather than referenced as XObjects.
                //
                // For text extraction, inline images don't contribute to text content.
                // They would be rendered for visual output or extracted separately
                // for image extraction functionality.
                //
                // Common dictionary keys (abbreviated):
                // - W: Width, H: Height
                // - CS: ColorSpace (DeviceRGB, DeviceGray, etc.)
                // - BPC: BitsPerComponent
                // - F: Filter (FlateDecode, DCTDecode, etc.)
                let width = dict
                    .get("W")
                    .and_then(|obj| match obj {
                        Object::Integer(i) => Some(*i),
                        _ => None,
                    })
                    .unwrap_or(0);
                let height = dict
                    .get("H")
                    .and_then(|obj| match obj {
                        Object::Integer(i) => Some(*i),
                        _ => None,
                    })
                    .unwrap_or(0);
                log::debug!(
                    "Inline image encountered: {}x{} pixels, {} bytes of data (not rendered in text extraction)",
                    width,
                    height,
                    data.len()
                );
            },

            // Text object operators (BT/ET)
            // PDF Spec ISO 32000-1:2008, Section 9.4.1:
            // "At the beginning of a text object, Tm and Tlm shall be
            // initialized to the identity matrix."
            Operator::BeginText => {
                let state = self.state_stack.current_mut();
                state.text_matrix = Matrix::identity();
                state.text_line_matrix = Matrix::identity();
            },
            Operator::EndText => {
                // Flush any pending text buffer at end of text object
                self.flush_tj_span_buffer()?;
            },

            // Marked content operators - for tagged PDF structure
            // PDF Spec: ISO 32000-1:2008, Section 14.6 - Marked Content
            // These operators define logical structure and accessibility metadata.
            // Per PDF Spec Section 14.6, we track artifact status to filter out
            // non-text content (headers, footers, watermarks, resource paths).
            Operator::BeginMarkedContent { tag } => {
                // Flush the Tj span buffer at the marked-content boundary
                // (ISO 32000-1:2008 §14.6). Without this, consecutive Tj
                // operators that straddle a BMC/BDC/EMC boundary get
                // glued into a single span whose `mcid` reflects only
                // the FIRST Tj — fusing two structurally-distinct
                // elements and breaking every downstream consumer that
                // relies on MCID identity (structure-tree reading
                // order, tree-scope ActualText suppression,
                // table-cell membership).
                // An open `/ActualText` replacement stands for the whole sequence,
                // nested marked content included (§14.9.4): it is flushed at
                // its own scope's `EMC`, not here.
                if self.actual_text_run_depth.is_none() {
                    self.flush_tj_span_buffer()?;
                }
                if tag == "ReversedChars" {
                    self.saw_reversed_chars = true;
                }
                // BMC doesn't have properties, but the tag can indicate artifacts
                let is_artifact = tag == "Artifact";
                self.next_bdc_seq = self.next_bdc_seq.saturating_add(1);
                if tag == "ReversedChars" {
                    self.reversed_chars_depth += 1;
                }
                self.marked_content_stack.push(MarkedContentContext {
                    tag: tag.clone(),
                    is_artifact,
                    // A bare `/Artifact BMC` is a generic artifact (§14.8.2.2.2).
                    artifact_type: is_artifact.then_some(ArtifactType::Generic),
                    pagination_by_position: false,
                    actual_text: None, // BMC doesn't have ActualText
                    actual_text_emitted: false,
                    expansion: None,          // BMC doesn't have expansion
                    is_excluded_layer: false, // BMC cannot carry OCG properties
                    own_mcid: None,           // BMC carries no MCID
                    bdc_seq: self.next_bdc_seq,
                });
                self.update_artifact_state();
                self.update_layer_state();

                if is_artifact {
                    log::debug!("Entered /Artifact marked content (BMC, no subtype)");
                }
            },

            Operator::BeginMarkedContentDict { tag, properties } => {
                // See `BeginMarkedContent` for the rationale; same
                // reasoning applies to BDC, an open replacement included.
                if self.actual_text_run_depth.is_none() {
                    self.flush_tj_span_buffer()?;
                }
                // BDC can have properties including MCID, artifact indicators, ActualText, and expansion
                // Properties can be an inline dictionary or a name referencing /Properties resource
                let mut actual_text = None;
                let mut artifact_type = None;
                let mut expansion = None;
                let mut own_mcid: Option<u32> = None;

                let mut is_excluded_layer = false;
                let mut pagination_by_position = false;

                let resources = self.resources.clone();
                let found = self.resolve_bdc_properties(&properties, resources.as_deref());
                if let Some(props_dict) = found.as_deref().and_then(Object::as_dict) {
                    if let Some(mcid_obj) = props_dict.get("MCID") {
                        if let Some(mcid) = mcid_obj.as_integer() {
                            // A content id is a non-negative integer below
                            // 2^31; the upper half of the range is the
                            // stand-in ids of annotations the structure tree
                            // places (see `object_reference_mcid`). An id
                            // outside it cannot be told from one of those,
                            // and `as u32` would wrap a negative one into it.
                            match i32::try_from(mcid).ok().and_then(|m| u32::try_from(m).ok()) {
                                Some(m) => {
                                    own_mcid = Some(m);
                                    self.current_mcid = Some(m);
                                    log::debug!("Entered marked content with MCID: {}", m);
                                },
                                None => {
                                    let warning = crate::extractors::warnings::Warning {
                                        category:
                                            crate::extractors::warnings::WarningCategory::ContentSkipped,
                                        page: None,
                                        message: format!(
                                            "a marked-content id of {mcid} is outside the range a \
                                             content stream can number (0 to 2^31 - 1); the run is \
                                             read as unmarked"
                                        ),
                                        spec_section: Some("14.7.4.2"),
                                    };
                                    match self.document {
                                        Some(doc) => doc.push_structured_warning(warning),
                                        None => crate::extractors::warnings::push_global_warning(
                                            warning,
                                        ),
                                    }
                                },
                            }
                        }
                    }

                    if let Some(actual_text_obj) = props_dict.get("ActualText") {
                        if let Some(text) = actual_text_obj
                            .as_string()
                            .and_then(|bytes| self.property_text(bytes))
                        {
                            actual_text = Some(Arc::from(text));
                            log::debug!("Marked content has ActualText: {:?}", actual_text);
                            // Record that this MCID's in-stream
                            // /ActualText is the authoritative
                            // replacement (MC-scope wins over any
                            // ancestor's struct-tree-scope
                            // /ActualText).
                            if let Some(mcid) = self.current_mcid {
                                self.mc_actualtext_mcids.insert(mcid);
                            }
                        }
                    }

                    if let Some(expansion_obj) = props_dict.get("E") {
                        if let Some(text) = expansion_obj
                            .as_string()
                            .and_then(|bytes| self.property_text(bytes))
                        {
                            expansion = Some(text);
                            log::debug!("Marked content has expansion /E: {:?}", expansion);
                        }
                    }

                    if tag == "Artifact" {
                        artifact_type = Self::parse_artifact_type(props_dict);
                        if artifact_type == Some(ArtifactType::Pagination(PaginationSubtype::Other))
                            && Self::pagination_names_no_role(props_dict)
                        {
                            // The artifact's declared extent places the
                            // whole of it; without one, each run is placed
                            // where it is drawn.
                            match (Self::artifact_bbox(props_dict), self.pagination_page_box) {
                                (Some(extent), Some((page, rotate))) => {
                                    if let Some(role) =
                                        Self::pagination_role_at(&extent, &page, rotate)
                                    {
                                        artifact_type = Some(ArtifactType::Pagination(role));
                                    }
                                },
                                _ => pagination_by_position = true,
                            }
                        }
                    }

                    // OCG / OCMD (Optional Content) filtering.
                    // Per ISO 32000-1:2008 Section 8.11.2:
                    //  - Direct OCG: << /Type /OCG /Name /LayerName >>
                    //  - OCMD:       << /Type /OCMD /OCGs [refs...] /P /policy >>
                    //  - Evaluated whatever is off: an OCMD's /VE or /P can hide
                    //    content while every group is on (§8.11.2.2), and the
                    //    group is matched by its reference, not its name.
                    if tag == "OC" {
                        is_excluded_layer = crate::optional_content::resolve_and_check_ocg_excluded(
                            &properties,
                            self.resources.as_deref(),
                            self.document,
                            &self.excluded_layers,
                        );
                    }
                    // A group that declares its content a page element
                    // (/Usage /PageElement, Table 102) is pagination or
                    // artwork whether it is on or off.
                    if tag == "OC" {
                        use crate::optional_content::PageElement;
                        artifact_type = match crate::optional_content::declared_page_element(
                            &properties,
                            self.resources.as_deref(),
                            self.document,
                        ) {
                            // Table 102 (/HF): header or footer content,
                            // which of the two told by where it is drawn.
                            Some(PageElement::HeaderFooter) => {
                                pagination_by_position = true;
                                Some(ArtifactType::Pagination(PaginationSubtype::Other))
                            },
                            // FG, BG and L: Table 102 calls the group a
                            // pagination artifact; the library reads such
                            // artwork after the page and, being declared by
                            // usage rather than by marked content, does not
                            // let a deleting consumer drop it.
                            Some(PageElement::Artwork) => Some(ArtifactType::InferredOverlay),
                            None => None,
                        };
                    }
                }

                // Check if this is an artifact (per PDF Spec Section 14.6)
                let is_artifact = tag == "Artifact" || (tag == "OC" && artifact_type.is_some());
                self.next_bdc_seq = self.next_bdc_seq.saturating_add(1);
                if tag == "ReversedChars" {
                    self.reversed_chars_depth += 1;
                }
                self.marked_content_stack.push(MarkedContentContext {
                    tag: tag.clone(),
                    is_artifact,
                    artifact_type: if is_artifact && artifact_type.is_none() {
                        Some(ArtifactType::Generic)
                    } else {
                        artifact_type.clone()
                    },
                    pagination_by_position,
                    actual_text,
                    actual_text_emitted: false,
                    expansion,
                    is_excluded_layer,
                    own_mcid,
                    bdc_seq: self.next_bdc_seq,
                });
                self.update_artifact_state();
                self.update_layer_state();

                if is_artifact {
                    if let Some(ref atype) = artifact_type {
                        log::debug!("Entered /Artifact marked content: {:?}", atype);
                    } else {
                        log::debug!("Entered /Artifact marked content (no type specified)");
                    }
                }
            },

            Operator::EndMarkedContent => {
                // Flush the Tj span buffer at the marked-content
                // boundary; see `BeginMarkedContent` for the
                // rationale. An open `/ActualText` replacement is flushed
                // only at the end of the scope that carries it.
                if self
                    .actual_text_run_depth
                    .is_none_or(|depth| depth == self.marked_content_stack.len())
                {
                    self.flush_tj_span_buffer()?;
                }
                // EMC ends the current marked content sequence.
                // Pop the stack THEN restore `current_mcid` from the
                // nearest enclosing BDC that carried `/MCID` — per
                // ISO 32000-1:2008 §14.6, marked-content sequences
                // nest, and a `Tj` issued after an inner EMC must
                // attribute to its enclosing scope. Blanking
                // `current_mcid` here would orphan that `Tj`'s span
                // (MAJOR-1 regression #...).
                if self.marked_content_stack.len() <= self.form_mc_floor {
                    self.form_mc_breached = true;
                }
                if let Some(popped) = self.marked_content_stack.pop() {
                    if popped.tag == "ReversedChars" {
                        self.reversed_chars_depth = self.reversed_chars_depth.saturating_sub(1);
                    }
                    self.update_artifact_state();
                    self.update_layer_state();
                }
                let restored = match self.mark_inherit_top() {
                    Some(top) => top
                        .and_then(|m| m.mcid_owner)
                        .and_then(|i| self.marked_content_stack.get(i))
                        .and_then(|ctx| ctx.own_mcid),
                    None => self
                        .marked_content_stack
                        .iter()
                        .rev()
                        .find_map(|ctx| ctx.own_mcid),
                };
                if let Some(prev) = self.current_mcid {
                    log::debug!(
                        "Exited marked content with MCID: {} -> restoring to {:?}",
                        prev,
                        restored
                    );
                }
                self.current_mcid = restored;
            },

            // XObject operator - Process Form XObjects for text extraction
            Operator::Do { name } => {
                // Flush the Tj span buffer before invoking a Form XObject.
                // `process_xobject` applies the form's /Matrix to the CTM
                // (§8.10.1) and may execute cm/Tm operators inside the
                // form's content stream. The buffer's captured user_pos
                // would no longer correspond to the CTM in effect when
                // the form's text is emitted, so subsequent Tj chars
                // would be stitched into the wrong cluster.
                self.flush_tj_span_buffer()?;

                // Process Form XObjects to extract text from reusable content.
                // Form XObjects can contain text that is not duplicated in the main stream.
                // We track processed XObjects to avoid infinite loops and duplicates.
                if let Err(e) = self.process_xobject(&name) {
                    // Log error but continue processing - don't fail the entire extraction
                    log::warn!("Failed to process XObject '{}': {}", name, e);
                    crate::extractors::warnings::note_content_left_unread();
                }
            },

            // The current path, followed only as far as a clip needs it
            // (§8.5.2): its rectangles, and whether anything else is in it.
            Operator::Rectangle {
                x,
                y,
                width,
                height,
            } => {
                let ctm = self.state_stack.current().ctm;
                self.extend_clip_path_bounds(
                    &ctm,
                    &[
                        (x, y),
                        (x + width, y),
                        (x, y + height),
                        (x + width, y + height),
                    ],
                );
                match clip_rect_on_page(&ctm, x, y, width, height) {
                    // A path of more rectangles than a region is followed in
                    // bounds no region this reader judges.
                    Some(r) if self.clip_path_rects.len() < MAX_TEXT_CLIP_RECTS => {
                        self.clip_path_rects.push(r)
                    },
                    _ => self.clip_path_other = true,
                }
                self.clip_path_begun = true;
            },
            Operator::MoveTo { x, y } => {
                let ctm = self.state_stack.current().ctm;
                self.extend_clip_path_bounds(&ctm, &[(x, y)]);
                self.clip_path_other = true;
                self.clip_path_begun = true;
            },
            Operator::LineTo { x, y } => {
                let ctm = self.state_stack.current().ctm;
                self.extend_clip_path_bounds(&ctm, &[(x, y)]);
                self.clip_path_other = true;
                self.clip_path_unbegun_segment |= !self.clip_path_begun;
            },
            Operator::CurveTo {
                x1,
                y1,
                x2,
                y2,
                x3,
                y3,
            } => {
                let ctm = self.state_stack.current().ctm;
                self.extend_clip_path_bounds(&ctm, &[(x1, y1), (x2, y2), (x3, y3)]);
                self.clip_path_other = true;
                self.clip_path_unbegun_segment |= !self.clip_path_begun;
            },
            Operator::CurveToV { x2, y2, x3, y3 }
            | Operator::CurveToY {
                x1: x2,
                y1: y2,
                x3,
                y3,
            } => {
                let ctm = self.state_stack.current().ctm;
                self.extend_clip_path_bounds(&ctm, &[(x2, y2), (x3, y3)]);
                self.clip_path_other = true;
                self.clip_path_unbegun_segment |= !self.clip_path_begun;
            },
            // Closing a subpath adds no point: after `re` it changes nothing.
            Operator::ClosePath => {},
            Operator::ClipNonZero | Operator::ClipEvenOdd => {
                self.clip_asked_for = Some(matches!(op, Operator::ClipEvenOdd));
            },
            Operator::Stroke
            | Operator::Fill
            | Operator::FillEvenOdd
            | Operator::CloseAndStroke
            | Operator::CloseFillStroke
            | Operator::FillStroke
            | Operator::FillStrokeEvenOdd
            | Operator::CloseFillStrokeEvenOdd
            | Operator::EndPath => {
                // One without a path leaves the clip to the next, as where it is drawn.
                let has_path = self.clip_path_other || !self.clip_path_rects.is_empty();
                if let Some(even_odd) = self.clip_asked_for.take_if(|_| has_path) {
                    self.flush_tj_span_buffer()?;
                    self.apply_clip_path(even_odd);
                }
                self.clip_path_rects.clear();
                self.clip_path_other = false;
                self.clip_path_bounds = None;
                self.clip_path_points.clear();
                self.clip_path_begun = false;
                self.clip_path_unbegun_segment = false;
            },

            // Other operators we don't need for text extraction
            _ => {
                // Ignore image and other operators
            },
        }

        Ok(())
    }

    /// Make the current path the clip it asks for (§8.5.4): the region left
    /// visible is intersected with the path's. A path of rectangles bounds a
    /// region by their union (under the even-odd rule only when they do not
    /// overlap, where the two rules agree); any other path, or a union too
    /// fine to follow, leaves the region as it was, so no glyph is judged
    /// hidden by a clip whose shape this reader does not know.
    fn apply_clip_path(&mut self, even_odd: bool) {
        let rects = std::mem::take(&mut self.clip_path_rects);
        let other = std::mem::replace(&mut self.clip_path_other, false);
        self.measure_clip_path_bounds();
        let bounds = self.clip_path_bounds.take();
        // A path one of whose segments came before any `m` or `re` was read
        // from its middle: its shape is unknown here, and it hides nothing.
        if std::mem::replace(&mut self.clip_path_unbegun_segment, false) {
            self.clips_unfollowed += 1;
            return;
        }
        let exact = !other
            && !rects.is_empty()
            && rects.len() <= MAX_TEXT_CLIP_RECTS
            && !(even_odd && rects_overlap(&rects));
        if exact {
            self.intersect_text_clip(&rects);
        } else if let Some(b) = bounds {
            // A path of another shape bounds a region inside its box: what
            // lies outside the box is hidden whatever the shape.
            self.intersect_text_clip(&[b]);
        }
    }

    /// Extend the current path's page-space box with `points` under `ctm`.
    fn extend_clip_path_bounds(&mut self, ctm: &Matrix, points: &[(f32, f32)]) {
        let mut held = [(0.0, 0.0); 4];
        held[..points.len()].copy_from_slice(points);
        self.clip_path_points.push((*ctm, held, points.len() as u8));
        // A path of this many segments is folded into its box as it goes, as
        // all paths once were: the fold takes the points in order either way,
        // and the record stays small however long a path runs unpainted.
        if self.clip_path_points.len() >= CLIP_POINTS_HELD {
            self.measure_clip_path_bounds();
        }
    }

    /// The current path's page-space box: its recorded points transformed in
    /// the order they were given, as they were once transformed on the spot.
    fn measure_clip_path_bounds(&mut self) {
        let recorded = std::mem::take(&mut self.clip_path_points);
        for (ctm, held, count) in &recorded {
            self.measure_points(ctm, &held[..usize::from(*count)]);
        }
        let mut recorded = recorded;
        recorded.clear();
        self.clip_path_points = recorded;
    }

    /// Extend the current path's page-space box with `points` under `ctm`.
    fn measure_points(&mut self, ctm: &Matrix, points: &[(f32, f32)]) {
        for &(x, y) in points {
            crate::work::add(crate::work::Work::ClipPointTransforms, 1);
            let p = ctm.transform_point(x, y);
            if !p.x.is_finite() || !p.y.is_finite() {
                continue;
            }
            self.clip_path_bounds = Some(match self.clip_path_bounds {
                None => Rect::new(p.x, p.y, 0.0, 0.0),
                Some(b) => {
                    let (x0, y0) = (b.x.min(p.x), b.y.min(p.y));
                    let (x1, y1) = ((b.x + b.width).max(p.x), (b.y + b.height).max(p.y));
                    Rect::new(x0, y0, x1 - x0, y1 - y0)
                },
            });
        }
    }

    /// Intersect the region visible to text with the union of `rects`.
    fn intersect_text_clip(&mut self, rects: &[Rect]) {
        // A union this fine is followed no further: the region in force
        // stands, which hides no more than it did.
        if rects.len() > MAX_TEXT_CLIP_RECTS {
            return;
        }
        let state = self.state_stack.current_mut();
        let next = match &state.text_clip {
            None => rects.to_vec(),
            Some(current) => {
                let mut out = Vec::new();
                for a in current.iter() {
                    for b in rects {
                        if let Some(r) = rect_intersection(a, b) {
                            if out.len() == MAX_TEXT_CLIP_RECTS {
                                return;
                            }
                            out.push(r);
                        }
                    }
                }
                out
            },
        };
        state.text_clip = Some(std::sync::Arc::new(next));
    }

    /// Whether the clips in force hide a mark whose page-space box is
    /// `bbox`: less than [`CLIP_VISIBLE_SHARE`] of the box's area lies in
    /// the visible region (a box of no area: none of it). A mark a fair part
    /// of which the region leaves visible is kept: a run's advance and a
    /// glyph's box are estimates (a run set with a large character spacing
    /// taken back by its kerning is reckoned wider than it draws, a symbol's
    /// box taller than its ink), and leaving out visible text is the worse
    /// error than keeping hidden text. A sliver of a box touching the region
    /// is not such a part: a word under another's clip whose box only grazes
    /// it is hidden.
    fn is_clipped(&self, bbox: &Rect) -> bool {
        let Some(region) = &self.state_stack.current().text_clip else {
            return false;
        };
        let (x0, y0) = (bbox.x.min(bbox.x + bbox.width), bbox.y.min(bbox.y + bbox.height));
        let (x1, y1) = (bbox.x.max(bbox.x + bbox.width), bbox.y.max(bbox.y + bbox.height));
        if ![x0, y0, x1, y1].iter().all(|v| v.is_finite()) {
            return false;
        }
        let t = CLIP_EDGE_TOLERANCE;
        let overlap = |r: &Rect| {
            let w = x1.min(r.x + r.width + t) - x0.max(r.x - t);
            let h = y1.min(r.y + r.height + t) - y0.max(r.y - t);
            (w >= 0.0 && h >= 0.0).then_some(w * h)
        };
        let area = (x1 - x0) * (y1 - y0);
        if area <= 0.0 {
            return !region.iter().any(|r| overlap(r).is_some());
        }
        let visible: f32 = region.iter().filter_map(overlap).sum();
        visible < CLIP_VISIBLE_SHARE * area
    }

    /// Leave out the text a clip hides, unless the document's read options
    /// or the caller keep it (see [`crate::page_read_options::ClippedText`]).
    fn drop_clipped_text_unless_kept(&mut self) {
        let keep = KEEP_CLIPPED.with(|k| k.get())
            || self.document.is_some_and(|d| {
                d.page_read_options().clipped_text == crate::page_read_options::ClippedText::Keep
            });
        if keep {
            return;
        }
        if self.spans.iter().any(|s| s.clipped) || self.chars.iter().any(|c| c.clipped) {
            CLIPPED_LEFT_OUT.with(|c| c.set(true));
        }
        if self.spans.iter().any(|s| s.clipped) {
            // A space between two runs the clip hides, in drawing order, is
            // part of the hidden text: a form's copy of a line drawn outside
            // its box left its word space behind, inside the visible line
            // (`(d )`). White space beside visible text keeps the breaks it
            // carries.
            let hidden_between = white_space_between_clipped_runs(&self.spans);
            let mut k = 0;
            self.spans.retain(|s| {
                let keep = !s.clipped && !hidden_between[k];
                k += 1;
                keep
            });
        }
        if self.chars.iter().any(|c| c.clipped) {
            self.chars.retain(|c| !c.clipped);
        }
    }

    /// How deep a chain of `Do` invocations is followed.
    ///
    /// ISO 32000-1:2008 sets **no** limit here. §8.10.1 permits a form
    /// XObject's content stream to invoke other form XObjects, and Annex C's
    /// Table C.1 — which does enumerate architectural limits — lists no nesting
    /// bound for XObjects. So this is our guard, not the standard's, and its
    /// value is ours to justify.
    ///
    /// It was 10, which lost text a reference implementation recovers: a chain
    /// `X0 → … → X40` with a `Tj` at the bottom extracts at every depth in
    /// MuPDF and stopped extracting here at exactly 11. Ten was also
    /// the outlier among this crate's own caps on structurally similar
    /// traversals — `MAX_PARSE_DEPTH`, `MAX_SMASK_DEPTH` and
    /// `MAX_DETECTION_RECURSION` are all 32, and `document.rs` uses 50 and 100.
    ///
    /// Thirty-two, not unbounded, because the depth cap is not the only thing
    /// standing between a hostile file and the stack — and not the first thing
    /// either. `processed_xobjects` already refuses to re-enter the same
    /// (XObject, CTM) pair, which breaks a plain cycle outright, and
    /// `MAX_XOBJECT_DECODES` bounds total work at 500 however the graph is
    /// shaped. This bounds the one case those two do not: a cycle that varies
    /// its CTM at every level, so each re-entry looks new.
    const MAX_XOBJECT_DEPTH: u32 = 32;

    const MAX_XOBJECT_DECODES: u32 = 500;

    /// Resolve XObject name to ObjectRef using cached mapping.
    fn resolve_xobject_ref(&mut self, name: &str) -> Result<Option<ObjectRef>> {
        // Check cache first (O(1) lookup)
        if let Some(cached) = self.cached_xobject_refs.get(name) {
            return Ok(*cached);
        }

        // Cache miss — resolve the full chain once and populate cache
        let resources = match &self.resources {
            Some(res) => res.clone(),
            None => return Ok(None),
        };

        let doc = match self.document {
            Some(d) => d,
            None => return Ok(None),
        };

        // Resolve resources → XObject dict, reading both where they are
        // (shared from the object cache), not copying them.
        let resources_obj = match resources.as_reference() {
            Some(res_ref) => doc.load_object_shared(res_ref)?,
            None => resources,
        };

        let resources_dict = match resources_obj.as_dict() {
            Some(d) => d,
            None => return Ok(None),
        };

        let Some(xobject_entry) = resources_dict.get("XObject") else {
            return Ok(None);
        };

        let loaded_xobjects;
        let xobject_obj: &Object = match xobject_entry.as_reference() {
            Some(xobj_ref) => {
                loaded_xobjects = doc.load_object_shared(xobj_ref)?;
                &loaded_xobjects
            },
            None => xobject_entry,
        };

        let xobject_dict = match xobject_obj.as_dict() {
            Some(d) => d,
            None => return Ok(None),
        };

        // Populate the entire cache for this resources context
        #[expect(
            clippy::iter_over_hash_type,
            reason = "each entry is cached under its own name"
        )]
        for (key, val) in xobject_dict.iter() {
            let obj_ref = val.as_reference();
            self.cached_xobject_refs.insert(key.clone(), obj_ref);
        }

        // Return the requested name
        Ok(self.cached_xobject_refs.get(name).copied().flatten())
    }

    /// Glyphs smaller than anything can resolve, in points.
    ///
    /// Real microprint bottoms out near 0.5 pt and is meant to be read under
    /// magnification. This floor is fifty times below that and still twenty
    /// seven thousand times above what it exists to reject, so it cannot
    /// arbitrate a borderline case — which is the point: it is not a
    /// legibility judgement, it is a statement that nothing is there.
    const MIN_LEGIBLE_FONT_SIZE_PT: f32 = 0.01;

    /// The most bytes of one `TJ` whose characters are kept one by one.
    const MAX_TRACKED_TJ_BYTES: usize = 65_536;

    /// How many fonts the `TJ` pre-pass memo keeps before it is emptied.
    const TJ_PREPASS_MEMO_FONTS: usize = 64;

    /// Show a `TJ` array (ISO 32000-1:2008 §9.4.3, Table 109): its strings
    /// glyph by glyph and its numbers as moves of the text matrix, through an
    /// enclosing marked-content ActualText (§14.9.4) when there is one.
    fn show_text_array(&mut self, array: &[TextElement]) -> Result<()> {
        // Note: We do NOT skip /Artifact content here.
        // Many PDFs incorrectly mark page content as artifacts.
        // For tagged PDFs, the structure tree already excludes artifacts
        // via MCID mapping, so no filtering is needed at extractor level.

        // ActualText override
        // Per PDF Spec ISO 32000-1:2008, Section 14.9.4:
        // The MC-scope `/ActualText` replaces the ENTIRE sequence
        // exactly once — see `show_string` for the per-scope
        // peek/mark protocol that handles both first and
        // subsequent show-text operators inside the same scope.
        let (current_at, already_emitted) = self.peek_current_actual_text();
        if let Some(actual_text) = current_at {
            // The replacement still to be opened at the array's first glyph.
            let mut unopened: Option<Arc<str>> = None;
            if !already_emitted {
                log::debug!(
                    "TJ operator: emitting MC-scope ActualText '{}' (replacing {} elements)",
                    actual_text,
                    array.len()
                );
                self.mark_actual_text_emitted();
                if self.extract_spans {
                    // The replacement is a run of its own (§14.9.4: it is
                    // used in place of the content of the whole sequence),
                    // opened at the first glyph the sequence draws below and
                    // left open, so it takes the extent of every glyph the
                    // sequence draws, here and in the scope's later show
                    // operators. It was flushed at once, before the array
                    // advanced, as a span of zero width.
                    self.flush_tj_span_buffer()?;
                    unopened = Some(Arc::clone(&actual_text));
                }
            }
            // Character mode lays the replacement over the run the
            // array draws, so the run's extent is measured first.
            let emit_chars = !already_emitted && !self.extract_spans;
            let before = self.state_stack.current().text_matrix;
            // A number moves the glyphs after it (§9.4.3), so it is part of
            // the extent only once a glyph follows it: one before the
            // sequence's first string moves the pen before the run opens,
            // and one after a string waits on the run for a later string.
            for element in array {
                match *element {
                    TextElement::Offset(offset) => {
                        let tx = self.advance_position_for_offset(offset)?;
                        if let Some(ref mut buffer) = self.tj_span_buffer {
                            buffer.pending_move += tx;
                        }
                    },
                    TextElement::String(ref s) => {
                        if let Some(text) = unopened.take() {
                            self.open_actual_text_run(&text);
                        }
                        let w = self.advance_over_replaced(s)?;
                        self.widen_actual_text_run(w);
                    },
                }
            }
            // An array that draws no glyph still yields its replacement, at
            // the pen.
            if let Some(text) = unopened.take() {
                self.open_actual_text_run(&text);
            }
            self.note_replaced_text_opens();
            if emit_chars {
                let after = self.state_stack.current().text_matrix;
                self.push_actual_text_chars(&actual_text, before, after);
            }
        } else {
            // No ActualText - use standard TJ array processing
            if self.extract_spans {
                // NEW: Use buffered TJ array processing for span extraction
                // Per PDF Spec ISO 32000-1:2008, Section 9.4.4 NOTE 6:
                // "text strings are as long as possible"
                // This creates one span per logical text unit instead of fragmenting
                //
                // The array is a run of its own: a run of `Tj` strings
                // still open before it ends here, or it would take the
                // strings after the array too and be emitted after
                // it (`4 | | 2023-08-02Version 1.1`).
                self.flush_tj_span_buffer()?;
                self.process_tj_array(array)?;
            } else {
                // Keep old behavior for character extraction mode
                //
                // Whether the last string this array drew ended in a
                // space: a gap right after it widens that space
                // (justified text), so it is one word gap, not two. Only
                // this array's own strings count: the page's last
                // character may be the end of an earlier line. The span
                // path decides the same way from its own buffer.
                let mut after_a_space = false;
                for element in array {
                    match *element {
                        TextElement::String(ref s) => {
                            let drawn = self.chars.len();
                            self.show_text(s)?;
                            if self.chars.len() > drawn {
                                after_a_space =
                                    self.chars.last().is_some_and(|c| c.char.is_whitespace());
                            }
                        },
                        TextElement::Offset(offset) => {
                            // An offset wide enough for a space sets a space
                            // glyph with the text's colours below: the stroke
                            // colour `K` left for its reader is converted then.
                            if self.tj_offset_gap(offset) < self.calculate_adaptive_tj_threshold()
                                && !after_a_space
                            {
                                self.resolve_stroke_colour();
                            }
                            // Adjust text position by offset (in thousandths of em);
                            // §9.4.4 scales it by Th in horizontal writing only.
                            let state = self.state_stack.current();
                            let tx = if state.text_wmode == 0 {
                                -offset / 1000.0 * state.font_size * state.horizontal_scaling
                                    / 100.0
                            } else {
                                -offset / 1000.0 * state.font_size
                            };

                            // HEURISTIC: Insert space character for significant negative offsets
                            //
                            // PDF Spec Reference: ISO 32000-1:2008, Section 9.4.4
                            // The spec defines text positioning but does NOT specify when a positioning
                            // offset represents a word boundary vs. tight kerning.
                            //
                            // In PDFs, spaces are often represented as negative positioning offsets in TJ arrays,
                            // not as explicit space characters. For example:
                            // [(Text1) -200 (Text2)] TJ <- the -200 creates visual spacing
                            //
                            // Geometry-based adaptive threshold (based on font metrics)
                            // Formula: adaptive_threshold = -(average_glyph_width * word_margin_ratio)
                            // This adapts to different font sizes and families.
                            // Fallback: static threshold if font unavailable or adaptive disabled.
                            let threshold = self.calculate_adaptive_tj_threshold();
                            if self.tj_offset_gap(offset) < threshold && !after_a_space {
                                let text_matrix = state.text_matrix;
                                let ctm = state.ctm;
                                let text_rise = state.text_rise;
                                let font_name = state.font_name.clone();
                                let font_size = state.font_size;
                                let fill_color_rgb = state.fill_color_rgb;
                                let stroke_color_rgb = state.stroke_color_rgb;
                                let render_mode = state.render_mode;
                                let text_wmode = state.text_wmode;
                                let horizontal_scaling = state.horizontal_scaling;

                                // Calculate effective font size (accounting for CTM and text matrix scaling)
                                let combined = text_matrix.multiply(&ctm);
                                let effective_font_size = font_size * combined.across_axis_scale();
                                // The gap on the page, along the writing direction.
                                let gap_on_page = tx
                                    * if text_wmode == 0 {
                                        combined.a.hypot(combined.b)
                                    } else {
                                        combined.c.hypot(combined.d)
                                    };
                                let gap_advance = gap_on_page.abs();

                                // Get font for determining weight
                                let font = font_name.as_ref().and_then(|name| self.fonts.get(name));
                                // A Type 3 font's own em, where its matrix sets one.
                                let effective_font_size = font.map_or(effective_font_size, |f| {
                                    f.drawn_size(font_size, effective_font_size)
                                });
                                let font_weight = if let Some(font) = font {
                                    if font.is_bold() {
                                        FontWeight::Bold
                                    } else {
                                        FontWeight::Normal
                                    }
                                } else {
                                    FontWeight::Normal
                                };

                                // Create space character at current position
                                // Apply CTM to get position in user space
                                // §9.3.7: the rise is the text-space y (see `flush`).
                                let text_pos = text_matrix.transform_point(0.0, text_rise);
                                let pos = ctm.transform_point(text_pos.x, text_pos.y);
                                let (r, g, b) = fill_color_rgb;
                                let is_italic_space = font_name
                                    .as_ref()
                                    .and_then(|name| self.fonts.get(name))
                                    .is_some_and(|font| font.is_italic())
                                    || leans_as_italic(&text_matrix.multiply(&ctm));
                                // The font's name (§9.6.2 `/BaseFont`), as the
                                // characters drawn in it report, not the page's
                                // resource key for it.
                                let font_name_str =
                                    font.map(|f| f.base_font.clone()).unwrap_or_default();
                                // Compose CTM and text_matrix for full transformation
                                let final_matrix = text_matrix.multiply(&ctm);
                                // Calculate rotation from matrix: atan2(b, a)
                                let rotation_degrees = final_matrix.rotation_degrees();

                                // The gap by the height of the text, turned as
                                // the text is (§9.4.4), and signed as the box of
                                // a glyph is where the size is negative. In
                                // vertical writing it runs along y, and the
                                // glyphs are centred on the line (§9.7.4.3).
                                // The sides keep their signs until the box is
                                // turned: `Rect::new` would move its corner.
                                let gap_box = if text_wmode == 0 {
                                    let gap = Rect {
                                        x: pos.x,
                                        y: pos.y,
                                        width: gap_on_page,
                                        height: effective_font_size,
                                    };
                                    if is_upright(&combined) {
                                        gap.normalize()
                                    } else {
                                        run_extent(&gap, box_axes(&combined)).normalize()
                                    }
                                } else {
                                    let em = font_size * horizontal_scaling / 100.0;
                                    let centred = Rect {
                                        x: pos.x - combined.a * em / 2.0,
                                        y: pos.y - combined.b * em / 2.0,
                                        width: em * combined.a.hypot(combined.b),
                                        height: gap_on_page,
                                    };
                                    run_extent(&centred, run_axes(&combined)).normalize()
                                };

                                let mut space_char = TextChar {
                                    // The library's space for a word gap, not
                                    // a glyph the stream shows.
                                    synthetic: true,
                                    sequence: 0,
                                    char: ' ',
                                    bbox: gap_box,
                                    font_name: font_name_str,
                                    font_size: effective_font_size,
                                    font_weight,
                                    color: Color::new(r, g, b),
                                    stroke_color: Some(Color::from(stroke_color_rgb)),
                                    render_mode,
                                    mcid: self.current_mcid,
                                    is_italic: is_italic_space,
                                    is_monospace: false,
                                    // Transformation properties (v0.3.1)
                                    origin_x: pos.x,
                                    origin_y: pos.y,
                                    rotation_degrees,
                                    advance_width: gap_advance,
                                    rendered_advance: gap_advance,
                                    ascent: font.map(|f| f.ascent).unwrap_or(DEFAULT_ASCENT_EM)
                                        * effective_font_size,
                                    font_ascent: font.and_then(|f| f.declared_ascent),
                                    font_descent: font.and_then(|f| f.declared_descent),
                                    descent: font.map(|f| f.descent).unwrap_or(DEFAULT_DESCENT_EM)
                                        * effective_font_size,
                                    matrix: Some([
                                        final_matrix.a,
                                        final_matrix.b,
                                        final_matrix.c,
                                        final_matrix.d,
                                        final_matrix.e,
                                        final_matrix.f,
                                    ]),
                                    clipped: false,
                                };
                                // A space lays down no ink to hide.
                                space_char.clipped = false;
                                if !self.is_content_suppressed() {
                                    self.chars.push(space_char);
                                }
                                // More numbers widen the same gap.
                                after_a_space = true;
                            }

                            // Route through advance_text_matrix so the
                            // axis swap (H vs V) lives in one place.
                            // Per ISO 32000-1 §9.4.4 a TJ numeric
                            // offset shifts along the active writing
                            // axis: x for WMode 0, y for WMode 1.
                            self.state_stack.current_mut().advance_text_matrix(tx);
                        },
                    }
                }
            }
        }
        Ok(())
    }

    /// Show one string as `Tj` does (ISO 32000-1:2008 Table 109): through
    /// an enclosing marked-content ActualText (§14.9.4) when there is one,
    /// else glyph by glyph. `'` and `"` show their string the same way.
    fn show_string(&mut self, text: &[u8]) -> Result<()> {
        // ActualText override
        // Per PDF Spec ISO 32000-1:2008, Section 14.9.4:
        // ActualText provides replacement text for the marked-content
        // SEQUENCE — emitted ONCE, no matter how many Tj operators
        // sit inside. The peek/mark pair below handles both first-Tj
        // (emit replacement) and subsequent-Tj (suppress entirely,
        // advance only) cases.
        let (current_at, already_emitted) = self.peek_current_actual_text();
        if let Some(actual_text) = current_at {
            if already_emitted {
                // Subsequent show-text inside the same MC scope:
                // glyphs are already covered by the one replacement
                // that fired on the first Tj. Advance positioning so
                // any later, OUTER-scope show-text lands correctly,
                // but emit nothing.
                let w = self.advance_over_replaced(text)?;
                self.widen_actual_text_run(w);
            } else {
                log::debug!("Tj operator: emitting MC-scope ActualText '{}'", actual_text);
                self.mark_actual_text_emitted();
                if self.extract_spans {
                    // Use ActualText in span mode — push pre-decoded
                    // Unicode directly into the buffer, bypassing
                    // font character mapping.
                    self.flush_tj_span_buffer_if_fill_changed()?;
                    if self.tj_span_buffer.is_none() {
                        self.tj_span_buffer = Some(TjBuffer::new(
                            self.state_stack.current(),
                            self.current_mcid,
                            self.cached_current_font.clone(),
                        ));
                    }
                    if let Some(ref mut buffer) = self.tj_span_buffer {
                        buffer.unicode.push_str(&actual_text);
                        buffer.replacement = true;
                    }
                    self.actual_text_run_depth = self
                        .marked_content_stack
                        .iter()
                        .position(|ctx| ctx.actual_text.is_some())
                        .map(|i| i + 1);
                    // Advance position for the original text (to maintain layout)
                    let w = self.advance_position_for_string(text)?;
                    self.widen_actual_text_run(w);
                } else {
                    // Character mode: the replacement is already
                    // Unicode, and the glyphs it stands for are the
                    // ones `text` draws. Advance over those glyphs and
                    // lay the replacement's characters over their run.
                    let before = self.state_stack.current().text_matrix;
                    self.advance_over_replaced(text)?;
                    let after = self.state_stack.current().text_matrix;
                    self.push_actual_text_chars(&actual_text, before, after);
                }
            }
        } else {
            // No ActualText - use standard text extraction
            if self.extract_spans {
                // NEW: Buffer consecutive Tj operators into single spans
                // Per PDF Spec ISO 32000-1:2008, Section 9.4.4 NOTE 6:
                // "text strings are as long as possible"

                self.flush_tj_span_buffer_if_fill_changed()?;

                // Create buffer if doesn't exist
                if self.tj_span_buffer.is_none() {
                    self.tj_span_buffer = Some(TjBuffer::new(
                        self.state_stack.current(),
                        self.current_mcid,
                        self.cached_current_font.clone(),
                    ));
                }

                // Merged single-pass: Unicode decode + width + position advance
                // Only inside ReversedChars, and in bytes: counting the
                // run's characters for every string made long runs
                // quadratic.
                let before = self
                    .in_reversed_chars()
                    .then_some(self.tj_span_buffer.as_ref())
                    .flatten()
                    .map(|b| (b.unicode.len(), b.char_widths.len()));
                self.append_and_advance(text)?;
                if let (Some(buffer), Some((c, w))) = (self.tj_span_buffer.as_mut(), before) {
                    buffer.reverse_appended_string(c, w);
                }
            } else {
                self.show_text(text)?;
            }
        }
        Ok(())
    }

    /// Keep the spacing in `span`'s advances, taken from the run `buffer` it
    /// was made from, for `cut_spread_runs_at_other_glyphs`. Only a
    /// horizontal, unrotated, unmirrored run whose characters each have their
    /// width and spacing, and that has any spacing, needs a record.
    fn record_span_spacing(&mut self, buffer: &mut TjBuffer, span: &TextSpan) {
        let h = buffer.user_h_scale;
        // Invisible text (modes 3 and 7, §9.3.6) is a recognised word laid
        // over a scan to fit it, not glyphs set apart: it is never cut.
        if is_invisible_mode(buffer.render_mode)
            || buffer.wmode != 0
            || buffer.rotation_degrees != 0.0
            || buffer.mirrored
            || buffer.replacement
            || h.is_nan()
            || h <= 0.0
            || buffer.char_extras.len() != span.char_widths.len()
            || !buffer.char_extras.iter().any(|e| (e * h).abs() > 1e-3)
        {
            return;
        }
        // A right-to-left run may have been put in logical order, so its
        // characters no longer stand in the order of their advances.
        let mut count = 0usize;
        for c in span.text.chars() {
            if crate::text::rtl_detector::is_rtl_text(c as u32) {
                return;
            }
            count += 1;
        }
        if count != span.char_widths.len() {
            return;
        }
        let hs = buffer.horizontal_scaling / 100.0;
        let (em, space) = match buffer.cached_font.as_deref() {
            Some(font) => (
                buffer.tf_size.abs() * 1000.0 * font.font_matrix_a * hs,
                font.get_space_glyph_width() * buffer.tf_size.abs() * font.font_matrix_a * hs,
            ),
            None => (buffer.tf_size.abs() * hs, 0.0),
        };
        let space = if space > 0.0 { space } else { em * 0.5 };
        let bar = (space * 0.5).max(em * 0.25) * h;
        // The run is done with its extras: they move into the record.
        let mut extras = std::mem::take(&mut buffer.char_extras);
        for e in &mut extras {
            *e *= h;
        }
        // A gap is made of the spacing of one glyph and the blanks after it,
        // so a run whose spacing all told stays under the bar has none.
        let total: f32 = extras.iter().filter(|e| **e > 0.0).sum();
        let candidate =
            total >= bar && run_has_spread_gap(&span.text, &span.char_widths, &extras, bar);
        self.spacing_records.push(SpacingRecord {
            sequence: span.sequence,
            extras,
            bar,
            candidate,
        });
    }

    /// Cut each run whose glyphs are spread apart where a glyph of another run
    /// stands between two of them.
    ///
    /// ISO 32000-1:2008 §9.3.2 and §9.4.4: character spacing is added to every
    /// glyph's advance, so a string set with a wide `Tc` places its glyphs as
    /// far apart as separate show operators at those places would, and a
    /// `Tm` to a point further along the same line is no different. An
    /// equation editor sets a formula so: each font's glyphs as one string,
    /// spread to their places, the strings drawn one after another. A run is
    /// one span while nothing stands in its gaps; once a glyph of another run
    /// is drawn inside one, the run is two runs there, and the span made of it
    /// whole covered the other run's glyph and read in the order the strings
    /// were drawn. Uniform tracking with nothing between its glyphs, a
    /// letter-spaced heading, is cut nowhere.
    ///
    /// The scripts of several letters can be one such string, set smaller and
    /// lower than the letters between its glyphs. The centre of a letter is then
    /// over the string's box, and its foot is in it: see [`foot_of`].
    ///
    /// A gap is judged only where the spacing in it is at least the word bar
    /// of the run's font, so the pass does no work on a page none of whose
    /// runs has such a gap. Runs after it are pieces of their run with its
    /// `sequence`: they were drawn by the same operators. `accented_ends`,
    /// per span, stays in step: a cut run's flag goes with its last piece.
    fn cut_spread_runs_at_other_glyphs(&mut self, accented_ends: &mut Vec<bool>) {
        let records = std::mem::take(&mut self.spacing_records);
        if !records.iter().any(|r| r.candidate) {
            return;
        }
        #[cfg(test)]
        spread_cut_probe::ran();
        let horizontal = |s: &TextSpan| {
            s.wmode == 0
                && s.rotation_degrees == 0.0
                && !s.mirrored
                && offsets_follow_widths(s)
                && s.bbox.x.is_finite()
                && s.bbox.y.is_finite()
                && s.bbox.width.is_finite()
                && s.bbox.height.is_finite()
        };
        // The records by sequence, the first of a sequence first: flushed in
        // drawing order, they are in sequence order already unless a form's
        // records came in between.
        let order: Option<Vec<u32>> = if records.windows(2).all(|w| w[0].sequence <= w[1].sequence)
        {
            None
        } else {
            let mut order: Vec<u32> = (0..records.len() as u32).collect();
            order.sort_by_key(|&k| records[k as usize].sequence);
            Some(order)
        };
        let record_at = |sequence: usize| -> Option<&SpacingRecord> {
            let r = match &order {
                None => records.get(records.partition_point(|r| r.sequence < sequence)),
                Some(order) => order
                    .get(order.partition_point(|&k| records[k as usize].sequence < sequence))
                    .map(|&k| &records[k as usize]),
            }?;
            (r.sequence == sequence).then_some(r)
        };
        // A span's record when the record still matches the span's
        // characters: a pass between the flush and this one may have changed
        // them, and a record of other characters says nothing about these.
        let spans = &self.spans;
        let eligible = |i: usize| {
            horizontal(&spans[i]) && spans[i].text.chars().count() == spans[i].char_widths.len()
        };
        let record_of = |i: usize| -> Option<&SpacingRecord> {
            let r = record_at(spans[i].sequence)?;
            (r.extras.len() == spans[i].char_widths.len() && eligible(i)).then_some(r)
        };
        let mut candidate_sequences: Vec<usize> = records
            .iter()
            .filter(|r| r.candidate)
            .map(|r| r.sequence)
            .collect();
        candidate_sequences.sort_unstable();
        let mut candidates: Vec<usize> = (0..spans.len())
            .filter(|&i| {
                candidate_sequences
                    .binary_search(&spans[i].sequence)
                    .is_ok()
                    && record_of(i).is_some_and(|r| r.candidate)
            })
            .collect();
        // A glyph in a candidate's gap has its centre, or its foot, inside the
        // candidate's box, so only a run whose box overlaps a candidate's can hold one,
        // and only a candidate that such a run overlaps can be cut: a page set
        // a word at a time judges its skips here and files nothing, and runs
        // overlapping each other away from any candidate are not filed.
        let reach = candidates
            .iter()
            .map(|&i| self.spans[i].bbox.height)
            .fold(1.0f32, f32::max);
        let whole = |&i: &usize| (i, spans[i].bbox);
        let Some(by_candidate) = RunBands::new(spans.len(), candidates.iter().map(whole), reach)
        else {
            return;
        };
        // The extent the candidates' boxes cover, their centres widened by
        // the reach: a run outside it overlaps none of them.
        let (mut left, mut right, mut low, mut high) =
            (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
        for &i in &candidates {
            let b = &spans[i].bbox;
            let cy = b.y + b.height / 2.0;
            left = left.min(b.x);
            right = right.max(b.x + b.width);
            low = low.min(cy - reach);
            high = high.max(cy + reach);
        }
        let within = |b: &Rect| {
            let cy = b.y + b.height / 2.0;
            b.x < right && b.x + b.width > left && cy >= low && cy <= high
        };
        // A run taller than any candidate is also placed by its lower part, as
        // tall as they are: a script stands beside that, and may be far under
        // the centre of the whole.
        let lower_part = |b: &Rect| {
            (b.height > reach).then_some(Rect {
                height: reach,
                ..*b
            })
        };
        let meets_candidate = |b: &Rect, i: usize| within(b) && by_candidate.overlaps_other(b, i);
        let near: Vec<usize> = (0..self.spans.len())
            .filter(|&i| {
                !is_invisible_mode(spans[i].render_mode)
                    && horizontal(&spans[i])
                    && (meets_candidate(&spans[i].bbox, i)
                        || lower_part(&spans[i].bbox).is_some_and(|b| meets_candidate(&b, i)))
                    && eligible(i)
                    && spans[i].text.chars().any(|c| !c.is_whitespace())
            })
            .collect();
        let placed = near.iter().map(whole).chain(
            near.iter()
                .filter_map(|&i| Some((i, lower_part(&spans[i].bbox)?))),
        );
        let Some(by_near) = RunBands::new(spans.len(), placed, reach) else {
            return;
        };
        candidates.retain(|&i| by_near.overlaps_other(&spans[i].bbox, i));
        if candidates.is_empty() {
            return;
        }
        let mut overlapped = vec![false; self.spans.len()];
        for &i in &near {
            overlapped[i] = true;
        }
        #[cfg(test)]
        spread_cut_probe::indexed();
        // The candidates' gaps, as the cut judges them: a glyph point that
        // stands in none of them is in no query's reach and is not filed.
        let mut gap_spans: Vec<(f32, f32, f32)> = Vec::new();
        for &i in &candidates {
            let s = &spans[i];
            let Some(record) = record_of(i) else {
                continue;
            };
            let cy = s.bbox.y + s.bbox.height / 2.0;
            let run_end = s.bbox.x + s.bbox.width;
            let mut starts = Vec::with_capacity(s.char_widths.len());
            let mut x = s.bbox.x;
            for w in &s.char_widths {
                starts.push(x);
                x += w;
            }
            for g in run_spread_gaps(&s.text, &s.char_widths, &record.extras, record.bar) {
                let ink_end = starts[g.end] + s.char_widths[g.end] - record.extras[g.end];
                let to = g.next.map_or(run_end, |m| starts[m]);
                if to > ink_end {
                    gap_spans.push((cy, ink_end, to));
                }
            }
        }
        let Some(in_gaps) = GapBands::new(gap_spans, reach) else {
            return;
        };
        let smallest = candidates
            .iter()
            .map(|&i| spans[i].bbox.height)
            .fold(f32::INFINITY, f32::min);
        let mut visible = Vec::new();
        let mut examined = 0u64;
        for (i, s) in self.spans.iter().enumerate() {
            if !overlapped[i] {
                continue;
            }
            let y = s.bbox.y + s.bbox.height / 2.0;
            let foot = foot_of(&s.bbox).filter(|foot| foot.of_runs_under > smallest);
            let record = record_of(i);
            let mut x = s.bbox.x;
            for (j, (c, &w)) in s.text.chars().zip(&s.char_widths).enumerate() {
                if !c.is_whitespace() {
                    let extra = record.map_or(0.0, |r| r.extras[j]);
                    let cx = x + (w - extra).max(0.0) / 2.0;
                    examined += 1;
                    if cx.is_finite() && y.is_finite() && in_gaps.covers(cx, y) {
                        visible.push(GlyphPoint::centre(cx, y, i as u32));
                    }
                    if let Some(foot) = foot.filter(|foot| in_gaps.covers(cx, foot.y)) {
                        visible.push(GlyphPoint {
                            x: cx,
                            run: i as u32,
                            ..foot
                        });
                    }
                }
                x += w;
            }
        }
        #[cfg(test)]
        spread_cut_probe::filed(visible.len() as u64);
        // The budget is set by the glyphs looked at, not the few filed, so
        // the copies' search below has the room it had.
        let budget = WorkBudget::new(examined.saturating_mul(16).saturating_add(64));
        let visible = GlyphPoints::new(visible);
        // The overlapping runs of each text by row, along x: a copy of a run
        // drawn a little apart — a shadow, an overprinted bold — is the same
        // run, and its glyphs stand in no gap of it. A copy stands within a
        // row of its run, so its run looks in its own row and the two beside.
        let centre_row = |s: &TextSpan| GlyphPoints::row(s.bbox.y + s.bbox.height / 2.0);
        let mut along_x: Vec<usize> = (0..self.spans.len()).filter(|&i| overlapped[i]).collect();
        along_x.sort_by(|&a, &b| self.spans[a].bbox.x.total_cmp(&self.spans[b].bbox.x));
        let mut same_text: HashMap<(&str, i64), Vec<usize>> = HashMap::new();
        for i in along_x {
            let s = &self.spans[i];
            same_text
                .entry((s.text.as_str(), centre_row(s)))
                .or_default()
                .push(i);
        }
        // The near runs by their left edge, for the trailing-spacing check:
        // a cut run looks only at the runs starting inside its own tail.
        let mut near_by_x: Vec<usize> = near.clone();
        near_by_x.sort_by(|&a, &b| self.spans[a].bbox.x.total_cmp(&self.spans[b].bbox.x));
        let mut cut: Vec<(usize, Vec<TextSpan>)> = Vec::new();
        'runs: for &i in &candidates {
            let s = &self.spans[i];
            let Some(record) = record_of(i) else {
                continue;
            };
            let gaps = run_spread_gaps(&s.text, &s.char_widths, &record.extras, record.bar);
            if gaps.is_empty() {
                continue;
            }
            let mut skip = vec![i as u32];
            let cy = s.bbox.y + s.bbox.height / 2.0;
            let row = centre_row(s);
            let near = (s.bbox.height / 2.0).min(GlyphPoints::ROW);
            for list in [row.saturating_sub(1), row, row.saturating_add(1)]
                .iter()
                .filter_map(|&r| same_text.get(&(s.text.as_str(), r)))
            {
                let from =
                    list.partition_point(|&j| self.spans[j].bbox.x < s.bbox.x - s.bbox.width);
                for &j in &list[from..] {
                    let o = &self.spans[j];
                    if o.bbox.x > s.bbox.x + s.bbox.width {
                        break;
                    }
                    if !budget.spend(1) {
                        break 'runs;
                    }
                    let overlap = (o.bbox.x + o.bbox.width).min(s.bbox.x + s.bbox.width)
                        - o.bbox.x.max(s.bbox.x);
                    let oy = o.bbox.y + o.bbox.height / 2.0;
                    if j != i
                        && overlap >= 0.5 * o.bbox.width.min(s.bbox.width)
                        && (oy - cy).abs() <= near
                    {
                        skip.push(j as u32);
                    }
                }
            }
            skip.sort_unstable();
            let mut starts = Vec::with_capacity(s.char_widths.len());
            let mut x = s.bbox.x;
            for w in &s.char_widths {
                starts.push(x);
                x += w;
            }
            let (y0, y1) = (s.bbox.y, s.bbox.y + s.bbox.height);
            let index = &visible;
            let mut spent = false;
            let mut of_scripts = false;
            let cuts = spread_cuts(
                &gaps,
                &starts,
                &s.char_widths,
                &record.extras,
                s.bbox.x + s.bbox.width,
                |from, to| match index.run_between(from, to, y0, y1, &skip, &budget) {
                    Some(hit) => {
                        of_scripts |= hit.is_some_and(|run| {
                            foot_of(&spans[run as usize].bbox)
                                .is_some_and(|foot| foot.of_runs_under > y1 - y0)
                        });
                        hit.is_some()
                    },
                    None => {
                        spent = true;
                        false
                    },
                },
            );
            if spent {
                break;
            }
            if !cuts.is_empty() {
                // The spacing after the run's last glyph is trimmed from its
                // last piece only where it reaches over the box of another
                // run drawn on its line, or where the pieces are scripts of the
                // taller letters between them, which begin and end at their
                // glyphs; elsewhere the merge decides, by the note below.
                let n = s.char_widths.len();
                let ink_end = starts[n - 1] + s.char_widths[n - 1] - record.extras[n - 1];
                let run_end = s.bbox.x + s.bbox.width;
                let cy = s.bbox.y + s.bbox.height / 2.0;
                // Each run looked at costs a step of the page's budget, as the
                // glyph queries do.
                let from = near_by_x.partition_point(|&j| self.spans[j].bbox.x < ink_end);
                let mut trim_tail = of_scripts;
                for &j in near_by_x[from..]
                    .iter()
                    .take_while(|&&j| self.spans[j].bbox.x < run_end)
                {
                    if !budget.spend(1) {
                        break 'runs;
                    }
                    let o = &self.spans[j].bbox;
                    let oy = o.y + o.height / 2.0;
                    if j != i && (oy - cy).abs() <= s.bbox.height / 2.0 {
                        trim_tail = true;
                        break;
                    }
                }
                let pieces = cut_span_at(s, &record.extras, &cuts, trim_tail);
                // The cut has settled where the pieces end, but for a last one
                // that keeps the spacing after its glyph: a run may still be
                // placed inside that, as one that starts before it and has a
                // glyph there.
                self.trailing_spacing.remove(&s.sequence);
                let ends_open = !trim_tail && cuts.last().is_some_and(|c| c.next.is_some());
                if let Some(last) = pieces.last().filter(|_| ends_open) {
                    let extras = &record.extras[n - last.char_widths.len()..];
                    let trailing = TrailingSpacing::of(&last.text, extras, last.font_size);
                    if !trailing.is_none() {
                        self.trailing_spacing
                            .insert(s.sequence, NotedSpacing::of_a_last_piece(last, trailing));
                    }
                }
                cut.push((i, pieces));
            }
        }
        if budget.spent() {
            let message = "the page's glyph centres took more work than the budget for cutting \
                           spread runs; the remaining runs are left whole"
                .to_string();
            log::warn!("text: {message}");
            crate::extractors::warnings::push_global_warning(
                crate::extractors::warnings::Warning {
                    category: crate::extractors::warnings::WarningCategory::OperatorCapExceeded,
                    page: None,
                    message,
                    spec_section: None,
                },
            );
        }
        if cut.is_empty() {
            return;
        }
        let old = std::mem::take(&mut self.spans);
        let old_ends = std::mem::take(accented_ends);
        let mut cut = cut.into_iter().peekable();
        for (i, span) in old.into_iter().enumerate() {
            let end = old_ends.get(i).copied().unwrap_or(false);
            match cut.peek() {
                Some((at, _)) if *at == i => {
                    let (_, pieces) = cut.next().expect("peeked");
                    accented_ends.resize(accented_ends.len() + pieces.len() - 1, false);
                    accented_ends.push(end);
                    self.spans.extend(pieces);
                },
                _ => {
                    accented_ends.push(end);
                    self.spans.push(span);
                },
            }
        }
    }

    /// Drop C0 control characters from span text.
    ///
    /// `/ActualText` is taken verbatim in span mode — that is the point of it
    /// (ISO 32000-1:2008 §14.9.4: the string *replaces* the glyphs). So when a
    /// producer writes a control character as the replacement text, the control
    /// is what reaches output. A book does exactly that at every
    /// contents-leader and every one of its table separators:
    ///
    /// ```text
    /// /Span << /ActualText <FEFF0008> >> BDC
    /// /Span << /ActualText <FEFF0007> >> BDC
    /// ```
    ///
    /// U+0007 and U+0008 there are InDesign's own layout marks, not text; the
    /// span they replace carries no character a reader could see. The result is
    /// unmistakable in the output — `"Chapter 0: Introduction \u{8}"` — and it
    /// is invalid besides: C0 controls other than tab, LF and CR are **not
    /// valid in XML**, so the HTML surface was emitting a document a conforming
    /// parser must reject.
    ///
    /// Tab, LF and CR are kept, and the same file is why: it also writes
    /// `/ActualText <FEFF0009>`, a real tab, and a span whose whole text is
    /// newlines is a line-break signal the assembler reads (`push_span_text`).
    ///
    /// **Dropping rather than substituting is not a free choice — the codebase
    /// had already made it.** The character surface skips exactly these codes
    /// when it builds `TextChar`s (`show_text`, the `should_skip` guard), so
    /// `extract_chars` has never emitted one. Only the span path did, which
    /// means `extract_chars` and `extract_text` disagreed about the same page.
    /// Substituting U+FFFD here would have fixed the invalid output and left
    /// that disagreement in place.
    ///
    /// A span whose text is *only* controls is removed rather than left empty:
    /// the producer's own marked-content says it replaces nothing.
    fn drop_control_characters(&mut self) {
        fn is_dropped(c: char) -> bool {
            (c as u32) < 0x20 && !matches!(c, '\t' | '\n' | '\r')
        }
        // Only spans this pass emptied are removed. An empty span that was
        // already empty is somebody else's decision and is left alone.
        self.spans.retain_mut(|span| {
            if !span.text.chars().any(is_dropped) {
                return true;
            }
            let keep: Vec<bool> = span.text.chars().map(|c| !is_dropped(c)).collect();
            // `char_widths` is indexed in step with the text (§9.4.4, one
            // displacement per glyph), so it has to lose the same entries.
            if span.char_widths.len() == keep.len() {
                let mut it = keep.iter();
                span.char_widths.retain(|_| *it.next().unwrap_or(&true));
            }
            // So do the glyph origins.
            if span.char_x_offsets.len() == keep.len() {
                let mut it = keep.iter();
                span.char_x_offsets.retain(|_| *it.next().unwrap_or(&true));
            } else {
                span.char_x_offsets.clear();
            }
            span.text.retain(|c| !is_dropped(c));
            !span.text.is_empty()
        });
    }

    /// Drop runs whose effective glyph size is below
    /// [`Self::MIN_LEGIBLE_FONT_SIZE_PT`], and say how many.
    ///
    /// LaTeX tooling embeds its own source in the page by scaling it out of
    /// existence: a paper draws
    ///
    /// ```text
    /// BT 0.0001 Tc 0.000001 0 0 0.000001 0 27 Tm /TT1 1 Tf (<latexit sha1_base64="…
    /// ```
    ///
    /// — font size 1 through a text matrix scaled by 1e-6. The extractor
    /// already resolves that correctly: those spans carry `font_size` 2.7e-7
    /// and a run of a thousand characters is a fraction of a thousandth of a
    /// point wide. Nothing acted on it, so `extract_text` emitted base64 blobs
    /// thousands of characters long into the middle of the prose.
    ///
    /// **This is not "drop invisible text", and it deliberately cannot be.** A
    /// scanned page's OCR layer is invisible too, and is the only text the page
    /// has; it is drawn at real size with text render mode 3, and is untouched
    /// here. `3 Tr` appears in this very file — on other runs — which is why a
    /// render-mode filter would have been the wrong instrument as well as the
    /// wrong rule.
    ///
    /// A size of exactly zero is left alone: synthesized spans (widget and
    /// annotation text) use it as "no size recorded", and it is not evidence
    /// about what the page draws.
    ///
    /// Reported rather than silent. Removing content without saying so is the
    /// defect this milestone keeps finding, and a caller that wanted those
    /// bytes has no other way to learn they existed.
    fn drop_subresolution_spans(&mut self) {
        let before = self.spans.len();
        let mut smallest = f32::INFINITY;
        let mut chars = 0usize;
        self.spans.retain(|s| {
            let fs = s.font_size.abs();
            // A run of nothing but white space has no ink at any size, so
            // it cannot be the hidden text this filter exists to drop; what
            // it carries is a word boundary. One producer sets every word
            // in its own text object and draws the space between them as a
            // separate `( ) Tj` at `0.0002 0 0 -0.0002 x y Tm` with a 1 pt
            // font — a 0.0002 pt space glyph. Dropping those fused every
            // word on the page into strings like `theboatswere moored.
            // Itwashoweverpossibletosail`, where an earlier release read
            // the line.
            let blank = s.text.chars().all(char::is_whitespace);
            let sub = !blank && fs.is_finite() && fs > 0.0 && fs < Self::MIN_LEGIBLE_FONT_SIZE_PT;
            if sub {
                smallest = smallest.min(fs);
                chars += s.text.chars().count();
            }
            !sub
        });
        let dropped = before - self.spans.len();
        if dropped == 0 {
            return;
        }
        let page = match self.mcid_scope_stack.first() {
            Some(crate::structure::McidScope::Page(p)) => Some(*p as usize),
            _ => None,
        };
        let warning = crate::extractors::warnings::Warning {
            category: crate::extractors::warnings::WarningCategory::Layout,
            page,
            message: format!(
                "{dropped} text run(s) totalling {chars} characters are drawn at an \
                 effective glyph size of {smallest:e} pt, below the {:e} pt floor, and \
                 were not extracted; no reader can see them at any zoom",
                Self::MIN_LEGIBLE_FONT_SIZE_PT
            ),
            spec_section: Some("9.4.4"),
        };
        match self.document {
            Some(doc) => doc.push_structured_warning(warning),
            None => crate::extractors::warnings::push_global_warning(warning),
        }
    }

    /// A `Tf` named a font the resources do not carry. §7.8.3 makes
    /// `/Font` the dictionary the operand is looked up in, so the file is
    /// malformed; the string operands are extracted regardless, with their
    /// glyph widths unknown, and that is reported once per name.
    /// Report each font whose CIDs this extraction read as Unicode code
    /// points, the guess §9.10.2 leaves when no method applies, and each
    /// whose codes it found no Unicode value for, once per font. `reports`
    /// maps the base font name of each such font, from the extraction's
    /// [`crate::fonts::font_dict::CidGuessScope`], to what was found. The font's own `cid_unicode_guessed`
    /// flag is shared through the font caches with every document using the
    /// font, so it is not consulted.
    fn report_cid_unicode_guesses(
        &mut self,
        reports: HashMap<String, crate::fonts::font_dict::CodeReport>,
    ) {
        let mut reports: Vec<(String, crate::fonts::font_dict::CodeReport)> =
            reports.into_iter().collect();
        reports.sort_by(|a, b| a.0.cmp(&b.0));
        for (_, report) in &reports {
            let mapping = &mut self.code_mapping;
            mapping.unmapped = mapping.unmapped.saturating_add(report.unmapped_codes);
            mapping.guessed = mapping.guessed.saturating_add(report.guessed_codes);
        }
        for (font, report) in &reports {
            if report.unmapped
                && self
                    .unresolved_fonts_reported
                    .insert(format!("unmapped:{font}"))
            {
                // §9.10.2: no method gives these codes a Unicode value.
                let warning = crate::extractors::warnings::Warning {
                    category: crate::extractors::warnings::WarningCategory::ToUnicodeMissing,
                    page: None,
                    message: format!(
                        "font /{font} has codes that neither its ToUnicode nor any other \
                         method maps to Unicode; they were extracted as U+FFFD"
                    ),
                    spec_section: Some("9.10.2"),
                };
                match self.document {
                    Some(doc) => doc.push_structured_warning(warning),
                    None => crate::extractors::warnings::push_global_warning(warning),
                }
            }
        }
        for (font, report) in &reports {
            if report.name_unknown
                && self
                    .unresolved_fonts_reported
                    .insert(format!("name-unknown:{font}"))
            {
                // §9.10.2: a glyph name gives a character when it is a
                // standard one. Another name says only that the code shows
                // some glyph of the font's own.
                let warning = crate::extractors::warnings::Warning {
                    category: crate::extractors::warnings::WarningCategory::ToUnicodeMissing,
                    page: None,
                    message: format!(
                        "font /{font} shows codes its /Differences gives glyph names with no \
                         known character; they were read by the base encoding, which is a guess"
                    ),
                    spec_section: Some("9.10.2"),
                };
                match self.document {
                    Some(doc) => doc.push_structured_warning(warning),
                    None => crate::extractors::warnings::push_global_warning(warning),
                }
            }
        }
        for (font, report) in reports {
            if !report.guessed {
                continue;
            }
            let glyph_ids = report.glyph_ids;
            if !self
                .unresolved_fonts_reported
                .insert(format!("cid-guess:{font}"))
            {
                continue;
            }
            let warning = crate::extractors::warnings::Warning {
                category: crate::extractors::warnings::WarningCategory::ToUnicodeMissing,
                page: None,
                message: if glyph_ids {
                    format!(
                        "font /{font} has no ToUnicode and no Unicode cmap or glyph names, and \
                         its codes are glyph ids (no /CIDToGIDMap stream, and /W numbering the \
                         embedded program's glyphs from 1); its characters were extracted as \
                         U+FFFD"
                    )
                } else {
                    format!(
                        "font /{font} has codes that no ToUnicode entry, Unicode cmap or glyph \
                         name maps; they were read as Unicode code points, which is a guess"
                    )
                },
                spec_section: Some("9.10.2"),
            };
            match self.document {
                Some(doc) => doc.push_structured_warning(warning),
                None => crate::extractors::warnings::push_global_warning(warning),
            }
        }
    }

    /// Report each font of this extraction whose ToUnicode CMap maps more
    /// codes than were read, once per font. The cut is kept on the parsed
    /// map, which caches share between documents, so each extraction that
    /// uses the font reports it; a map no access has parsed is not parsed
    /// for this.
    fn report_cut_tounicode_cmaps(&mut self) {
        let mut cut: Vec<String> = self
            .fonts
            .values()
            .filter(|f| {
                f.to_unicode
                    .as_ref()
                    .and_then(|c| c.get_if_parsed())
                    .is_some_and(|c| c.is_cut())
            })
            .map(|f| f.base_font.clone())
            .collect();
        cut.sort();
        cut.dedup();
        for font in cut {
            if !self
                .unresolved_fonts_reported
                .insert(format!("tounicode-cut:{font}"))
            {
                continue;
            }
            let warning = crate::fonts::cmap::tounicode_cut_warning(&font);
            match self.document {
                Some(doc) => doc.push_structured_warning(warning),
                None => crate::extractors::warnings::push_global_warning(warning),
            }
        }
    }

    /// Whether a `ReversedChars` marked-content sequence is open (§14.8.2.3.3).
    fn in_reversed_chars(&self) -> bool {
        self.reversed_chars_depth > 0
    }

    /// Name the page the extraction is for, so diagnostics raised while it
    /// runs say which page they concern.
    pub(crate) fn set_diagnostic_page(&mut self, page_index: usize) {
        self.diagnostic_page = Some(page_index);
    }

    /// The page diagnostics are raised against.
    pub(crate) fn diagnostic_page(&self) -> Option<usize> {
        self.diagnostic_page
            .or(match self.mcid_scope_stack.first() {
                Some(crate::structure::McidScope::Page(p)) => Some(*p as usize),
                _ => None,
            })
    }

    /// The form XObject whose resource dictionary is being loaded.
    pub(crate) fn resource_scope_form(&self) -> Option<&str> {
        self.resource_scope_form.as_deref()
    }

    /// Count an unreadable resource and, for the first, keep the error a
    /// strict document returns.
    pub(crate) fn note_resource_failure(&mut self, strict_error: Option<crate::error::Error>) {
        self.resource_failures += 1;
        if self.strict_failure.is_none() {
            self.strict_failure = strict_error;
        }
    }

    /// The error a strict document returns for an unreadable resource met
    /// during extraction, if there was one.
    pub(crate) fn check_strict(&mut self) -> Result<()> {
        match self.strict_failure.take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Text shown with no `Tf` in effect: Table 105 gives the font and its
    /// size no initial value, so the run has neither. It is extracted at the
    /// 12 pt the text state starts with and without glyph widths, and that
    /// is reported once per page.
    fn report_text_before_tf(&mut self) {
        if self.text_before_tf_reported {
            return;
        }
        self.text_before_tf_reported = true;
        let page = match self.mcid_scope_stack.first() {
            Some(crate::structure::McidScope::Page(p)) => Some(*p as usize),
            _ => None,
        };
        let warning = crate::extractors::warnings::Warning {
            category: crate::extractors::warnings::WarningCategory::SpecViolation,
            page,
            message: "text is shown before any Tf selects a font: the font and its size have \
                      no initial value, so the run is extracted at 12 pt with no glyph widths"
                .to_string(),
            spec_section: Some("9.3.1"),
        };
        match self.document {
            Some(doc) => doc.push_structured_warning(warning),
            None => crate::extractors::warnings::push_global_warning(warning),
        }
    }

    fn report_unresolved_font(&mut self, font: &str) {
        if !self.unresolved_fonts_reported.insert(font.to_string()) {
            return;
        }
        let page = self.diagnostic_page();
        let where_ = match &self.resource_scope_form {
            Some(form) => format!("the /Font dictionary of form XObject /{form}"),
            None => "the page's /Resources /Font dictionary".to_string(),
        };
        let warning = crate::extractors::warnings::Warning {
            category: crate::extractors::warnings::WarningCategory::Font,
            page,
            message: format!(
                "Tf selects font /{font}, which {where_} does not carry; its text is \
                 extracted with no glyph widths, so positions and word breaks in that \
                 run are approximate"
            ),
            spec_section: Some("7.8.3"),
        };
        match self.document {
            Some(doc) => doc.push_structured_warning(warning),
            None => crate::extractors::warnings::push_global_warning(warning),
        }
    }

    /// A font whose codes have no Unicode by any method of §9.10.2 — see
    /// `FontInfo::codes_have_no_unicode` — has its runs dropped rather than
    /// read as the Latin characters of their byte values. Reported
    /// once per resource name so the loss is not silent.
    fn report_font_without_unicode(&mut self, font: &str, base_font: &str) {
        if !self.unresolved_fonts_reported.insert(font.to_string()) {
            return;
        }
        let page = match self.mcid_scope_stack.first() {
            Some(crate::structure::McidScope::Page(p)) => Some(*p as usize),
            _ => None,
        };
        let warning = crate::extractors::warnings::Warning {
            category: crate::extractors::warnings::WarningCategory::Font,
            page,
            message: format!(
                "font /{font} ({base_font}) is a symbolic TrueType with no /Encoding whose \
                 /ToUnicode maps nothing, whose program has no Unicode cmap subtable and no \
                 glyph names; its codes have no Unicode by any method of §9.10.2 and its \
                 text is not extracted"
            ),
            spec_section: Some("9.10.2"),
        };
        match self.document {
            Some(doc) => doc.push_structured_warning(warning),
            None => crate::extractors::warnings::push_global_warning(warning),
        }
    }

    fn report_resource_cap(&mut self, which: &str, limit: u32) {
        self.report_incomplete(format!(
            "{which} limit of {limit} reached; form XObjects past it were not read, so this \
             page's text is incomplete"
        ));
    }

    /// Says `message`, unless another limit of the page was said before.
    fn report_incomplete(&mut self, message: String) {
        crate::extractors::warnings::note_content_left_unread();
        if self.xobject_limit_reported {
            return;
        }
        self.xobject_limit_reported = true;
        let page = match self.mcid_scope_stack.first() {
            Some(crate::structure::McidScope::Page(p)) => Some(*p as usize),
            _ => None,
        };
        let warning = crate::extractors::warnings::Warning {
            category: crate::extractors::warnings::WarningCategory::OperatorCapExceeded,
            page,
            message,
            spec_section: Some("Annex C"),
        };
        match self.document {
            Some(doc) => doc.push_structured_warning(warning),
            None => crate::extractors::warnings::push_global_warning(warning),
        }
    }

    /// Whether the page holds as many pieces of text as one content stream may
    /// have operators, or its forms as many bytes as they may; says so. Forms
    /// read past that add no more: one of a million pieces, or with one of a
    /// million characters, may be drawn hundreds of times.
    fn is_text_of_forms_spent(&mut self) -> bool {
        let limit = crate::content::parser::effective_max_operators();
        if self.spans.len() + self.chars.len() >= limit {
            self.report_resource_cap("text piece", u32::try_from(limit).unwrap_or(u32::MAX));
            self.is_text_of_forms_cut = true;
        } else if self.repeated_text.is_spent() {
            self.report_repeated_text_spent();
            self.is_text_of_forms_cut = true;
        }
        self.is_text_of_forms_cut
    }

    fn report_repeated_text_spent(&mut self) {
        self.report_incomplete(format!(
            "the page's form XObjects and replacement texts hold more than \
             {MAX_REPEATED_TEXT_BYTES} bytes of text; those past them were not read, so this \
             page's text is incomplete"
        ));
    }

    /// The text string `bytes` of a property list, which any number of the
    /// page's sequences may name; `None` once they have taken their share.
    fn property_text(&mut self, bytes: &[u8]) -> Option<String> {
        // Its characters are kept as a span's text and widths, or each alone.
        let per_character = if self.extract_spans {
            1 + std::mem::size_of::<f32>()
        } else {
            std::mem::size_of::<TextChar>()
        };
        if !self
            .repeated_text
            .take(bytes.len().saturating_mul(per_character))
        {
            self.report_repeated_text_spent();
            return None;
        }
        Some(Self::decode_pdf_text_string(bytes))
    }

    /// Run a `Do` (§8.8). While glyphs are recorded, a form character mode
    /// alone would no longer read — it stops at
    /// [`Self::MAX_XOBJECT_DECODES`] decodes, and does not replay cached
    /// forms — keeps its spans and leaves its characters out.
    fn process_xobject(&mut self, name: &str) -> Result<()> {
        self.process_xobject_once(name)
    }

    fn process_xobject_once(&mut self, name: &str) -> Result<()> {
        if self.xobject_depth >= Self::MAX_XOBJECT_DEPTH {
            self.report_resource_cap("XObject nesting depth", Self::MAX_XOBJECT_DEPTH);
            self.xobject_skips.push(0);
            return Ok(());
        }
        if self.xobject_decode_count >= Self::MAX_XOBJECT_DECODES {
            self.report_resource_cap("XObject decode count", Self::MAX_XOBJECT_DECODES);
            self.xobject_skips.push(0);
            return Ok(());
        }
        if self.is_text_of_forms_spent() {
            self.xobject_skips.push(0);
            return Ok(());
        }

        // Resolve name → ObjectRef using cached mapping (avoids expensive
        // repeated resolution of resources/XObject dict chain)
        let xobject_ref = match self.resolve_xobject_ref(name)? {
            Some(r) => r,
            None => return Ok(()),
        };

        // Build a CTM-aware deduplication key.
        //
        // Using just `xobject_ref` as the key incorrectly blocked re-processing
        // the same Form XObject when it was invoked a second time on the same page
        // with a different CTM (e.g., same header/footer XObject stamped at two
        // different Y positions, or a reused XObject where each page's
        // content stream sets a different `cm` translation before calling `Do`).
        //
        // The CTM is encoded as 6 millipoint-rounded i64 values so it can be
        // stored in a HashSet without floating-point equality hazards.
        // Infinite-recursion cycles are still prevented because a truly recursive
        // call re-enters with the *same* XObject ref AND the same CTM at that
        // nesting depth; the depth limiter (MAX_XOBJECT_DEPTH) provides a
        // second backstop.
        let current_ctm = self.state_stack.current().ctm;
        // Round to nearest millipoint instead of truncating with `as i64`,
        // so floating-point noise in the same logical CTM produces a
        // stable hash key (truncation alone could send 0.99999...
        // 1.00001... to different buckets).
        let ctm_key = [
            (current_ctm.a * 1000.0).round() as i64,
            (current_ctm.b * 1000.0).round() as i64,
            (current_ctm.c * 1000.0).round() as i64,
            (current_ctm.d * 1000.0).round() as i64,
            (current_ctm.e * 1000.0).round() as i64,
            (current_ctm.f * 1000.0).round() as i64,
        ];
        let xobj_key = (xobject_ref, ctm_key);

        // Skip already-processed (XObject, CTM) pairs — each unique combination
        // is processed at most once per page for text extraction.
        if let Some(&drawn_at) = self.processed_xobjects.get(&xobj_key) {
            // An image or a form known to hold no text loses nothing here.
            let textless = self.document.is_none_or(|d| {
                !d.is_form_xobject(xobject_ref)
                    || d.xobject_text_free_cache
                        .lock_or_reset()
                        .contains(&xobject_ref)
            });
            if !textless {
                self.xobject_skips.push(drawn_at);
            } else if let Some(doc) = self.document {
                doc.note_if_read_in_part(xobject_ref);
            }
            return Ok(());
        }

        let drawn_at = self.mark_xobject_drawn(xobj_key);

        // Get document reference for loading objects.
        let doc = match self.document {
            Some(d) => d,
            None => return Ok(()),
        };

        if doc
            .xobject_text_free_cache
            .lock_or_reset()
            .contains(&xobject_ref)
        {
            doc.note_if_read_in_part(xobject_ref);
            return Ok(());
        }

        // Quick Subtype check: skip Image XObjects without loading the full object.
        // Image XObjects can be megabytes of compressed pixel data — loading them
        // just to discover Subtype=Image is a major bottleneck (10-15ms per image).
        if !doc.is_form_xobject(xobject_ref) {
            return Ok(());
        }

        // Span result cache: reuse extracted spans from self-contained Form XObjects.
        //
        // The cache key is (ObjectRef, ctm_key) where ctm_key encodes the caller's
        // CTM as 6 millipoint-rounded i64 values. This allows the same Form XObject
        // to have independent cached results for each unique CTM it is painted with,
        // fixing the issue where cross-page reuse of a single Form XObject with
        // different per-page CTM translations returned stale page-0 coordinates on
        // all subsequent pages.
        //
        // `ctm_key` was already computed above for the `processed_xobjects` guard.
        let spans_cache_key = (xobject_ref, ctm_key, self.inherited_span_context());
        let has_filters = !self.excluded_layers.is_empty() || !self.excluded_inks.is_empty();
        if self.extract_spans {
            let cached_spans = {
                doc.xobject_spans_cache
                    .lock_or_recover()
                    .get(&spans_cache_key)
                    .cloned()
            };
            // A walk recording glyphs replays only an entry that kept the
            // form's characters; it reads the form again otherwise. Nor is an
            // entry replayed when this page already drew one of the forms it
            // holds at the same place: read again, the form skips it.
            let replayable = |c: &std::sync::Arc<CachedFormSpans>| {
                !c.nested
                    .iter()
                    .any(|k| self.processed_xobjects.contains_key(k))
            };
            if let Some(cached) = cached_spans.filter(replayable) {
                for key in &cached.nested {
                    self.mark_xobject_drawn(*key);
                }
                self.replay_cached_form_spans(&cached);
                if cached.is_read_in_part {
                    crate::extractors::warnings::note_content_left_unread();
                }
                #[cfg(test)]
                form_replay_probe::add();
                return Ok(());
            }
        }

        // Load the XObject (now known to be Form or unknown — worth the full
        // load), shared from the object cache rather than copied per draw.
        let xobject = doc.load_object_shared(xobject_ref)?;

        // Check if it's a Form XObject (has Subtype /Form)
        let xobject_dict = match xobject.as_dict() {
            Some(d) => d,
            None => {
                log::debug!("XObject '{}' is not a dictionary", name);
                crate::extractors::warnings::note_content_left_unread();
                return Ok(());
            },
        };

        let subtype = xobject_dict.get("Subtype").and_then(|s| s.as_name());

        match subtype {
            Some("Form") => {
                // Table 96: a form whose /OC is hidden is skipped "as if there
                // were no Do operator".
                if let Some(oc) = xobject_dict.get("OC") {
                    let hidden = crate::optional_content::resolve_and_check_ocg_excluded(
                        oc,
                        None,
                        Some(doc),
                        &self.excluded_layers,
                    );
                    // Character mode hides no group the caller names: where
                    // it decides this form otherwise, the walk's glyphs are
                    // not the ones it would draw.
                    if hidden {
                        log::debug!("Skipping Form XObject '{}': its /OC is hidden", name);
                        return Ok(());
                    }
                }
                // A form whose group declares it a page element (/Usage
                // /PageElement, Table 102) is that element, as content in
                // marked content of such a group is.
                let form_page_element = xobject_dict.get("OC").and_then(|oc| {
                    crate::optional_content::declared_page_element(oc, None, Some(doc))
                });
                // Form XObject - extract text from it
                log::debug!("Processing Form XObject: {}", name);

                // Pre-decode resource check: if the XObject's own /Resources has
                // neither /Font nor /XObject entries, it cannot render text directly
                // and cannot invoke nested XObjects. Skip it without decoding the
                // stream, which avoids expensive FlateDecode decompression.
                if let Some(xobj_resources) = xobject_dict.get("Resources") {
                    // Read where it is, shared from the object cache.
                    let loaded_res;
                    let xobj_res: Option<&Object> = match xobj_resources.as_reference() {
                        Some(res_ref) => {
                            loaded_res = doc.load_object_shared(res_ref).ok();
                            loaded_res.as_deref()
                        },
                        None => Some(xobj_resources),
                    };

                    if let Some(res_obj) = xobj_res {
                        if let Some(res_dict) = res_obj.as_dict() {
                            let has_font = res_dict.contains_key("Font");
                            let has_xobject = res_dict.contains_key("XObject");
                            if !has_font && !has_xobject {
                                log::debug!(
                                    "Skipping Form XObject '{}': no Font/XObject in Resources",
                                    name
                                );
                                doc.xobject_text_free_cache
                                    .lock_or_reset()
                                    .insert(xobject_ref);
                                return Ok(());
                            }
                        }
                    }
                } else {
                    // No Resources at all — XObject inherits page-level fonts but
                    // still must be decoded to check for text operators. However,
                    // Form XObjects that are pure graphics often omit Resources
                    // entirely when they have no font/xobject needs. Check if the
                    // page has any active fonts; if not, skip.
                }

                // Decode the stream — check cache first to avoid repeated FlateDecode.
                self.xobject_decode_count += 1;
                let cached_stream = {
                    doc.xobject_stream_cache
                        .lock_or_recover()
                        .get(&xobject_ref)
                        .cloned()
                };
                // Shared with the stream cache: a draw reads the decoded bytes
                // where the cache keeps them instead of copying them.
                let stream_data: std::sync::Arc<Vec<u8>> = if let Some(cached) = cached_stream {
                    cached
                } else {
                    match doc.decode_stream_with_encryption(&xobject, xobject_ref) {
                        Ok(data) => doc.cache_xobject_stream_shared(xobject_ref, data),
                        Err(e) => {
                            crate::extractors::warnings::note_content_left_unread();
                            crate::extractors::warnings::report_content_skipped(format!(
                                "Failed to decode Form XObject '{}' stream: {}, skipping",
                                name, e
                            ));
                            return Ok(());
                        },
                    }
                };
                let open_form_content = self.open_form_content.saturating_add(stream_data.len());
                if open_form_content > crate::limits::MAX_OPEN_FORM_CONTENT {
                    crate::extractors::warnings::note_content_left_unread();
                    crate::limits::report_open_form_content();
                    return Ok(());
                }
                let unread_at_entry = crate::extractors::warnings::content_left_unread();
                doc.note_if_read_in_part(xobject_ref);

                if !crate::document::PdfDocument::may_contain_text(&stream_data) {
                    log::debug!(
                        "Skipping text-free Form XObject '{}' ({} bytes)",
                        name,
                        stream_data.len()
                    );
                    doc.xobject_text_free_cache
                        .lock_or_reset()
                        .insert(xobject_ref);
                    return Ok(());
                }

                // Parse /Matrix from Form XObject dict (default: identity per ISO 32000-1 §8.10.1)
                let form_matrix = if let Some(Object::Array(arr)) = xobject_dict.get("Matrix") {
                    let get_f32 = |i: usize| -> f32 {
                        match arr.get(i) {
                            Some(Object::Real(v)) => *v as f32,
                            Some(Object::Integer(v)) => *v as f32,
                            _ => {
                                if i == 0 || i == 3 {
                                    1.0
                                } else {
                                    0.0
                                }
                            },
                        }
                    };
                    Matrix {
                        a: get_f32(0),
                        b: get_f32(1),
                        c: get_f32(2),
                        d: get_f32(3),
                        e: get_f32(4),
                        f: get_f32(5),
                    }
                } else {
                    Matrix::identity()
                };

                // Parse /BBox (form coordinate space) for the §8.10.1 form clip.
                // A form XObject's painting is clipped to its /BBox; text the form
                // draws outside the BBox is invisible in a conformant renderer and
                // must not be extracted. Stored as [x0,y0,x1,y1]; None disables the
                // clip (defensive — /BBox is required, but malformed dicts exist).
                let form_bbox: Option<[f32; 4]> = match xobject_dict.get("BBox") {
                    Some(Object::Array(arr)) if arr.len() >= 4 => {
                        let f = |i: usize| -> Option<f32> {
                            match arr.get(i) {
                                Some(Object::Real(v)) => Some(*v as f32),
                                Some(Object::Integer(v)) => Some(*v as f32),
                                _ => None,
                            }
                        };
                        match (f(0), f(1), f(2), f(3)) {
                            (Some(a), Some(b), Some(c), Some(d))
                                if a.is_finite()
                                    && b.is_finite()
                                    && c.is_finite()
                                    && d.is_finite() =>
                            {
                                // Normalize so [x0,y0] is the min corner.
                                Some([a.min(c), b.min(d), a.max(c), b.max(d)])
                            },
                            _ => None,
                        }
                    },
                    _ => None,
                };

                // The form's own resource dictionary, when it has a usable one.
                //
                // A form with no `/Resources` entry draws with the resources of
                // the page or form that draws it (ISO 32000-1 §7.8.3), and a
                // null entry is the same as none (§7.3.7). An entry that is
                // present but does not resolve to a dictionary - a reference
                // that cannot be loaded, or a value of another type - names
                // resources the file does not supply. It is not adopted as the
                // form's resources: the form is extracted with the enclosing
                // ones, as an absent entry would be, and the substitution is
                // reported. A reference to an undefined object is the null
                // object (§7.3.10), so it inherits silently instead.
                let failures_before_form = self.resource_failures;
                let own_resources: Option<std::sync::Arc<Object>> = match xobject_dict
                    .get("Resources")
                {
                    None | Some(Object::Null) => None,
                    Some(entry) => {
                        let resolved = match entry.as_reference() {
                            Some(res_ref) => {
                                doc.load_object_shared(res_ref).map_err(|e| e.to_string())
                            },
                            None => Ok(doc.inline_resources_of(xobject_ref, entry)),
                        };
                        match resolved {
                            Ok(obj) if obj.as_dict().is_some() => Some(obj),
                            // A reference to an undefined object is the null
                            // object (§7.3.10), and null is the absent entry
                            // (§7.3.7): the form inherits, and nothing is
                            // unreadable.
                            Ok(obj) if matches!(*obj, Object::Null) => None,
                            other => {
                                let reason = match other {
                                    Ok(obj) => format!(
                                        "it resolves to {} rather than a dictionary",
                                        obj.type_name()
                                    ),
                                    Err(e) => e,
                                };
                                doc.note_resource_failure(
                                    self,
                                    crate::extractors::warnings::WarningCategory::ResourcesUnresolved,
                                    name,
                                    &reason,
                                    format!(
                                        "the /Resources of form XObject /{name} is not a usable \
                                         dictionary ({reason}); the form is extracted with the \
                                         resources of the page or form that draws it"
                                    ),
                                    "7.8.3",
                                );
                                None
                            },
                        }
                    },
                };

                // Only save/restore fonts+resources when XObject has its own Resources.
                // Avoids expensive HashMap clone for XObjects that inherit page fonts.
                let has_own_resources = own_resources.is_some();

                let saved_fonts;
                let saved_resources;
                let saved_xobj_cache;
                let mut saved_form_scope = None;

                if let Some(xobj_res) = own_resources {
                    self.begin_form_fonts();
                    saved_fonts = true;
                    saved_resources = self.resources.clone();
                    saved_xobj_cache = Some(std::mem::take(&mut self.cached_xobject_refs));
                    saved_form_scope = Some(self.resource_scope_form.replace(name.to_string()));

                    if let Err(e) = doc.load_fonts(&xobj_res, self) {
                        log::warn!(
                            "Failed to load fonts for Form XObject '{}': {}, using page fonts",
                            name,
                            e
                        );
                        doc.note_resource_failure(
                            self,
                            crate::extractors::warnings::WarningCategory::FontLoadFailed,
                            "Font",
                            &e.to_string(),
                            format!(
                                "the fonts of form XObject /{name} could not be loaded ({e}); \
                                 its text uses the fonts already loaded for the page"
                            ),
                            "7.8.3",
                        );
                    }

                    self.resources = Some(xobj_res);
                    self.color_space_plans.clear();
                    self.ext_gstate_font_names.clear();
                    self.device_cmyk_transform = None;
                } else {
                    saved_fonts = false;
                    saved_resources = None;
                    saved_xobj_cache = None;
                }

                // Track span count for result caching
                let spans_before = self.spans.len();
                // Stamps at entry, so the cache can store this form's spans
                // relative to where it was drawn.
                let sequence_at_entry = self.span_sequence_counter;
                let bdc_at_entry = self.next_bdc_seq;
                // Under filters, a form recorded only when its walk leaves the
                // marked content around it alone and raises no warning: a
                // replay re-raises none, and the suppression it records
                // depends on the sequences it was drawn in.
                let mc_floor_before =
                    std::mem::replace(&mut self.form_mc_floor, self.marked_content_stack.len());
                let mc_breached_before = std::mem::replace(&mut self.form_mc_breached, false);
                let hid_before = std::mem::replace(&mut self.form_hid_outside_bbox, false);
                let warnings_at_entry = crate::extractors::warnings::warnings_raised();
                // The page's code counts at entry, so the cache can keep the
                // form's share of them.
                let codes_at_entry = crate::fonts::font_dict::open_scope_code_counts();
                let skips_at_entry = self.xobject_skips.len();
                // Same mark for the character layer, so the §8.10.1 /BBox clip
                // below can be applied to the characters as well: character
                // mode draws only them, and a span walk that records glyphs
                // draws both.
                let chars_before = self.chars.len();
                // Ranges of the active layer whose out-of-box text a form drawn
                // inside this one has already judged and reported.
                let judged_mark = self.bbox_judged.len();

                // Save graphics state (implicit q per ISO 32000-1 §8.10.1)
                let depth_before_form = self.state_stack.depth();
                let font_before_form = self.cached_current_font.clone();
                // Past the save bound the implicit save is counted, not
                // stored: keep the state the form must give back here.
                let state_before_form = self
                    .state_stack
                    .at_save_bound()
                    .then(|| self.state_stack.current().clone());
                self.state_stack.save();
                // §8.4.2: the form's own `Q`s cannot reach the page's states.
                let caller_floor = self.state_stack.set_floor(self.state_stack.depth());

                // Concatenate Form XObject /Matrix with CTM
                let state = self.state_stack.current_mut();
                state.ctm = form_matrix.multiply(&state.ctm);
                // The place of the page's text is no part of the form's: a
                // text object begins anew (§9.4.1), and so does text the form
                // shows outside one.
                state.text_matrix = Matrix::identity();
                state.text_line_matrix = Matrix::identity();

                // Effective form→page transform used for every span drawn inside
                // the form; the /BBox clip below maps the BBox through this same
                // CTM so the comparison happens in one coordinate space.
                let form_ctm = self.state_stack.current().ctm;
                // The form is painted inside its /BBox, mapped through its
                // /Matrix and the CTM at `Do` (§8.10.1, Table 95): text it draws
                // outside the box is hidden. A turned form's box is clipped by
                // its upright bound, which hides no glyph inside the box.
                if let Some([bx0, by0, bx1, by1]) = form_bbox.filter(|b| b[2] > b[0] && b[3] > b[1])
                {
                    let c = [
                        form_ctm.transform_point(bx0, by0),
                        form_ctm.transform_point(bx1, by0),
                        form_ctm.transform_point(bx1, by1),
                        form_ctm.transform_point(bx0, by1),
                    ];
                    let min_x = c.iter().map(|p| p.x).fold(f32::INFINITY, f32::min);
                    let max_x = c.iter().map(|p| p.x).fold(f32::NEG_INFINITY, f32::max);
                    let min_y = c.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
                    let max_y = c.iter().map(|p| p.y).fold(f32::NEG_INFINITY, f32::max);
                    if [min_x, max_x, min_y, max_y].iter().all(|v| v.is_finite()) {
                        let bound = Rect::new(min_x, min_y, max_x - min_x, max_y - min_y);
                        self.intersect_text_clip(&[bound]);
                    }
                }

                // Push the Form XObject scope (ISO 32000-1:2008
                // §14.7.4.3). Every MCID emitted inside this form's
                // content stream lives in the form's MCID namespace,
                // *not* the page's. Two distinct forms on the same
                // page that both emit MCID 0 stay distinct because
                // they push different `Form(form_ref)` scopes.
                self.mcid_scope_stack
                    .push(crate::structure::McidScope::Form(xobject_ref));
                let mcid_before_form = self.current_mcid;

                self.xobject_depth += 1;
                let outer_content =
                    std::mem::replace(&mut self.open_form_content, open_form_content);
                let parse_result = self.run_content_stream(&stream_data);
                self.open_form_content = outer_content;
                // A run the form left open in its text object is the form's
                // (§8.10.1: the form's content stream is a self-contained
                // unit): emit it while the form's clip, marked-content scope
                // and span cache still take it and its font is in effect.
                if let Err(e) = self.flush_tj_span_buffer() {
                    log::warn!("flushing a form's last run failed: {e}");
                }
                self.xobject_depth -= 1;
                self.current_mcid = mcid_before_form;
                if let Some(element) = form_page_element {
                    self.mark_form_page_element(spans_before, element);
                }
                // A form the structure tree places as a whole (an object
                // reference, §14.7.4.3): all the text it draws, whatever marked
                // content of its own it sits in, is read under the id the
                // reference gives it, at the element's place.
                if self
                    .document
                    .is_some_and(|doc| doc.object_owned_forms().contains(&xobject_ref))
                {
                    let id = crate::structure::object_reference_mcid(xobject_ref);
                    for span in self.spans.iter_mut().skip(spans_before) {
                        span.mcid = Some(id);
                        span.mcid_scope = Some(crate::structure::McidScope::Form(xobject_ref));
                    }
                }
                // Pop the Form XObject scope pushed before the
                // content-stream walk. Cleared regardless of parse
                // success so the parent stream's scope is correctly
                // restored even on errors.
                self.mcid_scope_stack.pop();
                if let Err(e) = parse_result {
                    log::debug!(
                        "Error parsing Form XObject '{}' content stream: {}, partial text may be extracted",
                        name,
                        e
                    );
                }

                // Report the text this form drew that a clip hides — its
                // /BBox (Table 95: the box "shall be used to clip the form
                // XObject", whatever share of the page the form covers) or a
                // clipping path — once per form and page. The glyphs were
                // flagged as they were drawn; the page's reading leaves them
                // out unless the read options keep them.
                let reports = if self.extract_spans {
                    self.spans[spans_before..].iter().any(|s| s.clipped)
                } else {
                    self.chars[chars_before..].iter().any(|c| c.clipped)
                };
                if reports && form_bbox.is_some() {
                    // Each hidden mark is counted once, by the innermost form
                    // that drew it: a nested form's ranges are in `bbox_judged`.
                    let nested = &self.bbox_judged[judged_mark..];
                    let judged = |i: usize| nested.iter().any(|&(lo, hi)| lo <= i && i < hi);
                    let hidden: usize = if self.extract_spans {
                        (spans_before..self.spans.len())
                            .filter(|&i| !judged(i) && self.spans[i].clipped)
                            .map(|i| {
                                self.spans[i]
                                    .text
                                    .chars()
                                    .filter(|c| !c.is_whitespace())
                                    .count()
                            })
                            .sum()
                    } else {
                        (chars_before..self.chars.len())
                            .filter(|&i| {
                                !judged(i)
                                    && self.chars[i].clipped
                                    && !self.chars[i].char.is_whitespace()
                            })
                            .count()
                    };
                    let page_idx = match self.mcid_scope_stack.first() {
                        Some(crate::structure::McidScope::Page(p)) => *p as usize,
                        _ => 0,
                    };
                    if hidden > 0 {
                        self.form_hid_outside_bbox = true;
                    }
                    let first_report = self.bbox_reported.insert(xobject_ref);
                    if hidden > 0 && first_report {
                        let kept = self.document.is_some_and(|d| {
                            d.page_read_options().clipped_text
                                == crate::page_read_options::ClippedText::Keep
                        });
                        let warning = crate::extractors::warnings::Warning {
                            category: crate::extractors::warnings::WarningCategory::Layout,
                            page: Some(page_idx),
                            message: format!(
                                "{hidden} characters of text a form draws lie outside its /BBox \
                                 or a clip within it, which a viewer does not show; {}",
                                if kept {
                                    "they were kept, flagged as clipped"
                                } else {
                                    "they were left out"
                                }
                            ),
                            spec_section: Some("8.10.1"),
                        };
                        match self.document {
                            Some(doc) => doc.push_structured_warning(warning),
                            None => crate::extractors::warnings::push_global_warning(warning),
                        }
                    }
                    self.bbox_judged.truncate(judged_mark);
                    let layer_end = if self.extract_spans {
                        (spans_before, self.spans.len())
                    } else {
                        (chars_before, self.chars.len())
                    };
                    self.bbox_judged.push(layer_end);
                }

                // Cache span results for self-contained Form XObjects.
                //
                // The cache key `spans_cache_key` already encodes (ObjectRef, ctm_key),
                // so each unique (XObject, CTM) pair gets its own entry. There is no
                // longer any need to restrict caching to identity-CTM invocations —
                // different CTMs produce different cache entries and therefore cannot
                // pollute each other (this was the root cause of issue B1).
                //
                // We still require `has_own_resources` so that font lookups are
                // self-contained; XObjects that inherit page-level fonts would
                // produce spans whose glyph mappings depend on caller context.
                // A form that met an unreadable resource, or a form in it that
                // could not be read, is not cached: another page drawing it must
                // meet, and report, the same failure. Nor is one
                // in which a nested form was skipped as already drawn at that
                // place on this page: what it holds then depends on the page,
                // and another page drawing it shows the nested form's text.
                // A sequence the form opened and left open shapes what is
                // drawn after it, and a replay restores no such sequence.
                let mc_breached =
                    self.form_mc_breached || self.marked_content_stack.len() != self.form_mc_floor;
                let hid = self.form_hid_outside_bbox;
                self.form_hid_outside_bbox = hid_before || hid;
                self.form_mc_floor = mc_floor_before;
                // A breach of an inner form's floor may be one of this one's.
                self.form_mc_breached = mc_breached_before || mc_breached;
                let recordable_under_filters = !has_filters
                    || (!mc_breached
                        && !hid
                        && crate::extractors::warnings::warnings_raised() == warnings_at_entry);
                if has_own_resources
                    && self.extract_spans
                    && !self.is_text_of_forms_cut
                    && recordable_under_filters
                    && self.resource_failures == failures_before_form
                    && self.xobject_skips[skips_at_entry..]
                        .iter()
                        .all(|&skipped| skipped > drawn_at)
                    && Self::seen_before(doc, spans_cache_key)
                {
                    let mut cached = CachedFormSpans::record(
                        &self.spans[spans_before..],
                        sequence_at_entry,
                        self.span_sequence_counter,
                        bdc_at_entry,
                        self.next_bdc_seq,
                    );
                    cached.spacing = self
                        .spacing_records
                        .iter()
                        .filter(|r| {
                            (sequence_at_entry..self.span_sequence_counter).contains(&r.sequence)
                        })
                        .map(|r| SpacingRecord {
                            sequence: r.sequence - sequence_at_entry,
                            ..r.clone()
                        })
                        .collect();
                    let codes_now = crate::fonts::font_dict::open_scope_code_counts();
                    cached.code_mapping = CodeMapping {
                        unmapped: codes_now.0.saturating_sub(codes_at_entry.0),
                        guessed: codes_now.1.saturating_sub(codes_at_entry.1),
                    };
                    // What the form drew, read off the draw order's tail rather
                    // than by walking every pair the page drew.
                    cached.nested = self.xobject_draw_order[drawn_at..].to_vec();
                    cached.fonts = self.spans[spans_before..]
                        .iter()
                        .map(|span| self.span_font(span.sequence).cloned())
                        .collect();
                    cached.is_read_in_part =
                        crate::extractors::warnings::content_left_unread() != unread_at_entry;
                    let mut cache = doc.xobject_spans_cache.lock_or_recover();
                    cache.insert(spans_cache_key, std::sync::Arc::new(cached));
                }

                // Restore graphics state (implicit Q per ISO 32000-1 §8.10.1).
                // §8.10.1 step e (`pdf.md:15225`): the reader "Restores the
                // saved graphics state" — the one saved above, whatever the
                // form's own stream left open. One `restore()` popped a single
                // level, so a form that ran with a `q` unclosed (a large stream
                // read region by region) handed its state back to the page.
                self.state_stack.set_floor(caller_floor);
                self.state_stack.restore_to_depth(depth_before_form);
                if let Some(state) = state_before_form {
                    *self.state_stack.current_mut() = state;
                }
                // Restore fonts, resources, and XObject cache only if saved
                if saved_fonts {
                    self.end_form_fonts();
                }
                // The font in use is the restored state's: the font object
                // current at the `Do`, not the one its name selects in the
                // form's fonts (or the page's, when the font was itself
                // inherited by a form drawing this one).
                self.saved_fonts
                    .retain(|(level, _)| *level <= depth_before_form);
                self.cached_current_font = font_before_form;
                if let Some(res) = saved_resources {
                    self.resources = Some(res);
                    self.color_space_plans.clear();
                    self.ext_gstate_font_names.clear();
                    self.device_cmyk_transform = None;
                }
                if let Some(cache) = saved_xobj_cache {
                    self.cached_xobject_refs = cache;
                }
                if let Some(scope) = saved_form_scope {
                    self.resource_scope_form = scope;
                }
                // Re-evaluate ink exclusion against the restored color space
                // and resources. The XObject may have set an excluded ink that
                // must not persist into the caller's scope.
                if !self.excluded_inks.is_empty() {
                    let cs = self.state_stack.current().fill_color_space.clone();
                    self.inside_excluded_ink = self.is_excluded_ink_color_space(&cs);
                }

                // Keep xobject_ref in processed_xobjects permanently.
                // For text extraction, re-processing the same Form XObject produces
                // identical text. Keeping it prevents O(n!) fan-out in pages with
                // deep XObject trees (e.g., 4000+ nested chart elements).

                Ok(())
            },
            Some("Image") => {
                // Image XObject - no text to extract
                log::debug!("Skipping Image XObject: {}", name);
                Ok(())
            },
            _ => {
                log::debug!("Unknown XObject subtype for '{}': {:?}", name, subtype);
                Ok(())
            },
        }
    }

    /// Get the current artifact type from the marked content stack.
    fn current_artifact_type(&self) -> Option<ArtifactType> {
        self.current_artifact_owner()
            .and_then(|ctx| ctx.artifact_type.clone())
    }

    /// The innermost open marked-content sequence that classifies the
    /// content as an artifact.
    fn current_artifact_owner(&self) -> Option<&MarkedContentContext> {
        if let Some(top) = self.mark_inherit_top() {
            return top
                .and_then(|m| m.artifact_type_owner)
                .and_then(|i| self.marked_content_stack.get(i));
        }
        self.marked_content_stack
            .iter()
            .rev()
            .find(|ctx| ctx.artifact_type.is_some())
    }

    /// Flush accumulated TJ buffer into a single TextSpan.
    ///
    /// This creates one span for the entire buffer content, properly calculating
    /// the total width including character spacing (Tc) and word spacing (Tw).
    fn flush_tj_buffer(&mut self, mut buffer: TjBuffer) -> Result<()> {
        if buffer.is_empty() {
            return Ok(());
        }
        if let Some(parts) = buffer.split_at_wide_gaps() {
            for part in parts {
                self.flush_tj_buffer(part)?;
            }
            return Ok(());
        }

        buffer.trim_taken_back_trailing_spacing();
        let (run_box, past_pen) = buffer.boxes();

        // Use pre-computed values from buffer creation (avoids
        // matrix multiply + sqrt + HashMap lookup + transform_point per flush)
        let effective_font_size = buffer.effective_font_size;
        let font_weight = buffer.font_weight;
        let is_italic_span = buffer.is_italic;

        // Move owned strings out of buffer (avoids clone)
        let font_name_span = buffer
            .font_name
            .take()
            .unwrap_or_else(|| "Unknown".to_string());

        // RTL text correction: use the confidence-gated geometric
        // detector when `char_widths` gives us per-character user-space
        // x-positions, falling back to the coarse "buffer's net horizontal
        // advance is positive" heuristic only for genuinely ambiguous/short
        // runs. Mirrors `flush_tj_span_buffer`'s handling — this used to be
        // the one flush site still on the earlier `accumulated_width > 0.0`
        // check, which (since `accumulated_width` only ever sums *positive*
        // glyph widths — TJ kerning offsets never subtract from it) is true
        // for nearly every non-empty RTL buffer and so was unconditionally
        // reversing every RTL run regardless of its actual source order.
        let mut text = std::mem::take(&mut buffer.unicode);
        let mut drawn_x = buffer.drawn_origins(&text);
        // Whether the geometric verdict below settled the run's direction.
        let mut bidi_settled = buffer.reversed;
        if text.len() > 1 && !buffer.reversed {
            let has_rtl = text
                .chars()
                .any(|c| crate::text::rtl_detector::is_rtl_text(c as u32));
            if has_rtl {
                drawn_x.clear();
                let chars: Vec<char> = text.chars().collect();
                let verdict = if chars.len() == buffer.char_widths.len()
                    && !buffer.char_widths.is_empty()
                {
                    let mut chars_with_x: Vec<(char, f32)> = Vec::with_capacity(chars.len());
                    let mut cursor_text_space = 0.0_f32;
                    for (i, c) in chars.iter().enumerate() {
                        let user_x = buffer.user_pos_x + cursor_text_space * buffer.user_h_scale;
                        chars_with_x.push((*c, user_x));
                        cursor_text_space += buffer.char_widths[i];
                    }
                    crate::text::bidi::detect_visual_order_run(&chars_with_x)
                } else if !buffer.char_widths.is_empty()
                    && crate::text::bidi::is_pure_rtl_letter_run(&text)
                {
                    // A glyph decoded to two characters (lam-alef, `ﻻ` →
                    // `لا`), so characters and glyph positions cannot be
                    // paired; every letter is RTL, so the positions alone
                    // carry the direction.
                    let mut xs: Vec<f32> = Vec::with_capacity(buffer.char_widths.len());
                    let mut cursor_text_space = 0.0_f32;
                    for w in &buffer.char_widths {
                        xs.push(buffer.user_pos_x + cursor_text_space * buffer.user_h_scale);
                        cursor_text_space += w;
                    }
                    crate::text::bidi::detect_visual_order_positions(&xs)
                } else {
                    crate::text::bidi::RunOrder::Ambiguous
                };
                bidi_settled = !matches!(verdict, crate::text::bidi::RunOrder::Ambiguous);
                text = crate::text::bidi::apply_rtl_verdict(
                    &text,
                    verdict,
                    buffer.accumulated_width > 0.0,
                    matches!(buffer.render_mode, 3 | 7),
                );
            }
        }

        let hanging_shift =
            hanging_glyph_shift(buffer.hanging_ink, effective_font_size, buffer.wmode);
        let span = TextSpan {
            provenance: None,
            text,
            bbox: Rect {
                y: run_box.y + hanging_shift,
                ..run_box
            },
            font_name: font_name_span,
            font_size: effective_font_size,
            font_weight,
            color: Color::new(
                buffer.fill_color_rgb.0,
                buffer.fill_color_rgb.1,
                buffer.fill_color_rgb.2,
            ),
            mcid: buffer.mcid,
            mcid_scope: Some(self.current_mcid_scope()),
            sequence: self.span_sequence_counter,
            bdc_seq: self.current_bdc_seq(),
            split_boundary_before: false,
            offset_semantic: false,
            char_spacing: buffer.char_space, // Tc - captured from PDF content stream
            word_spacing: buffer.word_space, // Tw - captured from PDF content stream
            horizontal_scaling: buffer.horizontal_scaling, // Tz - captured from PDF content stream
            is_italic: is_italic_span,
            is_monospace: buffer.is_monospace,
            primary_detected: false,
            artifact_type: self.current_artifact_type(),
            char_widths: {
                let mut cw = std::mem::take(&mut buffer.char_widths);
                let h = buffer.user_h_scale;
                for w in &mut cw {
                    *w *= h;
                }
                cw
            },
            char_x_offsets: drawn_x,
            past_pen,
            heading_level: None,
            rotation_degrees: buffer.rotation_degrees,
            bidi_settled,
            wmode: buffer.wmode,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            text_rise: buffer.text_rise,
            rtl_draw_logical: false,
            visual_order: false,
            mirrored: buffer.mirrored,
            page_rotation_applied: 0,
            render_mode: buffer.render_mode,
            replacement_text: buffer.replacement,
            caps: buffer.caps,
            clipped: false,
            font_key: 0,
        };
        self.record_span_spacing(&mut buffer, &span);
        self.span_sequence_counter += 1;

        self.push_span_unless_suppressed(span, buffer.run_axes, buffer.cached_font.clone());
        Ok(())
    }

    /// Calculate total width of TJ buffer using PDF spec formula.
    ///
    /// Process TJ array according to configured word boundary detection mode.
    ///
    /// Per PDF Spec ISO 32000-1:2008 Section 9.4.4,
    /// this method dispatches to either:
    /// - process_tj_array_tiebreaker(): WordBoundaryMode::Tiebreaker (default)
    /// - process_tj_array_primary(): WordBoundaryMode::Primary
    fn process_tj_array(&mut self, array: &[TextElement]) -> Result<()> {
        match self.word_boundary_mode {
            WordBoundaryMode::Tiebreaker => self.process_tj_array_tiebreaker(array),
            WordBoundaryMode::Primary => self.process_tj_array_primary(array),
        }
    }

    /// Process TJ array using tiebreaker mode (backward compatible).
    ///
    /// This is the legacy code path used when
    /// WordBoundaryMode::Tiebreaker is configured.
    ///
    /// Maintains 100% backward compatibility with existing behavior.
    /// Word boundaries are detected only as a tiebreaker when TJ offset
    /// and geometric signals contradict each other.
    ///
    /// Per PDF Spec ISO 32000-1:2008, Section 9.4.4 NOTE 6:
    /// "The performance of text searching (and other text extraction operations) is
    /// significantly better if the text strings are as long as possible."
    ///
    /// This method buffers consecutive strings into a single span, only breaking on:
    /// - Large negative offsets (indicating word boundaries)
    /// - End of TJ array
    fn process_tj_array_tiebreaker(&mut self, array: &[TextElement]) -> Result<()> {
        // Character-level tracking for word boundary detection
        // Collect detailed character information during TJ array processing
        // Per ISO 32000-1:2008 Section 9.4.4, character-level data improves accuracy

        self.tj_character_array.clear();
        self.current_x_position = 0.0;

        // Copy state data to avoid holding reference while borrowing self mutably
        let font_size = self.state_stack.current().font_size;
        let horizontal_scaling = self.state_stack.current().horizontal_scaling / 100.0;
        let font_name = self.state_stack.current().font_name.clone();
        let char_space = self.state_stack.current().char_space;
        let word_space = self.state_stack.current().word_space;

        let mut buffer = TjBuffer::new(
            self.state_stack.current(),
            self.current_mcid,
            self.cached_current_font.clone(),
        );
        // Only the other mode reads the characters, and of an array longer than
        // this it reads none: it is taken as this mode takes it. Each byte of
        // the array is a record of its own.
        let mut tracks_characters = self.word_boundary_mode == WordBoundaryMode::Primary;
        let mut _element_count = 0;
        // Whether what the array has given so far ends in a space: a gap of
        // several numbers, or one after a space, is one word gap.
        let mut after_a_space = false;
        // A space span put in for an offset, by index, with the character
        // before it: taken out again when the next string opens with a
        // character that continues that one's cluster (see below).
        let mut offset_space: Option<(usize, Option<char>, char, f32)> = None;
        // A space put in for a number before the array's first string while
        // the pen stands back behind text drawn on its line, by index: taken
        // out again when that string opens with a letter or digit, which the
        // number only places inside a word (see below).
        let mut placing_space: Option<usize> = None;

        for (idx, element) in array.iter().enumerate() {
            _element_count += 1;
            match element {
                TextElement::String(s) => {
                    // Collect character-level data before processing buffer
                    // Extract individual characters with their properties
                    if tracks_characters
                        && self.tj_character_array.len().saturating_add(s.len())
                            > Self::MAX_TRACKED_TJ_BYTES
                    {
                        self.tj_character_array.clear();
                        tracks_characters = false;
                    }
                    if let Some(name) = font_name.as_ref().filter(|_| tracks_characters) {
                        if let Some(font) = self.fonts.get(name) {
                            // The detector works on Unicode, so it records the
                            // code's character rather than the code.
                            let decode = |cid: u32, nbytes: usize| -> (u32, f32) {
                                let char_code = font
                                    .char_to_unicode_str(cid)
                                    .and_then(|u| u.chars().next())
                                    .or_else(|| {
                                        (nbytes == 1)
                                            .then(|| font.get_encoded_char(cid as u8))
                                            .flatten()
                                    })
                                    .map(|ch| ch as u32)
                                    .unwrap_or(cid);
                                (char_code, font.glyph_width(cid))
                            };
                            // Read once per code in span mode; the look ahead
                            // records nothing (see below), and character mode's
                            // run is undone and decodes afresh.
                            let key = Arc::as_ptr(font) as usize;
                            // A bounded cache: a page's forms can bring fonts of
                            // their own, and an entry keeps its font alive, so
                            // the memo is emptied rather than let grow past a
                            // page's worth of fonts.
                            if self.extract_spans
                                && !self.tj_prepass_memo.contains_key(&key)
                                && self.tj_prepass_memo.len() >= Self::TJ_PREPASS_MEMO_FONTS
                            {
                                self.tj_prepass_memo.clear();
                            }
                            let mut memo = self.extract_spans.then(|| {
                                &mut self
                                    .tj_prepass_memo
                                    .entry(key)
                                    .or_insert_with(|| (Arc::clone(font), Box::new([None; 256])))
                                    .1
                            });
                            // One record per character code, not per byte: a
                            // composite font's codes are several bytes wide
                            // (§9.7.6.2), and each advances by its own width
                            // (§9.4.4).
                            // The show below decodes each code again and
                            // records what it finds; this look ahead records
                            // nothing, so a code is counted once.
                            let lookahead = crate::fonts::font_dict::CidGuessScope::begin();
                            for (cid, nbytes) in TextCharIter::new(s, Some(font)) {
                                let (char_code, glyph_width) = match memo.as_mut() {
                                    Some(memo) if nbytes == 1 && cid < 256 => *memo[cid as usize]
                                        .get_or_insert_with(|| decode(cid, nbytes)),
                                    _ => decode(cid, nbytes),
                                };

                                // Check if this is a ligature character (U+FB00-U+FB04)
                                let is_ligature = Self::is_ligature_code(char_code);

                                // Create CharacterInfo for this character
                                // The tj_offset will be applied when we encounter the next Offset element
                                let char_info = CharacterInfo {
                                    code: char_code,
                                    glyph_id: None, // Could be enhanced to extract actual GID
                                    width: glyph_width,
                                    x_position: self.current_x_position,
                                    tj_offset: None, // Will be set if next element is Offset
                                    font_size,
                                    is_ligature,
                                    original_ligature: None,
                                    protected_from_split: false,
                                };

                                self.tj_character_array.push(char_info);

                                // Update current X position (in text space units)
                                // §9.3.3: word spacing applies only to the
                                // single-byte character code 32.
                                let char_advance = glyph_width * horizontal_scaling
                                    + char_space
                                    + (if nbytes == 1 && cid == 0x20 {
                                        word_space
                                    } else {
                                        0.0
                                    });
                                self.current_x_position += char_advance;
                            }
                            drop(lookahead);
                        }
                    }

                    // Single-pass: append unicode + compute width + advance position
                    let before = self
                        .in_reversed_chars()
                        .then_some((buffer.unicode.len(), buffer.char_widths.len()));
                    self.append_advance_buffer(&mut buffer, s)?;
                    if let Some((c, w)) = before {
                        buffer.reverse_appended_string(c, w);
                    }
                    // An offset inside a syllable — a vowel sign, virama or
                    // tone mark drawn with its own advance, a little apart
                    // from its consonant — is no word gap whatever its size
                    // (`continues_cluster`); the space put in for it comes
                    // out while it is still the last span.
                    if let Some(space_idx) = placing_space.take() {
                        let opens = buffer.unicode.chars().next();
                        if space_idx + 1 == self.spans.len()
                            && opens.is_some_and(char::is_alphanumeric)
                        {
                            self.spans.pop();
                        }
                    }
                    if let Some((space_idx, base, prev, gap_em)) = offset_space.take() {
                        let opens = buffer.unicode.chars().next();
                        if space_idx + 1 == self.spans.len()
                            && opens.is_some_and(|c| {
                                crate::text::script_class::continues_cluster(base, prev, c, gap_em)
                            })
                        {
                            self.spans.pop();
                        }
                    }
                },
                TextElement::Offset(offset) => {
                    let along_line = self.tj_number_along_line(*offset);
                    // Track TJ offset for statistical analysis
                    // Per ISO 32000-1:2008 Section 9.4.4, collect all TJ values
                    // to detect justified vs normal text through coefficient of variation
                    if self.tj_offset_history.len() < 10000 {
                        // Keep history reasonable size (first 10k offsets per document)
                        // and update the running accumulators.
                        let x = along_line as f64;
                        self.tj_sum += x;
                        self.tj_sum_sq += x * x;
                        self.tj_offset_history.push(along_line);
                        self.tj_stats_len = self.tj_offset_history.len();
                    }

                    // Associate TJ offset with the last character
                    // The offset applies AFTER the previous string, affecting spacing to next string
                    if !self.tj_character_array.is_empty() {
                        let last_idx = self.tj_character_array.len() - 1;
                        self.tj_character_array[last_idx].tj_offset = Some(along_line as i32);
                    }

                    // Check if this offset indicates a word boundary
                    // Per PDF spec: negative offsets increase spacing, or
                    // positive ones in vertical writing (§9.4.3)
                    // Use geometry-based adaptive threshold
                    let threshold = self.calculate_adaptive_tj_threshold();
                    if self.tj_offset_gap(*offset) < threshold {
                        // Note: the split-word symptoms ("diffe rent", "cha nge",
                        // "equivalen t") are handled at the higher level by the
                        // intra-word kerning guard in `should_insert_space`. An
                        // earlier TJ-side guard here (commit b2c6484) used a
                        // letter-letter + |offset| < space-glyph-width rule, but
                        // that rule misclassified real inter-word gaps in
                        // tightly-justified PDFs (LaTeX academic papers, Docling
                        // output) where producers encode word boundaries as TJ
                        // offsets smaller than a full space glyph. The
                        // span-merge-time guard has more context (full bbox,
                        // WordBoundaryDetector) and avoids that false positive.
                        //
                        // Check if buffer ends with space BEFORE flushing
                        // This prevents double spaces when TJ processor inserts space
                        // AND span merging would insert space at the same boundary.
                        let buffer_last = buffer.unicode.chars().next_back();
                        let ends_with_space =
                            buffer_last.map_or(after_a_space, char::is_whitespace);
                        after_a_space = ends_with_space;
                        let buffer_base =
                            crate::text::script_class::base_before_last(&buffer.unicode);
                        // Flush buffer before space
                        self.flush_tj_buffer(buffer)?;

                        // Check if the next element in the TJ array is a string
                        // that starts with whitespace. If so, DON'T insert a space to avoid doubling.
                        // This prevents patterns like "word " + " next" = "word next" (double space)
                        let next_element_starts_with_space = if idx + 1 < array.len() {
                            if let TextElement::String(next_s) = &array[idx + 1] {
                                next_s.first().is_some_and(|&byte| {
                                    byte == 0x20 || byte == 0x09 || byte == 0x0A || byte == 0x0D
                                })
                            } else {
                                false
                            }
                        } else {
                            false
                        };

                        // Only insert space if neither side already has
                        // whitespace. A number before the array's first
                        // string whose pen stands back behind text already
                        // drawn on its line (the line's origin, set again)
                        // places that string (§9.4.3): before a letter or a
                        // digit it puts the string inside a word drawn in
                        // pieces, and its space comes out again once the
                        // string's first character is known (`G ROUND`);
                        // before punctuation (a contents line's leader dots)
                        // it is a gap and keeps its space.
                        let placing = buffer_last.is_none() && self.pen_stands_behind_drawn_text();
                        if buffer_last.is_none() {
                            // One more number of the same gap.
                            if let Some((_, _, _, gap_em)) = offset_space.as_mut() {
                                *gap_em -= along_line / 1000.0;
                            }
                        }
                        if !ends_with_space && !next_element_starts_with_space {
                            // Insert space character as separate span
                            let before = self.spans.len();
                            self.insert_space_as_span()?;
                            after_a_space = true;
                            if placing && self.spans.len() == before + 1 {
                                placing_space = Some(before);
                            }
                            if self.spans.len() == before + 1 {
                                // The offset is in thousandths of an em (§9.4.3).
                                let gap_em = -along_line / 1000.0;
                                offset_space =
                                    buffer_last.map(|c| (before, buffer_base, c, gap_em));
                            }
                        }

                        // Apply the TJ offset to the text matrix BEFORE
                        // creating the new buffer so its `user_pos_x`
                        // captures the actual draw position of the next
                        // string. Otherwise the buffer anchors at the
                        // pre-offset position and every subsequent span
                        // on the line inherits the missing tx.
                        self.advance_position_for_offset(*offset)?;

                        // Start new buffer with current state
                        buffer = TjBuffer::new(
                            self.state_stack.current(),
                            self.current_mcid,
                            self.cached_current_font.clone(),
                        );
                    } else if self.offset_leaves_the_run(&buffer, *offset) {
                        // The next string is placed as a `Tm` or `Td` there
                        // would place it, and is a run of its own.
                        after_a_space = buffer
                            .unicode
                            .chars()
                            .next_back()
                            .map_or(after_a_space, char::is_whitespace);
                        self.flush_tj_buffer(buffer)?;
                        self.advance_position_for_offset(*offset)?;
                        buffer = TjBuffer::new(
                            self.state_stack.current(),
                            self.current_mcid,
                            self.cached_current_font.clone(),
                        );
                    } else {
                        // Sub-threshold offset: matrix advances but the
                        // current buffer keeps accumulating, so apply
                        // the offset unconditionally here as well.
                        self.advance_position_for_offset(*offset)?;
                        // Fold the same displacement into the buffer's
                        // advance record. Historically only the text matrix
                        // moved, so these kerning/word-space offsets were
                        // dropped from `char_widths`/`accumulated_width` —
                        // leaving the span's reconstructed per-glyph positions
                        // drifting behind the true render (poppler/PDFium/
                        // pymupdf all fold the offset into the advance). On
                        // justified body text drawn as one continuous buffer,
                        // the many small post-space offsets accumulate into a
                        // multi-point undershoot. Folding keeps
                        // `sum(char_widths) == accumulated_width == matrix
                        // advance` by construction.
                        //
                        // Before any glyph there is nothing to fold it into,
                        // and the buffer's origin was captured before the
                        // point moved: a `TJ` that OPENS with a number —
                        // `[3617(41 )]TJ`, a table cell walked 28.9 pt back
                        // from where the previous cell's word space left the
                        // point, as Word writes every cell — had its span
                        // begin 28.9 pt right of its first glyph and run on
                        // into the next cell, and the table detector put `41`
                        // and `293` in one cell. The run begins at
                        // the adjusted point (§9.4.3), so the buffer does.
                        if buffer.char_widths.is_empty() {
                            buffer = TjBuffer::new(
                                self.state_stack.current(),
                                self.current_mcid,
                                self.cached_current_font.clone(),
                            );
                        } else {
                            self.fold_offset_into_buffer(&mut buffer, *offset);
                        }
                    }
                },
            }
        }

        // Flush remaining buffer
        if !buffer.is_empty() {
            self.flush_tj_buffer(buffer)?;
        }

        Ok(())
    }

    /// Process TJ array using primary detection mode.
    ///
    /// This implementation:
    /// 1. Creates BoundaryContext from graphics state
    /// 2. Calls WordBoundaryDetector to detect boundaries in tj_character_array
    /// 3. Apply ligature expansion decisions
    /// 4. Partitions characters into clusters at boundary positions
    /// 5. Converts each cluster to a TextSpan with proper bounding boxes
    /// 6. Marks spans with primary_detected flag
    fn process_tj_array_primary(&mut self, array: &[TextElement]) -> Result<()> {
        // Primary detection mode implementation

        // Step 1: If no characters collected, fall back to tiebreaker behavior
        if self.tj_character_array.is_empty() {
            return self.process_tj_array_tiebreaker(array);
        }

        // Step 2: Create BoundaryContext from current graphics state
        let context = self.create_boundary_context();

        // Step 3: Create WordBoundaryDetector and detect boundaries
        // OPTIMIZATION: Detect document script profile to skip unnecessary detectors
        let script = DocumentScript::detect_from_characters(&self.tj_character_array);
        // The detector judges each `TJ` number against the extractor's own
        // threshold (`space_insertion_threshold`, set by the config or an
        // `ExtractionProfile`, in thousandths of an em as a `TJ` number is), not
        // a default of its own: one setting decides the word gap in both modes.
        // The detector widens it for character and word spacing itself.
        let detector = WordBoundaryDetector::new()
            .with_document_script(script)
            .with_tj_threshold(self.config.space_insertion_threshold.round() as i32);
        let boundaries = detector.detect_word_boundaries(&self.tj_character_array, &context);

        // Step 4: If no boundaries detected, process entire array as single span
        if boundaries.is_empty() {
            // All characters form a single word
            return self.process_tj_array_tiebreaker(array);
        }

        // Step 3.5: Apply ligature expansion decisions
        // This intelligently splits ligatures at word boundaries
        self.apply_ligature_decisions()?;

        // Step 5: Partition characters into clusters at boundary positions
        let clusters =
            self.partition_characters_by_boundaries(&self.tj_character_array, boundaries);

        // Step 6: Convert each cluster to a TextSpan
        for cluster in clusters {
            if !cluster.is_empty() {
                self.cluster_to_span(&cluster)?;
            }
        }

        Ok(())
    }

    /// Create BoundaryContext from current graphics state.
    ///
    /// Per ISO 32000-1:2008 Section 9.3, extracts text state parameters
    /// used by WordBoundaryDetector to make boundary decisions.
    fn create_boundary_context(&self) -> BoundaryContext {
        let state = self.state_stack.current();
        BoundaryContext {
            font_size: state.font_size,
            horizontal_scaling: state.horizontal_scaling,
            word_spacing: state.word_space,
            char_spacing: state.char_space,
        }
    }

    /// Partition character array into clusters at boundary positions.
    ///
    /// # Arguments
    /// * `characters` - Full character array from TJ processing
    /// * `boundaries` - Boundary indices (positions where word boundaries occur)
    ///
    /// # Returns
    /// Vector of character clusters, where boundaries separate clusters
    fn partition_characters_by_boundaries(
        &self,
        characters: &[CharacterInfo],
        boundaries: Vec<usize>,
    ) -> Vec<Vec<CharacterInfo>> {
        if boundaries.is_empty() {
            return vec![characters.to_vec()];
        }

        let mut clusters = Vec::new();
        let mut prev = 0;

        for boundary_idx in boundaries {
            if boundary_idx > prev {
                clusters.push(characters[prev..boundary_idx].to_vec());
            }
            prev = boundary_idx;
        }

        // Add remaining characters after last boundary
        if prev < characters.len() {
            clusters.push(characters[prev..].to_vec());
        }

        clusters
    }

    /// Convert a character cluster to a TextSpan.
    ///
    /// Calculates bounding box from character positions and creates
    /// a single TextSpan marked with primary_detected flag.
    ///
    /// # Arguments
    /// * `cluster` - Character cluster from partitioning
    fn cluster_to_span(&mut self, cluster: &[CharacterInfo]) -> Result<()> {
        if cluster.is_empty() {
            return Ok(());
        }

        // Snapshot the current MCID scope before borrowing graphics
        // state so the borrow checker doesn't reject the
        // `current_mcid_scope()` call at span construction time.
        let mcid_scope = self.current_mcid_scope();
        let state = self.state_stack.current();

        // Step 1: Calculate bounding box from character positions in text space
        // X position: from first character to end of last character
        let text_min_x = cluster[0].x_position;
        // Safety: caller checks cluster.is_empty() above and returns early
        let last = cluster.last().expect("cluster verified non-empty above");
        let text_max_x = last.x_position + last.width;
        let text_width = (text_max_x - text_min_x).max(0.0);

        // Height from font size
        let height = cluster[0].font_size.abs() * state.text_matrix.d.abs().max(1.0);

        // Step 2: Apply CTM to convert from text space to user space
        // Per PDF Spec ISO 32000-1:2008 Section 9.4.4
        let text_matrix = state.text_matrix;
        let ctm = state.ctm;
        let text_rise = state.text_rise;
        // §9.3.7: the rise is the text-space y (see `flush`).
        let text_pos = text_matrix.transform_point(text_min_x, text_rise);
        let user_pos = ctm.transform_point(text_pos.x, text_pos.y);

        // Transform the width as well (accounting for matrix scaling)
        let user_width = text_width * text_matrix.a.abs() * ctm.a.abs();

        // Step 3: Create bounding box rectangle in user space
        let bbox = Rect {
            x: user_pos.x,
            y: user_pos.y,
            width: user_width.max(text_width), // Use larger of the two for safety
            height,
        };

        // Step 3: the cluster's text. Each record already holds its code's
        // Unicode value (§9.10.2), so it is not mapped a second time.
        let mut unicode_text: String = cluster
            .iter()
            .filter_map(|char_info| char::from_u32(char_info.code))
            .collect();

        // Whether Step 3b settled the run's direction from its geometry.
        let mut bidi_settled = false;
        // Step 3b: RTL text correction — reverse visual-order characters to logical order.
        //
        // PDF stores characters in content-stream order. For RTL scripts
        // (Arabic / Hebrew), the producer may emit text in either:
        //   * **visual order** — glyphs drawn left-to-right in user space
        //     even though the script reads right-to-left (legacy Acrobat
        //     output, pre-shaped Arabic, the Magic Palace Eilat PDF
        //     from a reported defect), OR
        //   * **logical order** — glyphs drawn right-to-left in user space
        //     because the producer ran its own bidi pass before drawing
        //     (modern Word with bidi, a Hebrew reference file drawn right to left
        //     test fixture).
        //
        // We use the confidence-gated geometric detector
        // [`text::bidi::detect_visual_order_run`] when the
        // cluster has ≥4 RTL letters with clear X-monotonicity. For
        // shorter clusters (or `Ambiguous` verdict) we fall back to the
        // pre-v0.3.54 simple `last_x > first_x` heuristic — keeps the
        // existing 2-3-char RTL run behaviour byte-identical so the
        // upstream invariants (Arabic CID-TrueType samples, the
        // `right_to_left_02` fixture) still pass.
        if unicode_text.len() > 1 && cluster.len() >= 2 {
            let has_rtl = unicode_text
                .chars()
                .any(|c| crate::text::rtl_detector::is_rtl_text(c as u32));
            if has_rtl {
                // Build (char, user_x) pairs for the geometric detector.
                // One pair per source character — when the decoded
                // string has more chars than the cluster (e.g. ligature
                // expansion `fi` → "fi"), use the first decoded char as
                // a representative since they share the same source x.
                let font_for_cluster = state.font_name.as_ref().and_then(|n| self.fonts.get(n));
                let mut chars_with_x: Vec<(char, f32)> = Vec::with_capacity(cluster.len());
                // These codes were decoded and counted when shown; this
                // second look records nothing.
                let _second_look = crate::fonts::font_dict::CidGuessScope::begin();
                for ci in cluster {
                    let decoded_first = font_for_cluster
                        .and_then(|f| f.char_to_unicode_str(ci.code))
                        .and_then(|s| s.chars().next());
                    if let Some(c) = decoded_first {
                        let p = text_matrix.transform_point(ci.x_position, text_rise);
                        let user_x = ctm.transform_point(p.x, p.y).x;
                        chars_with_x.push((c, user_x));
                    }
                }
                let verdict = crate::text::bidi::detect_visual_order_run(&chars_with_x);
                bidi_settled = !matches!(verdict, crate::text::bidi::RunOrder::Ambiguous);
                // Pre-v0.3.54 simple heuristic — used only as the
                // `Ambiguous` fallback (short cluster or mixed signal) so
                // existing 2-3-char RTL runs keep working; the pdfium
                // Hebrew file drawn right to left and similar land on
                // `Logical` above and are left alone regardless.
                let first_x = {
                    let p = text_matrix.transform_point(cluster[0].x_position, text_rise);
                    ctm.transform_point(p.x, p.y).x
                };
                let last_x = {
                    let p = text_matrix.transform_point(last.x_position, text_rise);
                    ctm.transform_point(p.x, p.y).x
                };
                unicode_text = crate::text::bidi::apply_rtl_verdict(
                    &unicode_text,
                    verdict,
                    last_x > first_x,
                    matches!(state.render_mode, 3 | 7),
                );
            }
        }

        // Step 4: Determine font weight
        let font_weight = if let Some(font_name) = state.font_name.as_ref() {
            if let Some(font) = self.fonts.get(font_name) {
                if font.is_bold() {
                    FontWeight::Bold
                } else {
                    FontWeight::Normal
                }
            } else {
                FontWeight::Normal
            }
        } else {
            FontWeight::Normal
        };

        // Determine if italic
        let is_italic = state
            .font_name
            .as_ref()
            .and_then(|name| self.fonts.get(name))
            .is_some_and(|font| font.is_italic())
            || leans_as_italic(&state.text_matrix.multiply(&state.ctm));

        // Step 5: Create TextSpan with primary_detected flag
        let axes = run_axes(&state.text_matrix.multiply(&state.ctm));
        let span = TextSpan {
            provenance: None,
            text: unicode_text,
            bbox,
            font_name: state
                .font_name
                .clone()
                .unwrap_or_else(|| "Unknown".to_string()),
            font_size: cluster[0].font_size,
            font_weight,
            color: Color::new(
                state.fill_color_rgb.0,
                state.fill_color_rgb.1,
                state.fill_color_rgb.2,
            ),
            mcid: self.current_mcid,
            mcid_scope: Some(mcid_scope),
            sequence: self.span_sequence_counter,
            bdc_seq: self.current_bdc_seq(),
            split_boundary_before: false,
            offset_semantic: false,
            char_spacing: state.char_space,
            word_spacing: state.word_space,
            horizontal_scaling: state.horizontal_scaling,
            is_italic,
            is_monospace: false,
            primary_detected: true,
            artifact_type: None,
            char_widths: vec![],
            char_x_offsets: Vec::new(),
            heading_level: None,
            rotation_degrees: snap_run_rotation(&state.text_matrix.multiply(&state.ctm)),
            bidi_settled,
            wmode: state.text_wmode,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            past_pen: Vec::new(),
            text_rise: if state.font_size > 0.0 {
                state.text_rise / state.font_size
            } else {
                0.0
            },
            rtl_draw_logical: false,
            visual_order: false,
            mirrored: run_is_mirrored(&state.text_matrix.multiply(&state.ctm)),
            page_rotation_applied: 0,
            render_mode: state.render_mode,
            // Set in the run's font: the space takes that font's caps flags
            // too, or it would part the run's words in two when spans merge.
            replacement_text: false,
            caps: state
                .font_name
                .as_ref()
                .and_then(|n| self.fonts.get(n))
                .and_then(|f| f.flags)
                .map_or(crate::model::FontCaps::None, crate::model::FontCaps::from_flags),
            clipped: false,
            font_key: 0,
        };

        // Step 6: Increment sequence counter and add to spans
        self.span_sequence_counter += 1;
        self.push_span_unless_suppressed(span, axes, self.cached_current_font.clone());

        Ok(())
    }

    /// Check if a character code is a ligature (U+FB00-U+FB04).
    ///
    /// Standard ligatures supported:
    /// - U+FB00: ff (LATIN SMALL LIGATURE FF)
    /// - U+FB01: fi (LATIN SMALL LIGATURE FI)
    /// - U+FB02: fl (LATIN SMALL LIGATURE FL)
    /// - U+FB03: ffi (LATIN SMALL LIGATURE FFI)
    /// - U+FB04: ffl (LATIN SMALL LIGATURE FFL)
    fn is_ligature_code(code: u32) -> bool {
        matches!(code, 0xFB00..=0xFB04)
    }

    /// Apply ligature expansion decisions after word boundary detection.
    ///
    /// This method processes the character array after boundary detection,
    /// making intelligent decisions about whether to split ligatures.
    ///
    /// Algorithm:
    /// 1. Iterate through character array
    /// 2. For each ligature character:
    ///    - Get next character (if exists)
    ///    - Call LigatureDecisionMaker::decide()
    ///    - If Split: expand to component characters with proportional widths
    ///    - If Keep: leave as-is
    /// 3. Recalculate x_positions for all following characters after splits
    fn apply_ligature_decisions(&mut self) -> Result<()> {
        use crate::text::ligature_processor::{
            expand_ligature_to_chars, LigatureDecision, LigatureDecisionMaker,
        };

        let context = self.create_boundary_context();
        let mut result = Vec::new();
        let mut i = 0;

        // OPTIMIZATION: Single-pass reconstruction instead of Vec::insert() in loop
        // This fixes O(n²) complexity to O(n) by avoiding repeated insertions
        // Vec::insert was causing 50× slowdown for ligature-heavy PDFs
        while i < self.tj_character_array.len() {
            let char_info = &self.tj_character_array[i];

            // If not a ligature, keep as-is
            if !char_info.is_ligature {
                result.push(char_info.clone());
                i += 1;
                continue;
            }

            // Get next character without cloning
            let next_char = if i + 1 < self.tj_character_array.len() {
                Some(&self.tj_character_array[i + 1])
            } else {
                None
            };

            // Make decision using references
            let decision = LigatureDecisionMaker::decide(char_info, &context, next_char);

            if decision == LigatureDecision::Split {
                // Get the ligature character from code
                let ligature_char = char::from_u32(char_info.code).unwrap_or('?');
                let original_width = char_info.width;
                let original_x = char_info.x_position;
                let font_size = char_info.font_size;

                // Expand to component characters
                let components = expand_ligature_to_chars(ligature_char, original_width);

                if !components.is_empty() {
                    // Add first component (replacing the ligature)
                    let mut x_offset = 0.0;
                    result.push(CharacterInfo {
                        code: components[0].0 as u32,
                        glyph_id: char_info.glyph_id,
                        width: components[0].1,
                        x_position: original_x,
                        tj_offset: char_info.tj_offset,
                        font_size,
                        is_ligature: false,
                        original_ligature: Some(ligature_char),
                        protected_from_split: char_info.protected_from_split,
                    });
                    x_offset += components[0].1;

                    // Add remaining components (no Vec::insert needed - just push!)
                    for (comp_char, comp_width) in components.iter().skip(1) {
                        result.push(CharacterInfo {
                            code: *comp_char as u32,
                            glyph_id: None,
                            width: *comp_width,
                            x_position: original_x + x_offset,
                            tj_offset: None,
                            font_size,
                            is_ligature: false,
                            original_ligature: Some(ligature_char),
                            protected_from_split: false,
                        });
                        x_offset += comp_width;
                    }
                } else {
                    // If expansion failed, keep original ligature
                    result.push(char_info.clone());
                }
            } else {
                // Keep ligature intact
                result.push(char_info.clone());
            }

            i += 1;
        }

        // OPTIMIZATION: Replace entire array once instead of multiple insertions
        self.tj_character_array = result;
        Ok(())
    }

    /// Advance text position for a string (used in TJ array processing).
    /// Advance the text matrix position by the width of a text string.
    /// Returns the computed width so callers can accumulate it.
    fn advance_position_for_string(&mut self, text: &[u8]) -> Result<f32> {
        let state = self.state_stack.current();
        let font_size = state.font_size;
        let horizontal_scaling = state.horizontal_scaling;
        let char_space = state.char_space;
        let word_space = state.word_space;
        let wmode = state.text_wmode;

        let font = self.cached_current_font.as_deref();

        // Hoist loop-invariant computations (font cannot change mid-operator).
        // font_matrix_a converts glyph-space widths to text-space units.
        // Standard fonts (Type1/TrueType): font_matrix_a = 0.001.
        // Type3 with identity FontMatrix: font_matrix_a = 1.0 (no /1000 division).
        // Assumes FontMatrix[1] = 0 (no glyph-axis rotation), which holds for all
        // standard fonts and virtually all Type3 fonts encountered in practice.
        let font_matrix_a = font.map(|f| f.font_matrix_a).unwrap_or(0.001);
        let fs_factor = font_size * font_matrix_a;
        let hs_factor = horizontal_scaling / 100.0;
        let cs_hs = char_space * hs_factor;
        let ws_hs = word_space * hs_factor;

        let total_width = if let Some(font) = font {
            if font.subtype != "Type0" {
                // Fast path: use precomputed 256-entry width table (simple fonts)
                let width_table = font.get_byte_to_width_table();
                let mut w_sum = 0.0f32;
                for &byte in text {
                    let mut w = width_table[byte as usize] * fs_factor * hs_factor;
                    w += cs_hs;
                    if byte == 0x20 {
                        w += ws_hs;
                    }
                    w_sum += w;
                }
                w_sum
            } else if wmode == 0 {
                // Type0/CID font, horizontal: use TextCharIter so that the byte-width
                // (1 or 2) is determined by the font's encoding / ToUnicode CMap
                // codespace, not hardcoded to 2. Per ISO 32000-1:2008 §9.7.6.2.
                let mut w_sum = 0.0f32;
                for (cid, nbytes) in TextCharIter::new(text, Some(font)) {
                    let mut w = font.glyph_width(cid) * fs_factor * hs_factor;
                    w += cs_hs;
                    // Per ISO 32000-1:2008 §9.3.3: Tw applies ONLY to the
                    // single-byte character code 32, never to the byte value 32
                    // inside a multi-byte code. `TextCharIter` yields the raw
                    // code plus its byte width, so gate on a single-byte 32 — a
                    // 2-byte CID #32 (0x0020) in an Identity-H/CJK font must not
                    // take Tw (it would over-advance and mis-position the run).
                    if nbytes == 1 && cid == 32 {
                        w += ws_hs;
                    }
                    w_sum += w;
                }
                w_sum
            } else {
                // Type0/CID font, vertical (WMode 1): per-glyph displacement
                // is `w1y` (from /W2 or /DW2 default), in 1000ths-of-em.
                //
                // Per ISO 32000-1:2008 §9.4.4 the vertical formula is
                //     ty = (w1y * Tfs) + Tc + Tw
                // with NO Th factor. §9.3.4 defines Tz as the horizontal
                // glyph-stretching axis — it does not scale w1y, Tc, or
                // Tw in vertical mode.
                let mut w_sum = 0.0f32;
                for (cid, nbytes) in TextCharIter::new(text, Some(font)) {
                    let w1y = font.vertical_metrics_for_code(cid).w1y;
                    let mut w = w1y * fs_factor;
                    w += char_space;
                    if nbytes == 1 && cid == 32 {
                        w += word_space;
                    }
                    w_sum += w;
                }
                w_sum
            }
        } else {
            // No font: use default width
            let default_w = 500.0 * fs_factor * hs_factor + cs_hs;
            let space_w = default_w + ws_hs;
            let mut w_sum = 0.0f32;
            for &byte in text {
                w_sum += if byte == 0x20 { space_w } else { default_w };
            }
            w_sum
        };

        // Update text matrix position per ISO 32000-1:2008 §9.4.4. The
        // axis-swap (horizontal vs vertical) is encapsulated in
        // GraphicsState::advance_text_matrix so this site does not branch.
        self.state_stack
            .current_mut()
            .advance_text_matrix(total_width);

        Ok(total_width)
    }

    /// Combined Unicode decode + width calculation in a single pass.
    /// Merges TjBuffer::append and advance_position_for_string for simple fonts,
    /// eliminating one full per-byte iteration per Tj operator.
    fn append_and_advance(&mut self, text: &[u8]) -> Result<()> {
        let before = self
            .tj_span_buffer
            .as_ref()
            .map(|b| (b.unicode.len(), b.char_widths.len()));
        self.append_and_advance_widths(text)?;
        if let (Some(buffer), Some(before)) = (self.tj_span_buffer.as_mut(), before) {
            Self::note_spacing_extras(
                self.state_stack.current(),
                self.cached_current_font.as_deref(),
                buffer,
                before,
            );
        }
        Ok(())
    }

    /// Record, for each character a show string just added to `buffer` (past
    /// `before`, its text length in bytes and its width count), the spacing
    /// part of its advance: `Tc`, plus `Tw` on a single-byte space (§9.3.3,
    /// §9.4.4), scaled as the advance is. A ligature expanded into several
    /// characters shares one advance, so no character takes more spacing than
    /// its own share of it.
    fn note_spacing_extras(
        state: &crate::content::graphics_state::GraphicsState,
        font: Option<&FontInfo>,
        buffer: &mut TjBuffer,
        before: (usize, usize),
    ) {
        let (bytes_before, widths_before) = before;
        let hs = if state.text_wmode == 0 {
            state.horizontal_scaling / 100.0
        } else {
            1.0
        };
        let cs = state.char_space * hs;
        let ws = state.word_space * hs;
        let single_byte = font.is_none_or(|f| f.subtype != "Type0");
        // Extras already recorded for widths a caller pushed with them stay.
        let from = buffer.char_extras.len().max(widths_before);
        buffer
            .char_extras
            .resize(from.min(buffer.char_widths.len()), 0.0);
        let added = buffer.char_widths.len().saturating_sub(from);
        if added == 0 {
            return;
        }
        if cs == 0.0 && (ws == 0.0 || !single_byte) {
            buffer.char_extras.resize(buffer.char_widths.len(), 0.0);
            return;
        }
        let clamp = |extra: f32, width: f32| {
            if extra > 0.0 && width >= 0.0 {
                extra.min(width)
            } else {
                extra
            }
        };
        buffer.char_extras.reserve(added);
        if ws == 0.0 || !single_byte {
            // No word spacing to place: every character takes the same.
            for j in from..buffer.char_widths.len() {
                let extra = clamp(cs, buffer.char_widths[j]);
                buffer.char_extras.push(extra);
            }
            return;
        }
        let tail = buffer.unicode.get(bytes_before..).unwrap_or("");
        let aligned = tail.chars().count() == buffer.char_widths.len() - widths_before;
        let mut chars = tail.chars().skip(from - widths_before);
        for j in from..buffer.char_widths.len() {
            let is_space = aligned && chars.next() == Some(' ');
            let extra = clamp(cs + if is_space { ws } else { 0.0 }, buffer.char_widths[j]);
            buffer.char_extras.push(extra);
        }
    }

    fn append_and_advance_widths(&mut self, text: &[u8]) -> Result<()> {
        let state = self.state_stack.current();
        let font_size = state.font_size;
        let horizontal_scaling = state.horizontal_scaling;
        let char_space = state.char_space;
        let word_space = state.word_space;
        let wmode = state.text_wmode;

        // Disjoint field borrows: cached_current_font (immutable) + tj_span_buffer (mutable)
        let font = self.cached_current_font.as_deref();
        // font_matrix_a converts glyph-space widths to text-space units.
        // Standard fonts (Type1/TrueType): font_matrix_a = 0.001.
        // Type3 with identity FontMatrix: font_matrix_a = 1.0 (no /1000 division).
        // Assumes FontMatrix[1] = 0 (no glyph-axis rotation), which holds for all
        // standard fonts and virtually all Type3 fonts encountered in practice.
        let font_matrix_a = font.map(|f| f.font_matrix_a).unwrap_or(0.001);
        let fs_factor = font_size * font_matrix_a;
        let hs_factor = horizontal_scaling / 100.0;
        let cs_hs = char_space * hs_factor;
        let ws_hs = word_space * hs_factor;
        // Safety: tj_span_buffer is always initialized via begin_text_object()
        let buffer = self
            .tj_span_buffer
            .as_mut()
            .expect("tj_span_buffer initialized in begin_text_object");

        let total_width = if let Some(font) = font {
            if font.subtype != "Type0" {
                // A simple font whose /BaseFont declares a GB codepage has
                // multi-byte content bytes, whatever its /Encoding claims. The
                // width must be accumulated the same way the text is decoded,
                // so the pair is handled together here.
                //
                // **This runs before the UTF-8 recovery below, and the order is
                // the fix.** GBK lead bytes 0xD1-0xD5 with trail bytes
                // 0xA0-0xBF are also well-formed UTF-8 two-byte sequences, so
                // the two encodings overlap and whichever branch runs first
                // wins. It used to be the UTF-8 one here, while the paint path
                // (`TjBuffer::append`) had the GB branch first — the same bytes
                // decoded differently depending on which path saw them, and
                // characters on a Chinese page came out Armenian or Cyrillic: 战 as ս, 一 as һ, 原 as ԭ, 要 as Ҫ.
                //
                // The GB test is evidence about the *font* — an explicit
                // GB2312 / GBK / GB-EUC tag in its name, or a name whose own
                // bytes are GBK. That two particular bytes happen to be
                // well-formed UTF-8 is a property of those bytes and evidence
                // about nothing. Explicit evidence outranks a guess about the
                // string, which is the rule the /Differences guard below
                // states in the same words.
                if crate::fonts::unicode_decode::font_declares_gb_codepage(font) {
                    let (decoded, _, had_errors) = encoding_rs::GBK.decode(text);
                    if !had_errors && !decoded.contains('\u{FFFD}') {
                        let width_table = font.get_byte_to_width_table();
                        let widths = gbk_char_widths(
                            text,
                            |b| width_table[b as usize] * fs_factor * hs_factor + cs_hs,
                            ws_hs,
                        );
                        let w_sum: f32 = widths.iter().sum();
                        // One width per character, in step with the text, as
                        // every other decode path keeps them: out of step, the
                        // span split kept only each show string's last piece.
                        let chars: Vec<char> = decoded.chars().collect();
                        if widths.len() == chars.len() {
                            buffer.char_widths.extend_from_slice(&widths);
                        } else {
                            let per_char = w_sum / chars.len().max(1) as f32;
                            buffer.widths_spread = true;
                            buffer.char_widths.extend(chars.iter().map(|_| per_char));
                        }
                        buffer.unicode.extend(chars);
                        buffer.accumulated_width += w_sum;
                        self.state_stack.current_mut().advance_text_matrix(w_sum);
                        return Ok(());
                    }
                }

                // UTF-8-in-simple-font detection (same heuristic as
                // `append_advance_buffer`). Some producers emit raw UTF-8
                // bytes inside PDF string literals when the font declares
                // only a Latin encoding and no ToUnicode CMap. Byte-by-byte
                // Latin decoding produces mojibake. When the slice is valid
                // UTF-8 with at least one non-Latin-1 codepoint, decode as
                // UTF-8 so non-Latin scripts (Cyrillic, Greek, CJK, …) come
                // through as their intended codepoints.
                // Same guard as the paint path: an explicit /Differences
                // outranks a UTF-8 guess (§9.6.6.1).
                if font.to_unicode.is_none()
                    && text.len() >= 2
                    && text.iter().any(|&b| b >= 0x80)
                    && !font.encoding_explains_every_byte(text)
                {
                    let has_high = text.iter().any(|&b| b >= 0x80);
                    if has_high {
                        if let Ok(decoded) = std::str::from_utf8(text) {
                            if decoded.chars().any(|c| c as u32 > 0xFF) {
                                let width_table = font.get_byte_to_width_table();
                                let mut w_sum = 0.0f32;
                                for &byte in text {
                                    let mut w = width_table[byte as usize] * fs_factor * hs_factor;
                                    w += cs_hs;
                                    if byte == 0x20 {
                                        w += ws_hs;
                                    }
                                    w_sum += w;
                                }
                                let char_count = decoded.chars().count();
                                if char_count > 0 {
                                    let per_char = w_sum / char_count as f32;
                                    buffer.widths_spread = true;
                                    for ch in decoded.chars() {
                                        buffer.unicode.push(ch);
                                        buffer.char_widths.push(per_char);
                                    }
                                }
                                // Fall through to the matrix update at the
                                // bottom of the function via `w_sum`. Vertical
                                // mode flips the axis inside the helper.
                                self.state_stack.current_mut().advance_text_matrix(w_sum);
                                return Ok(());
                            }
                        }
                    }
                }

                // Fast path: single pass over bytes for both Unicode and width
                let width_table = font.get_byte_to_width_table();
                let mut w_sum = 0.0f32;
                for &byte in text {
                    // Unicode decode — count chars added for per-char width tracking
                    let len_before = buffer.unicode.len();
                    // Decoded on first show (see `FontInfo::byte_char`).
                    let c = font.byte_char(byte);
                    if c != '\0' {
                        buffer.unicode.push(c);
                    } else {
                        // Rare: multi-char mapping or unmapped byte
                        if let Some(s) = font.char_to_unicode_str(byte as u32) {
                            if s != "\u{FFFD}" || preserve_unmapped_glyphs() {
                                for ch in s.chars() {
                                    if ch >= '\x20' || ch == '\t' || ch == '\n' || ch == '\r' {
                                        buffer.unicode.push(ch);
                                    }
                                }
                            }
                        } else {
                            let fb = font.text_of_unmapped_code(byte as u32);
                            if fb != "\u{FFFD}" || preserve_unmapped_glyphs() {
                                for ch in fb.chars() {
                                    if ch >= '\x20' || ch == '\t' || ch == '\n' || ch == '\r' {
                                        buffer.unicode.push(ch);
                                    }
                                }
                            }
                        }
                    }
                    // Width calculation
                    let mut w = width_table[byte as usize] * fs_factor * hs_factor;
                    w += cs_hs;
                    if byte == 0x20 {
                        w += ws_hs;
                    }
                    w_sum += w;
                    // Track per-character advance widths
                    // Count the characters this code produced, not the bytes.
                    // `unicode` is a `String`, so its `len()` is a byte count:
                    // one em dash is three bytes and used to push three widths
                    // for one character, leaving `char_widths` two entries
                    // ahead of the text for the rest of the run. Every glyph
                    // after it then carried a neighbour's advance — on one
                    // regulatory caption the closing `C` of `66.01–11(5)—C`
                    // was given 2.664 pt, a bracket's width, where its own is
                    // 5.776 pt, so the span ended 3.648 pt short of its ink and
                    // a gap appeared where the page has none.
                    //
                    // ISO 32000-1:2008 §9.4.4 gives each glyph one displacement
                    // along the writing axis, so this array carries one entry
                    // per character and must be indexed the same way the text
                    // is.
                    let chars_added = buffer.unicode[len_before..].chars().count();
                    if chars_added == 1 {
                        buffer.char_widths.push(w);
                    } else if chars_added > 1 {
                        let per_char = w / chars_added as f32;
                        for _ in 0..chars_added {
                            buffer.char_widths.push(per_char);
                        }
                    }
                }
                w_sum
            } else if wmode == 0 {
                // Type0/CID font, horizontal: unified iterator handles 1- or
                // 2-byte codes per ToUnicode codespace.
                let text_before = buffer.unicode.len();
                let widths_before = buffer.char_widths.len();
                buffer.append(text)?;
                let mut w_sum = 0.0f32;
                for (char_code, nbytes) in TextCharIter::new(text, Some(font)) {
                    let mut w = font.glyph_width(char_code) * fs_factor * hs_factor;
                    w += cs_hs;
                    // Per ISO 32000-1:2008 §9.3.3: Tw applies only to the
                    // single-byte character code 32 — a 2-byte CID 32 inside
                    // an Identity-H/CJK font must not take Tw.
                    if nbytes == 1 && char_code == 32 {
                        w += ws_hs;
                    }
                    w_sum += w;
                    buffer.char_widths.push(w);
                }
                let chars_added = buffer.unicode[text_before..].chars().count();
                if chars_added != buffer.char_widths.len() - widths_before {
                    buffer.widths_per_character(text, font, text_before, widths_before, w_sum);
                }
                w_sum
            } else {
                // Type0/CID font, vertical (WMode 1): per-glyph displacement
                // is `w1y` (from /W2 or /DW2), in 1000ths-of-em.
                //
                // Per ISO 32000-1:2008 §9.4.4: `ty = (w1y * Tfs) + Tc + Tw`,
                // with no Th (Tz only stretches glyphs along the horizontal
                // axis per §9.3.4).
                buffer.append(text)?;
                let mut w_sum = 0.0f32;
                for (char_code, nbytes) in TextCharIter::new(text, Some(font)) {
                    let w1y = font.vertical_metrics_for_code(char_code).w1y;
                    let mut w = w1y * fs_factor;
                    w += char_space;
                    // Per ISO 32000-1:2008 §9.3.3: Tw applies only to the
                    // single-byte character code 32.
                    if nbytes == 1 && char_code == 32 {
                        w += word_space;
                    }
                    w_sum += w;
                    buffer.char_widths.push(w);
                }
                w_sum
            }
        } else {
            // No font: decode as ASCII + use default widths
            buffer.append(text)?;
            let default_w = 500.0 * fs_factor * hs_factor + cs_hs;
            let space_w = default_w + ws_hs;
            let mut w_sum = 0.0f32;
            for &byte in text {
                let w = if byte == 0x20 { space_w } else { default_w };
                w_sum += w;
                buffer.char_widths.push(w);
            }
            w_sum
        };

        buffer.accumulated_width += total_width;

        // Update text matrix position per ISO 32000-1:2008 §9.4.4. The
        // axis-swap (H vs V) is encapsulated in advance_text_matrix.
        self.state_stack
            .current_mut()
            .advance_text_matrix(total_width);

        Ok(())
    }

    /// Combined Unicode decode + width + position advance for a local buffer.
    /// Same as append_and_advance but works on an explicit buffer parameter
    /// instead of self.tj_span_buffer. Used by TJ array processing.
    fn append_advance_buffer(&mut self, buffer: &mut TjBuffer, text: &[u8]) -> Result<()> {
        let before = (buffer.unicode.len(), buffer.char_widths.len());
        self.append_advance_buffer_widths(buffer, text)?;
        note_hanging_ink(self.cached_current_font.as_deref(), buffer, text);
        Self::note_spacing_extras(
            self.state_stack.current(),
            self.cached_current_font.as_deref(),
            buffer,
            before,
        );
        Ok(())
    }

    fn append_advance_buffer_widths(&mut self, buffer: &mut TjBuffer, text: &[u8]) -> Result<()> {
        let state = self.state_stack.current();
        let font_size = state.font_size;
        let horizontal_scaling = state.horizontal_scaling;
        let char_space = state.char_space;
        let word_space = state.word_space;
        let wmode = state.text_wmode;

        let font = self.cached_current_font.as_deref();
        // font_matrix_a converts glyph-space widths to text-space units.
        // Standard fonts (Type1/TrueType): font_matrix_a = 0.001.
        // Type3 with identity FontMatrix: font_matrix_a = 1.0 (no /1000 division).
        // Assumes FontMatrix[1] = 0 (no glyph-axis rotation), which holds for all
        // standard fonts and virtually all Type3 fonts encountered in practice.
        let font_matrix_a = font.map(|f| f.font_matrix_a).unwrap_or(0.001);
        let fs_factor = font_size * font_matrix_a;
        let hs_factor = horizontal_scaling / 100.0;
        let cs_hs = char_space * hs_factor;
        let ws_hs = word_space * hs_factor;

        let total_width = if let Some(font) = font {
            if font.subtype != "Type0" {
                // UTF-8-in-simple-font detection.
                //
                // Some producers (Russian CAD exporters, MS Office via
                // non-English locales) emit UTF-8 byte sequences inside PDF
                // string literals for a font that only declares a Latin
                // encoding (WinAnsi, StandardEncoding, MacRoman) and no
                // ToUnicode CMap. Byte-by-byte decoding through the Latin
                // encoding produces mojibake like `ÐÐ¸ÑÑ` for "Лист".
                //
                // Heuristic: when the font has no ToUnicode and the entire
                // text slice is a valid UTF-8 sequence whose decoded
                // codepoints contain at least one non-Latin-1 character
                // (U+0100 and above), treat the slice as UTF-8 directly.
                // The non-Latin-1 gate prevents mis-interpreting genuine
                // Latin-1 Supplement content (`Résumé`, etc.) — those
                // decode entirely into U+0000..U+00FF and are left alone.
                // Same guard again: the width must be measured the same way
                // the text is decoded, or the advance and the glyphs disagree.
                let utf8_width: Option<f32> = if font.to_unicode.is_none()
                    && text.len() >= 2
                    && text.iter().any(|&b| b >= 0x80)
                    && !font.encoding_explains_every_byte(text)
                {
                    let has_high = text.iter().any(|&b| b >= 0x80);
                    if has_high {
                        if let Ok(decoded) = std::str::from_utf8(text) {
                            let has_non_latin1 = decoded.chars().any(|c| c as u32 > 0xFF);
                            if has_non_latin1 {
                                let width_table = font.get_byte_to_width_table();
                                let mut w_sum = 0.0f32;
                                for &byte in text {
                                    let mut w = width_table[byte as usize] * fs_factor * hs_factor;
                                    w += cs_hs;
                                    if byte == 0x20 {
                                        w += ws_hs;
                                    }
                                    w_sum += w;
                                }
                                let char_count = decoded.chars().count();
                                if char_count > 0 {
                                    let per_char = w_sum / char_count as f32;
                                    buffer.widths_spread = true;
                                    for ch in decoded.chars() {
                                        buffer.unicode.push(ch);
                                        buffer.char_widths.push(per_char);
                                    }
                                }
                                log::debug!(
                                    "UTF-8 mojibake repair: decoded {} Latin-1 bytes as {} chars via UTF-8 in font '{}'",
                                    text.len(),
                                    char_count,
                                    font.base_font
                                );
                                Some(w_sum)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(w) = utf8_width {
                    buffer.accumulated_width += w;
                    self.state_stack.current_mut().advance_text_matrix(w);
                    return Ok(());
                }

                // A simple font whose /BaseFont declares a GB codepage has
                // multi-byte content bytes; see the note at the first such
                // branch. The width must be accumulated the same way the text
                // is decoded, so the pair is handled together here.
                if crate::fonts::unicode_decode::font_declares_gb_codepage(font) {
                    let (decoded, _, had_errors) = encoding_rs::GBK.decode(text);
                    if !had_errors && !decoded.contains('\u{FFFD}') {
                        let width_table = font.get_byte_to_width_table();
                        let widths = gbk_char_widths(
                            text,
                            |b| width_table[b as usize] * fs_factor * hs_factor + cs_hs,
                            ws_hs,
                        );
                        let w_sum: f32 = widths.iter().sum();
                        // One width per character, in step with the text, as
                        // every other decode path keeps them: out of step, the
                        // span split kept only each show string's last piece.
                        let chars: Vec<char> = decoded.chars().collect();
                        if widths.len() == chars.len() {
                            buffer.char_widths.extend_from_slice(&widths);
                        } else {
                            let per_char = w_sum / chars.len().max(1) as f32;
                            buffer.widths_spread = true;
                            buffer.char_widths.extend(chars.iter().map(|_| per_char));
                        }
                        buffer.unicode.extend(chars);
                        buffer.accumulated_width += w_sum;
                        self.state_stack.current_mut().advance_text_matrix(w_sum);
                        return Ok(());
                    }
                }

                let width_table = font.get_byte_to_width_table();
                let mut w_sum = 0.0f32;
                for &byte in text {
                    let len_before = buffer.unicode.len();
                    // Decoded on first show (see `FontInfo::byte_char`).
                    let c = font.byte_char(byte);
                    if c != '\0' {
                        buffer.unicode.push(c);
                    } else if let Some(s) = font.char_to_unicode_str(byte as u32) {
                        if s != "\u{FFFD}" || preserve_unmapped_glyphs() {
                            for ch in s.chars() {
                                if ch >= '\x20' || ch == '\t' || ch == '\n' || ch == '\r' {
                                    buffer.unicode.push(ch);
                                }
                            }
                        }
                    } else {
                        let fb = font.text_of_unmapped_code(byte as u32);
                        if fb != "\u{FFFD}" || preserve_unmapped_glyphs() {
                            for ch in fb.chars() {
                                if ch >= '\x20' || ch == '\t' || ch == '\n' || ch == '\r' {
                                    buffer.unicode.push(ch);
                                }
                            }
                        }
                    }
                    let mut w = width_table[byte as usize] * fs_factor * hs_factor;
                    w += cs_hs;
                    if byte == 0x20 {
                        w += ws_hs;
                    }
                    w_sum += w;
                    // Count the characters this code produced, not the bytes.
                    // `unicode` is a `String`, so its `len()` is a byte count:
                    // one em dash is three bytes and used to push three widths
                    // for one character, leaving `char_widths` two entries
                    // ahead of the text for the rest of the run. Every glyph
                    // after it then carried a neighbour's advance — on one
                    // regulatory caption the closing `C` of `66.01–11(5)—C`
                    // was given 2.664 pt, a bracket's width, where its own is
                    // 5.776 pt, so the span ended 3.648 pt short of its ink and
                    // a gap appeared where the page has none.
                    //
                    // ISO 32000-1:2008 §9.4.4 gives each glyph one displacement
                    // along the writing axis, so this array carries one entry
                    // per character and must be indexed the same way the text
                    // is.
                    let chars_added = buffer.unicode[len_before..].chars().count();
                    if chars_added == 1 {
                        buffer.char_widths.push(w);
                    } else if chars_added > 1 {
                        let per_char = w / chars_added as f32;
                        for _ in 0..chars_added {
                            buffer.char_widths.push(per_char);
                        }
                    }
                }
                w_sum
            } else if wmode == 0 {
                buffer.append(text)?;
                // Width calculation: use TextCharIter so byte-width respects the
                // CMap codespace (1 or 2 bytes per character). Fixes CJK fonts
                // whose encoding name doesn't match the well-known Identity-H/EUC/…
                // keyword patterns but whose ToUnicode CMap declares a 2-byte
                // codespace range (§9.7.5).
                let mut w_sum = 0.0f32;
                for (cid, nbytes) in TextCharIter::new(text, Some(font)) {
                    let mut w = font.glyph_width(cid) * fs_factor * hs_factor;
                    w += cs_hs;
                    if nbytes == 1 && cid == 32 {
                        w += ws_hs;
                    }
                    w_sum += w;
                    buffer.char_widths.push(w);
                }
                w_sum
            } else {
                // Type0/CID font, vertical mode: per-glyph displacement is
                // /W2 `w1y` (or /DW2 default), in 1000ths-of-em. The
                // vertical formula `ty = (w1y * Tfs) + Tc + Tw` (§9.4.4)
                // does NOT apply Th — Tz only scales glyphs horizontally
                // (§9.3.4).
                buffer.append(text)?;
                let mut w_sum = 0.0f32;
                for (cid, nbytes) in TextCharIter::new(text, Some(font)) {
                    let w1y = font.vertical_metrics_for_code(cid).w1y;
                    let mut w = w1y * fs_factor;
                    w += char_space;
                    if nbytes == 1 && cid == 32 {
                        w += word_space;
                    }
                    w_sum += w;
                    buffer.char_widths.push(w);
                }
                w_sum
            }
        } else {
            buffer.append(text)?;
            let default_w = 500.0 * fs_factor * hs_factor + cs_hs;
            let space_w = default_w + ws_hs;
            let mut w_sum = 0.0f32;
            for &byte in text {
                let w = if byte == 0x20 { space_w } else { default_w };
                w_sum += w;
                buffer.char_widths.push(w);
            }
            w_sum
        };

        buffer.accumulated_width += total_width;

        self.state_stack
            .current_mut()
            .advance_text_matrix(total_width);

        Ok(())
    }

    /// Whether the pen, on an upright line, stands back behind the end of the
    /// run drawn last on that line: the line's origin set again after pieces
    /// of a word were drawn from it, so a move from here places text and is
    /// no gap after what was drawn (§9.4.3). False when nothing is drawn yet,
    /// on another line, under a turned matrix, or at or past the run's end.
    fn pen_stands_behind_drawn_text(&self) -> bool {
        let Some(last) = self.spans.last() else {
            return false;
        };
        let state = self.state_stack.current();
        let combined = state.text_matrix.multiply(&state.ctm);
        let upright = combined.b.abs() <= 1e-6 * combined.a.abs()
            && combined.c.abs() <= 1e-6 * combined.d.abs()
            && combined.a > 0.0
            && combined.d > 0.0;
        if !upright || last.rotation_degrees != 0.0 || last.mirrored || last.wmode != 0 {
            return false;
        }
        let text_pos = state.text_matrix.transform_point(0.0, state.text_rise);
        let pen = state.ctm.transform_point(text_pos.x, text_pos.y);
        let size = last.font_size.max(1.0);
        let on_its_line = (pen.y - last.bbox.y).abs() <= 0.5 * size;
        on_its_line && pen.x < last.bbox.x + last.bbox.width - 0.25 * size
    }

    /// Insert a space character as a separate span.
    fn insert_space_as_span(&mut self) -> Result<()> {
        let mcid_scope = self.current_mcid_scope();
        let state = self.state_stack.current();
        let font_size = state.font_size;
        let text_matrix = state.text_matrix;
        let ctm = state.ctm;
        let combined = text_matrix.multiply(&ctm);
        let effective_font_size = font_size * combined.across_axis_scale();
        // A Type 3 font's own em, where its matrix sets one.
        let effective_font_size = self
            .cached_current_font
            .as_deref()
            .map_or(effective_font_size, |f| f.drawn_size(font_size, effective_font_size));
        let word_space = state.word_space;
        let horizontal_scaling = state.horizontal_scaling;
        let wmode = state.text_wmode;

        // Calculate space displacement along the active writing axis. In
        // horizontal mode this is the glyph width (250/1000 em ≈ quarter
        // em) plus Tw, scaled by Th. In vertical mode Tz does not apply
        // (§9.3.4) and we use the same magnitude as a writing-axis step
        // — the synthetic gap a TJ offset stands in for.
        //
        // NOTE: the displacement is expressed against the raw `Tf` size,
        // not the `Tm`-scaled effective size, so for print-era producers
        // that set `/F 1 Tf` with the size in `Tm` this span is narrower
        // in device space than a quarter em. That geometry is load-bearing
        // for the downstream column/line heuristics, which were tuned
        // against it — widening it reorders text on real documents — so
        // the lockstep fix below keeps a `char_widths` entry
        // consistent with this bbox rather than rescaling both.
        let text_rise = self.state_stack.current().text_rise;
        let space_advance = if wmode == 0 {
            (250.0 * font_size / 1000.0 + word_space) * horizontal_scaling / 100.0
        } else {
            250.0 * font_size / 1000.0 + word_space
        };

        // Apply CTM to get position in user space
        // Per PDF Spec ISO 32000-1:2008 Section 9.4.4; §9.3.7 puts the text
        // rise on the text-space y (see `flush`).
        let text_pos = text_matrix.transform_point(0.0, text_rise);
        let user_pos = ctm.transform_point(text_pos.x, text_pos.y);

        log::trace!(
            "Inserting space span from TJ offset (offset_semantic=true) at position ({:.2}, {:.2})",
            user_pos.x,
            user_pos.y
        );

        let font_name_space = state
            .font_name
            .clone()
            .unwrap_or_else(|| "Unknown".to_string());
        // The space belongs to the run it sits in and carries its style:
        // the font's slant, as it always did, and its weight, which it did
        // not. A bold heading set one run per word — `TJ` with a kern for
        // each word space, as a typesetter driving a Type 0 font writes it —
        // came through as bold words and roman spaces; nothing downstream
        // would merge them (the pipeline's merge asks the weights to agree),
        // the HTML emitter found nothing to grade in a space, and every word
        // of the heading became a heading element of its own.
        let space_font = state
            .font_name
            .as_ref()
            .and_then(|name| self.fonts.get(name));
        let is_italic_space = space_font.is_some_and(|font| font.is_italic())
            || leans_as_italic(&state.text_matrix.multiply(&state.ctm));
        let font_weight_space = match space_font {
            Some(font) if font.is_bold() => FontWeight::Bold,
            _ => FontWeight::Normal,
        };
        // Bbox geometry follows the writing axis: a horizontal gap is
        // wide and font-tall; a vertical gap is glyph-em-wide and tall
        // along the writing direction. Downstream layout heuristics
        // (column detection, line breaking) read width vs height to
        // decide orientation, so labeling the synthetic-space geometry
        // correctly keeps them honest.
        let (space_width, space_height) = if wmode == 0 {
            (space_advance, effective_font_size)
        } else {
            (effective_font_size, space_advance.abs())
        };
        let axes = run_axes(&state.text_matrix.multiply(&state.ctm));
        let span = TextSpan {
            provenance: None,
            text: " ".to_string(),
            bbox: if wmode == 0 {
                Rect {
                    x: user_pos.x,
                    y: user_pos.y,
                    width: space_width,
                    height: space_height,
                }
            } else {
                run_box(user_pos.x, user_pos.y, space_advance, effective_font_size, wmode)
            },
            font_name: font_name_space,
            font_size: effective_font_size,
            font_weight: font_weight_space,
            color: Color::new(
                state.fill_color_rgb.0,
                state.fill_color_rgb.1,
                state.fill_color_rgb.2,
            ),
            mcid: self.current_mcid,
            mcid_scope: Some(mcid_scope),
            sequence: self.span_sequence_counter,
            bdc_seq: self.current_bdc_seq(),
            split_boundary_before: false,
            offset_semantic: true,
            char_spacing: state.char_space, // Tc - captured from PDF content stream
            word_spacing: state.word_space, // Tw - captured from PDF content stream
            horizontal_scaling: state.horizontal_scaling, // Tz - captured from PDF content stream
            is_italic: is_italic_space,
            is_monospace: false,
            primary_detected: false,
            artifact_type: self.current_artifact_type(),
            // One synthetic space char ⇒ one width entry, so the span-merge
            // lockstep (`char_widths.len() == text.chars().count()`) holds
            // from birth regardless of merge order. The width is
            // the bbox extent along x, consistent with `to_chars` geometry.
            char_widths: vec![space_width],
            // The space stands at the text position, on a horizontal upright run.
            char_x_offsets: if wmode == 0
                && snap_run_rotation(&state.text_matrix.multiply(&state.ctm)) == 0.0
            {
                vec![user_pos.x]
            } else {
                Vec::new()
            },
            heading_level: None,
            rotation_degrees: snap_run_rotation(&state.text_matrix.multiply(&state.ctm)),
            bidi_settled: false,
            wmode: state.text_wmode,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            past_pen: Vec::new(),
            text_rise: if state.font_size > 0.0 {
                state.text_rise / state.font_size
            } else {
                0.0
            },
            rtl_draw_logical: false,
            visual_order: false,
            mirrored: run_is_mirrored(&state.text_matrix.multiply(&state.ctm)),
            page_rotation_applied: 0,
            render_mode: state.render_mode,
            // Set in the run's font: the space takes that font's caps flags
            // too, or it would part the run's words in two when spans merge.
            replacement_text: false,
            caps: state
                .font_name
                .as_ref()
                .and_then(|n| self.fonts.get(n))
                .and_then(|f| f.flags)
                .map_or(crate::model::FontCaps::None, crate::model::FontCaps::from_flags),
            clipped: false,
            font_key: 0,
        };
        self.span_sequence_counter += 1;

        log::trace!("PUSH space span with offset_semantic={}", span.offset_semantic);

        self.push_span_unless_suppressed(span, axes, self.cached_current_font.clone());

        // Do NOT advance the text matrix here. The caller drives the
        // matrix forward by the *actual* TJ offset via
        // `advance_position_for_offset` immediately after; advancing
        // by `space_width` on top of that would double-count the gap
        // and capture the wrong `user_pos_x` when the next buffer is
        // created, producing spans whose bbox.x sits ~one synthetic
        // space-width to the right of the character actually drawn.

        Ok(())
    }

    /// Advance text position for a TJ offset value.
    ///
    /// Per ISO 32000-1:2008 §9.4.4 a number element in a TJ array shifts
    /// the position along the **active** writing axis:
    ///   horizontal: tx = -offset / 1000 * font_size * Th
    ///   vertical:   ty = -offset / 1000 * font_size     (NO Th)
    /// Th (Tz) is the horizontal glyph-stretching axis (§9.3.4) and does
    /// not apply in vertical mode. The matrix-side axis-swap lives in
    /// `advance_text_matrix`.
    ///
    /// Returns the displacement, in text space.
    fn advance_position_for_offset(&mut self, offset: f32) -> Result<f32> {
        let tx = self.offset_advance(offset);

        self.state_stack.current_mut().advance_text_matrix(tx);

        Ok(tx)
    }

    /// The displacement of a `TJ` number along the writing axis, in text
    /// space (ISO 32000-1:2008 §9.4.4).
    fn offset_advance(&self, offset: f32) -> f32 {
        let state = self.state_stack.current();
        let advance = -offset / 1000.0 * state.font_size;
        if state.text_wmode == 0 {
            advance * state.horizontal_scaling / 100.0
        } else {
            advance
        }
    }

    /// Whether the `TJ` number `offset` carries the pen back out of the run
    /// `buffer` holds: to before the run's start, or to that start, where the
    /// next string is drawn over the run (`redraws_from_start`).
    ///
    /// §9.4.4 makes the number a move of the pen like any other, so what it
    /// moves to is no part of a run whose glyphs follow one another. Text
    /// written right to left is set so, each glyph before the one drawn
    /// last, and stays one run. So does an accent centred over a letter
    /// narrower than it, which starts up to a quarter em before the letter.
    fn offset_leaves_the_run(&self, buffer: &TjBuffer, offset: f32) -> bool {
        // Horizontal writing goes right and vertical writing down, unless the
        // font size turns it round.
        let size = self.state_stack.current().font_size;
        let forward = if buffer.wmode == 0 {
            size.signum()
        } else {
            -size.signum()
        };
        let em = size.abs();
        let extent = buffer.accumulated_width * forward;
        let moved = self.offset_advance(offset) * forward;
        let along = extent + moved;
        // A pen that already stands before the start got there by kerns, or by
        // a `Tc` that sets each glyph before the last: from there only a move
        // of more than an em is one to another place.
        let leaves = if extent > 0.0 {
            moved < 0.0
                && (along < -0.25 * em
                    || (along >= 0.0 && Self::redraws_from_start(along, extent, em)))
        } else {
            moved < -em && along < -0.25 * em
        };
        // Digits and punctuation have no direction of their own.
        leaves
            && !buffer
                .unicode
                .chars()
                .rev()
                .take(NEUTRALS_LOOKED_THROUGH)
                .find(|c| c.is_alphabetic())
                .is_some_and(|c| crate::text::rtl_detector::is_rtl_text(c as u32))
    }

    /// Fold a sub-threshold TJ offset into the active buffer's advance record
    /// so its `char_widths`/`accumulated_width` track the text-matrix position.
    ///
    /// The displacement is computed identically to `advance_position_for_offset`
    /// (text space, before the `user_h_scale` applied at flush) so it lands in
    /// the same units as the per-glyph advances pushed during string append.
    /// The offset conventionally belongs to the *preceding* glyph (it adjusts
    /// spacing after it), so it is added to the last recorded advance; if no
    /// glyph has been recorded yet the matrix move alone already positions the
    /// next buffer, so there is nothing to fold.
    fn fold_offset_into_buffer(&self, buffer: &mut TjBuffer, offset: f32) {
        let Some(last) = buffer.char_widths.last_mut() else {
            return;
        };
        let adv = self.offset_advance(offset);
        *last += adv;
        buffer.accumulated_width += adv;
        let index = buffer.char_widths.len() - 1;
        if let Some(extra) = buffer.char_extras.get_mut(index) {
            *extra += adv;
        }
        buffer.folded_offsets.push((index, adv));
    }

    /// Whether `(e, f)` stands on the line of the run that began at `start`: for
    /// horizontal writing the same baseline and forward of the start; for
    /// vertical writing (WMode 1, §9.7.4.3) the same column and below the start
    /// by at least a quarter em. A glyph shown at the start's height (or barely
    /// under it) is set along a row, not down the column: the pen of a vertical
    /// font advances by a full glyph height (§9.4.4, §9.7.4.3), so such a glyph
    /// is another column of its own, not the next glyph of this one.
    fn on_the_runs_line(wmode: u8, start: &Matrix, e: f32, f: f32, font_size: f32) -> bool {
        if wmode == 0 {
            (f - start.f).abs() <= ((font_size * start.d).abs() * 0.5).max(0.5) && e >= start.e
        } else {
            (e - start.e).abs() <= ((font_size * start.a).abs() * 0.5).max(0.5)
                && start.f - f > (font_size * start.d).abs() * 0.25
        }
    }

    /// Whether a `Tm` that lands `along` the run from its start leaves a gap
    /// the span merge would judge a word space, short of the one the run takes
    /// a space for by itself. It ends the run, so that the merge does judge
    /// it: a `Td` to the same place ends it, and ISO 32000-1:2008 Table 108
    /// gives the two operators one effect.
    ///
    /// Under a space glyph much narrower than a word space the merge's bar is
    /// as narrow as the seams inside words, and the run goes on.
    fn skips_a_word_gap(buffer: &TjBuffer, along: f32, font_size: f32) -> bool {
        let space = buffer.space_advance(font_size);
        if buffer.wmode != 0
            || space < NARROWEST_WORD_SPACE_EM * font_size
            || buffer.unicode.ends_with(char::is_whitespace)
        {
            return false;
        }
        let axis = buffer.start_matrix.a.hypot(buffer.start_matrix.b).max(1e-6);
        let skipped = along / axis - buffer.accumulated_width;
        let from_glyph = buffer
            .trailing_spacing(font_size)
            .gap_from_the_glyph(skipped, font_size);
        let gap = from_glyph.unwrap_or(skipped);
        // The caller measured the gap from the pen, which stands past the
        // spacing after the last glyph.
        let past_the_run = from_glyph.is_some_and(|gap| gap > Self::widest_gap_in_a_run(font_size));
        past_the_run || (gap > space * 0.5 && gap <= widest_seam(space, font_size))
    }

    /// The widest gap a run goes on after, in text space: beyond it two pieces
    /// of text belong to different columns.
    fn widest_gap_in_a_run(font_size: f32) -> f32 {
        (font_size * 3.0).max(30.0)
    }

    /// Whether a new text position `along` the run from its start (text
    /// space) draws the run again rather than continuing it. A word drawn a
    /// second time from its own origin (a bold faked by drawing twice) is
    /// another drawing over the first, which the overprint checks see, not
    /// glyphs glued onto it. Such a redraw lands at the run's start or a
    /// hair from it: within a quarter em once the run has advanced more
    /// than an em, and within a twentieth of an em once it has advanced half
    /// an em, so a short word drawn twice is caught too. A step back nearer
    /// the pen (a kern, an accent set back over the letter before it) still
    /// continues the run, and so does an accent centred over a run's only
    /// letter, which lands further from that letter's origin than a
    /// twentieth of an em unless the letter is under half an em wide.
    fn redraws_from_start(along: f32, accumulated: f32, font_size: f32) -> bool {
        let em = font_size.abs();
        (accumulated > em && along < 0.25 * em) || (accumulated > 0.5 * em && along < 0.05 * em)
    }

    /// Whether `(e, f)` continues `start`'s run along that run's writing axis.
    ///
    /// ISO 32000-1:2008 §9.4.4 places the writing direction along the matrix's
    /// `(a, b)` row, so the displacement resolves into a component along it
    /// (the advance) and one perpendicular (the line offset). For any `b = 0,
    /// a > 0` matrix the along test equals the caller's raw `e` test and the
    /// perpendicular test is implied by the raw `f` band (`hypot(c, d) >=
    /// |d|`, equal only when unskewed), so ANDing it in cannot change upright
    /// output.
    ///
    /// WMode 1 is exempt: vertical text advances along `(c, d)` instead, the
    /// branch [`GraphicsState::advance_text_matrix`] already makes, and reading
    /// its advance as a perpendicular offset splits a column glyph by glyph.
    /// The run's new accumulated width when `(e, f)` continues the run that
    /// started at `start`, or `None` when it ends the run.
    ///
    /// One frame-correct test in place of three raw-matrix ones. `e` and `f`
    /// are the text matrix's translation components, so comparing them
    /// directly assumes the run advances along `+x` and separates along `y` —
    /// true only for an upright matrix. Under a quarter turn the two axes are
    /// exchanged, and per ISO 32000-1:2008 §9.4.4 the glyph displacement lies
    /// along the text matrix's `(a, b)` row whichever way it points. Projecting
    /// the displacement onto that row and its perpendicular asks the same three
    /// questions in the run's own frame:
    ///
    /// * is the new origin on the run's line (perpendicular within tolerance),
    /// * does it lie forward along the run rather than behind it,
    /// * and is it close enough to the run's end to be the next glyph?
    ///
    /// The raw-matrix form got the right answer for upright text and, for a
    /// quarter turn, an accidental one: the perpendicular tolerance collapsed
    /// to its 0.5 pt floor, so consecutive glyphs of a rotated run each became
    /// their own span. Ten glyphs that batch into one span upright produced ten
    /// spans rotated.
    ///
    /// Vertical writing mode (§9.7.4.3) has its own axis: the pen advances down
    /// the column, so a run continues along `-y` in the column of its start
    /// (see `on_the_runs_line`), not along the `(a, b)` row.
    fn run_continuation_along(
        start: Matrix,
        wmode: u8,
        e: f32,
        f: f32,
        font_size: f32,
        accumulated: f32,
    ) -> Option<f32> {
        if wmode != 0 {
            // Vertical writing (§9.7.4.3): the pen advances down the column
            // (§9.4.4: the displacement is `ty`), so a glyph continues the run
            // when it stands in the run's column and below its start.
            if !Self::on_the_runs_line(wmode, &start, e, f, font_size) {
                return None;
            }
            // The pen's displacement is in the matrix's translation units;
            // the extent a run accumulates, and the font size, are text space
            // (§9.4.4). The `(c, d)` row's scale maps one onto the other, as
            // `axis` does for a horizontal run: a `2 0 0 2 x y Tm` run's glyphs
            // 12 units apart are 6 text-space units apart.
            let scale = start.c.hypot(start.d).max(1e-6);
            let along = (start.f - f) / scale;
            let limit = font_size * 3.0;
            // A vertical run's extent is negative (the pen moves down, w1 < 0),
            // so the distance it has covered is its magnitude.
            return (along - accumulated.abs() <= limit).then_some(along);
        }
        // Unit vector along the writing direction. A degenerate (zero-scale)
        // matrix has no direction to speak of; fall back to +x so such runs
        // behave exactly as they did before this test existed.
        let axis = (start.a * start.a + start.b * start.b).sqrt();
        let (ux, uy) = if axis > 0.0 {
            (start.a / axis, start.b / axis)
        } else {
            (1.0, 0.0)
        };
        let (dx, dy) = (e - start.e, f - start.f);
        let along = ux * dx + uy * dy;
        let perp = -uy * dx + ux * dy;
        // Perpendicular scale; `hypot(c, d) >= |d|`, so an upright (`b == 0`)
        // run keeps at least the raw `f` band.
        let line_scale = (start.c * start.c + start.d * start.d).sqrt();
        let tolerance = ((font_size * line_scale).abs() * 0.5).max(0.5);
        if perp.abs() > tolerance || along < 0.0 {
            return None;
        }
        // `along` is in the matrix's translation units and the extent the
        // run has accumulated is text space (§9.4.4); `axis` maps one onto
        // the other, so a `1 Tf 12 0 0 12 x y Tm` run is judged as the same
        // 12 pt text set by `12 Tf`.
        if Self::redraws_from_start(along / axis.max(1e-6), accumulated, font_size) {
            return None;
        }
        // The run is contiguous glyphs, so the new origin must not skip a
        // separating gap past the run's own advance. `max(3 x font size,
        // 30 pt)` is the column-gap threshold the line grouping already uses
        // to decide that two pieces of text belong to different columns; a
        // displacement that wide is the same judgement made one level earlier,
        // so the two agree by construction rather than by coincidence.
        let limit = (Self::widest_gap_in_a_run(font_size) * axis.max(1e-6)).abs();
        (along - accumulated <= limit).then_some(along)
    }

    /// Open the run an `/ActualText` replacement is extracted as, at the
    /// current pen: the text of the whole marked-content sequence (§14.9.4),
    /// standing for no glyph per character, held open until the sequence's
    /// own `EMC` so the glyphs it replaces give it its extent.
    fn open_actual_text_run(&mut self, text: &str) {
        let mut buffer = TjBuffer::new(
            self.state_stack.current(),
            self.current_mcid,
            self.cached_current_font.clone(),
        );
        buffer.unicode.push_str(text);
        buffer.replacement = true;
        self.tj_span_buffer = Some(buffer);
        self.actual_text_run_depth = self
            .marked_content_stack
            .iter()
            .position(|ctx| ctx.actual_text.is_some())
            .map(|i| i + 1);
    }

    /// Advance the pen over a string that an `/ActualText` stands for, and note where
    /// its glyphs are if that is asked for. Returns the advance.
    fn advance_over_replaced(&mut self, string: &[u8]) -> Result<f32> {
        self.note_replaced_text_opens();
        let run = self.run_at_pen_if_replaced();
        let advance = self.advance_position_for_string(string)?;
        let text = self
            .replaced_text
            .as_mut()
            .and_then(|texts| texts.last_mut());
        if let (Some(mut run), Some(text), false) = (run, text, string.is_empty()) {
            run.accumulated_width = advance;
            text.add(ReplacedRun::of(&run));
        }
        Ok(advance)
    }

    /// An empty run at the pen, if it is asked where the glyphs of replaced text are.
    fn run_at_pen_if_replaced(&self) -> Option<TjBuffer> {
        self.replaced_text.as_ref()?;
        let state = self.state_stack.current();
        Some(TjBuffer::new(state, None, self.cached_current_font.clone()))
    }

    /// Note that the text that stands for the current sequence is read at the pen, unless
    /// it was read before.
    fn note_replaced_text_opens(&mut self) {
        let is_open = |text: &ReplacedText| text.opened.is_some();
        if self
            .replaced_text
            .as_ref()
            .and_then(|texts| texts.last())
            .is_none_or(is_open)
        {
            return;
        }
        let run = self.run_at_pen_if_replaced();
        if let Some(text) = self
            .replaced_text
            .as_mut()
            .and_then(|texts| texts.last_mut())
        {
            text.opened = run.as_ref().map(ReplacedRun::of);
        }
    }

    /// Widen the open `/ActualText` run by a string's advance `w`, and by
    /// the `TJ` moves held since its last string, which a drawn glyph now
    /// follows (§9.4.3).
    fn widen_actual_text_run(&mut self, w: f32) {
        if let Some(ref mut buffer) = self.tj_span_buffer {
            buffer.accumulated_width += std::mem::take(&mut buffer.pending_move) + w;
        }
    }

    /// Flush accumulated Tj span buffer into a single TextSpan.
    ///
    /// This is similar to flush_tj_buffer but works with the tj_span_buffer field
    /// which accumulates consecutive Tj operators.
    fn flush_tj_span_buffer(&mut self) -> Result<()> {
        self.actual_text_run_depth = None;
        if let Some(parts) = self
            .tj_span_buffer
            .as_mut()
            .and_then(TjBuffer::split_at_wide_gaps)
        {
            self.tj_span_buffer = None;
            for part in parts {
                self.tj_span_buffer = Some(part);
                self.flush_tj_span_buffer()?;
            }
            return Ok(());
        }
        if let Some(mut buffer) = self.tj_span_buffer.take() {
            if !buffer.is_empty() {
                buffer.trim_taken_back_trailing_spacing();
                let (run_box, past_pen) = buffer.boxes();

                // Use pre-computed values from buffer creation (avoids
                // matrix multiply + sqrt + HashMap lookup per flush)
                let effective_font_size = buffer.effective_font_size;
                let font_weight = buffer.font_weight;
                let is_italic_buf = buffer.is_italic;

                // Move owned strings out of buffer (avoids clone)
                let font_name_buf = buffer
                    .font_name
                    .take()
                    .unwrap_or_else(|| "Unknown".to_string());

                // RTL visual-order detection for the Tj-span
                // path, via the shared `apply_rtl_verdict` decision point
                // (also used by `flush_tj_buffer` and `cluster_to_span`) —
                // geometric detector when `char_widths` give us per-char x,
                // falling back to the coarse `accumulated_width > 0`
                // heuristic only when ambiguous.
                let mut text = std::mem::take(&mut buffer.unicode);
                let mut drawn_x = buffer.drawn_origins(&text);
                // Whether the geometric verdict settled the run's direction
                //or a ReversedChars declaration did.
                let mut bidi_settled = buffer.reversed;
                if text.len() > 1 && !buffer.reversed {
                    let has_rtl = text
                        .chars()
                        .any(|c| crate::text::rtl_detector::is_rtl_text(c as u32));
                    if has_rtl {
                        drawn_x.clear();
                        // char_widths contains text-space relative widths;
                        // reconstruct absolute user-space x by accumulating,
                        // scaling by user_h_scale and offsetting by user_pos_x.
                        let chars: Vec<char> = text.chars().collect();
                        let verdict = if chars.len() == buffer.char_widths.len()
                            && !buffer.char_widths.is_empty()
                        {
                            let mut chars_with_x: Vec<(char, f32)> =
                                Vec::with_capacity(chars.len());
                            let mut cursor_text_space = 0.0_f32;
                            for (i, c) in chars.iter().enumerate() {
                                let user_x =
                                    buffer.user_pos_x + cursor_text_space * buffer.user_h_scale;
                                chars_with_x.push((*c, user_x));
                                cursor_text_space += buffer.char_widths[i];
                            }
                            crate::text::bidi::detect_visual_order_run(&chars_with_x)
                        } else if !buffer.char_widths.is_empty()
                            && crate::text::bidi::is_pure_rtl_letter_run(&text)
                        {
                            // Ligature expansion broke the pairing; the glyph
                            // positions alone decide a pure-RTL run.
                            let mut xs: Vec<f32> = Vec::with_capacity(buffer.char_widths.len());
                            let mut cursor_text_space = 0.0_f32;
                            for w in &buffer.char_widths {
                                xs.push(
                                    buffer.user_pos_x + cursor_text_space * buffer.user_h_scale,
                                );
                                cursor_text_space += w;
                            }
                            crate::text::bidi::detect_visual_order_positions(&xs)
                        } else {
                            crate::text::bidi::RunOrder::Ambiguous
                        };
                        bidi_settled = !matches!(verdict, crate::text::bidi::RunOrder::Ambiguous);
                        text = crate::text::bidi::apply_rtl_verdict(
                            &text,
                            verdict,
                            buffer.accumulated_width > 0.0,
                            matches!(buffer.render_mode, 3 | 7),
                        );
                    }
                }

                let hanging_shift =
                    hanging_glyph_shift(buffer.hanging_ink, effective_font_size, buffer.wmode);
                let span = TextSpan {
                    provenance: None,
                    text,
                    bbox: Rect {
                        y: run_box.y + hanging_shift,
                        ..run_box
                    },
                    font_name: font_name_buf,
                    font_size: effective_font_size,
                    font_weight,
                    color: Color::new(
                        buffer.fill_color_rgb.0,
                        buffer.fill_color_rgb.1,
                        buffer.fill_color_rgb.2,
                    ),
                    mcid: buffer.mcid,
                    mcid_scope: Some(self.current_mcid_scope()),
                    sequence: self.span_sequence_counter,
                    bdc_seq: self.current_bdc_seq(),
                    split_boundary_before: false,
                    offset_semantic: false,
                    char_spacing: 0.0, // Tc - per ISO 32000-1:2008 Section 9.3.1
                    word_spacing: 0.0, // Tw - per ISO 32000-1:2008 Section 9.3.1
                    horizontal_scaling: buffer.horizontal_scaling, // Tz - per ISO 32000-1:2008 Section 9.3.1
                    is_italic: is_italic_buf,
                    is_monospace: buffer.is_monospace,
                    primary_detected: false,
                    artifact_type: self.current_artifact_type(),
                    char_widths: {
                        let mut cw = std::mem::take(&mut buffer.char_widths);
                        let h = buffer.user_h_scale;
                        for w in &mut cw {
                            *w *= h;
                        }
                        cw
                    },
                    char_x_offsets: drawn_x,
                    past_pen,
                    heading_level: None,
                    rotation_degrees: buffer.rotation_degrees,
                    bidi_settled,
                    wmode: buffer.wmode,
                    snap_shift: 0.0,
                    drawn_parts: Vec::new(),
                    text_rise: buffer.text_rise,
                    rtl_draw_logical: false,
                    visual_order: false,
                    mirrored: buffer.mirrored,
                    page_rotation_applied: 0,
                    render_mode: buffer.render_mode,
                    replacement_text: buffer.replacement,
                    caps: buffer.caps,
                    clipped: false,
                    font_key: 0,
                };
                self.record_span_spacing(&mut buffer, &span);
                self.span_sequence_counter += 1;

                log::trace!(
                    "FLUSH_TJ_SPAN_BUFFER creating span: text='{}', offset_semantic={} (space-only spans marked as offset_semantic)",
                    if span.text.chars().all(|c| c.is_whitespace()) {
                        "<space-only>"
                    } else {
                        crate::utils::safe_prefix(&span.text, 20)
                    },
                    span.offset_semantic
                );

                self.push_span_unless_suppressed(span, buffer.run_axes, buffer.cached_font.clone());
            }
        }
        Ok(())
    }

    /// Lay an `/ActualText` replacement over the glyph run it stands for, in
    /// character mode.
    ///
    /// ISO 32000-1:2008 §14.9.4: the replacement text "shall be used in
    /// place of" the marked content's glyphs. It is already Unicode; the only
    /// geometry it has is the run it replaces, whose text matrix has just
    /// been advanced from `before` to `after`. The characters are spread
    /// evenly along that advance, so the replacement occupies exactly the
    /// extent of the glyphs and the text after the run is not disturbed.
    ///
    /// The bytes of the replacement are never shown through the font: a
    /// `™` (`E2 84 A2`) read through WinAnsi came out `â„¢`, and seven
    /// replacement letters over one `§` each took a Helvetica advance,
    /// running 40 pt into the words that followed and interleaving with
    /// them — `S eocnt ioronunding`.
    fn push_actual_text_chars(&mut self, actual_text: &str, before: Matrix, after: Matrix) {
        self.resolve_stroke_colour();
        if self.is_content_suppressed() {
            return;
        }
        let chars: Vec<char> = actual_text
            .chars()
            .filter(|c| !c.is_control() || matches!(c, '\t' | '\n' | '\r'))
            .collect();
        if chars.is_empty() {
            return;
        }
        let state = self.state_stack.current();
        let ctm = state.ctm;
        let text_rise = state.text_rise;
        let font_size = state.font_size;
        let fill_color_rgb = state.fill_color_rgb;
        let stroke_color_rgb = state.stroke_color_rgb;
        let render_mode = state.render_mode;
        let font = self.cached_current_font.as_deref();

        let start = {
            let p = before.transform_point(0.0, text_rise);
            ctm.transform_point(p.x, p.y)
        };
        let end = {
            let p = after.transform_point(0.0, text_rise);
            ctm.transform_point(p.x, p.y)
        };
        let n = chars.len() as f32;
        let (dx, dy) = ((end.x - start.x) / n, (end.y - start.y) / n);
        let step = (dx * dx + dy * dy).sqrt();
        // The advance in text space, for the matrix each char carries.
        let text_step = (after.e - before.e).hypot(after.f - before.f) / n;

        let combined = before.multiply(&ctm);
        let effective_font_size = font_size * combined.across_axis_scale();
        // A Type 3 font's own em, where its matrix sets one.
        let effective_font_size =
            font.map_or(effective_font_size, |f| f.drawn_size(font_size, effective_font_size));
        let rotation_degrees = combined.rotation_degrees();
        let (font_weight, is_italic) = match font {
            Some(f) => (
                if f.is_bold() {
                    FontWeight::Bold
                } else {
                    FontWeight::Normal
                },
                f.is_italic(),
            ),
            None => (FontWeight::Normal, false),
        };
        let is_italic = is_italic || leans_as_italic(&combined);
        let (r, g, b) = fill_color_rgb;
        let color = Color::new(r, g, b);

        for (i, c) in chars.into_iter().enumerate() {
            let (ox, oy) = (start.x + dx * i as f32, start.y + dy * i as f32);
            let clipped = !c.is_whitespace()
                && self.is_clipped(&run_extent(
                    &Rect::new(ox, oy, step, effective_font_size),
                    run_axes(&combined),
                ));
            self.chars.push(TextChar {
                clipped,
                synthetic: false,
                sequence: 0,
                char: c,
                bbox: Rect::new(ox, oy, step, effective_font_size),
                font_name: font.map(|f| f.base_font.clone()).unwrap_or_default(),
                font_size: effective_font_size,
                font_weight,
                color,
                stroke_color: Some(Color::from(stroke_color_rgb)),
                render_mode,
                mcid: self.current_mcid,
                is_italic,
                is_monospace: false,
                origin_x: ox,
                origin_y: oy,
                rotation_degrees,
                advance_width: step,
                rendered_advance: step,
                ascent: font.map(|f| f.ascent).unwrap_or(DEFAULT_ASCENT_EM) * effective_font_size,
                font_ascent: font.and_then(|f| f.declared_ascent),
                font_descent: font.and_then(|f| f.declared_descent),
                descent: font.map(|f| f.descent).unwrap_or(DEFAULT_DESCENT_EM)
                    * effective_font_size,
                matrix: Some([
                    combined.a,
                    combined.b,
                    combined.c,
                    combined.d,
                    combined.e + text_step * i as f32 * combined.a.signum(),
                    combined.f,
                ]),
            });
        }
    }

    fn show_text(&mut self, text: &[u8]) -> Result<()> {
        self.resolve_stroke_colour();
        // Get current state values
        let state = self.state_stack.current();
        let font_size = state.font_size;
        let horizontal_scaling = state.horizontal_scaling;
        let char_space = state.char_space;
        let word_space = state.word_space;
        let fill_color_rgb = state.fill_color_rgb;
        let stroke_color_rgb = state.stroke_color_rgb;
        let render_mode = state.render_mode;
        let ctm = state.ctm;
        let wmode = state.text_wmode;

        // Get current font from cached reference
        let font = self.cached_current_font.as_deref();
        let simple_widths = font
            .filter(|f| f.subtype != "Type0")
            .map(|f| f.get_byte_to_width_table());

        for (char_code, nbytes) in TextCharIter::new(text, font) {
            // Get current text matrix (may be updated by previous characters in this string)
            let state = self.state_stack.current();
            let text_matrix = state.text_matrix;
            let text_rise = state.text_rise;

            // Get Unicode string using font mapping
            let unicode_string: std::borrow::Cow<'_, str> = if let Some(font) = font {
                font.char_to_unicode_str(char_code).unwrap_or_else(|| {
                    std::borrow::Cow::Owned(font.text_of_unmapped_code(char_code))
                })
            } else if char_code < 256 && (char_code as u8).is_ascii() {
                std::borrow::Cow::Owned((char_code as u8 as char).to_string())
            } else {
                std::borrow::Cow::Borrowed("?")
            };

            // Calculate character position in user space. §9.3.7 puts the
            // text rise on the text-space y (see `flush`).
            let text_pos = text_matrix.transform_point(0.0, text_rise);
            let pos = ctm.transform_point(text_pos.x, text_pos.y);

            // Calculate effective font size
            let combined_char = text_matrix.multiply(&ctm);
            let effective_font_size = font_size * combined_char.across_axis_scale();
            // A Type 3 font's own em, where its matrix sets one.
            let effective_font_size =
                font.map_or(effective_font_size, |f| f.drawn_size(font_size, effective_font_size));

            // Calculate character dimensions using accurate glyph width. A
            // simple font's one-byte codes read the table its `glyph_width`
            // fills (the same values, looked up once per font).
            let glyph_width_font_units = if let Some(font) = font {
                match simple_widths.filter(|_| char_code < 256) {
                    Some(widths) => widths[char_code as usize],
                    None => font.glyph_width(char_code),
                }
            } else {
                500.0 // Default 0.5em
            };

            // font_matrix_a converts glyph-space widths to text-space units.
            // Standard fonts (Type1/TrueType): font_matrix_a = 0.001.
            // Type3 with identity FontMatrix: font_matrix_a = 1.0 (no /1000 division).
            // Assumes FontMatrix[1] = 0 (no glyph-axis rotation), which holds for all
            // standard fonts and virtually all Type3 fonts encountered in practice.
            let font_matrix_a = font.map(|f| f.font_matrix_a).unwrap_or(0.001);
            let fs_factor = font_size * font_matrix_a;
            let hs_factor = horizontal_scaling / 100.0;
            let glyph_width_user_space = glyph_width_font_units * fs_factor * hs_factor;

            // Advance along the active writing axis per ISO 32000-1 §9.4.4:
            //   horizontal: tx = (w0 * Tfs + Tc + Tw) * Th
            //   vertical:   ty = w1y * Tfs + Tc + Tw    (NO Th — Tz is a
            //               glyph-stretching factor on the X axis only;
            //               see §9.3.4).
            // Word spacing applies only to the SINGLE-BYTE code 32
            // (ISO 32000-1 §9.3.3), never to a multi-byte code whose value
            // happens to be 32.
            let ws_applies = char_code == 32 && nbytes == 1;
            let mut tx = if wmode == 0 {
                glyph_width_user_space
                    + char_space * hs_factor
                    + if ws_applies {
                        word_space * hs_factor
                    } else {
                        0.0
                    }
            } else {
                let w1y = font
                    .map(|f| f.vertical_metrics_for_code(char_code).w1y)
                    .unwrap_or(crate::fonts::VerticalMetrics::SPEC_DEFAULT.w1y);
                w1y * fs_factor + char_space + if ws_applies { word_space } else { 0.0 }
            };

            // For TextChar, we use the device-space width
            let glyph_width_device_space = glyph_width_user_space * combined_char.a.abs();
            // The advance runs along the writing direction, whichever way the
            // matrix turns it on the page: the text-space x axis, or the y
            // axis in vertical writing (§9.4.4).
            let along_axis_scale = if wmode == 0 {
                combined_char.a.hypot(combined_char.b)
            } else {
                combined_char.c.hypot(combined_char.d)
            };
            // `w1` points down the page, so its displacement is negative; the
            // advance is a distance.
            let tx_device_space = if wmode == 0 { tx } else { tx.abs() } * along_axis_scale;
            let height_device_space = effective_font_size;
            // Quiet unused-mut warning when wmode != 0 and tx is read-only after this point.
            let _ = &mut tx;

            // Determine font weight and style
            let (font_weight, is_italic_char) = if let Some(font) = font {
                (
                    if font.is_bold() {
                        FontWeight::Bold
                    } else {
                        FontWeight::Normal
                    },
                    font.is_italic(),
                )
            } else {
                (FontWeight::Normal, false)
            };

            // Get color
            let (r, g, b) = fill_color_rgb;
            let color = Color::new(r, g, b);

            // Compose CTM and text_matrix for full transformation
            let final_matrix = text_matrix.multiply(&ctm);
            let is_italic_char = is_italic_char || leans_as_italic(&final_matrix);
            let rotation_degrees = final_matrix.rotation_degrees();

            // Guard against malformed fonts
            let unicode_string = if unicode_string.chars().count() > 8 {
                std::borrow::Cow::Owned(unicode_string.chars().next().unwrap_or('?').to_string())
            } else {
                unicode_string
            };

            // Process each character in the expanded string (ligatures)
            let char_count = unicode_string.chars().count();
            let char_width_device = if char_count > 0 {
                glyph_width_device_space / char_count as f32
            } else {
                glyph_width_device_space
            };
            // Down the page in vertical writing, the glyph's own displacement
            // is `w1` (§9.7.4.3).
            let glyph_advance = match (wmode, font) {
                (0, _) | (_, None) => glyph_width_user_space,
                (_, Some(f)) => (f.vertical_metrics_for_code(char_code).w1y * fs_factor).abs(),
            };
            let advance_width = glyph_advance * along_axis_scale / char_count.max(1) as f32;
            let char_width_user = if char_count > 0 {
                glyph_width_user_space / char_count as f32
            } else {
                glyph_width_user_space
            };
            // Spread the total advance evenly across the ligature's output chars.
            // Tc applies once per character *code*, not per output glyph, so this
            // approximation slightly over-distributes Tc for multi-char ligatures —
            // the same trade-off advance_width already makes for glyph_width_device.
            let rendered_advance_per_char = if char_count > 0 {
                tx_device_space / char_count as f32
            } else {
                tx_device_space
            };

            let vertical_origin_shift = match (wmode, font) {
                (1, Some(f)) => {
                    let v = f.vertical_metrics_for_code(char_code);
                    let (dx, dy) = (-v.v_x * fs_factor, -v.v_y * fs_factor);
                    (
                        combined_char.a * dx + combined_char.c * dy,
                        combined_char.b * dx + combined_char.d * dy,
                    )
                },
                _ => (0.0, 0.0),
            };
            for (char_index, unicode_char) in unicode_string.chars().enumerate() {
                let should_skip = unicode_char == '\0'
                    || (unicode_char.is_control()
                        && unicode_char != '\t'
                        && unicode_char != '\n'
                        && unicode_char != '\r');

                if !should_skip {
                    let x_offset_device = char_index as f32 * char_width_device;
                    let x_offset_user = char_index as f32 * char_width_user;

                    let mut char_origin_x = pos.x + x_offset_device;
                    let mut char_origin_y = pos.y;
                    // §9.7.4.3, Figure 40: in vertical writing the glyph is
                    // drawn from the current point minus its position vector
                    // v, which centres it on the vertical line; its box goes
                    // there, while the origin stays the current point.
                    let (box_x, box_y) = (
                        char_origin_x + vertical_origin_shift.0,
                        char_origin_y + vertical_origin_shift.1,
                    );
                    let mut bbox = Rect::new(box_x, box_y, char_width_device, height_device_space);
                    // A text matrix other than upright (§9.4.4: the
                    // displacement runs along the matrix's writing
                    // direction) carries the advance along that direction
                    // and the height across it. The box is the glyph's, the
                    // baseline up by the font size, mapped to the page: at
                    // ±90° the advance runs down or up the page, at 180°
                    // leftward and the height downward.
                    // Upright runs keep the box above, as they were.
                    let upright = is_upright(&combined_char);
                    // Where the glyph's marks are, for the clip: the box, but
                    // for a slanted glyph, whose top stands beside it.
                    let mut marks = bbox;
                    let axes = run_axes(&combined_char).filter(|_| wmode == 0 && !upright);
                    if let Some([ux, uy, ..]) = axes {
                        let advance = char_width_user * combined_char.a.hypot(combined_char.b);
                        let offset = char_index as f32 * advance;
                        char_origin_x = pos.x + offset * ux;
                        char_origin_y = pos.y + offset * uy;
                        let level = Rect {
                            x: char_origin_x,
                            y: char_origin_y,
                            width: advance,
                            height: height_device_space,
                        };
                        bbox = run_extent(&level, box_axes(&combined_char));
                        marks = run_extent(&level, axes);
                    }

                    let mut text_char = TextChar {
                        synthetic: false,
                        sequence: 0,
                        char: unicode_char,
                        bbox,
                        font_name: font.map(|f| f.base_font.clone()).unwrap_or_default(),
                        font_size: effective_font_size,
                        font_weight,
                        color,
                        stroke_color: Some(Color::from(stroke_color_rgb)),
                        render_mode,
                        mcid: self.current_mcid,
                        is_italic: is_italic_char,
                        is_monospace: false,
                        origin_x: char_origin_x,
                        origin_y: char_origin_y,
                        rotation_degrees,
                        advance_width,
                        rendered_advance: rendered_advance_per_char,
                        ascent: font.map(|f| f.ascent).unwrap_or(DEFAULT_ASCENT_EM)
                            * effective_font_size,
                        font_ascent: font.and_then(|f| f.declared_ascent),
                        font_descent: font.and_then(|f| f.declared_descent),
                        descent: font.map(|f| f.descent).unwrap_or(DEFAULT_DESCENT_EM)
                            * effective_font_size,
                        matrix: Some([
                            final_matrix.a,
                            final_matrix.b,
                            final_matrix.c,
                            final_matrix.d,
                            final_matrix.e + x_offset_user,
                            final_matrix.f,
                        ]),
                        clipped: false,
                    };

                    text_char.clipped = !text_char.char.is_whitespace() && self.is_clipped(&marks);
                    if !self.is_content_suppressed() {
                        self.chars.push(text_char);
                    }
                }
            }

            // Update text matrix per ISO 32000-1:2008 §9.4.4. The axis swap
            // (x for WMode 0, y for WMode 1) is encapsulated in
            // advance_text_matrix so this site does not branch.
            self.state_stack.current_mut().advance_text_matrix(tx);
        }

        Ok(())
    }

    /// Get the number of extracted characters.
    pub fn char_count(&self) -> usize {
        self.chars.len()
    }

    /// Clear all extracted characters.
    pub fn clear(&mut self) {
        self.chars.clear();
    }
}

impl<'doc> Default for TextExtractor<'doc> {
    fn default() -> Self {
        Self::new()
    }
}

// DELETED: should_insert_space_heuristic()
// Character pattern heuristics (CamelCase detection, number-letter transitions)
// are not defined in ISO 32000-1:2008 PDF spec. Per spec-compliance refactoring,
// only spec-defined signals (TJ offsets, geometric gaps, boundary whitespace)
// are used for space insertion decisions.
// See: PHASE10_PDF_SPEC_COMPLIANCE.md

/// The advance of each character GBK (GB 18030) decodes `text` into, from
/// `byte_width` of each byte: a byte below 0x80 is one character (0x80 too,
/// the euro sign), a lead byte starts a two-byte character, or a four-byte one
/// when the next byte is a digit (GB 18030's four-byte form).
fn gbk_char_widths(text: &[u8], byte_width: impl Fn(u8) -> f32, word_space: f32) -> Vec<f32> {
    let mut widths = Vec::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        let len = match text[i] {
            0x00..=0x80 | 0xFF => 1,
            _ if text.get(i + 1).is_some_and(|b| b.is_ascii_digit()) => 4,
            _ => 2,
        };
        let end = (i + len).min(text.len());
        let mut width: f32 = text[i..end].iter().map(|&b| byte_width(b)).sum();
        // §9.3.3: word spacing applies to a single-byte code 32, never to a
        // 0x20 inside a multi-byte character.
        if len == 1 && text[i] == b' ' {
            width += word_space;
        }
        widths.push(width);
        i = end;
    }
    widths
}

/// Are the vertical-mode (`wmode` 1) glyphs of a page set out in rows
/// rather than columns?
///
/// Real vertical writing stacks each glyph about one font size below the
/// last in its column, and neighbouring columns stand a line pitch apart. A
/// producer can also place a vertical-mode font's glyphs along a baseline,
/// each moved sideways by its own proportional width — Latin text drawn in an
/// `/Identity-V` font. Read as columns right to left, such a line came out
/// reversed (`GNIRAEH` for `HEARING`). The sign is the spacing: glyphs whose
/// nearest same-baseline neighbour is well under a font size away sit in a
/// row, which only horizontal reading order reads.
pub(crate) fn vertical_glyphs_laid_in_rows<'a>(
    spans: impl IntoIterator<Item = &'a TextSpan>,
) -> bool {
    let vertical: Vec<&TextSpan> = spans.into_iter().filter(|s| s.wmode == 1).collect();
    if vertical.len() < 4 {
        return false;
    }
    // Sorted by height, a glyph's same-baseline neighbours are a short window
    // around it; the window is read from both sides until the height leaves
    // the 0.2 em band, so the test is near-linear in the glyphs of a page.
    let mut by_y: Vec<&TextSpan> = vertical;
    by_y.sort_by(|a, b| a.bbox.y.total_cmp(&b.bbox.y));
    let near_to = |i: usize| -> bool {
        let a = by_y[i];
        let band = a.font_size.max(1.0) * 0.2;
        let across = |b: &TextSpan| {
            let dx = (a.bbox.x - b.bbox.x).abs();
            dx < a.font_size.max(1.0) * 0.8 && dx > 0.01
        };
        // A producer cannot have set more than this many glyphs on one
        // baseline within a band; past it the window is not scanned further.
        const MAX_SCANNED: usize = 512;
        let before = by_y[..i]
            .iter()
            .rev()
            .take(MAX_SCANNED)
            .take_while(|b| (a.bbox.y - b.bbox.y).abs() < band);
        let after = by_y[i + 1..]
            .iter()
            .take(MAX_SCANNED)
            .take_while(|b| (a.bbox.y - b.bbox.y).abs() < band);
        before.chain(after).any(|b| across(b))
    };
    let close = (0..by_y.len()).filter(|&i| near_to(i)).count();
    close * 2 > by_y.len()
}

/// Notes the ink of the glyphs `text` adds to `buffer`, for a simple font
/// whose declared glyph box hangs below the baseline (`font_hangs`): the
/// union of each code's [`FontInfo::ink_extent`]. A code whose ink is not
/// known leaves the run unknown, and so unmoved.
fn note_hanging_ink(font: Option<&FontInfo>, buffer: &mut TjBuffer, text: &[u8]) {
    let Some(font) = font else {
        return;
    };
    if font.subtype == "Type0" || !font_hangs(font.declared_ascent, font.declared_descent) {
        return;
    }
    // A run with a glyph of unknown ink stays unknown (`f32::min` would
    // pass over the NaN that marks it).
    if buffer.hanging_ink.is_some_and(|(low, _)| low.is_nan()) {
        return;
    }
    for &code in text {
        // A code read as blank (a delimiter piece a CMap maps to a space)
        // has nothing to read on any line, and adds no ink: a run of only
        // such codes keeps its place, where moved it would only part the
        // line it lands on.
        if font
            .char_to_unicode(u32::from(code))
            .is_some_and(|u| u.trim().is_empty())
        {
            continue;
        }
        let Some((low, high)) = font.ink_extent(u32::from(code)) else {
            buffer.hanging_ink = Some((f32::NAN, f32::NAN));
            return;
        };
        buffer.hanging_ink = Some(match buffer.hanging_ink {
            Some((l, h)) => (l.min(low), h.max(high)),
            None => (low, high),
        });
    }
}

/// Whether a font's declared glyph box hangs below the baseline: its
/// descent half an em deeper than its ascent (ISO 32000-1:2008 §9.8.1
/// `/Ascent`, `/Descent`), as an extension font's large operators and
/// delimiters are set (ascent 0.04, descent -0.6; or 0.75 and -1.76). A
/// symbol font with a deep descent (-0.96 under 0.75) sets its arrows and
/// relations on the baseline and does not hang.
fn font_hangs(ascent: Option<f32>, descent: Option<f32>) -> bool {
    let (Some(ascent), Some(descent)) = (ascent, descent) else {
        return false;
    };
    ascent.is_finite() && descent.is_finite() && ascent - descent.abs() <= -0.5
}

/// How far down to set a run's box so it stands on its glyphs' ink, for a
/// run of a hanging font (`font_hangs`) whose glyphs' ink hangs from the
/// baseline: its top at most a quarter em over the baseline, its bottom
/// more than half an em under it. TeX sets a large operator or delimiter
/// of such a font with its baseline at the glyph's top and the glyph
/// below it, so the baseline it is drawn on can be the line above the one
/// it stands on, and line assignment by that baseline puts `Σ` in the
/// sentence above its formula. The box (one em up from the baseline) is
/// centred on the ink instead. A brace piece or a wide accent of the same
/// font, its ink at or over the baseline, keeps its place; so does a run
/// whose ink is not known.
fn hanging_glyph_shift(ink: Option<(f32, f32)>, font_size: f32, wmode: u8) -> f32 {
    if wmode != 0 {
        return 0.0;
    }
    hanging_glyph_shift_em(ink) * font_size
}

/// [`hanging_glyph_shift`] in ems, from the run's ink (lowest, highest).
fn hanging_glyph_shift_em(ink: Option<(f32, f32)>) -> f32 {
    let Some((low, high)) = ink else {
        return 0.0;
    };
    if !(low.is_finite() && high.is_finite()) || high > 0.25 || low >= -0.5 {
        return 0.0;
    }
    (low + high) / 2.0 - 0.5
}

/// A run snapshot of `snap_superscript_baselines`: x, baseline y, width,
/// font size, rise, rotation, ends accented.
type SnapRun = (f32, f32, f32, f32, f32, f32, bool);

/// How far the line run `i` begins reaches: `i` and the runs that carry it on
/// to its right, on its baseline (within a tenth of its em), on its writing
/// axis, in its size (within 1.15 either way), each starting within an em of
/// where the line so far ends. `by_order` is the run indices sorted by
/// baseline and `ys_sorted` their baselines, so only the runs on that
/// baseline are visited.
fn raised_line_extent(
    snapshot: &[SnapRun],
    by_order: &[usize],
    ys_sorted: &[f32],
    i: usize,
) -> f32 {
    let (x, y, w, fs, _, rot, _) = snapshot[i];
    if !(fs > 0.0 && y.is_finite()) {
        return w;
    }
    let tol = 0.1 * fs;
    let lo = ys_sorted.partition_point(|&v| v < y - tol);
    let hi = ys_sorted.partition_point(|&v| v <= y + tol).max(lo);
    let mut row: Vec<(f32, f32)> = by_order[lo..hi]
        .iter()
        .filter_map(|&k| {
            let (kx, _, kw, kfs, _, krot, _) = snapshot[k];
            let same = (krot - rot).abs() <= 0.5 && kfs <= fs * 1.15 && fs <= kfs * 1.15;
            (k != i && same && kx >= x).then_some((kx, kx + kw))
        })
        .collect();
    row.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
    let mut right = x + w;
    for (kx, kr) in row {
        if kx > right + fs {
            break;
        }
        right = right.max(kr);
    }
    right - x
}

fn run_box(x: f32, y: f32, advance: f32, font_size: f32, wmode: u8) -> Rect {
    if wmode == 0 {
        return Rect {
            x,
            y,
            width: advance,
            height: font_size,
        };
    }
    let down = advance.abs();
    Rect {
        x: x - font_size / 2.0,
        y: y - down,
        width: font_size,
        height: down,
    }
}

/// The spacing in one run's advances, kept beside the page's runs for the
/// pass that cuts a spread run where another run's glyph stands in its gap
/// (`TextExtractor::cut_spread_runs_at_other_glyphs`).
#[derive(Debug, Clone)]
struct SpacingRecord {
    /// The run's `TextSpan::sequence`.
    sequence: usize,
    /// Per character, in step with the span's `char_widths` and in user space:
    /// the part of its advance that is spacing, not glyph (`TjBuffer::char_extras`).
    extras: Vec<f32>,
    /// The word bar of the run's font, in user space: half its space glyph,
    /// at least a quarter em — the bar a `Tm` skip is judged by.
    bar: f32,
    /// Whether the run has a gap made of spacing at least `bar` wide.
    candidate: bool,
}

/// A place a spread run may be cut: after the glyph at `end`, before the
/// glyph at `next`, or after its last glyph (`next` = `None`), where the
/// spacing between the two glyphs (or after the last) is at least the word
/// bar. Whitespace characters stand for no glyph: their spacing counts, the
/// advance of a space glyph drawn there does not.
#[derive(Debug, Clone, Copy, PartialEq)]
struct SpreadGap {
    end: usize,
    next: Option<usize>,
}

/// The gaps of a run made of spacing at least `bar` wide. `blank[j]` says
/// whether character `j` is whitespace; `extras` is the spacing in each
/// character's advance.
#[cfg(test)]
fn spread_gaps(blank: &[bool], extras: &[f32], bar: f32) -> Vec<SpreadGap> {
    let mut gaps = Vec::new();
    if blank.len() != extras.len() {
        return gaps;
    }
    visit_spread_gaps(blank.iter().copied().zip(extras.iter().copied()), bar, |gap| {
        gaps.push(gap);
        false
    });
    gaps
}

/// The characters of a run as `spread_gaps` reads them, `(whitespace,
/// spacing)`, with a space glyph the run draws (one whose advance is more
/// than its spacing) closing the gap it stands in: the run already reads a
/// word space there, and a glyph of another run drawn in a word space, an
/// inline symbol of a justified line, splits no run. A space standing for a
/// `Tm` skip is all spacing and draws nothing.
fn run_spacing<'a>(
    text: &'a str,
    widths: &'a [f32],
    extras: &'a [f32],
) -> impl Iterator<Item = (bool, f32)> + 'a {
    text.chars()
        .zip(widths.iter().zip(extras))
        .map(|(c, (&w, &e))| match c.is_whitespace() {
            true if w - e > 0.01 => (true, f32::NEG_INFINITY),
            blank => (blank, e),
        })
}

/// The gaps of a run's text as the cut judges them (`run_spacing`), or
/// none when the text, widths and spacing are out of step.
fn run_spread_gaps(text: &str, widths: &[f32], extras: &[f32], bar: f32) -> Vec<SpreadGap> {
    let mut gaps = Vec::new();
    if widths.len() != extras.len() || text.chars().count() != extras.len() {
        return gaps;
    }
    visit_spread_gaps(run_spacing(text, widths, extras), bar, |gap| {
        gaps.push(gap);
        false
    });
    gaps
}

/// Whether `run_spread_gaps` finds a gap, without collecting them; the
/// text, widths and spacing are in step.
fn run_has_spread_gap(text: &str, widths: &[f32], extras: &[f32], bar: f32) -> bool {
    let mut any = false;
    visit_spread_gaps(run_spacing(text, widths, extras), bar, |_| {
        any = true;
        true
    });
    any
}

/// Each gap of `spread_gaps` in order, handed to `found` until it returns
/// true; `chars` gives per character whether it is whitespace and its
/// spacing.
fn visit_spread_gaps(
    chars: impl Iterator<Item = (bool, f32)>,
    bar: f32,
    mut found: impl FnMut(SpreadGap) -> bool,
) {
    if bar.is_nan() || bar <= 0.0 {
        return;
    }
    let mut last: Option<usize> = None;
    let mut spread = 0.0f32;
    for (j, (is_blank, extra)) in chars.enumerate() {
        if is_blank {
            if last.is_some() {
                spread += extra;
            }
            continue;
        }
        if let Some(end) = last {
            if spread >= bar && found(SpreadGap { end, next: Some(j) }) {
                return;
            }
        }
        last = Some(j);
        spread = extra;
    }
    if let Some(end) = last {
        if spread >= bar {
            found(SpreadGap { end, next: None });
        }
    }
}

/// Where a run is to be cut: the gaps of `gaps` in which `glyph_between`
/// finds another run's glyph centre. A gap runs from the ink end of its
/// glyph (its advance less its spacing) to the start of the next glyph, or
/// to the end of the run's advance after its last glyph. `starts[j]` is the
/// x where character `j` begins.
fn spread_cuts(
    gaps: &[SpreadGap],
    starts: &[f32],
    widths: &[f32],
    extras: &[f32],
    run_end: f32,
    mut glyph_between: impl FnMut(f32, f32) -> bool,
) -> Vec<SpreadGap> {
    gaps.iter()
        .copied()
        .filter(|g| {
            let ink_end = starts[g.end] + widths[g.end] - extras[g.end];
            let to = g.next.map_or(run_end, |m| starts[m]);
            to > ink_end && glyph_between(ink_end, to)
        })
        .collect()
}

/// Whether a run's glyph origins, where it carries them, are the ones its
/// widths lay down from its box's left edge (within 0.01 pt): the origins the
/// flush gives a run. A run with none follows its widths by definition. The
/// spread cut places its cuts from the widths, so it reads only such runs.
fn offsets_follow_widths(s: &TextSpan) -> bool {
    if s.char_x_offsets.is_empty() {
        return true;
    }
    if s.char_x_offsets.len() != s.char_widths.len() {
        return false;
    }
    let mut x = s.bbox.x;
    s.char_x_offsets.iter().zip(&s.char_widths).all(|(&o, &w)| {
        let ok = (o - x).abs() <= 0.01;
        x += w;
        ok
    })
}

/// `span` cut at `cuts` (from `spread_cuts`, in order): each piece keeps its
/// glyphs and ends at the ink of its last one; the whitespace in a cut gap —
/// a space glyph, or the space standing for a `Tm` skip — goes, and the gap
/// is the distance between the pieces, as a gap between two runs is. A cut
/// after the last glyph only trims the run's trailing spacing. The last piece
/// of a run cut inside keeps the spacing after its last glyph unless
/// `trim_tail`: the caller trims it here where it reaches over the box of a
/// run drawn after it, and else notes it for the merge.
fn cut_span_at(
    span: &TextSpan,
    extras: &[f32],
    cuts: &[SpreadGap],
    trim_tail: bool,
) -> Vec<TextSpan> {
    let chars: Vec<char> = span.text.chars().collect();
    let mut starts = Vec::with_capacity(chars.len());
    let mut x = span.bbox.x;
    for w in &span.char_widths {
        starts.push(x);
        x += w;
    }
    let run_end = span.bbox.x + span.bbox.width;
    let drawn_by = span.past_pen_of(&starts);
    let piece = |from: usize, to: usize, trim: Option<f32>| {
        let mut p = span.clone();
        p.past_pen = crate::model::text::of_glyphs(&drawn_by, from..to);
        p.text = chars[from..to].iter().collect();
        p.char_widths = span.char_widths[from..to].to_vec();
        // Each piece keeps the origins of its own glyphs.
        p.char_x_offsets = if span.char_x_offsets.len() == chars.len() {
            span.char_x_offsets[from..to].to_vec()
        } else {
            Vec::new()
        };
        if let (Some(t), Some(w)) = (trim, p.char_widths.last_mut()) {
            *w -= t;
        }
        let end = match trim {
            Some(_) => starts[from] + p.char_widths.iter().sum::<f32>(),
            None => run_end,
        };
        p.bbox.x = starts[from];
        p.bbox.width = (end - starts[from]).max(0.0);
        p
    };
    let mut pieces = Vec::with_capacity(cuts.len() + 1);
    let mut from = 0usize;
    let mut done = false;
    for cut in cuts {
        pieces.push(piece(from, cut.end + 1, Some(extras[cut.end])));
        match cut.next {
            Some(m) => from = m,
            None => {
                done = true;
                break;
            },
        }
    }
    if !done {
        let trail = if trim_tail {
            extras.last().copied()
        } else {
            None
        };
        pieces.push(piece(from, chars.len(), trail));
    }
    pieces
}

/// Work allowed to one page's spread-run cut, spent a step at a time.
struct WorkBudget {
    left: std::cell::Cell<u64>,
    spent: std::cell::Cell<bool>,
}

impl WorkBudget {
    fn new(steps: u64) -> Self {
        Self {
            left: std::cell::Cell::new(steps),
            spent: std::cell::Cell::new(false),
        }
    }

    /// Take `n` steps; false once the budget is spent.
    fn spend(&self, n: u64) -> bool {
        let left = self.left.get();
        if self.spent.get() || left < n {
            self.spent.set(true);
            return false;
        }
        self.left.set(left - n);
        #[cfg(test)]
        spread_cut_probe::steps(n);
        true
    }

    fn spent(&self) -> bool {
        self.spent.get()
    }
}

/// The boxes of a set of runs, filed by the band their centre falls in on
/// two grids half a band apart, so that two centres within half a band of
/// each other share a band on one of them, and sorted along x within a band,
/// each with the furthest right end of the boxes up to it.
struct RunBands {
    /// Per grid: (band, left, right, run), sorted by band then left; the
    /// running maximum of `right` within each band; and per run of the page
    /// its place in the sorted list, `u32::MAX` for a run not filed.
    grids: [(Vec<(i64, f32, f32, usize)>, Vec<f32>, Vec<u32>); 2],
    side: f64,
}

impl RunBands {
    const OFFSETS: [f64; 2] = [0.0, 0.5];

    /// The runs `members`, each with the box it is filed by, of a page of
    /// `runs`, on bands `2 × reach` across; `None` when `reach` is no finite
    /// positive size.
    fn new(
        runs: usize,
        members: impl Iterator<Item = (usize, Rect)> + Clone,
        reach: f32,
    ) -> Option<Self> {
        if !(reach.is_finite() && reach > 0.0) {
            return None;
        }
        let side = f64::from(reach) * 2.0;
        let grids = Self::OFFSETS.map(|offset| {
            let mut filed: Vec<(i64, f32, f32, usize)> = members
                .clone()
                .map(|(i, b)| (Self::band(&b, side, offset), b.x, b.x + b.width, i))
                .collect();
            filed.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
            let mut furthest = Vec::with_capacity(filed.len());
            let mut end: Option<(i64, f32)> = None;
            for &(band, _, x1, _) in &filed {
                let e = match end {
                    Some((b, e)) if b == band => e.max(x1),
                    _ => x1,
                };
                end = Some((band, e));
                furthest.push(e);
            }
            let mut place = vec![u32::MAX; runs];
            for (k, r) in filed.iter().enumerate() {
                place[r.3] = u32::try_from(k).unwrap_or(u32::MAX);
            }
            (filed, furthest, place)
        });
        Some(Self { grids, side })
    }

    fn band(b: &Rect, side: f64, offset: f64) -> i64 {
        let cy = f64::from(b.y) + f64::from(b.height) / 2.0;
        (cy / side + offset)
            .floor()
            .clamp(i64::MIN as f64, i64::MAX as f64) as i64
    }

    /// Whether the box `b` of `run` overlaps along x the box of a filed run
    /// other than itself whose centre shares a band with its own.
    fn overlaps_other(&self, b: &Rect, run: usize) -> bool {
        let (x0, x1) = (b.x, b.x + b.width);
        self.grids
            .iter()
            .zip(Self::OFFSETS)
            .any(|((runs, furthest, place), offset)| {
                let band = Self::band(b, self.side, offset);
                let lo = runs.partition_point(|r| r.0 < band);
                let hi = lo + runs[lo..].partition_point(|r| r.0 == band);
                // The filed boxes of the band that start before this one ends.
                let starts_before = lo + runs[lo..hi].partition_point(|r| r.1 < x1);
                let at = place[run] as usize;
                if (lo..starts_before).contains(&at) {
                    // Filed itself: one before it reaching past its left edge,
                    // or one after it starting before its right edge.
                    (at > lo && furthest[at - 1] > x0) || at + 1 < starts_before
                } else {
                    // One of them reaching past its left edge.
                    starts_before > lo && furthest[starts_before - 1] > x0
                }
            })
    }
}

/// The gaps of a page's spread runs, `(centre y, left, right)`, filed by the
/// band of their run's centre on two grids half a band apart and sorted along
/// x within a band, each with the furthest right end up to it, to tell
/// whether a glyph centre may stand in one of them.
struct GapBands {
    grids: [(Vec<(i64, f32)>, Vec<f32>); 2],
    side: f64,
}

impl GapBands {
    /// `None` when `reach`, the bands' half width, is no finite positive size.
    fn new(gaps: Vec<(f32, f32, f32)>, reach: f32) -> Option<Self> {
        if !(reach.is_finite() && reach > 0.0) {
            return None;
        }
        let side = f64::from(reach) * 2.0;
        let grids = RunBands::OFFSETS.map(|offset| {
            let mut filed: Vec<(i64, f32, f32)> = gaps
                .iter()
                .map(|&(cy, x0, x1)| (Self::band(cy, side, offset), x0, x1))
                .collect();
            filed.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
            let mut furthest = Vec::with_capacity(filed.len());
            let mut end: Option<(i64, f32)> = None;
            for &(band, _, x1) in &filed {
                let e = match end {
                    Some((b, e)) if b == band => e.max(x1),
                    _ => x1,
                };
                end = Some((band, e));
                furthest.push(e);
            }
            (filed.into_iter().map(|(b, x0, _)| (b, x0)).collect(), furthest)
        });
        Some(Self { grids, side })
    }

    fn band(cy: f32, side: f64, offset: f64) -> i64 {
        (f64::from(cy) / side + offset)
            .floor()
            .clamp(i64::MIN as f64, i64::MAX as f64) as i64
    }

    /// Whether `cx` lies strictly inside a gap, along x, whose run's centre
    /// shares a band with `cy`: every centre a gap query of the cut can
    /// find, and maybe a few more.
    fn covers(&self, cx: f32, cy: f32) -> bool {
        self.grids
            .iter()
            .zip(RunBands::OFFSETS)
            .any(|((filed, furthest), offset)| {
                let band = Self::band(cy, self.side, offset);
                let lo = filed.partition_point(|g| g.0 < band);
                let hi = lo + filed[lo..].partition_point(|g| g.0 == band);
                let before = lo + filed[lo..hi].partition_point(|g| g.1 < cx);
                before > lo && furthest[before - 1] > cx
            })
    }
}

/// A point of a glyph that tells whether the glyph stands in a run's gap.
#[derive(Clone, Copy, Debug)]
struct GlyphPoint {
    x: f32,
    y: f32,
    run: u32,
    /// The point counts for runs less tall than this.
    of_runs_under: f32,
}

impl GlyphPoint {
    /// The centre of a glyph, which counts for every run.
    fn centre(x: f32, y: f32, run: u32) -> Self {
        Self {
            x,
            y,
            run,
            of_runs_under: f32::INFINITY,
        }
    }
}

/// Where the glyphs of a run with this box stand on their line, a fifth of the
/// box up, for the smaller runs beside them; the caller gives `x` and the run.
///
/// A subscript is lowered by up to a third of its letter's size, so that it
/// reaches up to the foot of the letter and not to its centre. A line of text
/// below reaches neither: it is set at least its own height lower. `None` where
/// the box is of no finite size.
fn foot_of(b: &Rect) -> Option<GlyphPoint> {
    let y = b.y + b.height * 0.2;
    (y.is_finite() && b.height.is_finite()).then_some(GlyphPoint {
        x: 0.0,
        y,
        run: u32::MAX,
        of_runs_under: b.height * 0.9,
    })
}

/// Points of the glyphs of a page's horizontal runs, filed by the row of 32 pt
/// cells they fall in and sorted along x within it, so the test for a glyph in
/// a gap reads only the glyphs beside that gap.
struct GlyphPoints {
    /// By row cell then x.
    points: Vec<(i64, GlyphPoint)>,
}

impl GlyphPoints {
    const ROW: f32 = 32.0;

    /// The row of `y`; a coordinate past the `i64` range saturates, as the
    /// cast does, and a centre is only ever filed with a finite one.
    fn row(y: f32) -> i64 {
        (y / Self::ROW).floor() as i64
    }

    fn new(points: Vec<GlyphPoint>) -> Self {
        let mut points: Vec<(i64, GlyphPoint)> =
            points.into_iter().map(|p| (Self::row(p.y), p)).collect();
        points.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.x.total_cmp(&b.1.x)));
        Self { points }
    }

    /// The run, not one in `skip`, of a glyph that stands strictly inside
    /// `x0..x1` and within `y0..=y1`, the height of the run asked for, if there
    /// is one; `None` once `budget` is spent.
    ///
    /// The query walks the rows that hold centres, not the row numbers
    /// between the band's ends: the band comes from page geometry and may
    /// reach any height. Each filled row costs a step and each centre read a
    /// step, charged to the page's budget, so the work of all the queries of
    /// a page is bounded by the centres filed.
    fn run_between(
        &self,
        x0: f32,
        x1: f32,
        y0: f32,
        y1: f32,
        skip: &[u32],
        budget: &WorkBudget,
    ) -> Option<Option<u32>> {
        if x0.is_nan() || x1.is_nan() || y0.is_nan() || y1.is_nan() || y0 > y1 {
            return Some(None);
        }
        let (first, last) = (Self::row(y0), Self::row(y1));
        let mut at = self.points.partition_point(|c| c.0 < first);
        while let Some(&(row, ..)) = self.points.get(at) {
            if row > last {
                break;
            }
            if !budget.spend(1) {
                return None;
            }
            let row_end = at + self.points[at..].partition_point(|c| c.0 == row);
            let start = at + self.points[at..row_end].partition_point(|(_, p)| p.x <= x0);
            for (_, p) in &self.points[start..row_end] {
                if !budget.spend(1) {
                    return None;
                }
                if p.x >= x1 {
                    break;
                }
                if (y0..=y1).contains(&p.y)
                    && (p.of_runs_under.is_infinite() || p.of_runs_under > y1 - y0)
                    && skip.binary_search(&p.run).is_err()
                {
                    return Some(Some(p.run));
                }
            }
            at = row_end;
        }
        Some(None)
    }
}

/// The most comparisons that finding the runs drawn over others takes on a page. Only runs
/// of one place are compared, so a page of text takes a few for each run.
const MAX_OVERDRAWN_GLYPH_STEPS: usize = 400_000_000;

/// Work counter for the spread-run cut: the pages the pass looked at.
#[cfg(test)]
#[path = "_tests/text__spread_cut_probe.rs"]
mod spread_cut_probe;

/// Work counter for the span-merge tests: the run texts the merge copies
/// aside to re-join a right-to-left line.
#[cfg(test)]
#[path = "_tests/text__piece_probe.rs"]
mod piece_probe;

/// A run's glyphs as (character, baseline x origin): from its measured
/// glyph origins when it has one per character, else from its advance
/// widths, else spread evenly over its box.
fn span_glyph_origins(s: &TextSpan) -> Vec<(char, f32)> {
    let chars: Vec<char> = s.text.chars().collect();
    let n = chars.len();
    if n == 0 {
        return Vec::new();
    }
    let fit = s
        .char_x_offsets
        .iter()
        .all(|&x| x.is_finite() && x >= s.bbox.x - 0.5 && x <= s.bbox.x + s.bbox.width + 0.5);
    if s.char_x_offsets.len() == n && fit {
        return chars
            .into_iter()
            .zip(s.char_x_offsets.iter().copied())
            .collect();
    }
    let mut out = Vec::with_capacity(n);
    if s.char_widths.len() == n {
        let mut x = s.bbox.x;
        for (c, w) in chars.into_iter().zip(s.char_widths.iter()) {
            out.push((c, x));
            x += w;
        }
    } else {
        let w = s.bbox.width / n as f32;
        for (k, c) in chars.into_iter().enumerate() {
            out.push((c, s.bbox.x + w * k as f32));
        }
    }
    out
}

/// For each run, whether it is white space whose nearest non-blank runs in
/// drawing order, before and after it, are both hidden by a clip: it belongs
/// to the hidden text, not to the visible line it may sit in.
fn white_space_between_clipped_runs(spans: &[TextSpan]) -> Vec<bool> {
    let blank = |s: &TextSpan| s.text.trim().is_empty();
    let mut out = vec![false; spans.len()];
    let mut clipped_before = false;
    for (span, is_hidden) in spans.iter().zip(&mut out) {
        if !blank(span) {
            clipped_before = span.clipped;
        } else {
            *is_hidden = clipped_before;
        }
    }
    let mut clipped_after = false;
    for (span, is_hidden) in spans.iter().zip(&mut out).rev() {
        if !blank(span) {
            clipped_after = span.clipped;
        } else {
            *is_hidden &= clipped_after;
        }
    }
    out
}

/// Whether `inner` lies, by seven tenths of its area or more, inside
/// `outer`: a run drawn over another, not beside it.
fn lies_mostly_inside(inner: &Rect, outer: &Rect) -> bool {
    let w = (inner.x + inner.width).min(outer.x + outer.width) - inner.x.max(outer.x);
    let h = (inner.y + inner.height).min(outer.y + outer.height) - inner.y.max(outer.y);
    let area = inner.width * inner.height;
    w > 0.0 && h > 0.0 && area > 0.0 && w * h >= 0.7 * area
}

#[cfg(test)]
#[path = "_tests/text__tests.rs"]
mod tests;

#[test]
fn test_space_threshold_default() {
    // Test that default configuration uses -120.0 threshold
    let config = TextExtractionConfig::new();
    assert_eq!(config.space_insertion_threshold, -120.0);

    // Test that default extractor has default config
    let extractor = TextExtractor::new();
    assert_eq!(extractor.config.space_insertion_threshold, -120.0);
}

#[test]
fn test_space_threshold_custom() {
    // Test custom threshold configuration
    let config = TextExtractionConfig::with_space_threshold(-80.0);
    assert_eq!(config.space_insertion_threshold, -80.0);

    let extractor = TextExtractor::with_config(config);
    assert_eq!(extractor.config.space_insertion_threshold, -80.0);
}

#[test]
fn test_space_threshold_disabled() {
    // Test that threshold can be disabled with NEG_INFINITY
    let config = TextExtractionConfig::with_space_threshold(f32::NEG_INFINITY);
    assert_eq!(config.space_insertion_threshold, f32::NEG_INFINITY);

    let extractor = TextExtractor::with_config(config);
    assert_eq!(extractor.config.space_insertion_threshold, f32::NEG_INFINITY);
}

#[test]
fn test_adaptive_enabled_by_default() {
    // Test that adaptive threshold is enabled by default
    let config = SpanMergingConfig::default();
    assert!(config.use_adaptive_threshold, "Adaptive threshold should be enabled by default");
}

#[test]
fn test_legacy_mode_disables_adaptive() {
    // Test that legacy() constructor provides backward-compatible behavior
    let legacy = SpanMergingConfig::legacy();
    assert!(!legacy.use_adaptive_threshold, "Legacy mode should disable adaptive threshold");
    assert_eq!(legacy.conservative_threshold_pt, 0.1);
}

#[test]
fn test_adaptive_constructor_enables_adaptive() {
    // Test that adaptive() constructor enables adaptive threshold
    let adaptive = SpanMergingConfig::adaptive();
    assert!(
        adaptive.use_adaptive_threshold,
        "Adaptive constructor should enable adaptive threshold"
    );
    assert!(
        adaptive.adaptive_config.is_some(),
        "Adaptive constructor should set adaptive_config"
    );
}

// ============================================================================
// Artifact Type Parsing Tests (PDF Spec Section 14.8.2.2)
// ============================================================================

#[test]
fn test_parse_artifact_type_pagination_header() {
    let mut props = HashMap::new();
    props.insert("Type".to_string(), Object::Name("Pagination".to_string()));
    props.insert("Subtype".to_string(), Object::Name("Header".to_string()));

    let result = TextExtractor::parse_artifact_type(&props);
    assert_eq!(result, Some(ArtifactType::Pagination(PaginationSubtype::Header)));
}

#[test]
fn test_parse_artifact_type_pagination_footer() {
    let mut props = HashMap::new();
    props.insert("Type".to_string(), Object::Name("Pagination".to_string()));
    props.insert("Subtype".to_string(), Object::Name("Footer".to_string()));

    let result = TextExtractor::parse_artifact_type(&props);
    assert_eq!(result, Some(ArtifactType::Pagination(PaginationSubtype::Footer)));
}

#[test]
fn test_parse_artifact_type_pagination_watermark() {
    let mut props = HashMap::new();
    props.insert("Type".to_string(), Object::Name("Pagination".to_string()));
    props.insert("Subtype".to_string(), Object::Name("Watermark".to_string()));

    let result = TextExtractor::parse_artifact_type(&props);
    assert_eq!(result, Some(ArtifactType::Pagination(PaginationSubtype::Watermark)));
}

#[test]
fn test_parse_artifact_type_layout() {
    let mut props = HashMap::new();
    props.insert("Type".to_string(), Object::Name("Layout".to_string()));

    let result = TextExtractor::parse_artifact_type(&props);
    assert_eq!(result, Some(ArtifactType::Layout));
}

#[test]
fn test_parse_artifact_type_background() {
    let mut props = HashMap::new();
    props.insert("Type".to_string(), Object::Name("Background".to_string()));

    let result = TextExtractor::parse_artifact_type(&props);
    assert_eq!(result, Some(ArtifactType::Background));
}

#[test]
fn test_parse_artifact_type_subtype_only() {
    // Some PDFs use /Subtype without /Type
    let mut props = HashMap::new();
    props.insert("Subtype".to_string(), Object::Name("Header".to_string()));

    let result = TextExtractor::parse_artifact_type(&props);
    assert_eq!(result, Some(ArtifactType::Pagination(PaginationSubtype::Header)));
}

#[test]
fn test_parse_artifact_type_empty() {
    let props = HashMap::new();
    let result = TextExtractor::parse_artifact_type(&props);
    assert_eq!(result, None);
}

// ============================================================================
// ActualText Verification Tests (PDF Spec Section 14.9.4)
// ============================================================================
//
// ActualText provides replacement text for content that cannot be accurately
// represented by the content stream (ligatures, decorated glyphs, formulas).
// Per ISO 32000-1:2008 Section 14.9.4, ActualText takes precedence over
// character extraction.

#[test]
fn test_marked_content_context_with_actual_text() {
    // Verify MarkedContentContext correctly stores ActualText
    let ctx = MarkedContentContext {
        pagination_by_position: false,
        artifact_type: None,
        tag: "Span".to_string(),
        is_artifact: false,
        actual_text: Some("fi".into()), // Ligature expansion
        expansion: None,
        is_excluded_layer: false,
        actual_text_emitted: false,
        own_mcid: None,
        bdc_seq: 0,
    };

    assert_eq!(ctx.actual_text.as_deref(), Some("fi"));
    assert!(!ctx.is_artifact);
}

#[test]
fn test_marked_content_context_with_expansion() {
    // Verify MarkedContentContext correctly stores /E expansion
    let ctx = MarkedContentContext {
        pagination_by_position: false,
        artifact_type: None,
        tag: "Span".to_string(),
        is_artifact: false,
        actual_text: None,
        expansion: Some("Portable Document Format".to_string()),
        is_excluded_layer: false,
        actual_text_emitted: false,
        own_mcid: None,
        bdc_seq: 0,
    };

    assert_eq!(ctx.expansion, Some("Portable Document Format".to_string()));
}

#[test]
fn test_marked_content_context_artifact_with_actual_text() {
    // Verify artifacts can have ActualText (though typically they don't)
    let ctx = MarkedContentContext {
        pagination_by_position: false,
        tag: "Artifact".to_string(),
        is_artifact: true,
        artifact_type: Some(ArtifactType::Pagination(PaginationSubtype::Header)),
        actual_text: Some("Header text".into()),
        expansion: None,
        is_excluded_layer: false,
        actual_text_emitted: false,
        own_mcid: None,
        bdc_seq: 0,
    };

    assert!(ctx.is_artifact);
    assert_eq!(ctx.actual_text.as_deref(), Some("Header text"));
}

#[test]
fn test_get_current_actual_text_finds_first() {
    // Verify get_current_actual_text returns first ActualText in stack
    let mut extractor = TextExtractor::new();

    // Push contexts with ActualText
    extractor.marked_content_stack.push(MarkedContentContext {
        pagination_by_position: false,
        artifact_type: None,
        tag: "Span".to_string(),
        is_artifact: false,
        actual_text: Some("outer text".into()),
        expansion: None,
        is_excluded_layer: false,
        actual_text_emitted: false,
        own_mcid: None,
        bdc_seq: 0,
    });

    extractor.marked_content_stack.push(MarkedContentContext {
        pagination_by_position: false,
        artifact_type: None,
        tag: "Span".to_string(),
        is_artifact: false,
        actual_text: Some("inner text".into()),
        expansion: None,
        is_excluded_layer: false,
        actual_text_emitted: false,
        own_mcid: None,
        bdc_seq: 0,
    });

    // The outer replacement stands for the inner sequence too (§14.9.4).
    let result = extractor.get_current_actual_text();
    assert_eq!(result.as_deref(), Some("outer text"));
}

#[test]
fn test_get_current_actual_text_skips_none() {
    // Verify get_current_actual_text skips contexts without ActualText
    let mut extractor = TextExtractor::new();

    // Push context with ActualText
    extractor.marked_content_stack.push(MarkedContentContext {
        pagination_by_position: false,
        artifact_type: None,
        tag: "Span".to_string(),
        is_artifact: false,
        actual_text: Some("replacement text".into()),
        expansion: None,
        is_excluded_layer: false,
        actual_text_emitted: false,
        own_mcid: None,
        bdc_seq: 0,
    });

    // Push context without ActualText
    extractor.marked_content_stack.push(MarkedContentContext {
        pagination_by_position: false,
        artifact_type: None,
        tag: "Span".to_string(),
        is_artifact: false,
        actual_text: None,
        expansion: None,
        is_excluded_layer: false,
        actual_text_emitted: false,
        own_mcid: None,
        bdc_seq: 0,
    });

    // Should find the ActualText from outer context
    let result = extractor.get_current_actual_text();
    assert_eq!(result.as_deref(), Some("replacement text"));
}

#[test]
fn test_get_current_actual_text_returns_none_when_empty() {
    // Verify get_current_actual_text returns None when no ActualText
    let extractor = TextExtractor::new();

    let result = extractor.get_current_actual_text();
    assert_eq!(result, None);
}

// ============================================================================
// PHASE 2.5: Profile-Based Space Insertion Tests (TDD)
// ============================================================================
//
// Tests for document-type-specific extraction profiles.
// These tests define expected behavior BEFORE implementation.
// Once these tests pass, the profile integration is complete.
//
// Key Scenarios:
// 1. Academic papers: Tighter spacing, aggressive space insertion
// 2. Policy documents: Justified text, conservative spacing
// 3. Forms: Structured fields with precise boundaries
// 4. Default/Conservative: Backward-compatible behavior

#[cfg(test)]
#[path = "_tests/text__profile_based_space_tests.rs"]
mod profile_based_space_tests;

#[cfg(test)]
#[path = "_tests/text__ext_gstate_font_tests.rs"]
mod ext_gstate_font_tests;

/// Spans grouped by font size, each group ordered by baseline, for the
/// superscript pass's base search (see `snap_superscript_baselines`).
struct SizeGroups {
    /// Group key (a quarter apart on a log scale) to its largest size, its
    /// members' baselines ascending and the members, by rank in the
    /// page-wide baseline order.
    groups: std::collections::BTreeMap<i32, (f32, Vec<f32>, Vec<(usize, usize)>)>,
    /// Members whose size is not a number: every base gate passes them, so
    /// they are searched for every run, over the page-wide window.
    sizeless: (Vec<f32>, Vec<(usize, usize)>),
    /// Members of size zero or less: no base of a run of a size, but a run
    /// whose size is not a number compares with none of them either.
    nonpositive: (Vec<f32>, Vec<(usize, usize)>),
}

impl SizeGroups {
    const RATIO: f32 = 1.25;

    fn key(size: f32) -> i32 {
        // `as` saturates: an infinite size is the top group.
        (size.ln() / Self::RATIO.ln()).floor() as i32
    }

    /// `order` is the page-wide baseline order; `at` gives a span's baseline
    /// and size.
    fn new(order: &[usize], at: impl Fn(usize) -> (f32, f32)) -> Self {
        let mut groups: std::collections::BTreeMap<i32, (f32, Vec<f32>, Vec<(usize, usize)>)> =
            std::collections::BTreeMap::new();
        let mut sizeless = (Vec::new(), Vec::new());
        let mut nonpositive = (Vec::new(), Vec::new());
        for (rank, &k) in order.iter().enumerate() {
            let (y, size) = at(k);
            if size.is_nan() {
                sizeless.0.push(y);
                sizeless.1.push((rank, k));
                continue;
            }
            if size <= 0.0 {
                nonpositive.0.push(y);
                nonpositive.1.push((rank, k));
                continue;
            }
            let g = groups
                .entry(Self::key(size))
                .or_insert((size, Vec::new(), Vec::new()));
            g.0 = g.0.max(size);
            g.1.push(y);
            g.2.push((rank, k));
        }
        Self {
            groups,
            sizeless,
            nonpositive,
        }
    }

    /// Into `out`, in page-wide order: the spans larger than `above` (a
    /// superset; the caller's gates decide) whose baseline lies within
    /// `reach_em` of their own group's largest em below `y`, or, for spans
    /// of no size, within `page_reach` below it.
    fn window(&self, above: f32, y: f32, reach_em: f32, page_reach: f32, out: &mut Vec<usize>) {
        let mut hits: Vec<(usize, usize)> = Vec::new();
        let mut take = |ys: &[f32], members: &[(usize, usize)], reach: f32| {
            let lo = ys.partition_point(|&b| b < y - reach);
            let hi = ys.partition_point(|&b| b <= y).max(lo);
            hits.extend_from_slice(&members[lo..hi]);
        };
        take(&self.sizeless.0, &self.sizeless.1, page_reach);
        if above.is_nan() {
            take(&self.nonpositive.0, &self.nonpositive.1, page_reach);
        }
        // The group holding `above` may hold larger sizes too; one group
        // lower again absorbs rounding in the key.
        let from = if above.is_nan() {
            i32::MIN
        } else {
            Self::key(above).saturating_sub(1)
        };
        for (_, (largest, ys, members)) in self.groups.range(from..) {
            // No member of a group whose largest size is not above `above`
            // passes the size gate.
            // A run whose size is not a number compares with none, and so
            // passes the gate for every base.
            if above.is_nan() || *largest > above {
                take(ys, members, largest * reach_em);
            }
        }
        hits.sort_unstable();
        out.clear();
        out.extend(hits.into_iter().map(|(_, k)| k));
    }

    /// As [`Self::window`], over `y`: the spans of a size larger than `above`
    /// whose baseline lies over `y`, within `reach_em` of their own group's
    /// largest em and no further than `at_most`.
    fn window_over(&self, above: f32, y: f32, reach_em: f32, at_most: f32, out: &mut Vec<usize>) {
        out.clear();
        if above.is_nan() {
            return;
        }
        let mut hits: Vec<(usize, usize)> = Vec::new();
        for (_, (largest, ys, members)) in self.groups.range(Self::key(above).saturating_sub(1)..) {
            if *largest > above {
                let lo = ys.partition_point(|&b| b <= y);
                let hi = ys
                    .partition_point(|&b| b <= y + (largest * reach_em).min(at_most))
                    .max(lo);
                hits.extend_from_slice(&members[lo..hi]);
            }
        }
        hits.sort_unstable();
        out.extend(hits.into_iter().map(|(_, k)| k));
    }
}

#[cfg(test)]
#[path = "_tests/text__size_group_tests.rs"]
mod size_group_tests;

#[cfg(test)]
#[path = "_tests/text__clip_bound_tests.rs"]
mod clip_bound_tests;
