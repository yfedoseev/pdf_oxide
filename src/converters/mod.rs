//! Format converters for PDF documents.
//!
//! This module provides functionality to convert PDF pages to different formats:
//! - **Markdown**: Semantic text with headings, paragraphs, and images
//! - **HTML**: Both semantic and layout-preserved modes
//! - **Plain text**: Simple text extraction
//!
//! # Examples
//!
//! ```no_run
//! use pdf_oxide::PdfDocument;
//! use pdf_oxide::converters::ConversionOptions;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut doc = PdfDocument::open("paper.pdf")?;
//!
//! // Convert to Markdown with heading detection
//! let options = ConversionOptions {
//!     detect_headings: true,
//!     ..Default::default()
//! };
//! let markdown = doc.to_markdown(0, &options)?;
//!
//! // Convert to semantic HTML
//! let html = doc.to_html(0, &options)?;
//!
//! // Convert to layout-preserved HTML
//! let layout_options = ConversionOptions {
//!     preserve_layout: true,
//!     ..Default::default()
//! };
//! let layout_html = doc.to_html(0, &layout_options)?;
//! # Ok(())
//! # }
//! ```

#[cfg(feature = "office")]
pub mod docx_layout;
pub mod form_xobject_finder;
pub mod formula_renderer;
pub mod html;
#[cfg(feature = "office")]
pub(crate) mod layout_lines;
// The deprecated converter reads deprecated helpers (kept until 0.4.0).
#[allow(deprecated)]
pub mod markdown;
#[cfg(feature = "office")]
pub mod music_region_finder;
#[cfg(feature = "office")]
pub mod office;
pub mod options_json;
#[cfg(feature = "office")]
pub mod pdf_to_ir;
#[cfg(feature = "office")]
pub mod pptx_layout;
// Defines a deprecated type (kept until 0.4.0); its own uses are allowed.
#[allow(deprecated)]
pub mod table_formatter;
pub mod text_post_processor;
pub mod whitespace;
#[cfg(feature = "office")]
pub mod xlsx_layout;

// Re-export main types
#[allow(deprecated)]
pub use formula_renderer::{FormulaRenderer, RenderedFormula};
#[allow(deprecated)]
pub use html::HtmlConverter;
#[allow(deprecated)]
pub use markdown::MarkdownConverter;
#[cfg(feature = "office")]
pub use office::{Margins, OfficeConfig, OfficeConverter};
#[cfg(feature = "office")]
pub use pdf_to_ir::PdfToIrOptions;
#[allow(deprecated)]
pub use table_formatter::MarkdownTableFormatter;
pub use text_post_processor::TextPostProcessor;
pub use whitespace::{cleanup_markdown, normalize_whitespace, remove_page_artifacts};

// Re-export BoldMarkerBehavior from pipeline config (single source of truth)
pub use crate::pipeline::config::BoldMarkerBehavior;

/// Configuration for table formatting in markdown.
///
/// All formatting parameters are configurable with no magic numbers.
#[derive(Debug, Clone)]
pub struct TableFormatConfig {
    /// Include markdown table header separator (default: true)
    pub include_header_separator: bool,
    /// Spaces around cell content (default: 1)
    pub cell_padding: usize,
    /// Minimum column width in characters (default: 3)
    pub min_column_width: usize,
    /// Merge adjacent empty cells (default: true)
    pub merge_adjacent_empty_cells: bool,
    /// Preserve bold/italic formatting in cells (default: true)
    pub preserve_cell_formatting: bool,
    /// Text to use for empty cells (default: "-")
    pub empty_cell_text: String,
}

impl TableFormatConfig {
    /// Create a standard markdown table configuration.
    pub fn default() -> Self {
        Self {
            include_header_separator: true,
            cell_padding: 1,
            min_column_width: 3,
            merge_adjacent_empty_cells: true,
            preserve_cell_formatting: true,
            empty_cell_text: "-".to_string(),
        }
    }

    /// Create a compact markdown table configuration.
    pub fn compact() -> Self {
        Self {
            include_header_separator: true,
            cell_padding: 0,
            min_column_width: 1,
            merge_adjacent_empty_cells: true,
            preserve_cell_formatting: false,
            empty_cell_text: String::new(),
        }
    }

    /// Create a detailed markdown table configuration.
    pub fn detailed() -> Self {
        Self {
            include_header_separator: true,
            cell_padding: 2,
            min_column_width: 5,
            merge_adjacent_empty_cells: false,
            preserve_cell_formatting: true,
            empty_cell_text: "—".to_string(),
        }
    }

    /// Create a custom markdown table configuration.
    pub fn custom() -> Self {
        Self::default()
    }

    /// Set cell padding (builder pattern).
    pub fn with_cell_padding(mut self, padding: usize) -> Self {
        self.cell_padding = padding;
        self
    }

    /// Set minimum column width (builder pattern).
    pub fn with_min_column_width(mut self, width: usize) -> Self {
        self.min_column_width = width;
        self
    }

    /// Set empty cell text (builder pattern).
    pub fn with_empty_cell_text(mut self, text: &str) -> Self {
        self.empty_cell_text = text.to_string();
        self
    }
}

impl Default for TableFormatConfig {
    fn default() -> Self {
        TableFormatConfig::default()
    }
}

/// Which tables the Markdown and HTML converters look for on a page.
///
/// A table is found from a tagged PDF's structure tree (ISO 32000-1:2008
/// §14.8.4.3), from the rules drawn around and between its cells (§8.5), or
/// from the alignment of its words alone. The last is the costly search: it
/// assembles the page's words a second time and clusters them into rows and
/// columns. A page whose words cannot form a grid — no two lines with words
/// set apart from their neighbours and aligned with each other — is not
/// searched in any mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TableMode {
    /// No tables: every run is read as flow text.
    Off,
    /// Tagged tables and tables bounded by drawn rules only. A page whose
    /// rules cannot bound a table assembles no words for table detection,
    /// as [`crate::document::PdfDocument::extract_text`] does.
    RuledOnly,
    /// Tagged and ruled tables, and grids of aligned text drawn without
    /// rules. The default for Markdown and HTML.
    #[default]
    Full,
}

impl TableMode {
    /// The mode's name as the bindings spell it: `off`, `ruled-only` or `full`.
    pub fn as_str(&self) -> &'static str {
        match self {
            TableMode::Off => "off",
            TableMode::RuledOnly => "ruled-only",
            TableMode::Full => "full",
        }
    }
}

impl std::fmt::Display for TableMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for TableMode {
    type Err = crate::error::Error;

    /// Exactly `off`, `ruled-only` or `full`; any other text is an error.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "off" => Ok(TableMode::Off),
            "ruled-only" => Ok(TableMode::RuledOnly),
            "full" => Ok(TableMode::Full),
            other => Err(crate::error::Error::InvalidOperation(format!(
                "unknown table mode {other:?}: expected \"off\", \"ruled-only\" or \"full\""
            ))),
        }
    }
}

/// Options for converting PDF pages to different formats.
///
/// These options control how the conversion is performed, including
/// layout preservation, heading detection, image handling, etc.
///
/// # Examples
///
/// ```
/// use pdf_oxide::converters::{BoldMarkerBehavior, ConversionOptions, ReadingOrderMode};
///
/// // Default options
/// let opts = ConversionOptions::default();
///
/// // Custom options
/// let opts = ConversionOptions {
///     preserve_layout: true,
///     detect_headings: false,
///     extract_tables: false,
///     include_images: false,
///     image_output_dir: Some("images/".to_string()),
///     reading_order_mode: ReadingOrderMode::ColumnAware,
///     bold_marker_behavior: BoldMarkerBehavior::Conservative,
///     table_detection_config: None,
///     ..Default::default()
/// };
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ConversionOptions {
    /// Preserve exact layout with CSS positioning (HTML only).
    ///
    /// When true, generates HTML with absolute positioning to match the PDF layout.
    /// When false, generates semantic HTML with natural flow.
    pub preserve_layout: bool,

    /// Automatically detect headings based on font size and weight.
    ///
    /// When true, uses font clustering to identify heading levels (H1, H2, H3).
    /// When false, treats all text as paragraphs.
    pub detect_headings: bool,

    /// Extract tables from the document.
    ///
    /// `false` is [`TableMode::Off`] whatever [`Self::table_mode`] says.
    pub extract_tables: bool,

    /// Which tables Markdown and HTML look for when [`Self::extract_tables`]
    /// is on. Default [`TableMode::Full`]; [`TableMode::RuledOnly`] skips the
    /// word-level search for tables drawn without rules, and is how plain
    /// text reads tables in every mode but [`TableMode::Off`].
    pub table_mode: TableMode,

    /// Include images in the output.
    ///
    /// When true, images are included as Markdown image syntax or HTML img tags.
    /// When false (default), images are omitted from the output.
    ///
    /// Defaults to `false` to keep output compact. Base64-embedded images can
    /// add hundreds of KB per page (e.g., 360 KB for a single-page invoice).
    /// Set to `true` when image content is needed.
    pub include_images: bool,

    /// Directory path for saving extracted images.
    ///
    /// If None, images are referenced but not saved.
    /// If Some(path), images are saved to the specified directory.
    pub image_output_dir: Option<String>,

    /// Embed images as base64 data URIs in output.
    ///
    /// When true (default), images are embedded directly as base64 data URIs.
    /// This creates self-contained files that don't require external image files.
    /// Works in HTML and Markdown (Obsidian, Typora, VS Code, Jupyter support base64).
    ///
    /// When false, images are saved to `image_output_dir` and referenced by path.
    /// Note: GitHub/GitLab Markdown renderers block base64 images for security.
    pub embed_images: bool,

    /// Strip repeated running headers/footers from untagged documents (WS2.6).
    ///
    /// When true, a cross-page pass finds top/bottom-band text lines that
    /// recur on a majority of pages (page numbers ignored) and drops them from
    /// the output — the geometric counterpart to the `/Artifact`-tag filtering
    /// that already handles tagged PDFs. Off by default (behaviour change).
    pub strip_running_headers_footers: bool,

    /// Reading order determination mode.
    ///
    /// Controls how text blocks are ordered in the output.
    pub reading_order_mode: ReadingOrderMode,

    /// Control how bold markers are applied in markdown conversion.
    ///
    /// Determines whether bold formatting markers are applied to whitespace-only
    /// content (Aggressive) or only to content-bearing text (Conservative).
    /// See BoldMarkerBehavior for details.
    pub bold_marker_behavior: BoldMarkerBehavior,

    /// Configuration for spatial table detection.
    ///
    /// If None, uses default configuration.
    /// Only applies when extract_tables = true.
    pub table_detection_config: Option<crate::structure::TableDetectionConfig>,

    /// Never read: no converter renders formulas as images. Deprecated.
    #[deprecated(
        since = "0.3.79",
        note = "never read by any converter. Removed in 0.4.0"
    )]
    pub render_formulas: bool,

    /// Never read. Deprecated with `render_formulas`.
    #[deprecated(
        since = "0.3.79",
        note = "never read by any converter. Removed in 0.4.0"
    )]
    pub page_images: Option<Vec<std::path::PathBuf>>,

    /// Never read. Deprecated with `render_formulas`.
    #[deprecated(
        since = "0.3.79",
        note = "never read by any converter. Removed in 0.4.0"
    )]
    pub page_dimensions: Option<(f32, f32)>,

    /// Include form field values inline in output.
    ///
    /// When true (default), form field values (text fields, checkboxes, choice fields)
    /// are converted to TextSpans at their spatial positions and merged with page content.
    /// This makes field values appear where they visually belong on the page.
    ///
    /// When false, form field values are omitted from output.
    pub include_form_fields: bool,

    /// Maximum image size (in pixels) to embed in output.
    ///
    /// Images exceeding this pixel count (width × height) are skipped when embedding
    /// as base64 data URIs or saving to files. This prevents oversized full-page scans
    /// from bloating output with hundreds of KB of encoded data per page.
    ///
    /// Common reference sizes:
    /// - A4 @ 150 DPI: ~1240 × 1754 = 2.2 MP
    /// - A4 @ 300 DPI: ~2480 × 3508 = 8.7 MP
    /// - A4 @ 600 DPI: ~4960 × 7016 = 34.8 MP
    ///
    /// Default: 16,000,000 (16 MP) — covers A4 at 300 DPI with margin.
    /// Set to `u64::MAX` to disable the limit entirely.
    /// Set to `0` to skip all images.
    pub max_image_pixels: Option<u64>,

    /// Rectangular regions to exclude from text extraction.
    ///
    /// Spans whose bounding boxes match any region under `exclude_regions_mode`
    /// are dropped before the text-assembly pipeline runs. Use this to strip
    /// figure captions, sidebars, or any other spatially-identified region from
    /// the extracted text stream.
    ///
    /// For Tagged PDFs the extractor already honours `/Artifact` marked-content
    /// sequences (PDF spec ISO 32000-1 §14.8.2.2). This field provides the same
    /// capability for untagged PDFs where spatial coordinates are the only way
    /// to identify non-body regions.
    ///
    /// Note: exclusion is unconditional — a span inside a region is dropped
    /// regardless of its structure-tree role. For `MinOverlap(t)`, `t` is the
    /// fraction of the *span's* area that must overlap the excluded region.
    ///
    /// Default: empty (no regions excluded).
    pub exclude_regions: Vec<crate::geometry::Rect>,

    /// Overlap rule used when matching spans against `exclude_regions`.
    ///
    /// Default: [`crate::layout::RectFilterMode::Intersects`] — drops any span with any overlap.
    pub exclude_regions_mode: crate::layout::RectFilterMode,

    /// Restrict text extraction to a single rectangular region.
    ///
    /// When `Some((rect, mode))`, only spans that match `rect` under `mode`
    /// are kept before the text-assembly pipeline runs. This powers
    /// [`crate::document::PdfDocument::extract_text_in_rect`] so it produces fully-assembled
    /// output (line breaks, tables, reading order) rather than a flat word
    /// stream.
    ///
    /// Applied after `exclude_regions` so exclusions take precedence.
    ///
    /// Default: `None` (all spans kept).
    pub include_region: Option<(crate::geometry::Rect, crate::layout::RectFilterMode)>,

    /// Expand Unicode ligature characters to their component letters.
    ///
    /// When `true`, ligature characters from the Latin Alphabetic Presentation
    /// Forms block (U+FB00–U+FB06) are expanded to their ASCII equivalents:
    /// `ﬁ`→`fi`, `ﬂ`→`fl`, `ﬀ`→`ff`, `ﬃ`→`ffi`, `ﬄ`→`ffl`, `ﬅ`→`st`, `ﬆ`→`st`.
    ///
    /// When `false` (default), these characters are preserved exactly as the
    /// font's ToUnicode map produced them. Ground-truth corpora for PDF quality
    /// testing usually preserve ligatures, so the default avoids Jaccard penalty.
    ///
    /// Default: `false`.
    pub expand_ligatures: bool,

    /// No longer read. A page with no extractable text now extracts as
    /// nothing, and the reason is reported as a diagnostic instead.
    ///
    /// This emitted an English sentence into the extracted markdown saying the
    /// page was a scan and OCR would recover it. A consumer cannot tell such a
    /// sentence from text the page actually contains, so it is indexed,
    /// embedded and searched as though the document said it. No reference
    /// extractor behaves that way.
    ///
    /// The flag was never a way out of it. Every binding, the CLI and the MCP
    /// server build [`ConversionOptions`] from [`Default`] and cannot reach
    /// this field, so for every surface but the Rust API the marker was not a
    /// default but the only behaviour.
    ///
    /// Read the reason from `PdfDocument::structured_warnings()` — category
    /// `no_text_layer`, carrying the page index — or from
    /// `classify_document().pages_needing_ocr`.
    #[deprecated(
        since = "0.3.78",
        note = "no longer read; a page with no text extracts as nothing and the reason \
                is reported via structured_warnings() with category no_text_layer"
    )]
    pub annotate_skipped_pages: bool,

    /// Include spans tagged `/Artifact` (running headers/footers, page
    /// numbers, watermarks; ISO 32000-1:2008 §14.8.2.2.1) in the output.
    ///
    /// Default **`true`** for backward compatibility with pre-0.3.42
    /// behavior — the same rationale already shipped on
    /// [`crate::document::PdfDocument::extract_words_with_thresholds`] /
    /// `extract_text_lines`: flipping the default would surface as a
    /// content regression on PDFs whose running-artifact heuristic
    /// over-triggers on real content (e.g. a repeated footer that carries
    /// a section identifier, not just decoration). Set `false` to get the
    /// spec-correct behavior (artifact-tagged spans excluded).
    pub include_artifacts: bool,
}

impl Default for ConversionOptions {
    /// Create default conversion options.
    ///
    /// Defaults:
    /// - preserve_layout: false (semantic mode)
    /// - detect_headings: true (enabled for proper markdown output)
    /// - extract_tables: true
    /// - table_mode: Full
    /// - include_images: false (opt-in to avoid output bloat from base64 images)
    /// - image_output_dir: None
    /// - embed_images: true (base64 for HTML, when include_images is enabled)
    /// - reading_order_mode: StructureTreeFirst (PDF-spec-compliant for Tagged PDFs, falls back to XY-Cut for untagged)
    /// - bold_marker_behavior: Conservative (no bold markers for whitespace-only content)
    /// - table_detection_config: None (uses defaults when table detection is enabled)
    /// - render_formulas, page_images, page_dimensions: deprecated, never read
    /// - include_form_fields: true
    /// - max_image_pixels: None (uses default 16 MP)
    #[allow(deprecated)]
    fn default() -> Self {
        Self {
            preserve_layout: false,
            detect_headings: true,
            extract_tables: true,
            table_mode: TableMode::Full,
            include_images: false,
            image_output_dir: None,
            embed_images: true,
            strip_running_headers_footers: false,
            reading_order_mode: ReadingOrderMode::StructureTreeFirst { mcid_order: vec![] },
            bold_marker_behavior: BoldMarkerBehavior::Conservative,
            table_detection_config: None,
            render_formulas: false,
            page_images: None,
            page_dimensions: None,
            include_form_fields: true,
            max_image_pixels: None,
            exclude_regions: Vec::new(),
            exclude_regions_mode: crate::layout::RectFilterMode::Intersects,
            include_region: None,
            expand_ligatures: false,
            #[allow(deprecated)]
            annotate_skipped_pages: false,
            include_artifacts: true,
        }
    }
}

impl ConversionOptions {
    /// The table mode in force: [`TableMode::Off`] when
    /// [`Self::extract_tables`] is off, otherwise [`Self::table_mode`].
    pub fn effective_table_mode(&self) -> TableMode {
        if self.extract_tables {
            self.table_mode
        } else {
            TableMode::Off
        }
    }

    /// The options with [`Self::table_mode`] set to `mode`.
    ///
    /// ```
    /// use pdf_oxide::converters::{ConversionOptions, TableMode};
    ///
    /// let opts = ConversionOptions::default().with_table_mode(TableMode::RuledOnly);
    /// assert_eq!(opts.effective_table_mode(), TableMode::RuledOnly);
    /// ```
    pub fn with_table_mode(mut self, mode: TableMode) -> Self {
        self.table_mode = mode;
        self
    }

    /// Enable table detection with custom configuration.
    ///
    /// Sets extract_tables = true and uses the provided configuration.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::converters::ConversionOptions;
    /// use pdf_oxide::structure::TableDetectionConfig;
    ///
    /// let config = TableDetectionConfig::strict();
    /// let opts = ConversionOptions::default().with_table_detection(config);
    ///
    /// assert!(opts.extract_tables);
    /// assert!(opts.table_detection_config.is_some());
    /// ```
    pub fn with_table_detection(mut self, config: crate::structure::TableDetectionConfig) -> Self {
        self.extract_tables = true;
        self.table_detection_config = Some(config);
        self
    }

    /// Enable table detection with default configuration.
    ///
    /// Sets extract_tables = true and table_detection_config = None,
    /// which will use the default TableDetectionConfig when detection runs.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::converters::ConversionOptions;
    ///
    /// let opts = ConversionOptions::default().with_default_table_detection();
    ///
    /// assert!(opts.extract_tables);
    /// assert!(opts.table_detection_config.is_none());
    /// ```
    pub fn with_default_table_detection(mut self) -> Self {
        self.extract_tables = true;
        self.table_detection_config = None;
        self
    }
}

/// Reading order determination mode for text blocks.
///
/// Determines how text blocks are ordered when converting to output formats.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadingOrderMode {
    /// Simple top-to-bottom, left-to-right ordering.
    ///
    /// Sorts all blocks by Y coordinate (top to bottom), then by X coordinate (left to right).
    /// This works well for single-column documents.
    TopToBottomLeftToRight,

    /// Column-aware reading order.
    ///
    /// Uses the XY-Cut algorithm to detect columns and determines proper reading order
    /// across multiple columns. This works better for multi-column documents.
    ColumnAware,

    /// Structure tree first, with fallback to column-aware.
    ///
    /// For Tagged PDFs: Uses the PDF logical structure tree (ISO 32000-1:2008 Section 14.7)
    /// to determine reading order via Marked Content IDs (MCIDs). This is the PDF-spec-compliant
    /// approach and provides perfect reading order for Tagged PDFs.
    ///
    /// For Untagged PDFs: Falls back to ColumnAware (XY-Cut algorithm).
    ///
    /// This mode requires passing MCID reading order through ConversionOptions.mcid_order.
    StructureTreeFirst {
        /// Reading order as a sequence of MCIDs from structure tree traversal.
        /// If empty, falls back to ColumnAware mode.
        mcid_order: Vec<u32>,
    },
}

/// Merge consecutive spans that are the two halves of a word hyphenated at a line
/// end (`["captur-", "ing"]` becomes `"capturing"`), for the Office layout writers.
///
/// A span is joined to the next only when all of these hold, so a hyphen that is
/// content (`1-`, `--`, `α-`) or two cells that merely sit side by side are left
/// alone:
/// - the span ends in a hyphen set after a letter, and the next begins with a
///   character that continues a wrapped word, both of one script
///   ([`crate::pipeline::converters::wraps_one_word`]);
/// - the next sits on a different baseline (a wrap goes to the line below);
/// - the two are set at about the same size (within 15 %).
///
/// The text is joined without the hyphen and the box is the union of the two. A
/// merged span stays the accumulator, so a word wrapped across three lines is
/// one span. Each span is visited once.
#[cfg(feature = "office")]
pub(crate) fn merge_hyphenated_spans(spans: &mut Vec<crate::layout::text_block::TextSpan>) {
    use crate::layout::text_block::TextSpan;
    if spans.len() < 2 {
        return;
    }
    let mut out: Vec<TextSpan> = Vec::with_capacity(spans.len());
    let mut iter = std::mem::take(spans).into_iter();
    let mut cur = iter.next().expect("len >= 2 checked above");
    for next in iter {
        let merge = {
            let head = cur.text.trim_end();
            let before = head.strip_suffix('-').and_then(|h| h.chars().next_back());
            let after = next.text.trim_start().chars().next();
            let joins_a_word = matches!(
                (before, after),
                (Some(b), Some(a)) if crate::pipeline::converters::wraps_one_word(b, a)
            );
            let cur_cy = cur.bbox.y + cur.bbox.height * 0.5;
            let next_cy = next.bbox.y + next.bbox.height * 0.5;
            let line_h = cur.font_size.max(next.font_size).max(1.0);
            let new_line = (cur_cy - next_cy).abs() > line_h * 0.5;
            let similar_size = (cur.font_size - next.font_size).abs() <= 0.15 * line_h;
            joins_a_word && new_line && similar_size
        };
        if merge {
            let mut text = cur.text.trim_end().to_string();
            text.pop(); // the hyphen
            text.push_str(next.text.trim_start());
            cur.text = text;
            let min_x = cur.bbox.x.min(next.bbox.x);
            let min_y = cur.bbox.y.min(next.bbox.y);
            let max_x = (cur.bbox.x + cur.bbox.width).max(next.bbox.x + next.bbox.width);
            let max_y = (cur.bbox.y + cur.bbox.height).max(next.bbox.y + next.bbox.height);
            cur.bbox = crate::geometry::Rect::new(min_x, min_y, max_x - min_x, max_y - min_y);
        } else {
            out.push(cur);
            cur = next;
        }
    }
    out.push(cur);
    *spans = out;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A table mode is named exactly: `off`, `ruled-only` or `full`. Any
    /// other spelling is an error, as the bindings document.
    #[test]
    fn test_a_table_mode_is_named_exactly() {
        assert_eq!("off".parse::<TableMode>().unwrap(), TableMode::Off);
        assert_eq!("ruled-only".parse::<TableMode>().unwrap(), TableMode::RuledOnly);
        assert_eq!("full".parse::<TableMode>().unwrap(), TableMode::Full);
        for other in ["Full", " full", "ruled_only", "RULED-ONLY", ""] {
            assert!(other.parse::<TableMode>().is_err(), "{other:?} is no table mode");
        }
    }

    #[test]
    fn test_conversion_options_default() {
        let opts = ConversionOptions::default();
        assert!(!opts.preserve_layout);
        assert!(opts.detect_headings);
        assert!(opts.extract_tables);
        assert!(!opts.include_images);
        assert_eq!(opts.image_output_dir, None);
        assert!(opts.embed_images);
        assert_eq!(
            opts.reading_order_mode,
            ReadingOrderMode::StructureTreeFirst { mcid_order: vec![] }
        );
    }

    #[test]
    fn test_conversion_options_embed_images() {
        // Default: embed_images = true
        let opts = ConversionOptions::default();
        assert!(opts.embed_images);

        // Custom: embed_images = false
        let opts = ConversionOptions {
            embed_images: false,
            image_output_dir: Some("images/".to_string()),
            ..Default::default()
        };
        assert!(!opts.embed_images);
        assert_eq!(opts.image_output_dir, Some("images/".to_string()));
    }

    #[test]
    fn test_conversion_options_custom() {
        let opts = ConversionOptions {
            preserve_layout: true,
            detect_headings: false,
            extract_tables: false,
            include_images: false,
            image_output_dir: Some("output/".to_string()),
            reading_order_mode: ReadingOrderMode::ColumnAware,
            bold_marker_behavior: BoldMarkerBehavior::Aggressive,
            table_detection_config: None,
            ..Default::default()
        };

        assert!(opts.preserve_layout);
        assert!(!opts.detect_headings);
        assert!(!opts.include_images);
        assert_eq!(opts.image_output_dir, Some("output/".to_string()));
        assert_eq!(opts.reading_order_mode, ReadingOrderMode::ColumnAware);
        assert_eq!(opts.bold_marker_behavior, BoldMarkerBehavior::Aggressive);
        assert!(opts.table_detection_config.is_none());
    }

    #[test]
    fn test_reading_order_mode_equality() {
        assert_eq!(
            ReadingOrderMode::TopToBottomLeftToRight,
            ReadingOrderMode::TopToBottomLeftToRight
        );
        assert_ne!(ReadingOrderMode::TopToBottomLeftToRight, ReadingOrderMode::ColumnAware);
    }

    #[test]
    fn test_conversion_options_clone() {
        let opts1 = ConversionOptions::default();
        let opts2 = opts1.clone();
        assert_eq!(opts1, opts2);
    }

    #[test]
    fn test_conversion_options_debug() {
        let opts = ConversionOptions::default();
        let debug_str = format!("{:?}", opts);
        assert!(debug_str.contains("ConversionOptions"));
    }

    #[test]
    fn test_bold_marker_behavior_default() {
        assert_eq!(BoldMarkerBehavior::default(), BoldMarkerBehavior::Conservative);
    }

    #[test]
    fn test_bold_marker_behavior_equality() {
        assert_eq!(BoldMarkerBehavior::Conservative, BoldMarkerBehavior::Conservative);
        assert_eq!(BoldMarkerBehavior::Aggressive, BoldMarkerBehavior::Aggressive);
        assert_ne!(BoldMarkerBehavior::Conservative, BoldMarkerBehavior::Aggressive);
    }

    #[test]
    fn test_bold_marker_behavior_copy_clone() {
        let behavior = BoldMarkerBehavior::Aggressive;
        let copied = behavior;
        assert_eq!(behavior, copied);
    }

    #[test]
    fn test_with_default_table_detection() {
        let opts = ConversionOptions::default().with_default_table_detection();
        assert!(opts.extract_tables);
        assert!(opts.table_detection_config.is_none());
    }

    #[test]
    fn test_with_table_detection() {
        let config = crate::structure::TableDetectionConfig::strict();
        let opts = ConversionOptions::default().with_table_detection(config);
        assert!(opts.extract_tables);
        assert!(opts.table_detection_config.is_some());
        let cfg = opts.table_detection_config.unwrap();
        assert_eq!(cfg.min_table_columns, 3);
        assert_eq!(cfg.column_tolerance, 2.0);
    }

    #[test]
    fn test_conversion_options_default_table_config() {
        let opts = ConversionOptions::default();
        // In v0.3.16, table extraction is enabled by default
        assert!(opts.extract_tables);
        // But detection config remains None (uses internal defaults) unless customized
        assert!(opts.table_detection_config.is_none());
    }

    #[test]
    fn test_include_images_default_false() {
        // Default should NOT include images to avoid output bloat from base64 embedding.
        // Users must explicitly opt in with include_images: true.
        let opts = ConversionOptions::default();
        assert!(
            !opts.include_images,
            "include_images should default to false to prevent bloated output"
        );
    }

    #[cfg(feature = "office")]
    #[test]
    fn test_include_images_opt_in() {
        // When explicitly enabled, include_images should be true.
        let opts = ConversionOptions {
            include_images: true,
            ..Default::default()
        };
        assert!(opts.include_images);
        // embed_images should still default to true (base64 when images are included)
        assert!(opts.embed_images);
    }

    fn span(text: &str, x: f32, y: f32, w: f32, size: f32) -> crate::layout::text_block::TextSpan {
        crate::layout::text_block::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, y, w, size),
            font_size: size,
            ..Default::default()
        }
    }

    #[cfg(feature = "office")]
    fn merged(mut spans: Vec<crate::layout::text_block::TextSpan>) -> Vec<String> {
        merge_hyphenated_spans(&mut spans);
        spans.into_iter().map(|s| s.text).collect()
    }

    #[cfg(feature = "office")]
    #[test]
    fn test_a_word_wrapped_over_two_lines_is_one_span_with_the_union_box() {
        let mut spans = vec![
            span("a word captur-", 72.0, 700.0, 100.0, 10.0),
            span("ing the idea", 72.0, 688.0, 60.0, 10.0),
        ];
        merge_hyphenated_spans(&mut spans);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].text, "a word capturing the idea");
        let b = spans[0].bbox;
        assert_eq!((b.x, b.y, b.width, b.height), (72.0, 688.0, 100.0, 22.0));
    }

    #[cfg(feature = "office")]
    #[test]
    fn test_a_word_wrapped_over_three_lines_is_one_span() {
        let spans = vec![
            span("inter-", 72.0, 700.0, 30.0, 10.0),
            span("nation-", 72.0, 688.0, 36.0, 10.0),
            span("alise", 72.0, 676.0, 28.0, 10.0),
        ];
        assert_eq!(merged(spans), vec!["internationalise".to_string()]);
    }

    #[cfg(feature = "office")]
    #[test]
    fn test_two_spans_on_one_line_are_not_a_wrapped_word() {
        // Two cells side by side: the second does not wrap from the first.
        let spans = vec![
            span("x-", 72.0, 700.0, 10.0, 10.0),
            span("y", 90.0, 700.0, 6.0, 10.0),
        ];
        assert_eq!(merged(spans), vec!["x-".to_string(), "y".to_string()]);
    }

    #[cfg(feature = "office")]
    #[test]
    fn test_a_hyphen_that_is_content_is_kept() {
        // After a digit or a hyphen, and a lone hyphen: nothing was hyphenated.
        for first in ["1-", "--", "-"] {
            let spans = vec![
                span(first, 72.0, 700.0, 20.0, 10.0),
                span("ing", 72.0, 688.0, 20.0, 10.0),
            ];
            assert_eq!(merged(spans).len(), 2, "{first:?} is not a word division");
        }
    }

    #[cfg(feature = "office")]
    #[test]
    fn test_a_capital_after_the_hyphen_keeps_the_break() {
        let spans = vec![
            span("Jean-", 72.0, 700.0, 30.0, 10.0),
            span("Pierre", 72.0, 688.0, 30.0, 10.0),
        ];
        assert_eq!(merged(spans), vec!["Jean-".to_string(), "Pierre".to_string()]);
    }

    #[cfg(feature = "office")]
    #[test]
    fn test_a_different_size_keeps_the_break() {
        let spans = vec![
            span("Heading-", 72.0, 700.0, 60.0, 24.0),
            span("body text follows", 72.0, 680.0, 90.0, 10.0),
        ];
        assert_eq!(merged(spans).len(), 2);
    }

    #[cfg(feature = "office")]
    #[test]
    fn test_a_prefix_in_another_script_keeps_its_hyphen() {
        let spans = vec![
            span("\u{3b1}-", 72.0, 700.0, 12.0, 10.0),
            span("synuclein", 72.0, 688.0, 40.0, 10.0),
        ];
        assert_eq!(merged(spans).len(), 2);
    }

    #[cfg(feature = "office")]
    #[test]
    fn test_one_or_no_span_is_returned_unchanged() {
        assert_eq!(merged(vec![]).len(), 0);
        assert_eq!(merged(vec![span("only-", 0.0, 0.0, 10.0, 10.0)]), vec!["only-".to_string()]);
    }
}
