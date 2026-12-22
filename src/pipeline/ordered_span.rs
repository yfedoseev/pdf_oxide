//! Ordered text spans for output conversion.
//!
//! This module provides the OrderedTextSpan type which wraps TextSpan
//! with reading order information.

use crate::layout::TextSpan;
use std::sync::Arc;

/// Source of reading order assignment.
///
/// Tracks which strategy/method determined the reading order for a span.
/// This follows the SpaceSource pattern for consistency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReadingOrderSource {
    /// Order from PDF structure tree (Tagged PDF).
    ///
    /// Confidence: 1.0 (explicit PDF semantic markup per ISO 32000-1:2008 Section 14.7).
    StructureTree,
    /// Order from XY-Cut recursive partitioning.
    ///
    /// Confidence: 0.90 (robust for multi-column layouts).
    XYCut,
    /// Order from article threads (`/Threads`, ISO 32000-1:2008 §12.4.3).
    ///
    /// Confidence: 0.95 (author-supplied explicit reading order; ranks below
    /// the structure tree but above geometric inference).
    ArticleThread,
    /// Order from geometric column analysis.
    ///
    /// Confidence: 0.85 (good for standard column layouts).
    Geometric,
    /// Order from simple top-to-bottom, left-to-right.
    ///
    /// Confidence: 0.75 (basic, works for single-column).
    #[default]
    Simple,
    /// Order explicitly set by user/API.
    ///
    /// Confidence: 1.0 (explicit assignment).
    UserAssigned,
    /// Fallback order (e.g., untagged spans in mixed document).
    ///
    /// Confidence: 0.65 (best-effort).
    Fallback,
}

impl ReadingOrderSource {
    /// Get the default confidence for this source type.
    pub fn default_confidence(&self) -> f32 {
        match self {
            ReadingOrderSource::StructureTree => 1.0,
            ReadingOrderSource::ArticleThread => 0.95,
            ReadingOrderSource::XYCut => 0.90,
            ReadingOrderSource::Geometric => 0.85,
            ReadingOrderSource::Simple => 0.75,
            ReadingOrderSource::UserAssigned => 1.0,
            ReadingOrderSource::Fallback => 0.65,
        }
    }

    /// Get strategy name for debugging.
    pub fn name(&self) -> &'static str {
        match self {
            ReadingOrderSource::StructureTree => "StructureTree",
            ReadingOrderSource::ArticleThread => "ArticleThread",
            ReadingOrderSource::XYCut => "XYCut",
            ReadingOrderSource::Geometric => "Geometric",
            ReadingOrderSource::Simple => "Simple",
            ReadingOrderSource::UserAssigned => "UserAssigned",
            ReadingOrderSource::Fallback => "Fallback",
        }
    }
}

/// Reading order metadata for a span.
///
/// Contains the source and confidence of the reading order assignment,
/// following the SpaceDecision pattern.
#[derive(Debug, Clone, Default)]
pub struct ReadingOrderInfo {
    /// Which strategy assigned this reading order.
    pub source: ReadingOrderSource,
    /// Confidence score (0.0 - 1.0).
    pub confidence: f32,
}

impl ReadingOrderInfo {
    /// Create with source and default confidence.
    pub fn from_source(source: ReadingOrderSource) -> Self {
        Self {
            confidence: source.default_confidence(),
            source,
        }
    }

    /// Create with explicit confidence.
    pub fn with_confidence(source: ReadingOrderSource, confidence: f32) -> Self {
        Self {
            source,
            confidence: confidence.clamp(0.0, 1.0),
        }
    }

    /// Create for structure tree source.
    pub fn structure_tree() -> Self {
        Self::from_source(ReadingOrderSource::StructureTree)
    }

    /// Create for XY-Cut source.
    pub fn xycut() -> Self {
        Self::from_source(ReadingOrderSource::XYCut)
    }

    /// Create for article-thread source (`/Threads`, §12.4.3).
    pub fn article_thread() -> Self {
        Self::from_source(ReadingOrderSource::ArticleThread)
    }

    /// Create for geometric source.
    pub fn geometric() -> Self {
        Self::from_source(ReadingOrderSource::Geometric)
    }

    /// Create for simple source.
    pub fn simple() -> Self {
        Self::from_source(ReadingOrderSource::Simple)
    }

    /// Create for fallback (untagged in mixed doc).
    pub fn fallback() -> Self {
        Self::from_source(ReadingOrderSource::Fallback)
    }
}

/// Logical role this span carries in the source PDF's structure tree.
///
/// Populated by the markdown / HTML converters when the underlying
/// document has a `/StructTreeRoot` and the span's MCID maps to a
/// recognised structure type (heading or list item). When `None`, the
/// converter falls back to its geometric/font-size heuristics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StructRole {
    /// Inside a heading element (H, H1..H6). Carries the level (1..6).
    Heading(u8),
    /// The MCR sits in an LI but no Lbl/LBody sub-element wraps it.
    /// Treat as a list-item body for emit purposes.
    ListItem,
    /// Inside the Lbl (label) sub-element of an LI.
    ListItemLabel,
    /// Inside the LBody (body) sub-element of an LI.
    ListItemBody,
}

/// A text span with an assigned reading order index.
///
/// This wrapper adds ordering information to TextSpan without modifying
/// the original span data. The reading_order field represents the position
/// in the final document output (0 = first to be read).
#[derive(Debug, Clone)]
pub struct OrderedTextSpan {
    /// The underlying text span.
    pub span: TextSpan,

    /// Index in reading order (0 = first to be read).
    pub reading_order: usize,

    /// Group ID for paragraph/section grouping (optional).
    pub group_id: Option<usize>,

    /// Reading order source and confidence information.
    pub order_info: ReadingOrderInfo,

    /// Structure-tree role for this span (heading level, list-item body
    /// etc.). Populated by the converter from the document's
    /// `/StructTreeRoot` when present. None when the document is untagged
    /// or the MCID has no recognised role.
    pub struct_role: Option<StructRole>,

    /// The `/ListNumbering` of the list this span's item belongs to, when
    /// the structure tree declares one (ISO 32000-1:2008 §14.8.5.5). None
    /// when untagged or undeclared: the item's own label text decides.
    pub list_numbering: Option<crate::structure::ListNumbering>,

    /// The block-level container (block quotation, caption, table of
    /// contents) the structure tree sets this span in, with the id of the
    /// outermost such element. None outside any, and for untagged documents.
    pub container: Option<(crate::structure::StructContainer, u32)>,
    /// The layout attributes of the span's tagged content (ISO 32000-1:2008
    /// §14.8.5.4): text decoration, baseline shift, alignment, placement.
    /// The default for untagged content.
    pub layout: crate::structure::InlineLayout,

    /// The language of this span's content when its structure element states
    /// one that differs from the document's (`/Lang`, ISO 32000-1:2008
    /// §14.9.2). None for untagged documents and for the document's own
    /// language.
    pub lang: Option<Arc<str>>,

    /// True when the structure tree gives this span's content a right-to-left
    /// writing mode (`/WritingMode /RlTb`, §14.8.5.4).
    pub rtl: bool,

    /// Block-id of this span's nearest paragraph-level structure
    /// ancestor (P, H*, LI, Sect, …). Two spans sharing this id belong
    /// to the same logical paragraph; a change between adjacent spans
    /// is a paragraph boundary even when the geometric gap is small
    /// (D5 — pdfa_049-style tight inter-paragraph layout).
    /// None for untagged documents.
    pub block_id: Option<u32>,

    /// Identifier of the nearest table row or list item (`TR`, `LI`) of the
    /// structure tree that holds this span. Paragraphs of one item's body
    /// share it, where each has a `block_id` of its own (ISO 32000-1:2008
    /// Table 336). None for untagged documents and outside any row or item.
    pub row_id: Option<u32>,

    /// Struct-tree-scope `/ActualText` replacement (ISO 32000-1:2008
    /// §14.9.4).
    ///
    /// When `Some(text)`, output converters emit `text` instead of
    /// `span.text` for this span. The span's bbox/font are still used
    /// for layout decisions (paragraph breaks, headings, list
    /// markers) so the replacement participates in the same reading
    /// flow as the underlying glyphs would have.
    ///
    /// When `Some("")`, the span is fully suppressed: its raw glyphs
    /// were covered by an ancestor ActualText scope whose replacement
    /// is emitted on a different span (the scope's anchor). Used to
    /// drop the non-anchor spans of a multi-MCID subtree without
    /// disturbing the reading-order vector's indexing.
    pub actualtext_replacement: Option<Arc<str>>,

    /// Hyperlink target for this span, if its bbox falls within a `/Link`
    /// annotation whose action resolves to a URI (ISO 32000-1 §12.5.6.5 +
    /// §12.6.4.7). Output converters emit `[text](uri)` / `<a href>` for runs
    /// of spans that share a URI. None when the span carries no link.
    pub link_uri: Option<Arc<str>>,

    /// True when this span is preformatted (nested under a `Code` element in
    /// the structure tree). Converters must preserve its line breaks and never
    /// reflow it into a paragraph.
    pub preformatted: bool,

    /// For a check box or radio button widget, whether it is on
    /// (ISO 32000-1 §12.7.4.2.3). HTML writes the span as a check box.
    pub check_box: Option<bool>,

    /// True for a piece after the first of a run cut at a link region: the
    /// run is counted once wherever runs are counted.
    pub link_cut_piece: bool,

    /// For a piece of a run cut at a link region, whether that run read left
    /// to right, which the piece's own text may not show.
    pub run_reads_ltr: bool,

    /// For a form field's value, the field's accessible name (§12.7.3.1,
    /// Table 220: /TU, else /T), which HTML gives the value.
    pub field_name: Option<Arc<str>>,

    /// A text markup annotation over this span (§12.5.6.10, Table 179):
    /// underline, strikeout or highlight, which the converters show.
    pub decoration: Option<TextDecoration>,
}

/// The mark a text markup annotation puts on the text it covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextDecoration {
    /// `Underline` (and `Squiggly`, a wavy underline).
    Underline,
    /// `StrikeOut`.
    StrikeOut,
    /// `Highlight`.
    Highlight,
}

impl OrderedTextSpan {
    /// Create a new ordered span with the given reading order.
    /// Uses Simple source as default for backward compatibility.
    pub fn new(span: TextSpan, reading_order: usize) -> Self {
        Self {
            span,
            reading_order,
            group_id: None,
            order_info: ReadingOrderInfo::default(),
            struct_role: None,
            list_numbering: None,
            container: None,
            layout: Default::default(),
            lang: None,
            rtl: false,
            block_id: None,
            row_id: None,
            actualtext_replacement: None,
            link_uri: None,
            preformatted: false,
            check_box: None,
            link_cut_piece: false,
            run_reads_ltr: false,
            field_name: None,
            decoration: None,
        }
    }

    /// Create with explicit source info.
    pub fn with_info(span: TextSpan, reading_order: usize, order_info: ReadingOrderInfo) -> Self {
        Self {
            layout: Default::default(),
            span,
            reading_order,
            group_id: None,
            order_info,
            struct_role: None,
            list_numbering: None,
            container: None,
            lang: None,
            rtl: false,
            block_id: None,
            row_id: None,
            actualtext_replacement: None,
            link_uri: None,
            preformatted: false,
            check_box: None,
            link_cut_piece: false,
            run_reads_ltr: false,
            field_name: None,
            decoration: None,
        }
    }

    /// Returns true when the span has been suppressed by a struct-tree
    /// ActualText emission attached to a sibling (or by the non-first-
    /// page coverage of a multi-page scope).
    ///
    /// Suppressed spans are dropped from the output vector by the
    /// applier in `document.rs`; this predicate is the single source
    /// of truth for "drop me".
    pub fn is_suppressed(&self) -> bool {
        matches!(self.actualtext_replacement.as_deref(), Some(""))
    }

    /// Set the structure-tree role propagated from the source PDF's
    /// `/StructTreeRoot`.
    pub fn with_struct_role(mut self, role: StructRole) -> Self {
        self.struct_role = Some(role);
        self
    }

    /// Set the group ID for paragraph grouping.
    pub fn with_group(mut self, group_id: usize) -> Self {
        self.group_id = Some(group_id);
        self
    }

    /// Set the reading order info.
    pub fn with_order_info(mut self, order_info: ReadingOrderInfo) -> Self {
        self.order_info = order_info;
        self
    }

    /// Get the reading order source.
    pub fn source(&self) -> ReadingOrderSource {
        self.order_info.source
    }

    /// Get the reading order confidence.
    pub fn confidence(&self) -> f32 {
        self.order_info.confidence
    }
}

/// A collection of ordered spans with helper methods.
pub struct OrderedSpans {
    spans: Vec<OrderedTextSpan>,
}

impl OrderedSpans {
    /// Create a new collection from a vector of ordered spans.
    pub fn new(spans: Vec<OrderedTextSpan>) -> Self {
        Self { spans }
    }

    /// Get the number of spans.
    pub fn len(&self) -> usize {
        self.spans.len()
    }

    /// Check if the collection is empty.
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// Get spans sorted by reading order.
    pub fn in_reading_order(&self) -> Vec<&OrderedTextSpan> {
        let mut sorted: Vec<_> = self.spans.iter().collect();
        sorted.sort_by_key(|s| s.reading_order);
        sorted
    }

    /// Get the underlying spans.
    pub fn spans(&self) -> &[OrderedTextSpan] {
        &self.spans
    }

    /// Convert to a vector of ordered spans.
    pub fn into_vec(self) -> Vec<OrderedTextSpan> {
        self.spans
    }

    /// Group spans into lines based on Y-coordinate proximity.
    ///
    /// Returns groups of spans that appear on the same line.
    pub fn group_into_lines(&self, tolerance: f32) -> Vec<Vec<&OrderedTextSpan>> {
        if self.spans.is_empty() {
            return Vec::new();
        }

        let mut sorted: Vec<_> = self.spans.iter().collect();
        sorted.sort_by(|a, b| crate::utils::safe_float_cmp(b.span.bbox.y, a.span.bbox.y));

        let mut lines: Vec<Vec<&OrderedTextSpan>> = Vec::new();
        let mut current_line: Vec<&OrderedTextSpan> = vec![sorted[0]];
        let mut current_y = sorted[0].span.bbox.y;

        for span in sorted.into_iter().skip(1) {
            if (current_y - span.span.bbox.y).abs() <= tolerance {
                current_line.push(span);
            } else {
                lines.push(std::mem::take(&mut current_line));
                current_line = vec![span];
                current_y = span.span.bbox.y;
            }
        }

        if !current_line.is_empty() {
            lines.push(current_line);
        }

        lines
    }
}

impl From<Vec<OrderedTextSpan>> for OrderedSpans {
    fn from(spans: Vec<OrderedTextSpan>) -> Self {
        Self::new(spans)
    }
}

impl IntoIterator for OrderedSpans {
    type Item = OrderedTextSpan;
    type IntoIter = std::vec::IntoIter<OrderedTextSpan>;

    fn into_iter(self) -> Self::IntoIter {
        self.spans.into_iter()
    }
}

#[cfg(test)]
#[path = "_tests/ordered_span__tests.rs"]
mod tests;
