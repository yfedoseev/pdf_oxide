//! PDF text extraction pipeline with clean abstraction layers.
//!
//! This module provides a PDF-spec-compliant pipeline for text extraction:
//!
//! ```text
//! PDF File
//!     ↓
//! [TextExtractor] (content stream → TextSpan[])
//!     ↓
//! TextSpan[] (single intermediate representation)
//!     ↓
//! [ReadingOrderStrategy] (pluggable ordering)
//!     ↓
//! OrderedTextSpan[]
//!     ↓
//! [OutputConverter] (Markdown/HTML/Text)
//!     ↓
//! Output String
//! ```
//!
//! # Key Design Principles
//!
//! 1. **Single Intermediate Representation**: TextSpan is the only representation
//!    between PDF parsing and output conversion.
//!
//! 2. **PDF Spec Compliance**: Per ISO 32000-1:2008, text strings from Tj/TJ
//!    operators are preserved as-is. No linguistic heuristics for word segmentation.
//!
//! 3. **Pluggable Strategies**: Reading order and output conversion are trait-based
//!    for extensibility.
//!
//! 4. **Unified Configuration**: All settings in TextPipelineConfig.

pub mod config;
pub mod converters;
/// The extraction log macros, at their public path here (`crate::foundation`).
pub use crate::foundation::logging;
pub mod metrics;
// pub mod input_parsers;  // Keep disabled - for PDF creation feature later
pub mod ordered_span;
pub mod page_order;
pub mod reading_order;
/// Rows of runs: continuation, scripts, baseline snapping.
pub(crate) mod rows;
pub mod text_processing;

// Re-export main types
pub use config::{
    BoldMarkerBehavior, LogLevel, OutputConfig, PageImage, ReadingOrderConfig,
    ReadingOrderStrategyType, TextPipelineConfig, WordBoundaryMode,
};
#[allow(deprecated)]
pub use config::{SpacingConfig, TjThresholdConfig};
pub use converters::{
    HtmlOutputConverter, MarkdownOutputConverter, OutputConverter, PlainTextConverter,
};
pub use logging::{
    extract_log_debug, extract_log_error, extract_log_info, extract_log_trace, extract_log_warn,
};
pub use metrics::{BatchMetrics, ExtractionMetrics};
pub use ordered_span::{
    OrderedSpans, OrderedTextSpan, ReadingOrderInfo, ReadingOrderSource, StructRole, TextDecoration,
};
pub use page_order::{page_reading_order, page_reading_order_no_artifacts};
pub use reading_order::{
    ReadingOrderContext, ReadingOrderStrategy, TategakiStrategy, XYCutStrategy,
};
pub use text_processing::WhitespaceNormalizer;

use crate::error::Result;
use crate::layout::TextSpan;
use reading_order::create_strategy;

/// The text extraction pipeline - orchestrates the full flow.
///
/// This is the main entry point for the new pipeline architecture.
/// It processes TextSpans through reading order determination and
/// prepares them for output conversion.
pub struct TextPipeline {
    config: TextPipelineConfig,
    reading_order_strategy: Box<dyn ReadingOrderStrategy>,
}

impl TextPipeline {
    /// Create a new pipeline with default configuration.
    pub fn new() -> Self {
        Self::with_config(TextPipelineConfig::default())
    }

    /// Create a pipeline with custom configuration.
    pub fn with_config(config: TextPipelineConfig) -> Self {
        let strategy = create_strategy(&config.reading_order);
        Self {
            config,
            reading_order_strategy: strategy,
        }
    }

    /// Process spans through the pipeline.
    ///
    /// 1. Detect vertical-majority (tategaki) pages from the per-span
    ///    `wmode` tag and route them through [`TategakiStrategy`]. The
    ///    four horizontal LTR strategies (Simple, Geometric, XYCut,
    ///    StructureTree) are unchanged; tategaki always wins when the
    ///    page is vertical because none of the LTR strategies can
    ///    produce right-to-left column ordering correctly.
    /// 2. Otherwise apply the configured reading-order strategy.
    /// 3. Reverse RTL word runs (#557b) and return ordered spans.
    pub fn process(
        &self,
        spans: Vec<TextSpan>,
        context: ReadingOrderContext,
    ) -> Result<Vec<OrderedTextSpan>> {
        let mut ordered = if context.preserve_input_order && context.mcid_order.is_none() {
            // The caller already established a non-geometric reading order the
            // strategies cannot reproduce (two-column-prose column-major, an earlier report):
            // wrap the spans in their current order without re-sorting, so the
            // geometric XY-cut fallback does not re-derive a row-major order and
            // interleave the columns.
            log::trace!(
                "TextPipeline: preserving caller-supplied order for {} spans \
                 (reading-order strategy skipped).",
                spans.len()
            );
            spans
                .into_iter()
                .enumerate()
                .map(|(order, span)| {
                    OrderedTextSpan::with_info(span, order, ReadingOrderInfo::simple())
                })
                .collect()
        } else if let Some(ordered) = self.order_mixed_writing_modes(&spans, &context)? {
            ordered
        } else if is_vertical_majority(&spans) {
            log::trace!(
                "TextPipeline: vertical-majority page detected ({}/{} spans wmode=1) — \
                 routing through TategakiStrategy regardless of configured strategy.",
                spans.iter().filter(|s| s.wmode == 1).count(),
                spans.len()
            );
            reading_order::TategakiStrategy.apply(spans, &context)?
        } else {
            self.reading_order_strategy.apply(spans, &context)?
        };
        reorder_rtl_word_runs(&mut ordered);
        let mut moved = keep_contained_scripts_out_of_hyphenated_words(&mut ordered, |o| &o.span);
        moved |= read_a_wrapped_words_end_before_notes(&mut ordered, |o| &o.span);
        // A page read in its structure tree's order reads the chrome the
        // tree does not claim at the page's edges, not in the appendix of
        // unclaimed runs after the tree's content.
        if context.mcid_order.is_some() {
            moved |= place_page_chrome_at_edges(&mut ordered, |o| &o.span);
        } else if !context.preserve_input_order {
            moved |= read_side_by_side_blocks_in_rows(&mut ordered, |o| &o.span);
        }
        if moved {
            for (order, o) in ordered.iter_mut().enumerate() {
                o.reading_order = order;
            }
        }
        Ok(ordered)
    }

    /// A page with vertical columns and horizontal text on it: each block of
    /// columns is ordered as tategaki, the horizontal text by the configured
    /// strategy, and the regions follow one another as `split_writing_regions`
    /// orders them.
    fn order_mixed_writing_modes(
        &self,
        spans: &[TextSpan],
        context: &ReadingOrderContext,
    ) -> Result<Option<Vec<OrderedTextSpan>>> {
        let Some(regions) = split_writing_regions(spans) else {
            return Ok(None);
        };
        let mut ordered: Vec<OrderedTextSpan> = Vec::with_capacity(spans.len());
        for region in regions {
            let part = if region.vertical {
                reading_order::TategakiStrategy.apply(region.spans, context)?
            } else {
                self.reading_order_strategy.apply(region.spans, context)?
            };
            ordered.extend(part);
        }
        for (order, o) in ordered.iter_mut().enumerate() {
            o.reading_order = order;
        }
        Ok(Some(ordered))
    }

    /// Get the current configuration.
    pub fn config(&self) -> &TextPipelineConfig {
        &self.config
    }
}

impl Default for TextPipeline {
    fn default() -> Self {
        Self::new()
    }
}

/// The widest gap, in em of the larger of two neighbouring runs, that the
/// runs of one line may leave between them; past it two runs at one height
/// are two blocks side by side, not one line.
pub(crate) const SAME_LINE_REORDER_MAX_GAP_FACTOR: f32 = 3.0;

/// How far apart two runs' baselines may be and the runs still be on one
/// line: 1.2 em of the smaller run, or 0.3 em of the larger where that is
/// more (a heading beside body type).
fn same_line_reach(a: &TextSpan, b: &TextSpan) -> f32 {
    let max_fs = a.font_size.max(b.font_size).max(1.0);
    let min_fs = a.font_size.min(b.font_size).max(1.0);
    (min_fs * 1.2).max(max_fs * 0.3)
}

/// A run of runs set across a wide gap, one side of which holds lines
/// stacked one over another, the other's lines on baselines of their own:
/// blocks set side by side (a large title beside a block of small lines at
/// the head of a page, the tops of the two level). Read row by row across
/// the gap, a small line whose baseline is above the title's came out
/// before the title and the block was cut in two. Each block, a stretch of
/// the run along x that no gap wider than [`SAME_LINE_REORDER_MAX_GAP_FACTOR`]
/// em splits, is read whole, the left one first (the right one first in a
/// right-to-left script); within a block the run's order is kept.
///
/// Only two blocks are so read: one a single line set at least half as
/// large again as any line of the other, which is stacked lines.
///
/// Left as it is: a run in which a run of one block shares its baseline
/// with a run of another (within a fifth of the smaller size): those are
/// rows — a table's cells, a label and its value, one line across a gap —
/// and read row by row. Left as well: a run in vertical writing or turned
/// off the horizontal, whose blocks are not side by side along x. Returns
/// whether anything moved.
pub(crate) fn read_side_by_side_blocks_whole<T: Clone>(
    run: &mut [T],
    span_of: impl Fn(&T) -> &TextSpan,
) -> bool {
    if run.len() < 3 {
        return false;
    }
    if run.iter().map(&span_of).any(|s| {
        s.wmode == 1
            || s.mirrored
            || s.rotation_degrees.abs() > 0.5
            || !s.bbox.x.is_finite()
            || !s.bbox.y.is_finite()
    }) {
        return false;
    }
    // The blocks: x-extents merged across gaps up to the reorder gap.
    let mut by_x: Vec<usize> = (0..run.len()).collect();
    by_x.sort_by(|&a, &b| {
        crate::utils::safe_float_cmp(span_of(&run[a]).bbox.x, span_of(&run[b]).bbox.x)
    });
    let mut block_of = vec![0usize; run.len()];
    let mut block = 0usize;
    let mut right = f32::NEG_INFINITY;
    let mut right_size = 1.0f32;
    for &k in &by_x {
        let s = span_of(&run[k]);
        if right.is_finite()
            && s.bbox.x - right
                > SAME_LINE_REORDER_MAX_GAP_FACTOR * right_size.max(s.font_size).max(1.0)
        {
            block += 1;
            right = f32::NEG_INFINITY;
            right_size = 1.0;
        }
        block_of[k] = block;
        if s.bbox.x + s.bbox.width > right {
            right = s.bbox.x + s.bbox.width;
        }
        right_size = right_size.max(s.font_size);
    }
    if block == 0 {
        return false;
    }
    // Two blocks: one a single line, the other lines stacked one over
    // another (its baselines spread over half its smallest size or more),
    // the single line set in larger type than any of the stacked lines —
    // a title beside a block of small print. Blocks of one size side by
    // side (a form's bilingual labels, a table's cells, an equation and its
    // number) are rows of a layout the line order reads as it always did.
    if block != 1 {
        return false;
    }
    // (lowest baseline, highest baseline, smallest size, largest size)
    let mut stats = [(f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, 0.0f32); 2];
    for (k, &b) in block_of.iter().enumerate() {
        let s = span_of(&run[k]);
        let e = &mut stats[b];
        e.0 = e.0.min(s.bbox.y);
        e.1 = e.1.max(s.bbox.y);
        e.2 = e.2.min(s.font_size.max(1.0));
        e.3 = e.3.max(s.font_size.max(1.0));
    }
    let stacked = |e: &(f32, f32, f32, f32)| e.1 - e.0 >= 0.5 * e.2;
    let title_beside_print = |title: &(f32, f32, f32, f32), print: &(f32, f32, f32, f32)| {
        !stacked(title) && stacked(print) && title.2 >= 1.5 * print.3
    };
    if !title_beside_print(&stats[0], &stats[1]) && !title_beside_print(&stats[1], &stats[0]) {
        return false;
    }
    // Rows: a baseline shared across blocks. Sorted by baseline, two runs of
    // different blocks within the tolerance have, between them, two
    // neighbours of different blocks closer still.
    let mut by_y: Vec<usize> = (0..run.len()).collect();
    by_y.sort_by(|&a, &b| {
        crate::utils::safe_float_cmp(span_of(&run[a]).bbox.y, span_of(&run[b]).bbox.y)
    });
    let shares_a_row = by_y.windows(2).any(|w| {
        let (a, c) = (span_of(&run[w[0]]), span_of(&run[w[1]]));
        block_of[w[0]] != block_of[w[1]]
            && c.bbox.y - a.bbox.y <= 0.2 * a.font_size.min(c.font_size).max(1.0)
    });
    if shares_a_row {
        return false;
    }
    let rtl =
        crate::text::rtl_detector::is_rtl_dominant(run.iter().map(|t| span_of(t).text.as_str()));
    let keys: Vec<usize> = block_of
        .iter()
        .map(|&b| if rtl { block - b } else { b })
        .collect();
    if keys.windows(2).all(|w| w[0] <= w[1]) {
        return false;
    }
    let mut keyed: Vec<(usize, T)> = keys.into_iter().zip(run.iter().cloned()).collect();
    keyed.sort_by_key(|(b, _)| *b);
    for (slot, (_, item)) in run.iter_mut().zip(keyed) {
        *slot = item;
    }
    true
}

/// [`read_side_by_side_blocks_whole`] over a page in reading order: each
/// stretch of runs that follow one another on one line (each within
/// [`same_line_reach`] of the one before it and of the stretch's first) and
/// leave a gap wider than [`SAME_LINE_REORDER_MAX_GAP_FACTOR`] em between
/// two of them. Returns whether anything moved.
pub(crate) fn read_side_by_side_blocks_in_rows<T: Clone>(
    items: &mut [T],
    span_of: impl Fn(&T) -> &TextSpan,
) -> bool {
    let sep = |a: &TextSpan, b: &TextSpan| crate::pipeline::converters::line_separation_y(a, b);
    let mut moved = false;
    let mut i = 0;
    while i < items.len() {
        let mut j = i + 1;
        while j < items.len() {
            let (anchor, prev, cur) =
                (span_of(&items[i]), span_of(&items[j - 1]), span_of(&items[j]));
            if sep(prev, cur) > same_line_reach(prev, cur)
                || sep(anchor, cur) > same_line_reach(anchor, cur)
            {
                break;
            }
            j += 1;
        }
        if j - i >= 3 {
            moved |= read_side_by_side_blocks_whole(&mut items[i..j], &span_of);
        }
        i = j;
    }
    moved
}

/// The edge of the page a run of page chrome belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PageEdge {
    /// A running head: read before the page's content.
    Head,
    /// A running foot: read after it.
    Foot,
}

/// The heights a page's runs span, in the frame they are read in: from the
/// lowest run's foot to the highest run's top.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ChromeExtent {
    pub(crate) lo: f32,
    pub(crate) hi: f32,
}

impl ChromeExtent {
    /// The share of the page's height, at its head and at its foot, that
    /// page chrome is read from to be moved to the edge (the running-artifact
    /// band's share).
    const BAND: f32 = 0.12;

    /// The height halfway: the line that tells a running head from a
    /// running foot.
    fn middle(&self) -> f32 {
        (self.lo + self.hi) / 2.0
    }

    fn band(&self) -> f32 {
        (self.hi - self.lo) * Self::BAND
    }
}

/// The [`ChromeExtent`] of a page's runs; `None` for a page with no
/// measurable run.
pub(crate) fn chrome_extent<'a>(
    spans: impl IntoIterator<Item = &'a TextSpan>,
) -> Option<ChromeExtent> {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for s in spans {
        let (a, b) = (s.bbox.y, s.bbox.y + s.bbox.height);
        if a.is_finite() && b.is_finite() {
            lo = lo.min(a.min(b));
            hi = hi.max(a.max(b));
        }
    }
    (lo <= hi).then_some(ChromeExtent { lo, hi })
}

/// Whether `span` is page chrome: a pagination artifact other than a
/// watermark, or a running line the library infers (§14.8.2.2.2), that
/// shows something (a run of white space is no line of chrome).
pub(crate) fn is_page_chrome(span: &TextSpan) -> bool {
    use crate::model::{ArtifactType, PaginationSubtype};
    if span.text.trim().is_empty() {
        return false;
    }
    match &span.artifact_type {
        Some(ArtifactType::Pagination(PaginationSubtype::Watermark)) => false,
        Some(ArtifactType::Pagination(_) | ArtifactType::InferredRunningLine) => true,
        _ => false,
    }
}

/// Which edge of the page `span` is chrome of: a pagination artifact the
/// file declares a header or a footer (ISO 32000-1:2008 §14.8.2.2.2,
/// Table 330), or, for one that names no such role (a folio, a running
/// line the library infers), the half of the page its box lies wholly in —
/// in each case only a run that lies in the page's head or foot band, where
/// running elements stand: a table or block of the page a producer marks as
/// pagination in the middle of the page stays where the reading order
/// puts it. A watermark, any other artifact, content, a run of white space
/// and any run the structure tree claims (it has a marked-content id) are
/// no edge's.
pub(crate) fn page_chrome_edge(span: &TextSpan, extent: ChromeExtent) -> Option<PageEdge> {
    use crate::model::{ArtifactType, PaginationSubtype};
    // Content the structure tree claims is read where the tree puts it
    // (§14.8.2.3.1). A run that shows nothing is no line of chrome: moved,
    // it only opens a blank line at the page's head.
    if span.mcid.is_some() || span.text.trim().is_empty() {
        return None;
    }
    let declared = match span.artifact_type {
        Some(ArtifactType::Pagination(PaginationSubtype::Header)) => Some(PageEdge::Head),
        Some(ArtifactType::Pagination(PaginationSubtype::Footer)) => Some(PageEdge::Foot),
        Some(ArtifactType::Pagination(
            PaginationSubtype::PageNumber | PaginationSubtype::Other,
        ))
        | Some(ArtifactType::InferredRunningLine) => None,
        _ => return None,
    };
    let (a, b) = (span.bbox.y, span.bbox.y + span.bbox.height);
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    let (lo, hi) = (a.min(b), a.max(b));
    let middle = extent.middle();
    let edge = declared.or(if lo >= middle {
        Some(PageEdge::Head)
    } else if hi <= middle {
        Some(PageEdge::Foot)
    } else {
        None
    })?;
    let in_band = match edge {
        PageEdge::Head => lo >= extent.hi - extent.band(),
        PageEdge::Foot => hi <= extent.lo + extent.band(),
    };
    in_band.then_some(edge)
}

/// Move the page chrome among `items` to the page's edges, keeping every
/// other order: the running heads first, the running feet last. Returns
/// whether anything moved.
pub(crate) fn place_page_chrome_at_edges<T>(
    items: &mut Vec<T>,
    span_of: impl Fn(&T) -> &TextSpan,
) -> bool {
    let Some(extent) = chrome_extent(items.iter().map(&span_of)) else {
        return false;
    };
    place_page_chrome_at_edges_about(items, extent, span_of)
}

/// The [`page_chrome_edge`] of each of `items`, except that chrome sharing
/// its line with content — the runs of `items` or of `others` that are no
/// chrome and show something, any of whose box's height its box shares —
/// is no edge's: a line is not parted (a footer whose left half the
/// structure tree claims and whose right half it leaves as an artifact
/// reads as the one line it is).
pub(crate) fn page_chrome_edges<'a, T>(
    items: &[T],
    others: impl IntoIterator<Item = &'a TextSpan>,
    extent: ChromeExtent,
    span_of: impl Fn(&T) -> &TextSpan,
) -> Vec<Option<PageEdge>> {
    let mut edges: Vec<Option<PageEdge>> = items
        .iter()
        .map(|t| page_chrome_edge(span_of(t), extent))
        .collect();
    if edges.iter().all(Option::is_none) {
        return edges;
    }
    let extent = |s: &TextSpan| {
        let b = s.page_bbox();
        (b.y.min(b.y + b.height), b.y.max(b.y + b.height))
    };
    let is_content = |s: &TextSpan| !is_page_chrome(s) && !s.text.trim().is_empty();
    // The content's heights, sorted by their lower edge.
    let mut content: Vec<(f32, f32)> = items
        .iter()
        .map(&span_of)
        .filter(|s| is_content(s))
        .map(extent)
        .collect();
    content.extend(others.into_iter().filter(|s| is_content(s)).map(extent));
    content.retain(|(lo, hi)| lo.is_finite() && hi.is_finite());
    content.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
    for (k, edge) in edges.iter_mut().enumerate() {
        if edge.is_none() {
            continue;
        }
        let (lo, hi) = extent(span_of(&items[k]));
        // Content starting below this run's top that ends above its foot.
        let below_top = content.partition_point(|c| c.0 < hi);
        if content[..below_top].iter().rev().any(|c| c.1 > lo) {
            *edge = None;
        }
    }
    edges
}

/// [`place_page_chrome_at_edges`] about a page middle the caller measured
/// (the whole page's, where `items` are a part of the page).
pub(crate) fn place_page_chrome_at_edges_about<T>(
    items: &mut Vec<T>,
    extent: ChromeExtent,
    span_of: impl Fn(&T) -> &TextSpan,
) -> bool {
    let edges = page_chrome_edges(items, std::iter::empty(), extent, &span_of);
    let rank = |e: Option<PageEdge>| match e {
        Some(PageEdge::Head) => 0u8,
        None => 1,
        Some(PageEdge::Foot) => 2,
    };
    if edges.windows(2).all(|w| rank(w[0]) <= rank(w[1])) {
        return false;
    }
    let mut keyed: Vec<(u8, T)> = edges.into_iter().map(rank).zip(items.drain(..)).collect();
    keyed.sort_by_key(|(r, _)| *r);
    items.extend(keyed.into_iter().map(|(_, t)| t));
    true
}

/// The characters a span shows, spaces not counted.
fn shown_chars(span: &TextSpan) -> usize {
    span.text.chars().filter(|c| !c.is_whitespace()).count()
}

/// Vertical-majority detection: at least half the page's characters were
/// shown in `wmode == 1`. The vote counts characters, not spans, as the
/// page's dominant rotation does: a producer that draws a headline one glyph
/// to a show operator, or a folio as several short runs, must not outvote
/// the long runs of the body. Per-span wmode is preserved on every span
/// either way, so downstream consumers (export, search) can still
/// distinguish them.
pub(crate) fn is_vertical_majority(spans: &[TextSpan]) -> bool {
    let (vertical, total) = spans.iter().fold((0usize, 0usize), |(v, t), s| {
        let n = shown_chars(s);
        (v + if s.wmode == 1 { n } else { 0 }, t + n)
    });
    // Vertical-mode glyphs set along a baseline are a horizontal line (see
    // `vertical_glyphs_laid_in_rows`); only glyphs stacked in columns read
    // as tategaki.
    total > 0
        && vertical * 2 >= total
        && !crate::extractors::text::vertical_glyphs_laid_in_rows(spans.iter())
}

/// One region of a page that mixes writing modes: a block of vertical columns
/// or the horizontal text, with its spans in their input order.
#[derive(Debug, Clone)]
pub(crate) struct WritingModeRegion {
    /// Whether the region is read as columns of vertical writing.
    pub vertical: bool,
    /// The region's spans.
    pub spans: Vec<TextSpan>,
}

/// The median font size of the page's inked spans: the em the region tests
/// measure in.
fn page_em(spans: &[TextSpan]) -> f32 {
    let mut sizes: Vec<f32> = spans
        .iter()
        .filter(|s| shown_chars(s) > 0 && s.font_size.is_finite() && s.font_size > 0.0)
        .map(|s| s.font_size)
        .collect();
    if sizes.is_empty() {
        return 1.0;
    }
    sizes.sort_by(f32::total_cmp);
    sizes[sizes.len() / 2].max(1.0)
}

/// Coordinates are clamped to this magnitude (user-space units) before they
/// are bucketed: a hostile matrix can place a run at 1e30 or at infinity, and
/// no page is that large.
const REGION_COORD_LIMIT: f32 = 1.0e7;

/// A box entering more than this many grid cells is entered in the cells of
/// its edges only, and a hull that large is kept in a short list of its own.
const MAX_CELLS_PER_BOX: i64 = 4096;

/// How many earlier entries of one grid cell a new box is tested against. A
/// cell of four ems holds a handful of glyph boxes on any real page; past this
/// many (50 000 glyphs stacked on one spot) the newest are tested, which still
/// joins them, and the test stays linear in the glyphs.
const MAX_ENTRIES_SCANNED_PER_CELL: usize = 256;

/// How many hulls larger than [`MAX_CELLS_PER_BOX`] cells are tested for each
/// horizontal run; the remainder are not consulted.
const MAX_LARGE_HULLS_TESTED: usize = 64;

/// The grid cells a box `(x0, y0, x1, y1)` covers, as `(column, row)`; when it
/// covers more than [`MAX_CELLS_PER_BOX`] only the cells of its edges, and
/// `large` is set. `None` for a box with a non-finite side.
fn cells_of(b: (f32, f32, f32, f32), cell: f32) -> Option<(Vec<(i64, i64)>, bool)> {
    if ![b.0, b.1, b.2, b.3].iter().all(|v| v.is_finite()) {
        return None;
    }
    let lim = REGION_COORD_LIMIT;
    let at = |v: f32| (v.clamp(-lim, lim) / cell).floor() as i64;
    let (cx0, cx1) = (at(b.0), at(b.2));
    let (cy0, cy1) = (at(b.1), at(b.3));
    let area = cx1
        .saturating_sub(cx0)
        .saturating_add(1)
        .saturating_mul(cy1.saturating_sub(cy0).saturating_add(1));
    let mut cells: Vec<(i64, i64)> = Vec::new();
    if area <= MAX_CELLS_PER_BOX {
        for cx in cx0..=cx1 {
            for cy in cy0..=cy1 {
                cells.push((cx, cy));
            }
        }
        Some((cells, false))
    } else {
        let span_x = cx1.saturating_sub(cx0).min(MAX_CELLS_PER_BOX);
        for dx in 0..=span_x {
            let cx = cx0 + dx;
            cells.push((cx, cy0));
            cells.push((cx, cy1));
        }
        let span_y = cy1.saturating_sub(cy0).min(MAX_CELLS_PER_BOX);
        for dy in 0..=span_y {
            let cy = cy0 + dy;
            cells.push((cx0, cy));
            cells.push((cx1, cy));
        }
        Some((cells, true))
    }
}

/// An `f32` as an integer that orders as the float does (`total_cmp`).
fn total_order_key(v: f32) -> i32 {
    let bits = v.to_bits() as i32;
    if bits < 0 {
        bits ^ i32::MAX
    } else {
        bits
    }
}

/// Splits a page that sets some of its text in vertical writing mode
/// (ISO 32000-1 §9.7.4.3) and some in horizontal into the regions it is read
/// in, in reading order: each block of connected vertical columns, and the
/// horizontal text. `None` when the page has only one mode, or its
/// vertical-mode glyphs stand in rows (a horizontal line in a vertical font).
///
/// Vertical spans are connected when their boxes, grown by an em, overlap, so
/// two header cells at opposite corners of a page are two blocks and not one
/// block spanning the page between them. A horizontal run whose centre stands
/// inside a block (digits turned upright in a column, a mark set beside its
/// glyph) belongs to that block, read where it stands among the columns. A
/// region is read in its own order, right-to-left columns for a block and rows
/// for the horizontal text, rather than the page's majority order being forced
/// on all of them. The regions follow one another by the height at which they
/// begin, within half an em the dominant mode (by characters) first.
///
/// The work is near-linear in the spans of the page whatever their positions:
/// coordinates are clamped, boxes are bucketed in a grid of cells four ems
/// across with a bounded number of entries tested per cell, the hulls are
/// looked up through the same grid, and the regions are ordered with a heap.
pub(crate) fn split_writing_regions(spans: &[TextSpan]) -> Option<Vec<WritingModeRegion>> {
    let inked = |s: &TextSpan| shown_chars(s) > 0;
    let has_vertical = spans.iter().any(|s| s.wmode == 1 && inked(s));
    let has_horizontal = spans.iter().any(|s| s.wmode != 1 && inked(s));
    if !has_vertical
        || !has_horizontal
        || crate::extractors::text::vertical_glyphs_laid_in_rows(spans.iter())
    {
        return None;
    }
    let em = page_em(spans);

    // Connected blocks of inked vertical spans: union-find over boxes grown by
    // an em, candidates found through a grid of cells four ems across.
    let members: Vec<usize> = (0..spans.len())
        .filter(|&i| spans[i].wmode == 1 && inked(&spans[i]))
        .collect();
    let grown = |s: &TextSpan| {
        (
            s.bbox.x - em,
            s.bbox.y - em,
            s.bbox.x + s.bbox.width + em,
            s.bbox.y + s.bbox.height + em,
        )
    };
    let cell = 4.0 * em;
    let mut parent: Vec<usize> = (0..members.len()).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut grid: std::collections::HashMap<(i64, i64), Vec<usize>> =
        std::collections::HashMap::new();
    for (k, &i) in members.iter().enumerate() {
        let b = grown(&spans[i]);
        let Some((cells, _)) = cells_of(b, cell) else {
            continue;
        };
        let lim = REGION_COORD_LIMIT;
        let clamped = |b: (f32, f32, f32, f32)| {
            (
                b.0.clamp(-lim, lim),
                b.1.clamp(-lim, lim),
                b.2.clamp(-lim, lim),
                b.3.clamp(-lim, lim),
            )
        };
        let (x0, y0, x1, y1) = clamped(b);
        for c in cells {
            let bucket = grid.entry(c).or_default();
            for &other in bucket.iter().rev().take(MAX_ENTRIES_SCANNED_PER_CELL) {
                crate::utils::work_count::note();
                let (a0, b0, a1, b1) = clamped(grown(&spans[members[other]]));
                if x0 <= a1 && a0 <= x1 && y0 <= b1 && b0 <= y1 {
                    let (ra, rb) = (root(&mut parent, k), root(&mut parent, other));
                    if ra != rb {
                        parent[ra] = rb;
                    }
                }
            }
            bucket.push(k);
        }
    }
    // Block id per member, in order of first appearance.
    let mut block_of_root: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::new();
    let mut block_of_span: Vec<Option<usize>> = vec![None; spans.len()];
    let mut hulls: Vec<(f32, f32, f32, f32)> = Vec::new();
    for (k, &i) in members.iter().enumerate() {
        let r = root(&mut parent, k);
        let next = block_of_root.len();
        let b = *block_of_root.entry(r).or_insert(next);
        if b == hulls.len() {
            hulls.push((f32::MAX, f32::MAX, f32::MIN, f32::MIN));
        }
        let s = &spans[i];
        let h = &mut hulls[b];
        h.0 = h.0.min(s.bbox.x);
        h.1 = h.1.min(s.bbox.y);
        h.2 = h.2.max(s.bbox.x + s.bbox.width);
        h.3 = h.3.max(s.bbox.y + s.bbox.height);
        block_of_span[i] = Some(b);
    }

    // The hulls, indexed in the same grid so that a run is tested only against
    // the hulls whose cells hold its centre.
    let mut hull_grid: std::collections::HashMap<(i64, i64), Vec<usize>> =
        std::collections::HashMap::new();
    let mut large_hulls: Vec<usize> = Vec::new();
    for (b, h) in hulls.iter().enumerate() {
        match cells_of(*h, cell) {
            Some((_, true)) => large_hulls.push(b),
            Some((cells, false)) => {
                for c in cells {
                    hull_grid.entry(c).or_default().push(b);
                }
            },
            None => {},
        }
    }
    let hull_at = |cx: f32, cy: f32| -> Option<usize> {
        if !cx.is_finite() || !cy.is_finite() {
            return None;
        }
        let lim = REGION_COORD_LIMIT;
        let key = (
            (cx.clamp(-lim, lim) / cell).floor() as i64,
            (cy.clamp(-lim, lim) / cell).floor() as i64,
        );
        let inside = |&b: &usize| {
            let h = hulls[b];
            cx >= h.0 && cx <= h.2 && cy >= h.1 && cy <= h.3
        };
        let from_grid = hull_grid
            .get(&key)
            .and_then(|v| v.iter().copied().filter(inside).min());
        let from_large = large_hulls
            .iter()
            .take(MAX_LARGE_HULLS_TESTED)
            .copied()
            .find(inside);
        match (from_grid, from_large) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    };

    // Every other span: a vertical blank goes with the block it stands in (or
    // with the horizontal text), a horizontal run among the columns goes with
    // that block.
    let mut regions: Vec<WritingModeRegion> = (0..hulls.len())
        .map(|_| WritingModeRegion {
            vertical: true,
            spans: Vec::new(),
        })
        .collect();
    let mut horizontal = WritingModeRegion {
        vertical: false,
        spans: Vec::new(),
    };
    for (i, s) in spans.iter().enumerate() {
        let among = || hull_at(s.bbox.x + s.bbox.width * 0.5, s.bbox.y + s.bbox.height * 0.5);
        match block_of_span[i].or_else(among) {
            Some(b) => regions[b].spans.push(s.clone()),
            None => horizontal.spans.push(s.clone()),
        }
    }
    if horizontal.spans.iter().all(|s| !inked(s)) {
        return None;
    }
    regions.push(horizontal);

    // Reading order of the regions: the highest first; those beginning within
    // half an em of the highest remaining are taken in the dominant mode's
    // turn. Sorted once by height, with the candidates (the regions within half
    // an em of the highest remaining) in a heap: O(R log R) in the regions.
    let chars = |r: &WritingModeRegion| r.spans.iter().map(shown_chars).sum::<usize>();
    let vertical_chars: usize = regions.iter().filter(|r| r.vertical).map(chars).sum();
    let horizontal_chars: usize = regions.iter().filter(|r| !r.vertical).map(chars).sum();
    let dominant_vertical = vertical_chars >= horizontal_chars;
    let tops: Vec<f32> = regions.iter().map(|r| region_top(&r.spans)).collect();
    let mut by_top: Vec<usize> = (0..regions.len()).collect();
    by_top.sort_by(|&a, &b| tops[b].total_cmp(&tops[a]).then(a.cmp(&b)));
    let mut taken = vec![false; regions.len()];
    let mut window: std::collections::BinaryHeap<(bool, i32, std::cmp::Reverse<usize>)> =
        std::collections::BinaryHeap::new();
    let (mut highest, mut next_in) = (0usize, 0usize);
    let mut order: Vec<usize> = Vec::with_capacity(regions.len());
    while order.len() < regions.len() {
        while taken[by_top[highest]] {
            highest += 1;
        }
        let top = tops[by_top[highest]];
        while next_in < by_top.len() && tops[by_top[next_in]] >= top - 0.5 * em {
            let i = by_top[next_in];
            window.push((
                regions[i].vertical == dominant_vertical,
                total_order_key(tops[i]),
                std::cmp::Reverse(i),
            ));
            next_in += 1;
        }
        let Some((_, _, std::cmp::Reverse(pick))) = window.pop() else {
            // Not reachable: the highest remaining region is always in the
            // window. Take it rather than loop.
            taken[by_top[highest]] = true;
            order.push(by_top[highest]);
            continue;
        };
        taken[pick] = true;
        order.push(pick);
    }
    let mut slots: Vec<Option<WritingModeRegion>> = regions.into_iter().map(Some).collect();
    Some(order.into_iter().filter_map(|i| slots[i].take()).collect())
}

/// The top edge of a region of spans, in user space.
fn region_top(spans: &[TextSpan]) -> f32 {
    spans
        .iter()
        .map(|s| s.bbox.y + s.bbox.height.max(0.0))
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max)
}

/// How many items before a small piece are searched for the run it lies in.
const HYPHEN_HOST_LOOKBACK: usize = 8;

/// Move a small piece that lies inside the extent of a wider run ending in a
/// wrap hyphen to just before that run. Returns whether anything moved.
///
/// A subscript of a symbol the run's text mentions is drawn inside the run's
/// extent, but the run is one span, so the piece cannot be put into the middle
/// of its text. In x order it follows the run and so stands between the halves
/// of the word the run ends by hyphenating (`well-`, `Z`, `conditioned`). Read
/// before the run it splits nothing. The piece must be clearly smaller yet at
/// least half the run's size, no wider than half its width, on the run's line
/// (within half an em of its baseline) and inside its extent, so a piece of a
/// neighbouring line, or a line beside a drop cap, is not taken; the run is looked for among the
/// few items before it, which keeps the pass linear.
pub(crate) fn keep_contained_scripts_out_of_hyphenated_words<T>(
    items: &mut [T],
    span: impl Fn(&T) -> &TextSpan,
) -> bool {
    let ends_in_wrap_hyphen = |s: &TextSpan| {
        let mut tail = s.text.trim_end().chars().rev();
        tail.next()
            .is_some_and(|c| matches!(c, '-' | '\u{00AD}' | '\u{2010}'))
            && tail.next().is_some_and(char::is_alphabetic)
    };
    let mut moved = false;
    for at in 1..items.len() {
        let piece = span(&items[at]);
        let host = (at.saturating_sub(HYPHEN_HOST_LOOKBACK)..at).find(|&k| {
            let r = span(&items[k]);
            ends_in_wrap_hyphen(r)
                && r.font_size >= 1.15 * piece.font_size
                // A script is a sizeable fraction of its base and much narrower than
                // the run it lies in. A whole line beside a drop cap (the run's size
                // is the initial's) is neither.
                && piece.font_size >= 0.5 * r.font_size
                && piece.bbox.width <= 0.5 * r.bbox.width
                && (piece.bbox.y - r.bbox.y).abs() <= 0.5 * r.font_size
                && piece.bbox.x >= r.bbox.x
                && piece.bbox.x + piece.bbox.width <= r.bbox.x + r.bbox.width
        });
        if let Some(k) = host {
            items[k..=at].rotate_right(1);
            moved = true;
        }
    }
    moved
}

/// How many items after a run ending in a wrap hyphen may stand between it
/// and the line that ends its word.
const WRAP_NOTE_LOOKAHEAD: usize = 6;

/// Read the line that ends a hyphenated word before the runs of another size
/// read between them. Returns whether anything moved.
///
/// A note set small in the margin beside the next line, or a figure's
/// subscript, can fall between a run ending in a wrap hyphen and the run that
/// carries the rest of the word: read in that order the word stays cut
/// (`sen-`, a note, `tence`). When up to [`WRAP_NOTE_LOOKAHEAD`] items after
/// the hyphen are all blank or a size apart from it
/// ([`converters::WRAP_SIZE_SLACK`]), and the next item is in the hyphen's
/// size, a line lower, at or left of where the hyphen's run starts, and opens
/// with a lowercase letter, that item and the rest of its line are read
/// first; the runs between follow them. Layout heuristic.
pub(crate) fn read_a_wrapped_words_end_before_notes<T>(
    items: &mut [T],
    span: impl Fn(&T) -> &TextSpan,
) -> bool {
    let ends_in_wrap_hyphen = |s: &TextSpan| {
        let mut tail = s.text.trim_end().chars().rev();
        tail.next()
            .is_some_and(|c| matches!(c, '-' | '\u{00AD}' | '\u{2010}'))
            && tail.next().is_some_and(char::is_alphabetic)
    };
    let same_size = |a: &TextSpan, b: &TextSpan| {
        (a.font_size - b.font_size).abs()
            <= converters::WRAP_SIZE_SLACK * a.font_size.max(b.font_size)
    };
    let mut moved = false;
    let mut k = 0;
    while k + 2 < items.len() {
        let host = span(&items[k]);
        if !ends_in_wrap_hyphen(host) {
            k += 1;
            continue;
        }
        let mut c = k + 1;
        let mut notes = 0;
        while c < items.len() && c - k <= WRAP_NOTE_LOOKAHEAD {
            let s = span(&items[c]);
            if s.text.trim().is_empty() {
                c += 1;
            } else if !same_size(host, s) {
                notes += 1;
                c += 1;
            } else {
                break;
            }
        }
        let continues = c < items.len() && notes > 0 && {
            let (h, n) = (span(&items[k]), span(&items[c]));
            same_size(h, n)
                && n.bbox.y < h.bbox.y - 0.5 * h.font_size
                && n.bbox.y > h.bbox.y - 2.5 * h.font_size
                && n.bbox.x <= h.bbox.x + h.font_size
                && n.text
                    .trim_start()
                    .chars()
                    .next()
                    .is_some_and(char::is_lowercase)
        };
        if !continues {
            k += 1;
            continue;
        }
        // The rest of the continuing line: its runs in the hyphen's size on
        // its baseline.
        let line_y = span(&items[c]).bbox.y;
        let mut e = c + 1;
        while e < items.len() && {
            let s = span(&items[e]);
            (s.bbox.y - line_y).abs() <= 0.3 * s.font_size.max(1.0) && same_size(host, s)
        } {
            e += 1;
        }
        items[k + 1..e].rotate_left(c - (k + 1));
        moved = true;
        k = e;
    }
    moved
}

/// #557b: right-to-left scripts read their words in the opposite direction
/// from the left-to-right reading order the strategies assign. For each
/// maximal run of consecutive same-line spans that is purely RTL (every
/// non-space span holds RTL letters and no Latin letters), reverse the run's
/// order so md/html/plain-text emit logical word order — matching the
/// `extract_text` path's `reverse_rtl_visual_order_runs`. Each word's
/// characters are left untouched (they are already logical).
fn reorder_rtl_word_runs(ordered: &mut [OrderedTextSpan]) {
    use crate::text::rtl_detector::is_rtl_text;
    ordered.sort_by_key(|o| o.reading_order);

    let is_space = |o: &OrderedTextSpan| o.span.text.trim().is_empty();
    let is_rtl_word = |o: &OrderedTextSpan| {
        let mut has_rtl = false;
        for c in o.span.text.chars() {
            if crate::text::bidi::is_strong_ltr(c) {
                return false; // a left-to-right letter → not a pure-RTL word
            }
            if is_rtl_text(c as u32) {
                has_rtl = true;
            }
        }
        has_rtl
    };

    let mut i = 0;
    let mut changed = false;
    while i < ordered.len() {
        if !is_rtl_word(&ordered[i]) {
            i += 1;
            continue;
        }
        let y = ordered[i].span.bbox.y;
        let start = i;
        let mut end = i + 1;
        while end < ordered.len()
            && (ordered[end].span.bbox.y - y).abs() < 2.0
            && (is_rtl_word(&ordered[end]) || is_space(&ordered[end]))
        {
            end += 1;
        }
        // Keep trailing space spans as separators outside the reversed run.
        let mut last = end;
        while last > start + 1 && is_space(&ordered[last - 1]) {
            last -= 1;
        }
        if last - start >= 2 {
            ordered[start..last].reverse();
            changed = true;
        }
        i = end;
    }

    if changed {
        // Re-number reading order to match the new sequence so downstream
        // converters (which may re-sort by reading_order) stay consistent.
        for (idx, o) in ordered.iter_mut().enumerate() {
            o.reading_order = idx;
        }
    }
}

#[cfg(test)]
mod rtl_reorder_tests {
    use super::*;
    use crate::geometry::Rect;
    use crate::layout::TextSpan;

    fn ordered(text: &str, x: f32, y: f32, order: usize) -> OrderedTextSpan {
        let span = TextSpan {
            text: text.to_string(),
            bbox: Rect::new(x, y, 10.0, 12.0),
            font_size: 12.0,
            ..TextSpan::default()
        };
        OrderedTextSpan::new(span, order)
    }

    // #557b: per-word RTL spans arrive in left-to-right reading order
    // (x ascending). The pipeline must reverse the WORD order so md/html/
    // plain-text read right-to-left, without char-flipping each word.
    #[test]
    fn reorder_rtl_word_runs_reverses_word_order() {
        // "اﻧﻮاع اﳋﻄﻮط اﻟﻌﺮﺑﻴﺔ": logical-first word "اﻧﻮاع" is rightmost.
        let mut v = vec![
            ordered("اﻟﻌﺮﺑﻴﺔ", 160.0, 700.0, 0),
            ordered(" ", 277.0, 700.0, 1),
            ordered("اﳋﻄﻮط", 288.0, 700.0, 2),
            ordered(" ", 409.0, 700.0, 3),
            ordered("اﻧﻮاع", 420.0, 700.0, 4),
        ];
        reorder_rtl_word_runs(&mut v);
        let texts: Vec<&str> = v.iter().map(|o| o.span.text.as_str()).collect();
        assert_eq!(texts, vec!["اﻧﻮاع", " ", "اﳋﻄﻮط", " ", "اﻟﻌﺮﺑﻴﺔ"]);
        // reading_order renumbered to match new sequence.
        assert!(v.iter().enumerate().all(|(i, o)| o.reading_order == i));
    }

    // LTR content must be left untouched.
    #[test]
    fn reorder_rtl_word_runs_leaves_ltr_alone() {
        let mut v = vec![
            ordered("The", 10.0, 700.0, 0),
            ordered(" ", 30.0, 700.0, 1),
            ordered("quick", 40.0, 700.0, 2),
        ];
        reorder_rtl_word_runs(&mut v);
        let texts: Vec<&str> = v.iter().map(|o| o.span.text.as_str()).collect();
        assert_eq!(texts, vec!["The", " ", "quick"]);
    }
}

#[cfg(test)]
mod writing_mode_region_tests {
    use super::*;
    use crate::geometry::Rect;

    fn span(text: &str, x: f32, y: f32, wmode: u8) -> TextSpan {
        TextSpan {
            text: text.to_string(),
            bbox: Rect::new(x, y, 10.0, 12.0),
            font_size: 12.0,
            wmode,
            ..TextSpan::default()
        }
    }

    #[test]
    fn test_the_vote_counts_characters_not_runs() {
        // Ten one-glyph vertical runs against two long horizontal ones.
        let mut spans: Vec<TextSpan> = (0..10)
            .map(|i| span("x", 100.0, 700.0 - 12.0 * i as f32, 1))
            .collect();
        spans.push(span("a long horizontal run of the body", 200.0, 700.0, 0));
        spans.push(span("another long horizontal run here", 200.0, 680.0, 0));
        assert!(!is_vertical_majority(&spans));
        // Two long vertical columns against ten one-glyph horizontal runs.
        let mut spans: Vec<TextSpan> = (0..10)
            .map(|i| span("y", 300.0 + 12.0 * i as f32, 40.0, 0))
            .collect();
        spans.push(span("一二三四五六七八九十一二三四五", 520.0, 700.0, 1));
        spans.push(span("甲乙丙丁戊己庚辛壬癸甲乙丙丁戊", 490.0, 700.0, 1));
        assert!(is_vertical_majority(&spans));
    }

    /// A column of vertical writing `height` tall.
    fn column(text: &str, x: f32, y: f32, height: f32) -> TextSpan {
        TextSpan {
            bbox: Rect::new(x, y, 12.0, height),
            ..span(text, x, y, 1)
        }
    }

    #[test]
    fn test_a_page_of_one_mode_does_not_split() {
        let spans = vec![span("abc", 10.0, 10.0, 0), span("def", 10.0, 30.0, 0)];
        assert!(split_writing_regions(&spans).is_none());
    }

    #[test]
    fn test_a_run_among_the_columns_stays_with_them() {
        let spans = vec![
            column("一二三四五六", 100.0, 600.0, 100.0),
            column("七八九十", 112.0, 600.0, 100.0),
            // Upright digits inside the block's extent.
            span("12", 104.0, 650.0, 0),
            // A folio well below it.
            span("Page 3", 100.0, 40.0, 0),
        ];
        let regions = split_writing_regions(&spans).expect("two regions");
        assert_eq!(regions.len(), 2);
        assert!(regions[0].vertical);
        assert_eq!(regions[0].spans.len(), 3);
        assert!(!regions[1].vertical);
        assert_eq!(regions[1].spans[0].text, "Page 3");
    }

    #[test]
    fn test_separate_vertical_blocks_do_not_swallow_the_text_between_them() {
        // A header cell at the top left, another at the foot on the right, and
        // the body between them in horizontal lines: the union of the two
        // cells covers the body, but the body is in neither block.
        let mut spans = vec![
            column("一二三四五六", 40.0, 700.0, 80.0),
            column("甲乙丙丁戊己", 540.0, 60.0, 80.0),
        ];
        for i in 0..6 {
            spans.push(span("a body line of the page text", 120.0, 600.0 - 40.0 * i as f32, 0));
        }
        let regions = split_writing_regions(&spans).expect("three regions");
        assert_eq!(regions.len(), 3);
        // The upper cell first, then the body, then the lower cell.
        assert!(regions[0].vertical && regions[0].spans[0].text.starts_with('一'));
        assert!(!regions[1].vertical);
        assert_eq!(regions[1].spans.len(), 6);
        assert!(regions[2].vertical && regions[2].spans[0].text.starts_with('甲'));
    }

    /// Runs `f` on a thread and fails the test if it has not finished within
    /// `secs` seconds; a hang is a failure, not a stuck test run.
    fn within<T: Send + 'static>(secs: u64, f: impl FnOnce() -> T + Send + 'static) -> T {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(f());
        });
        rx.recv_timeout(std::time::Duration::from_secs(secs))
            .unwrap_or_else(|_| panic!("did not finish within {secs} s"))
    }

    #[test]
    fn test_hostile_coordinates_are_clamped_and_every_span_is_placed() {
        let huge = [
            1.0e30_f32,
            -1.0e30,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::MAX,
        ];
        let mut spans: Vec<TextSpan> = Vec::new();
        for (i, &v) in huge.iter().enumerate() {
            spans.push(column("一二三", v, 500.0 - 20.0 * i as f32, 40.0));
            spans.push(column("四五六", 100.0 + 20.0 * i as f32, v, 40.0));
            spans.push(TextSpan {
                bbox: Rect::new(v, v, v, v),
                ..span("hostile", 0.0, 0.0, 0)
            });
            spans.push(TextSpan {
                bbox: Rect::new(100.0, 300.0, v, 12.0),
                ..span("wide", 0.0, 0.0, 1)
            });
        }
        spans.push(span("Page 1", 200.0, 20.0, 0));
        let count = spans.len();
        let regions = within(20, move || split_writing_regions(&spans));
        let regions = regions.expect("a page with both modes splits");
        let placed: usize = regions.iter().map(|r| r.spans.len()).sum();
        assert_eq!(placed, count, "every span lands in a region");
    }

    #[test]
    fn test_fifty_thousand_glyphs_on_one_spot_are_joined_in_linear_time() {
        // The box pairs tested are counted, not timed: a quadratic join tests
        // every glyph against every other (1.25e9 pairs), a bounded one at most
        // a fixed number per glyph per cell, and doubling the glyphs about
        // doubles the pairs.
        let run = |n: usize| {
            let mut spans: Vec<TextSpan> =
                (0..n).map(|_| column("一", 200.0, 400.0, 12.0)).collect();
            spans.push(span("Page 1", 20.0, 20.0, 0));
            crate::utils::work_count::reset();
            let regions = split_writing_regions(&spans).expect("two regions");
            assert_eq!(regions.len(), 2);
            assert_eq!(regions[0].spans.len(), n);
            crate::utils::work_count::steps()
        };
        let (small, large) = (run(25_000), run(50_000));
        // A glyph's box spans a few grid cells, each tested against at most
        // `MAX_ENTRIES_SCANNED_PER_CELL` entries.
        assert!(large <= 50_000 * 9 * MAX_ENTRIES_SCANNED_PER_CELL, "{large} pairs tested");
        // At most 2.4 times the work for twice the input: linear or
        // n log n growth stays under it, n^1.5 (2.83 times) does not.
        assert!(5 * large <= 12 * small.max(1), "25k: {small} pairs, 50k: {large}");
    }

    #[test]
    fn test_twenty_thousand_separate_blocks_and_runs_are_ordered_and_placed_quickly() {
        // A lattice of 20 000 one-glyph vertical items, 100 apart, and 20 000
        // horizontal runs between them.
        let mut spans: Vec<TextSpan> = Vec::new();
        for row in 0..100 {
            for col in 0..200 {
                spans.push(column("一", 100.0 * col as f32, 100.0 * row as f32, 12.0));
                spans.push(span("run", 100.0 * col as f32 + 50.0, 100.0 * row as f32 + 50.0, 0));
            }
        }
        let count = spans.len();
        let regions = within(30, move || split_writing_regions(&spans)).expect("regions");
        assert_eq!(regions.len(), 20_001);
        assert_eq!(regions.iter().map(|r| r.spans.len()).sum::<usize>(), count);
    }

    #[test]
    fn test_a_page_of_twenty_thousand_vertical_glyphs_is_split_with_bounded_work() {
        // Columns of 500 one-glyph runs, and a folio. The box pairs tested are
        // counted, not timed: doubling the columns about doubles them.
        let run = |columns: usize| {
            let mut spans: Vec<TextSpan> = Vec::new();
            for col in 0..columns {
                for row in 0..500 {
                    spans.push(span("一", 20.0 + 14.0 * col as f32, 7000.0 - 14.0 * row as f32, 1));
                }
            }
            spans.push(span("Page 1", 300.0, 0.0, 0));
            crate::utils::work_count::reset();
            let regions = split_writing_regions(&spans).expect("two regions");
            assert_eq!(regions.len(), 2);
            crate::utils::work_count::steps()
        };
        let (small, large) = (run(20), run(40));
        assert!(large <= 20_000 * 9 * MAX_ENTRIES_SCANNED_PER_CELL, "{large} pairs tested");
        // At most 2.4 times the work for twice the input: linear or
        // n log n growth stays under it, n^1.5 (2.83 times) does not.
        assert!(5 * large <= 12 * small.max(1), "20 columns: {small} pairs, 40: {large}");
    }
}

#[cfg(test)]
mod hyphenated_word_piece_tests {
    use super::*;
    use crate::geometry::Rect;

    fn at(text: &str, x: f32, w: f32, y: f32, size: f32) -> TextSpan {
        TextSpan {
            text: text.to_string(),
            bbox: Rect::new(x, y, w, size),
            font_size: size,
            ..TextSpan::default()
        }
    }

    /// A subscript drawn inside the extent of a wide run that ends by
    /// hyphenating a word is read before the run, on every surface: the
    /// pipeline orders the spans the markdown and HTML converters read.
    #[test]
    fn test_a_contained_script_is_not_read_between_the_halves_of_a_hyphenated_word() {
        let spans = vec![
            at("above", 108.0, 389.1, 477.1, 10.0),
            at("lineA-", 108.0, 368.5, 466.2, 10.0),
            at("scriptB", 410.5, 4.3, 464.6, 7.0),
            at("lineB", 108.0, 404.1, 455.3, 10.0),
        ];
        let ordered = TextPipeline::new()
            .process(spans, ReadingOrderContext::new())
            .unwrap();
        let order: Vec<&str> = ordered.iter().map(|o| o.span.text.as_str()).collect();
        let at_text = |t: &str| order.iter().position(|s| *s == t).unwrap();
        let (end, script, rest) = (at_text("lineA-"), at_text("scriptB"), at_text("lineB"));
        assert!(
            !(end < script && script < rest),
            "the script is not between the halves of the word: {order:?}"
        );
        let numbers: Vec<usize> = ordered.iter().map(|o| o.reading_order).collect();
        assert_eq!(numbers, (0..ordered.len()).collect::<Vec<_>>());
    }

    /// A note set small in the margin beside the line that ends a hyphenated
    /// word is read after that line, not between the halves of the word.
    #[test]
    fn test_a_margin_note_between_a_hyphen_and_its_word_is_read_after_the_line() {
        let mut spans = vec![
            at("and its normal form includes sen-", 100.0, 300.0, 500.0, 10.0),
            at("phrase", 30.0, 30.0, 492.0, 7.0),
            at("tence breaking into units", 100.0, 200.0, 488.0, 10.0),
            at("splitting", 30.0, 40.0, 484.0, 7.0),
            at("using cues like stops", 100.0, 180.0, 476.0, 10.0),
        ];
        assert!(read_a_wrapped_words_end_before_notes(&mut spans, |s| s));
        let order: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(order[1], "tence breaking into units", "{order:?}");
        assert_eq!(order[2], "phrase", "{order:?}");
    }

    /// A run of the hyphen's size starting with a capital, or no run of
    /// another size between, moves nothing.
    #[test]
    fn test_a_wrap_with_nothing_between_or_a_capital_next_moves_nothing() {
        let mut spans = vec![
            at("a word cut by a line end-", 100.0, 300.0, 500.0, 10.0),
            at("note", 30.0, 30.0, 492.0, 7.0),
            at("Next sentence opens", 100.0, 200.0, 488.0, 10.0),
        ];
        assert!(!read_a_wrapped_words_end_before_notes(&mut spans, |s| s));
        let mut spans = vec![
            at("a word cut by a line end-", 100.0, 300.0, 500.0, 10.0),
            at("ing goes on here", 100.0, 200.0, 488.0, 10.0),
        ];
        assert!(!read_a_wrapped_words_end_before_notes(&mut spans, |s| s));
    }

    /// A ruled line drawn as a run of dashes is not a word cut at a line end:
    /// a small piece inside it keeps its place.
    #[test]
    fn test_a_run_of_dashes_is_not_taken_for_a_hyphenated_word() {
        let mut spans = vec![
            at("--------", 108.0, 200.0, 466.2, 10.0),
            at("scriptB", 150.0, 4.3, 464.6, 7.0),
        ];
        let moved = keep_contained_scripts_out_of_hyphenated_words(&mut spans, |s| s);
        assert!(!moved);
        assert_eq!(spans[0].text, "--------");
    }

    /// A line set beside a drop cap shares a span with the initial, whose size is
    /// the run's. It is a whole line, not a script of that run, so the lines keep
    /// their order.
    #[test]
    fn test_lines_beside_a_drop_cap_are_not_taken_for_scripts_of_its_run() {
        let mut spans = vec![
            at("The quiet art of slow read-", 42.0, 130.2, 377.0, 60.0),
            at("ing and calm study lets us", 82.0, 93.2, 366.0, 9.0),
            at("see a little further into", 82.0, 79.5, 355.0, 9.0),
            at("the minds of others", 82.0, 69.2, 344.0, 9.0),
        ];
        let moved = keep_contained_scripts_out_of_hyphenated_words(&mut spans, |s| s);
        assert!(!moved);
        let order: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(order[2], "see a little further into", "{order:?}");
    }
}

#[cfg(test)]
mod page_chrome_tests {
    use super::*;
    use crate::model::{ArtifactType, PaginationSubtype};

    fn run(text: &str, y: f32, artifact: Option<ArtifactType>) -> TextSpan {
        TextSpan {
            text: text.to_string(),
            font_size: 10.0,
            bbox: crate::geometry::Rect::new(72.0, y, 100.0, 10.0),
            artifact_type: artifact,
            ..TextSpan::default()
        }
    }

    #[test]
    fn test_page_chrome_takes_its_edge_from_its_role_or_its_half_of_the_page() {
        let middle = ChromeExtent { lo: 0.0, hi: 800.0 };
        let pagination = |s| Some(ArtifactType::Pagination(s));
        // A declared role names the edge, for a run in that edge's band.
        assert_eq!(
            page_chrome_edge(&run("h", 760.0, pagination(PaginationSubtype::Header)), middle),
            Some(PageEdge::Head)
        );
        assert_eq!(
            page_chrome_edge(&run("f", 30.0, pagination(PaginationSubtype::Footer)), middle),
            Some(PageEdge::Foot)
        );
        // A declared head drawn at the foot, or a block marked pagination in
        // the middle of the page, is not moved.
        assert_eq!(
            page_chrome_edge(&run("h", 30.0, pagination(PaginationSubtype::Header)), middle),
            None
        );
        assert_eq!(
            page_chrome_edge(&run("t", 600.0, pagination(PaginationSubtype::Header)), middle),
            None
        );
        assert_eq!(
            page_chrome_edge(&run("t", 600.0, pagination(PaginationSubtype::Other)), middle),
            None
        );
        // No role: the half of the page.
        assert_eq!(
            page_chrome_edge(&run("n", 30.0, pagination(PaginationSubtype::PageNumber)), middle),
            Some(PageEdge::Foot)
        );
        assert_eq!(
            page_chrome_edge(&run("r", 760.0, Some(ArtifactType::InferredRunningLine)), middle),
            Some(PageEdge::Head)
        );
        assert_eq!(
            page_chrome_edge(&run("o", 395.0, pagination(PaginationSubtype::Other)), middle),
            None,
            "across the middle"
        );
        // Not chrome of an edge.
        assert_eq!(
            page_chrome_edge(&run("w", 760.0, pagination(PaginationSubtype::Watermark)), middle),
            None
        );
        assert_eq!(page_chrome_edge(&run("b", 760.0, None), middle), None);
        assert_eq!(page_chrome_edge(&run("l", 760.0, Some(ArtifactType::Layout)), middle), None);
    }

    fn sized(text: &str, x: f32, y: f32, size: f32) -> TextSpan {
        TextSpan {
            text: text.to_string(),
            font_size: size,
            bbox: crate::geometry::Rect::new(x, y, 6.0 * size, size),
            ..TextSpan::default()
        }
    }

    #[test]
    fn test_blocks_side_by_side_in_a_page_order_are_each_read_whole() {
        // A title and the small lines beside it in row order, then a body
        // line well below them, which no block reaches.
        let mut runs = vec![
            sized("first small line", 450.0, 826.0, 10.0),
            sized("Title in a large face", 50.0, 822.0, 20.0),
            sized("second small line", 450.0, 817.0, 10.0),
            sized("third small line", 450.0, 808.0, 10.0),
            sized("body", 50.0, 700.0, 10.0),
        ];
        assert!(read_side_by_side_blocks_in_rows(&mut runs, |s| s));
        let order: Vec<&str> = runs.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(
            order,
            [
                "Title in a large face",
                "first small line",
                "second small line",
                "third small line",
                "body"
            ]
        );
        // Read whole already: nothing moves.
        assert!(!read_side_by_side_blocks_in_rows(&mut runs, |s| s));
        // One line across a gap: no stacked block, nothing moves.
        let mut line = vec![
            sized("left end", 50.0, 760.0, 9.0),
            sized("middle", 250.0, 760.0, 9.0),
            sized("right end", 450.0, 760.0, 9.0),
        ];
        assert!(!read_side_by_side_blocks_in_rows(&mut line, |s| s));
        // A table's rows set at 1.2 em: each row's cells share a baseline
        // across the gap, and the rows keep their order.
        let mut table = Vec::new();
        for (k, y) in [700.0f32, 688.0, 676.0].iter().enumerate() {
            table.push(sized(&format!("label {k}"), 50.0, *y, 10.0));
            table.push(sized(&format!("value {k}"), 330.0, *y, 10.0));
        }
        let before: Vec<String> = table.iter().map(|s| s.text.clone()).collect();
        assert!(!read_side_by_side_blocks_in_rows(&mut table, |s| s));
        assert_eq!(table.iter().map(|s| s.text.clone()).collect::<Vec<_>>(), before);
        // Vertical writing: not blocks along x.
        let mut vertical = vec![
            sized("first small line", 450.0, 826.0, 10.0),
            sized("Title in a large face", 50.0, 822.0, 20.0),
            sized("second small line", 450.0, 817.0, 10.0),
        ];
        for s in &mut vertical {
            s.wmode = 1;
        }
        assert!(!read_side_by_side_blocks_whole(&mut vertical, |s| s));
        // Labels of one size, stacked in one box beside a label in another:
        // a form's layout, read as before.
        let mut form = vec![
            sized("Foreign label", 50.0, 700.0, 7.0),
            sized("Side label", 300.0, 698.0, 7.0),
            sized("Second language label", 50.0, 692.0, 7.0),
        ];
        assert!(!read_side_by_side_blocks_in_rows(&mut form, |s| s));
    }

    #[test]
    fn test_chrome_sharing_its_line_with_content_keeps_its_place() {
        let foot_half =
            run("Rev 2 page 7", 30.0, Some(ArtifactType::Pagination(PaginationSubtype::Footer)));
        let lone_foot =
            run("Form line", 10.0, Some(ArtifactType::Pagination(PaginationSubtype::Footer)));
        let body = run("body", 400.0, None);
        let mut claimed_half = run("Company confidential", 31.0, None);
        claimed_half.mcid = Some(4);
        let items = vec![foot_half.clone(), body.clone(), lone_foot.clone()];
        // The claimed half of the line is among the others.
        let edges =
            page_chrome_edges(&items, [&claimed_half], ChromeExtent { lo: 0.0, hi: 800.0 }, |s| s);
        assert_eq!(edges, vec![None, None, Some(PageEdge::Foot)]);
        // Without it, the half line is a foot like the other.
        let edges = page_chrome_edges(
            &items,
            std::iter::empty(),
            ChromeExtent { lo: 0.0, hi: 800.0 },
            |s| s,
        );
        assert_eq!(edges, vec![Some(PageEdge::Foot), None, Some(PageEdge::Foot)]);
    }

    #[test]
    fn test_claimed_content_is_no_edge_of_the_page() {
        let mut claimed = run("r", 760.0, Some(ArtifactType::InferredRunningLine));
        claimed.mcid = Some(3);
        assert_eq!(page_chrome_edge(&claimed, ChromeExtent { lo: 0.0, hi: 800.0 }), None);
        let blank = run(" ", 760.0, Some(ArtifactType::Pagination(PaginationSubtype::Header)));
        assert_eq!(
            page_chrome_edge(&blank, ChromeExtent { lo: 0.0, hi: 800.0 }),
            None,
            "white space is no line of chrome"
        );
        assert!(is_page_chrome(&run("h", 760.0, Some(ArtifactType::InferredRunningLine))));
        assert!(!is_page_chrome(&run(
            "w",
            760.0,
            Some(ArtifactType::Pagination(PaginationSubtype::Watermark))
        )));
        assert!(!is_page_chrome(&run("b", 760.0, None)));
        assert!(!is_page_chrome(&run(
            " ",
            760.0,
            Some(ArtifactType::Pagination(PaginationSubtype::Header))
        )));
    }

    #[test]
    fn test_page_chrome_moves_to_the_edges_and_the_rest_keeps_its_order() {
        let mut runs = vec![
            run("body one", 600.0, None),
            run("foot", 30.0, Some(ArtifactType::Pagination(PaginationSubtype::Footer))),
            run("body two", 500.0, None),
            run("head", 760.0, Some(ArtifactType::Pagination(PaginationSubtype::Header))),
            run("body three", 400.0, None),
        ];
        assert!(place_page_chrome_at_edges(&mut runs, |s| s));
        let order: Vec<&str> = runs.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(order, ["head", "body one", "body two", "body three", "foot"]);
        assert!(!place_page_chrome_at_edges(&mut runs, |s| s), "nothing left to move");
        // About the page's middle, not the part's: a folio and a foot line
        // are both below the page's middle.
        let mut part = vec![
            run("folio", 60.0, Some(ArtifactType::Pagination(PaginationSubtype::PageNumber))),
            run("widget value", 300.0, None),
            run("foot line", 40.0, Some(ArtifactType::InferredRunningLine)),
        ];
        assert!(place_page_chrome_at_edges_about(
            &mut part,
            ChromeExtent { lo: 0.0, hi: 800.0 },
            |s| s
        ));
        let order: Vec<&str> = part.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(order, ["widget value", "folio", "foot line"]);
        assert_eq!(chrome_extent(&[] as &[TextSpan]), None);
    }
}
