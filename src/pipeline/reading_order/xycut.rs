//! XY-Cut recursive spatial partitioning for multi-column text layout.
//!
//! This module implements the XY-Cut algorithm per PDF Spec Section 9.4 for
//! recursive geometric analysis without semantic heuristics. Uses projection
//! profiles to detect column boundaries in complex layouts.
//!
//! Per ISO 32000-1:2008:
//! - Section 9.4: Text Objects and coordinates
//! - Section 14.7: Logical Structure (prefers structure tree when available)
//!
//! # Algorithm Overview
//!
//! 1. Compute horizontal projection (white space density across X)
//! 2. Find valleys (gaps) where density < threshold
//! 3. Split region at widest valley (vertical line)
//! 4. Recursively partition left and right sub-regions
//! 5. Alternate to vertical projection if no horizontal valleys found
//! 6. Base case: Sort spans top-to-bottom, left-to-right
//!
//! # Performance
//!
//! Typical newspaper page: ~100 spans, < 5ms processing time
//! Recursive depth: O(log n) for balanced columns

use super::{ReadingOrderContext, ReadingOrderStrategy};
use crate::error::Result;
use crate::geometry::Rect;
use crate::layout::TextSpan;
use crate::pipeline::{OrderedTextSpan, ReadingOrderInfo};
use crate::text::script_class::display_columns_of;

/// Maximum density-array length for XY-cut projection profiles.
///
/// A normal PDF page is at most a few thousand points wide/tall. This limit of
/// 100 000 bins is generous (≈ 33× a 3000-point A0 page) while being small
/// enough to never cause an allocation problem. Spans whose bounding-box span
/// exceeds this limit are the result of a degenerate CTM; returning `None` from
/// the projection safely skips the split instead of attempting a multi-terabyte
/// allocation that would abort the process via `handle_alloc_error`.
const MAX_PROJECTION_SIZE: usize = 100_000;

/// What the projection profiles of one partition may cost together: 32 million bins,
/// each of which is filled, smoothed over its neighbours and searched, and as many as
/// that again sixteen times over that runs are added to. A page of a few thousand points
/// cut into a thousand regions needs a tenth of it, but each region of a few runs may be
/// [`MAX_PROJECTION_SIZE`] wide.
const MAX_PROJECTION_WORK: usize = 32 * 1024 * 1024 * WORK_PER_BIN;
const WORK_PER_BIN: usize = 16;

/// Takes `work` from what the partition has left for its projections; `false`, and a
/// warning the first time, when that is spent: the region is not cut, as one that is
/// too large for a projection is not.
fn take_projection_work(work: usize) -> bool {
    let left = PROJECTION_WORK_LEFT.get();
    let rest = left.and_then(|left| left.checked_sub(work));
    if left.is_some() && rest.is_none() {
        crate::extractors::warnings::report_content_skipped(
            "XY-cut: the regions of the page are too many and too large to look for columns \
             and rows in all of them"
                .to_string(),
        );
    }
    PROJECTION_WORK_LEFT.set(rest);
    rest.is_some()
}

/// Coarse classification of a region for the multi-column-prose
/// fix. Used to gate the tight-gutter cut: tight cuts are only accepted on
/// regions that *positively* identify as prose, so the same XY-cut recursion
/// no longer corrupts table cells (the lesson — see lines 73–101).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RegionKind {
    /// Tall stack of wide lines OR tall stack of half-column lines with
    /// substantial content per line. Safe to apply tight-gutter cuts.
    Prose,
    /// Short cells in a grid (mean characters per line < 8). Tight cuts
    /// here corrupt cell ordering — the canonical google_doc population
    /// table that reverted v0.3.53's two attempts is the prototype.
    Table,
    /// Anything else — too few lines, mixed shapes, decorative regions.
    /// Default to the behaviour (no tight cut).
    Mixed,
}

/// Contiguous run of bold-or-larger-font spans spanning ≥ 2 visual lines
/// that the XY-cut splitter must treat as an atomic block. Built by
/// `find_heading_runs` BEFORE recursive partitioning,
/// then substituted into the partition input as a single wide synthetic
/// span so cluster-detection / valley-finding can't drive a vertical
/// cut THROUGH a wrapped heading.
///
/// After partition completes, `expand_blocks` projects the synthetic
/// placeholder back into its constituent original spans, preserving
/// each span's per-glyph metadata for downstream consumers
/// (markdown converter heading-level inference, layout-preserving
/// DOCX export, etc.).
#[derive(Debug, Clone)]
struct HeadingRun {
    /// Indices into the original `&[TextSpan]` slice, in reading order
    /// (top-to-bottom, left-to-right within a line).
    span_indices: Vec<usize>,
    /// Union of the constituent spans' bboxes. Substituted for each
    /// individual bbox during partition so the heading appears as one
    /// wide bbox.
    combined_bbox: Rect,
}

/// Union of the bboxes of `spans[indices]`. Empty index list yields a
/// zero-sized rect at the origin (never built in practice — guarded by
/// the caller).
fn union_bboxes(spans: &[TextSpan], indices: &[usize]) -> Rect {
    let mut x_min = f32::MAX;
    let mut y_min = f32::MAX;
    let mut x_max = f32::MIN;
    let mut y_max = f32::MIN;
    for &i in indices {
        let b = spans[i].bbox;
        x_min = x_min.min(b.left());
        x_max = x_max.max(b.right());
        y_min = y_min.min(b.top());
        y_max = y_max.max(b.bottom());
    }
    if x_min == f32::MAX {
        return Rect::default();
    }
    Rect::from_points(x_min, y_min, x_max, y_max)
}

/// XY-Cut recursive spatial partitioning strategy.
///
/// Detects columns using projection profiles and white space analysis.
/// Suitable for newspapers, academic papers, and multi-column layouts.
pub struct XYCutStrategy {
    /// Minimum number of spans in a region before attempting split (default: 5).
    /// Prevents excessive recursion on small regions.
    pub min_spans_for_split: usize,

    /// Valley threshold as fraction of peak projection density (default: 0.3).
    /// Lower values detect narrower gutters, higher values only detect wide gaps.
    pub valley_threshold: f32,

    /// Minimum valley width in points (default: 15.0).
    /// Prevents detecting single-character gaps as column boundaries.
    pub min_valley_width: f32,

    /// Enable horizontal partitioning first, fallback to vertical (default: true).
    ///
    /// Per PDF Spec ISO 32000-1:2008 §14.8.4 (Logical Structure reading order),
    /// column detection is the primary purpose of XY-Cut — horizontal-first
    /// (vertical cut line) splits columns before rows, matching Western
    /// top-down-left-to-right reading order in multi-column documents.
    /// Callers with row-dominant layouts can override via
    /// `with_prefer_horizontal(false)`.
    pub prefer_horizontal: bool,
}

thread_local! {
    /// The direction of the page an XY-cut is partitioning, once a column
    /// cut has asked for it: every run of the page is counted once per
    /// partition, not once per cut. `None` outside a partition, where
    /// nothing is kept.
    static PAGE_IS_RTL: std::cell::Cell<Option<Option<bool>>> = const { std::cell::Cell::new(None) };
    /// What is left of [`MAX_PROJECTION_WORK`], until more is asked for than that.
    static PROJECTION_WORK_LEFT: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(Some(MAX_PROJECTION_WORK)) };
    /// How many times this thread has counted a page's letters for its
    /// direction.
    #[cfg(test)]
    static PAGE_DIRECTION_COUNTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// How many partitions of a page this thread has begun.
    #[cfg(test)]
    static PARTITIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A page's drawn horizontal rules as the column cut reads them.
enum PageRules {
    /// None asked for: a heading never stops a cut for want of rules.
    Unknown,
    /// Fetched only when a heading asks: the first ask is noted, and the
    /// ordering is worked out again with the rules.
    Deferred { asked: bool },
    /// The rules, each `(x_min, x_max, y)`, sorted by `y`.
    Known(Vec<(f32, f32, f32)>),
}

thread_local! {
    /// The drawn horizontal rules of the page being ordered, for the length
    /// of one [`XYCutStrategy::order_spans_with_rules`].
    static PAGE_RULES: std::cell::RefCell<PageRules> =
        const { std::cell::RefCell::new(PageRules::Unknown) };
}

/// The page's rules for the length of one ordering; the outer ordering's
/// are back when it ends.
struct PageRulesScope(Option<PageRules>);

impl PageRulesScope {
    fn enter(rules: PageRules) -> Self {
        Self(Some(PAGE_RULES.with(|r| r.replace(rules))))
    }
}

impl Drop for PageRulesScope {
    fn drop(&mut self) {
        if let Some(outer) = self.0.take() {
            PAGE_RULES.with(|r| *r.borrow_mut() = outer);
        }
    }
}

/// Whether a rule reaching from at most `lo` to at least `hi` is drawn at a
/// height in `y_lo..=y_hi`. Notes the ask where the rules are not fetched yet.
fn ruled_across(lo: f32, hi: f32, y_lo: f32, y_hi: f32) -> bool {
    PAGE_RULES.with(|r| match &mut *r.borrow_mut() {
        PageRules::Unknown => false,
        PageRules::Deferred { asked } => {
            *asked = true;
            false
        },
        PageRules::Known(rules) => {
            let from = rules.partition_point(|r| r.2 < y_lo);
            rules[from..]
                .iter()
                .take_while(|r| r.2 <= y_hi)
                .any(|r| r.0 <= lo && r.1 >= hi)
        },
    })
}

/// One partition of a page: the page's direction is worked out at most
/// once within it. A partition begun inside another (another page's) has a
/// direction of its own, and the outer one's is back when it ends.
struct PageDirectionScope(Option<Option<bool>>);

impl PageDirectionScope {
    fn enter() -> Self {
        #[cfg(test)]
        PARTITIONS.with(|n| n.set(n.get() + 1));
        let outer = PAGE_IS_RTL.with(|d| d.replace(Some(None)));
        if outer.is_none() {
            PROJECTION_WORK_LEFT.set(Some(MAX_PROJECTION_WORK));
        }
        Self(outer)
    }
}

impl Drop for PageDirectionScope {
    fn drop(&mut self) {
        PAGE_IS_RTL.with(|d| d.set(self.0));
        if self.0.is_none() {
            PROJECTION_WORK_LEFT.set(Some(MAX_PROJECTION_WORK));
        }
    }
}

/// Whether the page's letters are mostly right-to-left
/// ([`crate::text::rtl_detector::is_rtl_dominant`]), counted once per
/// partition.
fn page_is_rtl_dominant(all_spans: &[TextSpan]) -> bool {
    let kept = PAGE_IS_RTL.with(|d| d.get());
    if let Some(Some(rtl)) = kept {
        return rtl;
    }
    #[cfg(test)]
    PAGE_DIRECTION_COUNTS.with(|n| n.set(n.get() + 1));
    let rtl = crate::text::rtl_detector::is_rtl_dominant(all_spans.iter().map(|s| s.text.as_str()));
    if kept.is_some() {
        PAGE_IS_RTL.with(|d| d.set(Some(Some(rtl))));
    }
    rtl
}

/// Cap on `partition_indexed` recursion depth. Real layouts nest only a few
/// splits deep; this bound only fires on the singleton-peel pathology (many
/// distinct-Y header/footer strips) where unbounded depth is O(n² log n). Set
/// high enough that no real document reaches it.
const MAX_PARTITION_DEPTH: u32 = 64;

/// How far a run must reach past a column cut, in points, to count as drawn
/// across it rather than overhanging it by a glyph.
const STRADDLE_TOL: f32 = 10.0;

impl Default for XYCutStrategy {
    fn default() -> Self {
        Self {
            min_spans_for_split: 5,
            valley_threshold: 0.3,
            // 15pt. A fix for multi-column prose interleaving was
            // attempted TWICE and REVERTED both times — each time it
            // corrupted the digits of a table's numeric cells by
            // reordering them:
            //
            //   Attempt 1 — lower min_valley_width 15 -> 12 so the tight
            //   ~12pt two-column gutter is detected. Also split the
            //   table's ~12pt inter-cell gaps -> reordered digits.
            //
            //   Attempt 2 — a structural find_two_column_prose_split
            //   (exactly-two recurring left-edge clusters, wide columns,
            //   clean gutter) tried before the single-column check. It
            //   never fired on a two-column report's WHOLE page (three
            //   left-edge clusters: full-width intro/footer + left column
            //   + right column, because is_single_column blocks band
            //   separation first), yet it DID fire on a 2-column
            //   sub-region of an exported document's table and reordered
            //   cells.
            //
            // Root cause: the same XY-Cut machinery orders both
            // prose-columns and table-cells. Any sensitivity increase
            // that catches tight 2-column prose also splits
            // table cells and corrupts data. A correct fix needs a
            // real table-vs-prose classifier (column cells are short
            // values; prose columns are tall stacks of wide lines) AND
            // recursive band-separation of full-width header/footer rows
            // before column detection — a substantial XY-Cut redesign,
            // not a local tweak.
            min_valley_width: 15.0,
            prefer_horizontal: true,
        }
    }
}

impl XYCutStrategy {
    /// Create a new XY-Cut strategy with default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create with custom valley threshold (0.0-1.0).
    pub fn with_valley_threshold(mut self, threshold: f32) -> Self {
        self.valley_threshold = threshold.clamp(0.0, 1.0);
        self
    }

    /// Create with custom minimum valley width.
    pub fn with_min_valley_width(mut self, width: f32) -> Self {
        self.min_valley_width = width.max(1.0);
        self
    }

    /// Enable or disable horizontal partitioning first preference.
    pub fn with_prefer_horizontal(mut self, prefer: bool) -> Self {
        self.prefer_horizontal = prefer;
        self
    }

    /// Core recursive partitioning algorithm.
    ///
    /// Public for use by MarkdownConverter's ColumnAware reading order mode.
    ///
    ///runs a pre-pass that detects multi-line heading runs
    /// (bold or larger-than-body font, ≥ 2 wrapped lines with matching
    /// X-extent) and locks them as atomic blocks the recursive splitter
    /// cannot split. Without this, a wrapped heading whose tail lines
    /// Y-overlap with adjacent-column dense content (table caption, table
    /// row, image label) gets bucketed across columns: line 1 glued to the
    /// body paragraph, line 2..N orphaned into the wrong block — and the
    /// markdown converter then promotes the orphan tail to a phantom
    /// heading (`### …`) in the wrong location.
    pub fn partition_region(&self, spans: &[TextSpan]) -> Vec<Vec<TextSpan>> {
        crate::utils::with_row_memo(spans, || self.partition_region_rows_kept(spans))
    }

    /// [`Self::partition_region`] inside its row memo.
    fn partition_region_rows_kept(&self, spans: &[TextSpan]) -> Vec<Vec<TextSpan>> {
        let heading_runs = self.find_heading_runs(spans);
        if heading_runs.is_empty() {
            // Hot path: no headings found, skip the synthesize/expand
            // pair entirely so the cost is bounded to one O(n log n) sort
            // inside find_heading_runs.
            let indices: Vec<usize> = (0..spans.len()).collect();
            let index_groups = self.partition_indexed(spans, &indices);
            return index_groups
                .into_iter()
                .map(|group| group.into_iter().map(|i| spans[i].clone()).collect())
                .collect();
        }

        // Build synthetic span list: each heading run collapses to ONE
        // wide span carrying the union bbox; non-heading spans pass
        // through unchanged. The synthetic list is shorter than the
        // original by (sum_of_run_sizes - num_runs).
        let (synthetic, synthetic_origin) = self.synthesize_for_partition(spans, &heading_runs);
        let synth_indices: Vec<usize> = (0..synthetic.len()).collect();
        let synth_groups = crate::utils::with_row_memo(&synthetic, || {
            self.partition_indexed(&synthetic, &synth_indices)
        });

        // Project synthetic-space groups back into original-span space:
        // each synthetic span that came from a heading run gets expanded
        // back into its constituent original spans (in their original
        // reading-order sequence within the run).
        self.expand_blocks(synth_groups, spans, &synthetic_origin)
    }

    /// Detect contiguous bold/large-font runs that span ≥ 2 lines with
    /// matching X-extent (i.e. wrapped subsection headings).
    ///
    /// Per the fix-543 plan §A.2: two adjacent spans (in reading
    /// order) are considered to belong to the same heading run when
    /// ALL of the following hold:
    ///
    /// 1. Both are heading-like (bold, OR font_size > median × 1.15).
    /// 2. Same font_size (within 0.5 pt epsilon).
    /// 3. Same bold flag.
    /// 4. Next span is aligned with the previous one: its left edge within
    ///    6 pt of the previous left edge (wrapped heading lines often
    ///    re-indent by up to ~6pt), or its centre within that of the
    ///    previous line (a centred title).
    /// 5. Next span sits ≤ 1.5 × line-height below the previous span
    ///    (a single-line gap; double-line gaps are paragraph breaks).
    ///
    /// `median_font_size` is computed across non-bold spans so heavy
    /// bold runs don't bias the body-size estimate upward.
    fn find_heading_runs(&self, spans: &[TextSpan]) -> Vec<HeadingRun> {
        self.heading_runs(spans, true)
    }

    /// [`Self::find_heading_runs`]; with `skip_without_a_pair` off it snaps
    /// the page's rows even where no two heading-like runs could join (the
    /// tests' oracle).
    fn heading_runs(&self, spans: &[TextSpan], skip_without_a_pair: bool) -> Vec<HeadingRun> {
        if spans.len() < 2 {
            return Vec::new();
        }

        // Median body font size from NON-bold spans only. Bold spans
        // typically sit at heading sizes (bigger than body), so including
        // them biases the median high and we'd miss bold headings whose
        // size sits between body and the heavier weight tier.
        let mut non_bold_sizes: Vec<f32> = spans
            .iter()
            .filter(|s| !s.font_weight.is_bold())
            .map(|s| s.font_size)
            .filter(|&sz| sz > 0.0)
            .collect();
        let median_body = if non_bold_sizes.is_empty() {
            // Fallback: all spans bold (or zero-size). Use overall median.
            let mut sizes: Vec<f32> = spans
                .iter()
                .map(|s| s.font_size)
                .filter(|&sz| sz > 0.0)
                .collect();
            if sizes.is_empty() {
                return Vec::new();
            }
            sizes.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
            sizes[sizes.len() / 2]
        } else {
            non_bold_sizes.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
            non_bold_sizes[non_bold_sizes.len() / 2]
        };
        let heading_size_floor = median_body * 1.15;

        let is_heading_like =
            |s: &TextSpan| -> bool { s.font_weight.is_bold() || s.font_size > heading_size_floor };
        if skip_without_a_pair && !may_hold_a_wrapped_heading(spans, &is_heading_like) {
            return Vec::new();
        }

        // Sort indices by reading order: the row a span is printed on, top
        // of the page first, then x. The row is `snap_baselines_to_rows`',
        // not the span's own top: an OCR layer sets each word of a line on
        // its own fitted baseline, and sorted by exact top the words of one
        // 20 pt title line rising 2 pt across the page were gathered right
        // to left and, their tops rounding to three distinct lines, locked
        // into a "wrapped" heading run in that order.
        let all: Vec<usize> = (0..spans.len()).collect();
        let row_baseline = crate::utils::snap_baselines_to_rows(spans, &all);
        let mut order: Vec<usize> = all;
        order.sort_by(|&a, &b| {
            crate::utils::row_band_then_x(
                row_baseline[a],
                spans[a].bbox.left(),
                row_baseline[b],
                spans[b].bbox.left(),
            )
            .then_with(|| crate::utils::safe_float_cmp(spans[b].bbox.y, spans[a].bbox.y))
        });

        // Cluster reading-order-adjacent heading-like spans into runs.
        // The same line may carry multiple bold spans (one per Tj
        // segment); we collapse runs across lines, not within a line.
        /// How far apart, in em, two segments of one heading line may stand:
        /// a few word spaces, as between a section number and its title (a
        /// quad of space is one em, a double quad two). A layout heuristic: the
        /// specification does not say what a heading line is, and a gutter
        /// under two ems (narrow journals set them near one) is not told from
        /// the space in a heading by this gap alone.
        const SAME_LINE_SEGMENT_GAP_EM: f32 = 2.0;
        let indent_tolerance = 6.0_f32;
        let font_eps = 0.5_f32;
        let mut runs: Vec<Vec<usize>> = Vec::new();
        let mut current: Vec<usize> = Vec::new();

        for &idx in &order {
            let span = &spans[idx];
            if !is_heading_like(span) {
                if !current.is_empty() {
                    runs.push(std::mem::take(&mut current));
                }
                continue;
            }

            if current.is_empty() {
                current.push(idx);
                continue;
            }

            let last_idx = *current.last().unwrap();
            let last = &spans[last_idx];

            // (2) same font size, (3) same bold flag.
            let size_ok = (span.font_size - last.font_size).abs() <= font_eps;
            let bold_ok = span.font_weight.is_bold() == last.font_weight.is_bold();

            // Same line: the same row — fold without applying the
            // indent/leading checks (both spans belong to the SAME
            // wrapped-heading line, e.g. two bold Tj segments).
            //
            // And close to it: the segments of one heading line stand a word
            // space or two apart, where a run across a column gap belongs to
            // the other column, whose lines it must not be gathered with.
            let gap = span.bbox.left() - last.bbox.right();
            let same_line = row_baseline[idx] == row_baseline[last_idx]
                && gap <= SAME_LINE_SEGMENT_GAP_EM * span.font_size.max(last.font_size);

            if size_ok && bold_ok && same_line {
                current.push(idx);
                continue;
            }

            // Different line: enforce indent (4) + leading (5).
            // line_height = max of the two spans' bbox heights, plus a
            // floor of font_size to handle ascender-only / descender-only
            // glyphs with collapsed bboxes.
            let line_h = last
                .bbox
                .height
                .max(span.bbox.height)
                .max(last.font_size)
                .max(1.0);
            let leading_tolerance = line_h * 1.5;

            // PDF coords: y grows up, so the wrapped line sits at a
            // SMALLER bbox.top than the previous line. The gap between
            // last's bottom and span's top should fit inside the leading
            // tolerance.
            let last_bottom = last.bbox.top(); // smaller-Y edge in PDF coords (see find_vertical_split comment)
            let span_top = span.bbox.top();
            let vertical_gap = (last_bottom - span_top).abs();

            // A wrapped line is aligned with the line before it either on
            // the left edge (a ragged heading) or on the centre (a centred
            // title, whose second line is a short run in the middle of the
            // measure — an ACM paper's `Workflows` under its first line).
            let left_aligned = (span.bbox.left() - last.bbox.left()).abs() <= indent_tolerance;
            let centre = |b: &Rect| b.left() + b.width / 2.0;
            let centred = (centre(&span.bbox) - centre(&last.bbox)).abs()
                <= indent_tolerance.max(0.5 * span.font_size);
            let indent_ok = left_aligned || centred;
            let leading_ok = vertical_gap <= leading_tolerance;

            if size_ok && bold_ok && indent_ok && leading_ok {
                current.push(idx);
            } else {
                runs.push(std::mem::take(&mut current));
                current.push(idx);
            }
        }
        if !current.is_empty() {
            runs.push(current);
        }

        // A run becomes a HeadingRun only when it spans ≥ 2 distinct
        // lines. Single-line bold spans (inline emphasis, lone short
        // headings) don't need locking — XY-cut handles them correctly
        // already, and locking them would be a no-op for the splitter
        // but adds overhead.
        runs.into_iter()
            .filter_map(|span_indices| {
                if span_indices.len() < 2 {
                    return None;
                }
                let mut distinct_lines = std::collections::BTreeSet::new();
                for &i in &span_indices {
                    distinct_lines.insert(row_baseline[i].to_bits());
                }
                if distinct_lines.len() < 2 {
                    return None;
                }
                Some(HeadingRun {
                    combined_bbox: union_bboxes(spans, &span_indices),
                    span_indices,
                })
            })
            .collect()
    }

    /// The XY-cut order of `spans`, the spans moved into it rather than
    /// copied: the order [`Self::apply_with_tails`] gives with `tails`,
    /// without its reading-order records. A run the groups name twice keeps
    /// its first place, and one they leave out is dropped, as there.
    ///
    /// With `tails` off each run is read in the column its left edge puts it
    /// in: no line tail is moved back across a column cut
    /// (`keep_line_tails_left`). That is the geometric order of a tagged
    /// page, which places each marked-content sequence by where its runs
    /// land in it. Moving a line's tail back to the line's column is a
    /// reading decision, taken on the order that is read; taken on the order
    /// the tags were weighed against, it moved a sequence across the page's
    /// widest gap, and a form whose tags read its panels in order was read by
    /// geometry, the panels' headings interleaved.
    #[cfg(test)]
    pub(crate) fn order_spans(&self, spans: Vec<TextSpan>, tails: bool) -> Vec<TextSpan> {
        self.order_spans_with_rules(spans, tails, None::<fn() -> Vec<(f32, f32, f32)>>)
    }

    /// [`order_spans`](Self::order_spans), reading the page's drawn
    /// horizontal rules where a heading across a cut asks for them (see the
    /// ruled band in the column cut). `rules` gives them, each
    /// `(x_min, x_max, y)`; it is called only on a page where a heading
    /// asks, and the order is then worked out again with them.
    pub(crate) fn order_spans_with_rules(
        &self,
        mut spans: Vec<TextSpan>,
        tails: bool,
        rules: Option<impl FnOnce() -> Vec<(f32, f32, f32)>>,
    ) -> Vec<TextSpan> {
        let order_of = |spans: &[TextSpan]| {
            crate::utils::with_row_memo(spans, || self.order_indices(spans, tails))
        };
        let index_groups = match rules {
            None => order_of(&spans),
            Some(rules) => {
                let (groups, asked) = {
                    let _scope = PageRulesScope::enter(PageRules::Deferred { asked: false });
                    let groups = order_of(&spans);
                    let asked = PAGE_RULES
                        .with(|r| matches!(*r.borrow(), PageRules::Deferred { asked: true }));
                    (groups, asked)
                };
                if asked {
                    let mut rules = rules();
                    rules.retain(|r| r.0.is_finite() && r.1.is_finite() && r.2.is_finite());
                    rules.sort_by(|a, b| a.2.total_cmp(&b.2));
                    let _scope = PageRulesScope::enter(PageRules::Known(rules));
                    order_of(&spans)
                } else {
                    groups
                }
            },
        };
        let mut placed = vec![false; spans.len()];
        let order: Vec<usize> = index_groups
            .iter()
            .flatten()
            .copied()
            .filter(|&i| !std::mem::replace(&mut placed[i], true))
            .collect();
        if order.len() != spans.len() {
            let mut slots: Vec<Option<TextSpan>> = spans.into_iter().map(Some).collect();
            return order.iter().filter_map(|&i| slots[i].take()).collect();
        }
        // Every run once: put `spans[order[k]]` at `k`, a cycle at a time.
        let mut done = vec![false; order.len()];
        for start in 0..order.len() {
            if done[start] {
                continue;
            }
            let mut at = start;
            loop {
                done[at] = true;
                let from = order[at];
                if from == start {
                    break;
                }
                spans.swap(at, from);
                at = from;
            }
        }
        spans
    }

    /// Build a synthetic span list where each detected `HeadingRun`
    /// collapses to ONE wide synthetic span carrying the union bbox.
    /// Non-heading spans pass through unchanged.
    ///
    /// Returns:
    /// - `synthetic`: the input to `partition_indexed`.
    /// - `synthetic_origin[k]`: indices of ORIGINAL spans backing
    ///   synthetic span `k`. Length 1 for pass-throughs, ≥ 2 for
    ///   heading-run placeholders. Used by `expand_blocks` to project
    ///   partition output back into original-span space.
    fn synthesize_for_partition(
        &self,
        spans: &[TextSpan],
        runs: &[HeadingRun],
    ) -> (Vec<TextSpan>, Vec<Vec<usize>>) {
        // Mark each original span with the heading-run it belongs to
        // (or None for pass-through).
        let mut in_run: Vec<Option<usize>> = vec![None; spans.len()];
        for (r_idx, run) in runs.iter().enumerate() {
            for &i in &run.span_indices {
                in_run[i] = Some(r_idx);
            }
        }

        let mut synthetic: Vec<TextSpan> = Vec::with_capacity(spans.len());
        let mut origins: Vec<Vec<usize>> = Vec::with_capacity(spans.len());
        let mut emitted_run = vec![false; runs.len()];

        for (i, span) in spans.iter().enumerate() {
            match in_run[i] {
                None => {
                    synthetic.push(span.clone());
                    origins.push(vec![i]);
                },
                Some(r_idx) if !emitted_run[r_idx] => {
                    // Emit the run as a synthetic placeholder at the
                    // position of its first-encountered span.
                    let run = &runs[r_idx];
                    let mut placeholder = span.clone();
                    placeholder.bbox = run.combined_bbox;
                    // Concatenate the run's text with single spaces so
                    // is_single_column_region's core-width estimate is
                    // proportional to the actual heading length, not the
                    // single first-line fragment.
                    let mut combined_text = String::new();
                    for (k, &si) in run.span_indices.iter().enumerate() {
                        if k > 0 {
                            combined_text.push(' ');
                        }
                        combined_text.push_str(&spans[si].text);
                    }
                    placeholder.text = combined_text;
                    synthetic.push(placeholder);
                    origins.push(run.span_indices.clone());
                    emitted_run[r_idx] = true;
                },
                Some(_) => { /* already emitted — skip later spans of the run */ },
            }
        }

        (synthetic, origins)
    }

    /// Project partition groups from synthetic-span space back into
    /// original-span space, expanding each heading-run placeholder into
    /// its constituent original spans (in their original ordering).
    fn expand_blocks(
        &self,
        synth_groups: Vec<Vec<usize>>,
        original: &[TextSpan],
        synthetic_origin: &[Vec<usize>],
    ) -> Vec<Vec<TextSpan>> {
        synth_groups
            .into_iter()
            .map(|group| {
                let mut out = Vec::with_capacity(group.len());
                for synth_idx in group {
                    for &orig_idx in &synthetic_origin[synth_idx] {
                        out.push(original[orig_idx].clone());
                    }
                }
                out
            })
            .collect()
    }

    /// Index-based recursive partitioning — returns groups of indices into the input span slice.
    ///
    /// Avoids cloning TextSpan at every recursive split level. Spans are only
    /// read through shared reference; indices are partitioned instead.
    fn partition_indexed(&self, all_spans: &[TextSpan], indices: &[usize]) -> Vec<Vec<usize>> {
        let _scope = PageDirectionScope::enter();
        self.partition_indexed_depth(all_spans, indices, 0, true)
    }

    /// `partition_indexed`, with or without moving line tails back across a
    /// column cut (`keep_line_tails_left`).
    fn partition_indexed_with(
        &self,
        all_spans: &[TextSpan],
        indices: &[usize],
        tails: bool,
    ) -> Vec<Vec<usize>> {
        let _scope = PageDirectionScope::enter();
        self.partition_indexed_depth(all_spans, indices, 0, tails)
    }

    /// Depth-bounded recursive partition. `find_vertical_split_indexed` permits
    /// singleton peels, so without a cap a page with many distinct-Y
    /// header/footer strips can recurse O(n) deep (O(n² log n) work);
    /// `MAX_PARTITION_DEPTH` bounds it.
    fn partition_indexed_depth(
        &self,
        all_spans: &[TextSpan],
        indices: &[usize],
        depth: u32,
        tails: bool,
    ) -> Vec<Vec<usize>> {
        if indices.is_empty() {
            return Vec::new();
        }
        crate::work::add(crate::work::Work::PartitionNodes, 1);
        // The node's rail of flush-right entries, looked for once by every
        // cut tried on this node (`rail_stands_beyond`).
        let rail = std::cell::OnceCell::new();

        // Base case: small region, don't split further via the recursive
        // partitioner. Below `min_spans_for_split`, the statistical
        // prose/table classifiers (`classify_region_kind`,
        // `detect_two_column_prose`, `detect_narrow_gutter_prose`) all have
        // their own internal minimum-span floors (6/8/24) far above this
        // one and unconditionally decline to classify — so a flat
        // "impose Y-then-X row-major order" was applied even to a genuine
        // sparse 2-column page (a 2-column, 2-row prose page —
        // 4 spans — read back row-major/interleaved instead of
        // column-major).
        //
        // A geometric gutter check alone can't distinguish "sparse 2-column
        // prose" from "a 2x2 row-major table" at this scale either — both
        // produce an identical clean-gutter signature, and the table-row
        // guard inside `find_horizontal_split_indexed` needs >=3 rows to
        // reach confidence, so it's a no-op at 2 rows. Rather than commit
        // to a (left, right) column grouping we can't justify being
        // correct, fall back to the page's own content-stream emission
        // order when a clean gutter exists at all (PDFium parity, per the
        // reporter's own cross-tool probe: PDFium performs no prose/table
        // decision here either, it just follows stream order). This
        // relies on the empirical tendency of table generators to emit
        // cells row-major and column-generators to emit column-major, in
        // the absence of any other geometric signal being decidable at
        // this scale. Falls back to the flat Y-then-X sort when no clean
        // gutter is found at all (ordinary short single-column snippets).
        if indices.len() < self.min_spans_for_split {
            if self
                .find_horizontal_split_with(all_spans, indices, &rail, None)
                .is_some()
            {
                let mut stream_order: Vec<usize> = indices.to_vec();
                stream_order.sort_by_key(|&i| all_spans[i].sequence);
                return vec![crate::utils::keep_continuations_with_their_run(
                    all_spans,
                    stream_order,
                )];
            }
            return vec![self.sort_indices(all_spans, indices)];
        }

        // Depth cap: bail to a flat sort rather than recurse unbounded.
        if depth >= MAX_PARTITION_DEPTH {
            return vec![self.sort_indices(all_spans, indices)];
        }

        //two-column-prose probe BEFORE the
        // single-column short-circuit. Tight gutters (~10-15pt) that
        // sit below `min_valley_width` defeat the standard projection-
        // valley detector, and the wide+dense heuristic inside
        // `is_single_column_region` mis-classifies the body as one
        // column because each line's bbox spans the narrow gutter.
        // The probe positively identifies the 2-column-prose shape
        // (gutter-radius left-edge clusters + ≥6 narrow lines +
        // classify_region_kind == Prose) and only fires when ALL of
        // those signals agree. Critically, the Prose gate prevents
        // the false positive that reverted v0.3.53's attempts on a
        // 2-column sub-region of the google_doc population table
        // (mean_em < 4 → Table → bail).
        //
        // **Band-separation first**: when the probe would fire AND a
        // clean vertical band-separation (top header / body / bottom
        // footer) is available, peel the band off BEFORE the column
        // cut. Without this step, full-width header / footer rows
        // get absorbed into one of the two column halves and end up
        // mid-page in reading order — the failure mode on the
        // long French Bible where the chapter-header
        // band and page-number footer were full-width and span the
        // gutter. The signal for "band": a vertical split whose
        // smaller side has ≤ 25 % of the region's spans (a tight
        // band relative to the body it sits next to).
        // Two-column-prose detector based on line-start clustering.
        // When it fires, peel any wide Y-band first (title / authors
        // / abstract / footer often span the gutter) before the
        // column cut, so they don't get fragmented across columns.
        // Each peeled band is re-classified inside the recursive
        // call.
        //
        // Classify once and pass to both prose detectors below; each gated on
        // `classify_region_kind == Prose` and re-ran the same line clustering.
        // The node's runs by line, built once for its column tests.
        let node_lines_cell = NodeLines::new();
        let region_kind = self.classify_region_kind_with(all_spans, indices, &node_lines_cell);
        if let Some(gutter_x) = self
            .detect_two_column_prose(all_spans, indices, &node_lines_cell, region_kind)
            .filter(|&x| !rail_stands_beyond(all_spans, indices, x, &rail))
        {
            if let Some((above, below)) = self.find_vertical_split_indexed(all_spans, indices) {
                log::debug!(
                    "XY-cut: peeling Y-band before column cut, above={} below={}",
                    above.len(),
                    below.len()
                );
                let mut result = self.partition_indexed_depth(all_spans, &above, depth + 1, tails);
                result.extend(self.partition_indexed_depth(all_spans, &below, depth + 1, tails));
                return result;
            }
            let (left, right): (Vec<usize>, Vec<usize>) = indices
                .iter()
                .copied()
                .partition(|&i| all_spans[i].bbox.left() < gutter_x);
            if !left.is_empty()
                && !right.is_empty()
                && !is_a_column_of_values(all_spans, &left, &right)
                && !is_a_column_of_labels(all_spans, &left, &right)
            {
                log::debug!(
                    "XY-cut: two-column-prose detected, gutter_x={:.1}, left={} right={}",
                    gutter_x,
                    left.len(),
                    right.len()
                );
                return self
                    .columns_under_their_header(all_spans, indices, left, right, depth, tails);
            }
        }

        // Narrow-gutter prose detector — second pass for layouts
        // where the line-start cluster shape is masked by outlier
        // singletons (title / caption / equation rows scattering
        // extra clusters that block the primary detector). Cuts
        // directly at the gap-cluster centre WITHOUT peeling a
        // Y-band first: for these pages `find_vertical_split`
        // tends to fire on mid-body paragraph gaps and bisect
        // the body across the peel — both halves then lose
        // enough gutter signal that the column cut never reaches
        // them on recursion.
        if let Some(gutter_x) = self
            .detect_narrow_gutter_prose_with(all_spans, indices, &node_lines_cell, region_kind)
            .filter(|&x| !rail_stands_beyond(all_spans, indices, x, &rail))
        {
            let (left, right): (Vec<usize>, Vec<usize>) = indices
                .iter()
                .copied()
                .partition(|&i| all_spans[i].bbox.left() < gutter_x);
            if !left.is_empty()
                && !right.is_empty()
                && !is_a_column_of_values(all_spans, &left, &right)
                && !is_a_column_of_labels(all_spans, &left, &right)
            {
                log::debug!(
                    "XY-cut: narrow-gutter prose detected, gutter_x={:.1}, left={} right={}",
                    gutter_x,
                    left.len(),
                    right.len()
                );
                return self
                    .columns_under_their_header(all_spans, indices, left, right, depth, tails);
            }
        }

        // Detect single-column body text up-front and skip all spatial
        // splits. Real body text has density dips (indented code, short
        // last-lines, paragraph breaks) that would otherwise trigger
        // spurious horizontal (column) or vertical (row) splits,
        // scrambling reading order. The subsequent sort-by-Y already
        // handles row order within a column.
        if self.is_single_column_region_with(all_spans, indices, &node_lines_cell) {
            return vec![self.sort_indices(all_spans, indices)];
        }

        // A column of values set against the rows beside it is read with
        // those rows, not as a column of its own.
        let heading_row = std::cell::Cell::new(None);
        let column_split = || {
            self.find_horizontal_split_with(
                all_spans,
                indices,
                &rail,
                self.prefer_horizontal.then_some(&heading_row),
            )
            .filter(|(left, right)| {
                !is_a_column_of_values(all_spans, left, right)
                    && !is_a_column_of_labels(all_spans, left, right)
            })
            .filter(|(left, right)| !splits_an_indented_first_line(all_spans, left, right))
            .filter(|(left, right)| !is_notes_at_line_ends(all_spans, left, right))
        };
        let row_split = || self.find_vertical_split_indexed(all_spans, indices);

        if self.prefer_horizontal {
            if let Some((left, right)) = column_split() {
                return self
                    .columns_under_their_header(all_spans, indices, left, right, depth, tails);
            }
            // A heading across the gutter between rows both columns fill
            // refused the column cut: the region is cut into rows just above
            // it (see `find_horizontal_split_with`).
            if let Some(row) = heading_row.get() {
                let band = |y: f32| (y / crate::utils::ROW_BAND_TOLERANCE_PT).round() as i32;
                let (above, below): (Vec<usize>, Vec<usize>) = indices
                    .iter()
                    .copied()
                    .partition(|&i| band(all_spans[i].bbox.y) > row);
                if !above.is_empty() && !below.is_empty() {
                    let mut result =
                        self.partition_indexed_depth(all_spans, &above, depth + 1, tails);
                    result.extend(self.partition_indexed_depth(
                        all_spans,
                        &below,
                        depth + 1,
                        tails,
                    ));
                    return result;
                }
            }
            if let Some((above, below)) = row_split() {
                let mut result = self.partition_indexed_depth(all_spans, &above, depth + 1, tails);
                result.extend(self.partition_indexed_depth(all_spans, &below, depth + 1, tails));
                return result;
            }
        } else {
            if let Some((above, below)) = row_split() {
                let mut result = self.partition_indexed_depth(all_spans, &above, depth + 1, tails);
                result.extend(self.partition_indexed_depth(all_spans, &below, depth + 1, tails));
                return result;
            }
            if let Some((left, right)) = column_split() {
                return self
                    .columns_under_their_header(all_spans, indices, left, right, depth, tails);
            }
        }

        if let Some((above, below)) = self.row_cut_past_a_lopsided_gap(all_spans, indices) {
            let mut result = self.partition_indexed_depth(all_spans, &above, depth + 1, tails);
            result.extend(self.partition_indexed_depth(all_spans, &below, depth + 1, tails));
            return result;
        }

        // No split found, return as single group
        vec![self.sort_indices(all_spans, indices)]
    }

    /// Recurse into the two sides of a column cut — after peeling the header
    /// band over them when the columns start together.
    ///
    /// A title block over two columns is a band above them, whatever column
    /// each of its pieces' left edge lands in. Cut by column first, a
    /// three-author byline over a two-column paper read author, author,
    /// abstract, author. The band-separation the prose detector tries
    /// first needs a valley 15 pt tall, and a title block sits closer than
    /// that over the columns it heads; the columns starting together is the
    /// signal that survives.
    fn columns_under_their_header(
        &self,
        all_spans: &[TextSpan],
        indices: &[usize],
        left: Vec<usize>,
        right: Vec<usize>,
        depth: u32,
        tails: bool,
    ) -> Vec<Vec<usize>> {
        crate::work::add(crate::work::Work::ColumnCuts, 1);
        // The node's body size, read by the header test and the bands below.
        let body = body_size(all_spans, indices);
        match self.header_over_aligned_columns(all_spans, indices, body, &left, &right) {
            Some((above, below)) => {
                let mut result = self.header_band(all_spans, &above, depth + 1, tails);
                result.extend(self.partition_indexed_depth(all_spans, &below, depth + 1, tails));
                result
            },
            None => {
                // A right-to-left page is read from its right edge, and so are
                // its columns.
                let rtl = page_is_rtl_dominant(all_spans);
                // The cut is decided — the gutter, the header over it — by
                // where each run begins. Which side a run is read with is
                // decided by its line: a run that continues a run drawn
                // across the cut is read with it (left-to-right writing,
                // whose runs continue rightward).
                let (mut left, mut right) = (left, right);
                if !rtl {
                    let cut_x = right
                        .iter()
                        .map(|&i| all_spans[i].bbox.left())
                        .filter(|x| x.is_finite())
                        .fold(f32::INFINITY, f32::min);
                    if cut_x.is_finite() {
                        keep_continuations_with_their_line(all_spans, cut_x, &mut left, &mut right);
                    }
                    if tails {
                        keep_line_tails_left(all_spans, &mut left, &mut right);
                    }
                }
                // The cut runs through the page from top to bottom; a band
                // above both columns or a line below both is read across
                // the cut, not with the side it falls on.
                let (top, bottom) = match body {
                    Some(body) => bands_across_a_cut(all_spans, &left, &right, body),
                    None => (Vec::new(), Vec::new()),
                };
                if !top.is_empty() || !bottom.is_empty() {
                    let banded: std::collections::HashSet<usize> =
                        top.iter().chain(&bottom).copied().collect();
                    left.retain(|i| !banded.contains(i));
                    right.retain(|i| !banded.contains(i));
                }
                let (first, second) = if rtl {
                    (&right, &left)
                } else {
                    (&left, &right)
                };
                let mut result = Vec::new();
                if !top.is_empty() {
                    result.push(self.sort_indices(all_spans, &top));
                }
                result.extend(self.partition_indexed_depth(all_spans, first, depth + 1, tails));
                result.extend(self.partition_indexed_depth(all_spans, second, depth + 1, tails));
                if !bottom.is_empty() {
                    // One line across the cut, read in the page's direction.
                    let mut line = self.sort_indices(all_spans, &bottom);
                    if rtl {
                        line.reverse();
                    }
                    result.push(line);
                }
                result
            },
        }
    }

    /// Order a header band: the runs across the measure that stand above
    /// everything else in it — a running head, a title — first, then the
    /// rest partitioned as usual.
    ///
    /// A title over a byline crosses every corridor between the byline's
    /// blocks, and the column split will not cut beside a crossing run
    /// unless both sides reach half the region's height; an author block
    /// with a second author beneath it makes its neighbour fall short, and
    /// the byline read across its rows. Once the title is peeled no run
    /// crosses, and the blocks are columns like any others. Where a
    /// full-width run sits among the rest rather than above it, the band is
    /// partitioned whole.
    fn header_band(
        &self,
        all_spans: &[TextSpan],
        band: &[usize],
        depth: u32,
        tails: bool,
    ) -> Vec<Vec<usize>> {
        let (x_min, x_max) = band.iter().fold((f32::MAX, f32::MIN), |(lo, hi), &i| {
            let b = &all_spans[i].bbox;
            (lo.min(b.left()), hi.max(b.right()))
        });
        let across = (x_max - x_min) * 0.55;
        let (banners, rest): (Vec<usize>, Vec<usize>) = band
            .iter()
            .copied()
            .partition(|&i| all_spans[i].bbox.width > across);
        let rest_top = rest
            .iter()
            .map(|&i| all_spans[i].bbox.y + all_spans[i].bbox.height.abs())
            .fold(f32::MIN, f32::max);
        let banners_stand_above =
            !banners.is_empty() && banners.iter().all(|&i| all_spans[i].bbox.y >= rest_top);
        if !banners_stand_above || rest.is_empty() {
            return self.cells_or_partition(all_spans, band, depth, tails);
        }
        let mut result = vec![self.sort_indices(all_spans, &banners)];
        result.extend(self.cells_or_partition(all_spans, &rest, depth, tails));
        result
    }

    /// A header band whose runs stand in stacks of cells — three or more
    /// stacks, each run over the next on the following line — is read
    /// stack by stack (`stacks_of_cells`); any other band is partitioned
    /// as usual.
    ///
    /// A table's header wraps each column's heading over lines of its own
    /// column, and the headings of neighbouring columns share those lines.
    /// Read across, a heading wrapped over two lines was parted by every
    /// other column's heading, and a word hyphenated at its line end was
    /// joined to the next column's. An author block in a byline is a stack
    /// too, read whole before the next one.
    fn cells_or_partition(
        &self,
        all_spans: &[TextSpan],
        band: &[usize],
        depth: u32,
        tails: bool,
    ) -> Vec<Vec<usize>> {
        match stacks_of_cells(all_spans, band) {
            Some(stacks) => stacks
                .iter()
                .map(|stack| self.sort_indices(all_spans, stack))
                .collect(),
            None => self.partition_indexed_depth(all_spans, band, depth, tails),
        }
    }

    /// The band above two columns that begin on the same line.
    ///
    /// `left` and `right` are the sides a column split of `indices` produced.
    /// Each side's top is the highest baseline among its column-aligned runs
    /// — left edge within an em of the side's modal left edge, and no wider
    /// than a column, so a centred author block or a title across the
    /// measure is not a column's top. When the two tops agree to within a
    /// line, the columns start together and everything above that line is a
    /// header band: returns `(above, below)`, less the band's rows that head
    /// the columns (see [`column_heads_of_band`]), which join `below`. `None`
    /// where the columns do not start together, either side has fewer than
    /// three aligned runs, nothing stands above them, or nothing placed but
    /// rows of heads does.
    fn header_over_aligned_columns(
        &self,
        all_spans: &[TextSpan],
        indices: &[usize],
        body: Option<f32>,
        left: &[usize],
        right: &[usize],
    ) -> Option<(Vec<usize>, Vec<usize>)> {
        let body = body?;
        let (x_min, x_max) = indices.iter().fold((f32::MAX, f32::MIN), |(lo, hi), &i| {
            let b = &all_spans[i].bbox;
            (lo.min(b.left()), hi.max(b.right()))
        });
        let column_width = (x_max - x_min) * 0.55;

        // A side's top and the baselines of its column-aligned runs.
        let side_top = |side: &[usize]| -> Option<(f32, Vec<f32>)> {
            let narrow: Vec<usize> = side
                .iter()
                .copied()
                .filter(|&i| all_spans[i].bbox.width <= column_width)
                .collect();
            // The side's left edge: the one the most of its runs share.
            let lefts: Vec<f32> = narrow.iter().map(|&i| all_spans[i].bbox.left()).collect();
            let edge = counts_within(&lefts, body)
                .into_iter()
                .zip(lefts.iter().copied())
                .max_by(|a, b| a.0.cmp(&b.0).then(crate::utils::safe_float_cmp(b.1, a.1)))?;
            if edge.0 < 3 {
                return None;
            }
            let ys: Vec<f32> = narrow
                .iter()
                .filter(|&&i| (all_spans[i].bbox.left() - edge.1).abs() <= body)
                .map(|&i| all_spans[i].bbox.y)
                .collect();
            let top = ys
                .iter()
                .copied()
                .max_by(|a, b| crate::utils::safe_float_cmp(*a, *b))?;
            Some((top, ys))
        };
        let ((left_top, left_ys), (right_top, right_ys)) = (side_top(left)?, side_top(right)?);
        if (left_top - right_top).abs() > body {
            return None;
        }
        let columns_top = left_top.max(right_top) + 0.5 * body;
        let (above, below): (Vec<usize>, Vec<usize>) = indices
            .iter()
            .copied()
            .partition(|&i| all_spans[i].bbox.y > columns_top);
        if above.is_empty() || below.is_empty() {
            return None;
        }
        // A header band stands apart from the columns it heads: its lowest
        // run more than a line and a half of the columns' own pitch above
        // their top line. A column's first line sits one pitch over its
        // second, and is no band: an index column whose entries open at its
        // edge and whose more numerous continuation lines are indented past
        // it takes the continuations' edge for its own, and its first entry,
        // with the other column's first line beside it, stood above the
        // "top" — the two were read as one line across the gutter. The
        // pitch is measured, not taken in ems, so a page whose type reports
        // a degenerate size is measured by the lines it sets. Layout
        // heuristic; the spec does not order a page's blocks.
        let pitch = match (column_pitch(&left_ys), column_pitch(&right_ys)) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        if let Some(pitch) = pitch {
            let band_bottom = above
                .iter()
                .map(|&i| all_spans[i].bbox.y)
                .fold(f32::INFINITY, f32::min);
            if band_bottom - left_top.max(right_top) <= 1.5 * pitch {
                return None;
            }
        }
        // Rows of the band that head the columns are read with them; what
        // stands over those rows — a title, a running head — is still read
        // first.
        let heads = column_heads_of_band(all_spans, &above, &below, left, right, body);
        if heads.is_empty() {
            return Some((above, below));
        }
        let (heads, rest): (Vec<usize>, Vec<usize>) =
            above.into_iter().partition(|i| heads.contains(i));
        if rest.iter().all(|&i| !placed(&all_spans[i])) {
            return None;
        }
        let mut below = below;
        below.extend(heads);
        Some((rest, below))
    }

    /// Classifier verdict for a region — used to gate the tight-gutter
    /// column-split path so the same XY-cut recursion no longer
    /// corrupts table cells (the lesson).
    ///
    /// See the inline post-mortem at lines 73–101: two prior attempts at
    /// the multi-column-prose fix were reverted when
    /// they accidentally fired on a 2-column sub-region of a real table
    /// and reordered digits. The fix has to *positively identify prose*
    /// before allowing the tight cut — not merely *fail to identify
    /// table*. This classifier is that positive identification.
    #[cfg(test)]
    fn classify_region_kind(&self, all_spans: &[TextSpan], indices: &[usize]) -> RegionKind {
        self.classify_region_kind_with(all_spans, indices, &NodeLines::new())
    }

    fn classify_region_kind_with(
        &self,
        all_spans: &[TextSpan],
        indices: &[usize],
        node_lines_cell: &NodeLines,
    ) -> RegionKind {
        /// The mean line length, in em, above which a stack of lines is
        /// prose.
        const PROSE_LINE_MIN_EM: f32 = 10.0;
        /// The mean line length, in em, below which narrow lines are cells.
        const TABLE_LINE_MAX_EM: f32 = 4.0;
        // Cheap shape check first.
        if indices.len() < 6 {
            return RegionKind::Mixed;
        }

        let mut x_min = f32::MAX;
        let mut x_max = f32::MIN;
        for &i in indices {
            x_min = x_min.min(all_spans[i].bbox.left());
            x_max = x_max.max(all_spans[i].bbox.right());
        }
        let region_width = x_max - x_min;
        if region_width <= 10.0 {
            return RegionKind::Mixed;
        }

        // Cluster spans into lines by rounded Y. Each line's content is
        // measured as the length of its runs in their own em: the same
        // layout measures alike in every script, where a count of characters
        // made a line of a dozen ideographs a third as long as a line of
        // thirty Latin letters of the same extent.
        // Each line's runs in the node's order, so the sum of their em is
        // taken in the order it always was.
        let lines: std::collections::BTreeMap<i32, (f32, f32, f32)> =
            node_lines(node_lines_cell, all_spans, indices)
                .iter()
                .map(|(&y_key, members)| {
                    let mut entry = (f32::MAX, f32::MIN, 0.0f32);
                    for &i in members {
                        let s = &all_spans[i];
                        let em = if crate::utils::is_blank(&s.text) {
                            0.0
                        } else {
                            s.bbox.width.abs() / s.font_size.max(1.0)
                        };
                        entry.0 = entry.0.min(s.bbox.left());
                        entry.1 = entry.1.max(s.bbox.right());
                        entry.2 += em;
                    }
                    (y_key, entry)
                })
                .collect();

        let line_count = lines.len();
        if line_count < 6 {
            // Too few lines to be a substantial prose body. Headings,
            // captions, single paragraphs all land here — leave them to
            // the default XY-cut behaviour.
            return RegionKind::Mixed;
        }

        // Per-line statistics: average char count and the count of
        // "narrow" lines whose extent < 0.6 × region_width (a column-half
        // line) and "wide" lines whose extent ≥ 0.6 × region_width (a
        // body-text or table-row line). Table cells are narrow; tables
        // have many such narrow lines but with very short content.
        let mut total_em = 0.0f32;
        let mut narrow_lines = 0usize;
        let mut wide_lines = 0usize;
        for (left, right, em) in lines.values() {
            total_em += em;
            let extent = (*right - *left).max(0.0);
            if extent < region_width * 0.6 {
                narrow_lines += 1;
            } else {
                wide_lines += 1;
            }
        }
        // A line's length in em; a Latin character averages half an em, so
        // 10 em is the 20 characters this used to count.
        let mean_em = total_em / line_count as f32;

        // PROSE: tall stack of wide lines OR tall stack of half-column
        // lines with substantial content per line.
        //   - mean_em > 10: real prose, not table cells
        //   - line_count ≥ 6: substantial column
        //   - either:
        //     * majority of lines are wide (single-column body), OR
        //     * majority of lines are narrow with mean_em > 10
        //       (two half-column lines with prose content)
        let mostly_wide = wide_lines * 2 > line_count;
        let mostly_narrow = narrow_lines * 2 > line_count;
        if mean_em > PROSE_LINE_MIN_EM && (mostly_wide || mostly_narrow) {
            return RegionKind::Prose;
        }

        // SHORT-LINE PROSE (short-verse two-column bodies): the
        // `mean_em > 10` guard above deliberately rejected short-verse
        // two-column bodies (Bible / lexicon editions — a verse fragment
        // per column-line is often < 20 non-whitespace chars) along with
        // short-cell tables. The guard was doing two jobs at once. Here we
        // re-admit ONLY the short-line case that carries a *strong central
        // gutter corridor* a short-cell table cannot fake: a single
        // persistent vertical gutter near the region centre, present on a
        // high fraction of lines, with balanced left/right char mass and
        // ≤ 2 left-edge clusters. A label+data table fails this on
        // concentration/coverage (its gaps scatter across cell
        // boundaries), centre (the dominant gap sits off-centre),
        // char-balance (the label column is tiny), or left-edge clusters
        // (≥ 3 columns). The long-line accept path above is byte-unchanged.
        if mean_em <= PROSE_LINE_MIN_EM
            && self.short_line_central_corridor_prose(
                all_spans,
                indices,
                node_lines_cell,
                x_min,
                region_width,
            )
        {
            return RegionKind::Prose;
        }

        // TABLE: lots of narrow lines, short content per line (mean_em
        // < 8). An exported document's population table —
        // the canonical regression that reverted attempts 1 & 2 — sits
        // squarely here (digit-only cells, ≤ 7 chars each).
        if mean_em < TABLE_LINE_MAX_EM {
            return RegionKind::Table;
        }

        // Anything in between (e.g. captions with headings, mixed
        // figure-and-text bands) → don't risk the tight cut.
        RegionKind::Mixed
    }

    /// Short-line two-column-prose admission (v0.3.58 Part 1a).
    ///
    /// Called from `classify_region_kind` ONLY for the short-line case
    /// (`mean_em <= 10`) that the long-line prose guard rejects. A
    /// short-verse two-column body (verse-per-line bibles/lexicons) has
    /// short lines yet a strong, table-independent central gutter; a
    /// short-cell numeric table has short lines and NO such corridor.
    ///
    /// Returns `true` only when ALL of the following hold — each one a
    /// length-independent discriminator a short-cell label+data table
    /// cannot satisfy:
    ///   - a single persistent vertical gutter exists: per-line largest
    ///     within-line gap clusters at one X (10 pt radius) covering
    ///     **≥ 70 %** of gap-bearing lines (concentration) and present on
    ///     **≥ 60 %** of all lines (coverage) — a table's dominant gap
    ///     scatters across cell boundaries and appears on a minority of
    ///     rows;
    ///   - that gutter sits near the region centre: offset ∈
    ///     **[0.30, 0.70]·region_width** — a label+data table's dominant
    ///     gap sits off-centre;
    ///   - **left/right char balance:** non-whitespace char mass on each
    ///     side of the gutter is **≥ 35 %** of the total — a label column
    ///     is lopsided (one side is tiny numeric labels);
    ///   - **≤ 2 left-edge clusters** left of the gutter (30 pt radius) —
    ///     a real two-column body starts each column at one X; an
    ///     N-column table has ≥ 3 left-edge clusters (the fix-534
    ///     `left_edge_clusters >= 3 → Mixed` rule).
    fn short_line_central_corridor_prose(
        &self,
        all_spans: &[TextSpan],
        indices: &[usize],
        node_lines_cell: &NodeLines,
        x_min: f32,
        region_width: f32,
    ) -> bool {
        if region_width <= 0.0 {
            return false;
        }

        // Re-cluster spans into lines, keeping PER-SPAN (left, right, chars)
        // so we can find the within-line gutter gap and split char mass.
        let lines: std::collections::BTreeMap<i32, Vec<(f32, f32, usize)>> =
            node_lines(node_lines_cell, all_spans, indices)
                .iter()
                .map(|(&y_key, members)| {
                    let runs = members.iter().map(|&i| {
                        let s = &all_spans[i];
                        let nonws = s.text.chars().filter(|c| !c.is_whitespace()).count();
                        (s.bbox.left(), s.bbox.right(), nonws)
                    });
                    (y_key, runs.collect())
                })
                .collect();
        let total_lines = lines.len();
        if total_lines == 0 {
            return false;
        }

        // Per-line: largest within-line gap and its midpoint X. A gap of
        // ≥ 6 pt suppresses ordinary 2–5 pt word spacing.
        const MIN_GAP_PT: f32 = 6.0;
        let mut gap_positions: Vec<f32> = Vec::new();
        for line_spans in lines.values() {
            if line_spans.len() < 2 {
                continue;
            }
            let mut sorted = line_spans.clone();
            sorted.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
            let mut largest_gap = 0.0_f32;
            let mut largest_mid = 0.0_f32;
            for w in sorted.windows(2) {
                let gap = w[1].0 - w[0].1;
                if gap > largest_gap {
                    largest_gap = gap;
                    largest_mid = (w[0].1 + w[1].0) * 0.5;
                }
            }
            if largest_gap >= MIN_GAP_PT {
                gap_positions.push(largest_mid);
            }
        }
        if gap_positions.is_empty() {
            return false;
        }

        // Cluster gap positions (10 pt radius) → dominant corridor.
        const CLUSTER_RADIUS_PT: f32 = 10.0;
        let mut sorted_gaps = gap_positions.clone();
        sorted_gaps.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
        let mut best = 0..0;
        for &pivot in &sorted_gaps {
            let lo = pivot - CLUSTER_RADIUS_PT;
            let hi = pivot + CLUSTER_RADIUS_PT;
            let first = sorted_gaps.partition_point(|&g| g < lo);
            let end = sorted_gaps.partition_point(|&g| g <= hi);
            if end.saturating_sub(first) > best.len() {
                best = first..end;
            }
        }
        let best_size = best.len();
        if best_size == 0 {
            return false;
        }
        // Summed once: many a pivot may have been the best so far.
        let best_center = sorted_gaps[best].iter().sum::<f32>() / best_size as f32;

        // Concentration ≥ 70 % of gap-bearing lines at one X.
        if best_size * 10 < gap_positions.len() * 7 {
            return false;
        }
        // Coverage ≥ 60 % of ALL lines carry the corridor.
        if best_size * 10 < total_lines * 6 {
            return false;
        }
        // Centre: gutter offset ∈ [0.30, 0.70]·region_width.
        let gutter_offset = best_center - x_min;
        if gutter_offset < region_width * 0.30 || gutter_offset > region_width * 0.70 {
            return false;
        }

        // Left/right non-whitespace char balance about the corridor:
        // each side ≥ 35 % of total. A label-column table is lopsided.
        let mut left_chars = 0usize;
        let mut right_chars = 0usize;
        for line_spans in lines.values() {
            for &(l, r, chars) in line_spans {
                let mid = (l + r) * 0.5;
                if mid < best_center {
                    left_chars += chars;
                } else {
                    right_chars += chars;
                }
            }
        }
        let total_chars = left_chars + right_chars;
        if total_chars == 0 {
            return false;
        }
        if (left_chars as f32) < total_chars as f32 * 0.35
            || (right_chars as f32) < total_chars as f32 * 0.35
        {
            return false;
        }

        // ≤ 2 left-edge clusters left of the corridor (30 pt radius). A
        // real two-column body starts its left column at one X (one
        // cluster, maybe two counting a paragraph indent); an N-column
        // table left of the corridor has several cell-start X's → ≥ 3
        // clusters. Cluster EVERY span left-edge that lies left of the
        // corridor (not just each line's minimum) so multi-column cell
        // starts are not collapsed into one cluster.
        const LEFT_CLUSTER_RADIUS_PT: f32 = 30.0;
        // Singleton/noise clusters (< 2 lines) are not counted, so a lone
        // outlier left-edge doesn't inflate the count.
        let mut clusters = Clusters::default();
        let mut dominant_left_clusters = 0usize;
        for line_spans in lines.values() {
            for &(l, _, _) in line_spans {
                if l < best_center && clusters.add(l, LEFT_CLUSTER_RADIUS_PT) == 2 {
                    dominant_left_clusters += 1;
                    if dominant_left_clusters == 3 {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Two-column-prose probe — does this region look like two
    /// side-by-side columns of prose with a tight gutter (~10-15pt)?
    ///
    /// Called from `is_single_column_region` when the wide+dense
    /// heuristic would otherwise short-circuit the region as
    /// single-column. Distinguishing signal: most lines fit inside
    /// **one** half of the region width (column-half lines), and the
    /// left edges cluster into exactly **two** groups separated by
    /// approximately half the region width.
    ///
    /// Gated on `classify_region_kind == Prose` so the same machinery
    /// doesn't fire on a 2-column sub-region of a table (the v0.3.53
    /// failure mode).
    ///
    /// Returns `Some(gutter_x)` when a 2-column prose layout is
    /// detected — the caller treats that as a non-single-column verdict
    /// and lets `find_horizontal_split_indexed` cut at the gutter.
    fn detect_two_column_prose(
        &self,
        all_spans: &[TextSpan],
        indices: &[usize],
        node_lines_cell: &NodeLines,
        region_kind: RegionKind,
    ) -> Option<f32> {
        // Cheap shape check first.
        if indices.len() < 8 {
            return None;
        }

        let mut x_min = f32::MAX;
        let mut x_max = f32::MIN;
        for &i in indices {
            x_min = x_min.min(all_spans[i].bbox.left());
            x_max = x_max.max(all_spans[i].bbox.right());
        }
        let region_width = x_max - x_min;
        if region_width < 200.0 {
            // Real two-column bodies span at least ~200pt (the
            // narrowest two-column layout seen in practice is ~250pt for a
            // letter-page body inside ~250pt margins).
            return None;
        }

        // Cluster spans into lines by rounded Y. Keep PER-SPAN
        // (left, right) data so we can detect within-line gaps —
        // the canonical multi-column interleave puts a left-col span
        // (left=80) and a right-col span (left=310) on the same Y
        // baseline. The whole-line bbox.right - bbox.left = 360 pt
        // looks "wide" (360 > 0.6 × 500 = 300)
        // even though each side is a narrow column half.
        let lines_spans: std::collections::BTreeMap<i32, Vec<(f32, f32)>> =
            node_lines(node_lines_cell, all_spans, indices)
                .iter()
                .map(|(&y_key, members)| {
                    let runs = members
                        .iter()
                        .map(|&i| (all_spans[i].bbox.left(), all_spans[i].bbox.right()));
                    (y_key, runs.collect())
                })
                .collect();
        if lines_spans.len() < 6 {
            return None;
        }

        // For each line, find the largest gap between adjacent spans.
        // A line is treated as multiple "half-lines" if a gap ≥ 10 pt
        // splits it; each side of the gap contributes its leftmost-x
        // to `narrow_lefts`. This is the lesson: the row-by-
        // row interleave shape spans the gutter as bbox
        // but has a clear gap within each line.
        let narrow_threshold = region_width * 0.6;
        let intra_line_gap_threshold = 10.0_f32;
        let mut narrow_lefts: Vec<f32> = Vec::new();
        // Count "narrow" lines for the majority check — a line with
        // a within-line gap contributes 1 to this count regardless of
        // how many half-lines it produces, so the majority threshold
        // stays comparable to single-column reasoning.
        let mut narrow_line_count = 0usize;
        for line_spans in lines_spans.values() {
            let mut sorted = line_spans.clone();
            sorted.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
            // Detect largest within-line gap.
            let mut largest_gap = 0.0_f32;
            let mut split_idx: Option<usize> = None;
            for (i, w) in sorted.windows(2).enumerate() {
                let gap = w[1].0 - w[0].1;
                if gap > largest_gap {
                    largest_gap = gap;
                    split_idx = Some(i);
                }
            }
            let line_left = sorted.first().map(|(l, _)| *l).unwrap_or(0.0);
            let line_right = sorted.last().map(|(_, r)| *r).unwrap_or(0.0);
            let line_extent = (line_right - line_left).max(0.0);

            if let Some(si) = split_idx {
                if largest_gap >= intra_line_gap_threshold {
                    // Within-line gap detected — treat each side as
                    // its own narrow half-line.
                    narrow_lefts.push(line_left);
                    // The right-side starts at sorted[si + 1].0
                    if let Some(&(right_side_left, _)) = sorted.get(si + 1) {
                        narrow_lefts.push(right_side_left);
                    }
                    narrow_line_count += 1;
                    continue;
                }
            }

            if line_extent < narrow_threshold {
                narrow_lefts.push(line_left);
                narrow_line_count += 1;
            }
        }
        // Majority of lines must be narrow — otherwise this isn't a
        // 2-column body, it's a single-column body with a few short
        // last-lines.
        if narrow_line_count * 2 < lines_spans.len() {
            return None;
        }

        // Cluster the narrow left-edges. Two clusters separated by
        // approximately half the region width = 2-column prose.
        let cluster_radius = 30.0_f32;
        let mut clusters: Vec<(f32, usize)> = Vec::new();
        for &x in &narrow_lefts {
            if let Some(c) = clusters
                .iter_mut()
                .find(|(c, _)| (*c - x).abs() <= cluster_radius)
            {
                // Running mean
                let count = c.1 as f32;
                c.0 = (c.0 * count + x) / (count + 1.0);
                c.1 += 1;
            } else {
                clusters.push((x, 1));
                if clusters.len() > 2 {
                    return None;
                }
            }
        }

        // Want exactly 2 substantial clusters separated by ~half-width.
        // ≥ 3 clusters = either a table or a band-mixed region — bail.
        if clusters.len() != 2 {
            return None;
        }
        // Sort by x.
        clusters.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
        let (c1_x, c1_n) = clusters[0];
        let (c2_x, c2_n) = clusters[1];

        // Each cluster needs substantial coverage — ≥ 3 lines, or 20 %
        // of the line count, whichever is larger. Reject lopsided
        // shapes (header + body-paragraph).
        let min_cluster = 3usize.max(narrow_lefts.len() / 5);
        if c1_n < min_cluster || c2_n < min_cluster {
            return None;
        }

        // Gap between cluster centres ≥ 30 % of region width (the
        // gutter + right-column left-margin). For a tight gutter of
        // ~12pt with two ~250pt columns the gap is ~250pt out of 512pt
        // → ~49 %, well above the floor.
        let gap = c2_x - c1_x;
        if gap < region_width * 0.30 {
            return None;
        }

        // Positive identification of prose — required by the
        // classifier to avoid the google_doc 2-col table
        // sub-region false positive.
        if region_kind != RegionKind::Prose {
            return None;
        }

        // The cut, just left of where the second column's lines begin: the
        // runs are parted by where each begins, and every line of that
        // column begins within the cluster radius of its centre. Halfway
        // between the two centres is inside the first column wherever its
        // lines run past the middle, and a run beginning there, the rest of
        // a line after a change of font, was read with the second column:
        // a caption's first line set beside another caption lost its last
        // words to the other's.
        let gutter_x = ((c1_x + c2_x) * 0.5).max(c2_x - cluster_radius);
        Some(gutter_x)
    }

    /// Second-pass 2-column-prose detector for the narrow-gutter case
    /// that `detect_two_column_prose` (the line-start-cluster detector)
    /// misses.
    ///
    /// Two-column papers that emit body text at character-cluster
    /// granularity (each glyph its own span) confuse the line-start
    /// detector: titles, captions, and equation labels contribute
    /// outlier singleton clusters in addition to the two body
    /// columns, so the `clusters.len() != 2` gate rejects. Their
    /// gutters are also often narrower than `min_valley_width` so
    /// the primary projection-valley path in
    /// `find_horizontal_split_indexed` rejects as well.
    ///
    /// Distinguishing signal that works regardless of outlier rows:
    /// the **largest within-line gap** on each body line lives at
    /// roughly the same X coordinate (the gutter) across a strong
    /// majority of lines. Cluster those gap positions; if one cluster
    /// covers ≥ 60 % of the body lines AND the region classifies as
    /// `Prose`, the page is two-column prose and the cluster centre
    /// is the gutter X.
    ///
    /// Returns the gutter X coordinate (an actual gap position, not
    /// a midpoint estimate) when the pattern is detected.
    ///
    /// The Prose-classifier gate keeps tables out: table rows have
    /// their largest gap at variable X across rows (different cell
    /// widths), so the gap-position cluster never dominates.
    #[cfg(test)]
    fn detect_narrow_gutter_prose(
        &self,
        all_spans: &[TextSpan],
        indices: &[usize],
        region_kind: RegionKind,
    ) -> Option<f32> {
        self.detect_narrow_gutter_prose_with(all_spans, indices, &NodeLines::new(), region_kind)
    }

    fn detect_narrow_gutter_prose_with(
        &self,
        all_spans: &[TextSpan],
        indices: &[usize],
        node_lines_cell: &NodeLines,
        region_kind: RegionKind,
    ) -> Option<f32> {
        if indices.len() < 24 {
            return None;
        }
        let mut x_min = f32::MAX;
        let mut x_max = f32::MIN;
        for &i in indices {
            x_min = x_min.min(all_spans[i].bbox.left());
            x_max = x_max.max(all_spans[i].bbox.right());
        }
        let region_width = x_max - x_min;
        if region_width < 200.0 {
            return None;
        }

        // Cluster spans into lines by rounded Y.
        let lines: std::collections::BTreeMap<i32, Vec<(f32, f32, bool)>> =
            node_lines(node_lines_cell, all_spans, indices)
                .iter()
                .map(|(&y_key, members)| {
                    let runs = members.iter().map(|&i| {
                        let s = &all_spans[i];
                        (
                            s.bbox.left(),
                            s.bbox.right(),
                            crate::pipeline::converters::span_is_bullet(s),
                        )
                    });
                    (y_key, runs.collect())
                })
                .collect();
        if lines.len() < 12 {
            return None;
        }

        // For each line, find the largest within-line gap (≥ 6 pt
        // suppresses ordinary word-spacing of 2–5 pt). Record the gap's
        // midpoint X.
        const MIN_GAP_PT: f32 = 6.0;
        let mut gap_positions: Vec<f32> = Vec::new();
        // Per gap-bearing line: the gap's midpoint, and whether all that
        // stands left of it is one bullet glyph.
        let mut gap_lines: Vec<(f32, bool)> = Vec::new();
        for line_spans in lines.values() {
            if line_spans.len() < 2 {
                continue;
            }
            let mut sorted = line_spans.clone();
            sorted.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
            let mut largest_gap = 0.0_f32;
            let mut largest_mid = 0.0_f32;
            let mut bullet_alone = false;
            for (k, w) in sorted.windows(2).enumerate() {
                let gap = w[1].0 - w[0].1;
                if gap > largest_gap {
                    largest_gap = gap;
                    largest_mid = (w[0].1 + w[1].0) * 0.5;
                    bullet_alone = k == 0 && w[0].2;
                }
            }
            if largest_gap >= MIN_GAP_PT {
                gap_positions.push(largest_mid);
                gap_lines.push((largest_mid, bullet_alone));
            }
        }

        // Need at least 12 gap-bearing lines to cluster — fewer is
        // statistical noise.
        if gap_positions.len() < 12 {
            return None;
        }

        // Cluster the gap positions with a 10 pt radius (tight; the
        // gutter is at one specific X with minor line-to-line drift).
        // Sliding-window two-pointer scan over the sorted positions —
        // both `left` and `right` only advance forward, so total
        // work is O(n) instead of the previous O(n²) pivot scan
        // (thesis-style PDFs with hundreds of gap-bearing rows pay
        // visibly in that nested loop).
        const CLUSTER_RADIUS_PT: f32 = 10.0;
        let mut sorted_gaps = gap_positions.clone();
        sorted_gaps.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
        // Prefix sums let us read window-sum in O(1) given (left, right).
        let mut prefix: Vec<f32> = Vec::with_capacity(sorted_gaps.len() + 1);
        prefix.push(0.0);
        for &x in &sorted_gaps {
            prefix.push(prefix.last().unwrap() + x);
        }
        let mut best_size = 0usize;
        let mut best_center = 0.0_f32;
        let mut left = 0usize;
        let mut right = 0usize;
        for &pivot in &sorted_gaps {
            while left < sorted_gaps.len() && sorted_gaps[left] < pivot - CLUSTER_RADIUS_PT {
                left += 1;
            }
            while right < sorted_gaps.len() && sorted_gaps[right] <= pivot + CLUSTER_RADIUS_PT {
                right += 1;
            }
            let count = right - left;
            let sum = prefix[right] - prefix[left];
            if count > best_size {
                best_size = count;
                best_center = sum / count as f32;
            }
        }

        // Concentration: ≥ 70 % of gap-bearing lines cluster at the
        // same X. Distinguishes 2-col prose (one gutter) from
        // tables (gaps at several cell boundaries, lower
        // concentration).
        if best_size * 10 < gap_positions.len() * 7 {
            return None;
        }
        if best_size < 12 {
            return None;
        }
        if best_size * 5 < lines.len() {
            return None;
        }
        // A list whose bullets hang in their own narrow column shows the same
        // gap at the same x on every line, with one bullet glyph left of it:
        // the gap separates each bullet from its item, not two columns, and
        // cutting there reads every bullet before every item. A bullet glyph
        // is a list marker by definition; other markers (a bibliography's
        // `[1]`) are left to the column logic as before.
        let at_gutter: Vec<bool> = gap_lines
            .iter()
            .filter(|(mid, _)| (mid - best_center).abs() <= CLUSTER_RADIUS_PT)
            .map(|&(_, bullet)| bullet)
            .collect();
        if at_gutter.iter().filter(|b| **b).count() * 2 >= at_gutter.len() {
            return None;
        }

        // Sanity: the gutter must lie comfortably inside the region.
        let gutter_offset = best_center - x_min;
        if gutter_offset < region_width * 0.2 || gutter_offset > region_width * 0.8 {
            return None;
        }

        // Prose gate — same safety as `detect_two_column_prose`.
        // Tables with narrow cell gaps fail the classifier
        // (`mean_em < 4` → `Table`), preventing the gap-cluster
        // signal from misfiring on tabular content. Short-verse
        // two-column bodies now also pass this gate: although
        // their `mean_em <= 10`, `classify_region_kind`'s short-line
        // central-corridor admission arm returns `Prose` for them, so a
        // routed short-verse body is cut here rather than re-collapsed.
        //
        if region_kind != RegionKind::Prose {
            return None;
        }

        Some(best_center)
    }

    /// Heuristic: does the region look like a single column of body text?
    ///
    /// Called **before** horizontal split attempts. When true, the region
    /// is returned as a single sorted group, bypassing both horizontal
    /// (column) and vertical (row) splits. This prevents XY-Cut from
    /// fragmenting body text at density dips caused by indentation or
    /// short last-lines.
    ///
    /// Detection: cluster spans into lines by rounded top-Y, then count
    /// lines that are both **wide** (extent ≥ 60% region width) and
    /// **dense** (covered ratio ≥ 80%). Body-text lines satisfy both.
    /// Aligned multi-column rows look "wide" because their extent spans
    /// the gutter, but fail the density check because the gutter is empty.
    #[cfg(test)]
    fn is_single_column_region(&self, all_spans: &[TextSpan], indices: &[usize]) -> bool {
        self.is_single_column_region_with(all_spans, indices, &NodeLines::new())
    }

    fn is_single_column_region_with(
        &self,
        all_spans: &[TextSpan],
        indices: &[usize],
        node_lines_cell: &NodeLines,
    ) -> bool {
        if indices.len() < 3 {
            return false;
        }
        let mut x_min = f32::MAX;
        let mut x_max = f32::MIN;
        for &i in indices {
            x_min = x_min.min(all_spans[i].bbox.left());
            x_max = x_max.max(all_spans[i].bbox.right());
        }
        let region_width = x_max - x_min;
        if region_width <= 10.0 {
            return true;
        }

        // Store both bbox.right and core_right for each span. bbox.right
        // can be over-estimated by extractors (trailing whitespace,
        // stretched advance widths) which makes multi-column lines look
        // like one wide continuous run; core_right (see `core_right`) is
        // a conservative fallback used ONLY when adjacent bbox edges
        // overlap (a signal of bbox inflation).
        //
        let lines: std::collections::BTreeMap<i32, Vec<(f32, f32, usize)>> =
            node_lines(node_lines_cell, all_spans, indices)
                .iter()
                .map(|(&y_key, members)| {
                    let runs = members
                        .iter()
                        .map(|&i| (all_spans[i].bbox.left(), all_spans[i].bbox.right(), i));
                    (y_key, runs.collect())
                })
                .collect();
        if lines.len() < 3 {
            return false;
        }

        // A real column gutter recurs at roughly the SAME X position
        // across multiple lines. Sparse title-page layouts (Title /
        // Subtitle / Byline) also have wide inter-word gaps, but their
        // gap positions are scattered — not a gutter. Collect all gap
        // positions (mid-gap X), then check whether a consistent cluster
        // of gap positions appears on ≥30% of lines.
        //
        // Gap uses bbox.right, but if adjacent bboxes OVERLAP (classic
        // signature of extractor-inflated bbox widths), re-check with
        // conservative core_right estimates so column detection is not
        // defeated by trailing whitespace inflation.
        let max_gap = self.min_valley_width;
        let mut gap_positions: Vec<f32> = Vec::new();
        let mut sorted: Vec<(f32, f32, usize)> = Vec::new();
        for line_spans in lines.values() {
            sorted.clear();
            sorted.extend_from_slice(line_spans);
            sorted.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
            for w in sorted.windows(2) {
                let bbox_gap = w[1].0 - w[0].1;
                let (effective_gap, gap_end_left) = if bbox_gap < 0.0 {
                    let core = core_right(&all_spans[w[0].2], 0.45, false);
                    (w[1].0 - core, core)
                } else {
                    (bbox_gap, w[0].1)
                };
                if effective_gap >= max_gap {
                    gap_positions.push((gap_end_left + w[1].0) * 0.5);
                }
            }
        }
        // Centered-block guard: a CENTERED title/subtitle/
        // byline block (each line horizontally centered, varying widths)
        // produces accidental gap clusters that look like a column
        // gutter — but it is NOT columnar, and treating it as columns
        // scrambles reading order ("Quarterly Inventory Review" centered
        // title read as 3 columns → "Quarterly" / "Spring" / ... ).
        //
        // The distinguishing signal: a REAL multi-column layout has the
        // left column starting at a consistent left edge across rows
        // (low variance of per-line leftmost x). Centered text has its
        // leftmost x scattered (each line centered with a different
        // width). Compute the spread of per-line leftmost edges; if it
        // is large relative to the region width, the block is centered,
        // not columnar, so do NOT treat the gap cluster as a gutter.
        // Centered iff the per-line leftmost edges do NOT share a common
        // left margin. A left-aligned layout (single column OR real
        // multi-column) has most rows starting at the same x (the left
        // margin), so the largest cluster of leftmost edges covers a
        // majority of lines. Centered text has each line's leftmost edge
        // scattered (different per line), so no cluster dominates.
        //
        // Using a cluster fraction (not raw spread) is robust to rows
        // that only contain right-column content — those push the spread
        // up but do not change the fact that the left margin still
        // dominates the remaining rows. (Raw spread mis-classified the
        // two-column test where the last row held only a right cell.)
        let looks_centered = {
            let mins: Vec<f32> = lines
                .values()
                .map(|ls| ls.iter().map(|(l, _, _)| *l).fold(f32::MAX, f32::min))
                .collect();
            if mins.len() < 2 {
                false
            } else {
                let tol = 10.0_f32;
                // Largest count of leftmost-edges within ±tol of any single edge.
                // Sort once + binary-search the window instead of the O(k^2)
                // all-pairs scan; the max count is a multiset property so this is
                // identical to the pairwise version.
                let largest = {
                    let mut sorted = mins.clone();
                    sorted.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
                    sorted
                        .iter()
                        .map(|&a| {
                            let lo = sorted.partition_point(|&x| x < a - tol);
                            let hi = sorted.partition_point(|&x| x <= a + tol);
                            hi - lo
                        })
                        .max()
                        .unwrap_or(0)
                };
                // Centered when no left-margin cluster covers a majority.
                (largest as f32) < (mins.len() as f32) * 0.5
            }
        };

        // A SMALL centered block (title / subtitle / byline — few lines,
        // scattered leftmost edges) is treated as a single column so its
        // lines stay in top-to-bottom order and a centered multi-word
        // title is not split into per-word "columns". Gated
        // to <= 6 lines so it only catches title-page-style blocks: a
        // real multi-column body has many lines and is never classified
        // centered here (its left column starts at a consistent margin,
        // giving a small leftmost-spread anyway).
        if looks_centered && lines.len() <= 6 {
            return true;
        }

        // Cluster gap positions: count, for each observed gap, how many
        // other gaps fall within ±20pt. If any cluster contains gaps
        // from ≥30% of lines, it's a genuine column gutter.
        if !gap_positions.is_empty() && !looks_centered {
            let cluster_radius = 20.0_f32;
            // Require ≥3 gap positions (or 20% of lines, whichever is
            // larger) clustered within ±20pt. 20% accommodates pages
            // where header/footer/title rows dilute the body-line count
            // but a real multi-column body still dominates.
            let min_cluster = (3usize).max(lines.len() / 5);
            // Sort once + binary-search each gap's ±radius window instead of the
            // O(k^2) all-pairs scan. Returns false iff some gap's window holds
            // >= min_cluster gaps — identical to the pairwise version.
            let mut sorted_gaps = gap_positions.clone();
            sorted_gaps.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
            for &pos in &sorted_gaps {
                let lo = sorted_gaps.partition_point(|&p| p < pos - cluster_radius);
                let hi = sorted_gaps.partition_point(|&p| p <= pos + cluster_radius);
                if hi - lo >= min_cluster {
                    return false;
                }
            }
        }

        // With no column gutter found on any line, check that the majority
        // of lines are wide AND densely covered. This catches clean body
        // text where every line covers most of the region width.
        let width_threshold = region_width * 0.6;
        let mut wide_dense_lines = 0usize;
        for line_spans in lines.values() {
            sorted.clear();
            sorted.extend_from_slice(line_spans);
            sorted.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
            let extent_left = sorted.first().unwrap().0;
            let extent_right = sorted.iter().map(|(_, r, _)| *r).fold(f32::MIN, f32::max);
            let extent = extent_right - extent_left;
            if extent < width_threshold {
                continue;
            }
            // Use core_right (char-count estimate) rather than bbox.right
            // for coverage. bbox.right is inflated by tab characters and
            // trailing whitespace — tab-expanded table rows would otherwise
            // score 100% coverage and be misidentified as dense body text.
            let mut covered = 0.0f32;
            let mut last_end = f32::MIN;
            for &(l, _, i) in &sorted {
                let effective_right = core_right(&all_spans[i], 0.45, false).min(extent_right);
                let start = l.max(last_end);
                if effective_right > start {
                    covered += effective_right - start;
                    last_end = effective_right;
                }
            }
            if covered >= extent * 0.8 {
                wide_dense_lines += 1;
            }
        }
        wide_dense_lines * 2 >= lines.len()
    }

    /// Find vertical line (X-axis) split using index-based partitioning.
    ///
    /// Rejects lopsided splits where one side contains fewer than ~10% of
    /// the region's spans — those come from single-column pages where
    /// indentation or stray content creates a spurious density dip at
    /// one edge of the projection, not from a real column boundary.
    #[cfg(test)]
    fn find_horizontal_split_indexed(
        &self,
        all_spans: &[TextSpan],
        indices: &[usize],
    ) -> Option<(Vec<usize>, Vec<usize>)> {
        self.find_horizontal_split_with(all_spans, indices, &std::cell::OnceCell::new(), None)
    }

    /// [`Self::find_horizontal_split_indexed`] with the node's rail, once
    /// looked for, shared with the node's other cuts.
    fn find_horizontal_split_with(
        &self,
        all_spans: &[TextSpan],
        indices: &[usize],
        rail: &std::cell::OnceCell<Option<std::collections::HashSet<usize>>>,
        heading_row: Option<&std::cell::Cell<Option<i32>>>,
    ) -> Option<(Vec<usize>, Vec<usize>)> {
        let profile = self.horizontal_projection_indexed(all_spans, indices)?;

        // The corridor the cut is taken through: the profile's valley where
        // one was found, or a band the width of the valley floor around a
        // trough between two peaks.
        let (split_x, corridor) = if let Some((vs, ve, vw)) = self.find_valley(&profile) {
            if vw < self.min_valley_width {
                return None;
            }
            let (lo, hi) = (profile.x_min + vs as f32, profile.x_min + ve as f32);
            ((lo + hi) / 2.0, (lo, hi))
        } else {
            let x = self.find_split_between_peaks(&profile)?;
            let half = self.min_valley_width / 2.0;
            (x, (x - half, x + half))
        };

        if rail_stands_beyond(all_spans, indices, split_x, rail) {
            return None;
        }

        // A strip of line labels beside the lines they number is not a
        // column (see `is_line_label_strip`): read across the corridor.
        if is_line_label_strip(all_spans, indices, split_x) {
            return None;
        }

        // Reject splits where either resulting sub-column would be
        // narrower than ~60 pt (about 6 body-text characters at
        // 10 pt). Without this check, XY-cut recursion sub-splits
        // a single body column into sliver sub-blocks at internal
        // whitespace valleys (paragraph indentation, justified-line
        // trailing gaps, isolated short words), turning what should
        // be a clean column-major emit of a multi-column page into
        // a band-chunked stream. PDF spec §9.4.4 mentions "natural
        // reading order" but does not mandate a
        // minimum column width; this is a descriptive heuristic —
        // a real body column holds at least ~6 characters.
        const MIN_RESULT_WIDTH_PT: f32 = 60.0;
        let mut left_x_min = f32::MAX;
        let mut left_x_max = f32::MIN;
        let mut right_x_min = f32::MAX;
        let mut right_x_max = f32::MIN;
        for &i in indices {
            let l = all_spans[i].bbox.left();
            let r = all_spans[i].bbox.right();
            if l < split_x {
                left_x_min = left_x_min.min(l);
                left_x_max = left_x_max.max(r);
            } else {
                right_x_min = right_x_min.min(l);
                right_x_max = right_x_max.max(r);
            }
        }
        let left_w = left_x_max - left_x_min;
        let right_w = right_x_max - right_x_min;
        if left_w < MIN_RESULT_WIDTH_PT || right_w < MIN_RESULT_WIDTH_PT {
            return None;
        }

        // A span the projection never counted leaves no ink in the density
        // array, so a "valley" can be an artefact of the exclusion rather
        // than a real corridor. `horizontal_projection_indexed` drops every
        // span wider than 55% of the region so that a banner headline does
        // not hide the columns beneath it. That is right — but only when the
        // banner is peeled off first. Cutting straight through a run that
        // physically crosses the corridor splits one printed line between two
        // groups and emits its halves far apart.
        //
        // ISO 32000-1:2008 §9.4.4 computes the glyph displacement along the
        // writing axis and sets the other axis's component to 0, so a
        // horizontal run occupies one unbroken interval in X. If that
        // interval covers the candidate corridor on both sides, the corridor
        // is not empty and there is no column boundary here. Refuse the cut;
        // the recursion falls back to a row split, which is what peels a
        // banner off the columns underneath it.
        //
        // The measurement uses the same core-width estimate as the
        // projection (`core_right`, 0.45 em a display column, clamped to
        // `bbox.right()`) rather than the raw bbox, because extractor bboxes
        // overreach to the right on trailing whitespace and stretched
        // advances. `STRADDLE_TOL`
        // keeps a one-glyph overhang from counting as a crossing.
        let region_width = (left_x_max.max(right_x_max) - left_x_min.min(right_x_min)).max(1.0);
        let crosses: Vec<bool> = indices
            .iter()
            .map(|&i| {
                let s = &all_spans[i];
                let (l, r) = (s.bbox.left(), s.bbox.right());
                // Only spans the projection skipped can hide ink from it.
                if r - l <= region_width * 0.55 {
                    return false;
                }
                let core_right = core_right(s, 0.45, false);
                l < split_x - STRADDLE_TOL && core_right > split_x + STRADDLE_TOL
            })
            .collect();
        let crossing_count = crosses.iter().filter(|c| **c).count();
        // A crossing run that shares its line with a run it merely abuts is a
        // row carried across the corridor (a label with its leader dots running
        // up to the value set beside it), not a banner over the columns: a
        // banner stands on a line of its own, above or below the columns, and
        // a run drawn over the whole of another is no neighbour. Same line
        // means the same row band (`ROW_BAND_TOLERANCE_PT`); abutting means
        // overlapping the other run by less than half of its width. Cutting
        // there reads every label before any value. One line is judged by
        // the baselines themselves, within a third of the taller run's
        // height, not by the fixed row bands they are filed in: two runs on
        // one baseline whose height falls on a band's edge are one line, and
        // large type keeps a tolerance of its own size. At most
        // `NEAR_CANDIDATES` runs of a row are asked about each crossing run.
        let row_of = |y: f32| (y / crate::utils::ROW_BAND_TOLERANCE_PT).round() as i64;
        // The rows are asked about only for a crossing run; with none, the
        // answer is no and they are not filed.
        let mut row_runs: std::collections::HashMap<i64, Vec<usize>> =
            std::collections::HashMap::new();
        if crossing_count > 0 {
            for &i in indices {
                if !crate::utils::is_blank(&all_spans[i].text) {
                    row_runs
                        .entry(row_of(all_spans[i].bbox.y))
                        .or_default()
                        .push(i);
                }
            }
        }
        let carried_lines: std::collections::BTreeSet<i64> = indices
            .iter()
            .zip(crosses.iter())
            .filter(|(&i, &crossing)| {
                let a = &all_spans[i].bbox;
                if !crossing {
                    return false;
                }
                // The bands a baseline within a run's height of `a`'s can be in.
                let reach = a.height.abs().max(1.0);
                (row_of(a.y - reach)..=row_of(a.y + reach)).any(|row| {
                    row_runs.get(&row).is_some_and(|row| {
                        row.iter().take(NEAR_CANDIDATES).any(|&j| {
                            let b = &all_spans[j].bbox;
                            let one_line =
                                (a.y - b.y).abs() <= a.height.abs().max(b.height.abs()) / 3.0;
                            // Any run on the line counts, a script included: a
                            // line whose subscripted term stands at the gutter is
                            // one line, and a value set in another size than its
                            // label is carried with it.
                            j != i && one_line && row_is_carried_across(a, b, split_x)
                        })
                    })
                })
            })
            .map(|(&i, _)| row_of(all_spans[i].bbox.y))
            .collect();
        // A heading drawn in pieces across a table, one line between the
        // rows the corridor divides, is a banner over the rows below it, not
        // a row carried across: a receipt carries row after row, and a line
        // whose script stands at the gutter has no divided rows around it.
        // The divided rows: runs of words ending short of the corridor and
        // runs of words starting past it, on one band. A contents page's
        // leaders and page numbers past the corridor are no cell of words.
        let divided = |above: bool| {
            let Some(&line) = carried_lines.first() else {
                return 0;
            };
            row_runs
                .iter()
                .filter(|(&row, _)| {
                    if above {
                        row > line + 1
                    } else {
                        row < line - 1
                    }
                })
                .filter(|(_, runs)| {
                    let worded = |j: usize| all_spans[j].text.chars().any(char::is_alphabetic);
                    runs.iter()
                        .any(|&j| all_spans[j].bbox.right() <= split_x && worded(j))
                        && runs
                            .iter()
                            .any(|&j| all_spans[j].bbox.left() >= split_x && worded(j))
                })
                .count()
        };
        // A heading inside the table stands inset from both of its edges; a
        // line of prose across the measure under it reaches them.
        let inset = || {
            let Some(&line) = carried_lines.first() else {
                return false;
            };
            let (lo, hi) = indices.iter().fold((f32::MAX, f32::MIN), |a, &i| {
                (a.0.min(all_spans[i].bbox.left()), a.1.max(all_spans[i].bbox.right()))
            });
            let runs: Vec<usize> = (line - 1..=line + 1)
                .filter_map(|r| row_runs.get(&r))
                .flatten()
                .copied()
                .filter(|&j| !crate::utils::is_blank(&all_spans[j].text))
                .collect();
            let (l, r, em) = runs.iter().fold((f32::MAX, f32::MIN, 0.0f32), |a, &j| {
                let s = &all_spans[j];
                (a.0.min(s.bbox.left()), a.1.max(s.bbox.right()), a.2.max(s.font_size))
            });
            !runs.is_empty() && l - lo >= em && hi - r >= em
        };
        let a_heading_between_divided_rows =
            carried_lines.len() == 1 && divided(true) >= 2 && divided(false) >= 2 && inset();
        if !carried_lines.is_empty() && !a_heading_between_divided_rows {
            return None;
        }
        // A crossing run alone is not enough to refuse the cut. A banner
        // headline sitting *above* two real columns crosses every candidate
        // corridor between them, and refusing there costs the column split on
        // ordinary two-column prose — which then reads row-major and glues a
        // hyphenated word to the facing column's continuation.
        //
        // Exactly one benign shape exists: a single banner over two columns
        // that run together down the page. Both halves of that matter.
        //
        // A corridor crossed again and again is not a corridor. A contents
        // page whose every subchapter title spans the measure crossed one
        // candidate 22 times; two columns of prose under one heading crossed
        // theirs once.
        //
        // And a real column runs most of the region's height, so two of them
        // are near-coextensive: the prose page's halves spanned 18..635 and
        // 20..635 of a 617 pt region. The bands this guard exists for do not —
        // a newspaper masthead's side holds a nameplate and a dateline over
        // 28% of the region, and a contents page's page-number column is a
        // short band nested inside the full-measure titles beside it.
        //
        // A single banner is measured as furniture, not as a member of the
        // column its left edge happens to land in. It is bucketed by that
        // edge like everything else, so its own height counted as that
        // column's and stretched the region both sides are scored against —
        // backwards for the one shape this allowance exists for. A banner
        // printed 35 pt above two 112 pt columns of equal height put the left
        // side at 152 pt of a 159 pt region and the right at 112, and the two
        // columns scored 70 % against each other when they are the same
        // height. The columns are what has to be near-coextensive.
        //
        // Only for a single crossing. Where a corridor is crossed again and
        // again the crossing runs ARE the page's content — a contents page's
        // full-measure titles are its column — so those keep their height.
        // A side that is nothing but the banner is not a column either.
        let banner_is_furniture = crossing_count == 1;
        let mut left_lo = f32::MAX;
        let mut left_hi = f32::MIN;
        let mut right_lo = f32::MAX;
        let mut right_hi = f32::MIN;
        let (mut left_n, mut right_n) = (0usize, 0usize);
        // The vertical extent of what each side holds BESIDES the crossing
        // runs, for the test below.
        let mut rows_left = (f32::MAX, f32::MIN);
        let mut rows_right = (f32::MAX, f32::MIN);
        for (&i, &crossing) in indices.iter().zip(crosses.iter()) {
            let b = &all_spans[i].bbox;
            let (lo, hi) = (b.y, b.y + b.height.abs());
            if !crossing {
                let side = if b.left() < split_x {
                    &mut rows_left
                } else {
                    &mut rows_right
                };
                side.0 = side.0.min(lo);
                side.1 = side.1.max(hi);
            }
            if banner_is_furniture && crossing {
                continue;
            }
            if b.left() < split_x {
                left_lo = left_lo.min(lo);
                left_hi = left_hi.max(hi);
                left_n += 1;
            } else {
                right_lo = right_lo.min(lo);
                right_hi = right_hi.max(hi);
                right_n += 1;
            }
        }
        // A corridor is a gutter only where the rows on either side of it
        // leave it empty. The profile's valley is where the density falls
        // under a fraction of the peak, and that is right for finding a
        // gutter beside a dense column — a stray stub or a folio in the
        // gutter must not hide it. But where one side of a region is much
        // denser than the other, a band holding a row or two of ordinary
        // words scores as a valley too, and the valley reaches into the
        // ragged line ends of the column beside it.
        //
        // The page that exposed it: a paragraph set one run per word (the
        // justifier's word gaps exceed the merge threshold) beneath a
        // letter-spaced listing and above the page's footnotes. The listing
        // and footnote rows made the left mass dense, and everything right of
        // the listing fell under the threshold: the valley was some seventy
        // points wide, with short words inside it on the paragraph's own
        // rows. Its centre landed in a word gap, the full lines around it
        // crossed the corridor, the two halves were close enough in height to
        // pass for columns, and the cut was taken: the first half of a
        // hyphenated word was emitted three lines from its second half.
        //
        // What tells that corridor from a gutter is the rows. On every row
        // the corridor divides — a row with runs on both sides of it — the
        // corridor held letters: the paragraph's short words on its rows,
        // the listing's spaced glyphs on the rest. On the page's real gutter,
        // measured the same way, two of forty such rows hold letters in the
        // valley (a line end the valley's fringe reaches, a listing fragment)
        // and the rest hold nothing. A title set one run per word across the
        // head of a two-column paper puts words in its gutter on one row;
        // the thirty rows of column beneath it put nothing there. So the cut
        // is refused when the rows the corridor divides hold letters in it
        // on at least half of them, and on at least two. Digits alone do not
        // count: a folio or a verse number centred between two columns is
        // furniture in the gutter, not text across it.
        //
        // ISO 32000-1:2008 §9.4.4 (docs/spec/pdf.md:17396): a horizontal
        // run occupies one unbroken interval on the writing axis, so a run
        // of letters whose interval lies inside the corridor is proof there
        // is text there and no column boundary on that row.
        //
        // A row is divided by the corridor only when both its sides carry
        // letters, and the letters inside the corridor count only when they
        // continue the row's own text — a word space or less after the run
        // to their left. A chart beside a paragraph shares its rows and puts
        // an axis title in the corridor, but that title sits three or four
        // ems from the paragraph's line end; a column of tick numerals is
        // not the other half of a paragraph's lines at all. The paragraph
        // that exposed this has `no` five points after `is` and `file` ten
        // points after `no`: the corridor runs through the middle of a line.
        //
        // A row also continues across the corridor when nothing sits inside
        // it but the last letters before it and the first after it are a
        // word space apart. A figure caption set one run per word
        // under two side-by-side plots is such a row: the plots' tick
        // labels leave a corridor between them that is a word gap on the
        // caption's row, and the caption's own words — `Case` and `3]`,
        // `Darcy` and `Velocity` — are what the valley falls between. Its
        // halves were dealt to the two sides and emitted a paragraph apart.
        let band = |y: f32| (y / crate::utils::ROW_BAND_TOLERANCE_PT).round() as i32;
        // Per row: (left, ink right, has letters, font size, chain right),
        // non-crossing.
        let mut rows: std::collections::BTreeMap<i32, Vec<(f32, f32, bool, f32, f32)>> =
            std::collections::BTreeMap::new();
        for (&i, &crossing) in indices.iter().zip(crosses.iter()) {
            if crossing {
                continue;
            }
            let s = &all_spans[i];
            let letters = s.text.chars().any(|c| c.is_alphabetic());
            let ink_right = core_right(s, 0.45, false);
            // The run's ink for the chain test: its box, capped at 0.6 em
            // per display column so a trailing space's advance does not
            // count. A run
            // that ends in a glyph has no trailing space to discount, and
            // 0.6 em cut short a line of wide capitals — a bold `BOLDWORD`
            // averages 0.75 em a glyph — opening a gap after it the page does
            // not have, and the line was cut there. Such a run is
            // capped at 1 em a glyph, which no glyph exceeds, so a box wider
            // than its text — a form field's rectangle around its value —
            // still does not reach across to the next field.
            let per_glyph = if s.text.ends_with(char::is_whitespace) {
                0.6
            } else {
                1.0
            };
            let chain_right = core_right(s, per_glyph, false);
            rows.entry(band(s.bbox.y)).or_default().push((
                s.bbox.left(),
                ink_right,
                letters,
                s.font_size,
                chain_right,
            ));
        }
        // Where the right column's lines begin: the x positions at which
        // the first letters right of the split start on a quarter of the
        // divided rows, and on three at least. A row whose right-hand letters
        // start at one of them is a column row and cannot bridge, whatever
        // its gap — an OCR'd dictionary's long entry ends a word space short
        // of the next column, and a two-column reference list's numbers sit
        // close to the gutter; a hanging-indent column has two such
        // positions, which is why they are clustered rather than reduced to
        // one. A caption's word right of the corridor starts wherever the
        // words before it end.
        //
        // A column's edge is where its lines begin — most of them, or a
        // hanging-indent list's label, body and continuation shares of them.
        // Three rows alone are not an edge: a single-column mathematics page
        // set one run per word reached here with many divided rows, and three
        // of them had a word beginning within 4 pt of one another right of a
        // word-gap corridor — chance, on a page of word starts — so the rows
        // that chained across were held to be column rows, the cut was taken
        // and the tails of the lines were emitted at the foot of the page,
        // where `.text` read the page whole.
        let right_column_edges: Vec<f32> = {
            let starts: Vec<f32> = rows
                .values()
                .filter(|runs| {
                    runs.iter().any(|r| r.2 && r.0 < split_x)
                        && runs.iter().any(|r| r.2 && r.0 >= split_x)
                })
                .filter_map(|runs| {
                    runs.iter()
                        .filter(|r| r.2 && r.0 >= split_x)
                        .map(|r| r.0)
                        .fold(None, |m: Option<f32>, x| Some(m.map_or(x, |m| m.min(x))))
                })
                .collect();
            let least = starts.len().div_ceil(4).max(3);
            crate::document::PdfDocument::aligned_positions(&starts, 4.0, least)
        };
        // Where the lines right of the split begin, measured on EVERY row
        // with letters there, not only on the rows the corridor divides. The
        // edge above is read off the divided rows because a word-gap
        // corridor through one column divides most of its rows; but where a
        // column's lines share no row with the column beside it — an OCR'd
        // newspaper sets each column's baselines a few points off its
        // neighbour's — the divided rows are one or two and show no edge,
        // while the column's own rows begin at one x on six rows of eight.
        // Rows of letters right of the split only are the column's lines
        // as much as divided ones are; the edge is held to the same bar.
        let right_line_edges: Vec<f32> = {
            let starts: Vec<f32> = rows
                .values()
                .filter_map(|runs| {
                    runs.iter()
                        .filter(|r| r.2 && r.0 >= split_x)
                        .map(|r| r.0)
                        .fold(None, |m: Option<f32>, x| Some(m.map_or(x, |m| m.min(x))))
                })
                .collect();
            let least = starts.len().div_ceil(4).max(3);
            crate::document::PdfDocument::aligned_positions(&starts, 4.0, least)
        };
        // Whether the corridor stands between two columns by the rows that
        // do not cross it. Four things say so, and each has a page that
        // fools the others:
        //
        // - a right-hand column whose lines begin at one x
        //   (`right_line_edges`), and at least three rows of letters on each
        //   side alone. A word-gap corridor through one column of prose has
        //   no such rows — nothing stands right of it but the ends of the
        //   lines that run through it — and a font-change seam through a
        //   mathematics page's paragraph has no right-hand rows of its own.
        //   The rows the corridor divides are not held against it: two
        //   columns set on shared baselines divide most of their rows, and an
        //   OCR'd newspaper's third and fourth columns shared sixteen and
        //   stood alone on twelve.
        // - the two sides stand beside each other: the rows of each side
        //   alone share half the height of the shorter side. A title above a
        //   standfirst with a caption below it has rows on the left alone and
        //   rows on the right alone too, but one set over the other, and the
        //   standfirst between them is a banner, not lines run together
        //   across a gutter.
        // - each side is a column of text: letters on at least half the rows
        //   it has ink on. A contents page's part numbers stand left of its
        //   titles on every row, the titles begin at one x, and the headings
        //   the numbers stand beside are rows of letters on the left alone;
        //   but the numbers are digits, and the rows they stand on are rows
        //   of a list read across, not of two columns.
        // - the two sides are set to one measure: the median width of the
        //   lines each side holds alone is within a factor of two of the
        //   other's. A bootloader listing indents its code a pica from the
        //   labels and headings at the margin; the labels stand alone on
        //   their rows, the code's lines begin at one x, and the paragraphs
        //   of prose between them cross the corridor — but a label is a word,
        //   and a column of words beside a column of code is one column with
        //   an indent in it.
        let (mut left_widths, mut right_widths): (Vec<f32>, Vec<f32>) = (Vec::new(), Vec::new());
        let (mut only_left, mut only_right) = (0usize, 0usize);
        let (mut left_ink, mut right_ink, mut left_letters, mut right_letters) =
            (0usize, 0usize, 0usize, 0usize);
        // The bands the rows of each side alone span, lowest and highest.
        let (mut left_span, mut right_span) = ((i32::MAX, i32::MIN), (i32::MAX, i32::MIN));
        for (&row, runs) in &rows {
            let left = runs.iter().any(|r| r.2 && r.0 < split_x);
            let right = runs.iter().any(|r| r.2 && r.0 >= split_x);
            left_ink += usize::from(runs.iter().any(|r| r.0 < split_x));
            right_ink += usize::from(runs.iter().any(|r| r.0 >= split_x));
            left_letters += usize::from(left);
            right_letters += usize::from(right);
            // The row's letters from its first to its last, by the chain
            // test's ink measure.
            let measure = || -> f32 {
                let (lo, hi) = runs
                    .iter()
                    .filter(|r| r.2)
                    .fold((f32::MAX, f32::MIN), |(lo, hi), r| (lo.min(r.0), hi.max(r.4)));
                (hi - lo).max(0.0)
            };
            match (left, right) {
                (true, false) => {
                    only_left += 1;
                    left_span = (left_span.0.min(row), left_span.1.max(row));
                    left_widths.push(measure());
                },
                (false, true) => {
                    only_right += 1;
                    right_span = (right_span.0.min(row), right_span.1.max(row));
                    right_widths.push(measure());
                },
                _ => {},
            }
        }
        let median = |mut w: Vec<f32>| -> f32 {
            if w.is_empty() {
                return 0.0;
            }
            w.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
            w[w.len() / 2]
        };
        let (left_measure, right_measure) = (median(left_widths), median(right_widths));
        let columns_beside = !right_line_edges.is_empty()
            && only_left.min(only_right) >= 3
            && left_letters * 2 >= left_ink
            && right_letters * 2 >= right_ink
            && left_measure * 2.0 >= right_measure
            && right_measure * 2.0 >= left_measure
            && {
                // Both spans are set: each side has three rows of its own.
                let shared = left_span.1.min(right_span.1) - left_span.0.max(right_span.0);
                let shorter = (left_span.1 - left_span.0).min(right_span.1 - right_span.0);
                shared > 0 && 2 * shared >= shorter
            };
        let (mut divided, mut divided_with_text) = (0usize, 0usize);
        for runs in rows.values() {
            let letters_left = runs.iter().any(|r| r.2 && r.0 < split_x);
            let letters_right = runs.iter().any(|r| r.2 && r.0 >= split_x);
            if !(letters_left && letters_right) {
                continue;
            }
            divided += 1;
            let right_start = runs
                .iter()
                .filter(|r| r.2 && r.0 >= split_x)
                .map(|r| (r.0, r.3))
                .fold(None, |m: Option<(f32, f32)>, r| match m {
                    Some(b) if b.0 <= r.0 => Some(b),
                    _ => Some(r),
                });
            let at_column_edge = right_start.is_some_and(|(start, _)| {
                right_column_edges.iter().any(|e| (start - e).abs() <= 4.0)
            });
            let at_line_edge = right_start.is_some_and(|(start, _)| {
                right_line_edges.iter().any(|e| (start - e).abs() <= 4.0)
            });
            // A run of letters with ink in the corridor, a word space or
            // less after a run to its left. It need not sit wholly inside
            // the corridor: an inline symbol that starts in it and ends past
            // its edge — `dh`, `κ`, `(` on a mathematics page whose valley
            // fell on a font-change seam at x≈138 — is text across it as
            // much as a word that fits. Held to runs wholly inside, the rule
            // credited only a third of the rows such symbols sat on, and the
            // page was cut at the seam and read a phrase ending in a symbol
            // apart from the rest of its sentence.
            let mut sorted: Vec<&RowRun> = runs.iter().collect();
            sorted.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
            let continues_the_row = a_run_in_the_corridor_continues_another(&sorted, corridor);
            // Or a run of letters from the left whose own ink reaches a third
            // of the way into the corridor and whose sentence goes on within
            // an em of where it ends: a bold `Note 2.3.` ending a third of the
            // way into a corridor, its sentence resuming a word space on. The resumption is
            // what tells it from a column's ragged line ends: a three-column
            // page whose middle column ends at 380..390 in a valley of
            // 357..402 reaches in on every row, and its third column begins
            // 12 pt on, a gutter and not a word space. The ink is the run's
            // box capped at 0.6 em per glyph, as for the chain test, since
            // the 0.45 em core estimate stops short of a label's real end.
            //
            // Not where the resumption is the next column's line: where the
            // corridor stands between columns (`columns_beside`), a row whose
            // right-hand letters begin where that column's lines begin is a
            // column row, whatever its gap, as for the chain test below. An
            // OCR'd newspaper sets its columns 6 pt apart in 8 pt type, and
            // every line of the third column that ran to the measure reached
            // a third into the gutter with the fourth column's line under an em on
            // — five rows of ten, and the two columns were read across each
            // other; a speck the OCR read as `¯` four points left of the
            // second column's edge did the same on the one row a gutter
            // divided between the first two.
            let letter_starts: Vec<f32> = sorted.iter().filter(|r| r.2).map(|r| r.0).collect();
            let reaches_in = !((at_column_edge || at_line_edge) && columns_beside)
                && runs.iter().any(|l| {
                    l.2 && l.0 < corridor.0
                        && l.4 > corridor.0 + (corridor.1 - corridor.0) / 3.0
                        && {
                            // The first letters that begin where it ends.
                            let next = letter_starts.partition_point(|&start| start <= l.4 - 0.5);
                            letter_starts
                                .get(next)
                                .is_some_and(|start| start - l.4 <= l.3)
                        }
                });
            let continues_the_row = continues_the_row || reaches_in;
            // Or the row's runs chain across the corridor a word space at a
            // time, from letters on its left to letters on its right. The
            // links need not be letters: `[Test Case` + `3]` + `(Left)` is
            // one caption, and the `3]` the valley fell on is the link. A
            // folio centred in a gutter is a digit run with no letters a
            // word space away on either side and does not chain.
            //
            // A word space is at most three quarters of an em — a justified
            // line stretches one to half an em or so — and the narrowest
            // gutter seen on an OCR'd journal page is two thirds. The seams
            // are measured on each run's ink, taken as the smaller of its
            // box and 0.6 em per glyph: the projection's 0.45 em core
            // estimate opened a gap of several ems between a bold label and
            // the next word where the page has a word space, and the raw box reaches
            // past the ink on a justified line's trailing space, which made
            // every row of a two-column paper "chain" across its gutter.
            let bridges_the_corridor = {
                let mut bridged = false;
                // A chain begun at a link of one that broke ends no further on
                // than it, and breaks where it did.
                let mut broken_at = 0;
                for (i, start) in sorted.iter().enumerate() {
                    if i < broken_at || !start.2 || start.1 > corridor.0 + 0.5 {
                        continue;
                    }
                    let mut end = start.4;
                    let mut fs = start.3;
                    broken_at = sorted.len();
                    for (k, link) in sorted.iter().enumerate().skip(i + 1) {
                        if link.0 - end > 0.75 * fs.max(link.3) {
                            broken_at = k;
                            break;
                        }
                        if link.2 && link.0 >= corridor.1 - 0.5 {
                            bridged = true;
                            break;
                        }
                        end = end.max(link.4);
                        fs = link.3;
                    }
                    if bridged {
                        break;
                    }
                }
                bridged
            };
            if continues_the_row || (bridges_the_corridor && !at_column_edge) {
                divided_with_text += 1;
            }
        }
        // A run that itself crosses the corridor — letters on its left,
        // letters on its right, the corridor inside it — is a row of text
        // through the corridor by the same clause, and the plainest one. Such
        // runs are left out of `rows` because the projection never counted
        // them, and they were left out of this count too, so the count saw a
        // line only where the producer had split it: an OCR'd page of
        // full-measure prose refused its word-gap corridor while its lines
        // arrived in two or three runs each (five rows divided, three with
        // text across) and took the cut once the runs merged — one
        // row divided, none with text — and read its right-hand ends as a
        // second column. The single banner over two columns is furniture
        // here as everywhere in this function (`banner_is_furniture`) and is
        // not counted; two or more crossing runs are the page's content.
        //
        // Unless the corridor stands between two columns by the rows that
        // do not cross it (`columns_beside`). An OCR'd newspaper read two
        // columns' lines as one on eight rows, from the first column's
        // margin to the second's measure, while above them six lines of the
        // second column began within four points of x=181 and nine rows held
        // letters on the left alone and seven on the right; counting the
        // eight refused the gutter and the six lines above were read across
        // the first column's. A page of full-measure prose whose lines
        // merged has no such rows. And the crossing runs are an interruption
        // of the two columns, not the region's own lines or a block above or
        // below them: fewer than twice the rows the smaller side holds
        // alone, and every one of them with lines of the right-hand column
        // — rows whose right-hand letters begin at its edge — both above it
        // and below it. A column of the Congressional Record crosses its
        // own centred headings' corridor on forty-two lines and holds twelve
        // indented rows right of it — one column with short lines in it, not
        // two; a programme's introductory paragraph crosses the corridor
        // between its schedule's times and venues above the schedule, not
        // inside it; and a payment notice's headline and lead sentence cross
        // the gutter between its bullet columns above them, where the
        // column's lines have not yet begun.
        let crossings_interrupt_columns =
            columns_beside && crossing_count < 2 * only_left.min(only_right) && {
                let edge_rows: Vec<i32> = rows
                    .iter()
                    .filter(|(_, runs)| {
                        runs.iter()
                            .filter(|r| r.2 && r.0 >= split_x)
                            .map(|r| r.0)
                            .fold(None, |m: Option<f32>, x| Some(m.map_or(x, |m| m.min(x))))
                            .is_some_and(|start| {
                                right_line_edges.iter().any(|e| (start - e).abs() <= 4.0)
                            })
                    })
                    .map(|(&row, _)| row)
                    .collect();
                let (lowest, highest) = (edge_rows.iter().min(), edge_rows.iter().max());
                indices
                    .iter()
                    .zip(crosses.iter())
                    .filter(|(_, &c)| c)
                    .all(|(&i, _)| {
                        let row = band(all_spans[i].bbox.y);
                        highest.is_some_and(|&e| e > row) && lowest.is_some_and(|&e| e < row)
                    })
            };
        // Nor where the crossing runs are a block above or below the rows
        // the corridor divides, not lines among them: every crossing run
        // stands above the highest such row or below the lowest, and they are
        // fewer than those rows. An invoice sets its address block beside a
        // block of labelled dates, the two on interleaved baselines, with the
        // item table and the payment notes across the measure under both;
        // counted as rows through the corridor, the table and notes refused
        // the gutter and the address lines were read in turn with the dates.
        // They are fewer than the rows the two columns hold, counting the
        // narrower column's rows of its own: a page of full-measure lines
        // under a few short ones has no second column, and its lines outnumber
        // them.
        let crossings_outside_the_rows =
            !crossings_interrupt_columns && crossing_count > 0 && {
                let divided_rows: Vec<i32> = rows
                    .iter()
                    .filter(|(_, runs)| {
                        runs.iter().any(|r| r.2 && r.0 < split_x)
                            && runs.iter().any(|r| r.2 && r.0 >= split_x)
                    })
                    .map(|(&row, _)| row)
                    .collect();
                let lowest = divided_rows.iter().copied().min();
                let highest = divided_rows.iter().copied().max();
                match (lowest, highest) {
                    (Some(lo), Some(hi)) => {
                        // However many the lines across, where they stand
                        // above or below the column beside the corridor:
                        // every row the right side holds alone, and every
                        // row the corridor divides, lies between the lines
                        // across above it and those below (prose wrapped
                        // beside a figure, the figure's labels at its right,
                        // the paragraph set across the measure over and
                        // under both). A single column's line ends, taken for a
                        // second column, stand among its lines across.
                        let crosser_rows = || {
                            indices
                                .iter()
                                .zip(crosses.iter())
                                .filter(|(_, &c)| c)
                                .map(|(&i, _)| band(all_spans[i].bbox.y))
                        };
                        let (band_lo, band_hi) = (lo.min(right_span.0), hi.max(right_span.1));
                        let column_beyond_the_block = only_left.min(only_right) >= 3
                            && crosser_rows().all(|row| row < band_lo || row > band_hi);
                        (column_beyond_the_block
                            || crossing_count < divided_rows.len() + only_left.min(only_right))
                            && indices.iter().zip(crosses.iter()).filter(|(_, &c)| c).all(
                                |(&i, _)| {
                                    let row = band(all_spans[i].bbox.y);
                                    row < lo || row > hi
                                },
                            )
                    },
                    _ => false,
                }
            };
        let crossings_interrupt_columns = crossings_interrupt_columns || crossings_outside_the_rows;
        if !banner_is_furniture && !crossings_interrupt_columns {
            for (&i, &crossing) in indices.iter().zip(crosses.iter()) {
                if !crossing {
                    continue;
                }
                let s = &all_spans[i];
                if s.text.chars().any(|c| c.is_alphabetic()) {
                    divided += 1;
                    divided_with_text += 1;
                }
            }
        }
        // One row is enough when it is the only row the corridor divides: a
        // caption under two plots is the single row with letters on both
        // sides, and cutting it in two is the whole harm. Where the
        // corridor divides many rows — two columns of prose under a title
        // set one run per word — the title alone is still outvoted.
        //
        // Outvoted by column rows, that is. A column has an edge: its lines
        // begin at one x, or at a hanging indent's two. Where no quarter of
        // the divided rows begin their right-hand letters at one x, there is
        // no right column for the corridor to be the gutter of, and the rows
        // that outvote the text are something else — on a single-column
        // mathematics page they are display equations, each with its condition
        // set a tab to the right (`… ≤ b    i ∈ {1, …, n}   (5)`), and a
        // dozen of them outvoted ten lines of prose that ran across a word-gap
        // corridor. The cut was taken and the page's running head came out
        // split in two with the prose interleaved. Without a right column, one row of text across the
        // corridor is enough to refuse it.
        //
        // Unless the corridor has columns on both sides by another measure:
        // the rows that carry letters on ONE side of it only. A page of two
        // plots with their captions shares only three rows of letters across
        // the corridor — two caption lines and a running head set one run
        // per word — and three rows cannot show a column edge; but twelve
        // rows carry letters left of the corridor alone and twenty-two right
        // of it alone, the plots' axis labels and each column's own
        // captions, which no word-gap corridor through a single column of
        // prose ever has on its right. Where each side holds at least three
        // such rows, and at least as many as the corridor divides, the
        // corridor stands between columns and one row across it is outvoted
        // as anywhere else. The tagged two-column sample's display
        // mathematics, whose lines begin at no shared x, is the same shape:
        // 22 rows left alone, 15 right alone, 7 divided.
        let columns_on_both_sides = {
            let fewer = only_left.min(only_right);
            fewer >= 3 && fewer >= divided
        };
        let corridor_holds_text = divided_with_text >= 1
            && (divided_with_text * 2 >= divided
                || (right_column_edges.is_empty() && !columns_on_both_sides));
        if corridor_holds_text {
            return None;
        }
        let region_height = (left_hi.max(right_hi) - left_lo.min(right_lo)).max(1.0);
        let shorter_side = (left_hi - left_lo).min(right_hi - right_lo);
        // A band that stops far short of the region is not a column. What
        // counts as "far short" cannot be a fifth, though: columns of running
        // text are only near-coextensive when nothing interrupts them. On a
        // news page a photograph, an advertisement or the end of the story
        // stops one column well above the other, and the two sides are then
        // genuinely uneven — one measured pair ran 749.6 pt against 597.6 pt
        // of a 755.6 pt region, a 0.79 ratio, while a second page's columns
        // sat at the same 0.79. Both are ordinary three-column news pages
        // whose columns this guard refused, taking no cut at all and leaving
        // the columns to be read across the page.
        //
        // The shapes the guard exists to refuse are far shorter than that: a
        // masthead's side, holding only a nameplate and a dateline, covers
        // 28% of the region, and a contents page's page-number column is a
        // short band nested inside the full-measure titles beside it.
        //
        // Nothing observed falls between those and a real column, and the
        // observed columns spread wider than any near-coextensive reading
        // admits — 0.746 and 0.480 on a two-column typescript, 0.79 on two
        // news pages. So the line is what separates a column from a band
        // rather than what separates a column from its neighbour: a column
        // covers at least half the region it is a column of; a run of
        // furniture beside one does not.
        //
        // Excluding the crossing runs from the two sides' extents was tried
        // instead, on the theory that several banners over real columns are
        // still furniture. It moves the run counts and not the extents — the
        // crossing runs are not what reaches furthest on either side — and
        // left every affected page exactly where it was.
        // A heading across the corridor between rows that both sides fill:
        // a run narrower than the banner bar (so not among `crosses`) whose
        // ink still spans the corridor, no run of its row starting right of
        // the corridor, inset from both
        // edges of the region by its own size, with the nearest row of words
        // above it and the nearest below it each holding words on both sides
        // of the corridor. The columns stop at it and start again under it, as
        // a form's full-width box opens with its heading between two rows of
        // fields: the cut is refused, and the region is cut into rows at the
        // heading, the column cut being clear only for the whole region (the
        // recursive cut's own rule). A title over the columns has no row
        // above it, a footer none below, and a column's own heading words on
        // one side only. Asked only by a caller that cuts the region into
        // rows at the heading (`heading_row`); for any other, the cut stands
        // as before.
        let heading_interrupts_the_columns: Option<i32> = if heading_row.is_none() {
            None
        } else {
            let (lo, hi) = (left_x_min.min(right_x_min), left_x_max.max(right_x_max));
            // The heading stands in a band ruled across the region: a drawn
            // rule within an em and a half above its line and another within
            // an em and a half below, each reaching across the region (to
            // within an em of its edges). A form's box across its columns is
            // ruled so; a caption between two tables, a plot's title between
            // two plots, a centred line of a footer are not.
            let band_of = |y: f32| (y / crate::utils::ROW_BAND_TOLERANCE_PT).round() as i32;
            let in_a_ruled_band = |row: i32, em: f32| {
                let (bottom, top) = indices
                    .iter()
                    .filter(|&&i| band_of(all_spans[i].bbox.y) == row)
                    .fold((f32::INFINITY, f32::NEG_INFINITY), |a, &i| {
                        (a.0.min(all_spans[i].bbox.y_min()), a.1.max(all_spans[i].bbox.y_max()))
                    });
                if !(bottom.is_finite() && top.is_finite()) {
                    return false;
                }
                let reach = 1.5 * em;
                ruled_across(lo + em, hi - em, top - 0.5, top + reach)
                    && ruled_across(lo + em, hi - em, bottom - reach, bottom + 0.5)
            };
            let divided = |runs: &Vec<(f32, f32, bool, f32, f32)>| {
                runs.iter().any(|r| r.2 && r.1 <= split_x + STRADDLE_TOL)
                    && runs.iter().any(|r| r.2 && r.0 >= split_x - STRADDLE_TOL)
            };
            let worded = |runs: &Vec<(f32, f32, bool, f32, f32)>| runs.iter().any(|r| r.2);
            rows.iter()
                .filter(|(&row, runs)| {
                let spans_corridor = runs
                    .iter()
                    .any(|r| r.2 && r.0 < split_x - STRADDLE_TOL && r.1 > split_x + STRADDLE_TOL);
                if !spans_corridor || runs.iter().any(|r| r.2 && r.0 >= split_x - STRADDLE_TOL) {
                    return false;
                }
                let (l, r, em) = runs.iter().fold((f32::MAX, f32::MIN, 0.0f32), |a, x| {
                    (a.0.min(x.0), a.1.max(x.1), a.2.max(x.3))
                });
                if !(l - lo >= em && hi - r >= em) {
                    return false;
                }
                let above = rows.range(row + 1..).find(|(_, rs)| worded(rs));
                let below = rows.range(..row).rev().find(|(_, rs)| worded(rs));
                matches!((above, below), (Some((_, a)), Some((_, b))) if divided(a) && divided(b))
                    && in_a_ruled_band(row, em)
            })
                .map(|(&row, _)| row)
                .max()
        };
        // The region is cut into rows above the topmost such heading
        // (`heading_row`, in the row bands of `band`): the columns above it
        // are read as columns, the boxes from it down row by row. Cut
        // anywhere else, the refusal stands again in every part that still
        // holds the heading, and the columns above are cut into rows too.
        if let (Some(row), Some(cell)) = (heading_interrupts_the_columns, heading_row) {
            cell.set(Some(row));
            return None;
        }
        const COLUMN_HEIGHT_FRACTION: f32 = 0.5;
        let sides_are_columns =
            left_n > 0 && right_n > 0 && shorter_side >= region_height * COLUMN_HEIGHT_FRACTION;
        if crossing_count > 0 && !sides_are_columns {
            return None;
        }

        // Partition by span LEFT EDGE (where the glyphs actually start),
        // not bbox.right() and not center. Extractor bboxes overreach to
        // the right (trailing whitespace / stretched advance widths), and
        // for wide single-column body spans the center can also drift
        // past the split. Left edge is anchored to the true glyph start
        // and reliably places each span into its actual column.
        let (left, right): (Vec<usize>, Vec<usize>) = indices
            .iter()
            .partition(|&&i| all_spans[i].bbox.left() < split_x);

        if left.is_empty() || right.is_empty() {
            return None;
        }

        // Real column splits produce balanced partitions. A 95/5 split is
        // almost always from edge dips or stray content, not a column.
        let min_side = (indices.len() / 10).max(2);
        if left.len() < min_side || right.len() < min_side {
            return None;
        }

        // Table-row guard. A genuine column gutter is a
        // vertical CORRIDOR: the left column's glyphs END before the gutter
        // and the right column's glyphs BEGIN after it, so the two sides are
        // X-disjoint. A data-table row, by contrast, starts at the left
        // margin but its cells run the FULL width of the region; partitioning
        // such rows by left edge throws the wide rows into `left` while the
        // right-hand cells (their own spans) land in `right`. Taking the cut
        // anyway slices the table's rows into shattered left/right cell groups
        // — the canonical failure of a prose column stacked above a
        // full-width data table, and the population-table hazard the
        // post-mortem at lines 73–101 records.
        //
        // Table-row SIGNATURE: SEVERAL left-side rows each span the ENTIRE
        // right column — their glyph content reaches past the right column's
        // far edge (`right_x_max`). A data table has MANY full-width rows (the
        // header and every data row run the whole region width), so when rows
        // are bucketed into `left` by their left edge, multiple of them blanket
        // the whole right column. By contrast:
        //   * a genuine left prose / reference column ENDS before the gutter,
        //     so its lines stop well short of `right_x_max` (never counted);
        //   * a single wide mis-split OCR line (alice) yields at most one or
        //     two straddling spans — never the recurring full-width pattern;
        //   * the single-column google_doc population table short-circuits at
        //     `is_single_column_region` and never reaches here.
        // Requiring ≥ 3 such rows is what isolates the real table from those
        // cases, so the guard is SUBTRACTIVE: it only ever REJECTS a column
        // cut that would shred a table (the recursion then falls back to a row
        // cut and reads the table row-major), never adds or reorders anything.
        //
        // `core_right` (left edge + char count × ~0.5 em, capped at
        // `bbox.right`) is used instead of `bbox.right` alone so
        // trailing-whitespace / advance-width bbox inflation on a real left
        // column's last word is not mistaken for a glyph crossing the gutter.
        // `overlap_tol` (~ one body em) lets a single straddling glyph slip
        // past.
        let mut right_x_max = f32::MIN;
        let mut max_font = 0.0f32;
        for &i in &right {
            right_x_max = right_x_max.max(all_spans[i].bbox.right());
            max_font = max_font.max(all_spans[i].bbox.height.abs());
        }
        let overlap_tol = max_font.max(10.0);
        // A row that blankets the right column is only evidence of a TABLE if
        // the right column has something on that row. A table row does — its
        // right-hand cells are their own spans at the same y. A full-measure
        // BAND does not: a title, heading, abstract or caption spanning the
        // measure is alone on its row, and the spans bucketed into `right` sit
        // above or below it.
        //
        // Without this the guard mistakes ordinary two-column furniture for a
        // table. A journal page's title, authors, abstract, running head and
        // captions all blanket the right column, three of them are enough to
        // refuse the cut, and the body then reads as one leaf spanning the
        // page — every physical row emitted as one line, splicing the columns
        // into each other.
        //
        // A row's other cells need not land in `right` to exist. Where the
        // split falls to the RIGHT of a row's first cell boundary — a contents
        // page's section numbers, a schedule's label column — the row's own
        // stub is bucketed into `left` beside the full-measure run it labels,
        // and the run is the rest of the row. Reading only `right` for company
        // makes the guard blind to exactly the rows it exists to protect: a
        // contents page's `10.3.1` rail was cut away from its titles and the
        // titles re-emitted a column-run later with no numbers on them.
        //
        // So a blanketing run is furniture only when it is ALONE on its row:
        // nothing in `right` shares its band, AND nothing on that band is
        // printed to its left. A title, abstract or caption spanning the
        // measure satisfies both — it is the first and only thing on its row.
        // A labelled row satisfies neither.
        let band_of = |i: usize| {
            #[cfg(test)]
            BAND_LOOKUPS.with(|n| n.set(n.get() + 1));
            (all_spans[i].bbox.y / crate::utils::ROW_BAND_TOLERANCE_PT).round() as i32
        };
        // Each run's band once: per pair of runs this was most of a cut's work.
        // A run is never left of itself, so the leftmost run of its band answers
        // whether anything on that band is printed to its left.
        let right_bands: std::collections::HashSet<i32> =
            right.iter().map(|&j| band_of(j)).collect();
        let mut leftmost_of_band: std::collections::HashMap<i32, f32> =
            std::collections::HashMap::with_capacity(left.len());
        for &j in left.iter() {
            let x = all_spans[j].bbox.left();
            leftmost_of_band
                .entry(band_of(j))
                .and_modify(|m| *m = m.min(x))
                .or_insert(x);
        }
        let shares_a_row_with_right = |i: usize| -> bool { right_bands.contains(&band_of(i)) };
        let is_labelled_from_the_left = |i: usize| -> bool {
            let x = all_spans[i].bbox.left();
            leftmost_of_band.get(&band_of(i)).is_some_and(|&m| m < x)
        };
        let full_width_left_rows = left
            .iter()
            .filter(|&&i| {
                if !shares_a_row_with_right(i) && !is_labelled_from_the_left(i) {
                    return false;
                }
                let s = &all_spans[i];
                // Count EVERY character, not just the non-whitespace ones. An
                // inter-word space consumes an advance exactly as a glyph does,
                // so excluding spaces under-measures justified prose by about a
                // ninth of its width — enough that a full-measure body line
                // reaching the right margin scored short of it and was not
                // counted. Clamping to `bbox.right()` keeps the estimate from
                // over-reaching instead: the result is never wider than the ink
                // actually is, which is what the trailing-whitespace concern
                // above is really about.
                core_right(s, 0.45, true) >= right_x_max - overlap_tol
            })
            .count();
        // The count has to be read against the side it came from, not on its
        // own: three rows out of a hundred is a heading, a footnote and a
        // caption over two columns of prose, and vetoing there costs those
        // columns their cut and leaves them read across the page.
        //
        // The threshold is bounded on both sides by measurement, and the window
        // is narrow:
        //
        //   3 of 100 left rows (0.03) — a two-column page carrying a heading,
        //     a footnote and a caption. Must NOT veto.
        //   6 of 49 left rows (0.122) — a contents page whose shallower entries
        //     run from title through dot leader to page number, reaching across
        //     the channel the deeper entries' indentation opens. Must veto, or
        //     the page reads as a rail of bare section numbers followed by
        //     titles with no numbers on them.
        //
        // A tenth sits between them. Nothing observed falls in the gap.
        //
        // The count still has to clear 3 in absolute terms, so a short region
        // whose two or three lines happen to be wide cannot veto on a fraction
        // alone.
        const TABLE_ROW_SHARE: f32 = 0.10;
        let table_shaped = full_width_left_rows as f32 >= left.len() as f32 * TABLE_ROW_SHARE;
        if full_width_left_rows >= 3 && table_shaped {
            // Several left rows, and a real share of them, each blanket the
            // right column ⇒ this is a table-row slice, not a column gutter.
            // Don't take the column cut; the recursion falls back to a row
            // (horizontal) split and reads the table row-major.
            return None;
        }

        if rows_each_one_line_with_a_wide_space(all_spans, &left, &right) {
            return None;
        }

        Some((left, right))
    }

    /// Fallback column split: find the deepest trough between the two
    /// strongest density peaks. Used when the standard valley detection
    /// fails because narrow table-cell spans partially fill the gutter.
    ///
    /// Returns the split X coordinate (absolute, not relative to x_min) if
    /// a genuine trough exists — i.e., the minimum between the peaks is ≤
    /// 50% of the weaker peak density.
    fn find_split_between_peaks(&self, profile: &ProjectionProfile) -> Option<f32> {
        let density = &profile.density;
        let n = density.len();
        if n < 3 {
            return None;
        }

        // Smooth with a small box filter (window = min_valley_width) to
        // average out individual narrow peaks before finding mass centres.
        let smooth_window = (self.min_valley_width as usize).max(3);
        let half = smooth_window / 2;

        // Smooth into a reused thread-local buffer instead of a fresh `Vec` per
        // failed-valley node. Window-mean is unchanged. (Confirmed not a source
        // of the p.692 non-determinism: the buffer is cleared+refilled to exactly
        // `n` each call and never read out of range.)
        thread_local! {
            static SMOOTH_SCRATCH: std::cell::RefCell<Vec<f32>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        SMOOTH_SCRATCH.with(|cell| {
            let mut smoothed = cell.borrow_mut();
            smoothed.clear();
            smoothed.extend((0..n).map(|i| {
                let s = i.saturating_sub(half);
                let e = (i + half + 1).min(n);
                let sum: f32 = density[s..e].iter().sum();
                sum / (e - s) as f32
            }));

            // Find the strongest peak in each half. Use `safe_float_cmp` for
            // NaN-safe total ordering — matches the comparator used elsewhere
            // in the reading-order code so `density` sentinel values can't
            // reach a `partial_cmp` that maps them to `Equal`.
            let mid = n / 2;
            let left_peak =
                (0..mid).max_by(|&a, &b| crate::utils::safe_float_cmp(smoothed[a], smoothed[b]))?;
            let right_peak =
                (mid..n).max_by(|&a, &b| crate::utils::safe_float_cmp(smoothed[a], smoothed[b]))?;

            if smoothed[left_peak] == 0.0 || smoothed[right_peak] == 0.0 {
                return None;
            }

            // Find the minimum density in the interior between the two peaks.
            let search_start = left_peak.min(right_peak) + 1;
            let search_end = left_peak.max(right_peak);
            if search_start >= search_end {
                return None;
            }

            let trough_pos = (search_start..search_end)
                .min_by(|&a, &b| crate::utils::safe_float_cmp(smoothed[a], smoothed[b]))?;

            // Only use if trough is a genuine valley: ≤ 50% of the weaker peak.
            let weaker_peak = smoothed[left_peak].min(smoothed[right_peak]);
            if smoothed[trough_pos] > weaker_peak * 0.5 {
                return None;
            }

            // Trough must be at least min_valley_width from both edges.
            if trough_pos < self.min_valley_width as usize
                || trough_pos + self.min_valley_width as usize > n
            {
                return None;
            }

            Some(profile.x_min + trough_pos as f32)
        })
    }

    /// Find horizontal line (Y-axis) split using index-based partitioning.
    ///
    /// Returns `(above, below)` where `above` holds spans whose rectangle
    /// edge is at larger Y (higher on page in PDF coordinates) and must be
    /// processed first in reading order. PDF Spec ISO 32000-1:2008 §8.3.2.3
    /// defines the default user-space coordinate system with origin at the
    /// lower-left corner and Y increasing upward.
    fn find_vertical_split_indexed(
        &self,
        all_spans: &[TextSpan],
        indices: &[usize],
    ) -> Option<(Vec<usize>, Vec<usize>)> {
        let profile = self.vertical_projection_indexed(all_spans, indices)?;
        // The widest valley, unless its cut runs between two lines of one
        // paragraph (`cut_runs_between_lines_of_one_paragraph`); then the
        // next widest. A page set in one column with an underlined heading
        // (`Hebrew (iw)` over a rule of hyphens 15 pt under it) has its
        // widest valley there, and with the cut refused and no other tried,
        // its running head was read in the middle of the page.
        for (valley_start, valley_end, valley_width) in self.find_valleys(&profile) {
            if valley_width < self.min_valley_width {
                return None;
            }
            match self.cut_at_valley(all_spans, indices, &profile, valley_start, valley_end) {
                Cut::Taken(sides) => return Some(sides),
                Cut::Refused => continue,
                Cut::None => return None,
            }
        }
        None
    }

    /// A row cut kept off by a lopsided widest gap. The widest row gap can
    /// leave too few runs on one side (the sparse labels at the top of a
    /// chart, a footer line); a cut there is not taken (`cut_at_valley`),
    /// and no narrower gap is tried, so that the body is not cut at its
    /// paragraph gaps. A block of two charts with their captions side by
    /// side, over a paragraph across the measure, was then read row by
    /// row, the two captions line by line across each other.
    ///
    /// Another gap is taken instead when it parts a block that the column
    /// cut divides (the charts), that the widest gap runs through and that
    /// is set smaller throughout, from lines that each run across that
    /// block's gutter (the paragraph). Lines across the gutter are what
    /// refused the column cut for the whole region; a paragraph, or a table,
    /// has no block beyond it that divides while the lines beside it run
    /// across, and the lopsided side is never cut off on its own.
    fn row_cut_past_a_lopsided_gap(
        &self,
        all_spans: &[TextSpan],
        indices: &[usize],
    ) -> Option<(Vec<usize>, Vec<usize>)> {
        let profile = self.vertical_projection_indexed(all_spans, indices)?;
        let valleys = self.find_valleys(&profile);
        let &(ws, we, ww) = valleys.first()?;
        if ww < self.min_valley_width {
            return None;
        }
        let split_y = profile.y_min + (ws + we) as f32 / 2.0;
        let above = indices
            .iter()
            .filter(|&&i| all_spans[i].bbox.top() >= split_y)
            .count();
        let below = indices.len() - above;
        let min_side = (indices.len() / 10).max(1);
        if above == 0 || below == 0 || (above >= min_side && below >= min_side) {
            return None;
        }
        valleys[1..]
            .iter()
            .filter(|v| v.2 >= self.min_valley_width)
            // Valleys come widest first; each is a column cut tried, so
            // only the few widest.
            .take(4)
            .find_map(|&(vs, ve, _)| {
                let Cut::Taken((above, below)) =
                    self.cut_at_valley(all_spans, indices, &profile, vs, ve)
                else {
                    return None;
                };
                // The block that divides is the one the widest gap runs
                // through: the open middle of a figure, its sparse marks
                // the lopsided side.
                let (block, lines) = if ws >= ve {
                    (&above, &below)
                } else {
                    (&below, &above)
                };
                self.divides_over_lines_across(all_spans, block, lines)
                    .then_some((above, below))
            })
    }

    /// Whether the column cut divides `block` while the lines of `lines`
    /// run across its gutter: most of them by one run over it, or by two runs
    /// a word space apart on either side of it, and none (a paragraph's
    /// short last line, an equation, may stop short of it) set apart in the
    /// column beyond it.
    fn divides_over_lines_across(
        &self,
        all_spans: &[TextSpan],
        block: &[usize],
        lines: &[usize],
    ) -> bool {
        let Some((_, right)) = self
            .find_horizontal_split_with(all_spans, block, &std::cell::OnceCell::new(), None)
            .filter(|(l, r)| {
                !is_a_column_of_values(all_spans, l, r) && !is_a_column_of_labels(all_spans, l, r)
            })
            .filter(|(l, r)| !splits_an_indented_first_line(all_spans, l, r))
            .filter(|(l, r)| !is_notes_at_line_ends(all_spans, l, r))
        else {
            return false;
        };
        let gutter = right
            .iter()
            .map(|&i| all_spans[i].bbox.left())
            .fold(f32::MAX, f32::min);
        let mut runs: Vec<usize> = lines.to_vec();
        runs.sort_by(|&a, &b| {
            let (sa, sb) = (&all_spans[a].bbox, &all_spans[b].bbox);
            sb.y.total_cmp(&sa.y).then(sa.left().total_cmp(&sb.left()))
        });
        let mut rows: Vec<Vec<usize>> = Vec::new();
        for i in runs {
            let s = &all_spans[i];
            match rows.last_mut() {
                Some(row)
                    if (all_spans[row[0]].bbox.y - s.bbox.y).abs()
                        <= 0.5 * all_spans[row[0]].font_size.max(1.0) =>
                {
                    row.push(i)
                },
                _ => rows.push(vec![i]),
            }
        }
        for row in &mut rows {
            row.sort_by(|&a, &b| {
                all_spans[a]
                    .bbox
                    .left()
                    .total_cmp(&all_spans[b].bbox.left())
            });
        }
        // Each run of a row with the gap from the ink before it (the
        // furthest right edge of the runs to its left; a script may stand
        // inside its neighbour's box) and that ink's size.
        let gaps = |row: &Vec<usize>| -> Vec<(usize, f32, f32)> {
            let mut reach = f32::MIN;
            let mut size = 0.0f32;
            row.iter()
                .map(|&i| {
                    let s = &all_spans[i];
                    let gap = s.bbox.left() - reach;
                    let out = (i, gap, size.max(s.font_size));
                    if s.bbox.right() > reach {
                        reach = s.bbox.right();
                        size = s.font_size;
                    }
                    out
                })
                .collect()
        };
        // One run over the gutter, or a run beside it a word space after
        // ink that reaches up to it.
        let runs_across = |row: &Vec<usize>| {
            row.iter().any(|&i| {
                let s = &all_spans[i];
                s.bbox.left() < gutter - STRADDLE_TOL
                    && core_right(s, 0.45, false) > gutter + STRADDLE_TOL
            }) || gaps(row).iter().any(|&(i, gap, size)| {
                let left = all_spans[i].bbox.left();
                left >= gutter - STRADDLE_TOL
                    && left - gap > gutter - 2.0 * STRADDLE_TOL
                    && gap <= size
            })
        };
        // A line that begins at the gutter, joined to nothing left of it,
        // stands in a column of its own beside the block: then the lines
        // here are a column too, not lines across.
        let stands_beyond = |row: &Vec<usize>| {
            gaps(row)
                .into_iter()
                .find(|&(i, _, _)| all_spans[i].bbox.left() >= gutter - STRADDLE_TOL)
                .is_some_and(|(_, gap, size)| gap > size)
        };
        // Lines of letters: a row of figures alone (a page number) neither
        // runs across nor stands beyond.
        rows.retain(|row| {
            row.iter()
                .any(|&i| all_spans[i].text.chars().any(char::is_alphabetic))
        });
        // A figure's labels and captions are set smaller than the text
        // across beneath them; a table's rows, an equation, a contents
        // page's entries are set in the size of the lines around them.
        let block_size = block
            .iter()
            .map(|&i| all_spans[i].font_size)
            .fold(0.0f32, f32::max);
        let mut sizes: Vec<f32> = rows
            .iter()
            .flatten()
            .map(|&i| all_spans[i].font_size)
            .collect();
        sizes.sort_by(f32::total_cmp);
        let line_size = sizes.get(sizes.len() / 2).copied().unwrap_or(0.0);
        if line_size < 1.05 * block_size {
            return false;
        }
        let across = rows.iter().filter(|r| runs_across(r)).count();
        across >= 2 && 2 * across > rows.len() && !rows.iter().any(stands_beyond)
    }

    /// Take the row cut through one valley of the vertical projection.
    fn cut_at_valley(
        &self,
        all_spans: &[TextSpan],
        indices: &[usize],
        profile: &ProjectionProfile,
        valley_start: usize,
        valley_end: usize,
    ) -> Cut {
        let split_y = profile.y_min + (valley_start + valley_end) as f32 / 2.0;

        // `Rect::top()` returns `self.y`, the SMALLER Y coordinate of the
        // normalized rectangle — the method name follows a screen-coordinate
        // convention (Y grows downward) but PDF user space has Y growing
        // upward, so in PDF terms `bbox.top()` is actually the LOWER edge of
        // the glyph's bounding box. The predicate `bbox.top() >= split_y`
        // therefore classifies a span into `above` only when its *lowest*
        // point is already above the split line, i.e. the entire span sits
        // above the cut. Since `split_y` is the midpoint of a horizontal
        // projection valley (an empty band by construction), spans should
        // not straddle it in practice; any that do (e.g. a tall header
        // glyph whose ascenders dip into the valley) fall into `below`.
        let (mut above, mut below): (Vec<usize>, Vec<usize>) = indices
            .iter()
            .partition(|&&i| all_spans[i].bbox.top() >= split_y);

        // The valley is where the projection falls under a fraction of its
        // peak, not where it is empty, so on a page of display mathematics a
        // whole equation line can lie inside it, and its midpoint then fell
        // between a subscript and its base's baseline: `End Jac(𝐶𝑡,𝑠)` was
        // cut into `End Jac(𝐶 )` above and a `𝑡,𝑠` read with everything
        // below. A sub- or superscript is on its base's line wherever the
        // valley puts the cut (`is_script_of`), in either direction; the cut
        // itself stays where it was.
        //
        // When the cut runs between the line and its script, that is: the
        // base stands wholly on its side. A cut through the base's own line
        // leaves no side the line is on, and moving the script after its
        // base there moved it away from the rest of the line — a cut through
        // `E (K̂ₘₘᵥ)ᵀ` at the hat's foot drew the subscript off with the `K`
        // and left the hat and the parenthesis behind.
        let band = crate::utils::ROW_BAND_TOLERANCE_PT;
        let near_cut_above: Vec<usize> = above
            .iter()
            .copied()
            .filter(|&i| all_spans[i].bbox.top() < split_y + band)
            .collect();
        pull_continuations(all_spans, &mut above, &mut below, near_cut_above);
        let near_cut_below: Vec<usize> = below
            .iter()
            .copied()
            .filter(|&i| {
                let b = &all_spans[i].bbox;
                b.bottom() <= split_y && b.bottom() >= split_y - 2.0 * band
            })
            .collect();
        pull_continuations(all_spans, &mut below, &mut above, near_cut_below);

        if above.is_empty() || below.is_empty() {
            return Cut::None;
        }

        // Row (vertical) splits legitimately produce singleton top
        // partitions for lone headers/titles, so we accept down to 1
        // span per side. The column (horizontal) split is stricter since
        // single-span columns are almost always spurious.
        let min_side = (indices.len() / 10).max(1);
        if above.len() < min_side || below.len() < min_side {
            return Cut::None;
        }

        if cut_runs_between_lines_of_one_paragraph(all_spans, indices, &above, &below) {
            return Cut::Refused;
        }

        Cut::Taken((above, below))
    }

    /// Calculate horizontal projection profile from indexed spans.
    fn horizontal_projection_indexed(
        &self,
        all_spans: &[TextSpan],
        indices: &[usize],
    ) -> Option<ProjectionProfile> {
        if indices.is_empty() {
            return None;
        }

        let mut x_min = f32::MAX;
        let mut x_max = f32::MIN;
        let mut y_min = f32::MAX;
        let mut y_max = f32::MIN;

        for &i in indices {
            let span = &all_spans[i];
            x_min = x_min.min(span.bbox.left());
            x_max = x_max.max(span.bbox.right());
            y_min = y_min.min(span.bbox.top());
            y_max = y_max.max(span.bbox.bottom());
        }

        let width = (x_max - x_min).ceil() as usize;
        if width > MAX_PROJECTION_SIZE {
            crate::extractors::warnings::report_content_skipped(format!(
                "XY-cut: horizontal projection width {} exceeds MAX_PROJECTION_SIZE {}, skipping region (degenerate CTM?)",
                width,
                MAX_PROJECTION_SIZE
            ));
            return None;
        }
        if !take_projection_work(width * WORK_PER_BIN) {
            return None;
        }
        let mut density = vec![0.0; width];

        // Text extractors frequently over-estimate span bbox widths
        // (trailing whitespace, stretched advance widths). That makes a
        // full-width projection falsely fill the inter-column gutter on
        // multi-column pages. We project each span's TEXT CORE footprint
        // anchored to its LEFT edge (where glyphs actually start), with
        // length proportional to character count. The left edge is
        // reliable; the right edge is not.
        //
        // Additionally, spans whose core width exceeds 55% of the region
        // width are full-width elements (section headers, figure captions,
        // table titles) that span both columns. Including them fills the
        // inter-column gutter in the density array and prevents valley
        // detection. They are excluded from the projection; the column
        // split boundary will still assign them correctly by left edge.
        let region_width = (x_max - x_min).max(1.0);
        for &i in indices {
            let span = &all_spans[i];
            let height = span.bbox.bottom() - span.bbox.top();
            let char_count = span
                .text
                .chars()
                .filter(|c| !c.is_whitespace())
                .count()
                .max(1);
            let core_width = core_right(span, 0.45, false) - span.bbox.left();
            let span_width = span.bbox.right() - span.bbox.left();
            // Skip full-width elements (captions, headers, table rows) whose
            // bbox spans more than 55% of the region — they fill the gutter.
            if span_width > region_width * 0.55 {
                continue;
            }
            // Skip isolated single-character/digit spans (table cell values
            // like 'G', 'T', '1', 'A') that scatter across the full X range
            // and fill the column gutter in the density profile. Body text
            // spans always contain multiple characters.
            if char_count < 2 {
                continue;
            }
            let core_left = span.bbox.left();
            let core_right = (core_left + core_width).min(span.bbox.right());
            let x_start = (core_left - x_min).max(0.0).ceil() as usize;
            let x_end = (core_right - x_min).ceil() as usize;

            if !take_projection_work(x_end.min(width).saturating_sub(x_start)) {
                return None;
            }
            for j in x_start..x_end.min(width) {
                density[j] += height;
            }
        }

        Some(ProjectionProfile {
            density,
            x_min,
            y_min,
        })
    }

    /// Calculate vertical projection profile from indexed spans.
    fn vertical_projection_indexed(
        &self,
        all_spans: &[TextSpan],
        indices: &[usize],
    ) -> Option<ProjectionProfile> {
        if indices.is_empty() {
            return None;
        }

        let mut x_min = f32::MAX;
        let mut x_max = f32::MIN;
        let mut y_min = f32::MAX;
        let mut y_max = f32::MIN;

        for &i in indices {
            let span = &all_spans[i];
            x_min = x_min.min(span.bbox.left());
            x_max = x_max.max(span.bbox.right());
            y_min = y_min.min(span.bbox.top());
            y_max = y_max.max(span.bbox.bottom());
        }

        let height = (y_max - y_min).ceil() as usize;
        if height > MAX_PROJECTION_SIZE {
            crate::extractors::warnings::report_content_skipped(format!(
                "XY-cut: vertical projection height {} exceeds MAX_PROJECTION_SIZE {}, skipping region (degenerate CTM?)",
                height,
                MAX_PROJECTION_SIZE
            ));
            return None;
        }
        if !take_projection_work(height * WORK_PER_BIN) {
            return None;
        }
        let mut density = vec![0.0; height];

        for &i in indices {
            let span = &all_spans[i];
            let y_start = (span.bbox.top() - y_min).max(0.0).ceil() as usize;
            let y_end = (span.bbox.bottom() - y_min).ceil() as usize;
            let w = span.bbox.right() - span.bbox.left();

            if !take_projection_work(y_end.min(height).saturating_sub(y_start)) {
                return None;
            }
            for j in y_start..y_end.min(height) {
                density[j] += w;
            }
        }

        Some(ProjectionProfile {
            density,
            x_min,
            y_min,
        })
    }

    /// Find the widest valley (white space gap) in projection profile.
    ///
    /// Only considers INTERIOR valleys — gaps sandwiched between two
    /// non-empty regions. Leading/trailing empty bands (margin space
    /// outside the actual content extent) are ignored; they represent
    /// page margins, not column gutters, and picking them would produce
    /// meaningless splits.
    fn find_valley(&self, profile: &ProjectionProfile) -> Option<(usize, usize, f32)> {
        if profile.density.is_empty() {
            return None;
        }

        // Find peak density
        let peak = profile.density.iter().copied().fold(0.0, f32::max);

        if peak == 0.0 {
            return None;
        }

        // Find the content extent (first and last non-empty positions).
        // Valleys outside this extent are leading/trailing margins.
        let first_nonzero = profile.density.iter().position(|&d| d > 0.0)?;
        let last_nonzero = profile.density.iter().rposition(|&d| d > 0.0)?;

        // Find valleys (regions below threshold)
        let threshold = peak * self.valley_threshold;
        let mut valleys = Vec::new();
        let mut in_valley = false;
        let mut valley_start = 0;

        for (i, &density) in profile.density.iter().enumerate() {
            if density < threshold {
                if !in_valley {
                    valley_start = i;
                    in_valley = true;
                }
            } else if in_valley {
                valleys.push((valley_start, i));
                in_valley = false;
            }
        }

        if in_valley {
            valleys.push((valley_start, profile.density.len()));
        }

        // Merge adjacent interior valley segments separated by a narrow
        // bridge (≤ half the minimum valley width). A callout box or small
        // figure positioned in the column gutter creates a density bump
        // that splits what should be a single valley into two fragments.
        // Bridging re-joins them so the gap is still recognised as a
        // column boundary.
        let bridge_limit = (self.min_valley_width / 2.0).ceil() as usize;
        let interior: Vec<(usize, usize)> = valleys
            .into_iter()
            .filter(|&(start, end)| start > first_nonzero && end <= last_nonzero + 1)
            .collect();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(interior.len());
        for seg in interior {
            if let Some(last) = merged.last_mut() {
                if seg.0 <= last.1 + bridge_limit {
                    last.1 = last.1.max(seg.1);
                    continue;
                }
            }
            merged.push(seg);
        }
        merged
            .into_iter()
            .map(|(start, end)| (start, end, (end - start) as f32))
            .max_by(|a, b| crate::utils::safe_float_cmp(a.2, b.2))
    }

    /// Every interior valley of `profile`, as [`Self::find_valley`] finds
    /// them, widest first; ties keep their order along the profile, so the
    /// first is the one `find_valley` returns.
    fn find_valleys(&self, profile: &ProjectionProfile) -> Vec<(usize, usize, f32)> {
        let Some(widest) = self.find_valley(profile) else {
            return Vec::new();
        };
        let peak = profile.density.iter().copied().fold(0.0, f32::max);
        let threshold = peak * self.valley_threshold;
        let Some(first_nonzero) = profile.density.iter().position(|&d| d > 0.0) else {
            return vec![widest];
        };
        let Some(last_nonzero) = profile.density.iter().rposition(|&d| d > 0.0) else {
            return vec![widest];
        };
        let mut valleys = Vec::new();
        let mut start: Option<usize> = None;
        for (i, &d) in profile.density.iter().enumerate() {
            if d < threshold {
                start.get_or_insert(i);
            } else if let Some(s0) = start.take() {
                valleys.push((s0, i));
            }
        }
        if let Some(s0) = start {
            valleys.push((s0, profile.density.len()));
        }
        let bridge_limit = (self.min_valley_width / 2.0).ceil() as usize;
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for seg in valleys
            .into_iter()
            .filter(|&(a, b)| a > first_nonzero && b <= last_nonzero + 1)
        {
            if let Some(last) = merged.last_mut() {
                if seg.0 <= last.1 + bridge_limit {
                    last.1 = last.1.max(seg.1);
                    continue;
                }
            }
            merged.push(seg);
        }
        let mut out: Vec<(usize, usize, f32)> = merged
            .into_iter()
            .map(|(a, b)| (a, b, (b - a) as f32))
            .collect();
        // Widest first, the widest being exactly `find_valley`'s.
        out.retain(|v| *v != widest);
        out.sort_by(|a, b| crate::utils::safe_float_cmp(b.2, a.2));
        out.insert(0, widest);
        out
    }

    /// Test-only wrapper for horizontal projection on a contiguous slice.
    #[cfg(test)]
    fn horizontal_projection(&self, spans: &[TextSpan]) -> Option<ProjectionProfile> {
        let indices: Vec<usize> = (0..spans.len()).collect();
        self.horizontal_projection_indexed(spans, &indices)
    }

    /// Test-only wrapper for vertical projection on a contiguous slice.
    #[cfg(test)]
    fn vertical_projection(&self, spans: &[TextSpan]) -> Option<ProjectionProfile> {
        let indices: Vec<usize> = (0..spans.len()).collect();
        self.vertical_projection_indexed(spans, &indices)
    }

    /// Sort spans in reading order (top-to-bottom, left-to-right).
    #[cfg(test)]
    fn sort_spans<'a>(&self, spans: &'a [TextSpan]) -> Vec<&'a TextSpan> {
        let mut sorted: Vec<_> = spans.iter().collect();

        sorted.sort_by(|a, b| {
            // Sort by Y (top) first, descending (top of page first)
            let y_cmp = crate::utils::safe_float_cmp(b.bbox.top(), a.bbox.top());
            if y_cmp != std::cmp::Ordering::Equal {
                return y_cmp;
            }
            // Same Y level, sort by X (left) ascending
            crate::utils::safe_float_cmp(a.bbox.left(), b.bbox.left())
        });

        sorted
    }

    /// Sort indices in reading order (top-to-bottom, left-to-right).
    ///
    /// The row key is the baseline, banded, rather than `bbox.top()` compared
    /// for exact equality. Two things were wrong with the old key. Exact
    /// equality is not a row test at all — any sub-point difference put two
    /// glyphs of one line into different "rows", so the `x` tiebreak never
    /// ran and the order degenerated to a pure descending sort; on an OCR text
    /// layer, whose per-word baselines jitter by a couple of points, that
    /// emitted whole lines backwards. And `top()` is the wrong edge: it moves
    /// with the font size, so on a line mixing a 2 pt punctuation span with an
    /// 8 pt word the tops differ by more than the line spacing while the
    /// baselines agree to a fraction of a point. ISO 32000-1:2008 §9.4.4 puts
    /// the glyph displacement along the writing axis, which makes the baseline
    /// — not the ascender — what identifies a line.
    ///
    /// `row_aware_span_cmp` is the same comparator the single-column geometric
    /// path already uses, and its `i32` band key keeps the ordering a valid
    /// total order.
    fn sort_indices(&self, all_spans: &[TextSpan], indices: &[usize]) -> Vec<usize> {
        let row_baseline = crate::utils::snap_baselines_to_rows(all_spans, indices);
        let along = crate::utils::reading_x_in_rows(all_spans, indices, &row_baseline);
        // Sort positions within `indices`, because `row_baseline` is parallel
        // to `indices` rather than to `all_spans`.
        let mut order: Vec<usize> = (0..indices.len()).collect();
        // Each position's quadrant and band worked out once.
        let keys: Vec<crate::foundation::helpers::RowBandKey> = (0..indices.len())
            .map(|k| {
                crate::foundation::helpers::RowBandKey::of(
                    all_spans[indices[k]].rotation_degrees,
                    row_baseline[k],
                    along[k],
                )
            })
            .collect();
        order.sort_by(|&a, &b| {
            // Band and x from the row key; the last word goes to the baseline
            // the page draws. Two spans sharing a row key compare equal on any
            // tiebreak taken from that key, which would leave their order to
            // the sequence they arrived in.
            keys[a].cmp(&keys[b]).then_with(|| {
                crate::utils::safe_float_cmp(
                    all_spans[indices[b]].bbox.y,
                    all_spans[indices[a]].bbox.y,
                )
            })
        });
        order.into_iter().map(|k| indices[k]).collect()
    }
}

/// Whether `spans` hold two heading-like runs (`is_heading_like`) that the
/// heading search could join into one wrapped heading: of one size and
/// weight, the second within a line and a half of the first, and aligned
/// with it on the left or on the centre.
///
/// [`XYCutStrategy::find_heading_runs`] joins a run on another line to the
/// one before it only under those tests, and a run of one line is no
/// wrapped heading. Each test is taken here at its widest (the larger of
/// the two runs' heights and sizes), so where no pair passes, no run of two
/// lines can form, and the page's rows, which only order the runs, are not
/// needed to say so. A page with very many heading-like runs close together
/// is not searched pair by pair: past a budget the answer is yes, and the
/// search reads the rows.
fn may_hold_a_wrapped_heading(
    spans: &[TextSpan],
    is_heading_like: &impl Fn(&TextSpan) -> bool,
) -> bool {
    /// The heading search's tolerances for the left edge and the size.
    const INDENT_TOLERANCE: f32 = 6.0;
    const FONT_EPS: f32 = 0.5;
    let mut heads: Vec<&TextSpan> = spans.iter().filter(|s| is_heading_like(s)).collect();
    if heads.len() < 2 {
        return false;
    }
    let line = |s: &TextSpan| s.bbox.height.max(s.font_size).max(1.0);
    let reach = 1.5 * heads.iter().map(|s| line(s)).fold(0.0f32, f32::max);
    heads.sort_by(|a, b| a.bbox.top().total_cmp(&b.bbox.top()));
    let mut budget = 16 * heads.len() + 64;
    let centre = |r: &Rect| r.left() + r.width / 2.0;
    for (k, a) in heads.iter().enumerate() {
        for b in &heads[k + 1..] {
            // Sorted by top: every run after this one is further down. A
            // gap that is not a number passes no test below either.
            let gap = b.bbox.top() - a.bbox.top();
            if gap.is_nan() || gap > reach {
                break;
            }
            if budget == 0 {
                return true;
            }
            budget -= 1;
            let size_ok = (a.font_size - b.font_size).abs() <= FONT_EPS;
            let bold_ok = a.font_weight.is_bold() == b.font_weight.is_bold();
            let leading_ok = (a.bbox.top() - b.bbox.top()).abs() <= 1.5 * line(a).max(line(b));
            let left_ok = (a.bbox.left() - b.bbox.left()).abs() <= INDENT_TOLERANCE;
            let centred = (centre(&a.bbox) - centre(&b.bbox)).abs()
                <= INDENT_TOLERANCE.max(0.5 * a.font_size.max(b.font_size));
            if size_ok && bold_ok && leading_ok && (left_ok || centred) {
                return true;
            }
        }
    }
    false
}

/// Whether everything of `indices` to the right of `x` is a rail of short
/// entries set flush right, each on a line of the text before it — a contents
/// page's page numbers (`crate::utils::row_paired_rail`). The channel before
/// such a rail is the space between an entry and its page number, not the
/// gutter between columns, and cutting there reads every entry before every
/// number.
///
/// `rail` holds the node's rail once looked for, so the cuts tried under one
/// node look for it once. A run right of `x` with a letter or digit that no
/// rail can hold as an entry is neither a rail entry nor a leader, so no
/// rail stands there alone: that is answered without looking.
fn rail_stands_beyond(
    all_spans: &[TextSpan],
    indices: &[usize],
    x: f32,
    rail: &std::cell::OnceCell<Option<std::collections::HashSet<usize>>>,
) -> bool {
    // A test's reference: a search at every cut, with no precheck.
    let fresh = std::cell::OnceCell::new();
    let rail = if rail_search_every_cut() {
        &fresh
    } else {
        rail
    };
    if !rail_search_every_cut()
        && indices.iter().any(|&i| {
            let s = &all_spans[i];
            s.bbox.left() >= x
                && s.text.chars().any(char::is_alphanumeric)
                && !crate::pipeline::rows::could_be_rail_entry(s)
        })
    {
        return false;
    }
    let found = rail.get_or_init(|| {
        crate::work::add(crate::work::Work::RailSearches, 1);
        crate::utils::row_paired_rail(all_spans, indices)
    });
    let Some(rail) = found else {
        return false;
    };
    // A leader of dots between an entry and its number belongs to the rail's
    // side of the page: a run with no letter or digit in it, on a rail entry's
    // line and ending where the entry begins.
    let is_leader = |i: usize| -> bool {
        let s = &all_spans[i];
        !s.text.chars().any(char::is_alphanumeric)
            && rail.iter().any(|&r| {
                let n = &all_spans[r];
                (n.bbox.y - s.bbox.y).abs() <= 0.3 * n.font_size
                    && s.bbox.right() <= n.bbox.left() + 0.5 * n.font_size
            })
    };
    indices
        .iter()
        .filter(|&&i| all_spans[i].bbox.left() >= x)
        .all(|&i| rail.contains(&i) || is_leader(i))
}

#[cfg(test)]
thread_local! {
    /// Set by a test to look for a rail at every cut, without the precheck,
    /// as the cuts did before they shared one, to compare the order.
    static RAIL_SEARCH_EVERY_CUT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
/// Whether a test has asked for a rail search at every cut; never outside tests.
#[cfg(test)]
fn rail_search_every_cut() -> bool {
    RAIL_SEARCH_EVERY_CUT.with(std::cell::Cell::get)
}
#[cfg(not(test))]
fn rail_search_every_cut() -> bool {
    false
}

/// The outcome of a row cut through one valley.
enum Cut {
    /// The cut is taken: the spans above it and below it.
    Taken((Vec<usize>, Vec<usize>)),
    /// The cut runs between two lines of one paragraph; another valley may
    /// serve.
    Refused,
    /// No cut here, and none to be had.
    None,
}

/// Internal projection profile representation.
struct ProjectionProfile {
    /// Density values (height or width accumulated per bin)
    density: Vec<f32>,

    /// Origin coordinates
    x_min: f32,
    y_min: f32,
}

/// Whether a row cut falls between two lines of one paragraph: the last line
/// above it and the first below it begin at one left edge, are set in one
/// size, and stand no further apart than the region's lines usually do.
///
/// The valley a row cut is taken in is where the projection falls under a
/// fraction of its peak, and on a page of small print whose lines' boxes
/// overlap a short last line or two brings the density under that fraction:
/// a regulations volume's notice page, eight-point type on 10.4-point
/// leading, was cut into blocks of two to four lines, each block a
/// reading-order group, and the markdown converter broke a paragraph at every
/// group, mid-sentence. Lines of one
/// paragraph follow one another at the paragraph's leading; a block boundary
/// is set off by more space, a change of size, or a change of margin. Only
/// in a region that is the paragraph's column: in one that holds other
/// columns the cut is a band boundary, whatever the lines either side of it.
fn cut_runs_between_lines_of_one_paragraph(
    all_spans: &[TextSpan],
    indices: &[usize],
    above: &[usize],
    below: &[usize],
) -> bool {
    // Not on an OCR layer (invisible text, `Tr` 3 or 7): its line positions
    // are estimates, and lines a recogniser set at one margin and pitch are
    // no evidence of one paragraph.
    if indices
        .iter()
        .any(|&i| matches!(all_spans[i].render_mode, 3 | 7))
    {
        return false;
    }
    if runs_past_any_measure(all_spans, indices) {
        return false;
    }
    // The row a span is printed on, by baseline, and its line's left edge.
    let rows = crate::utils::snap_baselines_to_rows(all_spans, indices);
    let row_of: std::collections::HashMap<usize, f32> =
        indices.iter().copied().zip(rows.iter().copied()).collect();
    // The line beside the cut on one side: its row, left edge, and size.
    let line = |side: &[usize], lowest: bool| -> Option<(f32, f32, f32, Vec<usize>)> {
        let row = side
            .iter()
            .map(|i| row_of[i])
            .filter(|r| r.is_finite())
            .reduce(|a, b| if (b < a) == lowest { b } else { a })?;
        let mut members: Vec<usize> = side
            .iter()
            .copied()
            .filter(|i| row_of[i] == row && !crate::utils::is_blank(&all_spans[*i].text))
            .collect();
        members.sort_by(|&a, &b| {
            crate::utils::safe_float_cmp(all_spans[a].bbox.x, all_spans[b].bbox.x)
        });
        let left = members
            .iter()
            .map(|&i| all_spans[i].bbox.x)
            .reduce(f32::min)?;
        let size = members
            .iter()
            .map(|&i| all_spans[i].font_size)
            .reduce(f32::max)?;
        // One line, not the lines of two columns at one height: no gap of
        // more than two ems between its runs.
        let one_line = members.windows(2).all(|w| {
            let (a, b) = (&all_spans[w[0]].bbox, &all_spans[w[1]].bbox);
            b.x - (a.x + a.width) <= 2.0 * size
        });
        one_line.then_some((row, left, size, members))
    };
    let (
        Some((row_above, left_above, size_above, _)),
        Some((row_below, left_below, size_below, _)),
    ) = (line(above, true), line(below, false))
    else {
        return false;
    };
    // The region's usual line pitch: the median gap between successive rows.
    let mut distinct: Vec<f32> = rows.iter().copied().filter(|r| r.is_finite()).collect();
    distinct.sort_by(|a, b| crate::utils::safe_float_cmp(*b, *a));
    distinct.dedup_by(|a, b| (*a - *b).abs() < 0.5);
    let mut gaps: Vec<f32> = distinct.windows(2).map(|w| w[0] - w[1]).collect();
    if gaps.len() < 3 {
        return false;
    }
    gaps.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    let usual = gaps[gaps.len() / 2];
    // And the region is that paragraph's column: no text in it reaches past
    // the column's measure. A row cut through one column of a region that
    // holds others is what peels the band that column has to itself off the
    // columns below it: a scanned newspaper's first column runs from the
    // top while the others begin under a photograph, and refused there, the
    // region was read row by row across its three columns.
    // The measure is the paragraph's: from its margin to the furthest any
    // line of it reaches, the lines at that margin within three lines of
    // the cut.
    let near = 3.0 * usual;
    let measure = indices
        .iter()
        .map(|&i| &all_spans[i].bbox)
        .filter(|b| {
            (b.x - left_above).abs() <= 2.0 && b.y <= row_above + near && b.y >= row_below - near
        })
        .fold((left_above, f32::NEG_INFINITY), |(l, r), b| (l, r.max(b.x + b.width)));
    let slack = 2.0 * size_above.max(size_below);
    let outside = indices.iter().any(|&i| {
        let b = &all_spans[i].bbox;
        !crate::utils::is_blank(&all_spans[i].text)
            && (b.x < measure.0 - slack || b.x + b.width > measure.1 + slack)
    });
    if outside {
        return false;
    }
    let pitch = row_above - row_below;
    if pitch.is_nan()
        || pitch <= 0.0
        || (size_above - size_below).abs() > 0.5
        || (left_above - left_below).abs() > 2.0
    {
        return false;
    }
    pitch <= usual * 1.25
}

/// Whether some run reaches past the measure of any paragraph the region could
/// hold, which [`cut_runs_between_lines_of_one_paragraph`] refuses, seen without
/// the region's rows.
///
/// That measure starts at the left edge of a line beside the cut. Its slack is
/// at most two of the largest type, so a margin it does not refuse is within
/// that of the region's leftmost text; and it reaches only as far as the runs
/// that start at that margin, so no further than the runs that start within
/// that distance. `false` when a position cannot be compared.
fn runs_past_any_measure(all_spans: &[TextSpan], indices: &[usize]) -> bool {
    let (mut left, mut largest) = (f32::INFINITY, f32::NEG_INFINITY);
    let mut right_most = f32::NEG_INFINITY;
    for &i in indices {
        let s = &all_spans[i];
        let right = s.bbox.x + s.bbox.width;
        if !(s.bbox.x.is_finite() && right.is_finite() && s.font_size.is_finite()) {
            return false;
        }
        if !crate::utils::is_blank(&s.text) {
            left = left.min(s.bbox.x);
            largest = largest.max(s.font_size);
            right_most = right_most.max(right);
        }
    }
    let slack = 2.0 * largest;
    let margin_at_most = left + slack + 2.0;
    let measure_at_most = indices
        .iter()
        .map(|&i| &all_spans[i].bbox)
        .filter(|b| b.x <= margin_at_most)
        .map(|b| b.x + b.width)
        .fold(f32::NEG_INFINITY, f32::max);
    right_most > measure_at_most + slack
}

/// The widest a value in a column of values stands, in ems of its own type:
/// an amount with its currency code, a price, a date, a page number. A line
/// of a column of prose runs twice as wide or more.
const VALUE_MAX_EM: f32 = 8.0;

/// Whether a column cut between `left` and `right` runs through lines that
/// each hold one wide space — a term and its description set `term — text`
/// on every row — rather than between two columns. Every run on the right
/// has a run on the left on its baseline, ended the same gap before it on
/// every row (within a sixth of an em), while the right side's left edges
/// stand apart by more than that: the right runs start where their own
/// line's text leaves off, not on a column's edge. A column of its own
/// starts on one edge (a column of prose, a table's left-aligned cells), and
/// a table's gaps vary with its cells' lengths. Three rows at least. Layout
/// heuristic (ISO 32000-1:2008 §9.4.4: a line's runs advance along it).
fn rows_each_one_line_with_a_wide_space(
    all_spans: &[TextSpan],
    left: &[usize],
    right: &[usize],
) -> bool {
    const MIN_ROWS: usize = 3;
    if right.len() < MIN_ROWS {
        return false;
    }
    let mut gaps = Vec::with_capacity(right.len());
    let mut starts = Vec::with_capacity(right.len());
    let mut em = f32::INFINITY;
    // From left to right, so that the runs that end before each begins are those already met.
    let mut right: Vec<&TextSpan> = right.iter().map(|&r| &all_spans[r]).collect();
    right.sort_by(|a, b| a.bbox.left().total_cmp(&b.bbox.left()));
    let heights: Vec<f32> = left.iter().map(|&l| all_spans[l].bbox.y).collect();
    let mut ends = crate::layout::heights::NumbersByHeight::new(&heights);
    let end_of = |l: usize| all_spans[left[l]].bbox.right();
    let mut by_end: Vec<usize> = (0..left.len()).filter(|&l| !end_of(l).is_nan()).collect();
    by_end.sort_by(|&a, &b| end_of(a).total_cmp(&end_of(b)));
    let mut by_end = by_end.into_iter().peekable();
    for rs in right {
        let band = 0.5 * rs.font_size.max(1.0);
        while let Some(l) = by_end.next_if(|&l| end_of(l) <= rs.bbox.left()) {
            ends.set(l, end_of(l));
        }
        // The left run on its baseline that ends nearest before it.
        let gap = rs.bbox.left() - ends.highest_near(rs.bbox.y, band);
        if !gap.is_finite() {
            return false;
        }
        gaps.push(gap);
        starts.push(rs.bbox.left());
        em = em.min(rs.font_size.max(1.0));
    }
    let spread = |v: &[f32]| {
        v.iter().copied().fold(f32::NEG_INFINITY, f32::max)
            - v.iter().copied().fold(f32::INFINITY, f32::min)
    };
    let steady = em / 6.0;
    spread(&gaps) <= steady && spread(&starts) > steady
}

/// Whether the right side of a column cut is a column of values set against
/// the left side's rows: each of its rows is a value, a few ems wide at most
/// ([`VALUE_MAX_EM`]), the rows end at one right edge, and each stands on the
/// baseline of a left-hand run. A form's amounts right-aligned after their
/// labels, a receipt's prices, a contents page's page numbers. Read as a
/// column of their own, the values came after every label. A column of prose
/// runs its lines across a measure, and is cut as before; so is a page
/// written right to left, whose columns end at their right edges because its
/// lines begin there.
///
/// A row's value is its last stretch of runs a word space or less apart: a
/// value set a word per run is one stretch, and a left-hand line's tail drawn
/// past the cut stands a gutter away and is not part of it. A form field's
/// value counts as a value whatever its field's width.
fn is_a_column_of_values(all_spans: &[TextSpan], left: &[usize], right: &[usize]) -> bool {
    let inked = |i: &&usize| !crate::utils::is_blank(&all_spans[**i].text);
    if crate::text::rtl_detector::is_rtl_dominant(
        left.iter()
            .chain(right)
            .map(|&i| all_spans[i].text.as_str()),
    ) {
        return false;
    }
    let band = |y: f32| (y / crate::utils::ROW_BAND_TOLERANCE_PT).round() as i32;
    let mut by_band: std::collections::BTreeMap<i32, Vec<usize>> =
        std::collections::BTreeMap::new();
    for &i in right.iter().filter(inked) {
        let b = &all_spans[i].bbox;
        if !(b.x.is_finite() && b.width.is_finite() && b.y.is_finite()) {
            return false;
        }
        by_band.entry(band(b.y)).or_default().push(i);
    }
    if by_band.len() < 2 {
        return false;
    }
    // Each right-hand row's value: (baseline, where it begins, where it ends,
    // its size).
    let mut rows: Vec<(f32, f32, f32, f32)> = Vec::with_capacity(by_band.len());
    for mut runs in by_band.into_values() {
        runs.sort_by(|&a, &b| all_spans[a].bbox.x.total_cmp(&all_spans[b].bbox.x));
        let size = runs
            .iter()
            .map(|&i| all_spans[i].font_size)
            .filter(|f| f.is_finite() && *f > 0.0)
            .fold(1.0f32, f32::max);
        let last = &all_spans[runs[runs.len() - 1]].bbox;
        let (mut start, end) = (last.x, last.x + last.width);
        // What the stretch holds besides a field's value, across.
        let mut beside_value = 0.0f32;
        for &i in runs.iter().rev().skip(1) {
            let b = &all_spans[i].bbox;
            if b.x + b.width + 0.75 * size < start {
                break;
            }
            start = start.min(b.x);
            beside_value += b.width.max(0.0);
        }
        // A form field's value is a value whatever the width of its field:
        // its box is the field's `/Rect` across, not its text's. What stands
        // close before it in the stretch is a `$` or a unit, two ems at most;
        // a label set close before it makes the stretch a line.
        let field_value = crate::document::is_widget_span(&all_spans[runs[runs.len() - 1]])
            && beside_value <= 2.0 * size;
        if end - start > VALUE_MAX_EM * size && !field_value {
            return false;
        }
        rows.push((last.y, start, end, size));
    }
    let size = rows.iter().map(|r| r.3).fold(1.0f32, f32::max);
    let spread = |values: &mut dyn Iterator<Item = f32>| {
        let (lo, hi) =
            values.fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
        hi - lo
    };
    if spread(&mut rows.iter().map(|r| r.2)) > 0.5 * size {
        return false;
    }
    // Each row's label: where the left-hand text on the value's baseline ends.
    let labels: Vec<Rect> = left
        .iter()
        .filter(inked)
        .map(|&l| all_spans[l].bbox)
        .collect();
    let heights: Vec<f32> = labels.iter().map(|b| b.y).collect();
    let mut ends = crate::layout::heights::NumbersByHeight::new(&heights);
    for (label, b) in labels.iter().enumerate() {
        ends.set(label, b.x + b.width);
    }
    let mut label_ends = Vec::with_capacity(rows.len());
    for &(y, _, _, row_size) in &rows {
        let end = ends.highest_near(y, 0.2 * row_size);
        if !end.is_finite() {
            return false;
        }
        label_ends.push(end);
    }
    // Two blocks set to one width, side by side, begin and end at their
    // edges on both sides: they are columns. Values set against labels begin
    // where their widths put them, or follow labels that end where theirs do.
    spread(&mut rows.iter().map(|r| r.1)) > 0.5 * size
        || spread(&mut label_ends.into_iter()) > 0.5 * size
}

/// The stacks of cells a header band stands in, in reading order.
///
/// Two runs on neighbouring lines — baselines apart by no more than
/// `LINE_REACH` of the band's size, not on one line — whose extents
/// overlap across are one stack. `Some` where three or more stacks hold two
/// runs or more, each with one run to a line, and no two such stacks
/// overlap across: the band is cells stacked in columns. What stands wholly
/// above every stack is read first, top down; then the stacks and the rest,
/// left to right (left-to-right writing). `None` otherwise, and for a right-to-left band.
/// Layout heuristic: the specification does not order a page's blocks.
fn stacks_of_cells(all_spans: &[TextSpan], band: &[usize]) -> Option<Vec<Vec<usize>>> {
    const LINE_REACH: f32 = 1.6;
    const MIN_STACKS: usize = 3;
    let mut runs: Vec<usize> = band
        .iter()
        .copied()
        .filter(|&i| !crate::utils::is_blank(&all_spans[i].text))
        .collect();
    if runs.len() < 2 * MIN_STACKS
        || runs.len() > MAX_HEADER_BAND_RUNS
        || crate::text::rtl_detector::is_rtl_dominant(
            runs.iter().map(|&i| all_spans[i].text.as_str()),
        )
    {
        return None;
    }
    let mut sizes: Vec<f32> = runs.iter().map(|&i| all_spans[i].font_size).collect();
    sizes.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    let size = sizes[sizes.len() / 2].max(1.0);
    let one_line = 0.5 * size;
    // Top down: a run is paired only with the runs on the lines within
    // reach below it.
    runs.sort_by(|&a, &b| crate::utils::safe_float_cmp(all_spans[b].bbox.y, all_spans[a].bbox.y));
    let mut parent: Vec<usize> = (0..runs.len()).collect();
    fn root(parent: &mut [usize], mut k: usize) -> usize {
        while parent[k] != k {
            parent[k] = parent[parent[k]];
            k = parent[k];
        }
        k
    }
    for p in 0..runs.len() {
        let a = &all_spans[runs[p]].bbox;
        for q in p + 1..runs.len() {
            let b = &all_spans[runs[q]].bbox;
            let dy = a.y - b.y;
            if dy > LINE_REACH * size {
                break;
            }
            #[cfg(test)]
            STACK_PAIRS.with(|c| c.set(c.get() + 1));
            let overlap = a.right().min(b.right()) - a.left().max(b.left());
            if dy > one_line && overlap > 0.0 {
                let (rp, rq) = (root(&mut parent, p), root(&mut parent, q));
                parent[rp.max(rq)] = rp.min(rq);
            }
        }
    }
    // Each group's runs, top down, and its extent across and its top.
    let mut groups: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for k in 0..runs.len() {
        let r = root(&mut parent, k);
        groups.entry(r).or_default().push(runs[k]);
    }
    let groups: Vec<(f32, f32, f32, Vec<usize>)> = groups
        .into_values()
        .map(|g| {
            let (lo, hi, top) =
                g.iter()
                    .fold((f32::MAX, f32::MIN, f32::MIN), |(lo, hi, top), &i| {
                        let b = &all_spans[i].bbox;
                        (lo.min(b.left()), hi.max(b.right()), top.max(b.y))
                    });
            (lo, hi, top, g)
        })
        .collect();
    let mut stacks: Vec<&(f32, f32, f32, Vec<usize>)> =
        groups.iter().filter(|g| g.3.len() >= 2).collect();
    if stacks.len() < MIN_STACKS {
        return None;
    }
    // One run to a line: a stack is a cell's lines, not a line of cells. Its
    // runs are top down, so two on one line are neighbours.
    if stacks.iter().any(|g| {
        g.3.windows(2)
            .any(|w| all_spans[w[0]].bbox.y - all_spans[w[1]].bbox.y <= one_line)
    }) {
        return None;
    }
    // No two stacks overlap across: by left edge, each begins past the
    // reach of every one before it.
    stacks.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
    let mut reach = f32::MIN;
    for g in &stacks {
        if g.0 < reach {
            return None;
        }
        reach = reach.max(g.1);
    }
    // What stands wholly above every stack — a title over the header — is
    // read first, top down; then the stacks and the rest left to right, as a
    // table's columns are, whichever line each heading begins on: a header
    // set to its foot puts its one-line headings on its last line.
    let stacks_top = stacks.iter().map(|g| g.2).fold(f32::MIN, f32::max);
    let bottom = |g: &[usize]| {
        g.iter()
            .map(|&i| all_spans[i].bbox.y)
            .fold(f32::MAX, f32::min)
    };
    let (mut above, mut across): (Vec<_>, Vec<_>) = groups
        .into_iter()
        .partition(|g| bottom(&g.3) > stacks_top + one_line);
    above.sort_by(|a, b| {
        crate::utils::safe_float_cmp(b.2, a.2).then(crate::utils::safe_float_cmp(a.0, b.0))
    });
    across.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
    Some(above.into_iter().chain(across).map(|g| g.3).collect())
}

/// The most runs a header band read as stacks of cells holds: a table's
/// header is a few dozen; a band past this is partitioned as usual, and the
/// pairing stays bounded whatever a page sets.
const MAX_HEADER_BAND_RUNS: usize = 512;

#[cfg(test)]
thread_local! {
    /// How many pairs of runs `stacks_of_cells` has compared, for the test
    /// that bounds its work by counting it.
    static STACK_PAIRS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Whether the left side of a cut is a column of labels set flush right
/// against it, each with its value across the cut on its own baseline.
///
/// A label/value sheet sets its labels to end at one edge, a colon or a gap
/// before the values: their starts are where their widths put them, their
/// ends one edge. Cut there, the labels were read as a block of their own,
/// then the values. A column of prose begins its lines at one edge (and,
/// justified, ends them at another), and runs a measure wide; a flush-right
/// column of prose does too. So the labels' lines are short — under a line
/// of text ([`crate::pipeline::converters::LINE_OF_TEXT_MIN_EM`]) on the
/// median — begin over more than an em, end within half an em, and nearly
/// every one has a run across the cut on its baseline: the rows are read
/// across with a run set no smaller than the label — and, where the label is
/// set smaller, a short cell, not a line of prose beside a margin note.
/// Values that end at one edge and begin over more than an em, beside rows
/// no wider than they are, are a table's next column of figures. A
/// value may wrap onto lines with no label; those lines are on the right and
/// ask nothing. Runs reaching across the cut are left out. A page of
/// right-to-left writing is not asked: its labels stand on the right of
/// their values, and this cut's sides would read them the wrong way round.
/// Layout heuristic: the specification does not order a page's blocks.
fn is_a_column_of_labels(all_spans: &[TextSpan], left: &[usize], right: &[usize]) -> bool {
    const MIN_ROWS: usize = 3;
    let inked = |i: &&usize| !crate::utils::is_blank(&all_spans[**i].text);
    if crate::text::rtl_detector::is_rtl_dominant(
        left.iter()
            .chain(right)
            .map(|&i| all_spans[i].text.as_str()),
    ) {
        return false;
    }
    let cut = right
        .iter()
        .filter(inked)
        .map(|&i| all_spans[i].bbox.x)
        .fold(f32::INFINITY, f32::min);
    if !cut.is_finite() {
        return false;
    }
    let band = |y: f32| (y / crate::utils::ROW_BAND_TOLERANCE_PT).round() as i32;
    // Each left-hand row: (baseline, start, end, size).
    let mut rows: std::collections::BTreeMap<i32, (f32, f32, f32, f32)> =
        std::collections::BTreeMap::new();
    for &i in left.iter().filter(inked) {
        let b = &all_spans[i].bbox;
        if !(b.x.is_finite() && b.width.is_finite() && b.y.is_finite()) {
            return false;
        }
        if b.x + b.width > cut + 0.5 {
            continue;
        }
        let size = all_spans[i].font_size.max(1.0);
        let row = rows
            .entry(band(b.y))
            .or_insert((b.y, b.x, b.x + b.width, size));
        row.1 = row.1.min(b.x);
        row.2 = row.2.max(b.x + b.width);
        row.3 = row.3.max(size);
    }
    if rows.len() < MIN_ROWS {
        return false;
    }
    let size = rows.values().map(|r| r.3).fold(1.0f32, f32::max);
    let spread = |values: &mut dyn Iterator<Item = f32>| {
        let (lo, hi) =
            values.fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
        hi - lo
    };
    if spread(&mut rows.values().map(|r| r.2)) > 0.5 * size
        || spread(&mut rows.values().map(|r| r.1)) <= size
    {
        return false;
    }
    let mut widths: Vec<f32> = rows.values().map(|r| (r.2 - r.1) / r.3).collect();
    widths.sort_by(|a, b| a.total_cmp(b));
    if widths[widths.len() / 2] >= crate::pipeline::converters::LINE_OF_TEXT_MIN_EM {
        return false;
    }
    // The right side's runs by baseline, each with its size: a row is paired
    // with a run on its baseline, found by search, set no smaller than the
    // label — a form sets its labels smaller than its values, while a note
    // set smaller in the margin on the body's grid is no value of it.
    // A label set smaller than its value is a form's: its values are short
    // cells. A smaller note in the margin beside a book's text has a line of
    // prose on its baseline, and is no label of it.
    // Each run: (baseline, size, the extent of its line across in ems, its
    // left and right edges), the line's extent measured over the runs on its
    // baseline — a line set a word to a run is as wide as its words together.
    let mut values: Vec<(f32, f32, f32, f32, f32)> = Vec::new();
    {
        let mut runs: Vec<(f32, f32, f32, f32)> = right
            .iter()
            .filter(inked)
            .map(|&r| {
                let b = &all_spans[r].bbox;
                (b.y, all_spans[r].font_size.max(1.0), b.x, b.x + b.width)
            })
            .filter(|v| v.0.is_finite() && v.1.is_finite() && v.2.is_finite() && v.3.is_finite())
            .collect();
        runs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut start = 0;
        while start < runs.len() {
            let mut end = start + 1;
            while end < runs.len() && runs[end].0 - runs[end - 1].0 <= 0.2 * runs[start].1 {
                end += 1;
            }
            let line = &runs[start..end];
            let extent = line.iter().map(|v| v.3).fold(f32::MIN, f32::max)
                - line.iter().map(|v| v.2).fold(f32::MAX, f32::min);
            values.extend(line.iter().map(|v| (v.0, v.1, extent / v.1, v.2, v.3)));
            start = end;
        }
    }
    // Each row's value: the first run across the cut on its baseline, set
    // in the value's type.
    let value_of = |&(y, _, _, row_size): &(f32, f32, f32, f32)| {
        let reach = 0.2 * row_size;
        let first = values.partition_point(|v| v.0 < y - reach);
        values[first..]
            .iter()
            .take_while(|v| v.0 <= y + reach)
            .filter(|v| {
                v.1 >= 0.8 * row_size
                    && (v.1 <= 1.25 * row_size
                        || v.2 < crate::pipeline::converters::LINE_OF_TEXT_MIN_EM)
            })
            .min_by(|a, b| a.3.total_cmp(&b.3))
            .copied()
    };
    let paired: Vec<(f32, f32, f32, f32, f32)> = rows.values().filter_map(value_of).collect();
    // Values ending at one edge and beginning anywhere are set flush right,
    // as the rows are; where the rows are no wider than those values they
    // are figures too: a table's next column of figures, not the values of
    // a column of labels. A form's values begin where the eye lands after
    // the label, or — a column of amounts set flush right — stand beside
    // labels wider than they are. The edge is the one most values end at,
    // measured in the values' own type; a row whose figure cell is empty
    // pairs with a run past it and is no part of the edge.
    if paired.len() >= MIN_ROWS {
        let em = paired.iter().map(|v| v.1).fold(1.0f32, f32::max);
        let mut ends: Vec<f32> = paired.iter().map(|v| v.4).collect();
        ends.sort_by(|a, b| a.total_cmp(b));
        let edge = ends[ends.len() / 2];
        let flush: Vec<&(f32, f32, f32, f32, f32)> = paired
            .iter()
            .filter(|v| (v.4 - edge).abs() <= 0.5 * em)
            .collect();
        let widest_value = flush.iter().map(|v| v.4 - v.3).fold(0.0f32, f32::max);
        let widest_row = rows.values().map(|r| r.2 - r.1).fold(0.0f32, f32::max);
        if flush.len() * 5 >= paired.len() * 4
            && spread(&mut flush.iter().map(|v| v.3)) > em
            && widest_row <= widest_value + 0.5 * em
        {
            return false;
        }
    }
    paired.len() * 5 >= rows.len() * 4
}

/// Give the left side of a two-column prose cut the runs on the right that
/// end a left-hand line.
///
/// The prose cut is taken halfway between where the two columns' lines
/// begin. A left-hand line set as several runs can have its last runs begin
/// past that point: a form's instructions set `… This value is also counted
/// in line 1. It`, a bold space and `is counted as an` at x=242, past the
/// 176 pt midpoint, and the tail was read inside the right column's sentence
/// (`… two Sample Listed` / `is counted as an` / `Category Code(s) …`).
/// Such a run sits on its line's baseline in its line's type and begins a
/// word space or less after the run before it, which is on the left; the
/// right column's own lines begin a gutter away, at the column's edge, and
/// stay where they are. A run that begins a line of its own — a line that
/// runs across both columns — has no run before it and stays too.
fn keep_line_tails_left(all_spans: &[TextSpan], left: &mut Vec<usize>, right: &mut Vec<usize>) {
    // Where the right column's lines begin: the most common start of the
    // first run of a right-hand row.
    let band = |y: f32| (y / crate::utils::ROW_BAND_TOLERANCE_PT).round() as i32;
    let mut first: std::collections::BTreeMap<i32, f32> = std::collections::BTreeMap::new();
    for &i in right.iter() {
        let b = &all_spans[i].bbox;
        let e = first.entry(band(b.y)).or_insert(b.x);
        *e = e.min(b.x);
    }
    let mut counts: std::collections::BTreeMap<i32, usize> = std::collections::BTreeMap::new();
    for x in first.values() {
        *counts.entry(x.round() as i32).or_insert(0) += 1;
    }
    let Some(edge) = counts
        .iter()
        .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0)))
        .map(|(&x, _)| x as f32 - 0.5)
    else {
        return;
    };
    // Not on an OCR layer (invisible text, `Tr` 3 or 7, ISO 32000-1:2008
    // §9.3.6), whose positions are the recogniser's estimates: a scanned
    // newspaper's narrow columns sit a word space apart, and their runs
    // were drawn across into the column beside them.
    let invisible = |s: &TextSpan| matches!(s.render_mode, 3 | 7);
    let mut reaching: Vec<usize> = left.clone();
    loop {
        let moved: Vec<usize> = right
            .iter()
            .copied()
            .filter(|&r| {
                let next = &all_spans[r];
                next.bbox.x < edge
                    && !invisible(next)
                    && reaching.iter().any(|&l| {
                        let prev = &all_spans[l];
                        let fs = prev.font_size.max(next.font_size).max(1.0);
                        let gap = next.bbox.x - (prev.bbox.x + prev.bbox.width);
                        (prev.font_size - next.font_size).abs() <= 0.1 * fs
                            && (prev.bbox.y - next.bbox.y).abs() <= 0.2 * fs
                            && gap >= -0.15 * fs
                            && gap <= 0.75 * fs
                    })
            })
            .collect();
        if moved.is_empty() {
            break;
        }
        right.retain(|r| !moved.contains(r));
        left.extend_from_slice(&moved);
        reaching = moved;
    }
}

/// For each value, how many of `values` lie within `reach` of it, itself
/// included: `(v - value).abs() <= reach`. Rounding a difference keeps its
/// order, so those values stand together once sorted; a value that cannot be
/// sorted so is counted one by one.
fn counts_within(values: &[f32], reach: f32) -> Vec<usize> {
    if !reach.is_finite() || reach < 0.0 || !values.iter().all(|v| v.is_finite()) {
        return values
            .iter()
            .map(|&value| {
                values
                    .iter()
                    .filter(|&&v| (v - value).abs() <= reach)
                    .count()
            })
            .collect();
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f32::total_cmp);
    values
        .iter()
        .map(|&value| {
            let first = sorted.partition_point(|&v| v < value && (v - value).abs() > reach);
            let end = sorted.partition_point(|&v| v <= value || (v - value).abs() <= reach);
            end - first
        })
        .collect()
}

#[cfg(test)]
thread_local! {
    /// How many times this thread worked out a run's band for a column cut.
    static BAND_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
thread_local! {
    /// How many times this thread worked out where a run's core ends.
    static CORE_RIGHTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Where the core of a run's ink ends: `em_per_column` for each display
/// column its text takes (Unicode East Asian Width, UAX #11, by
/// `display_columns`), so a wide East Asian glyph counts twice a Latin
/// letter and a combining mark, which sets no advance of its own, not at
/// all; never past its box. White space counts only where `with_spaces`.
/// It is deliberately short of a proportional face's ink, so a narrow
/// gutter stays a valley between the cores of the lines on either side.
fn core_right(s: &TextSpan, em_per_column: f32, with_spaces: bool) -> f32 {
    #[cfg(test)]
    CORE_RIGHTS.with(|n| n.set(n.get() + 1));
    let columns = display_columns_of(&s.text, with_spaces);
    let column = (s.font_size * em_per_column).max(2.5);
    (s.bbox.left() + columns.max(1) as f32 * column).min(s.bbox.right())
}

/// Whether `b` is set in `a`'s size (within a tenth) on `a`'s baseline (within
/// a fifth of an em): the type a line resumes in after a script.
fn same_type_and_baseline(a: &TextSpan, b: &TextSpan) -> bool {
    let fs = a.font_size.max(b.font_size).max(1.0);
    (a.font_size - b.font_size).abs() <= 0.1 * fs && (a.bbox.y - b.bbox.y).abs() <= 0.2 * fs
}

/// Give the left side of a column cut every run on the right that continues
/// one of its runs on that run's line.
///
/// A cut sorts runs by their left edge, and that is right for a run that
/// begins a column's line; it is wrong for one that continues a line begun on
/// the other side. A caption set under two side-by-side plots came out as one
/// run `… (Right) Perturbed V` reaching across the corridor and a kerned
/// `elocity` beginning a point before that run ends, right of the cut: the
/// tail was dealt to the right-hand plot and read among its axis labels,
/// twenty lines from the word it ends. Such a run begins where its
/// predecessor's advance ends (`continues_run`, ISO 32000-1:2008 §9.4.4) and
/// sits on its row; there is no gutter between the two for a cut to fall in.
/// A run that begins a right-hand column's line begins a gutter's width
/// after anything on the left, and stays where it is. Runs move one way only:
/// sorted by left edge, a run continuing a right-hand run is right-hand too.
fn keep_continuations_with_their_line(
    all_spans: &[TextSpan],
    cut_x: f32,
    left: &mut Vec<usize>,
    right: &mut Vec<usize>,
) {
    // Only a run whose ink is drawn across the cut, or one that a run on the
    // other side abuts (below), carries its line over it.
    // A run that ends short of the cut with a gap after it leaves a gap the
    // cut falls in, and whether that gap is a gutter or a word space is for
    // the corridor tests to decide, not this pass; nor does one that overhangs it by a glyph or
    // two (`STRADDLE_TOL`, the bar a run must clear to cross a corridor). A
    // contents page cut at x≈241 through its column of `A S. ` labels, whose
    // ink ends at 247, keeps each folio `169/77` with the folio column; the
    // caption's `… Perturbed V` runs two hundred points past its cut. The ink
    // is measured as the chain test measures it: the box, less the advance
    // of a trailing space (0.6 em a display column at most).
    let run_ink_right = |s: &TextSpan| -> f32 {
        if !s.text.ends_with(char::is_whitespace) {
            return s.bbox.right();
        }
        core_right(s, 0.6, false)
    };
    let mut reaching: Vec<usize> = left
        .iter()
        .copied()
        .filter(|&l| run_ink_right(&all_spans[l]) > cut_x + STRADDLE_TOL)
        .collect();
    // A left run that a right-hand run abuts is a line broken at the cut, not
    // a line that ends short of it: a sentence drawn in pieces (base,
    // subscript, base) whose junction falls in the valley. Abutting is
    // within kerning (`continues_run`), never a gutter's width, so a column
    // beginning a gutter away is not caught. The right-hand runs are sorted
    // by their left edge and only the few beginning near a run's end are
    // asked, so the pass is not quadratic on a page of many runs.
    let mut by_left_edge: Vec<usize> = right.clone();
    by_left_edge
        .sort_by(|&a, &b| crate::utils::safe_float_cmp(all_spans[a].bbox.x, all_spans[b].bbox.x));
    let already: std::collections::HashSet<usize> = reaching.iter().copied().collect();
    for &l in left.iter() {
        if already.contains(&l) {
            continue;
        }
        let prev = &all_spans[l];
        let end = prev.bbox.right();
        let em = prev.font_size.max(1.0);
        let from = by_left_edge.partition_point(|&r| all_spans[r].bbox.x < end - em);
        let abutted = by_left_edge[from..]
            .iter()
            .take(NEAR_CANDIDATES)
            .take_while(|&&r| all_spans[r].bbox.x <= end + em)
            .inspect(|_| note_candidate_examined())
            .any(|&r| {
                let next = &all_spans[r];
                crate::utils::continues_in_same_type(prev, next)
                    || crate::utils::is_script_of(next, prev)
            });
        if abutted {
            reaching.push(l);
        }
    }
    pull_continuations(all_spans, left, right, reaching);
}

/// Whether `right` is a strip of notes set at the line ends of `left` (a
/// listing's comments): its lines, two or more, start on one edge within
/// half an em, each on the baseline of a line of `left` and clear of that
/// line's end by [`NOTE_CLEAR_MIN_EM`] or more; its own
/// lines run ragged, short of their measure, or all stand twice that clear
/// (no gutter is so wide); the lines of `left` end
/// ragged, short of its width; and some lines of `left` have none: a row
/// down the notes' height without one, or twice the notes' lines in all.
/// A column of prose beside another stands a gutter from the other's
/// fullest lines and sets its own lines to its measure; notes stand in open
/// space after short lines and end ragged. The notes are set in a face of
/// their own ([`notes_set_in_another_face`]). A layout rule, as the block
/// order reads such a strip.
fn is_notes_at_line_ends(all_spans: &[TextSpan], left: &[usize], right: &[usize]) -> bool {
    // A side's lines, top first: (baseline, start, end, size).
    let lines_of = |side: &[usize]| -> Vec<(f32, f32, f32, f32)> {
        let mut runs: Vec<&TextSpan> = side
            .iter()
            .map(|&i| &all_spans[i])
            .filter(|s| !crate::utils::is_blank(&s.text))
            .collect();
        runs.sort_by(|a, b| crate::utils::safe_float_cmp(b.bbox.y, a.bbox.y));
        let mut lines: Vec<(f32, f32, f32, f32)> = Vec::new();
        for s in runs {
            let em = s.font_size.max(1.0);
            match lines.last_mut() {
                Some(l) if (l.0 - s.bbox.y).abs() <= 0.3 * em.max(l.3) => {
                    l.1 = l.1.min(s.bbox.left());
                    l.2 = l.2.max(s.bbox.right());
                    l.3 = l.3.max(em);
                },
                _ => lines.push((s.bbox.y, s.bbox.left(), s.bbox.right(), em)),
            }
        }
        lines
    };
    let notes = lines_of(right);
    if notes.len() < 2 {
        return false;
    }
    let em = notes.iter().map(|l| l.3).fold(1.0f32, f32::max);
    let (lo, hi) = notes
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), l| (a.min(l.1), b.max(l.1)));
    if hi - lo > 0.5 * em {
        return false;
    }
    let body = lines_of(left);
    // The body's lines within `tol` of baseline `y`: a slice of the list,
    // which runs top first.
    let rows_at = |y: f32, tol: f32| -> &[(f32, f32, f32, f32)] {
        let from = body.partition_point(|b| b.0 > y + tol);
        let to = body.partition_point(|b| b.0 >= y - tol);
        &body[from..to.max(from)]
    };
    // Each note's clearance past the end of the body's line on its
    // baseline, in its ems; a note on no line of the body is none.
    let mut clear: Vec<f32> = Vec::with_capacity(notes.len());
    for n in &notes {
        let row = rows_at(n.0, 0.3 * n.3);
        let Some(end) = row.iter().map(|b| b.2).reduce(f32::max) else {
            return false;
        };
        clear.push((n.1 - end) / n.3);
    }
    let least = clear.iter().copied().fold(f32::INFINITY, f32::min);
    if !(least >= NOTE_CLEAR_MIN_EM && (runs_ragged(&notes) || least >= 2.0 * NOTE_CLEAR_MIN_EM)) {
        return false;
    }
    let (x0, x1) = body
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), l| (a.min(l.1), b.max(l.2)));
    let width = (x1 - x0).max(1.0);
    let mut fill: Vec<f32> = body.iter().map(|l| (l.2 - l.1) / width).collect();
    fill.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    let ragged = fill.get(fill.len() / 2).is_some_and(|&f| f <= 0.85);
    let (top, bottom) = (notes[0].0, notes[notes.len() - 1].0);
    let rows = rows_at((top + bottom) / 2.0, (top - bottom) / 2.0 + 0.3 * em).len();
    ragged
        && (rows > notes.len() || body.len() >= 2 * notes.len())
        && notes_set_in_another_face(all_spans, left, right)
}

/// Whether every run of `notes` is set in a face that no run of `body` on
/// its baseline is set in: a listing's comments in a face of their own
/// beside the code. A column of prose beside a list set in the page's one
/// body face shares it, and is a column; geometry alone does not tell the
/// two apart. The body's runs are sorted by baseline and each note asks
/// only those on its own (at most [`NEAR_CANDIDATES`]).
pub(crate) fn notes_set_in_another_face(
    all_spans: &[TextSpan],
    body: &[usize],
    notes: &[usize],
) -> bool {
    let mut lines: Vec<&TextSpan> = body
        .iter()
        .map(|&i| &all_spans[i])
        .filter(|s| !crate::utils::is_blank(&s.text))
        .collect();
    lines.sort_by(|a, b| crate::utils::safe_float_cmp(a.bbox.y, b.bbox.y));
    let mut any = false;
    for n in notes
        .iter()
        .map(|&i| &all_spans[i])
        .filter(|s| !crate::utils::is_blank(&s.text))
    {
        any = true;
        let tol = 0.3 * n.font_size.max(1.0);
        let from = lines.partition_point(|s| s.bbox.y < n.bbox.y - tol);
        let to = lines.partition_point(|s| s.bbox.y <= n.bbox.y + tol);
        if lines[from..to.max(from)]
            .iter()
            .take(NEAR_CANDIDATES)
            .any(|s| crate::pipeline::converters::same_face_of(s, n))
        {
            return false;
        }
    }
    any
}

/// How far past the end of its line every note starts, in its ems, at the
/// least: wider than a gutter between columns. A listing with one code line
/// run close to its comment is read as columns, as without the rule.
pub(crate) const NOTE_CLEAR_MIN_EM: f32 = 3.0;

/// The most a ragged strip's middle line fills of its measure.
const NOTE_RAGGED_MAX_FILL: f32 = 0.85;

/// The lower middle of `v` (sorted in place), `NaN` when it is empty.
fn lower_median(v: &mut [f32]) -> f32 {
    v.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    v.get(v.len().saturating_sub(1) / 2)
        .copied()
        .unwrap_or(f32::NAN)
}

/// Whether lines (baseline, start, end, size) run ragged, short of their
/// measure on the middle line: notes do; a column of prose sets its lines
/// to its measure.
fn runs_ragged(lines: &[(f32, f32, f32, f32)]) -> bool {
    let (x0, x1) = lines
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), l| (a.min(l.1), b.max(l.2)));
    let width = (x1 - x0).max(1.0);
    let mut fill: Vec<f32> = lines.iter().map(|l| (l.2 - l.1) / width).collect();
    lower_median(&mut fill) <= NOTE_RAGGED_MAX_FILL
}

/// Whether a column cut parts a paragraph's indented first line from its
/// second: a run on one side that ends where a line under it on the other
/// side ends, and starts within a paragraph's indent (three ems of its own
/// type) of that line's start. The second line runs back across the cut to
/// the paragraph's edge, so the cut runs down beside an indent, not between
/// two columns, and reading by the cut reads the first line with whatever
/// stands beyond it. Mirrored for a paragraph set from the right edge.
fn splits_an_indented_first_line(all_spans: &[TextSpan], left: &[usize], right: &[usize]) -> bool {
    // Each first run is asked against the runs a line pitch under it: the
    // seconds sorted by baseline, the window found by binary search and
    // walked nearest first, capped, so a region of many crossing runs costs
    // no square.
    let pairs = |firsts: &[usize], seconds: &[usize], ltr: bool| -> bool {
        let mut seconds: Vec<usize> = seconds.to_vec();
        seconds.sort_by(|&p, &q| {
            crate::utils::safe_float_cmp(all_spans[p].bbox.y, all_spans[q].bbox.y)
        });
        let tallest = seconds
            .iter()
            .map(|&k| all_spans[k].font_size.max(1.0))
            .fold(1.0f32, f32::max);
        firsts.iter().any(|&f| {
            let a = &all_spans[f];
            if crate::utils::is_blank(&a.text) {
                return false;
            }
            let em = a.font_size.max(1.0);
            let from = seconds.partition_point(|&k| all_spans[k].bbox.y < a.bbox.y - 1.6 * tallest);
            let to = seconds.partition_point(|&k| all_spans[k].bbox.y < a.bbox.y);
            seconds[from..to.max(from)]
                .iter()
                .rev()
                .take(NEAR_CANDIDATES)
                .any(|&k| {
                    let c = &all_spans[k];
                    let pitch = 1.6 * c.font_size.max(1.0);
                    let above = a.bbox.y > c.bbox.y && a.bbox.y - c.bbox.y <= pitch;
                    let indent = if ltr {
                        a.bbox.left() - c.bbox.left()
                    } else {
                        c.bbox.right() - a.bbox.right()
                    };
                    let far_edge = if ltr {
                        (a.bbox.right() - c.bbox.right()).abs()
                    } else {
                        (a.bbox.left() - c.bbox.left()).abs()
                    };
                    above && far_edge <= 1.0 && indent > 0.0 && indent <= 3.0 * em
                })
        })
    };
    // Only runs that start within an indent of the cut, and lines that run
    // back across it, are asked: a few on any page.
    let cut = right
        .iter()
        .map(|&i| all_spans[i].bbox.left())
        .fold(f32::INFINITY, f32::min);
    let near: Vec<usize> = right
        .iter()
        .copied()
        .filter(|&i| all_spans[i].bbox.left() <= cut + 3.0 * all_spans[i].font_size.max(1.0))
        .collect();
    let across: Vec<usize> = left
        .iter()
        .copied()
        .filter(|&i| all_spans[i].bbox.right() > cut)
        .collect();
    let back = left
        .iter()
        .map(|&i| all_spans[i].bbox.right())
        .fold(f32::NEG_INFINITY, f32::max);
    let near_back: Vec<usize> = left
        .iter()
        .copied()
        .filter(|&i| all_spans[i].bbox.right() >= back - 3.0 * all_spans[i].font_size.max(1.0))
        .collect();
    let across_back: Vec<usize> = right
        .iter()
        .copied()
        .filter(|&i| all_spans[i].bbox.left() < back)
        .collect();
    pairs(&near, &across, true) || pairs(&near_back, &across_back, false)
}

/// Whether a run that crosses a candidate corridor, `a`, is a row carried
/// across it with `b`: a label with its leader dots running up to the value set
/// beside it. The crossing run reaches into the neighbour and the neighbour
/// stands beyond the corridor. A run beside it on its own side is the rest of
/// the same line, and a neighbour that is merely near — a column over — is no
/// value of it.
fn row_is_carried_across(a: &Rect, b: &Rect, split_x: f32) -> bool {
    let overlap = a.right().min(b.right()) - a.left().max(b.left());
    overlap >= 0.0
        && overlap < 0.5 * b.width
        && a.left() < b.left()
        && b.left() >= split_x - STRADDLE_TOL
}

/// The most runs beginning near one run's end that are asked whether they
/// continue it, in `keep_continuations_with_their_line` and `pull_continuations`.
const NEAR_CANDIDATES: usize = 64;

#[cfg(test)]
thread_local! {
    /// How many runs the two passes above have asked about, for the tests that
    /// bound the work by counting it.
    static CANDIDATES_EXAMINED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Counts one run asked about in the continuation passes (tests only).
#[inline(always)]
fn note_candidate_examined() {
    #[cfg(test)]
    CANDIDATES_EXAMINED.with(|c| c.set(c.get() + 1));
}

/// Move into `into` every run of `from` that continues one of the `reaching`
/// runs of `into` on its line, and the runs that continue those in turn.
///
/// On its line means one of two shapes, and nothing looser. The rest of a
/// word or line in the same type: the same size within a tenth and the same
/// baseline within a fifth of an em — `Perturbed V` and `elocity`. Or a
/// script of it (`is_script_of`): set smaller, its baseline moved off the
/// base's — `𝐶` and the `𝑡,𝑠` 1.4 pt under it. A run a size larger is the
/// next line's, and an OCR layer's runs, whose sizes and baselines are
/// estimates, abut across a column boundary a point or two off one another.
fn pull_continuations(
    all_spans: &[TextSpan],
    into: &mut Vec<usize>,
    from: &mut Vec<usize>,
    reaching: Vec<usize>,
) {
    // Each reaching run with the run that sets the line's type: itself, or
    // for a script the base it hangs on. The line goes on past a script in
    // the base's type (`T` + `1` + ` = 2`): the run after the script begins
    // where the script's advance ends and matches the base, not the script.
    let mut reaching: Vec<(usize, usize)> = reaching.into_iter().map(|i| (i, i)).collect();
    // A run continues another only where that one's advance ends
    // (`continues_run`), so the runs of `from` are kept by left edge and only
    // those beginning near a reaching run's end are asked about it: a chain
    // of n runs costs n lookups, not n passes over `from`.
    let mut by_left_edge: Vec<usize> = (0..from.len()).collect();
    by_left_edge.sort_by(|&a, &b| {
        crate::utils::safe_float_cmp(all_spans[from[a]].bbox.x, all_spans[from[b]].bbox.x)
    });
    let mut taken = vec![false; from.len()];
    while !reaching.is_empty() {
        let mut moved: Vec<(usize, (usize, usize))> = Vec::new();
        for &(l, base) in &reaching {
            let prev = &all_spans[l];
            let end = prev.bbox.right();
            let em = prev.font_size.max(1.0);
            let start = by_left_edge.partition_point(|&k| all_spans[from[k]].bbox.x < end - em);
            for &k in by_left_edge[start..].iter().take(NEAR_CANDIDATES) {
                let r = from[k];
                let next = &all_spans[r];
                if next.bbox.x > end + em {
                    break;
                }
                note_candidate_examined();
                if taken[k] {
                    continue;
                }
                let anchor = if crate::utils::continues_in_same_type(prev, next) {
                    Some(r)
                } else if crate::utils::is_script_of(next, prev) {
                    Some(l)
                } else if base != l
                    && same_type_and_baseline(&all_spans[base], next)
                    && crate::utils::continues_run(prev, next)
                {
                    Some(r)
                } else {
                    None
                };
                if let Some(anchor) = anchor {
                    taken[k] = true;
                    moved.push((k, (r, anchor)));
                }
            }
        }
        if moved.is_empty() {
            break;
        }
        // In the order they stand in `from`, as they were dealt before.
        moved.sort_by_key(|m| m.0);
        into.extend(moved.iter().map(|m| (m.1).0));
        // What moved can be continued in turn.
        reaching = moved.into_iter().map(|m| m.1).collect();
    }
    let mut k = 0;
    from.retain(|_| {
        k += 1;
        !taken[k - 1]
    });
}

/// Whether `t` reads as a list or form label: a number, an uppercase roman
/// numeral, or a short enumerator such as `(a)`, `a.`, `1)` or `[12]`. A bare
/// letter is not one: the variables down the left of an aligned equation
/// stand in a strip of their own. Nor are the relations and operators that
/// open an equation's continued lines. Bullets are left where the partition
/// puts them: it already reads a bulleted list item by item, and moving the
/// marks merged the items.
fn looks_like_label(t: &str) -> bool {
    const ROMAN: &str = "IVXLCDM";
    let core = t
        .trim_start_matches(['(', '['])
        .trim_end_matches(['.', ')', ']', ':']);
    let punctuated = core.len() < t.len();
    !core.is_empty()
        && core
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || crate::text::numerals::digit_value(c).is_some())
        && (core
            .chars()
            .all(|c| crate::text::numerals::digit_value(c).is_some())
            || core.chars().all(|c| ROMAN.contains(c))
            || (punctuated && core.chars().count() <= 3))
}

/// The widest a bracketed key stands, in line heights: a key is a few ems
/// wide, and a bracketed run wider than that is text, whatever it says.
const MAX_KEY_WIDTH_LH: f32 = 6.0;

/// Whether `t` is a reference list's key: see
/// [`crate::pipeline::converters::is_bracketed_key`].
fn is_bracketed_key(t: &str) -> bool {
    crate::pipeline::converters::is_bracketed_key(t)
}

/// Whether the runs left of `split_x` are a strip of line labels — an
/// algorithm's or a listing's `14:`-style numbers — beside the lines they
/// number.
///
/// Such a strip is right-aligned and set apart from statements indented to
/// their nesting depth, so the corridor between them can be as wide as a
/// gutter. But each number is drawn on its statement's baseline, by the same
/// text object (ISO 32000-1:2008 §9.4.4: a horizontal run keeps its line), and
/// the corridor is the gap between a label and its line. Cut as a column, the
/// numbers were read as one block before the statements.
///
/// Three or more label tokens (see [`looks_like_label`]) make up the left
/// side, apart from at most one run that starts on the strip's side of the
/// corridor and is itself a line's text; and every label shares its baseline
/// with a run across the corridor.
fn is_line_label_strip(all_spans: &[TextSpan], indices: &[usize], split_x: f32) -> bool {
    const MIN_STRIP: usize = 3;
    const MAX_LABEL_CHARS: usize = 6;
    let (mut left, mut right): (Vec<&TextSpan>, Vec<&TextSpan>) = (Vec::new(), Vec::new());
    for &i in indices {
        let s = &all_spans[i];
        if crate::utils::is_blank(&s.text) {
            continue;
        }
        if s.bbox.left() < split_x {
            left.push(s);
        } else {
            right.push(s);
        }
    }
    let is_label = |s: &TextSpan| {
        let t = s.text.trim();
        (t.chars().count() <= MAX_LABEL_CHARS && looks_like_label(t))
            || (is_bracketed_key(t) && s.bbox.width <= MAX_KEY_WIDTH_LH * s.bbox.height.abs())
    };
    let labels: Vec<&TextSpan> = left.iter().copied().filter(|s| is_label(s)).collect();
    // A column of keys is a strip over the rows it labels: text on its side
    // of the corridor above or below it (the section after a reference
    // list, set from the margin) is no part of it.
    if labels.len() >= MIN_STRIP && labels.iter().all(|l| is_bracketed_key(l.text.trim())) {
        let lh = labels
            .iter()
            .map(|l| l.bbox.height.abs())
            .fold(1.0, f32::max);
        let (lo, hi) = labels
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), l| (lo.min(l.bbox.y), hi.max(l.bbox.y)));
        left.retain(|s| s.bbox.y >= lo - lh && s.bbox.y <= hi + lh);
    }
    if labels.len() < MIN_STRIP || left.len() - labels.len() > 1 {
        return false;
    }
    let same_baseline = |a: &TextSpan, b: &TextSpan| {
        let tol = 0.3 * a.bbox.height.abs().max(b.bbox.height.abs()).max(1.0);
        (a.bbox.y - b.bbox.y).abs() <= tol
    };
    // The one other run on the strip's side is a line's text starting at the
    // corridor's edge, on a label's baseline.
    let others_are_lines = left
        .iter()
        .filter(|s| !is_label(s))
        .all(|o| labels.iter().any(|l| same_baseline(l, o)));
    others_are_lines
        && labels.iter().all(|l| {
            right.iter().any(|r| same_baseline(l, r))
                || left.iter().any(|o| !is_label(o) && same_baseline(l, o))
        })
}

/// The spans that label their lines, each with the span it labels. A label is
/// a single short token that reads as one (see [`looks_like_label`]) and starts
/// its line, with the line's text starting within two line heights to its
/// right, at the line's size and on its baseline. Labels count only as a strip: three or more stacked one above
/// another in a narrow band no other text enters, no wider than half again the
/// widest of them. A short token opening a line of mathematics is not one:
/// other lines start at the same margin with ordinary text, so it stands in no
/// strip of its own.
fn line_labels(spans: &[TextSpan]) -> Vec<(usize, usize)> {
    const MAX_CHARS: usize = 6;
    const MAX_GAP_LH: f32 = 2.0;
    const MAX_KEY_GAP_LH: f32 = 4.0;
    const ALIGN_TOL_LH: f32 = 0.5;
    const MIN_STRIP: usize = 3;
    const MAX_STRIP_WIDTH_OF_WIDEST: f32 = 1.5;
    const SIZE_TOL: f32 = 0.15;
    const EDGE_TOL_LH: f32 = 0.25;
    const TOUCH_LH: f32 = 0.15;
    let centre = |s: &TextSpan| s.bbox.y + s.bbox.height * 0.5;
    let visible = |s: &TextSpan| !crate::utils::is_blank(&s.text) && centre(s).is_finite();
    // Spans by vertical centre, so each candidate looks only at its line.
    let mut by_y: Vec<usize> = (0..spans.len()).filter(|&i| visible(&spans[i])).collect();
    by_y.sort_by(|&a, &b| crate::utils::safe_float_cmp(centre(&spans[a]), centre(&spans[b])));
    let ys: Vec<f32> = by_y.iter().map(|&i| centre(&spans[i])).collect();
    let candidates: Vec<(usize, usize)> = (0..spans.len())
        .filter_map(|i| {
            let s = &spans[i];
            let t = s.text.trim();
            let (cy, lh) = (centre(s), s.bbox.height.abs().max(1.0));
            // A key is a few ems wide at most: a bracketed run wider than that
            // is text, whatever it says.
            let key = is_bracketed_key(t) && s.bbox.width <= MAX_KEY_WIDTH_LH * lh;
            if !visible(s) || !(key || (t.chars().count() <= MAX_CHARS && looks_like_label(t))) {
                return None;
            }
            // A reference list's keys stand in a column as wide as its widest
            // key, and every entry starts at that column's far side: the
            // entry beside a short key stands further off it.
            let max_gap = if key { MAX_KEY_GAP_LH } else { MAX_GAP_LH };
            // Anything to its left that overlaps it vertically at all
            // precedes it: the symbol before a subscript overlaps the
            // subscript though their centres differ by half a line.
            let lo = ys.partition_point(|&y| y <= cy - lh * 1.5);
            // Far up a page a line's height is lost in its place's rounding:
            // both ends are then the place itself, and hold nothing.
            let hi = ys.partition_point(|&y| y < cy + lh * 1.5).max(lo);
            let mut partner: Option<(usize, f32)> = None;
            // The nearest thing to its right on the line, text or not.
            let mut nearest: Option<(usize, f32)> = None;
            for &j in &by_y[lo..hi] {
                if j == i {
                    continue;
                }
                let o = &spans[j];
                let overlaps = o.bbox.y < s.bbox.bottom() && o.bbox.bottom() > s.bbox.y;
                // Starts to its left, even where its box runs on over it:
                // a math glyph's box overhangs the subscript after it.
                if overlaps && o.bbox.left() < s.bbox.left() - 0.5 {
                    return None; // something precedes it on its line
                }
                // Stands apart from what follows: a symbol touched by its
                // subscript (`f` then `iso`) is part of the formula.
                let touch = o.bbox.left() - s.bbox.right();
                if overlaps && o.bbox.left() >= s.bbox.left() - 0.5 && touch < TOUCH_LH * lh {
                    return None;
                }
                if (centre(o) - cy).abs() >= lh * 0.5 {
                    continue;
                }
                let gap = o.bbox.left() - s.bbox.right();
                if gap >= 0.0 && nearest.is_none_or(|(_, g)| gap < g) {
                    nearest = Some((j, gap));
                }
                // Set on the line itself, at its size: a sub- or superscript
                // beside a symbol is smaller and off the baseline, and is
                // part of the formula, not a label for it.
                let same_size =
                    (s.font_size - o.font_size).abs() <= SIZE_TOL * o.font_size.max(1.0);
                // The line's text, not a lone accent set over the next glyph.
                let is_text = o.text.chars().any(char::is_alphanumeric);
                let same_line = (s.bbox.y - o.bbox.y).abs() <= EDGE_TOL_LH * lh
                    && (s.bbox.bottom() - o.bbox.bottom()).abs() <= EDGE_TOL_LH * lh;
                if (0.0..=max_gap * lh).contains(&gap)
                    && same_size
                    && is_text
                    && same_line
                    && partner.is_none_or(|(_, g)| gap < g)
                {
                    partner = Some((j, gap));
                }
            }
            // What follows a label is its line's text. A variable followed
            // by `=` opens an equation.
            match (partner, nearest) {
                (Some((j, _)), Some((k, _))) if j == k => Some((i, j)),
                _ => None,
            }
        })
        .collect();
    if candidates.len() < MIN_STRIP {
        return Vec::new();
    }
    let is_candidate: std::collections::HashSet<usize> =
        candidates.iter().map(|&(i, _)| i).collect();
    let mut by_x = candidates.clone();
    by_x.sort_by(|a, b| {
        crate::utils::safe_float_cmp(spans[a.0].bbox.left(), spans[b.0].bbox.left())
    });
    let mut labels = Vec::new();
    let mut start = 0;
    while start < by_x.len() {
        let mut end = start + 1;
        let mut reach = spans[by_x[start].0].bbox.right();
        while end < by_x.len() && spans[by_x[end].0].bbox.left() < reach {
            reach = reach.max(spans[by_x[end].0].bbox.right());
            end += 1;
        }
        let strip = &by_x[start..end];
        start = end;
        if strip.len() < MIN_STRIP {
            continue;
        }
        let x0 = spans[strip[0].0].bbox.left();
        let widest = strip
            .iter()
            .map(|&(i, _)| spans[i].bbox.width)
            .fold(0.0, f32::max);
        if reach - x0 > MAX_STRIP_WIDTH_OF_WIDEST * widest {
            continue;
        }
        let y0 = strip
            .iter()
            .map(|&(i, _)| spans[i].bbox.y)
            .fold(f32::MAX, f32::min);
        let y1 = strip
            .iter()
            .map(|&(i, _)| spans[i].bbox.y + spans[i].bbox.height)
            .fold(f32::MIN, f32::max);
        let intruded = spans.iter().enumerate().any(|(j, o)| {
            !is_candidate.contains(&j)
                && visible(o)
                && o.bbox.left() < reach
                && o.bbox.right() > x0
                && o.bbox.y < y1
                && o.bbox.y + o.bbox.height > y0
        });
        // A label further off its line than an ordinary label stands is one
        // of a column of keys only where every line of the strip starts at
        // one edge: the column's far side, set by its widest key.
        let lh = strip
            .iter()
            .map(|&(i, _)| spans[i].bbox.height.abs())
            .fold(1.0, f32::max);
        let far = strip
            .iter()
            .any(|&(i, j)| spans[j].bbox.left() - spans[i].bbox.right() > MAX_GAP_LH * lh);
        let (first, last) = strip.iter().fold((f32::MAX, f32::MIN), |(a, b), &(_, j)| {
            (a.min(spans[j].bbox.left()), b.max(spans[j].bbox.left()))
        });
        let aligned = last - first <= ALIGN_TOL_LH * lh;
        if !intruded && (!far || aligned) {
            labels.extend_from_slice(strip);
        }
    }
    labels
}

/// `groups` with each line label (see [`line_labels`]) moved to just before
/// the span it labels, in that span's group.
fn place_line_labels(spans: &[TextSpan], mut groups: Vec<Vec<usize>>) -> Vec<Vec<usize>> {
    let labels = line_labels(spans);
    if labels.is_empty() {
        return groups;
    }
    let partner_of: std::collections::HashMap<usize, usize> = labels.iter().copied().collect();
    // Labels chain: a form's line number labels the line's letter, which
    // labels the line. Every label goes with the text at the end of its
    // chain, its root.
    let root_of = |mut i: usize| -> Option<usize> {
        for _ in 0..=labels.len() {
            match partner_of.get(&i) {
                Some(&next) => i = next,
                None => return Some(i),
            }
        }
        None // a cycle; leave it alone
    };
    let mut chains: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    for &(label, _) in &labels {
        if let Some(root) = root_of(label) {
            chains.entry(root).or_default().push(label);
        }
    }
    // The blank runs between a label and its line go with the label: left
    // behind in the label's group, each was read as an empty line of its own.
    // Keys only: a list's numbers stand a word space off their lines, and
    // the partition's own placement of them is left as it was.
    let blanks: Vec<usize> = (0..spans.len())
        .filter(|&k| crate::utils::is_blank(&spans[k].text))
        .collect();
    let mut carried: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    if !blanks.is_empty() {
        for &(label, partner) in &labels {
            let (l, p) = (&spans[label], &spans[partner]);
            if !is_bracketed_key(l.text.trim()) {
                continue;
            }
            let Some(root) = root_of(label) else { continue };
            let tol = 0.3 * l.bbox.height.abs().max(1.0);
            carried
                .entry(root)
                .or_default()
                .extend(blanks.iter().copied().filter(|&k| {
                    let s = &spans[k];
                    (s.bbox.y - l.bbox.y).abs() <= tol
                        && s.bbox.left() >= l.bbox.right() - 0.5
                        && s.bbox.right() <= p.bbox.left() + 0.5
                }));
        }
    }
    // A chain reads as it is set: labels on one line left to right, labels
    // stacked beside a tall line top first.
    for chain in chains.values_mut() {
        chain.sort_by(|&a, &b| {
            let (sa, sb) = (&spans[a], &spans[b]);
            let tol = 0.5 * sa.bbox.height.abs().min(sb.bbox.height.abs());
            if (sa.bbox.y - sb.bbox.y).abs() < tol {
                crate::utils::safe_float_cmp(sa.bbox.x, sb.bbox.x)
            } else {
                crate::utils::safe_float_cmp(sb.bbox.y, sa.bbox.y)
            }
        });
    }
    // A chain the partition already reads just before its root is where it
    // belongs; moving it into the root's group would erase the boundary a
    // bulleted list keeps between its items.
    let flat: Vec<usize> = groups.iter().flatten().copied().collect();
    let mut position = vec![usize::MAX; spans.len()];
    for (k, &i) in flat.iter().enumerate() {
        position[i] = k;
    }
    chains.retain(|&root, chain| {
        let start = position[root].checked_sub(chain.len());
        start.is_none_or(|start| {
            chain
                .iter()
                .enumerate()
                .any(|(k, &label)| position[label] != start + k)
        })
    });
    if chains.is_empty() {
        return groups;
    }
    // A key that moves takes the blanks between it and its line along.
    for (root, chain) in chains.iter_mut() {
        if let Some(blanks) = carried.get(root) {
            let new: Vec<usize> = blanks
                .iter()
                .copied()
                .filter(|b| !chain.contains(b))
                .collect();
            chain.extend(new);
            chain.sort_by(|&a, &b| crate::utils::safe_float_cmp(spans[a].bbox.x, spans[b].bbox.x));
        }
    }
    let moved: std::collections::HashSet<usize> = chains.values().flatten().copied().collect();
    let before: usize = groups.iter().map(Vec::len).sum();
    let original = groups.clone();
    for group in &mut groups {
        let mut placed = Vec::with_capacity(group.len());
        for &i in group.iter() {
            if moved.contains(&i) {
                continue;
            }
            if let Some(chain) = chains.get(&i) {
                placed.extend_from_slice(chain);
            }
            placed.push(i);
        }
        *group = placed;
    }
    // Every span leaves the pass exactly once. A chain whose root is in no
    // group would be dropped; keep the partition's own order rather than
    // lose text.
    if groups.iter().map(Vec::len).sum::<usize>() != before {
        log::warn!("line labels: a label's line is outside the partition; order kept as found");
        return original;
    }
    groups
}

impl XYCutStrategy {
    /// The groups [`Self::apply_with_tails`] orders `spans` by, as positions
    /// in `spans`, for a caller that orders runs it holds where they lie.
    pub(crate) fn order_index_groups(&self, spans: &[TextSpan], tails: bool) -> Vec<Vec<usize>> {
        crate::utils::with_row_memo(spans, || self.order_indices(spans, tails))
    }

    fn apply_with_tails(&self, spans: Vec<TextSpan>, tails: bool) -> Result<Vec<OrderedTextSpan>> {
        let index_groups =
            crate::utils::with_row_memo(&spans, || self.order_indices(&spans, tails));

        // Build result — moves spans out by index (no extra clone)
        let mut ordered = Vec::with_capacity(spans.len());
        // Convert spans to indexable storage for O(1) moves
        let mut span_slots: Vec<Option<TextSpan>> = spans.into_iter().map(Some).collect();
        let mut order_index = 0usize;

        for (group_idx, group) in index_groups.iter().enumerate() {
            for &i in group {
                if let Some(span) = span_slots[i].take() {
                    ordered.push(
                        OrderedTextSpan::with_info(span, order_index, ReadingOrderInfo::xycut())
                            .with_group(group_idx),
                    );
                    order_index += 1;
                }
            }
        }

        Ok(ordered)
    }

    /// The groups of [`Self::apply_with_tails`], as indices into `spans`, in
    /// reading order.
    fn order_indices(&self, spans: &[TextSpan], tails: bool) -> Vec<Vec<usize>> {
        //detect multi-line heading runs and route the
        // partition through synthetic-span space so the splitter treats
        // each wrapped heading as a single atomic block. When no
        // headings are found we use the original index-only path that
        // avoids span clones during recursion.
        let heading_runs = self.find_heading_runs(spans);

        let index_groups: Vec<Vec<usize>> = if heading_runs.is_empty() {
            let indices: Vec<usize> = (0..spans.len()).collect();
            self.partition_indexed_with(spans, &indices, tails)
        } else {
            let (synthetic, synthetic_origin) = self.synthesize_for_partition(spans, &heading_runs);
            let synth_indices: Vec<usize> = (0..synthetic.len()).collect();
            let synth_groups = crate::utils::with_row_memo(&synthetic, || {
                self.partition_indexed_with(&synthetic, &synth_indices, tails)
            });
            // Project synthetic-space groups back to ORIGINAL-span
            // indices (so the move-out below works on the input Vec).
            synth_groups
                .into_iter()
                .map(|group| {
                    let mut out = Vec::with_capacity(group.len());
                    for synth_idx in group {
                        out.extend(synthetic_origin[synth_idx].iter().copied());
                    }
                    out
                })
                .collect()
        };

        // A list's line labels are read on their lines. A register of
        // chapters sets each roman numeral right-aligned a few points before
        // its entry, on the entry's baseline, and the partition read every
        // numeral of the page before any entry; every reference
        // engine reads a label on its entry's line. Each label is taken out
        // of the order and put back just before the text it labels.
        place_line_labels(spans, index_groups)
    }
}

impl ReadingOrderStrategy for XYCutStrategy {
    fn apply(
        &self,
        spans: Vec<TextSpan>,
        context: &ReadingOrderContext,
    ) -> Result<Vec<OrderedTextSpan>> {
        // The rules the page's span ordering asked for, read here as there.
        let _rules = (!context.horizontal_rules.is_empty()).then(|| {
            let mut rules = context.horizontal_rules.clone();
            rules.retain(|r| r.0.is_finite() && r.1.is_finite() && r.2.is_finite());
            rules.sort_by(|a, b| a.2.total_cmp(&b.2));
            PageRulesScope::enter(PageRules::Known(rules))
        });
        self.apply_with_tails(spans, true)
    }

    fn name(&self) -> &'static str {
        "XYCutStrategy"
    }
}

/// A node's runs by line (the rounded top of each run's box), each line's
/// runs in the node's order: the table every column test of the node reads.
type NodeLines = std::cell::OnceCell<std::collections::BTreeMap<i32, Vec<usize>>>;

/// The node's table of lines, built the first time a test asks for it.
fn node_lines<'a>(
    cell: &'a NodeLines,
    all_spans: &[TextSpan],
    indices: &[usize],
) -> &'a std::collections::BTreeMap<i32, Vec<usize>> {
    cell.get_or_init(|| {
        crate::work::add(crate::work::Work::LineTablesBuilt, 1);
        let mut lines: std::collections::BTreeMap<i32, Vec<usize>> =
            std::collections::BTreeMap::new();
        for &i in indices {
            lines
                .entry(all_spans[i].bbox.top().round() as i32)
                .or_default()
                .push(i);
        }
        lines
    })
}

/// The body size of `indices`: the font size carrying the most characters.
///
/// Sizes within half a point of a cluster's first size join it, the first
/// cluster created winning where two are near; a tie in characters goes to
/// the cluster created last. A cluster is created only where no anchor lies
/// within half a point, so anchors stand at least that far apart and a size
/// has at most two near it: they are found in an ordered index of the
/// anchors, so a page of many distinct sizes costs `n log n`, not `n²`.
/// The usual distance between successive baselines of a column's aligned
/// runs (`ys`, any order): the median of the gaps between distinct
/// baselines. `None` with fewer than two lines.
fn column_pitch(ys: &[f32]) -> Option<f32> {
    let mut ys: Vec<f32> = ys.iter().copied().filter(|y| y.is_finite()).collect();
    ys.sort_by(|a, b| crate::utils::safe_float_cmp(*b, *a));
    // Runs of one line share a baseline; a hundredth of a point apart is one.
    let mut gaps: Vec<f32> = ys
        .windows(2)
        .map(|w| w[0] - w[1])
        .filter(|g| *g > 0.01)
        .collect();
    if gaps.is_empty() {
        return None;
    }
    gaps.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    Some(gaps[gaps.len() / 2])
}

fn body_size(all_spans: &[TextSpan], indices: &[usize]) -> Option<f32> {
    crate::work::add(crate::work::Work::BodySizeScans, 1);
    // A positive finite `f32`'s bits order as the value does.
    let key = |v: f32| v.max(0.0).to_bits();
    let mut by_size: Vec<(f32, usize)> = Vec::new();
    let mut anchors: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
    for &i in indices {
        let s = &all_spans[i];
        let chars = s.text.chars().filter(|c| !c.is_whitespace()).count();
        if chars == 0 || !s.font_size.is_finite() || s.font_size <= 0.0 {
            continue;
        }
        let near = anchors
            .range(key(s.font_size - 0.5)..=key(s.font_size + 0.5))
            .map(|(_, &slot)| slot)
            .filter(|&slot| (by_size[slot].0 - s.font_size).abs() < 0.5)
            .min();
        match near {
            Some(slot) => by_size[slot].1 += chars,
            None => {
                anchors.insert(key(s.font_size), by_size.len());
                by_size.push((s.font_size, chars));
            },
        }
    }
    by_size.iter().max_by_key(|(_, n)| *n).map(|g| g.0)
}

/// The bands a column cut runs through: `(top, bottom)`.
///
/// The top band: the runs of one side, three lines at most, standing above
/// everything on the other side — a document-type word at the top right over the left
/// column — set apart from the rest of their side by more than one and a
/// half lines of body text. The bottom band: one line below everything else
/// on both sides — a footer's date at the left and its copyright at the
/// right, on one baseline within half a line — set apart from the rest of
/// each side the same way, its two pieces not both at their columns' left
/// edges (two columns' last lines, a caption under each, are no footer). A
/// column that starts higher than the other runs on from its first line
/// without such a gap, and stays a column. Runs of a
/// space alone draw nothing and are left where they are.
fn bands_across_a_cut(
    all_spans: &[TextSpan],
    left: &[usize],
    right: &[usize],
    body: f32,
) -> (Vec<usize>, Vec<usize>) {
    let inked = |side: &[usize]| -> Vec<usize> {
        side.iter()
            .copied()
            .filter(|&i| {
                let b = &all_spans[i].bbox;
                !crate::utils::is_blank(&all_spans[i].text)
                    && b.y.is_finite()
                    && b.height.is_finite()
            })
            .collect()
    };
    let (l, r) = (inked(left), inked(right));
    if l.is_empty() || r.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let top_of = |i: usize| all_spans[i].bbox.y + all_spans[i].bbox.height.abs();
    let bottom_of = |i: usize| all_spans[i].bbox.y;
    let highest = |set: &[usize]| set.iter().map(|&i| top_of(i)).fold(f32::MIN, f32::max);
    let lowest = |set: &[usize]| set.iter().map(|&i| bottom_of(i)).fold(f32::MAX, f32::min);
    // How far apart a band stands from the rest of its side: more than one
    // and a half lines of body text, and more than one and a half of the
    // rest's own line pitch — the median step between its baselines, of
    // which it holds two at least. A column of two lines a paragraph apart
    // has no pitch to stand apart from.
    let apart_from = |rest: &[usize]| -> Option<f32> {
        let mut bases: Vec<f32> = rest.iter().map(|&i| bottom_of(i)).collect();
        bases.sort_by(|a, b| crate::utils::safe_float_cmp(*b, *a));
        bases.dedup_by(|a, b| (*b - *a).abs() <= 0.5 * body);
        let mut steps: Vec<f32> = bases.windows(2).map(|w| w[0] - w[1]).collect();
        if steps.is_empty() {
            return None;
        }
        steps.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
        Some((1.5 * body).max(1.5 * steps[steps.len() / 2]))
    };

    let mut top = Vec::new();
    for (a, b) in [(&l, &r), (&r, &l)] {
        let b_top = highest(b);
        let (over, rest): (Vec<usize>, Vec<usize>) = a.iter().partition(|&&i| bottom_of(i) > b_top);
        // A band is a few lines — a title, a subtitle, a document-type word —
        // not the opening of a column standing above a gap in the other.
        let lines_in = |set: &[usize]| {
            let mut bases: Vec<f32> = set.iter().map(|&i| bottom_of(i)).collect();
            bases.sort_by(|a, b| crate::utils::safe_float_cmp(*b, *a));
            bases.dedup_by(|a, b| (*b - *a).abs() <= 0.5 * body);
            bases.len()
        };
        if !over.is_empty()
            && lines_in(&over) <= 3
            && apart_from(&rest).is_some_and(|apart| lowest(&over) - highest(&rest) > apart)
        {
            top = over;
            break;
        }
    }

    // Each side's last line: its runs on the lowest baseline, within half a
    // line, set apart from the rest of the side.
    let last_line = |side: &[usize]| -> Option<(f32, Vec<usize>)> {
        let base = lowest(side);
        let (line, rest): (Vec<usize>, Vec<usize>) = side
            .iter()
            .partition(|&&i| bottom_of(i) - base <= 0.5 * body);
        apart_from(&rest)
            .is_some_and(|apart| lowest(&rest) - highest(&line) > apart)
            .then_some((base, line))
    };
    // Whether a line starts at its column's left edge: the last line of a
    // column — a caption, a footnote — does; a footer's pieces set at the
    // page's sides, a date and a copyright, need not both.
    let at_column_edge = |line: &[usize], side: &[usize]| {
        let left = |set: &mut dyn Iterator<Item = &usize>| {
            set.map(|&i| all_spans[i].bbox.x).fold(f32::MAX, f32::min)
        };
        let column_left = left(&mut side.iter().filter(|i| !line.contains(i)));
        (left(&mut line.iter()) - column_left).abs() <= body
    };
    let bottom = match (last_line(&l), last_line(&r)) {
        (Some((_, ll)), Some((_, rl))) if at_column_edge(&ll, &l) && at_column_edge(&rl, &r) => {
            Vec::new()
        },
        (Some((lb, mut ll)), Some((rb, rl))) if (lb - rb).abs() <= 0.5 * body => {
            ll.extend(rl);
            ll
        },
        _ => Vec::new(),
    };
    (top, bottom)
}

/// The widest gap, in ems of the run after it, between runs of one line
/// taken as a word space: wider than a font's space (about a quarter to a
/// third of an em), narrower than the gutter between a timetable's cells.
const LINE_WORD_GAP_EM: f32 = 0.4;

/// Whether a band over a column cut ends in a row of column heads: its
/// lowest line holds at least two runs on each side of the cut, and each of
/// them heads a column. A head heads a column when the first line under it
/// (the highest run of the columns reaching under the head, and that run's
/// line) starts a run under it — from the larger of an em and the head's
/// own size before its left edge to its right end — and has no run that
/// starts before that and reaches past the head's left edge. A timetable's
/// or a table's cells start under their heads, and are read with them, as
/// before the band was peeled. A line of prose runs across a byline's name
/// from the column's edge: its runs closer than a word space (two fifths of
/// the next run's size) are taken as one stretch, so a line set a run to the word
/// crosses the name as a line set in one run does. A layout
/// heuristic: the specification places runs by their text matrices and
/// says nothing of heads.
fn band_heads_its_columns(
    all_spans: &[TextSpan],
    above: &[usize],
    below: &[usize],
    left: &[usize],
    right: &[usize],
    em: f32,
) -> bool {
    let row = lowest_row_of(all_spans, above);
    let on = |side: &[usize]| row.iter().filter(|i| side.contains(i)).count();
    on(left) >= 2 && on(right) >= 2 && row_heads_its_columns(all_spans, &row, below, em)
}

/// The runs of the band that head the columns under it: its lowest row when
/// that row heads them (see [`band_heads_its_columns`]), and each row over it
/// in turn, up to the first that does not, while the row stands within two
/// ems (of the larger type of the two rows) of the row of heads under it,
/// has a run on each side of the cut, and each of its runs stands over a
/// run of that row. A day's name centred over its panel's heads stands over
/// them; a title or a running head set to one side of the cut, or set apart
/// above them, does not, and is read before the columns. Empty when the
/// lowest row heads no columns.
fn column_heads_of_band(
    all_spans: &[TextSpan],
    above: &[usize],
    below: &[usize],
    left: &[usize],
    right: &[usize],
    em: f32,
) -> Vec<usize> {
    if !band_heads_its_columns(all_spans, above, below, left, right, em) {
        return Vec::new();
    }
    let mut under = lowest_row_of(all_spans, above);
    let mut heads = under.clone();
    loop {
        let rest: Vec<usize> = above
            .iter()
            .copied()
            .filter(|i| !heads.contains(i))
            .collect();
        let row = lowest_row_of(all_spans, &rest);
        let on = |side: &[usize]| row.iter().any(|i| side.contains(i));
        let over = |&i: &usize| {
            let b = &all_spans[i].bbox;
            under.iter().any(|&u| {
                let c = &all_spans[u].bbox;
                c.left() < b.right() && c.right() > b.left()
            })
        };
        // A row close over the heads under it, not a title set apart.
        let size = |v: &[usize]| {
            v.iter()
                .map(|&i| all_spans[i].font_size.abs())
                .fold(1.0f32, f32::max)
        };
        let base = |v: &[usize]| {
            v.iter()
                .map(|&i| all_spans[i].bbox.y)
                .fold(f32::INFINITY, f32::min)
        };
        let near = base(&row) - base(&under) <= 2.0 * size(&row).max(size(&under));
        if row.is_empty() || !near || !on(left) || !on(right) || !row.iter().all(over) {
            return heads;
        }
        heads.extend(row.iter().copied());
        under = row;
    }
}

/// Whether a run can be placed: finite box, some ink.
fn placed(span: &TextSpan) -> bool {
    let b = &span.bbox;
    b.x.is_finite() && b.y.is_finite() && b.width.is_finite() && !crate::utils::is_blank(&span.text)
}

/// The placed runs of `set` on its lowest line: within half the lowest run's
/// size of its baseline.
fn lowest_row_of(all_spans: &[TextSpan], set: &[usize]) -> Vec<usize> {
    let size = |i: usize| all_spans[i].font_size.abs().max(1.0);
    let Some(lowest) = set
        .iter()
        .copied()
        .filter(|&i| placed(&all_spans[i]))
        .min_by(|&a, &b| all_spans[a].bbox.y.total_cmp(&all_spans[b].bbox.y))
    else {
        return Vec::new();
    };
    let (low_y, tolerance) = (all_spans[lowest].bbox.y, 0.5 * size(lowest));
    set.iter()
        .copied()
        .filter(|&i| placed(&all_spans[i]))
        .filter(|&i| (all_spans[i].bbox.y - low_y).abs() <= tolerance)
        .collect()
}

/// Whether each run of `row` heads a column of `below`: the first line
/// under it starts a run under it and runs no stretch across its left edge
/// from before its window (see [`band_heads_its_columns`]).
fn row_heads_its_columns(all_spans: &[TextSpan], row: &[usize], below: &[usize], em: f32) -> bool {
    let size = |i: usize| all_spans[i].font_size.abs().max(1.0);
    let below: Vec<usize> = below
        .iter()
        .copied()
        .filter(|&i| placed(&all_spans[i]))
        .collect();
    row.iter().all(|&h| {
        let head = &all_spans[h].bbox;
        let reach = em.max(size(h));
        let (from, to) = (head.left() - reach, head.right());
        let first = below
            .iter()
            .copied()
            .filter(|&b| {
                let r = &all_spans[b].bbox;
                r.left() < head.right() && r.right() > head.left()
            })
            .max_by(|&a, &b| all_spans[a].bbox.y.total_cmp(&all_spans[b].bbox.y));
        let Some(first) = first else {
            return false;
        };
        let (line_y, line_tolerance) = (all_spans[first].bbox.y, 0.5 * size(first));
        let mut line: Vec<(f32, f32, f32)> = below
            .iter()
            .copied()
            .filter(|&b| (all_spans[b].bbox.y - line_y).abs() <= line_tolerance)
            .map(|b| (all_spans[b].bbox.left(), all_spans[b].bbox.right(), size(b)))
            .collect();
        if !line.iter().any(|&(l, _, _)| l >= from && l <= to) {
            return false;
        }
        // The line's runs closer than a word space are one stretch: prose
        // set a run to the word is one stretch across the head.
        line.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut stretch: Option<(f32, f32)> = None;
        for (l, r, run_size) in line {
            stretch = match stretch {
                Some((s, e)) if l - e < LINE_WORD_GAP_EM * run_size => Some((s, e.max(r))),
                Some((s, e)) if s < from && e > head.left() => return false,
                _ => Some((l, r)),
            };
        }
        !matches!(stretch, Some((s, e)) if s < from && e > head.left())
    })
}

/// A run of a row: its left edge, where its ink ends, whether it has letters, its font
/// size, and where its ink ends by the chain test's measure.
type RowRun = (f32, f32, bool, f32, f32);

/// Whether a run of letters with ink in the corridor stands a word space or less after a
/// run that begins before it. `row` is ordered by where its runs begin.
fn a_run_in_the_corridor_continues_another(row: &[&RowRun], corridor: (f32, f32)) -> bool {
    let mut by_end: Vec<usize> = (0..row.len()).collect();
    by_end.sort_by(|&a, &b| crate::utils::safe_float_cmp(row[a].1, row[b].1));
    let mut by_end = by_end.into_iter().peekable();
    let mut begun = 0;
    // Of each run, whether it is known to begin before the run looked at, or to end by
    // its start; and the furthest end of those that do both.
    let mut is_half_known = vec![false; row.len()];
    let mut nearest_end: Option<f32> = None;
    for run in row {
        let mut know = |other: usize| {
            if std::mem::replace(&mut is_half_known[other], true) {
                let end = row[other].1;
                nearest_end = Some(nearest_end.map_or(end, |nearest: f32| nearest.max(end)));
            }
        };
        while begun < row.len() && row[begun].0 < run.0 {
            know(begun);
            begun += 1;
        }
        while let Some(other) = by_end.next_if(|&other| row[other].1 <= run.0 + 0.5) {
            know(other);
        }
        let is_in_the_corridor = run.2 && run.0 < corridor.1 && run.1 > corridor.0;
        if is_in_the_corridor && nearest_end.is_some_and(|end| run.0 - end <= 1.5 * run.3) {
            return true;
        }
    }
    false
}

/// Positions gathered in clusters, each position in the first begun whose middle is near.
#[derive(Default)]
struct Clusters {
    /// The middle of each cluster and how many positions it holds.
    clusters: Vec<(f32, usize)>,
    /// The clusters by their middles.
    by_middle: std::collections::BTreeSet<(OrderedPlace, usize)>,
}

impl Clusters {
    /// Put `x` in a cluster whose middle is at most `radius` from it, or in a new one.
    /// Returns how many positions the cluster holds then.
    fn add(&mut self, x: f32, radius: f32) -> usize {
        // A little wider than asked, for the rounding of the ends.
        let reach = radius * 1.001 + x.abs() * f32::EPSILON;
        let range = (OrderedPlace(x - reach), 0)..=(OrderedPlace(x + reach), usize::MAX);
        let near = x
            .is_finite()
            .then(|| self.by_middle.range(range))
            .into_iter()
            .flatten()
            .map(|&(_, cluster)| cluster)
            .filter(|&cluster| (self.clusters[cluster].0 - x).abs() <= radius)
            .min();
        let Some(cluster) = near else {
            // A position without end is near none, and nothing is near it.
            if x.is_finite() {
                self.by_middle
                    .insert((OrderedPlace(x), self.clusters.len()));
            }
            self.clusters.push((x, 1));
            return 1;
        };
        let (middle, held) = self.clusters[cluster];
        self.by_middle.remove(&(OrderedPlace(middle), cluster));
        let count = held as f32;
        let middle = (middle * count + x) / (count + 1.0);
        self.by_middle.insert((OrderedPlace(middle), cluster));
        self.clusters[cluster] = (middle, held + 1);
        held + 1
    }
}

/// A position with a total order.
#[derive(Clone, Copy, PartialEq)]
struct OrderedPlace(f32);

impl Eq for OrderedPlace {}

impl PartialOrd for OrderedPlace {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedPlace {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

#[cfg(test)]
#[path = "_tests/xycut__tests.rs"]
mod tests;
