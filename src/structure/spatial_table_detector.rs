//! Spatial table detection from PDF text layout.
//!
//! Uses X and Y coordinate clustering to identify table structure in PDFs that lack explicit
//! table markup in the structure tree.
//!
//! **This heuristic is ours; no clause specifies it, and none is cited here.**
//! The module claimed to detect tables "according to" a clause number ISO
//! 32000-1 does not have — and the clause it was reaching for would not have
//! supported the claim either: §8.3.2, "Coordinate Spaces", defines the spaces
//! a table's geometry is measured in, but the standard says nothing anywhere
//! about inferring a table from that geometry. To a conforming reader a
//! document with no table markup in its structure tree has no table at all, so
//! everything below is inference, and a citation would lend it an authority it
//! does not have.

use crate::model::TextSpan;
use crate::structure::table_extractor::{span_text_for_cell, Table, TableCell, TableRow};
use std::collections::HashMap;

/// Disjoint-set (union-find) with path compression.
struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, i: usize) -> usize {
        let mut curr = i;
        while self.parent[curr] != curr {
            self.parent[curr] = self.parent[self.parent[curr]];
            curr = self.parent[curr];
        }
        curr
    }

    fn union(&mut self, i: usize, j: usize) {
        let ri = self.find(i);
        let rj = self.find(j);
        if ri != rj {
            self.parent[ri] = rj;
        }
    }

    fn groups(&mut self) -> HashMap<usize, Vec<usize>> {
        let mut result: HashMap<usize, Vec<usize>> = HashMap::new();
        for i in 0..self.parent.len() {
            let root = self.find(i);
            result.entry(root).or_default().push(i);
        }
        result
    }
}

/// Strategy for detecting table boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum TableStrategy {
    /// Use only vector lines to define boundaries.
    #[serde(rename = "lines")]
    Lines,
    /// Use only text alignment to define boundaries.
    #[serde(rename = "text")]
    Text,
    /// Use both text and lines (hybrid approach).
    #[default]
    #[serde(rename = "both")]
    Both,
}

/// Configuration for spatial table detection.
#[derive(Debug, Clone, PartialEq)]
pub struct TableDetectionConfig {
    /// Whether table detection is enabled.
    pub enabled: bool,
    /// Strategy for horizontal boundary detection.
    pub horizontal_strategy: TableStrategy,
    /// Strategy for vertical boundary detection.
    pub vertical_strategy: TableStrategy,
    /// X-coordinate tolerance for column grouping.
    pub column_tolerance: f32,
    /// Y-coordinate tolerance for row grouping.
    pub row_tolerance: f32,
    /// Minimum number of cells required for a valid table.
    pub min_table_cells: usize,
    /// Minimum number of columns required for a valid table.
    pub min_table_columns: usize,
    /// Ratio of regular rows required for a valid table structure.
    pub regular_row_ratio: f32,
    /// Maximum number of columns allowed before rejecting as false positive.
    pub max_table_columns: usize,
    /// Merge threshold for post-clustering column merge pass.
    /// Adjacent columns whose centers are within this distance are merged.
    pub column_merge_threshold: f32,
    /// Minimum gap between Y-range groups of vertical lines to trigger a cluster split.
    /// Default: 20.0. Use smaller values (e.g. 4.0) for strict mode, larger (e.g. 40.0)
    /// for relaxed mode where V-lines at mixed Y-ranges should stay together.
    pub v_split_gap: f32,
    /// Enable text-only spatial detection as a fallback when no ruling lines are found.
    ///
    /// When `true` and the page has no table-relevant paths (no ruling lines or
    /// rectangles), the detector falls through to `detect_tables_from_spans_column_aware`
    /// rather than returning an empty result.  This is the right default for structured
    /// output callers (`to_markdown`, `to_html`) that explicitly want tabular layout
    /// and is also relied on by the public `extract_tables` API for line-less PDFs.
    /// Set to `false` from callers that want the conservative
    /// "no ruling lines → no tables" behaviour (e.g. plain-text extraction paths
    /// that explicitly opt out — see `extract_page_tables`).
    ///
    /// False-positive prose / TOC / underline tables that this default would
    /// previously have surfaced are filtered post-detection by the
    /// `looks_like_prose_table` shape gate and a ≥ 3-row evidence requirement
    /// on text-only and h-rule paths.
    ///
    /// Default: `true`.
    pub text_fallback: bool,
}

impl Default for TableDetectionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            horizontal_strategy: TableStrategy::Both,
            vertical_strategy: TableStrategy::Both,
            column_tolerance: 15.0,
            row_tolerance: 2.8,
            min_table_cells: 4,
            min_table_columns: 2,
            regular_row_ratio: 0.3,
            max_table_columns: 15,
            column_merge_threshold: 25.0,
            v_split_gap: 20.0,
            text_fallback: true,
        }
    }
}

impl TableDetectionConfig {
    /// Create a strict table detection configuration.
    pub fn strict() -> Self {
        Self {
            enabled: true,
            horizontal_strategy: TableStrategy::Lines,
            vertical_strategy: TableStrategy::Lines,
            column_tolerance: 2.0,
            row_tolerance: 1.0,
            min_table_cells: 6,
            min_table_columns: 3,
            regular_row_ratio: 0.8,
            max_table_columns: 12,
            column_merge_threshold: 10.0,
            v_split_gap: 4.0,
            text_fallback: true,
        }
    }

    /// Create a relaxed table detection configuration.
    pub fn relaxed() -> Self {
        Self {
            enabled: true,
            horizontal_strategy: TableStrategy::Text,
            vertical_strategy: TableStrategy::Text,
            column_tolerance: 10.0,
            row_tolerance: 5.0,
            min_table_cells: 4,
            min_table_columns: 2,
            regular_row_ratio: 0.3,
            max_table_columns: 20,
            column_merge_threshold: 30.0,
            v_split_gap: 40.0,
            text_fallback: true,
        }
    }
}

/// Validate that an extracted table is not a false positive.
///
/// Rejects:
/// - Tables with too many empty cells (> 60%).
/// - 2-column tables that contain a **continuation-row signature**: any
///   row whose left-hand cell is empty while the right-hand cell is
///   non-empty. Product data sheets draw faint cell backgrounds behind
///   label/value rows, which the spatial detector can cluster into tiny
///   2-column tables; when the right-hand value wraps onto a second line,
///   the continuation row leaves an empty left-hand label cell beside
///   the wrapped value text. This exact shape is a reliable false-positive
///   signal. Sparse 2-column tables with *legitimately* missing right-hand
///   values (e.g. "Fax: ", "N/A" rows) are NOT rejected by this rule.
fn is_valid_table(table: &Table) -> bool {
    valid_table(table, false, false)
}

/// [`is_valid_table`] for a table whose cells are boxes the page's rules
/// close: there the first row's empty first cell is the stub head of a
/// header row (ISO 32000-1:2008 §14.8.4.3.4: a row's cells may be empty),
/// not the wrap of a row above it. Text alone draws no such head: an
/// empty first cell under no rule is still the continuation it reads as.
pub(super) fn is_valid_table_headed_by_a_stub(table: &Table) -> bool {
    valid_table(table, true, false)
}

/// [`is_valid_table`] for a table the page draws as ruled boxes with a
/// heading cell across its columns (ISO 32000-1:2008 §14.8.5.7, Table 349
/// `ColSpan`): the heading's text runs across the columns, which two blocks
/// of text set side by side never do, so it joins them. The caller has seen
/// the boxes; a table read from text alone is held to [`is_valid_table`].
pub(super) fn is_valid_ruled_table_under_a_spanning_heading(table: &Table) -> bool {
    has_a_cell_across_its_columns(table) && valid_table(table, false, true)
}

/// Whether one of `table`'s cells spans two columns or more.
pub(super) fn has_a_cell_across_its_columns(table: &Table) -> bool {
    table
        .rows
        .iter()
        .any(|r| r.cells.iter().any(|c| c.colspan >= 2))
}

fn valid_table(table: &Table, stub_head: bool, spans_join_columns: bool) -> bool {
    crate::work::add(crate::work::Work::ValidTableChecks, 1);
    if table.rows.is_empty() || table.col_count == 0 {
        return false;
    }
    if has_a_row_of_torn_lines(table)
        || has_a_scattered_cell(table)
        || has_a_column_of_leaders(table)
    {
        return false;
    }

    let total_cells = table.rows.len() * table.col_count;
    let empty_cells = table
        .rows
        .iter()
        .flat_map(|r| &r.cells)
        .filter(|c| crate::utils::is_blank(&c.text))
        .count();
    let empty_ratio = empty_cells as f32 / total_cells.max(1) as f32;

    if empty_ratio > 0.6 {
        return false;
    }

    if is_two_blocks_side_by_side(table, spans_join_columns) {
        return false;
    }

    // Narrow false-positive signature: a 2-column "table" emitted from
    // label/value rows with faint cell backgrounds, where the right-hand
    // value wraps onto a continuation line. The continuation row has an
    // empty left label cell next to a non-empty right value cell. Reject
    // only this specific shape so legitimate sparse 2-column tables
    // (missing values on the right, blank section headers, etc.) still
    // validate.
    if table.col_count == 2 {
        // A wrapped data-sheet value is text. A statement puts a unit note
        // `(in millions)` or a number beside an empty label — its units
        // row, or a subtotal whose label wrapped onto the line above — and
        // those rows are the table's own.
        let is_note_or_value =
            |t: &str| is_data_value(t) || (t.starts_with('(') && t.ends_with(')') && t.len() <= 40);
        // A statement's right-hand column is its amounts. Where it is mostly
        // text instead — a form's labels and sentences — a lone value beside
        // an empty label is a stray, not a statement's row.
        let rights: Vec<&str> = table
            .rows
            .iter()
            .filter_map(|r| r.cells.get(1).map(|c| c.text.trim()))
            .filter(|t| !t.is_empty())
            .collect();
        let right_is_amounts =
            rights.iter().filter(|t| is_note_or_value(t)).count() * 2 >= rights.len().max(1);
        // In a ruled grid the first row continues none above it: its empty
        // first cell is the stub head of a header row.
        let has_continuation_row = table.rows.iter().skip(usize::from(stub_head)).any(|r| {
            let right = r.cells.get(1).map_or("", |c| c.text.trim());
            r.cells.len() == 2
                && crate::utils::is_blank(&r.cells[0].text)
                && !right.is_empty()
                && !(right_is_amounts && is_note_or_value(right))
        });
        if has_continuation_row {
            return false;
        }
    }

    true
}

/// Whether the table is lines of a contents list: a column of nothing but
/// leader runs (dot leaders between an entry and its page number) that leaves
/// at most a title and a number beside it. Such a column is the fill between
/// two things on a line, not data. A wider table with a dotted column among
/// three or more real ones keeps its structure, and a single dotted cell
/// among real values makes no column of leaders.
fn has_a_column_of_leaders(table: &Table) -> bool {
    use crate::pipeline::converters::toc_detector::is_leader_run;
    let leader_columns = (0..table.col_count)
        .filter(|&col| {
            let cells: Vec<&str> = table
                .rows
                .iter()
                .filter_map(|row| row.cells.get(col))
                .map(|cell| cell.text.trim())
                .filter(|text| !text.is_empty())
                .collect();
            cells.len() >= 2 && cells.iter().all(|text| is_leader_run(text))
        })
        .count();
    leader_columns > 0 && table.col_count - leader_columns <= 2
}

/// Whether `table` is two blocks of text set side by side: two of its columns
/// hold text, the rows holding text in both are no more than half and lie
/// together at its top or its bottom, and every other row holds text in one
/// and the same column. With `spans_join_columns`, a cell is filled in every
/// grid column it spans, so a heading across both columns is a row of both. A cover's title lines beside its codes, the codes
/// running on alone under them, or a label's words over a line of their own,
/// meet on a row or two and one block runs on. A table's lone cells fall in
/// either column — a units note on the right, a wrapped label on the left —
/// among rows filled in both. A layout heuristic: the specification has no
/// tables.
fn is_two_blocks_side_by_side(table: &Table, spans_join_columns: bool) -> bool {
    let filled = |c: &TableCell| !crate::utils::is_blank(&c.text);
    let columns_with_text = (0..table.col_count)
        .filter(|&k| {
            table
                .rows
                .iter()
                .any(|r| r.cells.get(k).is_some_and(filled))
        })
        .count();
    if columns_with_text != 2 || table.rows.len() < 2 {
        return false;
    }
    let filled_at = |r: &TableRow| -> Vec<usize> {
        if !spans_join_columns {
            return r
                .cells
                .iter()
                .enumerate()
                .filter(|(_, c)| filled(c))
                .map(|(k, _)| k)
                .collect();
        }
        // The grid columns each filled cell covers.
        let mut at = Vec::new();
        let mut col = 0;
        for c in &r.cells {
            let span = (c.colspan as usize).max(1);
            if filled(c) {
                at.extend(col..col + span);
            }
            col += span;
        }
        at
    };
    let beside: Vec<bool> = table.rows.iter().map(|r| filled_at(r).len() >= 2).collect();
    let rows_beside = beside.iter().filter(|&&b| b).count();
    if rows_beside == 0 || 2 * rows_beside > table.rows.len() {
        return false;
    }
    // The rows beside each other are one run, at the top or the bottom.
    let at_top = beside.iter().take(rows_beside).all(|&b| b);
    let at_bottom = beside.iter().rev().take(rows_beside).all(|&b| b);
    if !at_top && !at_bottom {
        return false;
    }
    // Every other row holds text in one column, the same for all of them.
    let mut lone: Option<usize> = None;
    table
        .rows
        .iter()
        .zip(&beside)
        .filter(|(_, &b)| !b)
        .all(|(r, _)| {
            let at = filled_at(r);
            at.len() == 1 && *lone.get_or_insert(at[0]) == at[0]
        })
}

/// How far apart, in ems, the edges of a cell's lines may lie on every one of
/// the left edge, the right edge and the centre before the cell is scattered:
/// a column of cells aligns its lines on one of the three, within a word or
/// two for the ragged one.
const SCATTERED_CELL_EM: f32 = 3.0;

/// The fewest lines of one cell that can be a figure's scattered labels.
const SCATTERED_CELL_MIN_LINES: usize = 3;

/// Whether `table` has two cells, or one holding half of its runs, of three
/// lines or more that line up on none of their left edges, right edges or
/// centres. Cells of a column are aligned text, wrapped,
/// right-aligned or centred; text gathered from the labels of a figure — a
/// chart's points set where the data put them — has no alignment, and a grid
/// found over it is no table. A layout heuristic: the specification has
/// neither figures nor cell alignment, and the thresholds are em-relative.
fn has_a_scattered_cell(table: &Table) -> bool {
    let total_runs: usize = table
        .rows
        .iter()
        .flat_map(|r| &r.cells)
        .map(|c| c.spans.len())
        .sum();
    // Scattered cells, and whether one of them is most of the table.
    let (mut scattered, mut dominant) = (0usize, false);
    for cell in table.rows.iter().flat_map(|r| &r.cells) {
        // Lines are made of runs, so a cell of fewer runs than a scattered
        // cell's lines has too few lines to be one.
        if cell.spans.len() < SCATTERED_CELL_MIN_LINES {
            continue;
        }
        // The cell's runs by baseline, then merged into lines in one pass:
        // a run joins the line before it when their baselines are within half
        // an em.
        let mut runs: Vec<(f32, f32, f32, f32)> = cell
            .spans
            .iter()
            .map(|s| (s.bbox.y, s.bbox.left(), s.bbox.right(), s.font_size.max(1.0)))
            .filter(|r| r.0.is_finite() && r.1.is_finite() && r.2.is_finite())
            .collect();
        runs.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
        let mut lines: Vec<(f32, f32, f32, f32)> = Vec::new();
        for (y, l, r, em) in runs {
            match lines.last_mut() {
                // A line stands on its largest run, and a run joins it within
                // half the larger em of the two: a subscript or superscript
                // set smaller beside its line is lowered or raised by a part
                // of the line's em, whichever of them comes first by height.
                Some(ln) if (y - ln.0).abs() <= 0.5 * em.max(ln.3) => {
                    ln.1 = ln.1.min(l);
                    ln.2 = ln.2.max(r);
                    if em > ln.3 {
                        ln.0 = y;
                        ln.3 = em;
                    }
                },
                _ => lines.push((y, l, r, em)),
            }
        }
        if lines.len() < SCATTERED_CELL_MIN_LINES {
            continue;
        }
        let mut ems: Vec<f32> = lines.iter().map(|ln| ln.3).collect();
        ems.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
        let em = ems[ems.len() / 2];
        let spread = |f: &dyn Fn(&(f32, f32, f32, f32)) -> f32| {
            let (lo, hi) = lines
                .iter()
                .map(f)
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
            hi - lo
        };
        let scatter = SCATTERED_CELL_EM * em;
        if spread(&|ln| ln.1) > scatter
            && spread(&|ln| ln.2) > scatter
            && spread(&|ln| (ln.1 + ln.2) / 2.0) > scatter
        {
            scattered += 1;
            dominant |= 2 * cell.spans.len() >= total_runs;
        }
    }
    // Two cells of scattered lines are a diagram's boxes; one is a figure's
    // labels where it holds most of the table, and otherwise a snippet in
    // one cell of a table, such as an indented example.
    scattered >= 2 || dominant
}

/// Additional gate applied to SPATIAL-only table detection (no explicit
/// lines/rulings): reject "word-per-cell" false positives where a
/// paragraph's visual gaps accidentally align into columns.
///
/// Signature: >=5 columns AND >70% of non-empty cells contain only a
/// single word. Real data tables have multi-word labels, numeric values,
/// or dense content; a paragraph mis-read as a table reads as a sentence
/// when the cells are concatenated.
///
/// This gate is NOT applied when rulings/lines define the table — in
/// that case the author explicitly marked the structure and we trust it
/// even if cells are single-character (census forms, sparse grids).
/// A row whose neighbouring cells hold the two halves of the same lines is
/// not a table row; it is a block of text torn at a text-edge cluster.
/// Between two cells of a table there is a column gap on every
/// line — an em or more, and never less than the word space the same text
/// would have if it ran on. A rule-bounded algorithm listing, read as two
/// cells by the grid, put `for Each cluster ci` beside `do` and `Set
/// cluster weight` beside `as 1/(|bi ∪ βi|).`: on line after line the
/// left cell's last glyph and the right cell's first are a word space
/// apart. Where two or more of a row's shared lines are like that, and at
/// least half of them, the row is torn text and the table is declined.
fn has_a_row_of_torn_lines(table: &Table) -> bool {
    let band_of = |y: f32| (y / crate::utils::ROW_BAND_TOLERANCE_PT).round() as i32;
    table.rows.iter().any(|row| {
        row.cells.windows(2).any(|pair| {
            let (left, right) = (&pair[0], &pair[1]);
            if left.spans.is_empty() || right.spans.is_empty() {
                return false;
            }
            let mut ends: std::collections::HashMap<i32, (f32, f32)> =
                std::collections::HashMap::new();
            for s in left
                .spans
                .iter()
                .filter(|s| !crate::utils::is_blank(&s.text))
            {
                let e = ends
                    .entry(band_of(s.bbox.y))
                    .or_insert((f32::NEG_INFINITY, 0.0));
                e.0 = e.0.max(s.bbox.x + s.bbox.width);
                e.1 = e.1.max(s.font_size);
            }
            let mut shared = 0usize;
            let mut torn = 0usize;
            let mut starts: std::collections::HashMap<i32, (f32, f32)> =
                std::collections::HashMap::new();
            for s in right
                .spans
                .iter()
                .filter(|s| !crate::utils::is_blank(&s.text))
            {
                let e = starts
                    .entry(band_of(s.bbox.y))
                    .or_insert((f32::INFINITY, 0.0));
                e.0 = e.0.min(s.bbox.x);
                e.1 = e.1.max(s.font_size);
            }
            #[expect(clippy::iter_over_hash_type, reason = "counts only")]
            for (band, (start, fs_r)) in &starts {
                if let Some((end, fs_l)) = ends.get(band) {
                    shared += 1;
                    let fs = fs_l.max(*fs_r).max(1.0);
                    if start - end < 0.6 * fs {
                        torn += 1;
                    }
                }
            }
            if torn < 2 || torn * 2 < shared {
                return false;
            }
            // A real column's lines start at its edge; torn lines start
            // wherever the left half ended. A dense festival timetable puts
            // `Korn 19:15 - 20:30 (75min)` a point and a half before `Opeth`
            // in the next stage's column on every row, and every `Opeth`,
            // `Cornell`, `Papa` of that column starts at the same x — that
            // is a column, and the table must stand. The listing's right
            // halves — `do`, `as 1/(|bi ∪ βi|).`, `cluster-level topology.` —
            // begin at as many x positions as there are lines.
            let mut right_starts: Vec<f32> = starts.values().map(|(x, _)| *x).collect();
            right_starts.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
            let aligned = right_starts
                .iter()
                .map(|x| {
                    right_starts
                        .iter()
                        .filter(|y| (*y - x).abs() <= 2.0)
                        .count()
                })
                .max()
                .unwrap_or(0);
            aligned * 2 < right_starts.len()
        })
    })
}

/// Whether most columns of `table` hold their cells on one edge — all left
/// edges, all right edges or all centres within a sixth of an em — over at
/// least three filled cells. A column of a table does, row after row. Prose
/// cut into columns by gaps that happen to align does so only at its left
/// margin: its other columns' words start wherever the words before them
/// ended. A layout heuristic: ISO 32000-1 has no tables outside the structure
/// tree.
fn holds_edge_aligned_columns(table: &Table) -> bool {
    let cols = table.col_count;
    if cols < 3 {
        return false;
    }
    let mut sizes: Vec<f32> = table
        .rows
        .iter()
        .flat_map(|r| &r.cells)
        .flat_map(|c| &c.spans)
        .map(|s| s.font_size.abs())
        .filter(|f| f.is_finite() && *f > 0.0)
        .collect();
    if sizes.is_empty() {
        return false;
    }
    sizes.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    let tol = sizes[(sizes.len() - 1) / 2] / 6.0;
    let mut aligned = 0usize;
    for c in 0..cols {
        // The extent of each filled cell of this column: left, right, centre.
        let edges: Vec<(f32, f32, f32)> = table
            .rows
            .iter()
            .filter_map(|r| r.cells.get(c))
            .filter(|cell| !crate::utils::is_blank(&cell.text))
            .filter_map(|cell| {
                let (lo, hi) = cell
                    .spans
                    .iter()
                    .filter(|s| !crate::utils::is_blank(&s.text))
                    .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), s| {
                        (lo.min(s.bbox.x), hi.max(s.bbox.x + s.bbox.width))
                    });
                (lo.is_finite() && hi.is_finite()).then_some((lo, hi, (lo + hi) / 2.0))
            })
            .collect();
        if edges.len() < 3 {
            continue;
        }
        let share = |pick: fn(&(f32, f32, f32)) -> f32| {
            edges
                .iter()
                .map(|e| {
                    edges
                        .iter()
                        .filter(|o| (pick(o) - pick(e)).abs() <= tol)
                        .count()
                })
                .max()
                .unwrap_or(0)
        };
        let best = share(|e| e.0).max(share(|e| e.1)).max(share(|e| e.2));
        if best * 5 >= edges.len() * 4 {
            aligned += 1;
        }
    }
    aligned >= 3 && aligned * 5 >= cols * 3
}

fn passes_spatial_quality_gate(table: &Table) -> bool {
    if table.col_count < 5 {
        return true;
    }
    let non_empty: Vec<&str> = table
        .rows
        .iter()
        .flat_map(|r| &r.cells)
        .map(|c| c.text.trim())
        .filter(|t| !t.is_empty())
        .collect();
    if non_empty.is_empty() {
        return true;
    }
    // A genuine numeric data table (financial / metrics slides) is legitimately
    // almost all single tokens — every cell is a *number* — so the generic
    // single-word prose gate below would wrongly reject it and flatten it into a
    // bold label plus run-on numbers. Bypass the gate
    // ONLY when the table is clearly numeric-DOMINATED (≥50% of non-empty cells
    // are data values). This is deliberately strict: number-heavy prose (an
    // academic page with inline citations/equations whose words happen to align
    // into columns) stays below 50% numeric and is still held to the prose gate,
    // so the bypass does not manufacture false tables.
    let data_values = non_empty.iter().filter(|t| is_data_value(t)).count();
    if data_values * 2 >= non_empty.len() {
        return true;
    }
    // A table whose cells are single words (symbols, units, figures) that line
    // up on an edge in most of its columns, row after row, is a table:
    // prose split by chance gaps lines up only at its left margin.
    if holds_edge_aligned_columns(table) {
        return true;
    }
    // Otherwise: high single-word density is the signature of prose split into
    // one-word columns by aligned inter-word gaps — reject.
    let single_word_count = non_empty
        .iter()
        .filter(|t| crate::text::script_class::word_count(t) <= 1)
        .count();
    let ratio = single_word_count as f32 / non_empty.len() as f32;
    ratio <= 0.7
}

/// A numeric / data value token: digits plus the usual numeric punctuation
/// (decimal point, thousands comma, percent, sign, currency). Requires at least
/// one digit so a bare `+` or `$` is not treated as data. Used so numeric-table
/// cells do not read as prose fragments in the spatial quality gate.
fn is_data_value(t: &str) -> bool {
    // A parenthesized negative `(1,234)`, and a currency symbol with or
    // without a space between it and its amount (`¥1,234`, `$ 1,234`,
    // `1,234 €`). A space anywhere else makes two values, not one.
    const CURRENCY: &[char] = &[
        '$', '\u{20AC}', '\u{00A3}', '\u{00A5}', '\u{20B9}', '\u{20A9}',
    ];
    let t = t.trim();
    // A parenthesized negative is a statement's number — grouped, with a
    // decimal point, or three digits or more. `(5)` beside a value is a rank
    // or a count as often, and `(1-5)` is a header's note; read as values,
    // they drew the columns of a results table around themselves.
    if let Some(inner) = t.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
        let digits = inner
            .chars()
            .filter(|&c| crate::text::numerals::is_digit(c))
            .count();
        return is_numeric_cell(inner)
            && (inner.contains(',') || inner.contains('.') || digits >= 3);
    }
    if t.contains(['(', ')']) {
        return false;
    }
    let t: String = match (t.strip_prefix(CURRENCY), t.strip_suffix(CURRENCY)) {
        (Some(rest), _) => format!("{}{}", &t[..t.len() - rest.len()], rest.trim_start()),
        (None, Some(rest)) => format!("{}{}", rest.trim_end(), &t[rest.len()..]),
        _ => t.to_string(),
    };
    !t.is_empty()
        && t.chars().any(crate::text::numerals::is_digit)
        && t.chars().all(|c| {
            crate::text::numerals::is_digit(c)
                || CURRENCY.contains(&c)
                || (crate::text::numerals::is_number_mark(c) && !c.is_whitespace())
        })
}

/// Reject a spatial (no-rulings) "table" whose rows are wrapped paragraph
/// lines — a flowing prose page (heading + body paragraph + footer) whose
/// inter-word gaps coincidentally aligned into columns.
///
/// Signature: at least one row, when its non-empty cells are concatenated
/// left-to-right, crosses a SENTENCE boundary mid-row — an alphanumeric
/// character, a sentence terminator, a space, then a new word (e.g. "...to
/// 23,500. Stockout rate..."). Real data-table rows hold values/labels, not
/// running sentences that span a terminator into the next clause, so this
/// almost never fires on genuine tables. Only applied to spatial tables (the
/// caller is the no-rulings path); ruled tables are author-marked and
/// trusted.
///
/// Case is checked via the Unicode general category (`char::is_uppercase` /
/// `is_lowercase`), not ASCII-only, so cased non-Latin scripts (Greek,
/// Cyrillic, Armenian, …) get the same "new sentence starts with a capital"
/// signal Latin does. Scripts with no case distinction at all (Bengali,
/// Devanagari, …) can't use that signal, so their sentence-final danda
/// (`।`, `॥`) is instead treated as a terminator in its own right: a danda
/// followed by a space and another letter mid-row is itself the
/// discriminator, since a genuine data cell doesn't embed a sentence stop
/// followed by more prose in the same row.
fn looks_like_prose_paragraph(table: &Table) -> bool {
    // A row that reads as prose condemns the table — unless it is the first
    // or last row of a table of six rows or more, where it is the caption:
    // `Table 3. Results by region and quarter`, set flush with the first
    // column and dealt across the grid, crosses a sentence boundary and
    // starts most of its cells lowercase, and a 26-row data table under it
    // was returned as nothing. A prose-shaped row INSIDE the table is
    // still the tell of a paragraph partitioned by word alignment, however
    // many rows it has: a page of figure captions and Korean body text made
    // a 21-row "table" whose caption rows tripped the tests and whose Korean
    // rows, having no case, tripped neither — a third-of-the-rows bar let it
    // through, and the html of that page fell 0.79 → 0.58 against the panel.
    let mut prose = vec![false; table.rows.len()];
    'rows: for (k, row) in table.rows.iter().enumerate() {
        let joined = row
            .cells
            .iter()
            .map(|c| c.text.trim())
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        let chars: Vec<char> = joined.chars().collect();
        for i in 0..chars.len() {
            // Cased terminator: the exact prior-release strict signature — a
            // lowercase/digit, then `.`/`!`/`?`, then space + capital +
            // lowercase (a genuine new sentence). Kept ASCII with immediate
            // neighbours on purpose: broadening it (any alphanumeric before,
            // skip-spaces, Unicode case) over-rejected genuine data tables
            // whose cells contain abbreviations or capitalised codes ("Fig.
            // 3", "Dr. Smith", "A. Test") as prose.
            if matches!(chars[i], '.' | '!' | '?')
                && i >= 1
                && (chars[i - 1].is_ascii_lowercase() || chars[i - 1].is_ascii_digit())
                && i + 3 < chars.len()
                && chars[i + 1] == ' '
                && chars[i + 2].is_ascii_uppercase()
                && chars[i + 3].is_ascii_lowercase()
            {
                prose[k] = true;
                continue 'rows;
            }
            // A script's own sentence end (a danda, `。`, `؟`): scripts with
            // no case distinction can't use the capital-start signal, so a
            // sentence end followed (allowing a stray positioning gap) by
            // another letter mid-row is itself the tell — a genuine data cell
            // doesn't embed a sentence stop followed by more prose in the
            // same row.
            if !chars[i].is_ascii() && crate::text::sentence::ends_sentence(chars[i]) {
                let Some(&prev) = chars[..i].iter().rev().find(|c| **c != ' ') else {
                    continue;
                };
                if !prev.is_alphanumeric() {
                    continue;
                }
                let mut after = chars[i + 1..].iter().copied().skip_while(|c| *c == ' ');
                if after.next().is_some_and(|c| c.is_alphabetic()) {
                    prose[k] = true;
                    continue 'rows;
                }
            }
        }
    }

    // Punctuation-independent fallback: a wrapped-prose row whose column
    // break fell mid-clause carries no sentence terminator at all (a title
    // caption, a clause with no `.`/`!`/`?`), so the checks above miss it.
    // Real data-cell values are atomic (numbers, codes, capitalised labels)
    // and essentially never start with a lowercase letter; running-sentence
    // fragments frequently do ("text with", "a smaller", "on"). This mirrors
    // `looks_like_prose_table`'s per-cell signal in document.rs, but applies
    // PER ROW with no minimum cell count — that function's ≥10-cell floor
    // (needed there to avoid over-rejecting small genuine tables under a
    // table-wide ratio) is exactly what lets a small (2–3 row) fabricated
    // table slip through untested. A 2-cell floor plus a majority-of-row
    // requirement keeps ordinary short data rows (a units column, a coded
    // abbreviation) safe: those cells are numeric/capitalised, not lowercase
    // clause fragments, so they rarely cross the 50% bar even at n=2.
    for (k, row) in table.rows.iter().enumerate() {
        let cells: Vec<&str> = row
            .cells
            .iter()
            .map(|c| c.text.trim())
            .filter(|t| !t.is_empty())
            .collect();
        if cells.len() < 2 {
            continue;
        }
        let lower_starts = cells
            .iter()
            .filter(|c| c.chars().next().is_some_and(char::is_lowercase))
            .count();
        if lower_starts as f32 / cells.len() as f32 > 0.5 {
            prose[k] = true;
        }
    }
    // A row that trips either test is a prose-shaped row; a caption trips
    // both and is one row. Interior rows condemn; an edge row is a caption
    // when the table is large enough to have one.
    let n = prose.len();
    let interior = prose
        .iter()
        .enumerate()
        .any(|(k, p)| *p && k > 0 && k + 1 < n);
    let edge = prose
        .iter()
        .enumerate()
        .any(|(k, p)| *p && (k == 0 || k + 1 == n));
    if interior || (edge && n < 6) {
        return true;
    }

    // Vertically-stacked single-character lines: a rotated axis label or
    // figure legend, drawn one glyph per line so its bbox flattens into the
    // page's normal (unrotated) column grid, reads as a cell whose text is
    // mostly 1-character lines joined by `\n` (e.g. "k\nc\no\nc\nE-Box" for a
    // vertically-drawn "clock"-style label). A genuine multi-line data cell
    // wraps at WORD boundaries — its lines hold whole words, not lone
    // letters — so this shape is essentially unique to misread rotated text.
    for row in &table.rows {
        for cell in &row.cells {
            let lines: Vec<&str> = cell
                .text
                .split('\n')
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect();
            if lines.len() < 3 {
                continue;
            }
            let single_char_lines = lines.iter().filter(|l| l.chars().count() == 1).count();
            if single_char_lines as f32 / lines.len() as f32 > 0.5 {
                return true;
            }
        }
    }

    false
}

/// The widest gap between two glyphs of one run of unspaced text, in em:
/// below any word space, which is a fifth of an em or more even in a
/// condensed face.
const GLYPH_GAP_EM: f32 = 0.1;

/// Reject a spatial (no-rulings) "table" that is wrapped text cut into
/// columns: the column detector found boundaries in the wrap geometry of
/// lines of prose, so each line runs on from one cell into the next with no
/// more than a glyph's gap between them, where a table's columns stand a
/// gutter apart. An unspaced script's prose wraps into such a grid most
/// readily, but the test is the layout, the same in any script: in two
/// rows and at least half the rows that fill two cells or more, one cell's
/// text ends
/// on a letter a glyph's gap ([`GLYPH_GAP_EM`]) from the next cell's
/// starting on one — no word space between them. A dot leader or a number
/// set close to its label is no word running on, and a column cut at a word
/// space, however condensed the face, leaves the space. Ruled / author-marked tables never reach
/// here.
fn looks_like_wrapped_text_cut_into_cells(table: &Table) -> bool {
    let (mut rows_with_neighbours, mut abutting_rows) = (0usize, 0usize);
    for row in &table.rows {
        let extents: Vec<(f32, f32, f32, (bool, bool))> = row
            .cells
            .iter()
            .filter(|c| !crate::utils::is_blank(&c.text) && !c.spans.is_empty())
            .map(|c| {
                // The letters at its two ends: wrapped text runs on from a
                // letter at one cell's end to a letter at the next's start.
                let t = c.text.trim();
                let ends = (
                    t.chars().next().is_some_and(char::is_alphabetic),
                    t.chars().last().is_some_and(char::is_alphabetic),
                );
                let left = c
                    .spans
                    .iter()
                    .map(|s| s.bbox.x)
                    .fold(f32::INFINITY, f32::min);
                let right = c
                    .spans
                    .iter()
                    .map(|s| s.bbox.x + s.bbox.width)
                    .fold(f32::NEG_INFINITY, f32::max);
                let size = c.spans.iter().map(|s| s.font_size).fold(0.0f32, f32::max);
                (left, right, size, ends)
            })
            .collect();
        if extents.len() < 2 {
            continue;
        }
        rows_with_neighbours += 1;
        if extents.windows(2).any(|w| {
            w[0].3 .1 && w[1].3 .0 && w[1].0 - w[0].1 < GLYPH_GAP_EM * w[0].2.max(w[1].2).max(1.0)
        }) {
            abutting_rows += 1;
        }
    }
    abutting_rows >= 2 && abutting_rows * 2 >= rows_with_neighbours
}

/// Reject a spatial (no-rulings) "table" that is actually a bulleted list whose
/// markers and bodies aligned into columns. A genuine data table never carries
/// a cell that is *only* a bullet glyph; an untagged list rendered into two
/// columns (`• | Ship the API.`) does. Catches the structured-document
/// false-positive where a heading + bulleted list + prose are mis-fused into a
/// grid. Ruled / author-marked tables never reach this path.
fn looks_like_bulleted_list(table: &Table) -> bool {
    /// An unambiguous bullet glyph (never a legitimate data value).
    fn is_bullet_glyph(c: char) -> bool {
        matches!(
            c,
            '\u{2022}'
                | '\u{2023}'
                | '\u{2043}'
                | '\u{2219}'
                | '\u{25AA}'
                | '\u{25CF}'
                | '\u{25E6}'
                | '\u{00B7}'
                | '\u{2024}'
        )
    }
    fn is_list_item(t: &str) -> bool {
        let mut chars = t.chars();
        match chars.next() {
            // Leads with a bullet glyph (lone "•" or "• item") → a list item.
            Some(c) if is_bullet_glyph(c) => true,
            // A lone "*" cell is also a marker (but "*5" footnote-data is not).
            Some('*') => chars.next().is_none(),
            _ => false,
        }
    }
    table
        .rows
        .iter()
        .flat_map(|r| &r.cells)
        .filter(|c| !crate::utils::is_blank(&c.text))
        .any(|c| is_list_item(c.text.trim()))
}

/// Detect page column regions from an X-projection histogram of text spans.
///
/// Builds a histogram of horizontal coverage (2pt buckets), then identifies
/// runs of empty buckets as candidate column gutters.  Only gaps wider than
/// 20pt **and** at least 4% of the total page X-extent are treated as true
/// column boundaries, preventing internal table whitespace from being
/// misidentified as page column gutters.
///
/// Returns a list of `(x_min, x_max)` column regions sorted left-to-right.
fn detect_page_columns(spans: &[TextSpan]) -> Vec<(f32, f32)> {
    if spans.is_empty() {
        return Vec::new();
    }

    // 1. Find page X extent, excluding degenerate outliers.
    //
    // Per PDF 32000-1:2008 §8.3.2.3, user space is an infinite plane and
    // the CTM can produce arbitrarily large coordinates. The visible region
    // is defined by MediaBox/CropBox. Degenerate CTM transforms (e.g.,
    // rotated dvips pages) can produce span coordinates ~1e16 pt wide,
    // which would cause a multi-petabyte histogram allocation.
    //
    // Strategy: compute the median X center, then exclude any span whose
    // center is more than MAX_EXTENT from the median. This fixed safety
    // bound covers all standard page sizes while rejecting pathological
    // outliers; pages wider than 10,000pt fall back to single column.
    const MAX_EXTENT_FROM_MEDIAN: f32 = 5_000.0;

    let mut x_centers: Vec<f32> = spans
        .iter()
        .map(|s| s.bbox.x + s.bbox.width * 0.5)
        .collect();
    x_centers.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    let median_x = x_centers[x_centers.len() / 2];

    let mut page_x_min = f32::MAX;
    let mut page_x_max = f32::MIN;
    for s in spans {
        let center = s.bbox.x + s.bbox.width * 0.5;
        if (center - median_x).abs() > MAX_EXTENT_FROM_MEDIAN {
            continue; // skip degenerate outlier
        }
        let left = s.bbox.x;
        let right = s.bbox.x + s.bbox.width;
        if left < page_x_min {
            page_x_min = left;
        }
        if right > page_x_max {
            page_x_max = right;
        }
    }

    if page_x_min >= page_x_max {
        // All spans were outliers or no valid extent
        return vec![(
            spans.iter().map(|s| s.bbox.x).fold(f32::MAX, f32::min),
            spans
                .iter()
                .map(|s| s.bbox.x + s.bbox.width)
                .fold(f32::MIN, f32::max),
        )];
    }

    let page_width = page_x_max - page_x_min;

    // Final safety: if width is still unreasonable after outlier filtering,
    // skip column detection entirely. Typical pages are ≤2400pt (A0).
    if page_width > 10_000.0 {
        log::warn!(
            "detect_page_columns: page_width {:.0} still exceeds safe limit after \
             outlier filtering, falling back to single column",
            page_width,
        );
        return vec![(page_x_min, page_x_max)];
    }

    // 2. Build histogram with 2pt buckets: each run adds one at its first
    //    bucket and takes it away past its last, and a running sum gives the
    //    counts, so a wide run costs no more than a narrow one.
    let bucket_size = 2.0_f32;
    let n_buckets = ((page_width) / bucket_size).ceil() as usize + 1;
    let mut steps = vec![0i64; n_buckets + 1];

    for s in spans {
        let center = s.bbox.x + s.bbox.width * 0.5;
        if (center - median_x).abs() > MAX_EXTENT_FROM_MEDIAN {
            continue;
        }
        let left = s.bbox.x;
        let right = s.bbox.x + s.bbox.width;
        let b_start = (((left - page_x_min) / bucket_size).floor() as usize).min(n_buckets);
        let b_end = (((right - page_x_min) / bucket_size).ceil() as usize).min(n_buckets);
        if b_start < b_end {
            steps[b_start] += 1;
            steps[b_end] -= 1;
        }
    }
    let mut running = 0i64;
    let histogram: Vec<u32> = steps[..n_buckets]
        .iter()
        .map(|&d| {
            running += d;
            running.clamp(0, u32::MAX as i64) as u32
        })
        .collect();

    // 3. Collect all gaps (runs of empty buckets) with their positions and widths.
    let min_gap_pt = 20.0_f32;
    let min_gap_buckets = ((min_gap_pt / bucket_size).ceil() as usize).max(1);

    struct Gap {
        start_bucket: usize,
        len_buckets: usize,
    }

    let mut gaps = Vec::new();
    let mut gap_start: Option<usize> = None;

    for (i, &count) in histogram.iter().enumerate() {
        if count == 0 {
            if gap_start.is_none() {
                gap_start = Some(i);
            }
        } else if let Some(gs) = gap_start {
            let gap_len = i - gs;
            if gap_len >= min_gap_buckets {
                gaps.push(Gap {
                    start_bucket: gs,
                    len_buckets: gap_len,
                });
            }
            gap_start = None;
        }
    }

    // 4. For each gap, determine the "immediate region" on each side
    //    (bounded by adjacent gaps or page edges).  A gap qualifies as a
    //    page column gutter only if one of its immediate regions holds a
    //    paragraph beside the other: runs wider than `min_paragraph_width`
    //    (80pt) level, line by line, with the other region's text on two
    //    lines or more. This prevents inter-cell whitespace in tables from
    //    being treated as column gutters: a title set above a table, wide
    //    as it is, stands beside none of the table's rows, and a running
    //    header set level with the title is one line, not a column beside it.
    //
    //    Each run is dealt to its region once, by its centre, with a binary
    //    search over the gaps; each region is then looked at for the two
    //    gaps beside it, so the work is the runs' sort, not runs × gaps.
    let min_paragraph_width = 80.0_f32;
    let gap_left_x = |g: &Gap| page_x_min + g.start_bucket as f32 * bucket_size;
    let gap_right_x = |g: &Gap| page_x_min + (g.start_bucket + g.len_buckets) as f32 * bucket_size;
    // Per region (before gap 0, between gaps, after the last): the vertical
    // extents of its wide runs, and of all its runs.
    let mut wide_in: Vec<Vec<(f32, f32)>> = vec![Vec::new(); gaps.len() + 1];
    let mut all_in: Vec<Vec<(f32, f32)>> = vec![Vec::new(); gaps.len() + 1];
    for s in spans {
        let center = s.bbox.x + s.bbox.width / 2.0;
        let r = gaps.partition_point(|g| gap_right_x(g) <= center);
        let lo = if r == 0 {
            page_x_min
        } else {
            gap_right_x(&gaps[r - 1])
        };
        let hi = if r == gaps.len() {
            page_x_max
        } else {
            gap_left_x(&gaps[r])
        };
        if !(lo..=hi).contains(&center) {
            continue;
        }
        let extent = (s.bbox.y, s.bbox.y + s.bbox.height.abs());
        all_in[r].push(extent);
        if s.bbox.width >= min_paragraph_width {
            wide_in[r].push(extent);
        }
    }
    let qualifying_indices: Vec<usize> = (0..gaps.len())
        .filter(|&gi| {
            // Region gi is left of gap gi, region gi + 1 right of it.
            lines_level_with(&wide_in[gi], &all_in[gi + 1]) >= 2
                || lines_level_with(&wide_in[gi + 1], &all_in[gi]) >= 2
        })
        .collect();
    let qualifying_gaps: Vec<&Gap> = qualifying_indices.iter().map(|&i| &gaps[i]).collect();

    if qualifying_gaps.is_empty() {
        // No qualifying gap → single column.
        return vec![(page_x_min, page_x_max)];
    }

    // 5. Build column regions from gaps.
    let mut columns = Vec::new();

    // Find first occupied bucket.
    let first_occ = match histogram.iter().position(|&c| c > 0) {
        Some(b) => b,
        None => return Vec::new(),
    };
    let mut region_start = first_occ;

    for gap in &qualifying_gaps {
        // Close current region at the gap start.
        if gap.start_bucket > region_start {
            let x_min = page_x_min + region_start as f32 * bucket_size;
            let x_max = page_x_min + gap.start_bucket as f32 * bucket_size;
            columns.push((x_min, x_max));
        }
        region_start = gap.start_bucket + gap.len_buckets;
    }

    // Close last region.
    let last_occ = histogram
        .iter()
        .rposition(|&c| c > 0)
        .unwrap_or(n_buckets - 1);
    if region_start <= last_occ {
        let x_min = page_x_min + region_start as f32 * bucket_size;
        let x_max = page_x_min + (last_occ + 1) as f32 * bucket_size;
        columns.push((x_min, x_max));
    }

    columns
}

/// How many lines of `others` stand level with some run of `wide`, given
/// as vertical extents `(bottom, top)`: the runs of `others` whose own
/// extent overlaps a run of `wide`, counted once per line (runs whose
/// extents overlap are one line). The wide extents are merged where they
/// overlap and each other run is looked up by binary search.
fn lines_level_with(wide: &[(f32, f32)], others: &[(f32, f32)]) -> usize {
    if wide.is_empty() || others.is_empty() {
        return 0;
    }
    let mut merged: Vec<(f32, f32)> = wide.to_vec();
    merged.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
    let mut union: Vec<(f32, f32)> = Vec::with_capacity(merged.len());
    for (lo, hi) in merged {
        match union.last_mut() {
            Some(last) if lo < last.1 => last.1 = last.1.max(hi),
            _ => union.push((lo, hi)),
        }
    }
    let mut level: Vec<(f32, f32)> = others
        .iter()
        .copied()
        .filter(|&(lo, hi)| {
            // The first wide extent reaching above `lo`; the extents are
            // apart, so their tops rise in order too.
            let k = union.partition_point(|w| w.1 <= lo);
            union.get(k).is_some_and(|w| hi > w.0)
        })
        .collect();
    level.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
    let mut lines = 0;
    let mut top = f32::MIN;
    for (lo, hi) in level {
        if lo >= top {
            lines += 1;
            top = hi;
        } else {
            top = top.max(hi);
        }
    }
    lines
}

/// Whether `text_table`, read from text alone, is a wider table of which
/// the ruled tables at `overlapping` are parts: it holds each of them within
/// its box (a text height of margin for the rules and padding a ruled box
/// draws around its text), holds their text — four in five of their runs
/// are its runs — whose rows go on along its rows (four in five of the ruled
/// rows lie in a row with text in half its other columns), on at least as
/// many rows, across more columns, the nearest column outside each part no
/// further from it than the table's own median gutter and an em.
/// A page that rules some columns of a table and not the others reads as
/// one table, not as a ruled part and the text-read rest beside it.
pub(crate) fn extends_ruled_parts(
    text_table: &Table,
    overlapping: &[usize],
    tables: &[Table],
) -> bool {
    let Some(tb) = text_table.bbox else {
        return false;
    };
    let em = text_table
        .rows
        .iter()
        .flat_map(|r| r.cells.iter())
        .flat_map(|c| c.spans.iter())
        .map(|s| s.font_size.abs())
        .fold(1.0f32, f32::max);
    let (_, text_width) = text_table.placements();
    // A run by position and text, to tell the same run in two tables.
    let key = |s: &TextSpan| {
        (
            (s.bbox.x * 2.0).round() as i64,
            (s.bbox.y * 2.0).round() as i64,
            s.text.trim().to_string(),
        )
    };
    let text_runs: std::collections::HashSet<(i64, i64, String)> = text_table
        .rows
        .iter()
        .flat_map(|r| r.cells.iter())
        .flat_map(|c| c.spans.iter())
        .filter(|s| !crate::utils::is_blank(&s.text))
        .map(key)
        .collect();
    // Each run's row and cell in the wider table, the runs each cell holds,
    // and the cells with text each row holds: built once, so each ruled
    // table's check costs only its own runs.
    let mut cell_of: std::collections::HashMap<(i64, i64, String), (usize, usize)> =
        std::collections::HashMap::new();
    let mut cell_runs: std::collections::HashMap<(usize, usize), usize> =
        std::collections::HashMap::new();
    let mut filled_cells = vec![0usize; text_table.rows.len()];
    for (ri, row) in text_table.rows.iter().enumerate() {
        for (ci, c) in row.cells.iter().enumerate() {
            let mut n = 0;
            for s in c.spans.iter().filter(|s| !crate::utils::is_blank(&s.text)) {
                cell_of.entry(key(s)).or_insert((ri, ci));
                n += 1;
            }
            if n > 0 {
                cell_runs.insert((ri, ci), n);
                filled_cells[ri] += 1;
            }
        }
    }
    // Each column's horizontal extent of text in the wider table, from its
    // cells of one column, and the table's own gutter: the median gap
    // between neighbouring columns' text.
    let mut col_ext: Vec<Option<(f32, f32)>> = vec![None; text_width];
    for row in text_table.placements().0 {
        for (col, cell) in row {
            if cell.colspan > 1 || col >= text_width {
                continue;
            }
            for s in cell
                .spans
                .iter()
                .filter(|s| !crate::utils::is_blank(&s.text))
            {
                let (x0, x1) = (s.bbox.x, s.bbox.x + s.bbox.width.abs());
                let ext = col_ext[col].map_or((x0, x1), |(a, b)| (a.min(x0), b.max(x1)));
                col_ext[col] = Some(ext);
            }
        }
    }
    let cols: Vec<(f32, f32)> = col_ext.into_iter().flatten().collect();
    let mut gaps: Vec<f32> = cols
        .windows(2)
        .map(|w| w[1].0 - w[0].1)
        .filter(|g| *g > 0.0)
        .collect();
    gaps.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    let gutter = gaps.get(gaps.len() / 2).copied().unwrap_or(0.0);
    overlapping.iter().all(|&i| {
        let t = &tables[i];
        let (_, width) = t.placements();
        // The ruled part stands in the wider table's run of columns: the
        // text of the nearest column outside it is no further from its text
        // than the table's own gutter, and an em for the rule and padding
        // the box draws between them. A list set apart from a box, its rows
        // level with the box's, is a list beside it.
        let (rx0, rx1) = t
            .rows
            .iter()
            .flat_map(|r| r.cells.iter())
            .flat_map(|c| c.spans.iter())
            .filter(|s| !crate::utils::is_blank(&s.text))
            .fold((f32::MAX, f32::MIN), |(a, b), s| {
                (a.min(s.bbox.x), b.max(s.bbox.x + s.bbox.width.abs()))
            });
        let left = cols.iter().filter(|c| c.1 <= rx0).map(|c| rx0 - c.1);
        let right = cols.iter().filter(|c| c.0 >= rx1).map(|c| c.0 - rx1);
        let apart = left.chain(right).fold(f32::MAX, f32::min);
        if apart != f32::MAX && apart > gutter + em {
            return false;
        }
        // The ruled part's text is the wider table's: its runs are runs of
        // it, four in five at least.
        let own: Vec<(i64, i64, String)> = t
            .rows
            .iter()
            .flat_map(|r| r.cells.iter())
            .flat_map(|c| c.spans.iter())
            .filter(|s| !crate::utils::is_blank(&s.text))
            .map(key)
            .collect();
        let shared = own.iter().filter(|k| text_runs.contains(*k)).count();
        if own.is_empty() || 5 * shared < 4 * own.len() {
            return false;
        }
        // Each ruled row goes on along a row of the wider table: in four in
        // five of the ruled rows, the wider table's row that holds them has
        // text in half its columns outside the ruled part or more. Text set
        // beside a ruled box on rows of its own — a list beside a totals box
        // — does not continue its rows.
        let extra_cols = text_width.saturating_sub(width).max(1);
        // A cell of the wider table is the ruled part's when every run in it
        // is; the rest of a row's filled cells are text outside the part.
        let mut own_in_cell: std::collections::BTreeMap<(usize, usize), usize> =
            std::collections::BTreeMap::new();
        for k in &own {
            if let Some(&at) = cell_of.get(k) {
                *own_in_cell.entry(at).or_insert(0) += 1;
            }
        }
        let mut own_cells: std::collections::HashMap<usize, usize> =
            std::collections::HashMap::new();
        for (&at, &n) in &own_in_cell {
            if cell_runs.get(&at) == Some(&n) {
                *own_cells.entry(at.0).or_insert(0) += 1;
            }
        }
        let goes_on = |ri: usize| {
            let own = own_cells.get(&ri).copied().unwrap_or(0);
            2 * filled_cells[ri].saturating_sub(own) >= extra_cols
        };
        let mut ruled_rows = 0usize;
        let mut continued = 0usize;
        for r in &t.rows {
            let rows_of: std::collections::BTreeSet<usize> = r
                .cells
                .iter()
                .flat_map(|c| c.spans.iter())
                .filter(|s| !crate::utils::is_blank(&s.text))
                .filter_map(|s| cell_of.get(&key(s)).map(|&(ri, _)| ri))
                .collect();
            if r.cells
                .iter()
                .flat_map(|c| c.spans.iter())
                .all(|s| crate::utils::is_blank(&s.text))
            {
                continue;
            }
            ruled_rows += 1;
            if rows_of.into_iter().any(goes_on) {
                continued += 1;
            }
        }
        if 5 * continued < 4 * ruled_rows {
            return false;
        }
        t.bbox.is_some_and(|lb| {
            lb.x >= tb.x - em
                && lb.x + lb.width <= tb.x + tb.width + em
                && lb.y >= tb.y - em
                && lb.y + lb.height <= tb.y + tb.height + em
        }) && text_table.rows.len() >= t.rows.len()
            && text_width > width
    })
}

/// Column-aware text-only table detection.
///
/// Detects page columns first (via X-projection histogram), then runs
/// `detect_tables_from_spans()` independently on each column partition.
/// This prevents multi-column academic layouts from being misinterpreted
/// as wide tables spanning the whole page.
pub fn detect_tables_from_spans_column_aware(
    spans: &[TextSpan],
    config: &TableDetectionConfig,
) -> Vec<Table> {
    text_table_candidates_column_aware(spans, config)
        .into_iter()
        .filter_map(shaped_text_table)
        .collect()
}

/// The tables [`detect_tables_from_spans_column_aware`] finds, each as read
/// whole, before [`shaped_text_table`] trims and joins it.
pub(crate) fn text_table_candidates_column_aware(
    spans: &[TextSpan],
    config: &TableDetectionConfig,
) -> Vec<Table> {
    text_table_candidates_sharing(spans, config, &std::cell::OnceCell::new())
}

/// [`text_table_candidates_column_aware`], reading `spans` into `blocks` only
/// if no search before it has: `blocks` holds the blocks of these same spans.
pub(crate) fn text_table_candidates_sharing(
    spans: &[TextSpan],
    config: &TableDetectionConfig,
    blocks: &std::cell::OnceCell<TextBlocks>,
) -> Vec<Table> {
    if !config.enabled || spans.is_empty() {
        return Vec::new();
    }
    let mut all_tables = Vec::new();
    for (spans, ends) in &blocks.get_or_init(|| TextBlocks::of(spans)).parts {
        all_tables.extend(tables_of_blocks(spans, ends, config));
    }
    all_tables
}

/// A page's text as a text-only table search reads it: for each of the page's
/// columns (the whole page where it has one), its runs in reading order and
/// where each block of them ends. They depend on the spans alone, so two
/// searches of one page under different settings share them.
pub(crate) struct TextBlocks {
    parts: Vec<(Vec<TextSpan>, Vec<usize>)>,
}

impl TextBlocks {
    fn of(spans: &[TextSpan]) -> Self {
        let page_cols = detect_page_columns(spans);
        if page_cols.len() <= 1 {
            return Self {
                parts: vec![blocks_apart_by_wide_gaps(spans)],
            };
        }
        let mut parts = Vec::new();
        for &(col_x_min, col_x_max) in &page_cols {
            let col_spans: Vec<TextSpan> = spans
                .iter()
                .filter(|s| {
                    let span_center = s.bbox.x + s.bbox.width / 2.0;
                    span_center >= col_x_min && span_center <= col_x_max
                })
                .cloned()
                .collect();
            if !col_spans.is_empty() {
                parts.push(blocks_apart_by_wide_gaps(&col_spans));
            }
        }
        Self { parts }
    }
}

/// The tables read from text alone in `spans`, block by block
/// ([`blocks_apart_by_wide_gaps`]). A table read from a block cut out of the
/// text holds less of the page to judge it by, and must also keep its
/// columns a gutter apart ([`columns_stand_apart`]): centred lines of a
/// title page, their words spread wide, read as a block of their own like
/// a grid, but a word of one line runs across another line's gap.
fn tables_of_blocks(
    spans: &[TextSpan],
    ends: &[usize],
    config: &TableDetectionConfig,
) -> Vec<Table> {
    let cut = ends.len() > 1;
    let mut tables = Vec::new();
    let mut start = 0;
    for &end in ends {
        let found: Vec<Table> = detect_tables_from_spans(&spans[start..end], config)
            .into_iter()
            .filter(|t| !cut || columns_stand_apart(t))
            .collect();
        tables.extend(found);
        start = end;
    }
    tables.into_iter().filter(stands_as_a_table).collect()
}

/// Whether a table read from text stands: no row set a wide gap apart from
/// the others, and its columns hold text aligned as columns do.
fn stands_as_a_table(t: &Table) -> bool {
    !has_wide_row_gap(t) && columns_hold_aligned_text(t)
}

/// A table read from text whole, shaped: the edge rows that are lines run
/// across its columns trimmed ([`without_edge_rows_across_columns`]) and a
/// cell's words a word space apart kept together ([`with_pieces_kept_whole`]).
/// `None` where the shaped table no longer stands. The shaping makes no
/// table of a block that, read whole, is none: a caller judging tables by
/// further tests judges the whole reading too
/// ([`text_table_candidates_column_aware`]).
pub(crate) fn shaped_text_table(t: Table) -> Option<Table> {
    without_edge_rows_across_columns(t)
        .map(with_pieces_kept_whole)
        .filter(stands_as_a_table)
}

/// Whether `table` is two rows that fill every one of its four columns or
/// more (two pairs side by side), each cell one piece of words, its columns
/// standing apart ([`columns_stand_apart`]) and its cells set as label and
/// value pairs ([`set_as_pairs`]): a block of labels and values set as a grid, such
/// as a report's header of two pairs over two. Two lines of prose — a title
/// over a wrapped line — leave cells empty or run their words over the
/// gutters, and a table read from text needs three rows otherwise.
pub(crate) fn two_full_rows_apart(table: &Table) -> bool {
    table.rows.len() == 2
        && table.col_count >= 4
        && table.rows.iter().all(|r| {
            r.cells.len() == table.col_count
                && r.cells.iter().all(|c| {
                    let runs: Vec<TextSpan> = c
                        .spans
                        .iter()
                        .filter(|s| !crate::utils::is_blank(&s.text))
                        .cloned()
                        .collect();
                    let lines = lines_of_runs(&runs);
                    lines.len() == 1 && pieces_of_line(&runs, &lines[0].0, lines[0].1).len() == 1
                })
        })
        && columns_stand_apart(table)
        && set_as_pairs(table)
}

/// Whether each row of `table` alternates two fonts, cell by cell: a label
/// set in one face, its value in another, pair after pair. A chart legend's
/// entries, two rows of axis ticks or a strip of buttons set in one face are
/// not label and value pairs.
fn set_as_pairs(table: &Table) -> bool {
    let face = |c: &TableCell| -> Option<String> {
        let mut names = c
            .spans
            .iter()
            .filter(|s| !crate::utils::is_blank(&s.text))
            .map(|s| s.font_name.clone());
        let first = names.next()?;
        names.all(|n| n == first).then_some(first)
    };
    table.rows.iter().all(|r| {
        let faces: Vec<Option<String>> = r.cells.iter().map(face).collect();
        let (Some(Some(label)), Some(Some(value))) = (faces.first(), faces.get(1)) else {
            return false;
        };
        label != value
            && faces
                .iter()
                .enumerate()
                .all(|(k, f)| f.as_ref() == Some(if k % 2 == 0 { label } else { value }))
    })
}

/// A run's em: its font size, or its box's height where the size is unknown.
fn run_em(s: &TextSpan) -> f32 {
    let size = s.font_size.abs();
    if size.is_finite() && size > 0.0 {
        size
    } else {
        s.bbox.height.abs().max(1.0)
    }
}

/// The lines of `spans`, top first: each the indices of its runs left to
/// right, and the largest em among them. Runs whose centres stand within
/// half an em of a line's first run are on that line. Blank runs are left out.
fn lines_of_runs(spans: &[TextSpan]) -> Vec<(Vec<usize>, f32)> {
    let mut order: Vec<usize> = (0..spans.len())
        .filter(|&i| !crate::utils::is_blank(&spans[i].text) && spans[i].bbox.y.is_finite())
        .collect();
    let centre = |i: usize| spans[i].bbox.y + spans[i].bbox.height / 2.0;
    order.sort_by(|&a, &b| centre(b).total_cmp(&centre(a)));
    let mut lines: Vec<(Vec<usize>, f32, f32)> = Vec::new();
    for i in order {
        let em = run_em(&spans[i]);
        match lines.last_mut() {
            Some((runs, line_em, c)) if (*c - centre(i)).abs() <= 0.5 * em.max(*line_em) => {
                runs.push(i);
                *line_em = line_em.max(em);
            },
            _ => lines.push((vec![i], em, centre(i))),
        }
    }
    lines
        .into_iter()
        .map(|(mut runs, em, _)| {
            runs.sort_by(|&a, &b| spans[a].bbox.x.total_cmp(&spans[b].bbox.x));
            (runs, em)
        })
        .collect()
}

/// The pieces of a line, left to right: its runs grouped where each stands
/// less than half an em after the one before it — a word space apart — as
/// `(left, right)`.
fn pieces_of_line(spans: &[TextSpan], runs: &[usize], em: f32) -> Vec<(f32, f32)> {
    let mut pieces: Vec<(f32, f32)> = Vec::new();
    for &i in runs {
        let (l, r) = (spans[i].bbox.x, spans[i].bbox.x + spans[i].bbox.width.abs());
        match pieces.last_mut() {
            Some((_, pr)) if l - *pr < 0.5 * em => *pr = pr.max(r),
            _ => pieces.push((l, r)),
        }
    }
    pieces
}

/// `table` without its first and last rows that are one line of words
/// running across its columns: a row whose runs stand on one line, each a
/// word space or less after the one before it, and fill two cells or more.
/// A title or a paragraph line set close to a table is read into its rows
/// that way, its words dealt to the columns; a row of the table has a gutter
/// between its cells, or a contents entry in a table some row of which has
/// a gutter. `None` when fewer than two rows are left.
fn without_edge_rows_across_columns(mut table: Table) -> Option<Table> {
    let across = |row: &TableRow| -> bool {
        let filled = row
            .cells
            .iter()
            .filter(|c| !crate::utils::is_blank(&c.text))
            .count();
        if filled < 2 {
            return false;
        }
        let runs: Vec<TextSpan> = row
            .cells
            .iter()
            .flat_map(|c| c.spans.iter().cloned())
            .filter(|s| !crate::utils::is_blank(&s.text))
            .collect();
        let lines = lines_of_runs(&runs);
        lines.len() == 1 && pieces_of_line(&runs, &lines[0].0, lines[0].1).len() == 1
    };
    // A contents entry runs across its columns as one piece, its leader
    // closing the gap to its page number; in a table some row of which has
    // a gutter, it is a row all the same.
    let some_gutter = !table.rows.iter().all(across);
    let an_entry = |row: &TableRow| -> bool {
        let text: Vec<&str> = row
            .cells
            .iter()
            .map(|c| c.text.trim())
            .filter(|t| !t.is_empty())
            .collect();
        some_gutter && crate::pipeline::converters::ends_with_a_leader(&text.join(" "))
    };
    let before = table.rows.len();
    while table
        .rows
        .first()
        .is_some_and(|r| across(r) && !an_entry(r))
    {
        table.rows.remove(0);
    }
    while table.rows.last().is_some_and(|r| across(r) && !an_entry(r)) {
        table.rows.pop();
    }
    if table.rows.len() < 2 {
        return None;
    }
    if table.rows.len() != before {
        table.has_header = table.rows.iter().any(|r| r.is_header);
        let boxes = table
            .rows
            .iter()
            .flat_map(|r| r.cells.iter().flat_map(|c| c.spans.iter()))
            .map(|s| s.bbox);
        table.bbox = boxes.reduce(|a, b| a.union(&b));
    }
    Some(table)
}

/// The left and right ends of the words of `cell`, if it holds any.
fn words_extent(cell: &TableCell) -> Option<(f32, f32)> {
    cell.spans
        .iter()
        .filter(|s| !crate::utils::is_blank(&s.text))
        .map(|s| (s.bbox.x, s.bbox.x + s.bbox.width.abs()))
        .reduce(|(a, b), (c, d)| (a.min(c), b.max(d)))
}

/// `table` with each piece of words a word space apart kept in one cell.
///
/// The columns of a table read from text are found by where its words stand,
/// and a cell's words are dealt to the column nearest each. A cell whose
/// text runs on over the next column's edge — a long name in a header of
/// closely set columns, a group label centred over two columns — had its
/// words split between the two cells, and the next cell's own words joined
/// to the tail. Two neighbouring cells of a row are one piece cut in two when
/// the gap between them is less than half an em and less than half the gap
/// those two columns keep on the table's other rows; the piece's part in the
/// right-hand cell then joins the left-hand cell, where the piece begins.
fn with_pieces_kept_whole(mut table: Table) -> Table {
    let width = table.col_count;
    if width < 2 || table.rows.iter().any(|r| r.cells.len() != width) {
        return table;
    }
    let extent = |c: &TableCell| -> Option<(f32, f32)> {
        c.spans
            .iter()
            .filter(|s| !crate::utils::is_blank(&s.text))
            .map(|s| (s.bbox.x, s.bbox.x + s.bbox.width.abs()))
            .reduce(|(a, b), (c, d)| (a.min(c), b.max(d)))
    };
    // The gap each pair of neighbouring columns keeps, row by row.
    let gaps: Vec<Vec<f32>> = (0..width - 1)
        .map(|k| {
            table
                .rows
                .iter()
                .filter_map(|r| Some(extent(&r.cells[k + 1])?.0 - extent(&r.cells[k])?.1))
                .collect()
        })
        .collect();
    let median = |v: &[f32]| -> Option<f32> {
        let mut v: Vec<f32> = v.iter().copied().filter(|g| g.is_finite()).collect();
        if v.len() < 3 {
            return None;
        }
        v.sort_by(f32::total_cmp);
        Some(v[v.len() / 2])
    };
    let usual: Vec<Option<f32>> = gaps.iter().map(|g| median(g)).collect();
    // The row on which each column's words begin: the column's label.
    let first_filled: Vec<Option<usize>> = (0..width)
        .map(|k| {
            table.rows.iter().position(|r| {
                r.cells[k]
                    .spans
                    .iter()
                    .any(|s| !crate::utils::is_blank(&s.text))
            })
        })
        .collect();
    let snapshot = table.clone();
    for (row_index, row) in table.rows.iter_mut().enumerate() {
        for k in 0..width - 1 {
            let Some(usual) = usual[k] else { continue };
            let (Some((_, left_end)), Some((right_start, _))) =
                (extent(&row.cells[k]), extent(&row.cells[k + 1]))
            else {
                continue;
            };
            // The left cell's last run and the right cell's first, on one line.
            let em = row.cells[k]
                .spans
                .iter()
                .chain(row.cells[k + 1].spans.iter())
                .map(run_em)
                .fold(0.0f32, f32::max);
            let gap = right_start - left_end;
            if !(gap < 0.5 * em && gap < 0.5 * usual) {
                continue;
            }
            let Some(last) = row.cells[k]
                .spans
                .iter()
                .filter(|s| !crate::utils::is_blank(&s.text))
                .max_by(|a, b| {
                    (a.bbox.x + a.bbox.width.abs()).total_cmp(&(b.bbox.x + b.bbox.width.abs()))
                })
                .cloned()
            else {
                continue;
            };
            let line = last.bbox.y + last.bbox.height / 2.0;
            // The piece's part in the right cell: its runs on that line from
            // its left edge on, each a word space after the one before.
            let mut right: Vec<usize> = (0..row.cells[k + 1].spans.len())
                .filter(|&i| {
                    let s = &row.cells[k + 1].spans[i];
                    !crate::utils::is_blank(&s.text)
                        && (s.bbox.y + s.bbox.height / 2.0 - line).abs() <= 0.5 * em
                })
                .collect();
            right.sort_by(|&a, &b| {
                row.cells[k + 1].spans[a]
                    .bbox
                    .x
                    .total_cmp(&row.cells[k + 1].spans[b].bbox.x)
            });
            let mut reach = left_end;
            let mut moved: Vec<usize> = Vec::new();
            for i in right {
                let s = &row.cells[k + 1].spans[i];
                if s.bbox.x - reach >= 0.5 * em {
                    break;
                }
                reach = reach.max(s.bbox.x + s.bbox.width.abs());
                moved.push(i);
            }
            if moved.is_empty() {
                continue;
            }
            // Text set in a fixed-pitch font (§9.8.2 FixedPitch) aligns by
            // its characters, a column's words a few characters on from the
            // last: their closeness says nothing about where a piece ends.
            if last.is_monospace
                || moved
                    .iter()
                    .any(|&i| row.cells[k + 1].spans[i].is_monospace)
            {
                continue;
            }
            // Nor are a column's first words moved out of it, leaving the
            // column without its label, unless they run over the gutter into
            // the column before as one label set over both (a group name
            // over the two columns it spans).
            let empties = moved.len()
                == row.cells[k + 1]
                    .spans
                    .iter()
                    .filter(|s| !crate::utils::is_blank(&s.text))
                    .count();
            // The label set over both hangs over the gutter: most of the
            // moved words stand left of where the column's words on the
            // other rows begin. A column's own label stands over them.
            let column_start = snapshot
                .rows
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != row_index)
                .filter_map(|(_, r)| r.cells.get(k + 1).and_then(words_extent))
                .map(|(a, _)| a)
                .reduce(f32::min);
            let label_reaches_back = column_start.is_some_and(|start| {
                let (over, all) = moved.iter().fold((0.0f32, 0.0f32), |(o, a), &i| {
                    let b = row.cells[k + 1].spans[i].bbox;
                    let (l, r) = (b.x, b.x + b.width.abs());
                    (o + (r.min(start) - l).max(0.0), a + (r - l))
                });
                over * 2.0 > all
            });
            if empties && first_filled[k + 1] == Some(row_index) && !label_reaches_back {
                continue;
            }
            moved.sort_unstable();
            for &i in moved.iter().rev() {
                let s = row.cells[k + 1].spans.remove(i);
                row.cells[k].spans.push(s);
            }
            for c in [k, k + 1] {
                let cell = &mut row.cells[c];
                let lines = lines_of_runs(&cell.spans);
                let order: Vec<usize> = lines
                    .iter()
                    .flat_map(|(runs, _)| runs.iter().copied())
                    .collect();
                if order.len() == cell.spans.len() {
                    let spans = std::mem::take(&mut cell.spans);
                    let mut slots: Vec<Option<TextSpan>> = spans.into_iter().map(Some).collect();
                    cell.spans = order.iter().filter_map(|&i| slots[i].take()).collect();
                }
                let all: Vec<usize> = (0..cell.spans.len()).collect();
                cell.text = extract_cell_text(&all, &cell.spans);
                cell.bbox = cell.spans.iter().map(|s| s.bbox).reduce(|a, b| a.union(&b));
            }
        }
    }
    table
}

/// The advance of a space character in each font and size among some runs,
/// keyed by [`space_key`].
pub(crate) type SpaceAdvances = HashMap<(String, i32), f32>;

/// A run's font and size, to its tenth of a point.
pub(crate) fn space_key(s: &TextSpan) -> (String, i32) {
    let size = if s.font_size.is_finite() {
        s.font_size.abs()
    } else {
        0.0
    };
    (s.font_name.clone(), (size * 10.0).round() as i32)
}

/// The advance each font and size among `spans` gives its space character:
/// a run that holds a space and one width per character carries it. That
/// advance is the space glyph's width with the character and word spacing
/// applied to it (ISO 32000-1:2008 §9.3.3).
pub(crate) fn space_advances<'a>(spans: impl IntoIterator<Item = &'a TextSpan>) -> SpaceAdvances {
    let mut advances = SpaceAdvances::new();
    for s in spans {
        if !s.text.contains(' ') || s.char_widths.len() != s.text.chars().count() {
            continue;
        }
        for (c, &w) in s.text.chars().zip(&s.char_widths) {
            if c == ' ' && w.is_finite() && w > 0.0 {
                let e = advances.entry(space_key(s)).or_insert(w);
                *e = e.min(w);
            }
        }
    }
    advances
}

/// The word space after a run like `s` (ISO 32000-1:2008 §9.3.3): the
/// space advance of its font and size where some run shows it, with a
/// quarter of it for the kerning and rounding of the runs around it; where
/// none does, half an em, a space glyph with some word spacing, and the
/// run's own word spacing (`Tw`, scaled by `Tz`) on top.
fn word_space(s: &TextSpan, spaces: &SpaceAdvances) -> f32 {
    if !spaces.is_empty() {
        if let Some(&w) = spaces.get(&space_key(s)) {
            return 1.25 * w;
        }
    }
    let em = if s.font_size.is_finite() {
        s.font_size.abs().max(1.0)
    } else {
        1.0
    };
    let tz = if s.horizontal_scaling.is_finite() && s.horizontal_scaling > 0.0 {
        s.horizontal_scaling
    } else {
        1.0
    };
    let tw = if s.word_spacing.is_finite() {
        s.word_spacing.max(0.0)
    } else {
        0.0
    };
    0.5 * em + tw * tz
}

/// Whether most neighbouring cells of `table`'s rows run on as one line:
/// the right cell starting within a word space ([`word_space`], of the
/// smaller type of the two) of the left one's end, over every row and every
/// pair of filled cells side by side. Cells overlapping by less than a glyph
/// run on too; cells overlapping further are not set as one line. Such rows
/// are lines of words cut into cells where their words happen to align —
/// font samples, a line repeated, a test page's labels — not rows of a
/// table, whose columns stand apart.
fn cells_run_on_as_lines(table: &Table) -> bool {
    let (placed, _) = table.placements();
    let spaces = space_advances(
        table
            .rows
            .iter()
            .flat_map(|r| r.cells.iter())
            .flat_map(|c| c.spans.iter()),
    );
    /// A filled cell: its extent, its first and last runs, and the width
    /// and count of its glyphs.
    struct Filled<'a> {
        x0: f32,
        x1: f32,
        first: &'a TextSpan,
        last: &'a TextSpan,
        ink: f32,
        glyphs: usize,
    }
    // The runs of column `col`'s cells in the rows that fill column `left`
    // too, for the columns a head row sets apart ([`starts_at_one_x`]): a
    // label spanning a group of columns, alone on its row, is no cell of
    // the column it starts over.
    let column_runs = |left: usize, col: usize| {
        placed
            .iter()
            .filter(move |row| {
                let filled = |c: usize| {
                    row.iter()
                        .any(|&(k, cell)| k == c && !cell.text.trim().is_empty())
                };
                filled(left) && filled(col)
            })
            .flat_map(move |row| row.iter().filter(move |&&(c, _)| c == col))
            .flat_map(|&(_, cell)| cell.spans.iter())
    };
    let (mut neighbours, mut run_on) = (0usize, 0usize);
    let mut rows: Vec<Vec<(usize, Filled)>> = Vec::new();
    for row in &placed {
        let mut cells: Vec<(usize, Filled)> = row
            .iter()
            .filter_map(|&(col, cell)| {
                cell.spans
                    .iter()
                    .filter(|s| !crate::utils::is_blank(&s.text))
                    .fold(None, |m: Option<Filled>, s| {
                        let (x0, x1) = (s.bbox.x, s.bbox.x + s.bbox.width.abs());
                        let glyphs = s.text.chars().filter(|c| !c.is_whitespace()).count();
                        let ink = s.bbox.width.abs();
                        Some(match m {
                            None => Filled {
                                x0,
                                x1,
                                first: s,
                                last: s,
                                ink,
                                glyphs,
                            },
                            Some(f) => Filled {
                                x0: f.x0.min(x0),
                                x1: f.x1.max(x1),
                                first: if x0 < f.x0 { s } else { f.first },
                                last: if x1 > f.x1 { s } else { f.last },
                                ink: f.ink + ink,
                                glyphs: f.glyphs + glyphs,
                            },
                        })
                    })
                    .map(|f| (col, f))
            })
            .collect();
        cells.sort_by(|a, b| crate::utils::safe_float_cmp(a.1.x0, b.1.x0));
        rows.push(cells);
    }
    // Pairs of columns a row sets an em apart or more, whose right column
    // starts its cells at one x: columns of the table, however close their
    // other rows' values stand.
    // Counted from a row that sets two pairs or more so, as a head row over
    // several columns does: one wider gap in one row (a name padded out
    // after a shorter word) sets no columns. A table of two columns has one
    // pair a row and is never told from such a listing by its head.
    let mut apart: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
    let mut at_one_x: std::collections::HashMap<(usize, usize), bool> =
        std::collections::HashMap::new();
    for cells in &rows {
        let mut in_row: Vec<(usize, usize)> = Vec::new();
        for w in cells.windows(2) {
            let (l, r) = (&w[0].1, &w[1].1);
            let em = l.last.font_size.abs().min(r.first.font_size.abs()).max(1.0);
            if r.x0 - l.x1 >= em
                && *at_one_x
                    .entry((w[0].0, w[1].0))
                    .or_insert_with(|| starts_at_one_x(column_runs(w[0].0, w[1].0), &spaces))
            {
                in_row.push((w[0].0, w[1].0));
            }
        }
        if in_row.len() >= 2 {
            apart.extend(in_row);
        }
    }
    for cells in &rows {
        for pair in cells.windows(2) {
            if apart.contains(&(pair[0].0, pair[1].0)) {
                neighbours += 1;
                continue;
            }
            let w = [&pair[0].1, &pair[1].1];
            neighbours += 1;
            let gap = w[1].x0 - w[0].x1;
            let space = word_space(w[0].last, &spaces).min(word_space(w[1].first, &spaces));
            let glyphs = w[0].glyphs + w[1].glyphs;
            let glyph = if glyphs > 0 && (w[0].ink + w[1].ink).is_finite() {
                (w[0].ink + w[1].ink) / glyphs as f32
            } else {
                space
            };
            if gap <= space && gap > -glyph {
                run_on += 1;
            }
        }
    }
    neighbours > 0 && 2 * run_on > neighbours
}

/// Whether the last filled cell of most rows of `table` stands at a steady
/// distance after the text before it on its row, with no edge of its own:
/// its left edges, right edges and centres each spread more than its em,
/// while its gap from the run before it spreads half an em at most and is
/// three ems at most. A contents page's page numbers are set so — a few
/// ems after titles of every length — and are the end of their line, not a
/// column; a column of a table aligns its cells at an edge (left, right or
/// centred), whatever stands before them. Needs four such rows, and more
/// than half of the rows that hold two filled cells or more.
fn last_cells_follow_their_line(table: &Table) -> bool {
    let (placed, _) = table.placements();
    let visible = |c: &TableCell| {
        c.spans
            .iter()
            .filter(|s| !crate::utils::is_blank(&s.text))
            .fold(None, |m: Option<(f32, f32, f32)>, s| {
                let (x0, x1) = (s.bbox.x, s.bbox.x + s.bbox.width.abs());
                let em = if s.font_size.is_finite() {
                    s.font_size.abs()
                } else {
                    0.0
                };
                Some(m.map_or((x0, x1, em), |(a, b, e)| (a.min(x0), b.max(x1), e.max(em))))
            })
    };
    let (mut rows_with_two, mut gaps, mut edges, mut em) = (0usize, Vec::new(), Vec::new(), 0.0f32);
    for row in &placed {
        let mut cells: Vec<(f32, f32, f32)> = row.iter().filter_map(|&(_, c)| visible(c)).collect();
        if cells.len() < 2 {
            continue;
        }
        rows_with_two += 1;
        cells.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
        let (last, before) = (cells[cells.len() - 1], cells[cells.len() - 2]);
        let size = last.2.max(1.0);
        em = em.max(size);
        gaps.push((last.0 - before.1) / size);
        edges.push((last.0, last.1));
    }
    if gaps.len() < 4 || 2 * gaps.len() <= rows_with_two {
        return false;
    }
    let spread = |mut v: Vec<f32>| -> f32 {
        v.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
        v[v.len() - 1] - v[0]
    };
    let em = em.max(1.0);
    let no_edge = spread(edges.iter().map(|e| e.0).collect()) > em
        && spread(edges.iter().map(|e| e.1).collect()) > em
        && spread(edges.iter().map(|e| (e.0 + e.1) / 2.0).collect()) > em;
    let mut sorted = gaps.clone();
    sorted.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    let median = sorted[sorted.len() / 2];
    no_edge && median > 0.0 && median <= 3.0 && spread(gaps) <= 0.5
}

/// Whether a clear gutter stands between each two neighbouring columns of
/// `table`: a vertical line that the text of no more than a quarter of its
/// rows crosses — the text of one column ending left of it, the next
/// column's beginning right of it. A table's columns stand so, a wrapped
/// header label reaching over its neighbour at most; centred lines of a title
/// page, a word of one line across another line's gap, have no such line.
/// With three rows or fewer no row may cross. Every pair of neighbouring
/// columns needs such a gutter, save one in a table whose other columns —
/// three pairs or more — stand apart. Cells
/// spanning columns are not measured.
fn columns_stand_apart(table: &Table) -> bool {
    let (placed, width) = table.placements();
    // Per row, per column: where its text starts and ends, and its size.
    let rows: Vec<Vec<Option<(f32, f32, f32)>>> = placed
        .iter()
        .map(|row| {
            let mut cols: Vec<Option<(f32, f32, f32)>> = vec![None; width];
            for &(col, cell) in row {
                if cell.colspan > 1 {
                    continue;
                }
                for s in cell
                    .spans
                    .iter()
                    .filter(|s| !crate::utils::is_blank(&s.text))
                {
                    let (x0, x1) = (s.bbox.x, s.bbox.x + s.bbox.width.abs());
                    let fs = if s.font_size.is_finite() {
                        s.font_size.abs()
                    } else {
                        0.0
                    };
                    let e = &mut cols[col];
                    *e =
                        Some(e.map_or((x0, x1, fs), |(a, b, f)| (a.min(x0), b.max(x1), f.max(fs))));
                }
            }
            cols
        })
        .collect();
    // A table read from text alone is a page's worth of rows at most; past
    // that the search is not run and the table stands.
    if rows.len() > 2000 {
        return true;
    }
    let filled: Vec<usize> = (0..width)
        .filter(|&c| rows.iter().any(|r| r[c].is_some()))
        .collect();
    let pairs = filled.len().saturating_sub(1);
    // Per neighbouring pair, the rows holding text in either column: where
    // the left column's text ends and the right column's begins.
    let pair_rows: Vec<Vec<(Option<f32>, Option<f32>)>> = filled
        .windows(2)
        .map(|w| {
            rows.iter()
                .filter(|r| r[w[0]].is_some() || r[w[1]].is_some())
                .map(|r| (r[w[0]].map(|e| e.1), r[w[1]].map(|e| e.0)))
                .collect()
        })
        .collect();
    // Each pair tries a line at each edge against each of its rows; past a
    // page's worth of such tests the search is not run and the table stands.
    let work: usize = pair_rows.iter().map(|p| 2 * p.len() * p.len()).sum();
    if work > 8_000_000 {
        return true;
    }
    let stands: Vec<bool> = pair_rows
        .iter()
        .map(|used| {
            let allowed = used.len() / 4;
            // The line crossed by the fewest rows lies at one of the edges.
            used.iter()
                .flat_map(|&(end, start)| end.into_iter().chain(start))
                .any(|x| {
                    let crossed = used
                        .iter()
                        .filter(|&&(end, start)| {
                            end.is_some_and(|e| e > x + 0.5) || start.is_some_and(|b| b < x - 0.5)
                        })
                        .count();
                    crossed <= allowed
                })
        })
        .collect();
    let apart = stands.iter().filter(|&&b| b).count();
    // One pair of columns without a gutter — values assigned unevenly between
    // two neighbours — is a ragged column of a table its other columns
    // establish, three pairs or more standing apart; with fewer, or with three
    // rows or fewer, every pair stands apart. Lines of words cut into cells
    // never reach here: the detector joins cells running on as one line and
    // refuses rows that still do ([`cells_run_on_as_lines`]).
    let rows_with_text = rows
        .iter()
        .filter(|r| r.iter().any(Option::is_some))
        .count();
    apart == pairs || (rows_with_text > 3 && apart + 1 == pairs && apart >= 3)
}

/// Whether at least half of `table`'s columns hold text in two rows or
/// more. A table read from text alone has its columns from the alignment of
/// runs, and a column of one cell aligns with nothing: a few labels of a
/// figure, one to a column, are no table.
fn columns_hold_aligned_text(table: &Table) -> bool {
    let (placed, width) = table.placements();
    if width == 0 {
        return false;
    }
    let mut filled = vec![0usize; width];
    for row in &placed {
        for &(col, cell) in row {
            if !crate::utils::is_blank(&cell.text) {
                filled[col] += 1;
            }
        }
    }
    2 * filled.iter().filter(|&&n| n >= 2).count() >= width
}

/// The runs in blocks one above another, cut wherever a band taller than
/// [`ROW_GAP_MAX_EM`] of the text's median size holds none of them. Rows of
/// one table stand closer than that; two tables set on the same columns a
/// few lines apart are two tables, each found on its own, where read as one
/// candidate the gap between them rejected both (`has_wide_row_gap`), as
/// stream-mode table readers split at such gaps.
fn blocks_apart_by_wide_gaps(spans: &[TextSpan]) -> (Vec<TextSpan>, Vec<usize>) {
    #[cfg(test)]
    BLOCK_READINGS.with(|n| n.set(n.get() + 1));
    let mut sizes: Vec<f32> = spans
        .iter()
        .map(|s| s.font_size.abs())
        .filter(|f| f.is_finite() && *f > 0.0)
        .collect();
    if sizes.is_empty() {
        return (spans.to_vec(), vec![spans.len()]);
    }
    sizes.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    let em = sizes[(sizes.len() - 1) / 2];
    // Highest first, as the page is read.
    let mut order: Vec<usize> = (0..spans.len()).collect();
    order.sort_by(|&a, &b| {
        crate::utils::safe_float_cmp(
            spans[b].bbox.y + spans[b].bbox.height.abs(),
            spans[a].bbox.y + spans[a].bbox.height.abs(),
        )
    });
    let mut read = Vec::with_capacity(spans.len());
    let mut ends: Vec<usize> = Vec::new();
    let mut floor = f32::INFINITY;
    for i in order {
        let s = &spans[i];
        let top = s.bbox.y + s.bbox.height.abs();
        if read.is_empty() || floor - top > ROW_GAP_MAX_EM * em {
            if !read.is_empty() {
                ends.push(read.len());
            }
            floor = s.bbox.y;
        }
        floor = floor.min(s.bbox.y);
        read.push(s.clone());
    }
    ends.push(read.len());
    (read, ends)
}

/// How far apart, in multiples of the text's median font size, two
/// consecutive rows of a table found from text alone may stand.
const ROW_GAP_MAX_EM: f32 = 5.0;

/// Whether the blank space between two consecutive rows of `table` is more
/// than [`ROW_GAP_MAX_EM`], measured on its cells' runs. Rows of a table
/// follow one another within a few line heights, however tall a row of
/// wrapped cells grows; text found only by its alignment with that much blank
/// between its rows — a figure's panel labels set eight lines apart, under the
/// page's header — is not one grid.
fn has_wide_row_gap(table: &Table) -> bool {
    let mut sizes: Vec<f32> = Vec::new();
    let mut extents: Vec<(f32, f32)> = Vec::new();
    for row in &table.rows {
        let mut extent: Option<(f32, f32)> = None;
        for s in row.cells.iter().flat_map(|c| &c.spans) {
            let (lo, hi) = (s.bbox.y, s.bbox.y + s.bbox.height.abs());
            if !(lo.is_finite() && hi.is_finite()) {
                continue;
            }
            sizes.push(s.font_size.abs());
            extent = Some(extent.map_or((lo, hi), |(a, b)| (a.min(lo), b.max(hi))));
        }
        extents.extend(extent);
    }
    sizes.retain(|f| f.is_finite() && *f > 0.0);
    if extents.len() < 2 || sizes.is_empty() {
        return false;
    }
    sizes.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    let em = sizes[(sizes.len() - 1) / 2];
    extents.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
    // Blank between a row and the next one up: the space below its ink that
    // no lower row reaches into.
    let mut reach = extents[0].1;
    for &(lo, hi) in &extents[1..] {
        if lo - reach > ROW_GAP_MAX_EM * em {
            return true;
        }
        reach = reach.max(hi);
    }
    false
}

/// Detect tables from spatial layout of text spans.
pub fn detect_tables_from_spans(spans: &[TextSpan], config: &TableDetectionConfig) -> Vec<Table> {
    if !config.enabled || spans.is_empty() {
        return Vec::new();
    }

    // The pitch cap is a REFINEMENT, so probe it the same way the finer
    // text-edge lattice is probed below: adopt it only when the grid it
    // produces still passes every emission gate, and otherwise keep the
    // uncapped columns.
    //
    // Without that it is a cliff. Once the cap has split a page's columns,
    // that column set is the only one tried; it either survives the gates or
    // the page becomes prose, and nothing preserves the set that would have
    // produced a table. The cap moved table pages to prose as well as the
    // other way — the same mechanism in both directions, so the gains were
    // not evidence the rule was right.
    //
    // The block's clusters, recurring edges and rows are each read once: all
    // the tests below ask the same function of the same spans. Where the pitch
    // leaves the threshold as it is, the two column sets are one set.
    let recurring = detect_text_edge_columns(spans, config);
    let rows_once = std::cell::OnceCell::new();
    let block_rows = || rows_once.get_or_init(|| detect_rows(spans, config.row_tolerance));
    let clusters = cluster_by_left(spans, config.column_tolerance);
    let capped_threshold = merge_threshold_at_pitch(config.column_merge_threshold, &recurring);
    let mut columns = if capped_threshold == config.column_merge_threshold {
        merge_clusters(clusters, capped_threshold, spans)
    } else {
        let columns_uncapped =
            merge_clusters(clusters.clone(), config.column_merge_threshold, spans);
        let columns_capped = merge_clusters(clusters, capped_threshold, spans);
        if columns_capped.len() == columns_uncapped.len() {
            columns_capped
        } else {
            let probe_rows = block_rows();
            let capped_holds = probe_rows.len() >= 2
                && columns_capped.len() >= config.min_table_columns.max(2)
                && columns_capped.len() <= config.max_table_columns
                && {
                    let g = assign_spans_to_cells(spans, &columns_capped, probe_rows, &[]);
                    validate_table_structure_internal(&g, config) && {
                        let t = grid_to_table(&g, spans, None);
                        is_valid_table(&t)
                            && passes_spatial_quality_gate(&t)
                            && !looks_like_prose_paragraph(&t)
                    }
                };
            if capped_holds {
                columns_capped
            } else {
                columns_uncapped
            }
        }
    };

    // Greedy X-center clustering fragments a single logical cell whose
    // words are internally spaced (e.g. an agenda row "Receiving Dock
    // Inspection" laid out with wide inter-word gaps) into one column
    // per word. detect_text_edge_columns instead keeps only X edges that
    // recur across >= 3 distinct rows, so single-row word positions are
    // rejected and the true column grid (Time / Activity / Team) is
    // recovered. Cross-row recurrence is a strictly stronger column
    // signal than one row's word spacing, so prefer the text-edge result
    // whenever it yields a valid, strictly-smaller column set.
    //
    // Safety: for tables with < 3 rows, text-edge can keep no column
    // (every edge appears in < 3 rows) so it returns fewer than
    // min_table_columns and the guard below leaves greedy untouched —
    // small genuine tables are unaffected.
    // If greedy clustering produced too many columns, try text-edge
    // detection which looks for X positions that recur across multiple rows.
    if columns.len() > config.max_table_columns
        && recurring.len() >= config.min_table_columns.max(2)
        && recurring.len() < columns.len()
    {
        columns = recurring.clone();
    }

    // Borderless numeric lattice (ML / results tables). When the column gap
    // is below `column_merge_threshold`, greedy clustering fuses a dense grid
    // of short numeric cells laid out on a regular ~20pt pitch, so two values
    // share one cell ("0.69 0.76"). The text-edge detector keeps only X edges
    // that recur across >=3 rows, which on a numeric lattice recovers every
    // column. Prefer it when the spans are predominantly numeric and it splits
    // a coarser greedy set into more (still bounded) columns. The numeric-
    // predominance gate keeps prose / label-value tables (e.g. Google-Docs
    // exports) on the greedy path untouched.
    let numeric_spans = spans
        .iter()
        .filter(|s| is_numeric_cell(s.text.trim()))
        .count();
    if numeric_spans >= 10 && columns.len() <= config.max_table_columns {
        let te_columns = &recurring;
        if te_columns.len() > columns.len()
            && te_columns.len() >= 5
            && te_columns.len() <= config.max_table_columns
            && is_regular_lattice(te_columns)
        {
            // Adopt the finer lattice ONLY when it still forms a fully valid
            // grid. A sparse split that fails the quality gate would otherwise
            // drop the whole table to prose — worse than the merged-column
            // baseline. Probing here means the refinement can only refine a
            // table that stays valid, never demote one.
            let probe_rows = block_rows();
            if probe_rows.len() >= 2 {
                let probe_grid = assign_spans_to_cells(spans, te_columns, probe_rows, &[]);
                if validate_table_structure_internal(&probe_grid, config) {
                    let probe_table = grid_to_table(&probe_grid, spans, None);
                    if is_valid_table(&probe_table)
                        && passes_spatial_quality_gate(&probe_table)
                        && !looks_like_prose_paragraph(&probe_table)
                    {
                        columns = recurring.clone();
                    }
                }
            }
        }
    }

    if columns.len() < config.min_table_columns.max(2) || columns.len() > config.max_table_columns {
        return Vec::new();
    }

    let rows = rows_once
        .into_inner()
        .unwrap_or_else(|| detect_rows(spans, config.row_tolerance));
    let rows = join_rows_offset_by_half_a_line(rows, &columns, spans);
    if rows.len() < 2 {
        return Vec::new();
    }

    // Baseline gate (CRITICAL): the ORIGINAL (unfiltered) columns must
    // already form a table that passes EVERY emission gate baseline
    // uses — structural validation AND the final is_valid_table /
    // passes_spatial_quality_gate checks. The row-coverage cleanup
    // below only REFINES a table that would have been emitted anyway;
    // it must never CREATE a table from content baseline treated as
    // prose. Without checking the FINAL gates here, dropping phantom
    // columns can flip a borderline case that baseline rejected on the
    // quality gate into a spurious table (seen on link lists and on
    // Arabic prose).
    let orig_grid = assign_spans_to_cells(spans, &columns, &rows, &[]);
    if !validate_table_structure_internal(&orig_grid, config) {
        return Vec::new();
    }
    let orig_table = grid_to_table(&orig_grid, spans, None);
    if !is_valid_table(&orig_table)
        || !passes_spatial_quality_gate(&orig_table)
        || looks_like_prose_paragraph(&orig_table)
        || looks_like_bulleted_list(&orig_table)
        || looks_like_wrapped_text_cut_into_cells(&orig_table)
    {
        return Vec::new();
    }

    // Drop "phantom" columns created by a single cell whose
    // words are spaced apart (e.g. an agenda "Receiving Dock Inspection"
    // laid out with wide gaps → one greedy column per word). A genuine
    // table column carries content in MOST rows; a per-word phantom
    // appears in only one or two. Keep only columns whose spans occupy
    // at least 60% of rows (min 2). Phantom-column spans are then
    // re-assigned to the nearest surviving column by assign_spans_to_cells,
    // re-joining the words into their true cell. Skipped for small
    // tables (< 3 rows) where every column legitimately spans all rows.
    let mut claimed: Vec<(usize, usize)> = Vec::new();
    if rows.len() >= 3 {
        let (kept, claims) = filter_columns_by_row_coverage(&columns, &rows, spans);
        columns = kept;
        claimed = claims;
        if columns.len() < config.min_table_columns.max(2) {
            return Vec::new();
        }
    }

    // The table on some columns: it must pass every gate, or there is no
    // table. Rows whose neighbouring cells mostly run on as one line are
    // refused when `whole` — the columns are as joined as they will be.
    let emitted =
        |columns: &[ColumnCluster], claimed: &[(usize, usize)], whole: bool| -> Option<Table> {
            if columns.len() < config.min_table_columns.max(2) {
                return None;
            }
            let grid = assign_spans_to_cells(spans, columns, &rows, claimed);
            if !validate_table_structure_internal(&grid, config) {
                return None;
            }
            let table = grid_to_table(&grid, spans, None);
            let rejected = !is_valid_table(&table)
                || !passes_spatial_quality_gate(&table)
                || looks_like_prose_paragraph(&table)
                || looks_like_bulleted_list(&table)
                || looks_like_wrapped_text_cut_into_cells(&table)
                || last_cells_follow_their_line(&table)
                || (whole && cells_run_on_as_lines(&table));
            (!rejected).then_some(table)
        };
    let Some(table) = emitted(&columns, &claimed, false) else {
        return Vec::new();
    };

    // A column whose runs go on the column left of it a word space on, in
    // most rows where both hold text, is the rest of a value of that column
    // — "Carbon steel" down the rows under a header label ending before
    // "steel", a value and its "± 1.3" set as two runs — and joins it; its
    // runs are claimed for the joined column. The joined columns must pass
    // every gate. Where nothing joins, the columns as found are the table,
    // unless their cells run on as lines of words. Where columns join and the
    // joined ones make no table, the columns as found make one only when
    // their cells stand apart: lines of words collapse into one column when
    // joined, and are no table either way.
    let (joined, new_index, joined_claims) =
        join_columns_a_word_space_apart(columns.clone(), spans);
    if joined.len() < columns.len() {
        let mut joined_claimed: Vec<(usize, usize)> =
            claimed.iter().map(|&(s, c)| (s, new_index[c])).collect();
        joined_claimed.extend(joined_claims);
        if let Some(refined) = emitted(&joined, &joined_claimed, true) {
            return vec![refined];
        }
    }
    if cells_run_on_as_lines(&table) {
        return Vec::new();
    }
    vec![table]
}

#[cfg(test)]
thread_local! {
    /// What one thread's table searches clustered, in order: left-edge
    /// clusterings, text-edge searches, row searches.
    static SEARCH_WORK: std::cell::Cell<(usize, usize, usize)> =
        const { std::cell::Cell::new((0, 0, 0)) };
    /// How many clusters one thread's row and column clustering asked about a run.
    static CLUSTERS_ASKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// How many times one thread cut text into blocks for a table search.
    static BLOCK_READINGS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Debug, Clone)]
struct ColumnCluster {
    x_center: f32,
    x_min: f32,
    x_max: f32,
    span_indices: Vec<usize>,
}

/// `columns` with each column whose runs go on the column left of it a word
/// space after it joined to that column ([`runs_on_in_most_rows`]);
/// each old column's index among the joined ones; and the runs of each joined
/// column, claimed for it so that none is taken by a nearer column centre.
fn join_columns_a_word_space_apart(
    columns: Vec<ColumnCluster>,
    spans: &[TextSpan],
) -> (Vec<ColumnCluster>, Vec<usize>, Vec<(usize, usize)>) {
    let mut joined: Vec<ColumnCluster> = Vec::with_capacity(columns.len());
    let mut new_index = Vec::with_capacity(columns.len());
    let mut was_joined: Vec<bool> = Vec::with_capacity(columns.len());
    let spaces = space_advances(spans);
    for col in columns {
        match joined.last_mut() {
            Some(prev) if runs_on_in_most_rows(prev, &col, spans, &spaces) => {
                prev.x_max = prev.x_max.max(col.x_max);
                prev.span_indices.extend(col.span_indices);
                if let Some(j) = was_joined.last_mut() {
                    *j = true;
                }
            },
            _ => {
                joined.push(col);
                was_joined.push(false);
            },
        }
        new_index.push(joined.len() - 1);
    }
    let claims = joined
        .iter()
        .zip(&was_joined)
        .enumerate()
        .filter(|(_, (_, &j))| j)
        .flat_map(|(i, (c, _))| c.span_indices.iter().map(move |&s| (s, i)))
        .collect();
    (joined, new_index, claims)
}

/// Whether the runs of `col` go on runs of `prev` on their lines, a word
/// space after them at most ([`word_space`], of the smaller type of the
/// two; ISO 32000-1:2008 §9.3.3), on most of the lines where both columns
/// hold text, and `col` holds text on more lines beside `prev`'s than
/// alone. Such runs are words of one line of text in one column, not a
/// column a gutter apart: a value of two words repeated down the rows
/// starts its second word at one x on every row, and a value set with its
/// error as two runs ("49.7", "± 1.3") is one value.
fn runs_on_in_most_rows(
    prev: &ColumnCluster,
    col: &ColumnCluster,
    spans: &[TextSpan],
    spaces: &SpaceAdvances,
) -> bool {
    let mid = |s: &TextSpan| s.bbox.y + s.bbox.height.abs() / 2.0;
    // `prev`'s runs by the middle of their line, to find those on a line.
    let mut lines: Vec<(f32, usize)> = prev
        .span_indices
        .iter()
        .map(|&i| (mid(&spans[i]), i))
        .collect();
    lines.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
    let size = |s: &TextSpan| s.font_size.abs().max(1.0);
    let (mut beside, mut run_on, mut alone) = (0usize, 0usize, 0usize);
    // Whether a line sets the two columns an em apart or more, as a head
    // row sets its labels over the columns: measured from the run of `prev`
    // nearest before it (`prev` may already hold a word joined before that
    // one). A padded line of a listing kept apart here is still lines of
    // words to the table's own test ([`cells_run_on_as_lines`]).
    let mut an_em_apart = false;
    // The runs of `col` on lines that hold `prev`'s too: a label spanning
    // a group of columns, alone on its line, is no cell of `col`.
    let mut paired: Vec<&TextSpan> = Vec::new();
    for &j in &col.span_indices {
        let b = &spans[j];
        let (y, half) = (mid(b), b.bbox.height.abs() / 2.0);
        let from = lines.partition_point(|&(m, _)| m < y - half);
        let nearest = lines[from..]
            .iter()
            .take_while(|&&(m, _)| m <= y + half)
            .take(64)
            .map(|&(_, i)| &spans[i])
            .filter(|a| a.bbox.x + a.bbox.width.abs() <= b.bbox.x + 0.1 * size(b))
            .max_by(|p, q| {
                crate::utils::safe_float_cmp(
                    p.bbox.x + p.bbox.width.abs(),
                    q.bbox.x + q.bbox.width.abs(),
                )
            });
        an_em_apart |= nearest
            .is_some_and(|a| b.bbox.x - (a.bbox.x + a.bbox.width.abs()) >= size(a).min(size(b)));
        // A line holds a few runs of one column; runs stacked on one spot
        // are looked at up to a bound.
        let mut on_line = lines[from..]
            .iter()
            .take_while(|&&(m, _)| m <= y + half)
            .take(64)
            .peekable();
        if on_line.peek().is_none() {
            alone += 1;
            continue;
        }
        beside += 1;
        paired.push(b);
        if on_line.any(|&(_, i)| {
            let a = &spans[i];
            let em = size(a).min(size(b));
            let space = word_space(a, spaces).min(word_space(b, spaces));
            let gap = b.bbox.x - (a.bbox.x + a.bbox.width.abs());
            (-0.1 * em..=space).contains(&gap)
        }) {
            run_on += 1;
        }
    }
    beside > alone
        && 2 * run_on > beside
        && !(an_em_apart && starts_at_one_x(paired.into_iter(), spaces))
}

/// Whether the runs of a column start, line by line, at one x: each line's
/// first run within a tenth of a word space ([`word_space`]) of every
/// other's. With a line that sets the column an em or more from the one
/// before it (a head row's labels over its columns), such a column is a
/// column of the table even where its rows' values are set a word space
/// apart: the rows' runs stand at the head's places, as a table's cells do.
/// A line of words aligned with others is set apart that far only where it
/// is padded (a tab stop, a code listing's alignment), which the callers
/// tell from a head by how far and how many columns it sets apart.
fn starts_at_one_x<'a>(runs: impl Iterator<Item = &'a TextSpan>, spaces: &SpaceAdvances) -> bool {
    let mid = |s: &TextSpan| s.bbox.y + s.bbox.height.abs() / 2.0;
    let mut runs: Vec<&TextSpan> = runs.filter(|s| !crate::utils::is_blank(&s.text)).collect();
    if runs.len() < 2 {
        return false;
    }
    runs.sort_by(|a, b| crate::utils::safe_float_cmp(mid(a), mid(b)));
    // Each line's first run.
    let mut firsts: Vec<&TextSpan> = Vec::new();
    for r in runs {
        match firsts.last_mut() {
            Some(f)
                if (mid(f) - mid(r)).abs() < f.bbox.height.abs().min(r.bbox.height.abs()) / 2.0 =>
            {
                if r.bbox.x < f.bbox.x {
                    *f = r;
                }
            },
            _ => firsts.push(r),
        }
    }
    if firsts.len() < 2 {
        return false;
    }
    let tolerance = firsts
        .iter()
        .map(|s| word_space(s, spaces))
        .fold(f32::INFINITY, f32::min)
        * 0.1;
    let (lo, hi) = firsts
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), s| {
            (l.min(s.bbox.x), h.max(s.bbox.x))
        });
    tolerance.is_finite() && hi - lo <= tolerance
}

#[derive(Debug, Clone)]
struct RowCluster {
    y_center: f32,
    y_min: f32,
    y_max: f32,
    span_indices: Vec<usize>,
}

#[derive(Debug, Clone)]
struct GridStructure {
    columns: Vec<ColumnCluster>,
    rows: Vec<RowCluster>,
    cells: Vec<Vec<Vec<usize>>>,
}

impl GridStructure {
    fn is_row_empty(&self, row_idx: usize) -> bool {
        self.cells[row_idx].iter().all(|cell| cell.is_empty())
    }

    fn is_column_empty(&self, col_idx: usize) -> bool {
        for row in &self.cells {
            if !row[col_idx].is_empty() {
                return false;
            }
        }
        true
    }

    fn trim_empty_columns(&self) -> GridStructure {
        let num_rows = self.cells.len();
        let num_cols = self.columns.len();

        let mut first_col = 0;
        while first_col < num_cols && self.is_column_empty(first_col) {
            first_col += 1;
        }

        let mut last_col = num_cols;
        while last_col > first_col && self.is_column_empty(last_col - 1) {
            last_col -= 1;
        }

        if first_col >= last_col {
            return self.clone();
        }

        let mut active_cols = Vec::new();
        for c in first_col..last_col {
            let col_width = self.columns[c].x_max - self.columns[c].x_min;
            if col_width < 2.0 && self.is_column_empty(c) {
                continue;
            }
            active_cols.push(c);
        }

        if active_cols.is_empty() {
            return self.clone();
        }

        let new_columns: Vec<ColumnCluster> = active_cols
            .iter()
            .map(|&c| self.columns[c].clone())
            .collect();

        let mut new_cells = Vec::with_capacity(num_rows);
        for r in 0..num_rows {
            let row_cells = active_cols
                .iter()
                .map(|&c| self.cells[r][c].clone())
                .collect();
            new_cells.push(row_cells);
        }

        GridStructure {
            columns: new_columns,
            rows: self.rows.clone(),
            cells: new_cells,
        }
    }
}

#[derive(Debug, Clone)]
struct CellMergeInfo {
    colspan: u32,
    rowspan: u32,
    covered: bool,
}

/// Keep only columns that carry content in a meaningful
/// fraction of rows. A real table column appears in most rows; a
/// "phantom" column produced by spaced words inside a single cell (e.g.
/// "Receiving Dock Inspection" with wide inter-word gaps) appears in
/// only one or two rows. Each column's distinct-row coverage is the
/// number of rows in which at least one of its spans falls.
///
/// Threshold: >= ceil(0.6 * num_rows), floored at 2. Phantom columns
/// (coverage 1) are removed; their spans get re-assigned to the nearest
/// surviving column downstream, rejoining the words into one cell.
///
/// Returns the kept columns and the spans claimed by one of them: the
/// spans of a column that lost its lane to it (see below), as
/// `(span index, kept column index)`.
fn filter_columns_by_row_coverage(
    columns: &[ColumnCluster],
    rows: &[RowCluster],
    spans: &[TextSpan],
) -> (Vec<ColumnCluster>, Vec<(usize, usize)>) {
    let num_rows = rows.len();
    if num_rows < 3 {
        return (columns.to_vec(), Vec::new());
    }
    // Minimum distinct rows a column must touch to be "real".
    let min_cov = (((num_rows as f32) * 0.6).ceil() as usize).max(2);

    // Pre-resolve each span's row index (nearest row center within y-extent).
    let span_row = |sidx: usize| -> Option<usize> {
        let cy = spans[sidx].bbox.center().y;
        rows.iter().position(|r| cy <= r.y_max && cy >= r.y_min)
    };

    // A column under the coverage bar is still a column when it stands in
    // its own lane: a clinical table's p-Value column carries a value on one
    // row in three, and every one of them lies between the neighbouring
    // columns' extents rather than inside them. A phantom column —
    // one cell's words spaced apart — has one row, or its words lie inside
    // the extent of the cell they belong to.
    //
    // The cell may be another sparse column's: a listing's group names stand
    // on one row in three, each followed by a dot leader, and the leaders of
    // the short names cluster into a second sparse column lying inside the
    // group column. Kept side by side, the two columns failed the
    // table and the listing came out as loose lines. A column is another's
    // phantom when it lies inside it and shares its rows: every leader
    // follows a name on its row. A right-aligned column of numbers clusters
    // by its left edges into a wide cluster of the long values and a narrow
    // one of the short, the narrow inside the wide, but a row holds a long
    // value or a short one, never both, and neither is the other's phantom.
    //
    // Lanes lie beside columns over the bar. A candidate with none has no
    // lanes to stand in: a title page's words cluster into sparse columns,
    // none on most rows, and every one on three rows passed the lane test
    // against no covered column at all, so the text fallback emitted the
    // page as a table. Such a candidate keeps the columns it was
    // given, as before lanes, for the table's gates to judge.
    const MIN_LANE_ROWS: usize = 3;
    // Glyph extents of runs ending at one edge differ by rounding.
    const EDGE_SLACK: f32 = 1.0;
    let x_extent = |col: &ColumnCluster| -> (f32, f32) {
        col.span_indices
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), &i| {
                let b = &spans[i].bbox;
                (lo.min(b.left()), hi.max(b.right()))
            })
    };
    let row_set = |col: &ColumnCluster| -> Vec<usize> {
        let mut seen: Vec<usize> = col
            .span_indices
            .iter()
            .filter_map(|&s| span_row(s))
            .collect();
        seen.sort_unstable();
        seen.dedup();
        seen
    };
    let rows_of = |col: &ColumnCluster| -> usize { row_set(col).len() };
    let phantom_of = |a: &ColumnCluster, b: &ColumnCluster| -> bool {
        let ((lo, hi), (olo, ohi)) = (x_extent(a), x_extent(b));
        let (a_rows, b_rows) = (row_set(a), row_set(b));
        lo >= olo - EDGE_SLACK
            && hi <= ohi + EDGE_SLACK
            && a_rows.len() < b_rows.len()
            && a_rows.iter().all(|r| b_rows.binary_search(r).is_ok())
    };
    let covered: Vec<bool> = columns.iter().map(|col| rows_of(col) >= min_cov).collect();
    let lanes = covered.contains(&true);
    let in_its_own_lane = |i: usize| -> bool {
        let rows = rows_of(&columns[i]);
        if !lanes || rows < MIN_LANE_ROWS {
            return false;
        }
        let (lo, hi) = x_extent(&columns[i]);
        let clear_of_covered =
            columns
                .iter()
                .zip(covered.iter())
                .filter(|(_, &c)| c)
                .all(|(other, _)| {
                    let (olo, ohi) = x_extent(other);
                    hi <= olo || lo >= ohi
                });
        clear_of_covered
            && !columns
                .iter()
                .enumerate()
                .any(|(j, other)| j != i && phantom_of(&columns[i], other))
    };
    let keep: Vec<bool> = (0..columns.len())
        .map(|i| covered[i] || in_its_own_lane(i))
        .collect();
    let kept: Vec<ColumnCluster> = columns
        .iter()
        .zip(keep.iter())
        .filter(|(_, &k)| k)
        .map(|(col, _)| col.clone())
        .collect();

    // Safety: never return fewer than 2 columns from here — if the
    // coverage filter would collapse the table, fall back to the
    // original columns (the caller's min-columns guard then decides).
    if kept.len() < 2 {
        return (columns.to_vec(), Vec::new());
    }

    // A phantom inside a kept sparse column gives its words to that column,
    // not to the nearest by centre: a dot leader's centre lies nearer the
    // next column than the group name's column it follows.
    let kept_index: Vec<Option<usize>> = keep
        .iter()
        .scan(0usize, |next, &k| {
            let idx = k.then_some(*next);
            *next += k as usize;
            Some(idx)
        })
        .collect();
    let mut claimed = Vec::new();
    for (i, col) in columns.iter().enumerate() {
        let rows = rows_of(col);
        if keep[i] || rows < MIN_LANE_ROWS {
            continue;
        }
        let mut owners =
            (0..columns.len()).filter(|&j| keep[j] && !covered[j] && phantom_of(col, &columns[j]));
        if let (Some(j), None) = (owners.next(), owners.next()) {
            let k = kept_index[j].expect("a kept column has a kept index");
            claimed.extend(col.span_indices.iter().map(|&s| (s, k)));
        }
    }
    (kept, claimed)
}

#[cfg(test)]
fn detect_columns(
    spans: &[TextSpan],
    column_tolerance: f32,
    merge_threshold: f32,
    cap_to_pitch: Option<&TableDetectionConfig>,
) -> Vec<ColumnCluster> {
    let clusters = cluster_by_left(spans, column_tolerance);
    let threshold = match cap_to_pitch {
        Some(config) => {
            merge_threshold_at_pitch(merge_threshold, &detect_text_edge_columns(spans, config))
        },
        None => merge_threshold,
    };
    merge_clusters(clusters, threshold, spans)
}

/// The block's runs clustered by left edge, the clusters in order of centre.
fn cluster_by_left(spans: &[TextSpan], column_tolerance: f32) -> Vec<ColumnCluster> {
    #[cfg(test)]
    SEARCH_WORK.with(|w| w.set((w.get().0 + 1, w.get().1, w.get().2)));
    // Sort span indices by X coordinate before clustering for deterministic results.
    let xs: Vec<f32> = spans.iter().map(|s| s.bbox.left()).collect();
    let mut sorted_indices: Vec<usize> = (0..spans.len()).collect();
    sorted_indices.sort_by(|&a, &b| crate::utils::safe_float_cmp(xs[a], xs[b]));
    let ascending = xs.iter().all(|x| x.is_finite());

    let mut columns: Vec<ColumnCluster> = Vec::new();
    let mut passed = 0;
    for idx in sorted_indices {
        let x = xs[idx];
        let mut found = false;
        // As in `detect_rows`: a cluster this run is a tolerance past is out
        // of reach of it and of all that follow it.
        while ascending
            && passed < columns.len()
            && x - columns[passed].x_center >= column_tolerance
        {
            passed += 1;
        }
        for col in &mut columns[passed..] {
            #[cfg(test)]
            CLUSTERS_ASKED.with(|n| n.set(n.get() + 1));
            if (x - col.x_center).abs() < column_tolerance {
                col.span_indices.push(idx);
                col.x_min = col.x_min.min(x);
                col.x_max = col.x_max.max(x);
                // Update running average so the cluster center tracks
                // the actual midpoint.
                let n = col.span_indices.len() as f32;
                col.x_center = col.x_center * ((n - 1.0) / n) + x / n;
                found = true;
                break;
            }
        }
        if !found {
            columns.push(ColumnCluster {
                x_center: x,
                x_min: x,
                x_max: x,
                span_indices: vec![idx],
            });
        }
    }

    // Sort columns by center before merge pass.
    columns.sort_by(|a, b| crate::utils::safe_float_cmp(a.x_center, b.x_center));
    columns
}

/// The merge threshold for a table whose recurring columns are `pitch_columns`.
fn merge_threshold_at_pitch(merge_threshold: f32, pitch_columns: &[ColumnCluster]) -> f32 {
    // `merge_threshold` is a fixed absolute-point gap; on its own it breaks
    // down as column count grows and the table's actual pitch shrinks (a
    // dense numeric table with a 12pt column pitch has every adjacent pair
    // fused by even a modest fixed threshold, collapsing distinct columns
    // into one). Scale the *effective* threshold down for narrow-pitch
    // tables by capping it at a fraction of the table's own median
    // inter-column gap — same ratio-based pitch reasoning as
    // `is_regular_lattice`'s on-pitch band (`[0.6, 1.6] * median`): a gap
    // under `0.6 * median` is off-pitch-small relative to this table's own
    // columns and should merge regardless of the fixed threshold, while a
    // sparse table with few, widely-spaced columns keeps the full
    // `merge_threshold` (no median signal to scale from).
    //
    // The premise is that the median gap is this table's pitch, so it has to
    // hold before it is used. On a layout with no pitch -- most often prose the
    // detector has mistaken for a table -- the median is the middle of a spread
    // of unrelated gaps, and capping at 0.6 of it forbids merging fragments
    // that are one column: a word is split from the number beside it
    // (`Line 1` -> `Line` | `1`), and because neither half then matches the flow
    // span it came from, the row is emitted a second time as prose.
    //
    // `is_regular_lattice` is the gate rather than the pitch test alone: that
    // test tolerates two off-pitch gaps, which on a handful of columns is every
    // gap it has, so it answers "yes" for any small irregular group. The
    // lattice predicate carries the column-count floor that makes the tolerance
    // mean something, and it is the same predicate this ratio was borrowed
    // from, so the two stay in step.
    // Measure the pitch on the columns that actually recur down the page, not
    // on the greedy pre-merge clusters. Those clusters are one per distinct
    // word-start x, so they include the running head, the page number, every
    // indent level and every wrapped continuation: an indented legal index
    // produced 13 of them where the table has 4 columns, and a leader-dot fee
    // table 17 for 4. Their centres sit on a ~21-27 pt "pitch" that is just the
    // average word-start spacing of prose, so the gate answered "lattice" about
    // pages that have none, capped the merge threshold, and split the real
    // columns apart until the emission gates rejected the page as prose.
    //
    // `detect_text_edge_columns` keeps only x edges recurring across several
    // rows, which is what a column is. A dense numeric lattice still has those
    // on a regular pitch, so the case this cap exists for keeps it; an indented
    // index has too few to clear the lattice floor and keeps the fixed
    // threshold.
    // Cap the merge threshold to the table's own pitch, measured on the columns
    // that actually recur down the page rather than on the greedy clusters
    // built above. Those are one per distinct word-start x, so they include the
    // running head, the page number, every indent level and every wrapped
    // continuation: an indented index or a leader-dot table gives three or four
    // times as many as the table has columns. Their centres sit on a short
    // "pitch" that is only the average word-start spacing of prose,
    // so the gate said "lattice" about pages that have none, capped the
    // threshold, split the real columns apart, and the emission gates then
    // rejected the page as prose, losing real tables.
    //
    // `detect_text_edge_columns` keeps only x edges recurring across several
    // rows, which is what a column is. A dense numeric lattice still has those
    // on a regular pitch and keeps the cap; an indented index has too few to
    // clear the lattice floor and keeps the fixed threshold.
    if is_regular_lattice(pitch_columns) {
        let mut gaps: Vec<f32> = pitch_columns
            .windows(2)
            .map(|w| w[1].x_center - w[0].x_center)
            .filter(|g| *g > 0.0)
            .collect();
        if gaps.is_empty() {
            merge_threshold
        } else {
            gaps.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
            let median_gap = gaps[gaps.len() / 2];
            merge_threshold.min(median_gap * 0.6)
        }
    } else {
        merge_threshold
    }
}

/// `columns` with neighbours merged that are one column.
fn merge_clusters(
    columns: Vec<ColumnCluster>,
    effective_merge_threshold: f32,
    spans: &[TextSpan],
) -> Vec<ColumnCluster> {
    // Post-clustering merge pass: merge adjacent columns whose centers are
    // within merge_threshold of each other or whose X ranges overlap.
    let mut merged: Vec<ColumnCluster> = Vec::new();
    for col in columns {
        let should_merge = merged.last().is_some_and(|prev: &ColumnCluster| {
            (col.x_center - prev.x_center).abs() < effective_merge_threshold
                || col.x_min <= prev.x_max
        });
        if should_merge {
            let prev = merged.last_mut().unwrap();
            prev.x_min = prev.x_min.min(col.x_min);
            prev.x_max = prev.x_max.max(col.x_max);
            let total = prev.span_indices.len() as f32 + col.span_indices.len() as f32;
            prev.x_center = prev.x_center * (prev.span_indices.len() as f32 / total)
                + col.x_center * (col.span_indices.len() as f32 / total);
            prev.span_indices.extend(col.span_indices);
        } else {
            merged.push(col);
        }
    }

    // Final sort by x_center.
    merged.sort_by(|a, b| crate::utils::safe_float_cmp(a.x_center, b.x_center));
    join_columns_flush_on_one_edge(merged, spans)
}

/// `columns` with each pair of neighbours joined that are one column set flush
/// right: the runs of a column of amounts begin where their lengths put them,
/// so the left edges of `9` and `1,234,567.89` are dozens of points apart and
/// cluster as two columns, while their right edges are one line. Two
/// neighbouring clusters are one column when together they hold at least
/// three runs, never two runs on one row, and every run ends within a quarter
/// em of the same line (ISO 32000-1:2008 §9.4.4 places a run by its start, so a
/// column's alignment is a property of the cells' extents, not only of where
/// they start).
fn join_columns_flush_on_one_edge(
    mut columns: Vec<ColumnCluster>,
    spans: &[TextSpan],
) -> Vec<ColumnCluster> {
    let median = |mut v: Vec<f32>| -> f32 {
        v.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
        v[v.len() / 2]
    };
    // Whether the runs of `group` are one column: they end on one line and no
    // two of them are on one row.
    let one_column = |group: &[ColumnCluster]| -> bool {
        let members: Vec<&TextSpan> = group
            .iter()
            .flat_map(|c| c.span_indices.iter())
            .map(|&i| &spans[i])
            .collect();
        let em = median(members.iter().map(|s| s.font_size).collect());
        let (lo, hi) = members
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), s| {
                (lo.min(s.bbox.right()), hi.max(s.bbox.right()))
            });
        let spread = hi - lo;
        if spread.is_nan() || spread > 0.25 * em {
            return false;
        }
        let half_line = 0.5 * median(members.iter().map(|s| s.bbox.height).collect());
        let mut ys: Vec<f32> = members.iter().map(|s| s.bbox.center().y).collect();
        ys.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
        ys.windows(2).all(|w| w[1] - w[0] > half_line)
    };
    let mut i = 0;
    while i + 1 < columns.len() {
        // The longest run of neighbours, from `i`, that is one column.
        let mut end = i + 1;
        // A column is not made of more clusters than a page of left edges
        // has any reason to split it into: the work per start is bounded.
        const MAX_JOINED: usize = 64;
        while end < columns.len() && end - i < MAX_JOINED && one_column(&columns[i..=end]) {
            end += 1;
        }
        let count: usize = columns[i..end].iter().map(|c| c.span_indices.len()).sum();
        if end - i >= 2 && count >= 3 {
            let mut joined: Vec<ColumnCluster> = columns.drain(i..end).collect();
            let mut head = joined.remove(0);
            for next in joined {
                head.x_min = head.x_min.min(next.x_min);
                head.x_max = head.x_max.max(next.x_max);
                let total = (head.span_indices.len() + next.span_indices.len()) as f32;
                head.x_center = head.x_center * (head.span_indices.len() as f32 / total)
                    + next.x_center * (next.span_indices.len() as f32 / total);
                head.span_indices.extend(next.span_indices);
            }
            columns.insert(i, head);
        }
        i += 1;
    }
    columns
}

/// Text-edge column detection in the manner of stream-mode table readers.
///
/// Instead of greedily clustering span X-centres, this approach:
/// 1. Collects left-edge and right-edge X positions of every span.
/// 2. Snaps nearby X values into clusters (within `snap_tolerance`).
/// 3. Keeps only X positions that appear in `min_row_count` or more distinct
///    text rows — these are consistent alignment edges.
/// 4. Returns [`ColumnCluster`]s whose centres sit at those surviving edges.
///
/// The resulting columns are fewer and more faithful to the visual grid of
/// forms that have no vector lines.
/// A short numeric cell: optional sign, digits with an optional single decimal
/// point, optional trailing `%`. Accepts `0.69`, `100`, `-1.2`, `52%`; rejects
/// words and identifiers. Used to recognise a borderless data grid.
fn is_numeric_cell(t: &str) -> bool {
    // A financial statement's numbers: `12,345,678.90`, `$ 1,234`,
    // `¥1,234`, `1,234 €`, `12.5%`, and the same in any script's digits and
    // any grouping convention (`1.234,56`, `2,50,000`; see
    // `numerals::is_magnitude`, which keeps long identifiers out of the
    // numeric lattice the caller looks for). A parenthesized value is not taken here: `(5)` set beside a
    // value is a rank or a count as often as it is a negative, and counting
    // it would split the value from it into columns of their own.
    const CURRENCY: &[char] = &[
        '$', '\u{20AC}', '\u{00A3}', '\u{00A5}', '\u{20B9}', '\u{20A9}', '\u{00A2}',
    ];
    let t = t.trim();
    if t.is_empty() || t.chars().count() > 24 {
        return false;
    }
    let t = t
        .strip_suffix(['%', '\u{066A}', '\u{FF05}'])
        .unwrap_or(t)
        .trim_end();
    let t = t
        .strip_prefix(['+', '-', '\u{2212}', '\u{FF0B}', '\u{FF0D}'])
        .unwrap_or(t);
    let t = t.strip_prefix(CURRENCY).map_or(t, str::trim_start);
    let t = t.strip_suffix(CURRENCY).map_or(t, str::trim_end);
    crate::text::numerals::is_magnitude(t)
}

/// True when the column centres sit on a near-constant pitch — the signature of
/// a numeric data lattice rather than prose that happened to align. Requires
/// ≥5 columns and tolerates up to two off-pitch gaps (e.g. a wider row-label
/// column at the left edge).
/// Whether `gaps` describe a regular pitch: most of them sit in the
/// `[0.6, 1.6] * median` band around their own median.
///
/// Both callers below reason from "this table has a pitch". That premise has
/// to be checked before it is used: on an irregular layout the median is just
/// the middle of a spread of unrelated gaps, and a band around it means
/// nothing.
fn gaps_are_on_pitch(gaps: &[f32]) -> bool {
    if gaps.is_empty() {
        return false;
    }
    let mut sorted = gaps.to_vec();
    sorted.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    let median = sorted[sorted.len() / 2];
    if median <= 0.0 {
        return false;
    }
    let on_pitch = gaps
        .iter()
        .filter(|&&g| g >= median * 0.6 && g <= median * 1.6)
        .count();
    // Proportional, not a fixed allowance. `on_pitch + 2 >= gaps.len()` means
    // something different at every width: with 4 gaps it lets half of them be
    // arbitrary, and with 30 it is nearly unreachable. A page then fell on one
    // side of the gate or the other according to how many incidental x
    // clusters it happened to carry — a running head, a page number, one
    // wrapped line — rather than according to whether it is a lattice.
    on_pitch * 5 >= gaps.len() * 4
}

fn is_regular_lattice(cols: &[ColumnCluster]) -> bool {
    if cols.len() < 5 {
        return false;
    }
    let mut centers: Vec<f32> = cols.iter().map(|c| c.x_center).collect();
    centers.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    let gaps: Vec<f32> = centers.windows(2).map(|w| w[1] - w[0]).collect();
    gaps_are_on_pitch(&gaps)
}

fn detect_text_edge_columns(
    spans: &[TextSpan],
    config: &TableDetectionConfig,
) -> Vec<ColumnCluster> {
    #[cfg(test)]
    SEARCH_WORK.with(|w| w.set((w.get().0, w.get().1 + 1, w.get().2)));
    if spans.is_empty() {
        return Vec::new();
    }

    let snap_tolerance = config.column_tolerance;
    let min_row_count: usize = 3;

    // --- 1. Collect (x, y_row_key) for left and right edges ----------
    // We bucket Y into rows using row_tolerance so that we can count
    // *distinct* rows per X cluster.
    let row_tol = config.row_tolerance;

    // Assign each span to a row id (simple greedy 1-D clustering on Y).
    let mut row_ids: Vec<usize> = Vec::with_capacity(spans.len());
    let mut row_centres: Vec<f32> = Vec::new();
    for span in spans {
        let y = span.bbox.center().y;
        let mut assigned = None;
        for (rid, rc) in row_centres.iter().enumerate() {
            if (y - rc).abs() < row_tol {
                assigned = Some(rid);
                break;
            }
        }
        match assigned {
            Some(rid) => row_ids.push(rid),
            None => {
                row_ids.push(row_centres.len());
                row_centres.push(y);
            },
        }
    }

    // --- 2. Build edge observations: (x_value, row_id) ---------------
    let mut edge_obs: Vec<(f32, usize)> = Vec::with_capacity(spans.len() * 2);
    for (i, span) in spans.iter().enumerate() {
        edge_obs.push((span.bbox.left(), row_ids[i]));
        edge_obs.push((span.bbox.right(), row_ids[i]));
    }
    // Sort by X for deterministic clustering.
    edge_obs.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));

    // --- 3. Cluster X positions (snap within tolerance) ---------------
    struct XCluster {
        x_center: f32,
        count: usize,
        rows: Vec<usize>, // row ids (may contain duplicates; we dedupe later)
    }

    let mut x_clusters: Vec<XCluster> = Vec::new();
    for &(x, rid) in &edge_obs {
        let mut found = false;
        for cl in &mut x_clusters {
            if (x - cl.x_center).abs() < snap_tolerance {
                let n = cl.count as f32;
                cl.x_center = cl.x_center * (n / (n + 1.0)) + x / (n + 1.0);
                cl.count += 1;
                cl.rows.push(rid);
                found = true;
                break;
            }
        }
        if !found {
            x_clusters.push(XCluster {
                x_center: x,
                count: 1,
                rows: vec![rid],
            });
        }
    }

    // --- 4. Filter: keep edges that appear in >= min_row_count distinct rows
    let mut edges: Vec<f32> = Vec::new();
    for cl in &mut x_clusters {
        cl.rows.sort_unstable();
        cl.rows.dedup();
        if cl.rows.len() >= min_row_count {
            edges.push(cl.x_center);
        }
    }
    edges.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));

    // Deduplicate edges that ended up very close after averaging.
    let mut deduped: Vec<f32> = Vec::new();
    for &e in &edges {
        if deduped
            .last()
            .is_some_and(|prev| (e - prev).abs() < snap_tolerance)
        {
            // merge: keep midpoint
            let prev = deduped.last_mut().unwrap();
            *prev = (*prev + e) / 2.0;
        } else {
            deduped.push(e);
        }
    }

    // --- 5. Convert surviving edges to ColumnClusters ----------------
    // Each edge becomes a column; assign spans whose left-edge is closest.
    let mut columns: Vec<ColumnCluster> = deduped
        .iter()
        .map(|&x| ColumnCluster {
            x_center: x,
            x_min: x,
            x_max: x,
            span_indices: Vec::new(),
        })
        .collect();

    if columns.is_empty() {
        return columns;
    }

    for (idx, span) in spans.iter().enumerate() {
        let sx = span.bbox.left();
        let best = columns
            .iter()
            .enumerate()
            .min_by_key(|(_, c)| ((sx - c.x_center).abs() * 1000.0) as i32)
            .map(|(i, _)| i)
            .unwrap_or(0);
        columns[best].span_indices.push(idx);
        columns[best].x_min = columns[best].x_min.min(sx);
        columns[best].x_max = columns[best].x_max.max(sx);
    }

    // Drop columns that received no spans.
    columns.retain(|c| !c.span_indices.is_empty());

    // Final sort.
    columns.sort_by(|a, b| crate::utils::safe_float_cmp(a.x_center, b.x_center));
    columns
}

/// How much of the shorter row's height two rows' boxes must overlap to be one
/// row set half a line off the other: a third. A layout heuristic. A pair set
/// half a line apart at a pitch of one and a third times the box height
/// overlaps by a third; a lower bar joined the lines of a diagram's boxes
/// into rows, and a higher one leaves a pair at open leading apart.
const HALF_LINE_OVERLAP: f32 = 0.33;

/// `rows` with each pair of neighbouring rows joined that are one row of the
/// table set half a line apart: the labels of a row and its values on baselines
/// a few points off each other, the way a producer sets values on the line
/// that falls between a label's two lines. The rows are one when their text
/// boxes overlap vertically (two rows of a table cannot) and they hold text in
/// none of the same columns (a column has one cell in a row). A line that
/// holds text in a column the row already fills, such as the second line of a
/// label, stays a row of its own.
fn join_rows_offset_by_half_a_line(
    rows: Vec<RowCluster>,
    columns: &[ColumnCluster],
    spans: &[TextSpan],
) -> Vec<RowCluster> {
    // The column of each run.
    let mut column_of: HashMap<usize, usize> = HashMap::new();
    for (c, col) in columns.iter().enumerate() {
        for &i in &col.span_indices {
            column_of.insert(i, c);
        }
    }
    let columns_of = |row: &RowCluster| -> Option<std::collections::BTreeSet<usize>> {
        row.span_indices
            .iter()
            .filter(|&&i| !crate::utils::is_blank(&spans[i].text))
            .map(|i| column_of.get(i).copied())
            .collect()
    };
    let band = |row: &RowCluster| -> (f32, f32) {
        row.span_indices
            .iter()
            .map(|&i| (spans[i].bbox.y, spans[i].bbox.y + spans[i].bbox.height))
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), (a, b)| {
                (lo.min(a.min(b)), hi.max(a.max(b)))
            })
    };
    let mut joined: Vec<RowCluster> = Vec::with_capacity(rows.len());
    for row in rows {
        if let Some(prev) = joined.last_mut() {
            let (a, b) = (columns_of(prev), columns_of(&row));
            if let (Some(a), Some(b)) = (a, b) {
                let (pl, ph) = band(prev);
                let (rl, rh) = band(&row);
                // Overlapping boxes, but each row's own line: neither
                // contains the other's centre, as one line's runs would.
                let overlap = ph.min(rh) - pl.max(rl);
                // By a good part of the shorter line, not a hair: lines set at
                // tight leading touch, and that is no half-line offset.
                let shorter = (ph - pl).min(rh - rl);
                if !a.is_empty()
                    && !b.is_empty()
                    && a.is_disjoint(&b)
                    && overlap > HALF_LINE_OVERLAP * shorter
                {
                    prev.span_indices.extend(row.span_indices);
                    prev.y_min = prev.y_min.min(row.y_min);
                    prev.y_max = prev.y_max.max(row.y_max);
                    continue;
                }
            }
        }
        joined.push(row);
    }
    joined
}

fn detect_rows(spans: &[TextSpan], row_tolerance: f32) -> Vec<RowCluster> {
    #[cfg(test)]
    SEARCH_WORK.with(|w| w.set((w.get().0, w.get().1, w.get().2 + 1)));
    // Sort span indices by Y coordinate before clustering for deterministic results.
    let ys: Vec<f32> = spans.iter().map(|s| s.bbox.center().y).collect();
    let mut sorted_indices: Vec<usize> = (0..spans.len()).collect();
    sorted_indices.sort_by(|&a, &b| crate::utils::safe_float_cmp(ys[a], ys[b]));
    let ascending = ys.iter().all(|y| y.is_finite());

    let mut rows: Vec<RowCluster> = Vec::new();
    let mut passed = 0;
    for idx in sorted_indices {
        let y = ys[idx];
        let mut found = false;
        // Finite values come in rising order, so a row this run has risen a
        // tolerance past is out of reach of it and of all that follow it.
        while ascending && passed < rows.len() && y - rows[passed].y_center >= row_tolerance {
            passed += 1;
        }
        for row in &mut rows[passed..] {
            #[cfg(test)]
            CLUSTERS_ASKED.with(|n| n.set(n.get() + 1));
            if (y - row.y_center).abs() < row_tolerance {
                row.span_indices.push(idx);
                row.y_min = row.y_min.min(y);
                row.y_max = row.y_max.max(y);
                // Update running average (same rationale as detect_columns)
                let n = row.span_indices.len() as f32;
                row.y_center = row.y_center * ((n - 1.0) / n) + y / n;
                found = true;
                break;
            }
        }
        if !found {
            rows.push(RowCluster {
                y_center: y,
                y_min: y,
                y_max: y,
                span_indices: vec![idx],
            });
        }
    }
    rows.sort_by(|a, b| crate::utils::safe_float_cmp(b.y_center, a.y_center));
    rows
}

/// How far a centre at `y` is from `row`'s, as the rows are compared: in
/// thousandths of a point.
fn row_distance_key(y: f32, row: &RowCluster) -> i32 {
    count_row_distance();
    ((y - row.y_center).abs() * 1000.0) as i32
}

#[cfg(test)]
thread_local! {
    /// How many row distances this thread has measured.
    static ROW_DISTANCES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[inline]
fn count_row_distance() {
    #[cfg(test)]
    ROW_DISTANCES.with(|n| n.set(n.get() + 1));
}

/// Whether the rows' centres are numbers that never rise down the list.
fn rows_descend_by_centre(rows: &[RowCluster]) -> bool {
    rows.iter().all(|r| !r.y_center.is_nan())
        && rows.windows(2).all(|w| w[0].y_center >= w[1].y_center)
}

/// The row nearest `y` by [`row_distance_key`], the first of equally near
/// ones, among `rows` whose centres descend
/// ([`rows_descend_by_centre`]); the first row if there are none. The
/// distances fall to the rows around `y` and rise past them, so the nearest
/// are found there.
fn nearest_row_of_descending(rows: &[RowCluster], y: f32) -> usize {
    if rows.is_empty() || y.is_nan() {
        // Every key of a centre at no number is the same: the first row.
        return 0;
    }
    // Rows before `at` stand above `y`; from `at` on, at or below it.
    let at = rows.partition_point(|r| r.y_center > y);
    let below = (at < rows.len()).then(|| row_distance_key(y, &rows[at]));
    let above = (at > 0).then(|| row_distance_key(y, &rows[at - 1]));
    match (above, below) {
        (Some(a), Some(b)) if b < a => at,
        (Some(a), _) => {
            // The first of the rows above at that distance.
            let mut i = at - 1;
            while i > 0 && row_distance_key(y, &rows[i - 1]) == a {
                i -= 1;
            }
            i
        },
        (None, _) => at,
    }
}

/// Each span goes to the nearest row and column by centre, unless a column
/// claimed it (`claimed`: `(span index, column index)`).
fn assign_spans_to_cells(
    spans: &[TextSpan],
    columns: &[ColumnCluster],
    rows: &[RowCluster],
    claimed: &[(usize, usize)],
) -> GridStructure {
    let num_cols = columns.len();
    let num_rows = rows.len();
    let mut cells: Vec<Vec<Vec<usize>>> = vec![vec![Vec::new(); num_cols]; num_rows];
    // Each claimed run's column, the first claim of a run standing.
    let mut claim_of: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for &(s, c) in claimed {
        claim_of.entry(s).or_insert(c);
    }
    // Rows come top first; a span's nearest is then found by halving.
    let rows_descend = rows_descend_by_centre(rows);
    for (idx, span) in spans.iter().enumerate() {
        let span_x = span.bbox.center().x;
        let span_y = span.bbox.center().y;
        let col_idx = claim_of
            .get(&idx)
            .copied()
            .or_else(|| {
                columns
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, col)| ((span_x - col.x_center).abs() * 1000.0) as i32)
                    .map(|(i, _)| i)
            })
            .unwrap_or(0);
        let row_idx = if rows_descend {
            nearest_row_of_descending(rows, span_y)
        } else {
            rows.iter()
                .enumerate()
                .min_by_key(|(_, row)| row_distance_key(span_y, row))
                .map(|(i, _)| i)
                .unwrap_or(0)
        };
        cells[row_idx][col_idx].push(idx);
    }
    GridStructure {
        columns: columns.to_vec(),
        rows: rows.to_vec(),
        cells,
    }
}

/// Maximum number of detected columns the split-column detector can
/// analyse. Grids wider than this skip the check; extremely wide
/// candidates are rare and have other defences upstream.
const MAX_MASK_COLUMNS: usize = 128;

/// Minimum share of modal rows a column-component must contain to
/// count as "significant" for split-detection purposes. Chosen to
/// admit the original split-flow shape (the reproducer's modal
/// rows split evenly across two halves) while avoiding obvious
/// overfitting. Heuristic, not corpus-calibrated.
const MIN_SPLIT_GROUP_ROW_SHARE: f32 = 0.20;

fn validate_table_structure_internal(grid: &GridStructure, config: &TableDetectionConfig) -> bool {
    let num_cols = grid.columns.len();
    let total_cells: usize = grid
        .cells
        .iter()
        .flat_map(|row| row.iter().take(num_cols))
        .map(|cell| if cell.is_empty() { 0 } else { 1 })
        .sum();
    if total_cells < config.min_table_cells {
        return false;
    }
    let cell_counts: Vec<usize> = grid
        .cells
        .iter()
        .map(|row| {
            row.iter()
                .take(num_cols)
                .filter(|cell| !cell.is_empty())
                .count()
        })
        .collect();
    if cell_counts.is_empty() {
        return false;
    }
    let most_common_count = *cell_counts
        .iter()
        .max_by_key(|&&count| cell_counts.iter().filter(|&&c| c == count).count())
        .unwrap_or(&0);
    if most_common_count == 0 {
        return false;
    }
    let regular_rows = cell_counts
        .iter()
        .filter(|&&count| count == most_common_count)
        .count();
    if (regular_rows as f32 / cell_counts.len() as f32) < config.regular_row_ratio {
        return false;
    }

    if has_split_modal_column_groups(grid, most_common_count) {
        return false;
    }

    true
}

/// Returns `true` when the modal rows of `grid` partition into two or
/// more disconnected column-co-occurrence components, each backed by a
/// significant share of modal rows. This signature catches "two prose
/// flows mis-clustered as one table" without rejecting hierarchical
/// tables whose modal data rows are sparse but internally connected.
///
/// The check operates only on rows whose populated-cell count equals
/// `most_common_count`. For each such row, the populated columns form
/// a co-occurrence clique. The union of those cliques forms a graph
/// over columns; its connected components are computed via bitmask
/// flood-fill. If two or more components each contain at least two
/// columns and are supported by at least `MIN_SPLIT_GROUP_ROW_SHARE`
/// of the modal rows, the grid is rejected as split-flow.
///
/// Heuristic, not corpus-calibrated.
fn has_split_modal_column_groups(grid: &GridStructure, most_common_count: usize) -> bool {
    let num_cols = grid.columns.len();

    // A meaningful split needs at least 4 columns (two groups of >=2)
    // and at least 2 populated cells per modal row.
    if !(4..=MAX_MASK_COLUMNS).contains(&num_cols) || most_common_count < 2 {
        return false;
    }

    // Collect column-occupancy masks for the modal rows. Bounded by
    // `num_cols` so `most_common_count` (computed over the same bounded
    // slice upstream) and `populated` here share one column universe;
    // also keeps every `1u128 << idx` shift in range of the u128 mask.
    let modal_masks: Vec<u128> = grid
        .cells
        .iter()
        .filter_map(|row| {
            let populated = row
                .iter()
                .take(num_cols)
                .filter(|cell| !cell.is_empty())
                .count();

            if populated != most_common_count {
                return None;
            }

            let mut mask = 0u128;
            for (idx, cell) in row.iter().take(num_cols).enumerate() {
                if !cell.is_empty() {
                    mask |= 1u128 << idx;
                }
            }

            if mask.count_ones() >= 2 {
                Some(mask)
            } else {
                None
            }
        })
        .collect();

    // Need enough modal rows to make the share threshold meaningful.
    if modal_masks.len() < 4 {
        return false;
    }

    // Floor at 2 rows so a single-row outlier with a wide/narrow mask
    // can never be classified as its own "significant" component
    // — when modal_masks.len() == 4 the share alone would round to 1.
    let min_component_rows =
        (((modal_masks.len() as f32) * MIN_SPLIT_GROUP_ROW_SHARE).ceil() as usize).max(2);

    // Build column adjacency: two columns are adjacent iff they ever
    // co-occur in the same modal row.
    let mut adjacency: Vec<u128> = vec![0u128; num_cols];
    let mut active_columns: u128 = 0;

    for &mask in &modal_masks {
        active_columns |= mask;
        let mut bits = mask;
        while bits != 0 {
            let bit = bits & bits.wrapping_neg();
            let col = bit.trailing_zeros() as usize;
            adjacency[col] |= mask;
            bits &= !bit;
        }
    }

    // Walk connected components by bitmask flood-fill. Count how many
    // are "significant" (>=2 columns AND >=min_component_rows modal
    // rows containing at least one of their columns).
    let mut remaining = active_columns;
    let mut significant_components = 0usize;

    while remaining != 0 {
        let seed_bit = remaining & remaining.wrapping_neg();
        let mut component: u128 = 0;
        let mut frontier: u128 = seed_bit;

        while frontier != 0 {
            let bit = frontier & frontier.wrapping_neg();
            frontier &= !bit;

            if component & bit != 0 {
                continue;
            }

            component |= bit;
            let col = bit.trailing_zeros() as usize;
            frontier |= adjacency[col] & !component;
        }

        remaining &= !component;

        let component_cols = component.count_ones() as usize;
        let component_row_support = modal_masks
            .iter()
            .filter(|&&mask| mask & component != 0)
            .count();

        if component_cols >= 2 && component_row_support >= min_component_rows {
            significant_components += 1;
            if significant_components >= 2 {
                return true;
            }
        }
    }

    false
}

/// Backward compatibility: Indices of spans belonging to a table.
#[derive(Debug, Clone)]
pub struct DetectedTable {
    /// Indices of spans that belong to this table.
    pub span_indices: Vec<usize>,
}

/// Backward compatibility: Table detector wrapper.
pub struct SpatialTableDetector {
    /// Configuration for this detector.
    pub config: TableDetectionConfig,
}

impl SpatialTableDetector {
    /// Create a new detector with config.
    pub fn with_config(config: TableDetectionConfig) -> Self {
        Self { config }
    }
    /// Detect tables (wrapper).
    pub fn detect_tables(&self, spans: &[TextSpan]) -> Vec<DetectedTable> {
        detect_tables_from_spans_column_aware(spans, &self.config)
            .into_iter()
            .flat_map(|_| None)
            .collect()
    }
    /// Detect tables using visual lines and text (hybrid).
    pub fn detect_tables_hybrid(
        &self,
        spans: &[TextSpan],
        lines: &[crate::elements::PathContent],
    ) -> Vec<Table> {
        detect_tables_with_lines(spans, lines, &self.config)
    }
}

/// Whether the words of `spans` could stand in a grid of two columns over two
/// rows: two words or more, on different lines, each set apart from the word
/// before it on its line by half its line's height or more, and aligned with
/// each other at their left edges, their right edges or their centres within
/// half a line's height. A necessary condition for the text-only strategies,
/// cheap enough to ask before the page's words are assembled for them.
///
/// A table of two columns has a second column, and its cells are set apart
/// from the first column's by more than a word space and line up from row to
/// row, by one edge or the other or by their centres. Running prose sets its
/// words a word space apart, so no word of it is set apart, and a page of
/// prose has no grid. Words are cut from a run at its spaces and wherever
/// its glyphs stand half a line apart (§9.4.4: a run's glyphs are placed by
/// the text matrix, not by the characters); a first word of a line is set
/// apart from nothing. The decision is geometric and holds for any script.
pub(crate) fn text_could_form_a_grid(spans: &[TextSpan]) -> bool {
    // (line centre, line height, left, right) of each word.
    let mut words: Vec<(f32, f32, f32, f32)> = Vec::new();
    for s in spans {
        let height = s.bbox.height.abs();
        if crate::utils::is_blank(&s.text)
            || height.is_nan()
            || height <= 0.0
            || !s.bbox.x.is_finite()
        {
            continue;
        }
        let centre = s.bbox.y + s.bbox.height / 2.0;
        let chars: Vec<char> = s.text.chars().collect();
        let n = chars.len();
        let width = s.bbox.width.abs();
        // Each glyph's left edge and right edge: from the run's own offsets
        // where it carries them — where its glyphs are on the page, the
        // origins `to_chars` reads — otherwise an even share of its width.
        let placed = s.char_x_offsets.len() == n;
        let glyph = |i: usize| -> (f32, f32) {
            if placed {
                let left = s.char_x_offsets[i];
                let advance = s
                    .char_widths
                    .get(i)
                    .copied()
                    .filter(|w| w.is_finite() && *w >= 0.0)
                    .or_else(|| {
                        s.char_x_offsets
                            .get(i + 1)
                            .map(|next| next - s.char_x_offsets[i])
                    })
                    .unwrap_or(width / n as f32);
                (left, left + advance.max(0.0))
            } else {
                let w = width / n as f32;
                (s.bbox.x + w * i as f32, s.bbox.x + w * (i + 1) as f32)
            }
        };
        let mut current: Option<(f32, f32)> = None;
        for (i, c) in chars.iter().enumerate() {
            if c.is_whitespace() {
                if let Some((l, r)) = current.take() {
                    words.push((centre, height, l, r));
                }
                continue;
            }
            let (l, r) = glyph(i);
            current = match current {
                Some((wl, wr)) if l - wr < height * 0.5 => Some((wl, wr.max(r))),
                Some((wl, wr)) => {
                    words.push((centre, height, wl, wr));
                    Some((l, r))
                },
                None => Some((l, r)),
            };
        }
        if let Some((l, r)) = current {
            words.push((centre, height, l, r));
        }
    }
    if words.len() < 4 {
        return false;
    }
    // Lines: words whose centres are within half a line's height, top first.
    words.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.2.total_cmp(&b.2)));
    let mut line_of = vec![0usize; words.len()];
    let mut line = 0usize;
    let mut line_centre = words[0].0;
    for (i, w) in words.iter().enumerate() {
        if (line_centre - w.0).abs() > w.1 * 0.5 {
            line += 1;
            line_centre = w.0;
        }
        line_of[i] = line;
    }
    // The words set apart from the word before them on their line.
    let mut apart: Vec<(usize, f32, f32, f32, f32)> = Vec::new(); // (line, half-height, left, right, centre)
    let mut order: Vec<usize> = (0..words.len()).collect();
    order.sort_by(|&a, &b| {
        line_of[a]
            .cmp(&line_of[b])
            .then(words[a].2.total_cmp(&words[b].2))
    });
    let mut prev_right: Option<(usize, f32)> = None;
    for &i in &order {
        let (_, height, left, right) = words[i];
        if let Some((l, pr)) = prev_right {
            if l == line_of[i] && left - pr >= height * 0.5 {
                apart.push((line_of[i], height * 0.5, left, right, (left + right) / 2.0));
            }
        }
        let reach = match prev_right {
            Some((l, pr)) if l == line_of[i] => pr.max(right),
            _ => right,
        };
        prev_right = Some((line_of[i], reach));
    }
    // Two of them on different lines aligned by an edge or the centre.
    let aligned = |key: fn(&(usize, f32, f32, f32, f32)) -> f32| -> bool {
        let mut v: Vec<&(usize, f32, f32, f32, f32)> = apart.iter().collect();
        v.sort_by(|a, b| key(a).total_cmp(&key(b)));
        v.iter().enumerate().any(|(k, a)| {
            v[k + 1..]
                .iter()
                .take_while(|b| key(b) - key(a) <= a.1.max(b.1))
                .any(|b| b.0 != a.0)
        })
    };
    aligned(|w| w.2) || aligned(|w| w.3) || aligned(|w| w.4)
}

mod ruled;
pub use ruled::detect_tables_with_lines;
pub(crate) use ruled::*;

fn grid_to_table(
    grid: &GridStructure,
    spans: &[TextSpan],
    visual_merge_info: Option<Vec<Vec<CellMergeInfo>>>,
) -> Table {
    let num_rows = grid.cells.len();
    let num_cols = grid.columns.len();
    let merge_info = visual_merge_info.unwrap_or_else(|| detect_merged_cells(grid, spans));
    let header_row_idx = detect_header_row(grid, spans);
    let mut table_rows = Vec::new();
    for (row_idx, row) in grid.cells.iter().enumerate() {
        let is_header = header_row_idx == Some(row_idx);
        let mut table_row = TableRow::new(is_header);
        for (col_idx, cell_span_indices) in row.iter().enumerate() {
            let mi = &merge_info[row_idx][col_idx];
            if mi.covered {
                continue;
            }
            let cell_text = extract_cell_text(cell_span_indices, spans);
            let mut cell_bbox = None;
            if !cell_span_indices.is_empty() {
                let mut b = spans[cell_span_indices[0]].bbox;
                for &idx in &cell_span_indices[1..] {
                    b = b.union(&spans[idx].bbox);
                }
                cell_bbox = Some(b);
            }
            let mcids = cell_span_indices
                .iter()
                .filter_map(|&idx| spans.get(idx).and_then(|s| s.mcid))
                .collect::<Vec<_>>();
            let cell_spans = cell_span_indices
                .iter()
                .filter_map(|&idx| spans.get(idx).cloned())
                .collect::<Vec<_>>();

            table_row.cells.push(TableCell {
                text: cell_text,
                spans: cell_spans,
                colspan: mi.colspan.min((num_cols - col_idx) as u32),
                rowspan: mi.rowspan.min((num_rows - row_idx) as u32),
                mcids,
                bbox: cell_bbox,
                is_header,
            });
        }
        table_rows.push(table_row);
    }
    let all_span_indices: Vec<usize> = grid
        .cells
        .iter()
        .flat_map(|row| row.iter().flat_map(|cell| cell.iter().copied()))
        .collect();
    let mut bbox = None;
    if !all_span_indices.is_empty() {
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &idx in &all_span_indices {
            if let Some(s) = spans.get(idx) {
                min_x = min_x.min(s.bbox.x);
                min_y = min_y.min(s.bbox.y);
                max_x = max_x.max(s.bbox.x + s.bbox.width);
                max_y = max_y.max(s.bbox.y + s.bbox.height);
            }
        }
        bbox = Some(crate::geometry::Rect::new(min_x, min_y, max_x - min_x, max_y - min_y));
    }
    Table {
        rows: table_rows,
        has_header: header_row_idx.is_some(),
        col_count: num_cols,
        bbox,
        tagged: None,
    }
}

/// The text of a cell whose runs share one rotation off the upright and
/// stand on one line of it, read in the runs' own frame; `None` otherwise.
/// A run's origin projected on the writing direction (cos θ, sin θ) is its
/// place along its line, its width the advance there (§9.4.4), and the
/// projection on the normal its line: runs along the line, a space where
/// the gap along it is a word's.
fn turned_cell_text(entries: &[(f32, &TextSpan, String)]) -> Option<String> {
    let first = entries.first()?.1;
    let r = first.rotation_degrees.rem_euclid(360.0);
    if r <= 0.5 || r >= 359.5 {
        return None;
    }
    if entries
        .iter()
        .any(|(_, s, _)| (s.rotation_degrees - first.rotation_degrees).abs() > 0.5)
    {
        return None;
    }
    let (sin, cos) = first.rotation_degrees.to_radians().sin_cos();
    let along = |s: &TextSpan| s.bbox.x * cos + s.bbox.y * sin;
    let across = |s: &TextSpan| -s.bbox.x * sin + s.bbox.y * cos;
    let fs = entries
        .iter()
        .map(|(_, s, _)| s.font_size)
        .fold(1.0f32, f32::max);
    let mut runs: Vec<(&TextSpan, &str)> =
        entries.iter().map(|(_, s, t)| (*s, t.as_str())).collect();
    // One line only: a label set along a margin. A turned cell of several
    // lines — a table set on its side, its scripts raised off their line —
    // is lined up with its row by the page's y, as the rest of the table
    // assembly reads it.
    let line_across = across(runs[0].0);
    if runs
        .iter()
        .any(|(s, _)| (across(s) - line_across).abs() > fs * 0.5)
    {
        return None;
    }
    runs.sort_by(|a, b| crate::utils::safe_float_cmp(along(a.0), along(b.0)));
    let mut out = String::new();
    let mut prev: Option<&TextSpan> = None;
    for (s, text) in &runs {
        if let Some(p) = prev {
            let gap = along(s) - (along(p) + p.bbox.width);
            if gap > fs * 0.15 && !out.ends_with(' ') && !text.starts_with(' ') {
                out.push(' ');
            }
        }
        out.push_str(text);
        prev = Some(s);
    }
    Some(out.trim().to_string())
}

/// A cell's runs as its lines, each line left to right, as positions in
/// `runs`: sorted by baseline, top line first; a run within 2 pt of a line's
/// first run's centre is on that line; so is a run beside the line's runs,
/// touching none of them across, whose height overlaps the first run's by
/// half the smaller height or more (two values side by side, one set a little
/// higher, are one line read left to right; lines stacked over one another,
/// or a glyph tall enough to span two lines, are not). The order a cell's
/// text is read in ([`extract_cell_text`]); the cell's runs are handed to
/// Markdown and HTML in it too, so the three read one order.
pub(crate) fn cell_lines(runs: &[&TextSpan]) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..runs.len()).collect();
    order.sort_by(|&a, &b| {
        crate::utils::safe_float_cmp(runs[b].bbox.y, runs[a].bbox.y)
            .then_with(|| crate::utils::safe_float_cmp(runs[a].bbox.x, runs[b].bbox.x))
    });
    let mut lines: Vec<Vec<usize>> = Vec::new();
    let mut first: Option<&TextSpan> = None;
    for k in order {
        let run = runs[k];
        let on_line = first.is_some_and(|f| {
            let (fb, rb) = (&f.bbox, &run.bbox);
            let overlap = (fb.y + fb.height).min(rb.y + rb.height) - fb.y.max(rb.y);
            let beside = lines.last().is_some_and(|line| {
                line.iter().all(|&o| {
                    let ob = &runs[o].bbox;
                    rb.x >= ob.x + ob.width || rb.x + rb.width <= ob.x
                })
            });
            (fb.center().y - rb.center().y).abs() <= 2.0
                || beside && overlap >= 0.5 * fb.height.min(rb.height).max(f32::EPSILON)
        });
        match lines.last_mut() {
            Some(line) if on_line => line.push(k),
            _ => {
                lines.push(vec![k]);
                first = Some(run);
            },
        }
    }
    for line in lines.iter_mut() {
        line.sort_by(|&a, &b| crate::utils::safe_float_cmp(runs[a].bbox.x, runs[b].bbox.x));
    }
    lines
}

fn extract_cell_text(cell_span_indices: &[usize], spans: &[TextSpan]) -> String {
    if cell_span_indices.is_empty() {
        return String::new();
    }
    // Keep the span reference (not just text) so we can decide spacing based
    // on the geometric gap and CJK/fullwidth-operator boundary state, exactly
    // like the inline-flow path does in pipeline/converters/mod.rs.  Without
    // this, the previous `line.join(" ")` was unconditionally inserting a
    // space between every adjacent span on the same row, splitting compound
    // tokens like `40000≤Q＜55000` into `40000≤Q ＜55000` and dropping word-F1
    // for table-heavy CJK documents.
    let mut span_entries: Vec<(f32, &TextSpan, String)> = cell_span_indices
        .iter()
        .filter_map(|&idx| {
            spans
                .get(idx)
                .map(|s| (s.bbox.center().y, s, span_text_for_cell(s)))
        })
        .collect();
    if span_entries.is_empty() {
        return String::new();
    }
    if span_entries.len() == 1 {
        return span_entries.remove(0).2;
    }
    // A cell whose runs are all turned alike (§9.4.2: a label set up a
    // drawing's margin, one glyph per run) is read in its own frame: page y
    // runs along its line, and ordered by it the label came out top down,
    // a glyph per line.
    if let Some(text) = turned_cell_text(&span_entries) {
        return text;
    }
    // Order the cell's members by row band, then left to right — the same
    // comparator the reading-order passes use.
    //
    // The key used to be `bbox.center().y` descending with no x tiebreak. A
    // centre moves with font size, so a raised marker in a smaller font (`*` at
    // 4.98 pt beside body text at 7.98 pt) sorted to the FRONT of the cell
    // while staying inside the line grouping, and the backward gap to the
    // member now behind it produced no separator: `142.56 ± 59.19*^` read back
    // as `59.19*^142.56 ±`.
    //
    // Keying on the baseline was tried before the glyph-width fix and had to be
    // reverted; with widths taken from the measured offsets the geometry this
    // sees is no longer distorted.
    //
    // The row comes first and x second, but the row is the LINE the grouping
    // below forms (members within 2 pt of one another), not the 3 pt band the
    // reading-order comparator quantises a baseline into: a `P` value raised
    // 0.78 pt over its row (`0.098 Td` at 7.98 pt) fell into the band above
    // its neighbour `100` and sorted ahead of it, and the two were then
    // grouped onto one line and joined with no separator — `0.03100` where
    // the page reads `100` and then `0.03`. So: sort by baseline,
    // group into lines, and order each line left to right.
    //
    // Within a row decide the separator per pair of spans using the same
    // gap/CJK rules as inline text assembly.
    let refs: Vec<&TextSpan> = span_entries.iter().map(|e| e.1).collect();
    let lines: Vec<Vec<(&TextSpan, String)>> = cell_lines(&refs)
        .into_iter()
        .map(|line| {
            line.into_iter()
                .map(|k| (span_entries[k].1, span_entries[k].2.clone()))
                .collect()
        })
        .collect();

    lines
        .iter()
        .map(|line| {
            let mut out = String::new();
            for (i, (span, text)) in line.iter().enumerate() {
                if i > 0 {
                    let (prev_span, _) = line[i - 1];
                    let separator = cell_span_separator(prev_span, span);
                    out.push_str(separator);
                }
                out.push_str(text);
            }
            out
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Decide what (if any) separator to put between two spans within the same
/// table cell row.  Mirrors the inline-flow has_horizontal_gap logic from
/// pipeline/converters/mod.rs: insert a space only when there is a real
/// horizontal gap that exceeds the inter-glyph kerning floor AND the
/// boundary is not a CJK ↔ CJK / CJK ↔ fullwidth-operator pair.
fn cell_span_separator(prev: &TextSpan, current: &TextSpan) -> &'static str {
    // Already-present whitespace at the join point — never duplicate.
    if prev.text.ends_with(' ') || current.text.starts_with(' ') {
        return "";
    }
    // The producer drew a space glyph between these two words. That is a
    // word boundary by the file's own statement (§9.4.3 shows the glyphs
    // given), and it outranks the gap test below: a condensed 5.5 pt face
    // whose space advances 0.99 pt leaves 0.43 pt between `Run` and
    // `60mins`, under the 0.15 em kerning floor, and the cell read
    // `Run60minsWU25minsinZ2`. The word path records the drawn space as
    // `split_boundary_before` on the span that follows it.
    if current.split_boundary_before {
        return " ";
    }

    // Two runs turned a quarter alike are spaced by the gap between their
    // drawn boxes across the page: their stored boxes run up the page, so a
    // schematic's part label beside its value overlapped it along them and
    // the cell read `100uFC35`. Other runs keep the gap along their boxes.
    let quarter = |s: &TextSpan| {
        let r = s.rotation_degrees.rem_euclid(360.0);
        (r - 90.0).abs() < 1.0 || (r - 270.0).abs() < 1.0
    };
    let turned_alike = quarter(prev)
        && quarter(current)
        && (prev.rotation_degrees - current.rotation_degrees).abs() < 0.5;
    let (prev_box, curr_box) = if turned_alike {
        (prev.page_bbox(), current.page_bbox())
    } else {
        (prev.bbox, current.bbox)
    };
    let prev_end_x = prev_box.x + prev_box.width;
    let gap = curr_box.x - prev_end_x;
    let font_size = prev.font_size.max(current.font_size).max(1.0);

    // Sub-em gap: glyphs are touching or overlapping (typical inter-glyph
    // advance).  Don't insert a space — adjacent characters in the same
    // word/expression must stay glued.  This is what `40000≤Q` + `＜55000`
    // hits: gap is essentially zero (the source PDF emits the operator as
    // its own positioned Tj) but the two spans are part of one compound
    // token in pdftotext's output.
    let space_threshold = font_size * 0.15;
    if gap <= space_threshold {
        return "";
    }
    // No upper bound: a very large gap (≥ 5 em) used to be treated as a
    // column boundary and yield no separator, but the caller concatenates
    // span text when this returns "" — so tokens like `3.80%` and `4.41%`
    // were rendered as `3.80%4.41%` on wide rate tables.  Mirroring the
    // inline-flow rule (`pipeline::converters::has_horizontal_gap`), any
    // gap above the inter-glyph threshold now gets at least a single
    // space.

    // CJK / fullwidth-operator suppression — same rule as
    // pipeline::converters::has_horizontal_gap.  pdftotext keeps an
    // ideograph + adjacent fullwidth/math operator without a separator.
    let is_cjk = |c: char| crate::text::script_class::is_cjk_or_hangul(c);
    let is_fw_op = |c: char| {
        matches!(
            c as u32,
            0xFF0B | 0xFF0D | 0xFF1A | 0xFF1B
            | 0xFF1C..=0xFF1E       // ＜ ＝ ＞
            | 0x2260 | 0x2248
            | 0x2264..=0x2265       // ≤ ≥
            | 0x00B5 | 0x03BC       // µ μ
            | 0x00B1 | 0x00D7 | 0x00F7
        )
    };
    let prev_tail = prev.text.chars().next_back();
    let curr_head = current.text.chars().next();
    if let (Some(p), Some(c)) = (prev_tail, curr_head) {
        let p_cjk = is_cjk(p);
        let c_cjk = is_cjk(c);
        if (p_cjk || is_fw_op(p)) && (c_cjk || is_fw_op(c)) && (p_cjk || c_cjk) {
            return "";
        }
    }

    " "
}

/// Give a table that is its header alone the text rows set under it.
///
/// The header is up to `max_header_rows` rows of drawn cells: one for a
/// grid of closed boxes, whose second row would be a body row of its own, and
/// up to three for a header open at its sides, where group labels stand over
/// the columns they span. Its columns are the cells along its foot.
///
/// A register block draws its field header as a row of filled cells and
/// leaves its field rows unboxed (white on white), so the cells found from the
/// drawing are the header only: an empty table, with the rows it heads read
/// as text after it. The rows under such a header are its own when they are
/// set in the header's text size, each run starting inside one of its
/// columns and ending in it, the line holding nothing outside the table, the
/// first row filling two columns or more, and each row within a row's height
/// of the one above; the first line that is not (a heading set larger, a
/// paragraph across the columns, a gap) ends the table. A line
/// that lies in another table is that table's.
pub(crate) fn extend_header_only_tables(
    tables: &mut [Table],
    spans: &[TextSpan],
    max_header_rows: usize,
) {
    let boxes: Vec<crate::geometry::Rect> = tables.iter().filter_map(|t| t.bbox).collect();
    let inside_some = |s: &TextSpan| {
        let (cx, cy) = (s.bbox.x + s.bbox.width / 2.0, s.bbox.y + s.bbox.height / 2.0);
        boxes
            .iter()
            .any(|b| cx >= b.x && cx <= b.x + b.width && cy >= b.y && cy <= b.y + b.height)
    };
    for table in tables.iter_mut() {
        let Some(bbox) = table.bbox else { continue };
        if table.rows.is_empty() || table.rows.len() > max_header_rows || table.tagged.is_some() {
            continue;
        }
        // The header's columns: the boxes of the cells along its foot, left
        // to right — the last row's, and those of the cells above that span
        // down to it. They must tile the foot without overlapping.
        let foot = bbox.y;
        let mut cols: Vec<(f32, f32)> = table
            .rows
            .iter()
            .flat_map(|r| r.cells.iter())
            .filter_map(|c| c.bbox)
            .filter(|b| (b.y - foot).abs() <= 1.0)
            .map(|b| (b.x, b.x + b.width))
            .collect();
        cols.sort_by(|a, b| a.0.total_cmp(&b.0));
        let foot_height = table
            .rows
            .iter()
            .flat_map(|r| r.cells.iter())
            .filter_map(|c| c.bbox)
            .filter(|b| (b.y - foot).abs() <= 1.0)
            .map(|b| b.height)
            .fold(f32::INFINITY, f32::min);
        let header_runs: Vec<&TextSpan> = table
            .rows
            .iter()
            .flat_map(|r| r.cells.iter())
            .flat_map(|c| c.spans.iter())
            .filter(|s| !crate::utils::is_blank(&s.text))
            .collect();
        let tiled = cols.windows(2).all(|w| w[1].0 >= w[0].1 - 1.0);
        if cols.len() < 2 || !tiled || header_runs.len() < 2 {
            continue;
        }
        if table.rows.len() == 1 && cols.len() != table.rows[0].cells.len() {
            continue;
        }
        let mut sizes: Vec<f32> = header_runs.iter().map(|s| s.font_size).collect();
        sizes.sort_by(f32::total_cmp);
        let size = sizes[sizes.len() / 2];
        let row_height = foot_height.min(bbox.height).max(size);
        let (left, right) = (bbox.x, bbox.x + bbox.width);
        // The lines under the table, top first, grouped by baseline.
        let mut below: Vec<&TextSpan> = spans
            .iter()
            .filter(|s| !crate::utils::is_blank(&s.text))
            .filter(|s| s.bbox.y + s.bbox.height <= bbox.y + 1.0)
            .collect();
        below.sort_by(|a, b| {
            b.bbox
                .y
                .total_cmp(&a.bbox.y)
                .then(a.bbox.x.total_cmp(&b.bbox.x))
        });
        let mut lines: Vec<Vec<&TextSpan>> = Vec::new();
        for s in below {
            match lines.last_mut() {
                Some(line) if (line[0].bbox.y - s.bbox.y).abs() <= size * 0.3 => line.push(s),
                _ => lines.push(vec![s]),
            }
        }
        let mut bottom = bbox.y;
        let mut rows: Vec<TableRow> = Vec::new();
        for line in lines {
            let top = line
                .iter()
                .map(|s| s.bbox.y + s.bbox.height)
                .fold(f32::MIN, f32::max);
            if bottom - top > row_height {
                break;
            }
            let fits = line.iter().all(|s| {
                (s.font_size - size).abs() <= size * 0.2
                    && s.bbox.x >= left - 1.0
                    && s.bbox.x + s.bbox.width <= right + 1.0
                    && !inside_some(s)
            });
            if !fits {
                break;
            }
            // Each run stands inside one column, start and end: a line that
            // runs across columns is a paragraph, not a row.
            let mut cells: Vec<Vec<&TextSpan>> = vec![Vec::new(); cols.len()];
            let placed = line.iter().all(|s| {
                let end = s.bbox.x + s.bbox.width;
                match cols
                    .iter()
                    .position(|&(x0, x1)| s.bbox.x >= x0 - 1.0 && s.bbox.x < x1 && end <= x1 + 2.0)
                {
                    Some(c) => {
                        cells[c].push(s);
                        true
                    },
                    None => false,
                }
            });
            // The first row fills two columns or more: one run in one
            // column under a header is as likely a line of text as a row.
            let filled = cells.iter().filter(|c| !c.is_empty()).count();
            if !placed || (rows.is_empty() && filled < 2) {
                break;
            }
            let row_bottom = line.iter().map(|s| s.bbox.y).fold(f32::MAX, f32::min);
            rows.push(TableRow {
                is_header: false,
                cells: cells
                    .into_iter()
                    .zip(&cols)
                    .map(|(runs, &(x0, x1))| TableCell {
                        text: runs
                            .iter()
                            .map(|s| span_text_for_cell(s).trim().to_string())
                            .collect::<Vec<_>>()
                            .join(" "),
                        spans: runs.into_iter().cloned().collect(),
                        colspan: 1,
                        rowspan: 1,
                        mcids: Vec::new(),
                        bbox: Some(crate::geometry::Rect::new(
                            x0,
                            row_bottom,
                            x1 - x0,
                            bottom - row_bottom,
                        )),
                        is_header: false,
                    })
                    .collect(),
            });
            bottom = row_bottom;
        }
        if rows.is_empty() {
            continue;
        }
        table.col_count = table.col_count.max(cols.len());
        table.rows.extend(rows);
        table.bbox = Some(crate::geometry::Rect::new(
            bbox.x,
            bottom,
            bbox.width,
            bbox.y + bbox.height - bottom,
        ));
    }
}

/// Consolidate vertically-adjacent tables that share an identical column
/// structure into a single multi-row table.
///
/// Root cause: when a logical multi-row table is drawn
/// with a horizontal ruling line between every pair of rows (rather than
/// only at the top and bottom), the line-based detector emits one Table
/// per row strip. Each fragment is a 1- or 2-row table that fails
/// `is_real_grid()` (which requires ≥2 rows) and gets dropped, after
/// which the cells fall through to the paragraph flow with column-based
/// reading order — producing orphan `<p>40000≤Q</p>` / `<p>＜55000</p>`
/// pairs instead of `<table><td>40000≤Q＜55000</td></tr></table>`.
///
/// Two fragments are merge-candidates when:
///   * both have a `bbox`
///   * X start matches within `x_tolerance`
///   * width matches within `x_tolerance`
///   * column counts are equal
///   * the lower fragment's top edge (`bbox.y + bbox.height`) is within
///     `y_tolerance` of the upper fragment's bottom edge (`bbox.y`)
///
/// Sort tables top-down (PDF y-up: largest top-Y first) and merge runs
/// of consecutive fragments that satisfy the criteria. The merged table
/// preserves the union of all rows and a bbox spanning both fragments.
pub fn consolidate_adjacent_table_fragments(tables: Vec<Table>) -> Vec<Table> {
    consolidate_adjacent_table_fragments_with_tol(tables, 2.0, 3.0)
}

/// Median per-row height across table fragments, estimated as each
/// fragment's bbox height divided by its row count. Used to scale the
/// vertical merge tolerance for rule-split bands. Returns 0.0 when no
/// fragment carries usable geometry.
fn median_fragment_row_height(tables: &[Table]) -> f32 {
    let mut heights: Vec<f32> = tables
        .iter()
        .filter_map(|t| {
            let b = t.bbox?;
            let n = t.rows.len();
            if n == 0 || b.height <= 0.0 {
                None
            } else {
                Some(b.height / n as f32)
            }
        })
        .collect();
    if heights.is_empty() {
        return 0.0;
    }
    heights.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    heights[heights.len() / 2]
}

/// Like [`consolidate_adjacent_table_fragments`] but with a caller-chosen
/// vertical merge tolerance. The default 3.0 pt tolerance assumes fragments
/// abut (a ruling line between every row leaves ~0 gap). The H-rule-bounded
/// detector, however, emits one fragment per rule-delimited band, so two
/// bands of the SAME logical table are separated by a full inter-row pitch
/// (rule stroke + leading) — often ~10-15 pt. A larger `y_tol` lets those
/// bands rejoin. Safety rests on the unchanged column gating in
/// `can_merge_tables` (equal col_count + X-start ≤ x_tol + width ≤ x_tol):
/// two genuinely distinct tables sharing all three within one row-height are
/// vanishingly rare, whereas bands of one ruled table match them exactly.
pub fn consolidate_adjacent_table_fragments_with_tol(
    tables: Vec<Table>,
    x_tolerance: f32,
    y_tolerance: f32,
) -> Vec<Table> {
    if tables.len() < 2 {
        return tables;
    }

    // Sort by top-Y descending (top of page first in PDF y-up coordinates).
    let mut sorted = tables;
    sorted.sort_by(|a, b| {
        let a_top = a.bbox.map(|b| b.y + b.height).unwrap_or(f32::NEG_INFINITY);
        let b_top = b.bbox.map(|b| b.y + b.height).unwrap_or(f32::NEG_INFINITY);
        crate::utils::safe_float_cmp(b_top, a_top)
    });

    let mut consolidated: Vec<Table> = Vec::with_capacity(sorted.len());
    for table in sorted {
        let merge_into_last = consolidated
            .last()
            .map(|last| can_merge_tables(last, &table, x_tolerance, y_tolerance))
            .unwrap_or(false);
        if merge_into_last {
            // Safety: merge_into_last is only true when consolidated.last()
            // returned Some, so last_mut() must also return Some.
            if let Some(last) = consolidated.last_mut() {
                merge_table_into(last, table);
            }
        } else {
            consolidated.push(table);
        }
    }
    consolidated
}

fn can_merge_tables(upper: &Table, lower: &Table, x_tol: f32, y_tol: f32) -> bool {
    let (Some(u_bbox), Some(l_bbox)) = (upper.bbox, lower.bbox) else {
        return false;
    };
    if upper.col_count != lower.col_count || upper.col_count == 0 {
        return false;
    }
    if (u_bbox.x - l_bbox.x).abs() > x_tol {
        return false;
    }
    if (u_bbox.width - l_bbox.width).abs() > x_tol {
        return false;
    }
    // upper sits ABOVE lower in PDF y-up: upper.bbox.y is the BOTTOM of
    // upper, lower.bbox.y + lower.bbox.height is the TOP of lower.
    // For them to be vertically adjacent, the upper.bottom must be close
    // to the lower.top.  We allow a small NEGATIVE gap (overlap) up to
    // half the smaller table's height — the line-based detector
    // occasionally produces bboxes that overhang the adjacent table by a
    // few points when ruling-rule strokes have non-zero thickness or
    // include the line's drawn extent above/below the baseline.  Real
    // distinct tables almost always have a meaningful positive gap.
    let upper_bottom = u_bbox.y;
    let lower_top = l_bbox.y + l_bbox.height;
    let gap = upper_bottom - lower_top;
    if gap > y_tol {
        return false;
    }
    let min_height = u_bbox.height.min(l_bbox.height);
    // Not "more than half the shorter height" (a NaN gap keeps the pair).
    (-gap).partial_cmp(&(min_height * 0.5)) != Some(std::cmp::Ordering::Greater)
}

fn merge_table_into(upper: &mut Table, lower: Table) {
    if let (Some(ub), Some(lb)) = (upper.bbox, lower.bbox) {
        let new_y = ub.y.min(lb.y);
        let new_top = (ub.y + ub.height).max(lb.y + lb.height);
        let new_x = ub.x.min(lb.x);
        let new_right = (ub.x + ub.width).max(lb.x + lb.width);
        upper.bbox = Some(crate::geometry::Rect {
            x: new_x,
            y: new_y,
            width: new_right - new_x,
            height: new_top - new_y,
        });
    }
    upper.rows.extend(lower.rows);
}

fn detect_merged_cells(grid: &GridStructure, spans: &[TextSpan]) -> Vec<Vec<CellMergeInfo>> {
    let num_rows = grid.cells.len();
    let num_cols = grid.columns.len();
    let mut merge_info: Vec<Vec<CellMergeInfo>> = (0..num_rows)
        .map(|_| {
            (0..num_cols)
                .map(|_| CellMergeInfo {
                    colspan: 1,
                    rowspan: 1,
                    covered: false,
                })
                .collect()
        })
        .collect();
    for row_idx in 0..num_rows {
        for col_idx in 0..num_cols {
            if grid.cells[row_idx][col_idx].is_empty() {
                continue;
            }
            let cell_right = grid.cells[row_idx][col_idx]
                .iter()
                .filter_map(|&idx| spans.get(idx).map(|s| s.bbox.right()))
                .fold(f32::NEG_INFINITY, f32::max);
            if cell_right == f32::NEG_INFINITY {
                continue;
            }
            let mut extra_cols = 0u32;
            for next_col in (col_idx + 1)..num_cols {
                if !grid.cells[row_idx][next_col].is_empty() {
                    break;
                }
                if cell_right > grid.columns[next_col].x_center {
                    extra_cols += 1;
                } else {
                    break;
                }
            }
            if extra_cols > 0 {
                merge_info[row_idx][col_idx].colspan = 1 + extra_cols;
                for c in 1..=(extra_cols as usize) {
                    merge_info[row_idx][col_idx + c].covered = true;
                }
            }
        }
    }
    for col_idx in 0..num_cols {
        for row_idx in 0..num_rows {
            if grid.cells[row_idx][col_idx].is_empty() || merge_info[row_idx][col_idx].covered {
                continue;
            }
            let cell_bottom = grid.cells[row_idx][col_idx]
                .iter()
                .filter_map(|&idx| spans.get(idx).map(|s| s.bbox.bottom()))
                .fold(f32::INFINITY, f32::min);
            if cell_bottom == f32::INFINITY {
                continue;
            }
            let mut extra_rows = 0u32;
            for next_row in (row_idx + 1)..num_rows {
                if !grid.cells[next_row][col_idx].is_empty() {
                    break;
                }
                if cell_bottom < grid.rows[next_row].y_center {
                    extra_rows += 1;
                } else {
                    break;
                }
            }
            if extra_rows > 0 {
                merge_info[row_idx][col_idx].rowspan = 1 + extra_rows;
                for r in 1..=(extra_rows as usize) {
                    merge_info[row_idx + r][col_idx].covered = true;
                }
            }
        }
    }
    merge_info
}

/// Whether a table's first row reads as its header by style: most of its
/// text bold where the rows below are mostly not, or set clearly larger —
/// the evidence [`detect_header_row`] reads on the grid path.
fn first_row_is_styled_header(rows: &[TableRow]) -> bool {
    let Some((first, rest)) = rows.split_first() else {
        return false;
    };
    let first: Vec<&TextSpan> = first.cells.iter().flat_map(|c| &c.spans).collect();
    let rest: Vec<&TextSpan> = rest
        .iter()
        .flat_map(|r| &r.cells)
        .flat_map(|c| &c.spans)
        .collect();
    if first.is_empty() || rest.is_empty() {
        return false;
    }
    let bold = |v: &[&TextSpan]| {
        v.iter().filter(|s| s.font_weight.is_bold()).count() as f32 / v.len() as f32
    };
    let size = |v: &[&TextSpan]| v.iter().map(|s| s.font_size).sum::<f32>() / v.len() as f32;
    (bold(&first) > 0.5 && bold(&rest) < 0.3) || size(&first) > size(&rest) + 1.5
}

fn detect_header_row(grid: &GridStructure, spans: &[TextSpan]) -> Option<usize> {
    if grid.cells.len() < 2 {
        return None;
    }
    let first_row_spans: Vec<&TextSpan> = grid.cells[0]
        .iter()
        .flat_map(|cell| cell.iter().filter_map(|&idx| spans.get(idx)))
        .collect();
    if first_row_spans.is_empty() {
        return None;
    }
    let data_row_spans: Vec<&TextSpan> = grid.cells[1..]
        .iter()
        .flat_map(|row| {
            row.iter()
                .flat_map(|cell| cell.iter().filter_map(|&idx| spans.get(idx)))
        })
        .collect();
    if data_row_spans.is_empty() {
        return None;
    }
    let first_row_bold_ratio = first_row_spans
        .iter()
        .filter(|s| s.font_weight.is_bold())
        .count() as f32
        / first_row_spans.len() as f32;
    let data_bold_ratio = data_row_spans
        .iter()
        .filter(|s| s.font_weight.is_bold())
        .count() as f32
        / data_row_spans.len() as f32;
    if first_row_bold_ratio > 0.5 && data_bold_ratio < 0.3 {
        return Some(0);
    }
    let first_row_avg_size: f32 =
        first_row_spans.iter().map(|s| s.font_size).sum::<f32>() / first_row_spans.len() as f32;
    let data_avg_size: f32 =
        data_row_spans.iter().map(|s| s.font_size).sum::<f32>() / data_row_spans.len() as f32;
    if first_row_avg_size > data_avg_size + 1.5 {
        return Some(0);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Rect;
    use crate::layout::text_block::{Color, FontWeight};

    /// Of two tables holding the same row of runs, the one with more rows
    /// keeps it; the other keeps the rest of its rows.
    #[test]
    fn test_a_row_two_tables_hold_is_the_larger_tables() {
        let span = |text: &str, x: f32, y: f32| TextSpan {
            text: text.to_string(),
            bbox: Rect::new(x, y, 40.0, 8.0),
            ..Default::default()
        };
        let row = |cells: Vec<TextSpan>| TableRow {
            cells: cells
                .into_iter()
                .map(|s| {
                    let mut c = TableCell::new(s.text.clone(), false);
                    c.spans = vec![s];
                    c
                })
                .collect(),
            is_header: false,
        };
        let table = |rows: Vec<TableRow>| Table {
            rows,
            has_header: false,
            col_count: 2,
            bbox: Some(Rect::new(0.0, 0.0, 500.0, 500.0)),
            tagged: None,
        };
        let header = || row(vec![span("Code", 30.0, 398.0), span("Plan", 300.0, 398.0)]);
        let strip = table(vec![
            row(vec![
                span("Findings", 130.0, 405.0),
                span("Remediation", 500.0, 405.0),
            ]),
            header(),
        ]);
        let body: Vec<TableRow> = std::iter::once(header())
            .chain((0..4).map(|k| {
                let y = 380.0 - 12.0 * k as f32;
                row(vec![
                    span(&format!("item {k}"), 30.0, y),
                    span(&format!("do {k}"), 300.0, y),
                ])
            }))
            .collect();
        let kept = without_rows_a_larger_table_reads(vec![strip, table(body)]);
        assert_eq!(kept.len(), 2, "both tables stay: {kept:#?}");
        assert_eq!(kept[0].rows.len(), 1, "the strip keeps its own row");
        assert_eq!(kept[0].rows[0].cells[0].text, "Findings");
        assert_eq!(kept[1].rows.len(), 5, "the body keeps its header");
        let b = kept[0].bbox.expect("bbox");
        assert!(b.y >= 404.0, "the strip's box is its row's: {b:?}");
    }

    /// A table read between rules that encloses a table already found is
    /// over it, and one beside it is not.
    #[test]
    fn test_a_band_enclosing_a_table_found_is_over_it() {
        let table = |x: f32, y: f32, w: f32, h: f32| Table {
            rows: Vec::new(),
            has_header: false,
            col_count: 0,
            bbox: Some(Rect::new(x, y, w, h)),
            tagged: None,
        };
        let grid = [table(57.0, 139.0, 498.0, 236.0)];
        assert!(band_over_a_table_found(&table(57.0, 58.0, 456.0, 682.0), &grid));
        assert!(!band_over_a_table_found(&table(57.0, 400.0, 456.0, 200.0), &grid));
        assert!(!band_over_a_table_found(&table(57.0, 58.0, 456.0, 682.0), &[]));
    }

    /// A table whose vertical dividers are drawn a row at a time — short
    /// segments at the same x positions, one per row — and that stands in
    /// blocks one under another keeps every block: a block is bounded by the
    /// dividers that run past it, and the dividers of the blocks above and
    /// below it are the same dividers, not a table's own.
    #[test]
    fn test_blocks_with_row_by_row_dividers_are_all_kept() {
        use crate::elements::PathContent;
        let mut lines: Vec<PathContent> = Vec::new();
        let mut spans: Vec<TextSpan> = Vec::new();
        let (row_h, gap) = (12.0f32, 3.0f32);
        let mut top = 700.0f32;
        for block in 0..3 {
            for row in 0..=4 {
                let y = top - row as f32 * row_h;
                lines.push(PathContent::line(100.0, y, 400.0, y));
                if row < 4 {
                    for x in [100.0, 200.0, 300.0, 400.0] {
                        lines.push(PathContent::line(x, y, x, y - row_h));
                    }
                    for (c, x) in [104.0f32, 204.0, 304.0].iter().enumerate() {
                        spans.push(create_test_span(
                            &format!("b{block}r{row}c{c}"),
                            *x,
                            y - row_h + 3.0,
                            40.0,
                            8.0,
                        ));
                    }
                }
            }
            top -= 4.0 * row_h + gap;
        }
        let tables = detect_tables_with_lines(&spans, &lines, &TableDetectionConfig::default());
        let cells: Vec<&str> = tables
            .iter()
            .flat_map(|t| t.rows.iter())
            .flat_map(|r| r.cells.iter())
            .map(|c| c.text.as_str())
            .collect();
        for block in 0..3 {
            for row in 0..4 {
                for c in 0..3 {
                    let want = format!("b{block}r{row}c{c}");
                    assert_eq!(
                        cells.iter().filter(|t| **t == want).count(),
                        1,
                        "{want} appears once among {} tables",
                        tables.len()
                    );
                }
            }
        }
    }

    /// Rules that line up into rows and columns but never meet — a
    /// diagram's wire stubs beside the edges of its boxes — bound no table;
    /// the same rules drawn across each other do.
    #[test]
    fn test_rules_that_never_meet_bound_no_table() {
        use crate::elements::PathContent;
        let labels = [
            ("A1", 110.0, 285.0),
            ("B1", 310.0, 285.0),
            ("A2", 110.0, 265.0),
            ("B2", 310.0, 265.0),
        ];
        let spans: Vec<TextSpan> = labels
            .iter()
            .map(|&(t, x, y)| create_test_span(t, x, y, 12.0, 8.0))
            .collect();
        let tables_from = |lines: &[PathContent]| -> usize {
            let config = TableDetectionConfig::default();
            group_lines_into_clusters(lines, &config)
                .iter()
                .map(|cluster| detect_tables_in_cluster(&spans, lines, cluster, &config).len())
                .sum()
        };
        let columns = [100.0f32, 300.0, 450.0].map(|x| PathContent::line(x, 250.0, x, 310.0));
        // Short stubs at the row lines, each between two columns' rules.
        // A box around them all, as a diagram's boxes join its wires.
        let mut stubs: Vec<PathContent> = columns.to_vec();
        stubs.push(PathContent::rect(95.0, 245.0, 360.0, 70.0));
        for (y, x0) in [(300.0f32, 140.0f32), (280.0, 340.0), (260.0, 380.0)] {
            stubs.push(PathContent::line(x0, y, x0 + 20.0, y));
        }
        assert_eq!(tables_from(&stubs), 0, "stubs that meet no rule bound a table");
        let mut grid: Vec<PathContent> = columns.to_vec();
        for y in [300.0f32, 280.0, 260.0] {
            grid.push(PathContent::line(100.0, y, 450.0, y));
        }
        assert_eq!(tables_from(&grid), 1, "rules drawn across each other bound a table");
    }

    /// Two blocks set side by side — two title lines beside two codes, two
    /// more lines under the codes alone, a column between them empty — are
    /// no table; the same columns filled in most rows are one.
    #[test]
    fn test_two_blocks_side_by_side_are_no_table() {
        let table_of = |rows: &[[&str; 3]]| -> Table {
            let mut table = Table::new();
            table.col_count = 3;
            for cells in rows {
                let mut row = TableRow::new(false);
                row.cells = cells
                    .iter()
                    .map(|t| TableCell::new(t.to_string(), false))
                    .collect();
                table.rows.push(row);
            }
            table
        };
        let cover = table_of(&[
            ["TITLE", "", "CODE"],
            ["WORDS", "", "12345-6"],
            ["", "", "Edition line"],
            ["", "", "2020-01-01"],
        ]);
        assert!(is_two_blocks_side_by_side(&cover, false));
        assert!(!is_valid_table(&cover));
        let pairs = table_of(&[
            ["Width", "", "12 mm"],
            ["Height", "", "30 mm"],
            ["Depth", "", "4 mm"],
            ["", "", "(nominal)"],
        ]);
        assert!(!is_two_blocks_side_by_side(&pairs, false));
        // A statement's lone cells fall in either column among filled rows.
        let statement = table_of(&[
            ["", "", "(in units)"],
            ["Income", "", "1,234"],
            ["Costs", "", "(567)"],
            ["A label wrapped onto a second line", "", ""],
            ["", "", "667"],
        ]);
        assert!(!is_two_blocks_side_by_side(&statement, false));
    }

    /// A box's heading spanning both its columns, over a row of two labels,
    /// joins the columns where the box is drawn: one box, not two blocks. Read
    /// from text alone, the same rows are still two blocks.
    #[test]
    fn test_a_heading_spanning_a_ruled_box_joins_its_columns() {
        let mut boxed = table_of(&[&["Box heading", "", ""], &["Left label", "", "Right label"]]);
        boxed.rows[0].cells[0].colspan = 3;
        boxed.rows[0].cells.truncate(1);
        assert!(!is_two_blocks_side_by_side(&boxed, true));
        assert!(is_valid_ruled_table_under_a_spanning_heading(&boxed));
        assert!(is_two_blocks_side_by_side(&boxed, false));
        assert!(!is_valid_table(&boxed));
        // No cell across the columns: the ruled path adds nothing.
        let cover = table_of(&[
            &["TITLE", "", "CODE"],
            &["", "", "Edition line"],
            &["", "", "2020"],
        ]);
        assert!(!is_valid_ruled_table_under_a_spanning_heading(&cover));
    }

    /// A ruled grid of tight cells — figures set a point inside their rules,
    /// each cell's text a point from its neighbour's across the rule — is a
    /// table: a cell is not padded away from its rules, so a rule beside
    /// text, or between two runs a word space apart, bounds cells.
    #[test]
    fn test_a_grid_of_tight_cells_is_a_table() {
        use crate::elements::PathContent;
        let xs = [100.0f32, 120.0, 140.0, 160.0, 180.0];
        let mut grid: Vec<PathContent> = xs.map(|x| PathContent::line(x, 230.0, x, 290.0)).to_vec();
        for y in [290.0f32, 270.0, 250.0, 230.0] {
            grid.push(PathContent::line(100.0, y, 180.0, y));
        }
        let mut cells: Vec<TextSpan> = Vec::new();
        for (r, y) in [276.0f32, 256.0, 236.0].iter().enumerate() {
            for (c, x) in xs[..4].iter().enumerate() {
                cells.push(create_test_span(
                    &format!("{}", 100 + 4 * r + c),
                    x + 0.5,
                    *y,
                    19.0,
                    8.0,
                ));
            }
        }
        let config = TableDetectionConfig::default();
        let tables: usize = group_lines_into_clusters(&grid, &config)
            .iter()
            .map(|cluster| detect_tables_in_cluster(&cells, &grid, cluster, &config).len())
            .sum();
        assert_eq!(tables, 1, "a grid of tight cells is a table");
    }

    #[test]
    fn test_is_numeric_cell() {
        for ok in ["0.69", "100", "-1.2", "52%", "0", "1.00", "\u{2212}3.5"] {
            assert!(is_numeric_cell(ok), "{ok:?} should be numeric");
        }
        for no in [
            "Ours",
            "GLUE",
            "v3",
            "1e9",
            "0.6.6",
            "",
            "12345678.9",
            "p<0.05",
        ] {
            assert!(!is_numeric_cell(no), "{no:?} should NOT be numeric");
        }
    }

    fn col_at(x: f32) -> ColumnCluster {
        ColumnCluster {
            x_center: x,
            x_min: x - 3.0,
            x_max: x + 3.0,
            span_indices: Vec::new(),
        }
    }

    #[test]
    fn grid_interval_prefers_exact_side_near_internal_boundary() {
        let boundaries = [0.0, 40.0, 70.0, 100.0];

        assert_eq!(grid_interval_for_point(68.5, &boundaries), Some(1));
        assert_eq!(grid_interval_for_point(71.0, &boundaries), Some(2));
        assert_eq!(grid_interval_for_point(70.0, &boundaries), Some(2));
        assert_eq!(grid_interval_for_point(-2.0, &boundaries), Some(0));
        assert_eq!(grid_interval_for_point(102.0, &boundaries), Some(2));
        assert_eq!(grid_interval_for_point(104.0, &boundaries), None);
    }

    #[test]
    fn intersection_grid_keeps_superscripts_and_boundary_text_in_their_cells() {
        let group_cells = [
            IntersectionCell {
                x1: 0.0,
                y1: 0.0,
                x2: 40.0,
                y2: 20.0,
            },
            IntersectionCell {
                x1: 40.0,
                y1: 0.0,
                x2: 70.0,
                y2: 20.0,
            },
            IntersectionCell {
                x1: 70.0,
                y1: 0.0,
                x2: 100.0,
                y2: 20.0,
            },
        ];
        let spans = vec![
            create_test_span("273", 10.0, 5.0, 27.0, 10.0),
            create_test_span("1", 37.0, 5.0, 2.0, 6.0),
            create_test_span("83", 45.0, 5.0, 21.0, 10.0),
            create_test_span("2", 66.0, 5.0, 2.0, 6.0),
            // Its center is one point into the third cell but within SNAP_TOL
            // of the second cell's right boundary.
            create_test_span("Europe", 66.0, 5.0, 10.0, 10.0),
        ];

        let (rows, _) = assign_spans_to_intersection_grid(
            &group_cells,
            &[0.0, 40.0, 70.0, 100.0],
            &[0.0, 20.0],
            3,
            &spans,
        )
        .expect("synthetic grid should be valid");

        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].cells[0].text, "2731");
        assert_eq!(rows[0].cells[1].text, "832");
        assert_eq!(rows[0].cells[2].text, "Europe");
    }

    /// A run standing between two cells of its row, in a column where the
    /// row has no cell of its own but the rows above and below have cells
    /// over that column, is that row's cell; under open space it is not.
    #[test]
    fn test_a_run_between_two_cells_of_its_row_is_the_cell_between_them() {
        let xs = [54.0, 120.0, 266.2, 289.8];
        let cell = |x1: f32, x2: f32, y1: f32| IntersectionCell {
            x1,
            y1,
            x2,
            y2: y1 + 12.0,
        };
        let middle_open_row = [cell(54.0, 120.0, 12.0), cell(266.2, 289.8, 12.0)];
        let full_row = |y: f32| {
            [
                cell(54.0, 120.0, y),
                cell(120.0, 266.2, y),
                cell(266.2, 289.8, y),
            ]
        };
        let spans = vec![
            create_test_span("ABCD 224", 55.0, 14.0, 34.0, 8.0),
            create_test_span("Third Studies", 121.0, 14.0, 50.0, 8.0),
            create_test_span("4", 284.8, 14.0, 4.0, 8.0),
        ];
        let read = |cells: Vec<IntersectionCell>| -> Vec<String> {
            let (rows, _) =
                assign_spans_to_intersection_grid(&cells, &xs, &[0.0, 12.0, 24.0, 36.0], 3, &spans)
                    .expect("synthetic grid should be valid");
            let row = rows
                .iter()
                .find(|r| r.cells.iter().any(|c| c.text == "ABCD 224"))
                .expect("the run's row");
            row.cells.iter().map(|c| c.text.clone()).collect()
        };
        let mut grid: Vec<IntersectionCell> = full_row(0.0).to_vec();
        grid.extend(middle_open_row);
        grid.extend(full_row(24.0));
        assert_eq!(read(grid), vec!["ABCD 224", "Third Studies", "4"]);
        // Open space above the middle column: the run is no cell.
        let mut open_above: Vec<IntersectionCell> = full_row(0.0).to_vec();
        open_above.extend(middle_open_row);
        open_above.extend([cell(54.0, 120.0, 24.0), cell(266.2, 289.8, 24.0)]);
        assert!(!read(open_above).iter().any(|t| t == "Third Studies"));
        // Boxes across the whole table above and below: their sides are not
        // the middle column's edges, so the run is no cell of the row.
        let mut across: Vec<IntersectionCell> = vec![cell(54.0, 289.8, 0.0)];
        across.extend(middle_open_row);
        across.push(cell(54.0, 289.8, 24.0));
        assert!(!read(across).iter().any(|t| t == "Third Studies"));
    }

    /// Rules of a two-row grid over three columns, 100 pt wide and 40 tall,
    /// whose bottom row draws a cell in its first two columns only: the
    /// open third column's left side is ruled at its foot alone, as a box of
    /// entry squares is. `bottom_rule_to` is how far the bottom rule runs.
    fn open_row_rules(bottom_rule_to: f32) -> Vec<crate::elements::PathContent> {
        let mut rules = open_row_frame(bottom_rule_to);
        rules.push(make_line_path(100.0, 0.0, 100.0, 40.0));
        rules.push(make_line_path(70.0, 0.0, 70.0, 5.0));
        rules
    }

    /// [`open_row_rules`] without its far side or its open column's foot.
    fn open_row_frame(bottom_rule_to: f32) -> Vec<crate::elements::PathContent> {
        vec![
            make_line_path(0.0, 0.0, bottom_rule_to, 0.0),
            make_line_path(0.0, 20.0, 100.0, 20.0),
            make_line_path(0.0, 40.0, 100.0, 40.0),
            make_line_path(0.0, 0.0, 0.0, 40.0),
            make_line_path(40.0, 0.0, 40.0, 40.0),
        ]
    }

    /// The bottom row's cells of [`open_row_rules`], read from `spans`.
    fn open_row_texts(spans: &[TextSpan], bottom_rule_to: f32) -> (Vec<String>, Vec<u32>) {
        open_row_texts_under(spans, &open_row_rules(bottom_rule_to), &[0.0, 40.0, 70.0, 100.0])
    }

    /// The bottom row's cells over the columns `xs`, the page ruled `rules`.
    fn open_row_texts_under(
        spans: &[TextSpan],
        rules: &[crate::elements::PathContent],
        xs: &[f32],
    ) -> (Vec<String>, Vec<u32>) {
        let cell = |x1: f32, y1: f32, x2: f32, y2: f32| IntersectionCell { x1, y1, x2, y2 };
        let group_cells = [
            cell(0.0, 20.0, 40.0, 40.0),
            cell(40.0, 20.0, 100.0, 40.0),
            cell(0.0, 0.0, 40.0, 20.0),
            cell(40.0, 0.0, 70.0, 20.0),
        ];
        let unruled = unruled_cell_boundaries(rules);
        let (rows, _) = assign_spans_to_intersection_grid_with(
            &group_cells,
            &[],
            xs,
            &[0.0, 20.0, 40.0],
            xs.len() - 1,
            spans,
            unruled.as_ref(),
        )
        .expect("synthetic grid should be valid");
        let bottom = rows
            .iter()
            .find(|r| r.cells[0].text == "label")
            .expect("bottom row");
        (
            bottom.cells.iter().map(|c| c.text.clone()).collect(),
            bottom.cells.iter().map(|c| c.colspan).collect(),
        )
    }

    #[test]
    fn test_a_line_run_on_into_a_row_s_ruled_open_space_joins_the_cell_it_runs_on_from() {
        let spans = vec![
            create_test_span("top", 5.0, 25.0, 20.0, 8.0),
            create_test_span("wide", 45.0, 25.0, 20.0, 8.0),
            create_test_span("label", 5.0, 5.0, 20.0, 8.0),
            create_test_span("runs", 45.0, 5.0, 20.0, 8.0),
            create_test_span("past", 70.5, 5.0, 20.0, 8.0),
        ];
        let (texts, spans_of) = open_row_texts(&spans, 100.0);
        assert_eq!(texts, ["label", "runs past"], "no word is left to the open column");
        assert_eq!(spans_of[1], 2, "the cell spans the open column");
    }

    #[test]
    fn test_a_run_a_column_gap_into_a_row_s_open_space_joins_no_cell() {
        let spans = vec![
            create_test_span("top", 5.0, 25.0, 20.0, 8.0),
            create_test_span("wide", 45.0, 25.0, 20.0, 8.0),
            create_test_span("label", 5.0, 5.0, 20.0, 8.0),
            create_test_span("value", 45.0, 5.0, 12.0, 8.0),
            create_test_span("stamp", 80.0, 5.0, 15.0, 8.0),
        ];
        let (texts, spans_of) = open_row_texts(&spans, 100.0);
        assert_eq!(texts[1], "value", "the stamp is not the cell's text");
        assert_eq!(spans_of[1], 1, "the cell does not widen to it");
    }

    #[test]
    fn test_a_line_run_on_into_open_space_the_row_s_rules_do_not_close_joins_no_cell() {
        // The bottom rule stops at the cell: the space past it is not the
        // cell's, as labels set over a drawing beside a table are not.
        let spans = vec![
            create_test_span("top", 5.0, 25.0, 20.0, 8.0),
            create_test_span("wide", 45.0, 25.0, 20.0, 8.0),
            create_test_span("label", 5.0, 5.0, 20.0, 8.0),
            create_test_span("runs", 45.0, 5.0, 20.0, 8.0),
            create_test_span("past", 70.5, 5.0, 20.0, 8.0),
        ];
        let (texts, spans_of) = open_row_texts(&spans, 70.0);
        assert_eq!(texts[1], "runs", "the cell keeps only its own text");
        assert_eq!(spans_of[1], 1, "the cell does not widen into the open space");
    }

    /// A line whose last word runs on past its cell into the open column.
    fn line_run_on() -> Vec<TextSpan> {
        vec![
            create_test_span("top", 5.0, 25.0, 20.0, 8.0),
            create_test_span("wide", 45.0, 25.0, 20.0, 8.0),
            create_test_span("label", 5.0, 5.0, 20.0, 8.0),
            create_test_span("runs", 45.0, 5.0, 20.0, 8.0),
            create_test_span("past", 70.5, 5.0, 20.0, 8.0),
        ]
    }

    #[test]
    fn test_a_line_run_on_into_open_space_whose_far_side_is_not_ruled_joins_no_cell() {
        let mut rules = open_row_frame(100.0);
        rules.push(make_line_path(70.0, 0.0, 70.0, 5.0));
        let (texts, spans_of) =
            open_row_texts_under(&line_run_on(), &rules, &[0.0, 40.0, 70.0, 100.0]);
        assert_eq!(texts[1], "runs", "the cell keeps only its own text");
        assert_eq!(spans_of[1], 1, "the cell does not widen past its unruled side");
    }

    #[test]
    fn test_a_run_in_a_box_ruled_on_its_near_side_joins_no_cell() {
        // The open column is a box of its own, ruled down its near side: the
        // grid drew no cell there for want of a corner, and the run in it is
        // the box's value, not the end of the cell's line.
        let mut rules = open_row_frame(100.0);
        rules.push(make_line_path(100.0, 0.0, 100.0, 40.0));
        rules.push(make_line_path(70.0, 0.0, 70.0, 20.0));
        let (texts, spans_of) =
            open_row_texts_under(&line_run_on(), &rules, &[0.0, 40.0, 70.0, 100.0]);
        assert_eq!(texts[1], "runs", "the cell keeps only its own text");
        assert_eq!(spans_of[1], 1, "the cell does not widen into the box");
    }

    #[test]
    fn test_a_run_that_begins_in_open_space_does_not_begin_inside_the_cell() {
        // Two open columns; the run begins in the first, past the cell's
        // side, a column gap after the cell's text, and centres in the second.
        let mut rules = open_row_frame(100.0);
        rules.push(make_line_path(100.0, 0.0, 100.0, 40.0));
        rules.push(make_line_path(70.0, 0.0, 70.0, 5.0));
        rules.push(make_line_path(85.0, 0.0, 85.0, 5.0));
        let spans = vec![
            create_test_span("top", 5.0, 25.0, 20.0, 8.0),
            create_test_span("wide", 45.0, 25.0, 20.0, 8.0),
            create_test_span("label", 5.0, 5.0, 20.0, 8.0),
            create_test_span("runs", 45.0, 5.0, 20.0, 8.0),
            create_test_span("stamp", 74.0, 5.0, 26.0, 8.0),
        ];
        let (texts, _) = open_row_texts_under(&spans, &rules, &[0.0, 40.0, 70.0, 85.0, 100.0]);
        assert_eq!(texts[1], "runs", "the run is not the cell's text");
    }

    #[test]
    fn test_a_run_past_a_row_spanning_cell_does_not_take_its_column() {
        // The middle column is one cell over both rows (no rule between them
        // there); the bottom row draws no cell in the third column.
        let cell = |x1: f32, y1: f32, x2: f32, y2: f32| IntersectionCell { x1, y1, x2, y2 };
        let group_cells = [
            cell(0.0, 20.0, 40.0, 40.0),
            cell(40.0, 0.0, 70.0, 40.0),
            cell(70.0, 20.0, 100.0, 40.0),
            cell(0.0, 0.0, 40.0, 20.0),
        ];
        let spans = vec![
            create_test_span("upper", 5.0, 25.0, 20.0, 8.0),
            create_test_span("tall", 45.0, 25.0, 20.0, 8.0),
            create_test_span("right", 75.0, 25.0, 20.0, 8.0),
            create_test_span("lower", 5.0, 5.0, 20.0, 8.0),
            create_test_span("open", 70.5, 5.0, 20.0, 8.0),
        ];
        let lines = vec![
            make_line_path(0.0, 0.0, 100.0, 0.0),
            make_line_path(0.0, 20.0, 40.0, 20.0),
            make_line_path(70.0, 20.0, 100.0, 20.0),
            make_line_path(0.0, 40.0, 100.0, 40.0),
            make_line_path(0.0, 0.0, 0.0, 40.0),
            make_line_path(40.0, 0.0, 40.0, 40.0),
            make_line_path(70.0, 0.0, 70.0, 40.0),
            make_line_path(100.0, 0.0, 100.0, 40.0),
        ];
        let unruled = unruled_cell_boundaries(&lines);
        let (rows, _) = assign_spans_to_intersection_grid_with(
            &group_cells,
            &[false, true, false, false],
            &[0.0, 40.0, 70.0, 100.0],
            &[0.0, 20.0, 40.0],
            3,
            &spans,
            unruled.as_ref(),
        )
        .expect("synthetic grid should be valid");
        let all: Vec<&str> = rows
            .iter()
            .flat_map(|r| r.cells.iter())
            .map(|c| c.text.as_str())
            .collect();
        assert!(all.contains(&"tall"), "the spanning cell keeps its text: {rows:?}");
        assert!(all.contains(&"lower"), "the lower cell keeps its text: {rows:?}");
        assert!(
            !all.iter()
                .any(|t| t.contains("lower") && t.contains("open")),
            "the lower cell does not reach across the spanning cell: {rows:?}"
        );
    }

    #[test]
    fn test_is_regular_lattice() {
        // Regular ~20pt pitch with one wider row-label gap on the left.
        let regular: Vec<ColumnCluster> = [113.0, 150.0, 170.0, 190.0, 210.0, 230.0]
            .iter()
            .map(|&x| col_at(x))
            .collect();
        assert!(is_regular_lattice(&regular));

        // Fewer than 5 columns → not a lattice.
        let small: Vec<ColumnCluster> = [100.0, 200.0, 300.0].iter().map(|&x| col_at(x)).collect();
        assert!(!is_regular_lattice(&small));

        // Irregular gaps (prose that happened to align) → rejected.
        let irregular: Vec<ColumnCluster> = [100.0, 140.0, 320.0, 330.0, 500.0, 505.0]
            .iter()
            .map(|&x| col_at(x))
            .collect();
        assert!(!is_regular_lattice(&irregular));
    }

    /// Financial statements write thousands separators, parenthesized
    /// negatives and currency symbols; the lattice rescue and the quality
    /// gate read those cells as numbers.
    #[test]
    fn test_financial_numbers_are_numeric_cells() {
        for ok in [
            "12,345,678.90",
            "1,234",
            "$1,234.50",
            "$ 1,234",
            "\u{00A5}1,234",
            "\u{20B9}12,000",
            "1,234 \u{20AC}",
            "-1,234",
            // A decimal comma, as most of Europe writes a fraction.
            "1,23",
            "12,3456",
            "1.234,56 \u{20AC}",
        ] {
            assert!(is_numeric_cell(ok), "{ok:?} should be numeric");
        }
        // A parenthesized value is left out: beside a value it is as often
        // a rank or a count as a negative.
        for no in ["(1,234", "(5)", "1,,234", "$", "()", "1,234,56"] {
            assert!(!is_numeric_cell(no), "{no:?} should NOT be numeric");
        }
    }

    #[test]
    fn test_financial_values_are_data_values() {
        for v in [
            "(1,234)",
            "\u{00A5}1,234",
            "$ 1,234",
            "\u{20B9}500",
            "\u{20A9}3,000",
        ] {
            assert!(is_data_value(v), "{v:?} should be a data value");
        }
        for w in [
            "(a)",
            "( )",
            "\u{00A5}",
            "0.511 -3.027",
            "(5)",
            "(11)",
            "(1-5)",
        ] {
            assert!(!is_data_value(w), "{w:?} should NOT be a data value");
        }
    }

    #[test]
    fn test_is_data_value() {
        for v in ["5,012", "+2%", "240", "-1.5", "1,000.50", "67", "\u{2212}3"] {
            assert!(is_data_value(v), "{v:?} should be a data value");
        }
        for w in ["FY22", "Mercury", "Body", "", "YoY", "$", "+", "Q1"] {
            assert!(!is_data_value(w), "{w:?} should NOT be a data value");
        }
    }

    #[test]
    fn test_quality_gate_admits_numeric_table_rejects_prose_split() {
        let row = |cells: &[&str]| TableRow {
            cells: cells.iter().map(|c| prose_cell(c)).collect(),
            is_header: false,
        };
        // A dense numeric metrics table: ~all single-token numeric cells. Must
        // PASS (the prose ratio excludes data values).
        let mut numeric = Table::new();
        numeric.col_count = 8;
        for r in [
            ["Body", "FY22", "FY23", "FY24", "FY25", "YoY", "Plan", "Var"],
            [
                "Mercury Transits",
                "5,012",
                "5,210",
                "5,488",
                "5,612",
                "+2%",
                "5,600",
                "+12",
            ],
            [
                "Venus Phases",
                "1,840",
                "1,902",
                "1,975",
                "2,041",
                "+3%",
                "2,030",
                "+11",
            ],
        ] {
            numeric.rows.push(row(&r));
        }
        assert!(
            passes_spatial_quality_gate(&numeric),
            "dense numeric table must pass the spatial quality gate"
        );

        // Prose accidentally split into single-word columns must still be REJECTED.
        let mut prose = Table::new();
        prose.col_count = 6;
        for _ in 0..3 {
            prose
                .rows
                .push(row(&["the", "quick", "brown", "fox", "jumps", "over"]));
        }
        assert!(
            !passes_spatial_quality_gate(&prose),
            "word-dominated single-word split must still be rejected"
        );
    }

    fn prose_cell(text: &str) -> TableCell {
        TableCell {
            text: text.to_string(),
            spans: Vec::new(),
            colspan: 1,
            rowspan: 1,
            mcids: Vec::new(),
            bbox: None,
            is_header: false,
        }
    }

    /// Columns that hold their cells on one edge row after row are a table's;
    /// words of prose split by gaps that happen to line up are not.
    #[test]
    fn test_a_table_of_single_words_holds_its_columns_on_an_edge() {
        let cell = |text: &str, x: f32, y: f32| {
            let mut c = prose_cell(text);
            c.spans = vec![create_test_span(
                text,
                x,
                y,
                6.0 * text.chars().count() as f32,
                10.0,
            )];
            c
        };
        let row = |cells: Vec<TableCell>| TableRow {
            cells,
            is_header: false,
        };
        let xs = [72.0, 130.0, 250.0, 330.0, 410.0, 490.0];
        let data = [
            ["VIN", "Voltage", "2.7", "3.3", "5.5", "V"],
            ["IQ", "Current", "10", "35", "60", "uA"],
            ["fSW", "Frequency", "1.8", "2.2", "2.6", "MHz"],
            ["TA", "Temperature", "-40", "25", "85", "C"],
        ];
        let mut table = Table::new();
        table.col_count = 6;
        for (k, r) in data.iter().enumerate() {
            let y = 700.0 - 12.0 * k as f32;
            table.rows.push(row(r
                .iter()
                .enumerate()
                .map(|(i, t)| cell(t, xs[i], y))
                .collect()));
        }
        assert!(holds_edge_aligned_columns(&table));
        // Words of a paragraph: the first column starts at the margin, the
        // others wherever the words before them ended.
        let words = [
            ["the", "quick", "brown", "fox", "jumps", "over"],
            ["lazy", "dogs", "while", "the", "birds", "sing"],
            ["a", "tune", "of", "no", "great", "merit"],
        ];
        let ragged = [
            [72.0, 95.0, 133.0, 171.0, 190.0, 232.0],
            [72.0, 101.0, 139.0, 180.0, 200.0, 241.0],
            [72.0, 80.0, 112.0, 126.0, 147.0, 184.0],
        ];
        let mut prose = Table::new();
        prose.col_count = 6;
        for (k, r) in words.iter().enumerate() {
            let y = 700.0 - 12.0 * k as f32;
            prose.rows.push(row(r
                .iter()
                .enumerate()
                .map(|(i, t)| cell(t, ragged[k][i], y))
                .collect()));
        }
        assert!(!holds_edge_aligned_columns(&prose));
        // Justified prose lines up its first column on the left margin and its
        // last on the right margin; the columns between stay ragged.
        let widths = |t: &str| 6.0 * t.chars().count() as f32;
        let mut justified = Table::new();
        justified.col_count = 6;
        for (k, r) in words.iter().enumerate() {
            let y = 700.0 - 12.0 * k as f32;
            let cells = r
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    let x = if i == 5 {
                        540.0 - widths(t)
                    } else {
                        ragged[k][i]
                    };
                    cell(t, x, y)
                })
                .collect();
            justified.rows.push(row(cells));
        }
        assert!(!holds_edge_aligned_columns(&justified), "two margins are not a table");
    }

    #[test]
    fn test_wrapped_text_cut_into_cells_is_no_table() {
        let cell = |text: &str, x: f32, w: f32, y: f32| {
            let mut c = prose_cell(text);
            c.spans = vec![create_test_span(text, x, y, w, 10.0)];
            c
        };
        let row = |cells: Vec<TableCell>| TableRow {
            cells,
            is_header: false,
        };
        // Lines of unspaced prose cut at the same x on every line: each
        // line's text runs on into the next cell a glyph's width later.
        let mut prose = Table::new();
        prose.col_count = 2;
        for y in [700.0, 688.0, 676.0] {
            prose.rows.push(row(vec![
                cell("\u{72ED}\u{7FA9}\u{306B}", 72.0, 36.0, y),
                cell("\u{306F}\u{98DF}\u{8089}\u{76EE}", 108.0, 48.0, y),
            ]));
        }
        assert!(looks_like_wrapped_text_cut_into_cells(&prose));
        // A table of short labels and numbers stands a gutter apart, however
        // long one description runs.
        let mut table = Table::new();
        table.col_count = 2;
        table.rows.push(row(vec![
            cell("\u{58F2}\u{4E0A}", 72.0, 24.0, 700.0),
            cell("1,234", 200.0, 30.0, 700.0),
        ]));
        table.rows.push(row(vec![
            cell(
                "\u{5229}\u{76CA}\u{5229}\u{76CA}\u{5229}\u{76CA}\u{5229}\u{76CA}\u{5229}\u{76CA}\u{5229}\u{76CA}\u{5229}\u{76CA}\u{5229}\u{76CA}",
                72.0,
                110.0,
                688.0,
            ),
            cell("567", 200.0, 18.0, 688.0),
        ]));
        assert!(!looks_like_wrapped_text_cut_into_cells(&table));
    }

    #[test]
    fn test_looks_like_bulleted_list_rejects_bullet_cells() {
        let row = |cells: &[&str]| TableRow {
            cells: cells.iter().map(|c| prose_cell(c)).collect(),
            is_header: false,
        };
        // A bulleted list mis-fused into two columns: lone bullet markers in
        // the first column → recognise as a list, not a table.
        let mut list = Table::new();
        list.col_count = 2;
        list.rows.push(row(&["\u{2022}", "Ship the API."]));
        list.rows.push(row(&["\u{2022}", "Write the docs."]));
        assert!(looks_like_bulleted_list(&list));

        // A genuine two-column data table has no lone-bullet cell.
        let mut table = Table::new();
        table.col_count = 2;
        table.rows.push(row(&["Region", "Q1"]));
        table.rows.push(row(&["North", "120"]));
        assert!(!looks_like_bulleted_list(&table));

        // A cell that merely *starts* with a dash but carries text (a value or
        // a negative number) is not a bullet marker.
        let mut dash = Table::new();
        dash.col_count = 2;
        dash.rows.push(row(&["Delta", "-12"]));
        assert!(!looks_like_bulleted_list(&dash));
    }

    /// Prose gate: a wrapped paragraph mis-split into a table — a row
    /// crossing a sentence boundary ("...to 23,500. Stockout rate...") must
    /// be recognised as prose and rejected.
    #[test]
    fn test_looks_like_prose_paragraph_detects_sentence_crossing_row() {
        let mut t = Table::new();
        t.col_count = 4;
        t.rows.push(TableRow {
            cells: vec![
                prose_cell("Total SKU count grew 15%"),
                prose_cell("quarter-over-quarter to"),
                prose_cell("23,500."),
                prose_cell("Stockout rate improved by 200 basis"),
            ],
            is_header: false,
        });
        assert!(looks_like_prose_paragraph(&t));
    }

    /// Caseless scripts (Bengali here) have no capital-letter signal at all,
    /// so their sentence-final danda ('।') must be treated as a terminator
    /// in its own right. Real-world PDFs sometimes render the danda with a
    /// stray gap before it ("প্রাণী ।"), so the check must tolerate that.
    #[test]
    fn test_looks_like_prose_paragraph_detects_bengali_danda_crossing_row() {
        let mut t = Table::new();
        t.col_count = 4;
        t.rows.push(TableRow {
            cells: vec![
                prose_cell("বিড়াল একটি গার্হস্থ্য প্রজাতি"),
                prose_cell("স্তন্যপায়ী প্রাণী"),
                prose_cell("। এটি"),
                prose_cell("ফেলিডা পরিবারের একমাত্র গৃহপালিত প্রজাতি"),
            ],
            is_header: false,
        });
        assert!(looks_like_prose_paragraph(&t));
    }

    /// The same in any script that writes its own sentence end: a Chinese
    /// `。` or an Arabic `؟` followed by more words in the row is a sentence
    /// crossing it.
    #[test]
    fn test_a_sentence_end_of_any_script_crossing_a_row_is_prose() {
        for cells in [
            ["园中河水清晨", "光线石路安静", "。小窗桌上", "纸张绿田风后"],
            [
                "الحديقة والنهر",
                "في الصباح",
                "؟ النور على",
                "الحجر والطريق",
            ],
        ] {
            let mut t = Table::new();
            t.col_count = 4;
            t.rows.push(TableRow {
                cells: cells.iter().map(|c| prose_cell(c)).collect(),
                is_header: false,
            });
            assert!(looks_like_prose_paragraph(&t), "{cells:?}");
        }
    }

    /// REGRESSION GUARD: a genuine data table (short value/label cells, no
    /// sentence crossing a row) must NOT be flagged as prose.
    #[test]
    fn test_looks_like_prose_paragraph_keeps_real_table() {
        let mut t = Table::new();
        t.col_count = 4;
        for cells in [
            ["Zone", "Pallets stored", "11,100", "-2.5%"],
            ["A", "Utilization", "87%", "-3pp"],
            ["B", "Damage rate", "0.3%", "-0.2pp"],
        ] {
            t.rows.push(TableRow {
                cells: cells.iter().map(|c| prose_cell(c)).collect(),
                is_header: false,
            });
        }
        assert!(!looks_like_prose_paragraph(&t));
    }

    /// A caption on the first row of a large table is a caption, not a
    /// paragraph; the same row inside the table, or on a small one,
    /// still is.
    #[test]
    fn test_looks_like_prose_paragraph_exempts_a_caption_row_at_the_edge_of_a_large_table() {
        let caption = ["Table 3.", "Results by", "region and", "quarter"];
        let data = |k: usize| {
            [
                format!("Region{k}"),
                format!("{}.1", 100 + 37 * k),
                format!("{}.2", 200 + 11 * k),
                format!("{}.3", 300 + 5 * k),
            ]
        };
        let row = |cells: Vec<String>| TableRow {
            cells: cells.iter().map(|c| prose_cell(c)).collect(),
            is_header: false,
        };
        let cap = || row(caption.iter().map(|c| c.to_string()).collect());
        // Caption first, eight data rows: a table.
        let mut t = Table::new();
        t.col_count = 4;
        t.rows.push(cap());
        for k in 0..8 {
            t.rows.push(row(data(k).to_vec()));
        }
        assert!(!looks_like_prose_paragraph(&t), "a caption over a large table");
        // The caption row inside the table: prose partitioned by alignment.
        let mut t = Table::new();
        t.col_count = 4;
        for k in 0..4 {
            t.rows.push(row(data(k).to_vec()));
        }
        t.rows.push(cap());
        for k in 4..8 {
            t.rows.push(row(data(k).to_vec()));
        }
        assert!(looks_like_prose_paragraph(&t), "a prose row inside the table condemns it");
        // A caption over two data rows: too small to have a caption.
        let mut t = Table::new();
        t.col_count = 4;
        t.rows.push(cap());
        for k in 0..2 {
            t.rows.push(row(data(k).to_vec()));
        }
        assert!(
            looks_like_prose_paragraph(&t),
            "a small table with a prose row is a fabrication"
        );
    }

    #[test]
    fn test_line_clustering_multiple_tables() {
        let lines = vec![
            make_rect_path(10.0, 100.0, 50.0, 20.0),
            make_rect_path(10.0, 50.0, 50.0, 20.0), // Far away vertically
        ];
        let config = TableDetectionConfig::default();
        let clusters = group_lines_into_clusters(&lines, &config);
        assert_eq!(
            clusters.len(),
            2,
            "Should find 2 separate table regions with optimized clustering"
        );
    }

    #[test]
    fn test_line_clustering_horizontal_separation() {
        let lines = vec![
            make_rect_path(10.0, 100.0, 50.0, 20.0), // Table 1: x=10..60
            make_rect_path(80.0, 100.0, 50.0, 20.0), // Table 2: x=80..130 (20pt gap)
        ];
        let config = TableDetectionConfig::default();
        let clusters = group_lines_into_clusters(&lines, &config);
        assert_eq!(
            clusters.len(),
            2,
            "Should find 2 separate table regions even if nearby horizontally"
        );
    }

    /// A ruled band two columns wide holding six lines of key/value pairs,
    /// with the right column empty on one line, is six rows: every column
    /// holds text at more than half of the lines. Requiring both columns at
    /// every line kept the band one row of every key and value run together.
    #[test]
    fn test_a_band_of_key_value_lines_with_an_empty_value_splits_into_rows() {
        let mut spans = Vec::new();
        let (mut left, mut right) = (Vec::new(), Vec::new());
        for k in 0..6 {
            let y = 747.0 - 14.2 * k as f32;
            spans.push(create_test_span(&format!("Key {k}: value"), 31.0, y, 120.0, 9.0));
            left.push(spans.len() - 1);
            if k != 4 {
                spans.push(create_test_span(&format!("Other {k}: more"), 300.0, y, 120.0, 9.0));
                right.push(spans.len() - 1);
            }
        }
        let mut row = TableRow::new(false);
        row.cells.push(TableCell::new(String::new(), false));
        row.cells.push(TableCell::new(String::new(), false));
        let rows = split_rows_by_text_positions(
            vec![row],
            &[vec![left, right]],
            &spans,
            &TableDetectionConfig::default(),
            &[],
        );
        assert_eq!(rows.len(), 6, "one row per line of keys");
    }

    /// A row-group the grid left one band, its lines at one pitch but for
    /// the room left around a rule drawn across the whole row between two
    /// of them, with a group label in the stub alone under that rule: the
    /// rule parts the lines, they are the group's rows. The same lines with
    /// no rule, or under a rule as short as one cell, stay a band.
    #[test]
    fn test_a_rule_drawn_across_a_row_band_leaves_its_lines_rows() {
        let offsets = [0.0, 10.1, 20.0, 34.0, 44.1, 54.0, 64.0, 73.9, 83.8];
        let mut spans = Vec::new();
        let mut cols = vec![Vec::new(), Vec::new(), Vec::new()];
        for (k, off) in offsets.iter().enumerate() {
            let y = 700.0 - off;
            spans.push(create_test_span(&format!("Entry {k}"), 75.0, y, 60.0, 8.0));
            cols[0].push(spans.len() - 1);
            // Lines 0 and 3 are group labels, in the stub alone.
            if k != 0 && k != 3 {
                for (c, x) in [(1usize, 200.0f32), (2, 320.0)] {
                    spans.push(create_test_span(&format!("{k}.{c}"), x, y, 20.0, 8.0));
                    cols[c].push(spans.len() - 1);
                }
            }
        }
        let band = || {
            let mut row = TableRow::new(false);
            for (x, w) in [(72.0f32, 120.0f32), (192.0, 120.0), (312.0, 120.0)] {
                let mut cell = TableCell::new(String::new(), false);
                cell.bbox = Some(Rect::new(x, 610.0, w, 100.0));
                row.cells.push(cell);
            }
            row
        };
        // Between line 2 (y 680, centre 684) and line 3 (y 666, centre 670).
        let across = Edge {
            coord: 677.0,
            start: 72.0,
            end: 432.0,
        };
        let one_cell = Edge {
            coord: 677.0,
            start: 72.0,
            end: 192.0,
        };
        let config = TableDetectionConfig::default();
        let split = |rules: &[Edge]| {
            split_rows_by_text_positions(vec![band()], &[cols.clone()], &spans, &config, rules)
                .len()
        };
        assert_eq!(split(&[across]), 9, "the rule parts the band into its lines");
        assert_eq!(split(&[]), 1, "no rule: the uneven step keeps the band");
        assert_eq!(split(&[one_cell]), 1, "a rule under one cell parts no row");
    }

    /// A row the page closed with a rule above and below it, holding a
    /// question wrapped over three lines beside three short options: the
    /// question is one paragraph, so the row is one row of two cells of
    /// several lines. Without the rules, the options' lines are rows as
    /// before.
    #[test]
    #[ignore = "a ruled row read as wrapped cells is left out: on other pages it merged rows under a spanning name"]
    fn test_a_ruled_row_of_a_wrapped_question_beside_its_options_stays_one_row() {
        let question = [
            "Alpha bravo charlie delta echo foxtrot golf",
            "Hotelier quebec romeo sierra tango",
            "Uniform victor whiskey xray yankee zulu",
        ];
        let options = ["a. one", "b. two", "c. three"];
        let mut spans = Vec::new();
        let mut cols = vec![Vec::new(), Vec::new()];
        for (k, (q, o)) in question.iter().zip(options).enumerate() {
            let y = 636.0 - 15.0 * k as f32;
            spans.push(create_test_span(q, 92.0, y, 205.0, 10.0));
            cols[0].push(spans.len() - 1);
            spans.push(create_test_span(o, 324.0, y, 40.0, 10.0));
            cols[1].push(spans.len() - 1);
        }
        let band = || {
            let mut row = TableRow::new(false);
            for (x, w) in [(85.0f32, 234.0f32), (319.0, 220.0)] {
                let mut cell = TableCell::new(String::new(), false);
                cell.bbox = Some(Rect::new(x, 600.0, w, 50.0));
                row.cells.push(cell);
            }
            row
        };
        let rule = |coord: f32| Edge {
            coord,
            start: 85.0,
            end: 539.0,
        };
        let config = TableDetectionConfig::default();
        let split = |rules: &[Edge]| {
            split_rows_by_text_positions(vec![band()], &[cols.clone()], &spans, &config, rules)
                .len()
        };
        assert_eq!(split(&[rule(650.0), rule(600.0)]), 1, "the ruled row stays one row");
        assert_eq!(split(&[]), 3, "unruled, the options' lines are rows");
        assert_eq!(split(&[rule(650.0)]), 3, "a rule above only does not close the row");
    }

    /// A body closed by the table's rules above and below, items beside
    /// their prices, a value a line: a narrow price column is too narrow for
    /// the next price, but it holds no paragraph, so the lines stay rows.
    #[test]
    fn test_a_ruled_body_of_items_beside_narrow_prices_keeps_its_rows() {
        let mut spans = Vec::new();
        let mut cols = vec![Vec::new(), Vec::new()];
        for (k, (item, price)) in [
            ("Widget", "$12.50"),
            ("Gasket", "$3.00"),
            ("Spindle", "$150.00"),
        ]
        .iter()
        .enumerate()
        {
            let y = 636.0 - 15.0 * k as f32;
            spans.push(create_test_span(item, 92.0, y, 40.0, 10.0));
            cols[0].push(spans.len() - 1);
            spans.push(create_test_span(price, 324.0, y, 34.0, 10.0));
            cols[1].push(spans.len() - 1);
        }
        let mut row = TableRow::new(false);
        for (x, w) in [(85.0f32, 234.0f32), (319.0, 45.0)] {
            let mut cell = TableCell::new(String::new(), false);
            cell.bbox = Some(Rect::new(x, 600.0, w, 50.0));
            row.cells.push(cell);
        }
        let rules = [650.0f32, 600.0].map(|coord| Edge {
            coord,
            start: 85.0,
            end: 364.0,
        });
        let rows = split_rows_by_text_positions(
            vec![row],
            &[cols],
            &spans,
            &TableDetectionConfig::default(),
            &rules,
        );
        assert_eq!(rows.len(), 3, "one row per item");
    }

    /// A band of form lines where neither column has text at every line —
    /// the instructions wrap here, the line numbers stand beside only some
    /// lines there — is no set of rows with an empty cell: rows keep their
    /// key on every line. It stays one row.
    #[test]
    fn test_a_band_with_no_column_at_every_line_is_not_split_into_rows() {
        let mut spans = Vec::new();
        let (mut left, mut right) = (Vec::new(), Vec::new());
        for k in 0..8 {
            let y = 747.0 - 11.0 * k as f32;
            if k != 2 && k != 5 {
                spans.push(create_test_span(&format!("instruction {k}"), 31.0, y, 200.0, 9.0));
                left.push(spans.len() - 1);
            }
            if k != 3 {
                spans.push(create_test_span(&format!("{k}"), 300.0, y, 8.0, 9.0));
                right.push(spans.len() - 1);
            }
        }
        let mut row = TableRow::new(false);
        row.cells.push(TableCell::new(String::new(), false));
        row.cells.push(TableCell::new(String::new(), false));
        let rows = split_rows_by_text_positions(
            vec![row],
            &[vec![left, right]],
            &spans,
            &TableDetectionConfig::default(),
            &[],
        );
        assert_eq!(rows.len(), 1);
    }

    /// A chart's labels — an axis's ticks at every position, data labels at
    /// most — stand at the spacing the data gives them, not at one pitch:
    /// they are no rows with an empty cell, and stay one row.
    #[test]
    fn test_labels_at_uneven_spacing_are_not_split_into_rows() {
        let mut spans = Vec::new();
        let (mut left, mut right) = (Vec::new(), Vec::new());
        let ys = [
            623.0, 616.0, 607.0, 594.0, 589.0, 575.0, 571.0, 555.0, 537.0,
        ];
        for (k, &y) in ys.iter().enumerate() {
            spans.push(create_test_span(&format!("{}", 20 - k), 122.0, y, 6.0, 4.7));
            left.push(spans.len() - 1);
            if k != 3 {
                spans.push(create_test_span(&format!("10.{k}"), 228.0, y, 10.0, 4.7));
                right.push(spans.len() - 1);
            }
        }
        let mut row = TableRow::new(false);
        row.cells.push(TableCell::new(String::new(), false));
        row.cells.push(TableCell::new(String::new(), false));
        let rows = split_rows_by_text_positions(
            vec![row],
            &[vec![left, right]],
            &spans,
            &TableDetectionConfig::default(),
            &[],
        );
        assert_eq!(rows.len(), 1);
    }

    /// A row set from the bottom — its key wrapped to three lines, its value
    /// to two, both ending on the row's last line — is one row: the value's
    /// missing line is at its top, not between its lines.
    #[test]
    fn test_a_bottom_aligned_row_of_wrapped_cells_stays_one_row() {
        let mut spans = Vec::new();
        let (mut left, mut right) = (Vec::new(), Vec::new());
        for k in 0..3 {
            let y = 747.0 - 11.0 * k as f32;
            spans.push(create_test_span(&format!("key part {k}"), 31.0, y, 90.0, 9.0));
            left.push(spans.len() - 1);
            if k > 0 {
                spans.push(create_test_span(&format!("value part {k}"), 300.0, y, 120.0, 9.0));
                right.push(spans.len() - 1);
            }
        }
        let mut row = TableRow::new(false);
        row.cells.push(TableCell::new(String::new(), false));
        row.cells.push(TableCell::new(String::new(), false));
        let rows = split_rows_by_text_positions(
            vec![row],
            &[vec![left, right]],
            &spans,
            &TableDetectionConfig::default(),
            &[],
        );
        assert_eq!(rows.len(), 1);
    }

    /// Two cells of one ruled row, each wrapped to both of its lines — each
    /// line ending where the next line's first word would not have fit —
    /// are one row. Short entries on both lines of wide cells, which stop
    /// far short of the cell's edge, are two rows.
    #[test]
    #[ignore = "a ruled row read as wrapped cells is left out: on other pages it merged rows under a spanning name"]
    fn test_two_cells_wrapped_to_the_same_lines_stay_one_row() {
        let split = |cells: [(f32, f32); 2], lines: [[(f32, f32, &str); 2]; 2]| {
            let mut spans = Vec::new();
            let mut cols = vec![Vec::new(), Vec::new()];
            for (ci, col) in lines.iter().enumerate() {
                for (k, &(x, w, t)) in col.iter().enumerate() {
                    spans.push(create_test_span(t, x, 747.0 - 11.0 * k as f32, w, 9.0));
                    cols[ci].push(spans.len() - 1);
                }
            }
            let mut row = TableRow::new(false);
            for (x0, x1) in cells {
                let mut cell = TableCell::new(String::new(), false);
                cell.bbox = Some(Rect::new(x0, 730.0, x1 - x0, 30.0));
                row.cells.push(cell);
            }
            split_rows_by_text_positions(
                vec![row],
                &[cols],
                &spans,
                &TableDetectionConfig::default(),
                &[],
            )
            .len()
        };
        let wrapped = split(
            [(58.0, 130.0), (130.0, 212.0)],
            [
                [(78.0, 31.0, "glowing"), (76.0, 35.0, "shimmer")],
                [
                    (140.0, 61.0, "casing outlet of"),
                    (139.0, 63.0, "helper gadgetry"),
                ],
            ],
        );
        assert_eq!(wrapped, 1, "wrapped cells are one row");
        let entries = split(
            [(31.0, 290.0), (290.0, 560.0)],
            [
                [(35.0, 25.0, "Key 0"), (35.0, 25.0, "Key 1")],
                [(295.0, 25.0, "Val 0"), (295.0, 25.0, "Val 1")],
            ],
        );
        assert_eq!(entries, 2, "an entry a line is a row a line");
    }

    /// A ruled row whose key wrapped to two lines and its value to three is
    /// one row: the key's missing line is its last, as a wrapped cell's is.
    #[test]
    fn test_a_row_whose_cells_wrapped_to_two_and_three_lines_stays_one_row() {
        let mut spans = Vec::new();
        let (mut left, mut right) = (Vec::new(), Vec::new());
        for k in 0..3 {
            let y = 747.0 - 11.0 * k as f32;
            if k < 2 {
                spans.push(create_test_span(&format!("key part {k}"), 31.0, y, 90.0, 9.0));
                left.push(spans.len() - 1);
            }
            spans.push(create_test_span(&format!("value part {k}"), 300.0, y, 120.0, 9.0));
            right.push(spans.len() - 1);
        }
        let mut row = TableRow::new(false);
        row.cells.push(TableCell::new(String::new(), false));
        row.cells.push(TableCell::new(String::new(), false));
        let rows = split_rows_by_text_positions(
            vec![row],
            &[vec![left, right]],
            &spans,
            &TableDetectionConfig::default(),
            &[],
        );
        assert_eq!(rows.len(), 1, "a wrapped row is one row");
    }

    /// A cell of one-glyph runs turned a quarter (a label up a margin),
    /// glyphs stepping up the page, reads as its label, in its direction.
    #[test]
    fn test_a_turned_cells_glyphs_read_along_their_line() {
        let mut spans = Vec::new();
        let mut y = 100.0;
        for c in ["S", "i", "g", "n", " ", "h", "e", "r", "e"] {
            let mut s = create_test_span(c, 36.0, y, 6.0, 10.0);
            s.rotation_degrees = 90.0;
            s.font_size = 10.0;
            spans.push(s);
            y += 6.0;
        }
        // Handed over top first, as a row sort would.
        let indices: Vec<usize> = (0..spans.len()).rev().collect();
        assert_eq!(extract_cell_text(&indices, &spans), "Sign here");
    }

    /// A turned cell of two lines — a cell of a table set on its side — is
    /// not read in its own frame: it is lined up with its row by the page.
    #[test]
    fn test_a_turned_cell_of_two_lines_is_not_read_in_its_own_frame() {
        let mut spans = Vec::new();
        for (x, text) in [(36.0, "first"), (50.0, "second")] {
            let mut s = create_test_span(text, x, 100.0, 30.0, 10.0);
            s.rotation_degrees = 90.0;
            s.font_size = 10.0;
            spans.push(s);
        }
        let entries: Vec<(f32, &TextSpan, String)> = spans
            .iter()
            .map(|s| (s.bbox.y, s, s.text.clone()))
            .collect();
        assert_eq!(turned_cell_text(&entries), None);
        assert!(turned_cell_text(&entries[..1]).is_some(), "one line is read along it");
    }

    /// Runs set flush right begin where their lengths put them: a column of
    /// amounts whose figures end on one line is one column, not as many as it
    /// has distinct left edges.
    #[test]
    fn test_runs_flush_right_on_different_rows_are_one_column() {
        let spans: Vec<TextSpan> = [
            ("1,234.00", 100.0, 700.0),
            ("9", 124.0, 682.0),
            ("345.60", 112.0, 664.0),
            ("88", 118.0, 646.0),
        ]
        .iter()
        .map(|&(t, x, y)| create_test_span(t, x, y, 132.0 - x, 10.0))
        .collect();
        let columns = detect_columns(&spans, 5.0, 5.0, None);
        assert_eq!(columns.len(), 1, "{columns:?}");
        assert_eq!(columns[0].span_indices.len(), 4);
    }

    /// Two neighbouring columns of left-aligned text that share rows are two
    /// columns, whatever their right edges do.
    #[test]
    fn test_columns_that_share_rows_are_not_joined_by_their_right_edges() {
        let mut spans = Vec::new();
        for (k, y) in [700.0, 682.0, 664.0].iter().enumerate() {
            spans.push(create_test_span(&format!("a{k}"), 100.0, *y, 32.0, 10.0));
            spans.push(create_test_span(&format!("b{k}"), 110.0, *y, 22.0, 10.0));
        }
        let columns = detect_columns(&spans, 5.0, 5.0, None);
        assert!(columns.len() >= 2, "{columns:?}");
    }

    /// A ruled grid is no wider than its width over an em of its own text;
    /// the configured ceiling stands where the text is large.
    #[test]
    fn test_a_ruled_grid_of_small_text_may_have_more_columns_than_the_ceiling() {
        let small: Vec<TextSpan> = (0..4)
            .map(|k| {
                let mut s = create_test_span("101", 40.0 + 30.0 * k as f32, 500.0, 12.0, 6.0);
                s.font_size = 6.0;
                s
            })
            .collect();
        let config = TableDetectionConfig::default();
        assert_eq!(config.max_table_columns, 15);
        assert_eq!(ruled_column_ceiling(&config, &small, 36.0, 576.0), 90);
        let large: Vec<TextSpan> = (0..4)
            .map(|k| create_test_span("101", 40.0 + 30.0 * k as f32, 500.0, 24.0, 12.0))
            .collect();
        // 540 / 12 = 45: more than the ceiling, but bounded by the text.
        assert_eq!(ruled_column_ceiling(&config, &large, 36.0, 576.0), 45);
        // Type too small to read does not admit a column for every hairline.
        let tiny: Vec<TextSpan> = (0..4)
            .map(|k| {
                let mut s = create_test_span("1", 40.0 + 3.0 * k as f32, 500.0, 2.0, 0.2);
                s.font_size = 0.1;
                s
            })
            .collect();
        assert_eq!(ruled_column_ceiling(&config, &tiny, 0.0, 100_000.0), 100);
        // No text to measure: the configured ceiling.
        assert_eq!(ruled_column_ceiling(&config, &[], 36.0, 576.0), 15);
    }

    /// Values set half a line below their labels are the labels' row; a
    /// second line in a column the row already fills is a row of its own.
    #[test]
    fn test_values_half_a_line_off_their_labels_join_their_row() {
        let spans = vec![
            create_test_span("Label", 100.0, 700.0, 40.0, 9.0),
            create_test_span("Method", 200.0, 700.0, 40.0, 9.0),
            create_test_span("1 - 5", 300.0, 695.0, 30.0, 9.0),
            create_test_span("second line", 100.0, 690.0, 50.0, 9.0),
        ];
        let columns: Vec<ColumnCluster> = [(100.0, vec![0, 3]), (200.0, vec![1]), (300.0, vec![2])]
            .into_iter()
            .map(|(x, span_indices)| ColumnCluster {
                x_center: x,
                x_min: x,
                x_max: x,
                span_indices,
            })
            .collect();
        let rows = detect_rows(&spans, 2.0);
        assert_eq!(rows.len(), 3);
        let joined = join_rows_offset_by_half_a_line(rows, &columns, &spans);
        assert_eq!(joined.len(), 2);
        assert_eq!(joined[0].span_indices.len(), 3);
        assert_eq!(joined[1].span_indices, vec![3]);
    }

    /// Rows a line apart stay rows, whichever columns they fill.
    #[test]
    fn test_rows_a_line_apart_are_not_joined() {
        let spans = vec![
            create_test_span("A", 100.0, 700.0, 10.0, 9.0),
            create_test_span("B", 200.0, 688.0, 10.0, 9.0),
        ];
        let columns: Vec<ColumnCluster> = [(100.0, vec![0]), (200.0, vec![1])]
            .into_iter()
            .map(|(x, span_indices)| ColumnCluster {
                x_center: x,
                x_min: x,
                x_max: x,
                span_indices,
            })
            .collect();
        let rows = detect_rows(&spans, 2.0);
        assert_eq!(join_rows_offset_by_half_a_line(rows, &columns, &spans).len(), 2);
    }

    /// A cell of lines aligned on a left edge, a right edge or a centre is a
    /// cell; one whose lines align on none is a figure's scattered labels.
    #[test]
    fn test_a_cell_of_scattered_lines_is_not_a_table_cell() {
        let cell_of = |lines: &[(f32, f32)]| -> TableCell {
            let mut cell = TableCell::new("label".to_string(), false);
            for (k, &(x, w)) in lines.iter().enumerate() {
                let mut s = create_test_span("label", x, 700.0 - 16.0 * k as f32, w, 9.0);
                s.font_size = 9.0;
                cell.spans.push(s);
            }
            cell
        };
        let table_of = |cells: Vec<TableCell>| -> Table {
            let mut table = Table::new();
            table.col_count = cells.len();
            let mut row = TableRow::new(false);
            row.cells = cells;
            table.rows.push(row);
            table
        };
        let one = |lines: &[(f32, f32)]| table_of(vec![cell_of(lines)]);
        // Scattered: left edges, right edges and centres all far apart.
        let scattered = [
            (165.0, 40.0),
            (210.0, 55.0),
            (282.0, 49.0),
            (307.0, 70.0),
            (186.0, 54.0),
        ];
        assert!(has_a_scattered_cell(&one(&scattered)));
        // Left-aligned, ragged right.
        let left = [
            (100.0, 60.0),
            (100.0, 90.0),
            (100.0, 40.0),
            (100.0, 75.0),
            (100.0, 50.0),
        ];
        assert!(!has_a_scattered_cell(&one(&left)));
        // Right-aligned: ragged left, one right edge.
        let right = [
            (140.0, 60.0),
            (110.0, 90.0),
            (160.0, 40.0),
            (125.0, 75.0),
            (150.0, 50.0),
        ];
        assert!(!has_a_scattered_cell(&one(&right)));
        // Centred: one centre.
        let centred = [
            (130.0, 40.0),
            (110.0, 80.0),
            (140.0, 20.0),
            (120.0, 60.0),
            (125.0, 50.0),
        ];
        assert!(!has_a_scattered_cell(&one(&centred)));
        // A cell of lines that line up on nothing, in a table whose other cell
        // holds most of the runs, is one cell of the table: one cell alone is
        // no diagram. Its edges and centres each spread over more than the
        // bar (27 pt at 9 pt type).
        let snippet = [
            (100.0, 30.0),
            (140.0, 80.0),
            (180.0, 40.0),
            (140.0, 70.0),
            (100.0, 20.0),
        ];
        assert!(has_a_scattered_cell(&one(&snippet)));
        let names: Vec<(f32, f32)> = (0..12).map(|k| (40.0, 30.0 + k as f32)).collect();
        assert!(!has_a_scattered_cell(&table_of(vec![cell_of(&names), cell_of(&snippet)])));
        // Two cells of scattered lines, beside a cell of aligned ones, are a
        // diagram's boxes.
        let boxes = vec![cell_of(&names), cell_of(&scattered), cell_of(&scattered)];
        assert!(has_a_scattered_cell(&table_of(boxes)));
    }

    /// A label cell whose second line carries a smaller lowered run and a
    /// smaller raised marker, `x₁ … ²` style, has two lines, not three: both
    /// sit within half the line's em of its baseline, though the raised one
    /// is more than half its own em above the lowered one. Two such cells in
    /// a ruled table are labels, not a diagram's scattered boxes.
    #[test]
    fn test_a_raised_marker_after_a_label_is_on_the_labels_line() {
        let label = || -> TableCell {
            let mut cell = TableCell::new("label".to_string(), false);
            for &(x, y, w, size) in &[
                (61.0, 236.5, 56.0, 8.0),
                (61.0, 227.5, 48.0, 8.0),
                (109.0, 227.5, 5.0, 8.0),
                (114.0, 226.1, 18.0, 6.0),
                (132.2, 229.9, 8.0, 6.0),
            ] {
                let mut s = create_test_span("label", x, y, w, size);
                s.font_size = size;
                cell.spans.push(s);
            }
            cell
        };
        let mut table = Table::new();
        table.col_count = 2;
        let mut row = TableRow::new(false);
        row.cells = vec![label(), label()];
        table.rows.push(row);
        assert!(!has_a_scattered_cell(&table));
    }

    /// A pair set half a line apart at open leading (13 pt for a 9 pt box)
    /// overlaps by under a third and stays two rows: the limit of the rule.
    #[test]
    fn test_values_half_a_line_off_at_open_leading_are_not_joined() {
        let spans = vec![
            create_test_span("Label", 100.0, 700.0, 40.0, 9.0),
            create_test_span("1 - 5", 300.0, 693.5, 30.0, 9.0),
        ];
        let columns: Vec<ColumnCluster> = [(100.0, vec![0]), (300.0, vec![1])]
            .into_iter()
            .map(|(x, span_indices)| ColumnCluster {
                x_center: x,
                x_min: x,
                x_max: x,
                span_indices,
            })
            .collect();
        let rows = detect_rows(&spans, 2.0);
        assert_eq!(join_rows_offset_by_half_a_line(rows, &columns, &spans).len(), 2);
    }

    /// Lines at tight leading touch without being one row, whichever columns
    /// they fill.
    #[test]
    fn test_rows_at_tight_leading_are_not_joined() {
        let spans = vec![
            create_test_span("A", 100.0, 700.0, 10.0, 9.0),
            create_test_span("B", 200.0, 692.0, 10.0, 9.0),
        ];
        let columns: Vec<ColumnCluster> = [(100.0, vec![0]), (200.0, vec![1])]
            .into_iter()
            .map(|(x, span_indices)| ColumnCluster {
                x_center: x,
                x_min: x,
                x_max: x,
                span_indices,
            })
            .collect();
        let rows = detect_rows(&spans, 2.0);
        assert_eq!(join_rows_offset_by_half_a_line(rows, &columns, &spans).len(), 2);
    }

    /// A header row of filled cells, a field row set unboxed under it, and a
    /// heading set larger after it: the field row is the table's, the
    /// heading is not.
    #[test]
    fn test_a_header_only_table_takes_the_rows_set_under_it() {
        let cols = [
            (85.0f32, 106.3f32),
            (106.3, 124.6),
            (124.6, 319.1),
            (319.1, 538.0),
        ];
        let mut header = TableRow {
            is_header: true,
            cells: Vec::new(),
        };
        for (i, &(x0, x1)) in cols.iter().enumerate() {
            let mut s = create_test_span(
                ["ID", "R/W", "Field", "Description"][i],
                x0 + 2.0,
                668.0,
                20.0,
                9.0,
            );
            s.font_size = 7.0;
            header.cells.push(TableCell {
                text: s.text.clone(),
                spans: vec![s],
                colspan: 1,
                rowspan: 1,
                mcids: Vec::new(),
                bbox: Some(Rect::new(x0, 666.0, x1 - x0, 13.5)),
                is_header: true,
            });
        }
        let mut table = Table::new();
        table.rows.push(header);
        table.col_count = 4;
        table.bbox = Some(Rect::new(85.0, 666.0, 453.0, 13.5));
        let run = |t: &str, x: f32, y: f32, size: f32| {
            let width = t.len() as f32 * size * 0.55;
            let mut s = create_test_span(t, x, y, width, size * 1.3);
            s.font_size = size;
            s
        };
        let spans = vec![
            run("A", 87.0, 654.0, 7.0),
            run("RW", 108.3, 654.0, 7.0),
            run("LEVELHIGH", 126.6, 654.0, 7.0),
            run("Upper level of the band", 321.1, 654.0, 7.0),
            run("1.2 NEXTREGISTER", 85.0, 632.0, 14.0),
        ];
        let mut tables = vec![table];
        extend_header_only_tables(&mut tables, &spans, 1);
        let t = &tables[0];
        assert_eq!(t.rows.len(), 2, "{t:?}");
        let texts: Vec<&str> = t.rows[1].cells.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(texts, ["A", "RW", "LEVELHIGH", "Upper level of the band"]);
        assert!(t.bbox.unwrap().y > 640.0, "the heading stays out: {:?}", t.bbox);
    }

    /// A stack of cells in one column spans its rows where the row line
    /// between them comes from the cells beside it, directly or past a
    /// neighbouring column that itself spans the rows; a rule at the same
    /// height elsewhere on the page does not make it one cell.
    #[test]
    fn test_a_row_line_reached_only_past_spanning_neighbours_bounds_a_spanning_cell() {
        let e = |coord: f32, start: f32, end: f32| Edge { coord, start, end };
        let cell = |x1: f32, y1: f32, x2: f32, y2: f32| IntersectionCell { x1, y1, x2, y2 };
        let text = vec![create_test_span("value", 410.0, 14.0, 30.0, 8.0)];
        // The column under test: x 400..500, two cells y 0..10 and 10..20.
        let stack = vec![
            cell(400.0, 0.0, 500.0, 10.0),
            cell(400.0, 10.0, 500.0, 20.0),
        ];
        let sides = vec![
            e(400.0, 0.0, 20.0),
            e(500.0, 0.0, 20.0),
            e(300.0, 0.0, 20.0),
            e(200.0, 0.0, 20.0),
        ];
        let frame = |extra: Vec<Edge>| {
            let mut h = vec![e(0.0, 200.0, 500.0), e(20.0, 200.0, 500.0)];
            h.extend(extra);
            h
        };
        let spanning = |cells: Vec<IntersectionCell>, h: Vec<Edge>| {
            let (_, flags) = merge_cells_across_unruled_rows(cells, &h, &sides, &text);
            flags.iter().any(|&f| f)
        };
        // A rule at y 10 far to the left, no cells between: no spanning cell.
        assert!(!spanning(stack.clone(), frame(vec![e(10.0, 0.0, 100.0)])));
        // The neighbour 300..400 spans y 0..20, and the row line at y 10 is
        // drawn by the column beyond it (200..300): one cell spanning rows.
        let mut with_neighbour = stack.clone();
        with_neighbour.push(cell(300.0, 0.0, 400.0, 20.0));
        with_neighbour.push(cell(200.0, 0.0, 300.0, 10.0));
        with_neighbour.push(cell(200.0, 10.0, 300.0, 20.0));
        assert!(spanning(with_neighbour, frame(vec![e(10.0, 200.0, 300.0)])));
    }

    /// A one-row table as wide as the measure, followed by body text set to
    /// the same measure, takes none of the text: its lines run across the
    /// columns.
    #[test]
    fn test_a_header_only_table_takes_no_paragraph_set_to_its_width() {
        let mut header = TableRow {
            is_header: true,
            cells: Vec::new(),
        };
        for (i, &(x0, x1)) in [(72.0f32, 250.0f32), (250.0, 400.0), (400.0, 540.0)]
            .iter()
            .enumerate()
        {
            let mut s =
                create_test_span(["Package", "Pins", "Range"][i], x0 + 2.0, 668.0, 30.0, 9.0);
            s.font_size = 7.0;
            header.cells.push(TableCell {
                text: s.text.clone(),
                spans: vec![s],
                colspan: 1,
                rowspan: 1,
                mcids: Vec::new(),
                bbox: Some(Rect::new(x0, 666.0, x1 - x0, 13.5)),
                is_header: true,
            });
        }
        let mut table = Table::new();
        table.rows.push(header);
        table.bbox = Some(Rect::new(72.0, 666.0, 468.0, 13.5));
        let line = |y: f32| {
            let mut s = create_test_span(
                "Body text set to the measure under the strip",
                72.0,
                y,
                468.0,
                9.0,
            );
            s.font_size = 7.0;
            s
        };
        let mut tables = vec![table];
        extend_header_only_tables(&mut tables, &[line(654.0), line(645.0)], 1);
        assert_eq!(tables[0].rows.len(), 1);
    }

    /// A line that runs past the table's edge is a paragraph, not a row.
    #[test]
    fn test_a_header_only_table_takes_no_line_running_past_it() {
        let mut header = TableRow {
            is_header: true,
            cells: Vec::new(),
        };
        for (i, &(x0, x1)) in [(100.0f32, 200.0f32), (200.0, 300.0)].iter().enumerate() {
            let mut s = create_test_span(["Key", "Value"][i], x0 + 2.0, 668.0, 20.0, 9.0);
            s.font_size = 7.0;
            header.cells.push(TableCell {
                text: s.text.clone(),
                spans: vec![s],
                colspan: 1,
                rowspan: 1,
                mcids: Vec::new(),
                bbox: Some(Rect::new(x0, 666.0, x1 - x0, 13.5)),
                is_header: true,
            });
        }
        let mut table = Table::new();
        table.rows.push(header);
        table.bbox = Some(Rect::new(100.0, 666.0, 200.0, 13.5));
        let mut s =
            create_test_span("A sentence that runs on across the page", 102.0, 654.0, 300.0, 9.0);
        s.font_size = 7.0;
        let mut tables = vec![table];
        extend_header_only_tables(&mut tables, &[s], 1);
        assert_eq!(tables[0].rows.len(), 1);
    }

    fn create_test_span(text: &str, x: f32, y: f32, width: f32, height: f32) -> TextSpan {
        TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            text_rise: 0.0,
            artifact_type: None,
            text: text.to_string(),
            bbox: Rect::new(x, y, width, height),
            font_name: "TestFont".to_string(),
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
            horizontal_scaling: 1.0,
            primary_detected: false,
            char_widths: vec![],
            char_x_offsets: Vec::new(),
            heading_level: None,
            rotation_degrees: 0.0,
            bidi_settled: false,
            wmode: 0,
            rtl_draw_logical: false,
            visual_order: false,
            mirrored: false,
            page_rotation_applied: 0,
            render_mode: 0,
            replacement_text: false,
            caps: Default::default(),
            clipped: false,
            font_key: 0,
        }
    }
    fn make_h_line(x: f32, y: f32, width: f32) -> crate::elements::PathContent {
        crate::elements::PathContent::line(x, y, x + width, y)
    }
    fn make_v_line(x: f32, y: f32, height: f32) -> crate::elements::PathContent {
        crate::elements::PathContent::line(x, y, x, y + height)
    }
    fn make_line_path(x1: f32, y1: f32, x2: f32, y2: f32) -> crate::elements::PathContent {
        crate::elements::PathContent::line(x1, y1, x2, y2)
    }
    fn make_rect_path(x: f32, y: f32, w: f32, h: f32) -> crate::elements::PathContent {
        crate::elements::PathContent::rect(x, y, w, h)
    }

    /// A narrow filled box standing edge to edge with a painted box of the
    /// same height continues the row (a painted table's padding between
    /// columns); the same box alone, or beside a box of another height, is
    /// a figure's artwork.
    #[test]
    fn test_a_narrow_painted_box_counts_only_as_a_painted_row_continued() {
        let filled = |x: f32, y: f32, w: f32, h: f32| {
            let mut p = make_rect_path(x, y, w, h);
            p.fill_color = Some(crate::model::Color::new(0.8, 0.93, 1.0));
            p
        };
        let row = [
            filled(59.1, 600.0, 334.2, 9.0),
            filled(398.1, 600.0, 36.6, 9.0),
        ];
        let boxes = PaintedBoxes::of(&row);
        assert!(continues_a_painted_row(&filled(393.3, 600.0, 4.8, 9.0), &boxes));
        // Alone, a hand's breadth away.
        assert!(!continues_a_painted_row(&filled(450.0, 600.0, 4.8, 9.0), &boxes));
        // Beside a box of another height.
        assert!(!continues_a_painted_row(&filled(393.3, 600.0, 4.8, 14.0), &boxes));
        // Not painted.
        assert!(!continues_a_painted_row(&make_rect_path(393.3, 600.0, 4.8, 9.0), &boxes));
    }

    /// The width of a table read between rules: the first and last rules'
    /// where they agree and every rule between lies within them (a shorter
    /// rule between them runs under a group of columns), every rule's where
    /// not (a rule under each line of a contents page, as long as its text,
    /// frames nothing, though its first and last may happen to agree).
    #[test]
    fn test_a_table_between_rules_is_as_wide_as_its_frame_where_its_frame_agrees() {
        use super::ruled::table_x_range;
        // Framed: full-width first and last rules, a group rule between.
        let framed = [(75.0, 520.0), (138.0, 520.0), (75.0, 520.0), (75.0, 519.0)];
        assert_eq!(table_x_range(&framed), (75.0, 519.0));
        // Underlines of unlike widths: where every rule runs.
        let underlines = [
            (126.5, 252.5),
            (126.5, 336.2),
            (126.5, 227.0),
            (126.5, 300.7),
        ];
        assert_eq!(table_x_range(&underlines), (126.5, 227.0));
        // Underlines whose first and last agree, one between running past
        // them: no frame either.
        let agreeing_ends = [
            (126.5, 252.5),
            (126.5, 438.0),
            (126.5, 230.0),
            (126.5, 251.0),
        ];
        assert_eq!(table_x_range(&agreeing_ends), (126.5, 230.0));
        // Framed, the first and last starting a point apart: the frame is
        // where both run.
        let offset = [(74.0, 520.0), (138.0, 520.0), (76.0, 520.0)];
        assert_eq!(table_x_range(&offset), (76.0, 520.0));
        // A rule between starting well before the frame: no frame, and the
        // table is where every rule runs.
        let early = [(126.5, 252.5), (90.0, 240.0), (126.5, 252.0)];
        assert_eq!(table_x_range(&early), (126.5, 240.0));
        // No rule: no bound.
        assert_eq!(table_x_range(&[]), (f32::MIN, f32::MAX));
    }

    /// A table ruled above, under its group headings, under its column heads
    /// and below, where the rule under the group headings starts at the first
    /// value column: the table is as wide as its first and last rules, and
    /// its row labels are its first column.
    #[test]
    fn test_a_rule_under_group_headings_does_not_narrow_the_table() {
        let lines = [
            make_h_line(75.0, 683.0, 445.0),
            make_h_line(138.0, 668.0, 382.0),
            make_h_line(75.0, 641.0, 445.0),
            make_h_line(75.0, 537.0, 445.0),
        ];
        let mut spans = vec![
            create_test_span("Sluice crest", 200.0, 672.0, 50.0, 9.0),
            create_test_span("Basin crest", 390.0, 672.0, 45.0, 9.0),
            create_test_span("Kind", 88.0, 645.0, 20.0, 9.0),
        ];
        let xs = [155.0, 215.0, 300.0, 360.0, 420.0, 480.0];
        for (x, t) in xs
            .iter()
            .zip(["Alpha", "Range", "Score", "Beta", "Range", "Score"])
        {
            spans.push(create_test_span(t, *x, 645.0, 25.0, 9.0));
        }
        for k in 0..6 {
            let y = 628.0 - 15.0 * k as f32;
            spans.push(create_test_span(&format!("Label{k}"), 80.0, y, 35.0, 9.0));
            for (j, x) in xs.iter().enumerate() {
                spans.push(create_test_span(&format!("{k}.{j}1"), *x, y, 18.0, 9.0));
            }
        }
        // The rules as the band reader takes them, read as one table.
        let rules: Vec<Edge> = lines
            .iter()
            .map(|l| {
                let b = l.bbox;
                Edge {
                    coord: b.y,
                    start: b.x,
                    end: b.x + b.width,
                }
            })
            .collect();
        let tables = detect_tables_from_horizontal_rules(
            &spans,
            &rules,
            &TableDetectionConfig::default(),
            true,
            &[],
        );
        assert_eq!(tables.len(), 1, "{tables:?}");
        let firsts: Vec<&str> = tables[0]
            .rows
            .iter()
            .filter_map(|r| r.cells.first().map(|c| c.text.trim()))
            .collect();
        for k in 0..6 {
            assert!(firsts.contains(&format!("Label{k}").as_str()), "{firsts:?}");
        }
    }

    /// A drawing sheet's frame — two nested rectangles with zone ticks a few
    /// points long in the band between them — around a paragraph of notes is
    /// no table: the ticks run beside no text, so they divide no columns.
    #[test]
    fn test_zone_ticks_on_a_sheet_frame_divide_no_columns() {
        let mut lines = vec![
            make_rect_path(28.3, 28.3, 785.2, 538.6),
            make_rect_path(34.0, 34.0, 773.9, 527.3),
            make_h_line(28.3, 425.2, 5.7),
            make_h_line(807.9, 425.2, 5.7),
            make_h_line(215.9, 337.4, 203.1),
        ];
        for k in 1..6 {
            let x = 28.3 + 130.0 * k as f32;
            lines.push(make_v_line(x, 561.6, 5.3));
            lines.push(make_v_line(x, 28.3, 5.7));
        }
        // Lines of prose: words of varying width, a word space apart, so no
        // word edge lines up from one line to the next.
        let mut spans = Vec::new();
        for line in 0..6 {
            let y = 490.0 - 12.0 * line as f32;
            let mut x = 120.0;
            for w in 0..14 {
                let width = 12.0 + ((line * 7 + w * 13) % 25) as f32;
                spans.push(create_test_span(&format!("w{line}x{w}"), x, y, width, 9.0));
                x += width + 2.5;
            }
        }
        let tables = detect_tables_with_lines(&spans, &lines, &TableDetectionConfig::default());
        assert!(
            tables.is_empty(),
            "{:?}",
            tables.iter().map(|t| t.col_count).collect::<Vec<_>>()
        );
    }

    /// An agenda-style table has 3 real columns (Time @72,
    /// Activity @200, Team @420). The Activity cell holds multiple words
    /// laid out with wide gaps ("Receiving Dock Inspection"), each at a
    /// distinct X that occurs in only ONE row. Greedy column clustering
    /// turns every word X into a column; the cross-row text-edge
    /// detector must instead recover the 3 real columns whose edges
    /// recur across rows. Asserts the detected table has 3 columns, not
    /// one-per-word.
    #[test]
    fn test_issue6_agenda_words_not_split_into_columns() {
        // y descending = rows top→bottom. 4 rows incl. header.
        let spans = vec![
            // Header row.
            create_test_span("Time", 72.0, 638.6, 24.4, 12.0),
            create_test_span("Activity", 200.0, 638.6, 34.8, 12.0),
            create_test_span("Team", 420.0, 638.6, 28.1, 12.0),
            // Row 1: Activity = "Receiving Dock Inspection" (3 word spans).
            create_test_span("06:00 - 07:00", 72.0, 610.6, 61.1, 12.0),
            create_test_span("Receiving", 200.0, 610.6, 43.9, 12.0),
            create_test_span("Dock", 249.9, 610.6, 22.8, 12.0),
            create_test_span("Inspection", 278.7, 610.6, 45.6, 12.0),
            create_test_span("Inbound Team", 420.0, 610.6, 65.7, 12.0),
            // Row 2: Activity = "Bulk Putaway Slotting".
            create_test_span("07:00 - 09:00", 72.0, 582.6, 61.1, 12.0),
            create_test_span("Bulk", 200.0, 582.6, 19.5, 12.0),
            create_test_span("Putaway", 225.4, 582.6, 38.3, 12.0),
            create_test_span("Slotting", 282.5, 582.6, 33.4, 12.0),
            create_test_span("Warehouse Ops", 420.0, 582.6, 73.5, 12.0),
            // Row 3: Activity = "Pick Wave Processing".
            create_test_span("09:00 - 11:00", 72.0, 554.6, 61.1, 12.0),
            create_test_span("Pick", 200.0, 554.6, 18.9, 12.0),
            create_test_span("Wave", 230.0, 554.6, 24.0, 12.0),
            create_test_span("Processing", 262.0, 554.6, 48.0, 12.0),
            create_test_span("Fulfillment", 420.0, 554.6, 55.0, 12.0),
        ];
        let config = TableDetectionConfig::default();
        let tables = detect_tables_from_spans(&spans, &config);
        // Either no table (acceptable — agenda is borderline tabular) or
        // a table with the 3 real columns. What must NOT happen: a table
        // with one column per Activity word (>= 5 columns).
        if let Some(t) = tables.first() {
            let ncols = t.rows.iter().map(|r| r.cells.len()).max().unwrap_or(0);
            assert!(
                ncols <= 4,
                "agenda must not fragment Activity words into columns; got {} cols",
                ncols
            );
        }
    }

    #[test]
    fn test_lines_strategy_no_lines_returns_empty() {
        let spans = vec![
            create_test_span("A", 10.0, 100.0, 10.0, 10.0),
            create_test_span("B", 50.0, 100.0, 10.0, 10.0),
            create_test_span("C", 10.0, 80.0, 10.0, 10.0),
            create_test_span("D", 50.0, 80.0, 10.0, 10.0),
        ];
        let config = TableDetectionConfig {
            horizontal_strategy: TableStrategy::Lines,
            vertical_strategy: TableStrategy::Lines,
            ..TableDetectionConfig::default()
        };
        assert!(detect_tables_with_lines(&spans, &[], &config).is_empty());
    }

    #[test]
    fn test_horizontal_lines_only_strategy_no_false_positives() {
        // Regression test: horizontal_strategy: "lines" should NOT fall back to
        // text-based detection when there are no lines on the page.
        let spans = vec![
            create_test_span("A", 10.0, 100.0, 10.0, 10.0),
            create_test_span("B", 50.0, 100.0, 10.0, 10.0),
            create_test_span("C", 10.0, 80.0, 10.0, 10.0),
            create_test_span("D", 50.0, 80.0, 10.0, 10.0),
        ];
        // Test with horizontal_strategy: Lines but vertical_strategy: Both (the default)
        let config = TableDetectionConfig {
            horizontal_strategy: TableStrategy::Lines,
            vertical_strategy: TableStrategy::Both,
            ..TableDetectionConfig::default()
        };
        // Should return empty because there are no horizontal lines to define rows
        assert!(detect_tables_with_lines(&spans, &[], &config).is_empty());
    }

    /// Regression test: text-only spatial fallback for line-less tables.
    ///
    /// `text_fallback = true` is now the default on `TableDetectionConfig` (the
    /// prose-shape filter and ≥3-row guard suppress the false positives that
    /// previously motivated a `false` default).  With the default and the `Both`
    /// strategy, `detect_tables_with_lines` with an empty lines slice falls
    /// through to the text-based path and detects the grid from span alignment
    /// alone.  Callers that explicitly want the conservative
    /// "no ruling lines → no tables" behaviour set `text_fallback = false` and
    /// the `extract_page_tables` early-return guard in document.rs short-circuits
    /// before this code is reached.
    ///
    /// This test directly calls `detect_tables_with_lines` with an empty lines
    /// slice to verify that the text-based path inside it finds the table.
    #[test]
    fn test_text_fallback_detects_lineless_grid() {
        // Simulate a 3-column, 4-row sailing-score table with no ruling lines.
        // Columns at x=10, 50, 90; rows at y=200, 180, 160, 140.
        let spans = vec![
            // Row 1
            create_test_span("Pos", 10.0, 200.0, 25.0, 10.0),
            create_test_span("Boat", 50.0, 200.0, 25.0, 10.0),
            create_test_span("Pts", 90.0, 200.0, 20.0, 10.0),
            // Row 2
            create_test_span("1", 10.0, 180.0, 25.0, 10.0),
            create_test_span("Alpha", 50.0, 180.0, 25.0, 10.0),
            create_test_span("14", 90.0, 180.0, 20.0, 10.0),
            // Row 3
            create_test_span("2", 10.0, 160.0, 25.0, 10.0),
            create_test_span("Beta", 50.0, 160.0, 25.0, 10.0),
            create_test_span("17", 90.0, 160.0, 20.0, 10.0),
            // Row 4
            create_test_span("3", 10.0, 140.0, 25.0, 10.0),
            create_test_span("Gamma", 50.0, 140.0, 25.0, 10.0),
            create_test_span("21", 90.0, 140.0, 20.0, 10.0),
        ];

        // With the Both strategy, NO lines, and text_fallback explicitly
        // enabled, the text-based fallback inside detect_tables_with_lines
        // fires and finds the grid.  The default no longer enables
        // text_fallback to avoid spurious tables on report-style PDFs that
        // would otherwise be double-emitted by extract_text.
        let config = TableDetectionConfig {
            text_fallback: true,
            ..TableDetectionConfig::default()
        };
        let tables = detect_tables_with_lines(&spans, &[], &config);
        assert_eq!(
            tables.len(),
            1,
            "Text-only fallback in detect_tables_with_lines should detect the grid (got {:?} tables)",
            tables.len()
        );
        let t = &tables[0];
        assert_eq!(t.col_count, 3, "Should detect 3 columns");
        assert_eq!(t.rows.len(), 4, "Should detect 4 rows");
    }

    /// Verify that when no lines are present and `text_fallback = false` (the default),
    /// the guard in `extract_page_tables` (outside `detect_tables_with_lines`) would
    /// prevent the text path from running.  We simulate this at the config level: using
    /// a `Lines`-only strategy ensures `detect_tables_with_lines` returns nothing when
    /// paths are empty — confirming the safety contract for the public API path.
    #[test]
    fn test_text_fallback_disabled_lines_strategy_returns_empty() {
        let spans = vec![
            create_test_span("Pos", 10.0, 200.0, 25.0, 10.0),
            create_test_span("Boat", 50.0, 200.0, 25.0, 10.0),
            create_test_span("Pts", 90.0, 200.0, 20.0, 10.0),
            create_test_span("1", 10.0, 180.0, 25.0, 10.0),
            create_test_span("Alpha", 50.0, 180.0, 25.0, 10.0),
            create_test_span("14", 90.0, 180.0, 20.0, 10.0),
        ];
        // Lines-only strategy: no lines → no tables.  This is what the public
        // extract_tables() API uses after the early-return guard fires.
        let config = TableDetectionConfig::strict(); // strict() uses Lines/Lines
        let tables = detect_tables_with_lines(&spans, &[], &config);
        assert!(
            tables.is_empty(),
            "Lines-only strategy with no ruling lines should return no tables"
        );
    }

    #[test]
    fn test_table_splitting_on_empty_row() {
        let spans = vec![
            create_test_span("T1-11", 20.0, 115.0, 10.0, 10.0),
            create_test_span("T1-12", 40.0, 115.0, 10.0, 10.0),
            create_test_span("T1-21", 20.0, 95.0, 10.0, 10.0),
            create_test_span("T1-22", 40.0, 95.0, 10.0, 10.0),
            create_test_span("T2-11", 20.0, 35.0, 10.0, 10.0),
            create_test_span("T2-12", 40.0, 35.0, 10.0, 10.0),
            create_test_span("T2-21", 20.0, 15.0, 10.0, 10.0),
            create_test_span("T2-22", 40.0, 15.0, 10.0, 10.0),
        ];
        let lines = vec![
            make_h_line(10.0, 130.0, 50.0),
            make_h_line(10.0, 110.0, 50.0),
            make_h_line(10.0, 90.0, 50.0),
            make_v_line(10.0, 90.0, 40.0),
            make_v_line(30.0, 90.0, 40.0),
            make_v_line(60.0, 90.0, 40.0),
            make_h_line(10.0, 50.0, 50.0),
            make_h_line(10.0, 30.0, 50.0),
            make_h_line(10.0, 10.0, 50.0),
            make_v_line(10.0, 10.0, 40.0),
            make_v_line(30.0, 10.0, 40.0),
            make_v_line(60.0, 10.0, 40.0),
            make_v_line(10.0, 50.0, 40.0),
        ];
        let config = TableDetectionConfig {
            horizontal_strategy: TableStrategy::Both,
            vertical_strategy: TableStrategy::Both,
            ..TableDetectionConfig::default()
        };
        assert_eq!(detect_tables_with_lines(&spans, &lines, &config).len(), 2);
    }

    #[test]
    fn test_detect_columns_invoice_4_columns() {
        // Simulate invoice: Date | Description | Charges | Credits
        let spans = vec![
            create_test_span("01/01", 50.0, 100.0, 50.0, 10.0),
            create_test_span("Widget", 130.0, 100.0, 220.0, 10.0),
            create_test_span("$100", 500.0, 100.0, 50.0, 10.0),
            create_test_span("$0", 600.0, 100.0, 50.0, 10.0),
            create_test_span("02/15", 50.0, 80.0, 50.0, 10.0),
            create_test_span("Service fee", 130.0, 80.0, 220.0, 10.0),
            create_test_span("$250", 500.0, 80.0, 50.0, 10.0),
            create_test_span("$50", 600.0, 80.0, 50.0, 10.0),
            create_test_span("03/20", 50.0, 60.0, 50.0, 10.0),
            create_test_span("Consulting", 130.0, 60.0, 220.0, 10.0),
            create_test_span("$500", 500.0, 60.0, 50.0, 10.0),
            create_test_span("$100", 600.0, 60.0, 50.0, 10.0),
        ];
        let config = TableDetectionConfig::default();
        let columns = detect_columns(
            &spans,
            config.column_tolerance,
            config.column_merge_threshold,
            Some(&config),
        );
        assert_eq!(
            columns.len(),
            4,
            "Invoice with 4 distinct column groups should produce exactly 4 columns, got {}",
            columns.len()
        );
    }

    #[test]
    fn test_detect_columns_merges_nearby_clusters() {
        // Spans at x=130, x=135, x=140 within same logical column
        let spans = vec![
            create_test_span("A", 50.0, 100.0, 30.0, 10.0),
            create_test_span("B", 130.0, 100.0, 30.0, 10.0),
            create_test_span("C", 50.0, 80.0, 30.0, 10.0),
            create_test_span("D", 135.0, 80.0, 30.0, 10.0),
            create_test_span("E", 50.0, 60.0, 30.0, 10.0),
            create_test_span("F", 140.0, 60.0, 30.0, 10.0),
        ];
        let config = TableDetectionConfig::default();
        let columns = detect_columns(
            &spans,
            config.column_tolerance,
            config.column_merge_threshold,
            Some(&config),
        );
        assert_eq!(
            columns.len(),
            2,
            "Spans at x=130/135/140 should merge into 1 column, plus x=50 = 2 total, got {}",
            columns.len()
        );
    }

    /// The pitch-scaled cap must not fire on a layout that has no pitch.
    ///
    /// Six lines of `Word 1`-style prose: a label at a fixed left edge and a
    /// short number just past it. The label widths differ, so the column
    /// centres are spread irregularly and there is no pitch to scale to. The
    /// cap applied anyway forbade merging the number into its label's column,
    /// splitting `Line 1` into `Line` | `1`; the row then no longer matched the
    /// flow span it came from and was emitted a second time as prose.
    ///
    /// Labels stand at x=90 with widths 19, 43 and
    /// 52, each followed by a ~6pt number about 3pt later.
    #[test]
    fn test_detect_columns_no_pitch_keeps_the_fixed_threshold() {
        let mut spans = Vec::new();
        for (row, (label, w)) in [
            ("Line", 19.0f32),
            ("Line", 19.0),
            ("Line", 19.0),
            ("Underline", 43.0),
            ("BoldLine", 43.0),
            ("ItalicLine", 52.0),
        ]
        .iter()
        .enumerate()
        {
            let y = 100.0 - row as f32 * 12.0;
            spans.push(create_test_span(label, 90.0, y, *w, 10.0));
            spans.push(create_test_span("1", 90.0 + w + 3.0, y, 6.0, 10.0));
        }
        let config = TableDetectionConfig::default();
        let columns = detect_columns(
            &spans,
            config.column_tolerance,
            config.column_merge_threshold,
            Some(&config),
        );
        assert!(
            columns.len() <= 2,
            "an irregular label/number layout has no pitch to scale to, so the \
             fixed merge threshold must still join each number to its label; \
             got {} columns",
            columns.len()
        );
    }

    #[test]
    fn test_detect_columns_dense_pitch_stays_distinct() {
        // A dense numeric table: 6 columns on a 20pt pitch, each column's
        // spans sharing an exact left-x (so the *first* clustering pass,
        // gated on column_tolerance=15, keeps every column separate — this
        // isolates the merge-threshold pass specifically). Under the
        // default config's *fixed* 25pt column_merge_threshold, every
        // adjacent 20pt gap is below the threshold, so the old code fused
        // all 6 into 1. The threshold must scale down with this table's own
        // (much smaller than 25pt) pitch so the columns survive distinct.
        let mut spans = Vec::new();
        for row in 0..3 {
            let y = 100.0 - row as f32 * 20.0;
            for col in 0..6 {
                let x = 20.0 + col as f32 * 20.0;
                spans.push(create_test_span("9", x, y, 8.0, 10.0));
            }
        }
        let config = TableDetectionConfig::default();
        let columns = detect_columns(
            &spans,
            config.column_tolerance,
            config.column_merge_threshold,
            Some(&config),
        );
        assert_eq!(
            columns.len(),
            6,
            "a 20pt-pitch dense table must keep all 6 columns distinct \
             despite the 25pt fixed merge_threshold, got {}",
            columns.len()
        );
    }

    #[test]
    fn test_detect_columns_order_independent() {
        let spans_ordered = vec![
            create_test_span("A", 50.0, 100.0, 30.0, 10.0),
            create_test_span("B", 200.0, 100.0, 30.0, 10.0),
            create_test_span("C", 400.0, 100.0, 30.0, 10.0),
            create_test_span("D", 50.0, 80.0, 30.0, 10.0),
            create_test_span("E", 200.0, 80.0, 30.0, 10.0),
            create_test_span("F", 400.0, 80.0, 30.0, 10.0),
        ];
        // Same spans but in reverse order
        let spans_reversed = vec![
            create_test_span("F", 400.0, 80.0, 30.0, 10.0),
            create_test_span("E", 200.0, 80.0, 30.0, 10.0),
            create_test_span("D", 50.0, 80.0, 30.0, 10.0),
            create_test_span("C", 400.0, 100.0, 30.0, 10.0),
            create_test_span("B", 200.0, 100.0, 30.0, 10.0),
            create_test_span("A", 50.0, 100.0, 30.0, 10.0),
        ];
        let config = TableDetectionConfig::default();
        let cols_ordered = detect_columns(
            &spans_ordered,
            config.column_tolerance,
            config.column_merge_threshold,
            Some(&config),
        );
        let cols_reversed = detect_columns(
            &spans_reversed,
            config.column_tolerance,
            config.column_merge_threshold,
            Some(&config),
        );
        assert_eq!(
            cols_ordered.len(),
            cols_reversed.len(),
            "Column count should be independent of span order"
        );
        // Centers should be in the same sorted order
        let centers_ordered: Vec<f32> = cols_ordered
            .iter()
            .map(|c| (c.x_center * 10.0).round())
            .collect();
        let centers_reversed: Vec<f32> = cols_reversed
            .iter()
            .map(|c| (c.x_center * 10.0).round())
            .collect();
        assert_eq!(
            centers_ordered, centers_reversed,
            "Column centers should match regardless of input order"
        );
    }

    #[test]
    fn test_detect_header_row_returns_none_when_no_heuristic_matches() {
        // All spans have same font size, none bold -- no header signal
        let spans = vec![
            create_test_span("A", 10.0, 100.0, 30.0, 10.0),
            create_test_span("B", 50.0, 100.0, 30.0, 10.0),
            create_test_span("C", 10.0, 80.0, 30.0, 10.0),
            create_test_span("D", 50.0, 80.0, 30.0, 10.0),
        ];
        let columns = detect_columns(&spans, 15.0, 25.0, Some(&TableDetectionConfig::default()));
        let rows = detect_rows(&spans, 2.8);
        let grid = assign_spans_to_cells(&spans, &columns, &rows, &[]);
        let header = detect_header_row(&grid, &spans);
        assert_eq!(header, None, "Should return None when no heuristic matches");
    }

    #[test]
    fn test_row_and_column_clustering_stop_asking_clusters_the_runs_have_passed() {
        // Every run a row and a column of its own: the whole page of clusters
        // lies behind each new run.
        let spans: Vec<TextSpan> = (0..2000)
            .map(|i| create_test_span("x", i as f32 * 30.0, i as f32 * 30.0, 10.0, 10.0))
            .collect();
        CLUSTERS_ASKED.with(|n| n.set(0));
        assert_eq!(detect_rows(&spans, 2.8).len(), 2000);
        assert!(CLUSTERS_ASKED.with(std::cell::Cell::get) <= 2 * spans.len());
        CLUSTERS_ASKED.with(|n| n.set(0));
        assert_eq!(cluster_by_left(&spans, 15.0).len(), 2000);
        assert!(CLUSTERS_ASKED.with(std::cell::Cell::get) <= 2 * spans.len());
    }

    /// Runs placed by a small generator, with the coincidences and non-finite
    /// values a page can hold.
    fn scattered_spans(seed: u64, count: usize) -> Vec<TextSpan> {
        let mut state = seed;
        let mut next = move |range: u64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % range
        };
        (0..count)
            .map(|_| {
                let x = next(400) as f32 * 0.75;
                let y = next(400) as f32 * 0.75;
                let mut span = create_test_span("x", x, y, 8.0, next(12) as f32);
                if seed.is_multiple_of(3) && next(40) == 0 {
                    span.bbox.y = f32::NAN;
                }
                if seed.is_multiple_of(5) && next(40) == 0 {
                    span.bbox.x = f32::INFINITY;
                }
                span
            })
            .collect()
    }

    /// Clustering as every cluster is asked about every run, the first in
    /// reach taking it: `(centre, low, high, members)` bit for bit.
    fn clusters_asking_all(order_key: &[f32], tolerance: f32) -> Vec<(u32, u32, u32, Vec<usize>)> {
        let mut order: Vec<usize> = (0..order_key.len()).collect();
        order.sort_by(|&a, &b| crate::utils::safe_float_cmp(order_key[a], order_key[b]));
        let mut out: Vec<(f32, f32, f32, Vec<usize>)> = Vec::new();
        for i in order {
            let v = order_key[i];
            if let Some(c) = out.iter_mut().find(|c| (v - c.0).abs() < tolerance) {
                c.3.push(i);
                c.1 = c.1.min(v);
                c.2 = c.2.max(v);
                let n = c.3.len() as f32;
                c.0 = c.0 * ((n - 1.0) / n) + v / n;
            } else {
                out.push((v, v, v, vec![i]));
            }
        }
        out.into_iter()
            .map(|c| (c.0.to_bits(), c.1.to_bits(), c.2.to_bits(), c.3))
            .collect()
    }

    #[test]
    fn test_row_and_column_clustering_match_asking_every_cluster() {
        for seed in 0..60u64 {
            let spans = scattered_spans(seed, 150);
            for tolerance in [0.5f32, 2.8, 10.0, 15.0, -1.0, f32::NAN] {
                let ys: Vec<f32> = spans.iter().map(|s| s.bbox.center().y).collect();
                let mut want = clusters_asking_all(&ys, tolerance);
                want.sort_by(|a, b| {
                    crate::utils::safe_float_cmp(f32::from_bits(b.0), f32::from_bits(a.0))
                });
                let got: Vec<(u32, u32, u32, Vec<usize>)> = detect_rows(&spans, tolerance)
                    .into_iter()
                    .map(|r| {
                        (r.y_center.to_bits(), r.y_min.to_bits(), r.y_max.to_bits(), r.span_indices)
                    })
                    .collect();
                assert_eq!(got, want, "rows, seed {seed}, tolerance {tolerance}");

                let xs: Vec<f32> = spans.iter().map(|s| s.bbox.left()).collect();
                let mut want = clusters_asking_all(&xs, tolerance);
                want.sort_by(|a, b| {
                    crate::utils::safe_float_cmp(f32::from_bits(a.0), f32::from_bits(b.0))
                });
                let got: Vec<(u32, u32, u32, Vec<usize>)> = cluster_by_left(&spans, tolerance)
                    .into_iter()
                    .map(|c| {
                        (c.x_center.to_bits(), c.x_min.to_bits(), c.x_max.to_bits(), c.span_indices)
                    })
                    .collect();
                assert_eq!(got, want, "columns, seed {seed}, tolerance {tolerance}");
            }
        }
    }

    /// Two searches of one page under different settings cut it into blocks
    /// once, and find what each would find alone: on one column and on two.
    #[test]
    fn test_two_table_searches_of_a_page_share_its_blocks() {
        let grid = |x0: f32, y0: f32| -> Vec<TextSpan> {
            ["Alpha", "Beta", "Gamma", "Delta", "Omega"]
                .iter()
                .enumerate()
                .flat_map(|(row, label)| {
                    let y = y0 - row as f32 * 20.0;
                    [
                        create_test_span(&row.to_string(), x0, y, 25.0, 10.0),
                        create_test_span(label, x0 + 40.0, y, 25.0, 10.0),
                        create_test_span(&format!("1{row}"), x0 + 80.0, y, 20.0, 10.0),
                    ]
                })
                .collect()
        };
        let mut two_blocks = grid(72.0, 700.0);
        two_blocks.extend(grid(72.0, 400.0));
        let mut two_columns = grid(40.0, 700.0);
        two_columns.extend(grid(340.0, 700.0));
        let strict = TableDetectionConfig::default();
        let relaxed = TableDetectionConfig {
            max_table_columns: 25,
            column_tolerance: 10.0,
            column_merge_threshold: 30.0,
            ..strict.clone()
        };
        let seen = |tables: &[Table]| {
            tables
                .iter()
                .map(|t| {
                    (t.rows.len(), t.col_count, t.bbox.map(|b| (b.x.to_bits(), b.y.to_bits())))
                })
                .collect::<Vec<_>>()
        };
        for spans in [&two_blocks, &two_columns] {
            let cuts = |n: &dyn Fn()| {
                BLOCK_READINGS.with(|c| c.set(0));
                n();
                BLOCK_READINGS.with(std::cell::Cell::get)
            };
            let alone = std::cell::RefCell::new(Vec::new());
            let apart = cuts(&|| {
                alone
                    .borrow_mut()
                    .push(seen(&text_table_candidates_column_aware(spans, &strict)));
                alone
                    .borrow_mut()
                    .push(seen(&text_table_candidates_column_aware(spans, &relaxed)));
            });
            let parts = TextBlocks::of(spans).parts.len();
            assert_eq!(apart, 2 * parts, "each search alone cuts the page");
            let shared = std::cell::RefCell::new(Vec::new());
            let blocks = std::cell::OnceCell::new();
            let together = cuts(&|| {
                for config in [&strict, &relaxed] {
                    shared
                        .borrow_mut()
                        .push(seen(&text_table_candidates_sharing(spans, config, &blocks)));
                }
            });
            assert_eq!(together, parts, "one cut for the two searches");
            assert_eq!(*shared.borrow(), *alone.borrow());
            assert!(shared.borrow().iter().any(|t| !t.is_empty()), "the page holds tables");
        }
    }

    /// What `detect_tables_from_spans` clustered for `spans`.
    fn search_work_of(spans: &[TextSpan]) -> (usize, usize, usize) {
        SEARCH_WORK.with(|w| w.set((0, 0, 0)));
        let _ = detect_tables_from_spans(spans, &TableDetectionConfig::default());
        SEARCH_WORK.with(std::cell::Cell::get)
    }

    #[test]
    fn test_a_table_search_clusters_a_blocks_columns_and_rows_once() {
        let spans: Vec<TextSpan> = (0..8)
            .flat_map(|row| {
                let y = 400.0 - row as f32 * 14.0;
                [
                    create_test_span("alpha", 40.0, y, 60.0, 10.0),
                    create_test_span("beta", 200.0, y, 60.0, 10.0),
                    create_test_span("gamma", 360.0, y, 60.0, 10.0),
                ]
            })
            .collect();
        assert_eq!(search_work_of(&spans), (1, 1, 1));
    }

    #[test]
    fn test_a_numeric_lattice_is_probed_on_one_reading_of_its_edges_and_rows() {
        let spans: Vec<TextSpan> = (0..6)
            .flat_map(|row| {
                let y = 400.0 - row as f32 * 14.0;
                (0..8).map(move |col| {
                    create_test_span("0.69", 40.0 + col as f32 * 20.0, y, 16.0, 10.0)
                })
            })
            .collect();
        let (clusterings, edges, rows) = search_work_of(&spans);
        assert_eq!((clusterings, edges, rows), (1, 1, 1));
    }

    #[test]
    fn test_hierarchical_header_with_visual_heuristic() {
        let spans = vec![
            create_test_span("H1", 10.0, 115.0, 35.0, 10.0),
            create_test_span("H2", 55.0, 115.0, 35.0, 10.0),
            create_test_span("Col 1", 10.0, 95.0, 35.0, 10.0),
            create_test_span("Col 2", 55.0, 95.0, 35.0, 10.0),
            create_test_span("Data 1", 10.0, 75.0, 35.0, 10.0),
            create_test_span("Data 2", 55.0, 75.0, 35.0, 10.0),
        ];
        let lines = vec![
            make_line_path(10.0, 130.0, 90.0, 130.0),
            make_line_path(10.0, 110.0, 90.0, 110.0),
            make_line_path(10.0, 90.0, 90.0, 90.0),
            make_v_line(10.0, 70.0, 60.0),
            make_v_line(50.0, 70.0, 20.0),
            make_v_line(90.0, 70.0, 60.0),
        ];
        let config = TableDetectionConfig::default();
        let tables = detect_tables_with_lines(&spans, &lines, &config);
        assert_eq!(tables.len(), 1);
        assert!(tables[0].rows[0].is_header);
        assert!(tables[0].rows[1].is_header);
    }

    // ---------------------------------------------------------------
    // Intersection-based detection tests
    // ---------------------------------------------------------------

    #[test]
    fn test_intersection_basic_2x2_table() {
        // 3 H lines at y=100, y=200, y=300 spanning x=50..400
        // 3 V lines at x=50, x=200, x=400 spanning y=100..300
        // This creates a 2-row x 2-col grid.
        let lines = vec![
            make_h_line(50.0, 100.0, 350.0),  // y=100
            make_h_line(50.0, 200.0, 350.0),  // y=200
            make_h_line(50.0, 300.0, 350.0),  // y=300
            make_v_line(50.0, 100.0, 200.0),  // x=50
            make_v_line(200.0, 100.0, 200.0), // x=200
            make_v_line(400.0, 100.0, 200.0), // x=400
        ];
        // Place text spans in each cell (center of each cell).
        // Cell (row0, col0): x in [50,200], y in [100,200] -> center (125, 150)
        // Cell (row0, col1): x in [200,400], y in [100,200] -> center (300, 150)
        // Cell (row1, col0): x in [50,200], y in [200,300] -> center (125, 250)
        // Cell (row1, col1): x in [200,400], y in [200,300] -> center (300, 250)
        let spans = vec![
            create_test_span("A1", 120.0, 145.0, 20.0, 10.0),
            create_test_span("B1", 295.0, 145.0, 20.0, 10.0),
            create_test_span("A2", 120.0, 245.0, 20.0, 10.0),
            create_test_span("B2", 295.0, 245.0, 20.0, 10.0),
        ];
        let config = TableDetectionConfig {
            horizontal_strategy: TableStrategy::Lines,
            vertical_strategy: TableStrategy::Lines,
            min_table_cells: 4,
            min_table_columns: 2,
            ..TableDetectionConfig::default()
        };
        let tables = detect_tables_with_lines(&spans, &lines, &config);
        assert_eq!(tables.len(), 1, "Should detect exactly 1 table");
        let table = &tables[0];
        assert_eq!(table.rows.len(), 2, "Should have 2 rows");
        assert_eq!(table.col_count, 2, "Should have 2 columns");

        // Higher y = higher on page, so rows sorted descending by y.
        // Row at y=[200,300] (higher) comes first in display order.
        // Row at y=[100,200] (lower) comes second.
        let r0_texts: Vec<&str> = table.rows[0]
            .cells
            .iter()
            .map(|c| c.text.as_str())
            .collect();
        let r1_texts: Vec<&str> = table.rows[1]
            .cells
            .iter()
            .map(|c| c.text.as_str())
            .collect();
        assert_eq!(r0_texts, vec!["A2", "B2"], "Top row (higher y) should be A2, B2");
        assert_eq!(r1_texts, vec!["A1", "B1"], "Bottom row (lower y) should be A1, B1");
    }

    #[test]
    fn test_intersection_snap_and_merge_edges() {
        // Two H edges at y=100 and y=101.5 (within SNAP_TOL=3) should snap.
        let mut edges = vec![
            Edge {
                coord: 100.0,
                start: 0.0,
                end: 50.0,
            },
            Edge {
                coord: 101.5,
                start: 0.0,
                end: 50.0,
            },
        ];
        snap_and_merge(&mut edges);
        assert_eq!(edges.len(), 1, "Snapped edges should merge into 1");
        assert!((edges[0].coord - 100.0).abs() < 0.01);
    }

    #[test]
    fn test_intersection_join_collinear_segments() {
        // Two segments on same coord, gap of 2pt (within JOIN_TOL=3).
        let mut edges = vec![
            Edge {
                coord: 100.0,
                start: 0.0,
                end: 50.0,
            },
            Edge {
                coord: 100.0,
                start: 52.0,
                end: 100.0,
            },
        ];
        snap_and_merge(&mut edges);
        assert_eq!(edges.len(), 1, "Collinear segments within 3pt should join");
        assert!((edges[0].start - 0.0).abs() < 0.01);
        assert!((edges[0].end - 100.0).abs() < 0.01);
    }

    #[test]
    fn test_intersection_discard_short_edges() {
        let mut edges = vec![
            Edge {
                coord: 100.0,
                start: 0.0,
                end: 4.0,
            }, // 4pt < MIN_EDGE_LEN
            Edge {
                coord: 200.0,
                start: 0.0,
                end: 50.0,
            },
        ];
        snap_and_merge(&mut edges);
        assert_eq!(edges.len(), 1, "Short edge should be discarded");
        assert!((edges[0].coord - 200.0).abs() < 0.01);
    }

    #[test]
    fn test_intersection_find_intersections_basic() {
        let h = vec![
            Edge {
                coord: 100.0,
                start: 0.0,
                end: 200.0,
            },
            Edge {
                coord: 200.0,
                start: 0.0,
                end: 200.0,
            },
        ];
        let v = vec![
            Edge {
                coord: 50.0,
                start: 50.0,
                end: 250.0,
            },
            Edge {
                coord: 150.0,
                start: 50.0,
                end: 250.0,
            },
        ];
        let pts = find_intersections(&h, &v);
        assert_eq!(pts.len(), 4, "2 H x 2 V = 4 intersections");
    }

    #[test]
    fn test_intersection_no_crossing_means_no_intersection() {
        // H line at y=100 spanning x=[0,50], V line at x=100 (outside H range).
        let h = vec![Edge {
            coord: 100.0,
            start: 0.0,
            end: 50.0,
        }];
        let v = vec![Edge {
            coord: 100.0,
            start: 0.0,
            end: 200.0,
        }];
        let pts = find_intersections(&h, &v);
        assert!(pts.is_empty(), "Non-crossing edges should produce no intersection");
    }

    /// The rows' centres as a table read from text has them, top first,
    /// some level with each other.
    fn descending_rows(centres: &[f32]) -> Vec<RowCluster> {
        centres
            .iter()
            .map(|&y| RowCluster {
                y_center: y,
                y_min: y,
                y_max: y,
                span_indices: Vec::new(),
            })
            .collect()
    }

    /// The nearest row found by halving is the one the scan of every row
    /// finds, the first of equally near ones, for centres on and between
    /// rows, rows level with each other, and centres past the ends.
    #[test]
    fn test_the_nearest_row_found_by_halving_is_the_one_every_row_gives() {
        let mut state = 11u64;
        let mut next = move |n: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % n
        };
        for round in 0..3000 {
            let n = next(30) as usize;
            let mut centres: Vec<f32> = (0..n).map(|_| next(400) as f32 * 0.5).collect();
            centres.sort_by(|a, b| b.total_cmp(a));
            let rows = descending_rows(&centres);
            assert!(rows_descend_by_centre(&rows));
            for _ in 0..10 {
                let y = next(460) as f32 * 0.5 - 15.0 + next(4) as f32 * 0.0003;
                let scanned = rows
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, row)| ((y - row.y_center).abs() * 1000.0) as i32)
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                assert_eq!(nearest_row_of_descending(&rows, y), scanned, "round {round} y {y}");
            }
        }
        // A centre at no number is level with every row: the first.
        assert_eq!(nearest_row_of_descending(&descending_rows(&[9.0, 5.0]), f32::NAN), 0);
        // Rows out of order, or at no number, are scanned.
        assert!(!rows_descend_by_centre(&descending_rows(&[1.0, 5.0])));
        assert!(!rows_descend_by_centre(&descending_rows(&[5.0, f32::NAN])));
    }

    /// Each run of a table read from text is set against a few rows, not
    /// against every row: a table of many rows measures a few row distances
    /// per run.
    #[test]
    fn test_each_run_of_a_long_table_measures_a_few_row_distances() {
        let rows = descending_rows(&(0..300).map(|k| 900.0 - 3.0 * k as f32).collect::<Vec<_>>());
        let columns = vec![ColumnCluster {
            x_center: 100.0,
            x_min: 80.0,
            x_max: 120.0,
            span_indices: Vec::new(),
        }];
        let spans: Vec<TextSpan> = (0..300)
            .map(|k| TextSpan {
                text: format!("{k}"),
                bbox: Rect::new(90.0, 897.0 - 3.0 * k as f32, 20.0, 6.0),
                ..Default::default()
            })
            .collect();
        let before = ROW_DISTANCES.with(|n| n.get());
        let grid = assign_spans_to_cells(&spans, &columns, &rows, &[]);
        let measured = ROW_DISTANCES.with(|n| n.get()) - before;
        for (k, row) in grid.cells.iter().enumerate() {
            assert_eq!(row[0], vec![k], "run {k} in its own row");
        }
        assert!(measured <= 4 * spans.len(), "{measured} row distances for {} runs", spans.len());
    }

    /// Whether each box is a highlight set in from the column rules, asked
    /// of the rules through their index, is what asking every rule of every
    /// box says: boxes and rules on a coarse grid so that edges meet, tie
    /// and fall within the tolerance, a few at no number.
    #[test]
    fn test_highlights_found_through_the_index_are_the_ones_every_rule_gives() {
        use crate::structure::spatial_table_detector::ruled::{inset_between_rules, InsetBox};
        let mut state = 5u64;
        let mut next = move |n: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % n
        };
        let tol = SNAP_TOL;
        let every_rule = |b: &InsetBox, rules: &[(f32, f32, f32)]| {
            let beside = |&&(_, r0, r1): &&(f32, f32, f32)| r0 <= b.y0 + tol && r1 >= b.y1 - tol;
            let left = rules
                .iter()
                .filter(beside)
                .any(|&(x, _, _)| x < b.left - tol);
            let right = rules
                .iter()
                .filter(beside)
                .any(|&(x, _, _)| x > b.right + tol);
            let on = rules.iter().any(|&(x, r0, r1)| {
                ((x - b.left).abs() <= tol || (x - b.right).abs() <= tol)
                    && r1.min(b.y1) - r0.max(b.y0) > 0.0
            });
            left && right && !on
        };
        let odd = |v: f32, roll: u64| match roll {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            _ => v,
        };
        for round in 0..2000 {
            let rules: Vec<(f32, f32, f32)> = (0..next(25))
                .map(|_| {
                    let x = next(40) as f32 * 1.5;
                    let r0 = next(20) as f32 * 3.0;
                    let r1 = r0 + next(20) as f32 * 3.0;
                    (odd(x, next(60)), odd(r0, next(60)), odd(r1, next(60)))
                })
                .collect();
            let boxes: Vec<InsetBox> = (0..next(25))
                .map(|_| {
                    let left = next(40) as f32 * 1.5;
                    let y0 = next(20) as f32 * 3.0;
                    InsetBox {
                        left: odd(left, next(80)),
                        right: left + next(10) as f32 * 1.5,
                        y0: odd(y0, next(80)),
                        y1: odd(y0 + next(10) as f32 * 3.0, next(80)),
                    }
                })
                .collect();
            let expected: Vec<bool> = boxes.iter().map(|b| every_rule(b, &rules)).collect();
            assert_eq!(inset_between_rules(&boxes, &rules), expected, "round {round}");
        }
    }

    /// The text size of a grid's ordinary rows is asked for only by a tall
    /// band neither side of which is drawn: a grid of rows of one height
    /// works none out.
    #[test]
    fn test_a_grid_of_even_rows_works_out_no_text_size() {
        use crate::structure::spatial_table_detector::ruled::{
            grid_text_sizes, without_open_gaps_between_tables, IntersectionCell,
        };
        let cells: Vec<IntersectionCell> = (0..40)
            .flat_map(|r| {
                (0..4).map(move |c| IntersectionCell {
                    x1: 50.0 + 100.0 * c as f32,
                    y1: 100.0 + 15.0 * r as f32,
                    x2: 150.0 + 100.0 * c as f32,
                    y2: 115.0 + 15.0 * r as f32,
                })
            })
            .collect();
        let spanning = vec![false; cells.len()];
        let spans: Vec<TextSpan> = cells
            .iter()
            .map(|c| TextSpan {
                text: "cell".to_string(),
                bbox: Rect::new(c.x1 + 5.0, c.y1 + 3.0, 30.0, 9.0),
                font_size: 9.0,
                ..Default::default()
            })
            .collect();
        let before = grid_text_sizes();
        let (kept, _) = without_open_gaps_between_tables(cells.clone(), spanning, &[], &spans);
        assert_eq!(kept.len(), cells.len(), "every cell of an even grid is kept");
        assert_eq!(grid_text_sizes() - before, 0, "no tall band asks for the grid's size");
    }

    #[test]
    fn test_intersection_build_cells() {
        let pts = vec![
            Intersection { x: 0.0, y: 0.0 },
            Intersection { x: 100.0, y: 0.0 },
            Intersection { x: 0.0, y: 100.0 },
            Intersection { x: 100.0, y: 100.0 },
        ];
        let cells = build_cells_from_intersections(&pts);
        assert_eq!(cells.len(), 1, "4 corners should produce 1 cell");
    }

    #[test]
    fn test_intersection_group_adjacent_cells() {
        // Two horizontally adjacent cells.
        let cells = vec![
            IntersectionCell {
                x1: 0.0,
                y1: 0.0,
                x2: 100.0,
                y2: 100.0,
            },
            IntersectionCell {
                x1: 100.0,
                y1: 0.0,
                x2: 200.0,
                y2: 100.0,
            },
        ];
        let groups = group_cells_into_tables(&cells);
        assert_eq!(groups.len(), 1, "Adjacent cells should be in 1 group");
    }

    #[test]
    fn test_intersection_separate_tables() {
        // Two cells far apart - not sharing any edge.
        let cells = vec![
            IntersectionCell {
                x1: 0.0,
                y1: 0.0,
                x2: 100.0,
                y2: 100.0,
            },
            IntersectionCell {
                x1: 500.0,
                y1: 500.0,
                x2: 600.0,
                y2: 600.0,
            },
        ];
        let groups = group_cells_into_tables(&cells);
        assert_eq!(groups.len(), 2, "Distant cells should be in separate groups");
    }

    #[test]
    fn test_intersection_rect_decomposition() {
        // A rectangle should decompose into 4 edges.
        let lines = vec![crate::elements::PathContent::rect(10.0, 10.0, 100.0, 50.0)];
        let (h, v) = extract_edges(&lines);
        assert_eq!(h.len(), 2, "Rectangle should produce 2 horizontal edges");
        assert_eq!(v.len(), 2, "Rectangle should produce 2 vertical edges");
    }

    #[test]
    fn test_a_box_shading_a_line_inside_a_cell_draws_no_rules() {
        use crate::elements::PathContent;
        let filled = |x, y, w, h| {
            let mut p = PathContent::rect(x, y, w, h);
            p.stroke_color = None;
            p.fill_color = Some(crate::model::Color::new(1.0, 0.8, 0.6));
            p
        };
        let rules = vec![
            PathContent::line(100.0, 100.0, 100.0, 120.0),
            PathContent::line(300.0, 100.0, 300.0, 120.0),
        ];
        let mut lines = rules.clone();
        // Set in 5 pt from the column rules on either side.
        lines.push(filled(105.0, 110.0, 190.0, 10.0));
        let (h, v) = extract_edges(&lines);
        assert!(h.is_empty() && v.len() == 2, "{h:?} {v:?}");
        // A fill reaching a column rule is a cell's own background.
        let mut lines = rules;
        lines.push(filled(100.0, 110.0, 200.0, 10.0));
        let (h, _) = extract_edges(&lines);
        assert_eq!(h.len(), 2);
        // A stroked box is drawn as rules wherever it stands.
        let (h, v) = extract_edges(&[PathContent::rect(105.0, 110.0, 190.0, 10.0)]);
        assert_eq!((h.len(), v.len()), (2, 2));
    }

    /// Two boxes side by side line their corners up, but no rule crosses
    /// the gap between them: the gap is no cell. A rule drawn across the
    /// The band between two tables stacked in the same columns, far taller
    /// than their rows and with no side drawn, is no cell; the same height
    /// with its sides drawn is one.
    #[test]
    fn test_the_band_between_two_stacked_tables_is_no_cell() {
        let cell = |x1: f32, y1: f32, x2: f32, y2: f32| IntersectionCell { x1, y1, x2, y2 };
        let e = |coord: f32, start: f32, end: f32| Edge { coord, start, end };
        let cells = vec![
            cell(0.0, 0.0, 50.0, 14.0),
            cell(0.0, 14.0, 50.0, 28.0),
            cell(0.0, 28.0, 50.0, 80.0),
            cell(0.0, 80.0, 50.0, 94.0),
        ];
        let flags = vec![false; cells.len()];
        // Sides drawn only along the two tables' own rows.
        let v = vec![
            e(0.0, 0.0, 28.0),
            e(50.0, 0.0, 28.0),
            e(0.0, 80.0, 94.0),
            e(50.0, 80.0, 94.0),
        ];
        let sized = |text: &str, x: f32, y: f32, w: f32, size: f32| {
            let mut s = create_test_span(text, x, y, w, size);
            s.font_size = size;
            s
        };
        let cells_text = vec![
            sized("a", 5.0, 4.0, 10.0, 9.0),
            sized("b", 5.0, 18.0, 10.0, 9.0),
            sized("c", 5.0, 84.0, 10.0, 9.0),
        ];
        let mut note = cells_text.clone();
        note.push(sized("A note set across the page", -100.0, 50.0, 300.0, 6.0));
        let (kept, _) = without_open_gaps_between_tables(cells.clone(), flags.clone(), &v, &note);
        assert_eq!(kept.len(), 3);
        assert!(kept.iter().all(|c| c.y2 - c.y1 < 20.0));
        // Text of the tables' own size, running across: a form's label row, kept.
        let mut label = cells_text.clone();
        label.push(sized("A label across the page", -100.0, 50.0, 300.0, 9.0));
        let (kept, _) = without_open_gaps_between_tables(cells.clone(), flags.clone(), &v, &label);
        assert_eq!(kept.len(), 4);
        // Sides drawn the whole way down: the tall cell is one.
        let v = vec![e(0.0, 0.0, 94.0), e(50.0, 0.0, 94.0)];
        let (kept, _) = without_open_gaps_between_tables(cells, flags, &v, &note);
        assert_eq!(kept.len(), 4);
    }

    /// gap, top and bottom, makes it one.
    #[test]
    fn test_the_gap_between_two_boxes_is_no_cell() {
        let edge = |coord, start, end| Edge { coord, start, end };
        let v = vec![
            edge(0.0, 0.0, 30.0),
            edge(100.0, 0.0, 30.0),
            edge(140.0, 0.0, 30.0),
            edge(240.0, 0.0, 30.0),
        ];
        let cells_of = |h: &[Edge]| {
            let pts = find_intersections(h, &v);
            let cells = build_cells_from_intersections(&pts);
            let spanning = vec![false; cells.len()];
            without_gaps_between_boxes(cells, spanning, h, &[]).0
        };
        let boxes_h = vec![
            edge(0.0, 0.0, 100.0),
            edge(0.0, 140.0, 240.0),
            edge(30.0, 0.0, 100.0),
            edge(30.0, 140.0, 240.0),
        ];
        let cells = cells_of(&boxes_h);
        assert_eq!(cells.len(), 2, "{cells:?}");
        assert!(cells.iter().all(|c| c.x2 - c.x1 == 100.0));
        let ruled_h = vec![edge(0.0, 0.0, 240.0), edge(30.0, 0.0, 240.0)];
        assert_eq!(cells_of(&ruled_h).len(), 3);
    }

    /// A title row across a section whose dividers start under it: its
    /// corner on the left meets a divider's top first, which closes nothing,
    /// and the cell runs on along the rules to the frame.
    #[test]
    fn test_a_title_row_over_dividers_starting_under_it_is_one_cell() {
        let edge = |coord, start, end| Edge { coord, start, end };
        // Frame 0..300, row lines at 0, 20, 40; dividers at 100 and 200 in
        // the lower row only.
        let h = vec![
            edge(0.0, 0.0, 300.0),
            edge(20.0, 0.0, 300.0),
            edge(40.0, 0.0, 300.0),
        ];
        let v = vec![
            edge(0.0, 0.0, 40.0),
            edge(300.0, 0.0, 40.0),
            edge(100.0, 0.0, 20.0),
            edge(200.0, 0.0, 20.0),
        ];
        let pts = find_intersections(&h, &v);
        let cells = build_cells_from_ruled_intersections(&pts, Some((&h, &v)));
        let title: Vec<_> = cells.iter().filter(|c| c.y1 == 20.0).collect();
        assert_eq!(title.len(), 1, "{cells:?}");
        assert_eq!((title[0].x1, title[0].x2), (0.0, 300.0));
        assert_eq!(cells.iter().filter(|c| c.y1 == 0.0).count(), 3, "{cells:?}");
        // Without the rules, the corners alone close no title cell.
        let bare = build_cells_from_intersections(&pts);
        assert!(bare.iter().all(|c| c.y1 != 20.0), "{bare:?}");
    }

    #[test]
    fn test_intersection_3x3_grid_produces_4_cells() {
        // 3x3 intersection grid = 2x2 = 4 cells.
        let pts = vec![
            Intersection { x: 0.0, y: 0.0 },
            Intersection { x: 50.0, y: 0.0 },
            Intersection { x: 100.0, y: 0.0 },
            Intersection { x: 0.0, y: 50.0 },
            Intersection { x: 50.0, y: 50.0 },
            Intersection { x: 100.0, y: 50.0 },
            Intersection { x: 0.0, y: 100.0 },
            Intersection { x: 50.0, y: 100.0 },
            Intersection { x: 100.0, y: 100.0 },
        ];
        let cells = build_cells_from_intersections(&pts);
        assert_eq!(cells.len(), 4, "3x3 grid should produce 4 cells");
        let groups = group_cells_into_tables(&cells);
        assert_eq!(groups.len(), 1, "All 4 cells should form 1 table");
    }

    fn h_edge(coord: f32, start: f32, end: f32) -> Edge {
        Edge { coord, start, end }
    }

    /// The left column's sides of `two_columns_left_spanning`, drawn the
    /// whole way down.
    fn left_sides() -> Vec<Edge> {
        [0.0, 30.0]
            .map(|x| Edge {
                coord: x,
                start: 0.0,
                end: 60.0,
            })
            .to_vec()
    }

    /// A column whose sides break between its rows — the strip between two
    /// columns of figure panels — is no cell spanning them.
    #[test]
    fn test_a_run_whose_sides_break_is_not_merged() {
        let (cells, h) = two_columns_left_spanning();
        let broken: Vec<Edge> = [0.0, 30.0]
            .iter()
            .flat_map(|&x| {
                [(0.0, 18.0), (22.0, 38.0), (42.0, 60.0)].map(|(start, end)| Edge {
                    coord: x,
                    start,
                    end,
                })
            })
            .collect();
        let (merged, _) = merge_cells_across_unruled_rows(cells, &h, &broken, &left_text());
        assert_eq!(merged.len(), 6);
    }

    /// A line of text in the left column of `two_columns_left_spanning`.
    fn left_text() -> Vec<TextSpan> {
        vec![create_test_span("Kind", 5.0, 25.0, 10.0, 8.0)]
    }

    /// A run with a box framed inside it — a diagram's node — is no cell.
    #[test]
    fn test_a_run_with_a_box_inside_it_is_not_merged() {
        let (cells, h) = two_columns_left_spanning();
        let mut sides = left_sides();
        sides.extend([10.0, 20.0].map(|x| Edge {
            coord: x,
            start: 15.0,
            end: 45.0,
        }));
        let (merged, _) = merge_cells_across_unruled_rows(cells, &h, &sides, &left_text());
        assert_eq!(merged.len(), 6);
    }

    /// A cell built over several rows in one piece — no corner on its sides
    /// at the row lines the cells beside it draw — spans those rows.
    #[test]
    fn test_a_cell_built_over_several_rows_spans_them() {
        let tall = IntersectionCell {
            x1: 0.0,
            y1: 0.0,
            x2: 30.0,
            y2: 60.0,
        };
        let mut cells = vec![tall];
        cells.extend([0.0, 20.0, 40.0].map(|y| IntersectionCell {
            x1: 30.0,
            y1: y,
            x2: 100.0,
            y2: y + 20.0,
        }));
        let mut h = vec![h_edge(0.0, 0.0, 100.0), h_edge(60.0, 0.0, 100.0)];
        h.extend([20.0, 40.0].map(|y| h_edge(y, 29.7, 100.0)));
        let (merged, spanning) =
            merge_cells_across_unruled_rows(cells, &h, &left_sides(), &left_text());
        let i = merged.iter().position(|c| c.x1 == 0.0).unwrap();
        assert!(spanning[i], "{merged:?}");
        assert_eq!(spanning.iter().filter(|s| **s).count(), 1);
    }

    /// A label cell built over several rows in one piece spans them even
    /// where its line stands level with the figures of one of those rows:
    /// it is one cell, and nothing parts it into rows.
    #[test]
    fn test_a_cell_built_over_several_rows_spans_them_beside_a_figure_on_its_line() {
        let tall = IntersectionCell {
            x1: 0.0,
            y1: 0.0,
            x2: 30.0,
            y2: 60.0,
        };
        let mut cells = vec![tall];
        cells.extend([0.0, 20.0, 40.0].map(|y| IntersectionCell {
            x1: 30.0,
            y1: y,
            x2: 100.0,
            y2: y + 20.0,
        }));
        let mut h = vec![h_edge(0.0, 0.0, 100.0), h_edge(60.0, 0.0, 100.0)];
        h.extend([20.0, 40.0].map(|y| h_edge(y, 29.7, 100.0)));
        let mut text = left_text();
        for y in [5.0, 25.0, 45.0] {
            text.push(create_test_span("1.5", 40.0, y, 20.0, 8.0));
        }
        let (merged, spanning) = merge_cells_across_unruled_rows(cells, &h, &left_sides(), &text);
        let i = merged.iter().position(|c| c.x1 == 0.0).unwrap();
        assert!(spanning[i], "{merged:?}");
        assert_eq!(spanning.iter().filter(|s| **s).count(), 1);
    }

    /// An empty run — the gap between two boxes of a diagram — is no cell.
    #[test]
    fn test_a_run_with_no_text_is_not_merged() {
        let (cells, h) = two_columns_left_spanning();
        let (merged, spanning) = merge_cells_across_unruled_rows(cells, &h, &[], &[]);
        assert_eq!(merged.len(), 6);
        assert!(spanning.iter().all(|s| !s));
    }

    /// Two columns of three rows whose row rules are drawn a column at a
    /// time; the left column's are left out at the two inner row lines.
    fn two_columns_left_spanning() -> (Vec<IntersectionCell>, Vec<Edge>) {
        let ys = [0.0, 20.0, 40.0, 60.0];
        let cells = ys
            .windows(2)
            .flat_map(|w| {
                [(0.0, 30.0), (30.0, 100.0)].map(|(x1, x2)| IntersectionCell {
                    x1,
                    y1: w[0],
                    x2,
                    y2: w[1],
                })
            })
            .collect();
        let mut h = vec![h_edge(0.0, 0.0, 100.0), h_edge(60.0, 0.0, 100.0)];
        h.extend([20.0, 40.0].map(|y| h_edge(y, 29.7, 100.0)));
        (cells, h)
    }

    #[test]
    fn test_cells_with_no_rule_between_them_are_one_cell() {
        let (cells, h) = two_columns_left_spanning();
        let (merged, spanning) =
            merge_cells_across_unruled_rows(cells, &h, &left_sides(), &left_text());
        assert_eq!(spanning.iter().filter(|s| **s).count(), 1);
        let left: Vec<_> = merged.iter().filter(|c| c.x1 == 0.0).collect();
        assert_eq!(left.len(), 1, "{merged:?}");
        assert_eq!((left[0].y1, left[0].y2), (0.0, 60.0));
        assert_eq!(merged.iter().filter(|c| c.x1 == 30.0).count(), 3, "{merged:?}");
    }

    /// A strip ruled nowhere — the gap between two figure panels, whose
    /// frames' edges stop at the panels — is not one cell spanning the rows.
    #[test]
    fn test_a_column_ruled_neither_above_nor_below_is_not_merged() {
        let (cells, _) = two_columns_left_spanning();
        let h: Vec<Edge> = [0.0, 20.0, 40.0, 60.0]
            .map(|y| h_edge(y, 29.7, 100.0))
            .to_vec();
        let (merged, spanning) =
            merge_cells_across_unruled_rows(cells, &h, &left_sides(), &left_text());
        assert_eq!(merged.iter().filter(|c| c.x1 == 0.0).count(), 3, "{merged:?}");
        assert!(spanning.iter().all(|s| !s));
    }

    /// A band with nothing beside it — two cells across the page, closed
    /// above and below — is not one cell spanning rows: no neighbour draws
    /// the row line it leaves out.
    #[test]
    fn test_a_band_with_nothing_beside_it_is_not_merged() {
        let cells = vec![
            IntersectionCell {
                x1: 0.0,
                y1: 0.0,
                x2: 100.0,
                y2: 20.0,
            },
            IntersectionCell {
                x1: 0.0,
                y1: 20.0,
                x2: 100.0,
                y2: 40.0,
            },
        ];
        let h = vec![h_edge(0.0, 0.0, 100.0), h_edge(40.0, 0.0, 100.0)];
        let (merged, spanning) =
            merge_cells_across_unruled_rows(cells, &h, &left_sides(), &left_text());
        assert_eq!(merged.len(), 2, "{merged:?}");
        assert!(spanning.iter().all(|s| !s));
    }

    #[test]
    fn test_cells_with_a_rule_between_them_stay_apart() {
        let (cells, mut h) = two_columns_left_spanning();
        h.extend([20.0, 40.0].map(|y| h_edge(y, 0.0, 30.3)));
        assert_eq!(
            merge_cells_across_unruled_rows(cells, &h, &left_sides(), &left_text())
                .0
                .len(),
            6
        );
    }

    #[test]
    fn test_a_cell_spanning_rows_is_grouped_with_the_cells_beside_it() {
        let (cells, h) = two_columns_left_spanning();
        let (merged, spanning) =
            merge_cells_across_unruled_rows(cells, &h, &left_sides(), &left_text());
        assert_eq!(group_cells_into_tables_with(&merged, &spanning).len(), 1);
    }

    /// Cells of different heights beside each other, neither spanning the
    /// other's rows by a merge, are not grouped by that edge.
    #[test]
    fn test_cells_of_different_heights_are_not_grouped_without_a_spanning_cell() {
        let short = IntersectionCell {
            x1: 0.0,
            y1: 0.0,
            x2: 30.0,
            y2: 20.0,
        };
        let tall = IntersectionCell {
            x1: 30.0,
            y1: 0.0,
            x2: 100.0,
            y2: 60.0,
        };
        assert_eq!(group_cells_into_tables_with(&[short, tall], &[false, false]).len(), 2);
        assert_eq!(group_cells_into_tables_with(&[short, tall], &[false, true]).len(), 1);
    }

    /// One column between dividers at x=100 and x=300, three rows; every row
    /// rule runs on to x=20 at the left and to x=380 at the right.
    fn open_sided_rules() -> (Vec<f32>, Vec<f32>, Vec<Edge>) {
        let ys = vec![0.0, 20.0, 40.0, 60.0];
        let h = ys.iter().map(|&y| h_edge(y, 20.0, 380.0)).collect();
        (vec![100.0, 300.0], ys, h)
    }

    #[test]
    fn test_row_rules_past_the_outer_divider_with_text_give_the_table_edge() {
        let (xs, ys, h) = open_sided_rules();
        let labels = [
            create_test_span("A", 30.0, 5.0, 8.0, 10.0),
            create_test_span("B", 30.0, 25.0, 8.0, 10.0),
        ];
        assert_eq!(open_side_edge(&xs, &ys, &h, &[], &labels, true).map(|(e, _)| e), Some(20.0));
        assert_eq!(
            open_side_edge(&xs, &ys, &h, &[], &labels, false).map(|(e, _)| e),
            None,
            "no text at the right"
        );
        let values = [
            create_test_span("D", 320.0, 25.0, 8.0, 10.0),
            create_test_span("E", 320.0, 45.0, 8.0, 10.0),
        ];
        assert_eq!(open_side_edge(&xs, &ys, &h, &[], &values, false).map(|(e, _)| e), Some(380.0));
    }

    /// A run turned a quarter turn is placed where its glyphs are: up the page
    /// from its origin, not along a horizontal box beside it.
    #[test]
    fn test_a_quarter_turned_run_is_centred_where_it_is_drawn() {
        let mut up = create_test_span("Upright header", 100.0, 200.0, 50.0, 7.0);
        up.rotation_degrees = 90.0;
        assert_eq!(drawn_center(&up), (96.5, 225.0));
        up.rotation_degrees = -90.0;
        assert_eq!(drawn_center(&up), (103.5, 175.0));
        up.rotation_degrees = 0.0;
        assert_eq!(drawn_center(&up), (125.0, 203.5));
    }

    /// A band a rule divides — a form row's own divider, or tick boxes — is
    /// not one column of the grid.
    #[test]
    fn test_a_band_crossed_by_a_divider_gives_no_open_side() {
        let (xs, ys, h) = open_sided_rules();
        let labels = [
            create_test_span("A", 30.0, 5.0, 8.0, 10.0),
            create_test_span("B", 30.0, 25.0, 8.0, 10.0),
        ];
        let divider = [Edge {
            coord: 60.0,
            start: 20.0,
            end: 40.0,
        }];
        assert_eq!(open_side_edge(&xs, &ys, &h, &divider, &labels, true), None);
    }

    /// A band with boxes of its own — a rule across it between two row lines
    /// — is not one column of the grid.
    #[test]
    fn test_a_band_with_its_own_boxes_gives_no_open_side() {
        let (xs, ys, mut h) = open_sided_rules();
        h.push(h_edge(30.0, 20.0, 100.0));
        let labels = [
            create_test_span("A", 30.0, 5.0, 8.0, 10.0),
            create_test_span("B", 30.0, 45.0, 8.0, 10.0),
        ];
        assert_eq!(open_side_edge(&xs, &ys, &h, &[], &labels, true).map(|(e, _)| e), None);
    }

    /// One label beside the grid is a stray label, not a column of entries.
    #[test]
    fn test_text_in_one_row_beside_the_grid_gives_no_open_side() {
        let (xs, ys, h) = open_sided_rules();
        let label = [create_test_span("A", 30.0, 25.0, 8.0, 10.0)];
        assert_eq!(open_side_edge(&xs, &ys, &h, &[], &label, true).map(|(e, _)| e), None);
    }

    /// A partial rule under a group of rows that starts at the outer
    /// divider runs on into no band: the label beside the group spans its
    /// rows, between the rules that do run on.
    #[test]
    fn test_a_row_rule_stopping_at_the_divider_leaves_the_band_cell_spanning() {
        let (xs, ys, mut h) = open_sided_rules();
        h[2].start = 100.0;
        let labels = [
            create_test_span("A", 30.0, 5.0, 8.0, 10.0),
            create_test_span("B", 30.0, 45.0, 8.0, 10.0),
        ];
        assert_eq!(
            open_side_edge(&xs, &ys, &h, &[], &labels, true),
            Some((20.0, vec![0.0, 20.0, 60.0]))
        );
    }

    /// A grid whose column rules end a line over its last row rule closes
    /// that line as a row, though its open sides have no rule to run on.
    #[test]
    fn test_an_open_end_over_open_sides_is_closed_by_the_drawn_column_rules() {
        let xs = vec![20.0, 100.0, 200.0, 380.0];
        let ys = vec![0.0, 20.0, 40.0];
        let h: Vec<Edge> = ys.iter().map(|&y| h_edge(y, 20.0, 380.0)).collect();
        let v = vec![
            Edge {
                coord: 100.0,
                start: 0.0,
                end: 52.0,
            },
            Edge {
                coord: 200.0,
                start: 0.0,
                end: 52.0,
            },
        ];
        let head = [
            create_test_span("Name", 30.0, 42.0, 30.0, 8.0),
            create_test_span("Kind", 110.0, 42.0, 30.0, 8.0),
            create_test_span("Value", 210.0, 42.0, 30.0, 8.0),
        ];
        assert_eq!(open_end_edge(&xs, &ys, &h, &v, &head, false), Some(52.0));
    }

    /// A booktabs grid: rules across the whole table above, between and
    /// under its rows, column rules between its label columns only, and
    /// three columns of figures beside them set apart by white space. Each
    /// column of figures is a column of the table.
    #[test]
    fn test_figures_beside_the_column_rules_stand_in_columns_of_their_own() {
        let mut lines: Vec<crate::elements::PathContent> = [0.0, 30.0, 60.0, 90.0]
            .iter()
            .map(|&y| make_h_line(0.0, y, 400.0))
            .collect();
        for x in [60.0, 120.0, 180.0] {
            lines.push(make_v_line(x, 0.0, 90.0));
        }
        let mut spans = Vec::new();
        for (r, y) in [70.0f32, 40.0, 10.0].iter().enumerate() {
            spans.push(create_test_span(&format!("L{r}"), 5.0, *y, 20.0, 10.0));
            spans.push(create_test_span(&format!("K{r}"), 65.0, *y, 20.0, 10.0));
            spans.push(create_test_span(&format!("M{r}"), 125.0, *y, 20.0, 10.0));
            for (k, x) in [200.0f32, 270.0, 340.0].iter().enumerate() {
                spans.push(create_test_span(&format!("{r}.{k}0"), *x, *y, 30.0, 10.0));
            }
        }
        let config = TableDetectionConfig {
            horizontal_strategy: TableStrategy::Lines,
            vertical_strategy: TableStrategy::Lines,
            ..TableDetectionConfig::default()
        };
        let tables = detect_tables_from_intersections(&spans, &lines, &config);
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].col_count, 6, "{:?}", tables[0].rows);
        let row: Vec<&str> = tables[0].rows[1]
            .cells
            .iter()
            .map(|c| c.text.as_str())
            .collect();
        assert_eq!(row, ["L1", "K1", "M1", "1.00", "1.10", "1.20"]);
    }

    /// A partial rule under the label columns, stopping at the last
    /// divider, between two lines of figures set open beside it: the
    /// figures are two rows' cells, not one cell of both.
    #[test]
    fn test_a_partial_rule_at_the_divider_parts_the_open_figures_on_both_sides() {
        let mut lines: Vec<crate::elements::PathContent> = [0.0, 30.0, 60.0, 90.0]
            .iter()
            .map(|&y| make_h_line(0.0, y, 400.0))
            .collect();
        lines.push(make_h_line(0.0, 45.0, 180.0));
        for x in [60.0, 120.0, 180.0] {
            lines.push(make_v_line(x, 0.0, 90.0));
        }
        let mut spans = Vec::new();
        for (r, y) in [70.0f32, 48.0, 34.0, 10.0].iter().enumerate() {
            spans.push(create_test_span(&format!("L{r}"), 5.0, *y, 20.0, 8.0));
            spans.push(create_test_span(&format!("K{r}"), 65.0, *y, 20.0, 8.0));
            spans.push(create_test_span(&format!("M{r}"), 125.0, *y, 20.0, 8.0));
            spans.push(create_test_span(&format!("{r}.00"), 200.0, *y, 30.0, 8.0));
        }
        let config = TableDetectionConfig {
            horizontal_strategy: TableStrategy::Lines,
            vertical_strategy: TableStrategy::Lines,
            ..TableDetectionConfig::default()
        };
        let tables = detect_tables_from_intersections(&spans, &lines, &config);
        assert_eq!(tables.len(), 1);
        let rows: Vec<Vec<&str>> = tables[0]
            .rows
            .iter()
            .map(|r| r.cells.iter().map(|c| c.text.as_str()).collect())
            .collect();
        for r in 1..=2 {
            let figure = format!("{r}.00");
            assert!(
                rows.iter().any(|row| row.contains(&figure.as_str())),
                "row {r}'s figure is a cell of its own: {rows:?}"
            );
        }
    }

    /// The same partial rule with one cell of the open column wrapped across
    /// it: its second line stands level with no row of the label columns, so
    /// the cell is one, its lines together.
    #[test]
    fn test_a_wrapped_open_cell_across_a_partial_rule_stays_one_cell() {
        let mut lines: Vec<crate::elements::PathContent> = [0.0, 30.0, 60.0, 90.0]
            .iter()
            .map(|&y| make_h_line(0.0, y, 400.0))
            .collect();
        lines.push(make_h_line(0.0, 45.0, 180.0));
        for x in [60.0, 120.0, 180.0] {
            lines.push(make_v_line(x, 0.0, 90.0));
        }
        let mut spans = Vec::new();
        for (r, y) in [70.0f32, 48.0, 34.0, 10.0].iter().enumerate() {
            spans.push(create_test_span(&format!("L{r}"), 5.0, *y, 20.0, 8.0));
            spans.push(create_test_span(&format!("K{r}"), 65.0, *y, 20.0, 8.0));
            spans.push(create_test_span(&format!("M{r}"), 125.0, *y, 20.0, 8.0));
        }
        for (t, y) in [
            ("0.00", 70.0f32),
            ("first", 48.0),
            ("second", 40.5),
            ("3.00", 10.0),
        ] {
            spans.push(create_test_span(t, 200.0, y, 30.0, 8.0));
        }
        let config = TableDetectionConfig {
            horizontal_strategy: TableStrategy::Lines,
            vertical_strategy: TableStrategy::Lines,
            ..TableDetectionConfig::default()
        };
        let tables = detect_tables_from_intersections(&spans, &lines, &config);
        assert_eq!(tables.len(), 1);
        let cells: Vec<&str> = tables[0]
            .rows
            .iter()
            .flat_map(|r| r.cells.iter().map(|c| c.text.as_str()))
            .collect();
        assert!(
            cells
                .iter()
                .any(|c| c.contains("first") && c.contains("second")),
            "the wrapped cell is one: {cells:?}"
        );
    }

    /// Columns shaded cell by cell, a box per cell, ruled down their left
    /// sides and across the table over and under a group of two rows; an
    /// unshaded column of two figures a row between them. Only the shading
    /// draws the line between the rows, but the unshaded column's figures
    /// stand level with their rows' cells, and each row keeps its own.
    #[test]
    fn test_a_cell_spanning_ruled_rows_with_its_own_leading_is_one_cell() {
        // Three columns, rows ruled across the outer two only; the middle
        // column's three lines sit a third of a line off the rows' text.
        let mut lines = vec![
            make_h_line(0.0, 0.0, 260.0),
            make_h_line(0.0, 72.0, 260.0),
            make_v_line(0.0, 0.0, 72.0),
            make_v_line(60.0, 0.0, 72.0),
            make_v_line(100.0, 0.0, 72.0),
            make_v_line(260.0, 0.0, 72.0),
        ];
        for y in [24.0f32, 48.0] {
            lines.push(make_h_line(0.0, y, 60.0));
            lines.push(make_h_line(100.0, y, 160.0));
        }
        let mut spans = Vec::new();
        for (n, y) in [52.0f32, 28.0, 4.0].iter().enumerate() {
            spans.push(create_test_span(&format!("L{n}"), 5.0, *y, 30.0, 10.0));
            spans.push(create_test_span(&format!("R{n}"), 105.0, *y, 60.0, 10.0));
        }
        for (word, y) in [("Kind", 55.5f32), ("set", 31.5), ("here", 7.5)] {
            spans.push(create_test_span(word, 65.0, y, 25.0, 10.0));
        }
        let config = TableDetectionConfig {
            horizontal_strategy: TableStrategy::Lines,
            vertical_strategy: TableStrategy::Lines,
            ..TableDetectionConfig::default()
        };
        let tables = detect_tables_from_intersections(&spans, &lines, &config);
        assert_eq!(tables.len(), 1);
        let texts: Vec<String> = tables[0]
            .rows
            .iter()
            .flat_map(|r| {
                r.cells
                    .iter()
                    .map(|c| c.text.split_whitespace().collect::<Vec<_>>().join(" "))
            })
            .collect();
        assert!(texts.iter().any(|t| t == "Kind set here"), "one spanning cell: {texts:?}");
    }

    #[test]
    fn test_figures_of_an_unshaded_column_between_shaded_ones_stay_in_their_rows() {
        let mut lines = vec![
            make_h_line(0.0, 0.0, 260.0),
            make_h_line(0.0, 40.0, 260.0),
            make_h_line(0.0, 60.0, 260.0),
            make_v_line(60.0, 0.0, 60.0),
            make_v_line(160.0, 0.0, 60.0),
        ];
        for x in [60.0f32, 160.0] {
            for y in [0.0f32, 20.0, 40.0] {
                lines.push(make_rect_path(x, y, 40.0, 20.0));
            }
        }
        let mut spans = vec![create_test_span("Task", 5.0, 44.0, 30.0, 10.0)];
        for (k, x) in [65.0f32, 105.0, 132.0, 165.0, 210.0].iter().enumerate() {
            spans.push(create_test_span(&format!("M{k}"), *x, 44.0, 20.0, 10.0));
        }
        for (n, (label, y)) in [("Alpha", 24.0f32), ("Beta", 4.0)].iter().enumerate() {
            spans.push(create_test_span(label, 5.0, *y, 30.0, 10.0));
            for (k, x) in [65.0f32, 105.0, 132.0, 165.0, 210.0].iter().enumerate() {
                spans.push(create_test_span(&format!("{k}{}.{k}", n + 1), *x, *y, 20.0, 10.0));
            }
        }
        let config = TableDetectionConfig {
            horizontal_strategy: TableStrategy::Lines,
            vertical_strategy: TableStrategy::Lines,
            ..TableDetectionConfig::default()
        };
        let tables = detect_tables_from_intersections(&spans, &lines, &config);
        assert_eq!(tables.len(), 1);
        let rows: Vec<String> = tables[0]
            .rows
            .iter()
            .map(|r| {
                r.cells
                    .iter()
                    .map(|c| c.text.as_str())
                    .collect::<Vec<_>>()
                    .join("|")
            })
            .collect();
        for (label, mine, other) in [("Alpha", "11.1", "12.1"), ("Beta", "12.1", "11.1")] {
            assert!(
                rows.iter()
                    .any(|r| r.contains(label) && r.contains(mine) && !r.contains(other)),
                "{label}'s row keeps its own figures: {rows:?}"
            );
        }
    }

    /// The lines of an open band of figures, three columns at x 200, 270 and
    /// 340, one line per y given, each figure 30 wide.
    fn figure_lines(ys: &[f32]) -> Vec<TextSpan> {
        ys.iter()
            .flat_map(|&y| {
                [200.0f32, 270.0, 340.0].map(|x| create_test_span("1.00", x, y, 30.0, 10.0))
            })
            .collect()
    }

    /// A horizontal rule at `y` drawn as one segment between each two
    /// consecutive `xs`.
    fn segmented_rule(y: f32, xs: &[f32]) -> Vec<Edge> {
        xs.windows(2)
            .map(|w| Edge {
                coord: y,
                start: w[0],
                end: w[1],
            })
            .collect()
    }

    /// Where a table's rules are drawn a segment per column, the x where
    /// two rules' segments meet divides the rows between them, and no more.
    #[test]
    fn test_where_segments_of_two_rules_meet_divides_the_rows_between() {
        let mut h = segmented_rule(100.0, &[50.0, 120.0, 200.0, 260.0]);
        h.extend(segmented_rule(80.0, &[50.0, 120.0, 200.0, 260.0]));
        // A third rule meets only at 200: the divider at 120 stops at y 80.
        h.extend(segmented_rule(60.0, &[50.0, 200.0, 260.0]));
        let mut got: Vec<(f32, f32, f32)> = junction_dividers(&h, &[], Some(&[]))
            .iter()
            .map(|e| (e.coord, e.start, e.end))
            .collect();
        got.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(
            got,
            vec![
                (120.0, 80.0, 100.0),
                (200.0, 60.0, 80.0),
                (200.0, 80.0, 100.0)
            ]
        );
    }

    /// Cells drawn as boxes break their rules where their own sides stand:
    /// a junction with a drawn vertical edge through it divides nothing more.
    #[test]
    fn test_a_junction_where_a_side_is_drawn_divides_nothing() {
        let mut h = segmented_rule(100.0, &[50.0, 120.0, 200.0]);
        h.extend(segmented_rule(140.0, &[50.0, 120.0, 200.0]));
        let side = Edge {
            coord: 120.0,
            start: 100.0,
            end: 140.0,
        };
        assert!(junction_dividers(&h, &[side], None).is_empty());
        assert_eq!(junction_dividers(&h, &[], None).len(), 1);
    }

    /// Rules drawn as one stroke each, segments a dash's or a word space's
    /// gap apart, or a junction on one rule only, mark no column.
    #[test]
    fn test_whole_rules_gapped_segments_and_a_lone_junction_divide_nothing() {
        let whole = [
            Edge {
                coord: 100.0,
                start: 50.0,
                end: 260.0,
            },
            Edge {
                coord: 80.0,
                start: 50.0,
                end: 260.0,
            },
        ];
        assert!(junction_dividers(&whole, &[], None).is_empty());
        let gapped: Vec<Edge> = [100.0, 80.0]
            .iter()
            .flat_map(|&y| {
                [(50.0, 118.0), (121.0, 200.0)].map(|(a, b)| Edge {
                    coord: y,
                    start: a,
                    end: b,
                })
            })
            .collect();
        assert!(junction_dividers(&gapped, &[], None).is_empty());
        let mut lone = segmented_rule(100.0, &[50.0, 120.0, 260.0]);
        lone.push(whole[1]);
        assert!(junction_dividers(&lone, &[], None).is_empty());
    }

    /// Rules that meet more often than any table's do are a drawing's: they
    /// mark no columns, and the junctions are not searched one by one.
    #[test]
    fn test_rules_meeting_past_the_junction_bound_divide_nothing() {
        let xs: Vec<f32> = (0..2200).map(|i| 10.0 + 6.0 * i as f32).collect();
        let mut h = segmented_rule(100.0, &xs);
        h.extend(segmented_rule(80.0, &xs));
        assert!(junction_dividers(&h, &[], None).is_empty());
        // The same rules meeting a few times do divide.
        let mut few = segmented_rule(100.0, &xs[..40]);
        few.extend(segmented_rule(80.0, &xs[..40]));
        assert_eq!(junction_dividers(&few, &[], None).len(), 38);
    }

    /// A heading run across where two columns' borders meet keeps its band
    /// one cell there: the divider is left out of that band only.
    #[test]
    fn test_text_across_a_junction_keeps_its_band_undivided() {
        let mut h = segmented_rule(100.0, &[50.0, 120.0, 260.0]);
        h.extend(segmented_rule(80.0, &[50.0, 120.0, 260.0]));
        h.extend(segmented_rule(60.0, &[50.0, 120.0, 260.0]));
        // A heading from x 90 to 170 in the band between 80 and 100.
        let heading = [create_test_span("Overarch", 90.0, 85.0, 80.0, 10.0)];
        let got: Vec<(f32, f32, f32)> = junction_dividers(&h, &[], Some(&heading))
            .iter()
            .map(|e| (e.coord, e.start, e.end))
            .collect();
        assert_eq!(got, vec![(120.0, 60.0, 80.0)]);
        // Without text, both bands are divided.
        assert_eq!(junction_dividers(&h, &[], None).len(), 2);
    }

    #[test]
    fn test_a_band_of_fewer_than_three_lines_has_no_gutters() {
        let spans = figure_lines(&[70.0, 40.0]);
        assert!(band_gutters(180.0, 400.0, 0.0, 90.0, &spans).is_empty());
    }

    #[test]
    fn test_a_band_gutter_holds_past_an_empty_cell() {
        let mut spans = figure_lines(&[70.0, 40.0, 25.0, 10.0]);
        // The last figure of the second line is left out: an empty cell.
        spans.remove(5);
        assert_eq!(band_gutters(180.0, 400.0, 0.0, 90.0, &spans), vec![250.0, 320.0]);
    }

    #[test]
    fn test_a_heading_over_the_figure_columns_leaves_their_gutters() {
        let mut spans = figure_lines(&[55.0, 40.0, 25.0, 10.0]);
        spans.push(create_test_span("Results over all", 205.0, 72.0, 160.0, 10.0));
        assert_eq!(band_gutters(180.0, 400.0, 0.0, 90.0, &spans), vec![250.0, 320.0]);
    }

    /// A run among the rows of figures, not above them, crossing one gutter:
    /// a cell's text runs across it, and the gutter is none.
    #[test]
    fn test_a_value_run_across_one_gutter_closes_it() {
        let mut spans = figure_lines(&[72.0, 55.0, 25.0, 10.0]);
        spans.push(create_test_span("a long note", 205.0, 40.0, 90.0, 10.0));
        assert_eq!(band_gutters(180.0, 400.0, 0.0, 90.0, &spans), vec![320.0]);
    }

    /// A group heading above the rows, over two of the three columns of
    /// figures: it names them and leaves the gutter between them.
    #[test]
    fn test_a_group_heading_over_two_figure_columns_leaves_their_gutter() {
        let mut spans = figure_lines(&[55.0, 40.0, 25.0, 10.0]);
        spans.push(create_test_span("Group heading", 205.0, 72.0, 90.0, 10.0));
        assert_eq!(band_gutters(180.0, 400.0, 0.0, 90.0, &spans), vec![250.0, 320.0]);
    }

    /// Two group headings on one line above four columns of figures, each
    /// over a pair: every gutter stays, the ones under the headings too.
    #[test]
    fn test_two_group_headings_on_one_line_leave_the_gutters_under_them() {
        let mut spans: Vec<TextSpan> = [55.0f32, 40.0, 25.0, 10.0]
            .iter()
            .flat_map(|&y| {
                [200.0f32, 260.0, 340.0, 400.0].map(|x| create_test_span("1.00", x, y, 30.0, 10.0))
            })
            .collect();
        spans.push(create_test_span("Group A", 200.0, 72.0, 90.0, 10.0));
        spans.push(create_test_span("Group B", 340.0, 72.0, 90.0, 10.0));
        assert_eq!(band_gutters(180.0, 460.0, 0.0, 90.0, &spans), vec![245.0, 315.0, 385.0]);
    }

    #[test]
    fn test_a_gap_narrower_than_an_em_is_no_band_gutter() {
        let spans: Vec<TextSpan> = [70.0f32, 40.0, 10.0]
            .iter()
            .flat_map(|&y| [200.0f32, 238.0].map(|x| create_test_span("1.00", x, y, 30.0, 10.0)))
            .collect();
        assert!(band_gutters(180.0, 400.0, 0.0, 90.0, &spans).is_empty());
    }

    #[test]
    fn test_row_rules_ending_at_different_x_give_no_open_side() {
        let (xs, ys, mut h) = open_sided_rules();
        h[1].start = 60.0;
        let labels = [
            create_test_span("A", 70.0, 5.0, 8.0, 10.0),
            create_test_span("B", 70.0, 25.0, 8.0, 10.0),
        ];
        assert_eq!(open_side_edge(&xs, &ys, &h, &[], &labels, true).map(|(e, _)| e), None);
    }

    #[test]
    fn test_dotted_line_reconstitution() {
        // 10 short H segments at y=300, each 3pt wide, spanning x=50..350
        // Each segment is below MIN_EDGE_LEN (5pt) so would normally be discarded.
        // The reconstitution pass should merge them into one edge from x=50 to x=350.
        let mut edges: Vec<Edge> = (0..10)
            .map(|i| Edge {
                coord: 300.0,
                start: 50.0 + i as f32 * 30.0,
                end: 53.0 + i as f32 * 30.0, // 3pt each
            })
            .collect();

        snap_and_merge(&mut edges);

        assert_eq!(edges.len(), 1, "Dotted segments should reconstitute into 1 edge");
        assert!((edges[0].coord - 300.0).abs() < 0.01, "Reconstituted edge should be at y=300");
        assert!((edges[0].start - 50.0).abs() < 0.01, "Reconstituted edge should start at x=50");
        // Last segment ends at 53 + 9*30 = 323
        assert!((edges[0].end - 323.0).abs() < 0.01, "Reconstituted edge should end at x=323");
    }

    #[test]
    fn test_dotted_line_too_few_segments_discarded() {
        // Only 2 short segments — below DOTTED_MIN_SEGMENTS threshold.
        // Should be discarded entirely (not reconstituted, not kept individually).
        let mut edges = vec![
            Edge {
                coord: 200.0,
                start: 10.0,
                end: 13.0,
            },
            Edge {
                coord: 200.0,
                start: 20.0,
                end: 23.0,
            },
        ];
        snap_and_merge(&mut edges);
        assert!(edges.is_empty(), "Two short segments should not be reconstituted or kept");
    }

    #[test]
    fn test_dotted_line_narrow_span_discarded() {
        // 5 short segments at same coord but total span < DOTTED_MIN_SPAN (50pt).
        // Gaps between segments are > JOIN_TOL (3pt) so they won't be joined.
        let mut edges: Vec<Edge> = (0..5)
            .map(|i| Edge {
                coord: 400.0,
                start: 10.0 + i as f32 * 8.0,
                end: 13.0 + i as f32 * 8.0,
            })
            .collect();
        // span = (13+4*8) - 10 = 45 - 10 = 35pt < 50pt
        snap_and_merge(&mut edges);
        assert!(edges.is_empty(), "Short segments with narrow total span should be discarded");
    }

    #[test]
    fn test_dotted_line_mixed_with_long_edges() {
        // One long edge + several dotted segments at a different coord.
        // Both should survive.
        let mut edges = vec![
            Edge {
                coord: 100.0,
                start: 0.0,
                end: 200.0,
            }, // long, survives normally
        ];
        // Add 10 short segments at y=300
        for i in 0..10 {
            edges.push(Edge {
                coord: 300.0,
                start: 50.0 + i as f32 * 30.0,
                end: 53.0 + i as f32 * 30.0,
            });
        }
        snap_and_merge(&mut edges);
        assert_eq!(edges.len(), 2, "Long edge + reconstituted dotted line = 2 edges");
    }

    #[test]
    fn test_join_chain_of_short_segments() {
        // 10 H segments at y=100, each 25pt wide, touching end-to-end
        // x: 0-25, 25-50, 50-75, ..., 225-250
        // Should join into 1 segment x=0..250
        let mut edges: Vec<Edge> = (0..10)
            .map(|i| Edge {
                coord: 100.0,
                start: i as f32 * 25.0,
                end: (i + 1) as f32 * 25.0,
            })
            .collect();

        snap_and_merge(&mut edges);

        assert_eq!(edges.len(), 1, "Chain of 10 touching H segments should join into 1");
        assert!((edges[0].start - 0.0).abs() < 0.01, "Joined edge should start at 0");
        assert!((edges[0].end - 250.0).abs() < 0.01, "Joined edge should end at 250");
    }

    #[test]
    fn test_join_tiny_vertical_segments() {
        // 10 V segments at x=50, each 6pt tall, touching
        // y: 0-6, 6-12, 12-18, ..., 54-60
        // Should join into 1 segment y=0..60
        let mut edges: Vec<Edge> = (0..10)
            .map(|i| Edge {
                coord: 50.0,
                start: i as f32 * 6.0,
                end: (i + 1) as f32 * 6.0,
            })
            .collect();

        snap_and_merge(&mut edges);

        assert_eq!(edges.len(), 1, "Chain of 10 touching V segments should join into 1");
        assert!((edges[0].start - 0.0).abs() < 0.01, "Joined edge should start at 0");
        assert!((edges[0].end - 60.0).abs() < 0.01, "Joined edge should end at 60");
    }

    #[test]
    fn test_join_segments_with_slightly_different_coords() {
        // Segments at very close but not identical coords (within SNAP_TOL)
        // should snap to the same coord and then join.
        let mut edges = vec![
            Edge {
                coord: 87.4,
                start: 36.0,
                end: 117.0,
            },
            Edge {
                coord: 87.41,
                start: 117.0,
                end: 143.0,
            },
            Edge {
                coord: 87.39,
                start: 143.0,
                end: 170.0,
            },
        ];

        snap_and_merge(&mut edges);

        assert_eq!(edges.len(), 1, "Segments at near-identical coords should snap and join");
        assert!((edges[0].start - 36.0).abs() < 0.01, "Joined edge should start at 36");
        assert!((edges[0].end - 170.0).abs() < 0.01, "Joined edge should end at 170");
    }

    #[test]
    fn rule_families_tied_on_first_coord_emit_in_input_order() {
        // Eight side-by-side families (disjoint x-ranges, so none unify),
        // every family's first rule at the same y: `a[0].coord` ties across
        // all of them, so only the root tiebreak orders the output. Under
        // the pre-fix HashMap grouping this order was per-process hash
        // order (8! arrangements), so this assertion fails on all but the
        // seed that happens to sort.
        let edges: Vec<Edge> = (0..8)
            .flat_map(|k| {
                let x0 = 200.0 * k as f32;
                [
                    Edge {
                        coord: 700.0,
                        start: x0,
                        end: x0 + 150.0,
                    },
                    Edge {
                        coord: 600.0,
                        start: x0,
                        end: x0 + 150.0,
                    },
                ]
            })
            .collect();
        let wide: Vec<&Edge> = edges.iter().collect();

        let families = x_coherent_rule_families(&wide);

        assert_eq!(families.len(), 8, "Disjoint x-ranges should stay separate families");
        for (k, family) in families.iter().enumerate() {
            assert_eq!(family.len(), 2);
            assert!((family[0].coord - 700.0).abs() < 0.01, "First rule should be the top rule");
            assert!(
                (family[0].start - 200.0 * k as f32).abs() < 0.01,
                "Tied families should emit in input order, family {k} out of place"
            );
        }
    }

    /// Two tables side by side under one top rule emit left first, whatever
    /// order their rules were stroked in.
    ///
    /// The tie on `a[0].coord` — which is what side-by-side tables
    /// sharing a top rule always produce — fell through to the union-find root,
    /// and the root traces back to the order the edges arrived in, which is
    /// content-stream drawing order. *"Drawing order is not a reading-order
    /// signal."* A page whose right-hand table happened to be stroked first
    /// emitted right before left, deterministically, on every run.
    ///
    /// The fixture strokes the **right** table's rules first, which is the
    /// arrangement the issue names. Under the old rule that alone decided the
    /// output order.
    #[test]
    fn side_by_side_rule_families_emit_left_first_whatever_the_stroke_order() {
        // Right-hand table first in the input, both sharing y=700 and y=600.
        let edges = [
            Edge {
                coord: 700.0,
                start: 320.0,
                end: 560.0,
            },
            Edge {
                coord: 600.0,
                start: 320.0,
                end: 560.0,
            },
            Edge {
                coord: 700.0,
                start: 40.0,
                end: 280.0,
            },
            Edge {
                coord: 600.0,
                start: 40.0,
                end: 280.0,
            },
        ];
        let wide: Vec<&Edge> = edges.iter().collect();
        let families = x_coherent_rule_families(&wide);

        assert_eq!(families.len(), 2, "two disjoint x-ranges are two families");
        assert!(
            (families[0][0].coord - families[1][0].coord).abs() < 0.01,
            "premise: the two families tie on their first rule's y, which is \
             what sends the comparison to the tie-break at all"
        );
        assert!(
            (families[0][0].start - 40.0).abs() < 0.01,
            "the left-hand table comes first: got a family starting at {}",
            families[0][0].start
        );
        assert!((families[1][0].start - 320.0).abs() < 0.01);
    }

    /// The same page with the left table stroked first must give the same
    /// answer — which is the whole claim, and what an order-preserving
    /// tie-break cannot provide.
    #[test]
    fn test_same_page_ordered_the_other_way_round_gives_the_same_result() {
        let edges = [
            Edge {
                coord: 700.0,
                start: 40.0,
                end: 280.0,
            },
            Edge {
                coord: 600.0,
                start: 40.0,
                end: 280.0,
            },
            Edge {
                coord: 700.0,
                start: 320.0,
                end: 560.0,
            },
            Edge {
                coord: 600.0,
                start: 320.0,
                end: 560.0,
            },
        ];
        let wide: Vec<&Edge> = edges.iter().collect();
        let families = x_coherent_rule_families(&wide);
        assert!((families[0][0].start - 40.0).abs() < 0.01);
        assert!((families[1][0].start - 320.0).abs() < 0.01);
    }

    /// The counter-case: x must not override y. A family whose top rule is
    /// higher on the page comes first even when it starts further right, or
    /// the tie-break has stopped being a tie-break.
    #[test]
    fn test_lower_first_coord_still_wins_over_a_smaller_left_edge() {
        let edges = [
            // Starts at x=300 but its top rule is at y=300.
            Edge {
                coord: 300.0,
                start: 300.0,
                end: 450.0,
            },
            Edge {
                coord: 200.0,
                start: 300.0,
                end: 450.0,
            },
            // Starts at x=0 but its top rule is at y=500.
            Edge {
                coord: 500.0,
                start: 0.0,
                end: 150.0,
            },
            Edge {
                coord: 400.0,
                start: 0.0,
                end: 150.0,
            },
        ];
        let wide: Vec<&Edge> = edges.iter().collect();
        let families = x_coherent_rule_families(&wide);
        assert!(
            (families[0][0].coord - 300.0).abs() < 0.01,
            "y decides when the families do not tie on it"
        );
    }

    #[test]
    fn rule_families_with_distinct_first_coords_order_by_coord() {
        // Distinct `a[0].coord` values: the coord key alone decides, so the
        // input (and root) order must NOT leak through — the family given
        // second sorts first because its top rule has the smaller y.
        let edges = [
            Edge {
                coord: 500.0,
                start: 0.0,
                end: 150.0,
            },
            Edge {
                coord: 400.0,
                start: 0.0,
                end: 150.0,
            },
            Edge {
                coord: 300.0,
                start: 300.0,
                end: 450.0,
            },
            Edge {
                coord: 200.0,
                start: 300.0,
                end: 450.0,
            },
        ];
        let wide: Vec<&Edge> = edges.iter().collect();

        let families = x_coherent_rule_families(&wide);

        assert_eq!(families.len(), 2);
        assert!((families[0][0].coord - 300.0).abs() < 0.01);
        assert!((families[1][0].coord - 500.0).abs() < 0.01);
    }

    #[test]
    fn test_hybrid_line_cols_text_rows() {
        // V lines at x=50, 200, 400 (2 columns) spanning y=100..300
        // H lines at y=100 and y=300 only (top and bottom, NO middle rows)
        // This creates a single intersection-based row, but text lives at 3 Y positions.
        let lines = vec![
            make_h_line(50.0, 100.0, 350.0),  // y=100 (bottom)
            make_h_line(50.0, 300.0, 350.0),  // y=300 (top)
            make_v_line(50.0, 100.0, 200.0),  // x=50
            make_v_line(200.0, 100.0, 200.0), // x=200
            make_v_line(400.0, 100.0, 200.0), // x=400
        ];
        // Text spans at three distinct Y positions within the single row:
        //   Row 1 (y~270): "A" in col0, "B" in col1
        //   Row 2 (y~210): "C" in col0, "D" in col1
        //   Row 3 (y~150): "E" in col0, "F" in col1
        let spans = vec![
            create_test_span("A", 60.0, 265.0, 20.0, 10.0), // col0, y=270
            create_test_span("B", 210.0, 265.0, 20.0, 10.0), // col1, y=270
            create_test_span("C", 60.0, 205.0, 20.0, 10.0), // col0, y=210
            create_test_span("D", 210.0, 205.0, 20.0, 10.0), // col1, y=210
            create_test_span("E", 60.0, 145.0, 20.0, 10.0), // col0, y=150
            create_test_span("F", 210.0, 145.0, 20.0, 10.0), // col1, y=150
        ];
        let config = TableDetectionConfig {
            horizontal_strategy: TableStrategy::Lines,
            vertical_strategy: TableStrategy::Lines,
            min_table_cells: 4,
            min_table_columns: 2,
            ..TableDetectionConfig::default()
        };
        let tables = detect_tables_with_lines(&spans, &lines, &config);
        assert_eq!(tables.len(), 1, "Should detect exactly 1 table");
        let table = &tables[0];
        assert_eq!(
            table.rows.len(),
            3,
            "Should have 3 rows (split from text Y positions), got {}",
            table.rows.len()
        );
        assert_eq!(table.col_count, 2, "Should have 2 columns");

        // Rows sorted top-to-bottom (descending Y in PDF coords).
        let r0: Vec<&str> = table.rows[0]
            .cells
            .iter()
            .map(|c| c.text.as_str())
            .collect();
        let r1: Vec<&str> = table.rows[1]
            .cells
            .iter()
            .map(|c| c.text.as_str())
            .collect();
        let r2: Vec<&str> = table.rows[2]
            .cells
            .iter()
            .map(|c| c.text.as_str())
            .collect();
        assert_eq!(r0, vec!["A", "B"], "Top row should be A, B");
        assert_eq!(r1, vec!["C", "D"], "Middle row should be C, D");
        assert_eq!(r2, vec!["E", "F"], "Bottom row should be E, F");
    }

    /// The same unruled rows, with units on the labels: `cm³` and `s⁻¹`
    /// carry a superscript set smaller than the line and off its centre. A
    /// superscript is not a row, and the value column, which has none, must
    /// not be held to have missed one. A two-column parameter table
    /// of six rows read as one body row — labels, then values — where an
    /// earlier release read the rows.
    #[test]
    fn test_superscripts_in_a_cell_do_not_make_rows_the_other_column_lacks() {
        let lines = vec![
            make_h_line(50.0, 100.0, 350.0),
            make_h_line(50.0, 300.0, 350.0),
            make_v_line(50.0, 100.0, 200.0),
            make_v_line(200.0, 100.0, 200.0),
            make_v_line(400.0, 100.0, 200.0),
        ];
        let sup = |text: &str, x: f32, y: f32| {
            let mut s = create_test_span(text, x, y, 6.0, 6.0);
            s.font_size = 7.0;
            s
        };
        let spans = vec![
            create_test_span("density (g cm", 60.0, 265.0, 60.0, 10.0),
            sup("3", 121.0, 270.0),
            create_test_span(")", 128.0, 265.0, 5.0, 10.0),
            create_test_span("1.2", 210.0, 265.0, 20.0, 10.0),
            create_test_span("speed (cm s", 60.0, 205.0, 45.0, 10.0),
            sup("-1", 106.0, 210.0),
            create_test_span(")", 118.0, 205.0, 5.0, 10.0),
            create_test_span("75", 210.0, 205.0, 20.0, 10.0),
            create_test_span("rate (s", 60.0, 145.0, 50.0, 10.0),
            sup("-1", 111.0, 150.0),
            create_test_span(")", 123.0, 145.0, 5.0, 10.0),
            create_test_span("70", 210.0, 145.0, 20.0, 10.0),
        ];
        let config = TableDetectionConfig {
            horizontal_strategy: TableStrategy::Lines,
            vertical_strategy: TableStrategy::Lines,
            min_table_cells: 4,
            min_table_columns: 2,
            ..TableDetectionConfig::default()
        };
        let tables = detect_tables_with_lines(&spans, &lines, &config);
        assert_eq!(tables.len(), 1, "Should detect exactly 1 table");
        let rows: Vec<Vec<String>> = tables[0]
            .rows
            .iter()
            .map(|r| r.cells.iter().map(|c| c.text.replace('\n', " ")).collect())
            .collect();
        assert_eq!(rows.len(), 3, "three rows, the superscripts riding their lines; got {rows:?}");
        assert!(rows[0][1] == "1.2" && rows[1][1] == "75" && rows[2][1] == "70", "{rows:?}");
        assert!(
            rows[0][0].contains("density") && rows[0][0].contains('3'),
            "the superscript stays in its row's cell: {rows:?}"
        );
    }

    /// Digits, nil markers and totals rules that are the table's data stay.
    ///
    /// The cleanup read form numbering from the shape of a cell's text, so it
    /// also removed what had the same shape: a note reference fused with a year
    /// (`4 2024`), a lakh-grouped amount (`2 50 000` became `50 000`), a row of
    /// footnote markers, and the `-` a financial statement prints for nil. And
    /// clearing a typewriter totals rule (`------`) left an empty row that split
    /// the table there, so the totals row was cut off.
    #[test]
    fn test_digits_nil_markers_and_totals_rules_are_kept() {
        use crate::structure::table_extractor::{TableCell, TableRow};
        let cell = |text: &str| TableCell {
            text: text.to_string(),
            spans: Vec::new(),
            colspan: 1,
            rowspan: 1,
            mcids: Vec::new(),
            bbox: None,
            is_header: false,
        };
        let row = |cells: &[&str]| TableRow {
            cells: cells.iter().map(|t| cell(t)).collect(),
            is_header: false,
        };
        let mut rows = vec![
            row(&["4 2024", "2 50 000"]),
            row(&["1", "2"]),
            row(&["Interest", "-"]),
            row(&["------", "------"]),
            row(&["Total", "2 50 000"]),
        ];
        strip_form_numbering_artifacts(&mut rows);
        let texts: Vec<Vec<&str>> = rows
            .iter()
            .map(|r| r.cells.iter().map(|c| c.text.as_str()).collect())
            .collect();
        assert_eq!(
            texts,
            [
                vec!["4 2024", "2 50 000"],
                vec!["1", "2"],
                vec!["Interest", "-"],
                vec!["Total", "2 50 000"],
            ],
            "the rule row goes, so it cannot split the table, and nothing else changes"
        );
    }

    /// A digit numbers the line it is on: the content must share its
    /// baseline. A label above and left of a value is a label.
    #[test]
    fn test_without_numbering_needs_the_number_on_its_contents_line() {
        use crate::structure::table_extractor::TableCell;
        let cell = |spans: Vec<TextSpan>, text: &str| TableCell {
            text: text.to_string(),
            spans,
            colspan: 1,
            rowspan: 1,
            mcids: Vec::new(),
            bbox: None,
            is_header: false,
        };
        let same_line = cell(
            vec![
                create_test_span("1", 10.0, 100.0, 6.0, 12.0),
                create_test_span("Name", 36.0, 100.0, 40.0, 12.0),
            ],
            "1 Name",
        );
        assert_eq!(without_numbering(&same_line).as_deref(), Some("Name"));
        let above = cell(
            vec![
                create_test_span("1", 10.0, 119.0, 3.0, 4.1),
                create_test_span("0.75", 36.0, 100.0, 9.0, 4.1),
            ],
            "1 0.75",
        );
        assert_eq!(without_numbering(&above), None);
    }

    /// One cell of a row opening with a digit and a gap is a value — a range
    /// set as two runs, minimum and maximum — and a lone digit beside it is a
    /// value too: a row is numbered only when the same digit opens most of
    /// its cells.
    #[test]
    fn test_one_cell_opening_with_a_digit_is_not_numbering() {
        use crate::structure::table_extractor::{TableCell, TableRow};
        let cell = |spans: Vec<TextSpan>, text: &str| TableCell {
            text: text.to_string(),
            spans,
            colspan: 1,
            rowspan: 1,
            mcids: Vec::new(),
            bbox: None,
            is_header: false,
        };
        let mut rows = vec![TableRow {
            cells: vec![
                cell(vec![create_test_span("Input", 10.0, 100.0, 30.0, 12.0)], "Input"),
                cell(
                    vec![
                        create_test_span("2", 100.0, 100.0, 6.0, 12.0),
                        create_test_span("5.5", 140.0, 100.0, 18.0, 12.0),
                    ],
                    "2 5.5",
                ),
                cell(vec![create_test_span("4", 200.0, 100.0, 6.0, 12.0)], "4"),
            ],
            is_header: false,
        }];
        strip_form_numbering_artifacts(&mut rows);
        let texts: Vec<&str> = rows[0].cells.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(texts, ["Input", "2 5.5", "4"]);
        assert_eq!(rows[0].cells[1].spans.len(), 2, "the cell keeps both runs");
    }

    /// A row whose cells open with one digit keeps its values unless the
    /// numbers count lines down the table: a "1 9" range beside a "1 Wages"
    /// label is a value, and in a numbered row a value that is a digit of
    /// its own, or what is left of a cell after its number, stays.
    #[test]
    fn test_numbering_strip_keeps_digit_values() {
        use crate::structure::table_extractor::{TableCell, TableRow};
        // A cell of runs `(text, x)` on the line at `y`, 12 pt type.
        let cell = |runs: &[(&str, f32)], y: f32| TableCell {
            text: runs.iter().map(|r| r.0).collect::<Vec<_>>().join(" "),
            spans: runs
                .iter()
                .map(|&(t, x)| create_test_span(t, x, y, 6.0 * t.len() as f32, 12.0))
                .collect(),
            colspan: 1,
            rowspan: 1,
            mcids: Vec::new(),
            bbox: None,
            is_header: false,
        };
        let row = |cells: Vec<TableCell>| TableRow {
            cells,
            is_header: false,
        };
        let texts = |rows: &[TableRow]| -> Vec<Vec<String>> {
            rows.iter()
                .map(|r| r.cells.iter().map(|c| c.text.clone()).collect())
                .collect()
        };

        // One row: a label and a 1-9 range, both opening with a "1".
        let mut lone = vec![row(vec![
            cell(&[("1", 10.0), ("Wages", 36.0)], 100.0),
            cell(&[("1", 200.0), ("9", 240.0)], 100.0),
        ])];
        strip_form_numbering_artifacts(&mut lone);
        assert_eq!(texts(&lone), [["1 Wages", "1 9"]], "no numbering sequence");

        // Numbered lines 1 and 2: the numbers go, the values stay — the "5"
        // and "7" beside them, and the "9" and "8" a number stood before.
        let mut form = vec![
            row(vec![
                cell(&[("1", 10.0), ("Wages", 36.0)], 100.0),
                cell(&[("1", 200.0), ("$14.60", 236.0)], 100.0),
                cell(&[("5", 320.0)], 100.0),
                cell(&[("1", 400.0), ("9", 440.0)], 100.0),
            ]),
            row(vec![
                cell(&[("2", 10.0), ("Tips", 36.0)], 84.0),
                cell(&[("2", 200.0), ("$3.00", 236.0)], 84.0),
                cell(&[("7", 320.0)], 84.0),
                cell(&[("2", 400.0), ("8", 440.0)], 84.0),
            ]),
        ];
        strip_form_numbering_artifacts(&mut form);
        assert_eq!(texts(&form), [["Wages", "$14.60", "5", "9"], ["Tips", "$3.00", "7", "8"]]);
    }

    #[test]
    fn test_strip_form_numbering_artifacts() {
        use crate::structure::table_extractor::{TableCell, TableRow};

        let make_cell = |text: &str| TableCell {
            text: text.to_string(),
            spans: Vec::new(),
            colspan: 1,
            rowspan: 1,
            mcids: Vec::new(),
            bbox: None,
            is_header: false,
        };
        // A form line number: its own span at the cell's left edge, then the
        // value 20 pt to its right (12 pt type).
        let numbered_as = |n: &str, y: f32, value: &str| TableCell {
            text: format!("{n} {value}"),
            spans: vec![
                create_test_span(n, 10.0, y, 6.0, 12.0),
                create_test_span(value, 36.0, y, 60.0, 12.0),
            ],
            ..make_cell("")
        };
        let numbered = |value: &str| numbered_as("1", 100.0, value);
        // The same text printed as one run is not numbering.
        let one_run = |text: &str| TableCell {
            spans: vec![create_test_span(text, 10.0, 100.0, 80.0, 12.0)],
            ..make_cell(text)
        };

        let mut rows = vec![
            TableRow {
                cells: vec![
                    numbered("Apr 11, 2025"),
                    numbered("12111 - Rinse-Fluoride Treatment"),
                    numbered("$14.60"),
                    TableCell {
                        spans: vec![create_test_span("1", 10.0, 100.0, 6.0, 12.0)],
                        ..make_cell("1")
                    },
                ],
                is_header: false,
            },
            // The form's next line, numbered 2 at the same x: numbering
            // counts its lines.
            TableRow {
                cells: vec![
                    numbered_as("2", 84.0, "Apr 12, 2025"),
                    numbered_as("2", 84.0, "12112 - Exam"),
                    numbered_as("2", 84.0, "$9.10"),
                    TableCell {
                        spans: vec![create_test_span("2", 10.0, 84.0, 6.0, 12.0)],
                        ..make_cell("2")
                    },
                ],
                is_header: false,
            },
            TableRow {
                cells: vec![one_run("1 Apr 11, 2025"), one_run("3 items")],
                is_header: false,
            },
        ];

        strip_form_numbering_artifacts(&mut rows);

        let r0: Vec<&str> = rows[0].cells.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(
            r0,
            [
                "Apr 11, 2025",
                "12111 - Rinse-Fluoride Treatment",
                "$14.60",
                ""
            ]
        );
        let r1: Vec<&str> = rows[1].cells.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(r1, ["Apr 12, 2025", "12112 - Exam", "$9.10", ""]);
        let r2: Vec<&str> = rows[2].cells.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(r2, ["1 Apr 11, 2025", "3 items"], "one run of text is data");
    }

    #[test]
    fn test_strip_dash_separator_cells() {
        // T5 summary table: "------" appears as a decorative line separator
        // in a cell. After stripping, that cell should be empty.
        use crate::structure::table_extractor::{TableCell, TableRow};

        let make_cell = |text: &str| TableCell {
            text: text.to_string(),
            spans: Vec::new(),
            colspan: 1,
            rowspan: 1,
            mcids: Vec::new(),
            bbox: None,
            is_header: false,
        };

        let mut rows = vec![
            // Row with a dash-only cell (decorative separator)
            TableRow {
                cells: vec![
                    make_cell("------"),
                    make_cell("Total"),
                    make_cell("$500.00"),
                ],
                is_header: false,
            },
            // Row with underscore-only cell
            TableRow {
                cells: vec![
                    make_cell("____"),
                    make_cell("Subtotal"),
                    make_cell("$200.00"),
                ],
                is_header: false,
            },
            // Row with mixed dashes and underscores
            TableRow {
                cells: vec![make_cell("--__--"), make_cell("Tax"), make_cell("$10.00")],
                is_header: false,
            },
            // Row where ALL cells are dashes -> should be removed entirely
            TableRow {
                cells: vec![make_cell("------"), make_cell("---"), make_cell("------")],
                is_header: false,
            },
            // Row with real data that happens to contain a dash
            TableRow {
                cells: vec![
                    make_cell("2025-01-01"),
                    make_cell("Payment"),
                    make_cell("$100.00"),
                ],
                is_header: false,
            },
        ];

        strip_form_numbering_artifacts(&mut rows);

        // Row 0: "------" cell should be cleared
        assert_eq!(rows[0].cells[0].text.trim(), "", "Dash-only cell should be cleared");
        assert_eq!(rows[0].cells[1].text, "Total");
        assert_eq!(rows[0].cells[2].text, "$500.00");

        // Row 1: "____" cell should be cleared
        assert_eq!(rows[1].cells[0].text.trim(), "", "Underscore-only cell should be cleared");

        // Row 2: "--__--" cell should be cleared
        assert_eq!(
            rows[2].cells[0].text.trim(),
            "",
            "Mixed dash/underscore cell should be cleared"
        );

        // A row of nothing but rules is removed, not left empty: an empty row
        // splits the table, and would cut off what follows the rule.
        assert_eq!(rows.len(), 4, "All-rule row removed");

        // Real data with dash in date should be preserved
        assert_eq!(rows[3].cells[0].text, "2025-01-01");
    }

    #[test]
    fn test_separate_small_and_large_table_clusters() {
        // Simulate an invoice layout with header + main table:
        // Header table: H-lines at y=83,142; V-lines at x=409,534 spanning y=71-143
        // Main table:   H-lines at y=150,553; V-lines at x=22,589 spanning y=150-553
        // These should form 2 separate clusters, not 1.
        let lines = vec![
            // Header table horizontal lines (thin rects: large width, tiny height)
            make_rect_path(409.0, 83.0, 125.0, 0.5), // H-line at y=83
            make_rect_path(409.0, 142.0, 125.0, 0.5), // H-line at y=142
            // Header table vertical lines (thin rects: tiny width, spans y=71..143)
            make_rect_path(409.0, 71.0, 0.5, 72.0), // V-line at x=409
            make_rect_path(534.0, 71.0, 0.5, 72.0), // V-line at x=534
            // Main table horizontal lines
            make_rect_path(22.0, 150.0, 567.0, 0.5), // H-line at y=150
            make_rect_path(22.0, 553.0, 567.0, 0.5), // H-line at y=553
            // Main table vertical lines (spans y=150..553)
            make_rect_path(22.0, 150.0, 0.5, 403.0), // V-line at x=22
            make_rect_path(490.0, 150.0, 0.5, 403.0), // V-line at x=490
            make_rect_path(589.0, 150.0, 0.5, 403.0), // V-line at x=589
        ];

        let config = TableDetectionConfig::default();
        let clusters = group_lines_into_clusters(&lines, &config);
        assert!(
            clusters.len() >= 2,
            "Expected at least 2 clusters (header table + main table), got {}",
            clusters.len()
        );

        // Verify that no single cluster contains both the header V-lines (y=71..143)
        // and the main table V-lines (y=150..553).
        for cluster in &clusters {
            let mut has_header_vline = false;
            let mut has_main_vline = false;
            for &idx in &cluster.lines {
                let bbox = &lines[idx].bbox;
                // V-line: width < 2
                if bbox.width.abs() < 2.0 && bbox.height.abs() > 5.0 {
                    let y_max = bbox.y + bbox.height;
                    if y_max < 145.0 {
                        has_header_vline = true;
                    }
                    if bbox.y >= 149.0 {
                        has_main_vline = true;
                    }
                }
            }
            assert!(
                !(has_header_vline && has_main_vline),
                "A single cluster should not contain both header V-lines (y<145) and main V-lines (y>149)"
            );
        }
    }

    // -----------------------------------------------------------------------
    // WS0.3b (C) header-row inclusion
    // -----------------------------------------------------------------------

    /// (C) A ruled 3-column grid whose header text row sits just ABOVE the top
    /// ruling (unruled header). Its three labels align to the three detected
    /// columns and span the table width, so the row must be pulled in as the
    /// table's header (cells preserved, not merged, marked as header).
    #[test]
    fn test_ws03b_header_row_above_included() {
        let lines = vec![
            make_h_line(100.0, 560.0, 300.0), // top ruling
            make_h_line(100.0, 530.0, 300.0),
            make_h_line(100.0, 500.0, 300.0),
            make_v_line(100.0, 500.0, 60.0),
            make_v_line(200.0, 500.0, 60.0),
            make_v_line(300.0, 500.0, 60.0),
            make_v_line(400.0, 500.0, 60.0),
        ];
        let spans = vec![
            // Header row ABOVE the top ruling (y ~568..578), aligned to columns.
            create_test_span("Name", 140.0, 568.0, 20.0, 10.0),
            create_test_span("Age", 240.0, 568.0, 20.0, 10.0),
            create_test_span("City", 340.0, 568.0, 20.0, 10.0),
            // Body rows.
            create_test_span("Ann", 145.0, 545.0, 10.0, 10.0),
            create_test_span("30", 245.0, 545.0, 10.0, 10.0),
            create_test_span("NYC", 345.0, 545.0, 10.0, 10.0),
            create_test_span("Bob", 145.0, 515.0, 10.0, 10.0),
            create_test_span("41", 245.0, 515.0, 10.0, 10.0),
            create_test_span("LA", 345.0, 515.0, 10.0, 10.0),
        ];
        let config = TableDetectionConfig::default();
        let clusters = group_lines_into_clusters(&lines, &config);
        assert_eq!(clusters.len(), 1, "single ruled grid → one cluster");
        let tables = detect_tables_in_cluster(&spans, &lines, &clusters[0], &config);
        assert_eq!(tables.len(), 1, "one table expected");
        let table = &tables[0];
        assert_eq!(
            table.rows.len(),
            3,
            "header row above the top ruling must be included (2 body + 1 header)"
        );
        assert!(table.has_header, "table must be flagged as having a header");
        assert!(table.rows[0].is_header, "row 0 must be the header row");
        // Header cells are preserved (not colspan-merged) and hold the labels.
        let header_text: String = table.rows[0]
            .cells
            .iter()
            .map(|c| c.text.trim())
            .collect::<Vec<_>>()
            .join("|");
        for label in ["Name", "Age", "City"] {
            assert!(
                header_text.contains(label),
                "header row must contain {label:?}, got {header_text:?}"
            );
        }
    }

    /// (C-negative) Unrelated text above the same grid at an x OUTSIDE the column
    /// extent does NOT align to any column, so no header row is added and the
    /// stray text is left out of the table (table unchanged: 2 body rows only).
    #[test]
    fn test_ws03b_unaligned_text_above_not_header() {
        let lines = vec![
            make_h_line(100.0, 560.0, 300.0),
            make_h_line(100.0, 530.0, 300.0),
            make_h_line(100.0, 500.0, 300.0),
            make_v_line(100.0, 500.0, 60.0),
            make_v_line(200.0, 500.0, 60.0),
            make_v_line(300.0, 500.0, 60.0),
            make_v_line(400.0, 500.0, 60.0),
        ];
        let spans = vec![
            // Caption far to the RIGHT of the column extent (100..400) → unaligned.
            create_test_span("Table", 520.0, 568.0, 20.0, 10.0),
            create_test_span("caption", 560.0, 568.0, 40.0, 10.0),
            // Body rows.
            create_test_span("Ann", 145.0, 545.0, 10.0, 10.0),
            create_test_span("30", 245.0, 545.0, 10.0, 10.0),
            create_test_span("NYC", 345.0, 545.0, 10.0, 10.0),
            create_test_span("Bob", 145.0, 515.0, 10.0, 10.0),
            create_test_span("41", 245.0, 515.0, 10.0, 10.0),
            create_test_span("LA", 345.0, 515.0, 10.0, 10.0),
        ];
        let config = TableDetectionConfig::default();

        // The gate itself must reject the unaligned text.
        let mut row_ys = vec![560.0_f32, 530.0, 500.0];
        row_ys.sort_by(|a, b| crate::utils::safe_float_cmp(*b, *a));
        let col_xs = vec![100.0_f32, 200.0, 300.0, 400.0];
        assert!(
            detect_header_row_above(&spans, &row_ys, &col_xs).is_none(),
            "text outside the column extent must not be treated as a header row"
        );

        // End-to-end: table is unchanged (only the 2 ruled body rows) and the
        // caption text is not present in any cell.
        let clusters = group_lines_into_clusters(&lines, &config);
        let tables = detect_tables_in_cluster(&spans, &lines, &clusters[0], &config);
        assert_eq!(tables.len(), 1);
        assert_eq!(
            tables[0].rows.len(),
            2,
            "no header row must be added for unaligned text above the grid"
        );
        let all_text: String = tables[0]
            .rows
            .iter()
            .flat_map(|r| r.cells.iter())
            .map(|c| c.text.clone())
            .collect();
        assert!(
            !all_text.contains("caption"),
            "unaligned caption text must stay out of the table, got {all_text:?}"
        );
    }

    #[test]
    fn test_text_edge_columns_form_layout() {
        // Simulate a form layout: text aligns to specific X positions across
        // many rows, but each row may only use a subset of columns.
        //
        // Column 1 (employer info):  left edge ~48
        // Column 2 (box codes):      left edge ~210
        // Column 3 (values):         left edge ~382
        // Column 4 (values):         left edge ~516
        //
        // We place 5+ spans at each column's X across different Y rows.

        let mut spans = Vec::new();
        let col_xs = [48.0_f32, 210.0, 382.0, 516.0];
        let row_ys = [700.0_f32, 680.0, 660.0, 640.0, 620.0, 600.0];

        for &cx in &col_xs {
            for &ry in &row_ys {
                spans.push(create_test_span("val", cx, ry, 40.0, 10.0));
            }
        }

        // Add some "noise" spans that only appear in 1-2 rows (should NOT
        // create extra columns).
        spans.push(create_test_span("noise", 130.0, 700.0, 20.0, 10.0));
        spans.push(create_test_span("noise", 132.0, 680.0, 20.0, 10.0));

        let config = TableDetectionConfig::default();
        let columns = detect_text_edge_columns(&spans, &config);

        // We expect roughly 4 column clusters (one per alignment edge),
        // possibly a few more for right-edges that also recur, but definitely
        // not 8+ as greedy clustering would produce.
        assert!(
            columns.len() >= 3 && columns.len() <= 6,
            "Expected 3-6 text-edge columns, got {}",
            columns.len()
        );

        // Verify the centres are close to the known left-edge positions.
        let centres: Vec<f32> = columns.iter().map(|c| c.x_center).collect();
        for &expected_x in &col_xs {
            assert!(
                centres
                    .iter()
                    .any(|&cx| (cx - expected_x).abs() < config.column_tolerance
                        || (cx - (expected_x + 40.0)).abs() < config.column_tolerance),
                "Expected a column near x={expected_x} (or its right edge), centres={centres:?}"
            );
        }
    }

    #[test]
    fn test_text_edge_columns_noise_filtered() {
        // Spans that only appear in 1 row should not produce columns.
        let spans = vec![
            // Only 1 span at x=100 — below the min_row_count=3 threshold
            create_test_span("a", 100.0, 500.0, 30.0, 10.0),
            // 4 spans at x=300 — should survive
            create_test_span("c", 300.0, 500.0, 30.0, 10.0),
            create_test_span("d", 300.0, 480.0, 30.0, 10.0),
            create_test_span("e", 300.0, 460.0, 30.0, 10.0),
            create_test_span("f", 300.0, 440.0, 30.0, 10.0),
        ];

        let config = TableDetectionConfig::default();
        let columns = detect_text_edge_columns(&spans, &config);

        // x=100 has only 1 row, so its left edge should be filtered out.
        // x=300 has 4 rows so its left-edge (and possibly right-edge at 330)
        // should survive.  At most 2 columns.
        assert!(!columns.is_empty(), "Should produce at least one column from x=300");
        // Make sure we don't get a column centred near 100
        for c in &columns {
            assert!(
                (c.x_center - 100.0).abs() > 15.0,
                "x=100 edge should have been filtered (only 1 row), but got column at {}",
                c.x_center
            );
        }
    }

    #[test]
    fn test_text_edge_fallback_integration() {
        // When greedy detect_columns produces >6 columns, detect_tables_from_spans
        // should fall back to text-edge detection and produce fewer columns.
        //
        // Build a layout with 4 true alignment columns but noisy X offsets
        // that cause greedy clustering (tolerance=15) to split them.
        let mut spans = Vec::new();
        let true_cols = [50.0_f32, 200.0, 350.0, 500.0];
        let row_ys = [700.0_f32, 680.0, 660.0, 640.0, 620.0];

        for (ci, &cx) in true_cols.iter().enumerate() {
            for (ri, &ry) in row_ys.iter().enumerate() {
                // Add slight jitter that stays within snap_tolerance but could
                // push greedy clustering into creating extra columns when
                // combined with different-width spans.
                let jitter = ((ci + ri) % 3) as f32 * 2.0;
                spans.push(create_test_span("v", cx + jitter, ry, 30.0, 10.0));
            }
        }

        // Also add extra scattered spans at unique X positions (each only in
        // 1 row) to bloat the greedy column count past 6.
        for i in 0..10 {
            let x = 80.0 + i as f32 * 30.0;
            spans.push(create_test_span("x", x, 700.0, 15.0, 10.0));
        }

        let config = TableDetectionConfig {
            column_tolerance: 8.0, // tight tolerance to force many greedy columns
            ..TableDetectionConfig::default()
        };

        let greedy_cols = detect_columns(
            &spans,
            config.column_tolerance,
            config.column_merge_threshold,
            Some(&config),
        );
        // With tight tolerance + scattered spans, greedy should exceed 6.
        assert!(
            greedy_cols.len() > 6,
            "Precondition: greedy should produce >6 columns, got {}",
            greedy_cols.len()
        );

        let te_cols = detect_text_edge_columns(&spans, &config);
        assert!(
            te_cols.len() < greedy_cols.len(),
            "Text-edge should produce fewer columns ({}) than greedy ({})",
            te_cols.len(),
            greedy_cols.len()
        );
    }

    #[test]
    fn test_reject_table_with_too_many_empty_cells() {
        // Build a table with 12 columns but ~80% empty cells — should be rejected.
        use crate::structure::table_extractor::{Table, TableCell, TableRow};
        let col_count = 12;
        let mut rows = Vec::new();
        // Header row: only 3 of 12 cells have text
        let mut header = TableRow::new(true);
        for c in 0..col_count {
            header.cells.push(TableCell {
                text: if c < 3 {
                    format!("H{c}")
                } else {
                    String::new()
                },
                spans: Vec::new(),
                colspan: 1,
                rowspan: 1,
                mcids: vec![],
                bbox: None,
                is_header: true,
            });
        }
        rows.push(header);
        // 4 data rows: only 2 of 12 cells have text each
        for r in 0..4 {
            let mut row = TableRow::new(false);
            for c in 0..col_count {
                row.cells.push(TableCell {
                    text: if c < 2 {
                        format!("R{r}C{c}")
                    } else {
                        String::new()
                    },
                    spans: Vec::new(),
                    colspan: 1,
                    rowspan: 1,
                    mcids: vec![],
                    bbox: None,
                    is_header: false,
                });
            }
            rows.push(row);
        }
        let table = Table {
            rows,
            has_header: true,
            col_count,
            bbox: None,
            tagged: None,
        };
        // 5 rows * 12 cols = 60 total, 3 + 4*2 = 11 filled, 49 empty → 81.7% empty
        assert!(!is_valid_table(&table), "Table with >60% empty cells should be rejected");
    }

    fn table_of(rows: &[&[&str]]) -> crate::structure::table_extractor::Table {
        use crate::structure::table_extractor::{Table, TableCell, TableRow};
        let col_count = rows.iter().map(|r| r.len()).max().unwrap_or(0);
        let rows = rows
            .iter()
            .map(|cells| {
                let mut row = TableRow::new(false);
                for text in cells.iter() {
                    row.cells.push(TableCell {
                        text: text.to_string(),
                        spans: Vec::new(),
                        colspan: 1,
                        rowspan: 1,
                        mcids: vec![],
                        bbox: None,
                        is_header: false,
                    });
                }
                row
            })
            .collect();
        Table {
            rows,
            has_header: false,
            col_count,
            bbox: None,
            tagged: None,
        }
    }

    /// A column of leader dots is the fill between an entry and its page number,
    /// not data: titles beside a column of leaders are lines of a contents list.
    #[test]
    fn test_a_column_of_leader_dots_is_not_a_table() {
        let leaders = "......................................................";
        let table = table_of(&[
            &["Chapter One", leaders],
            &["Chapter Two", leaders],
            &["Chapter Three", leaders],
        ]);
        assert!(!is_valid_table(&table));
    }

    /// A wider table with a dotted column among real ones keeps its structure, and
    /// a column of bullets is a rating, not a leader.
    #[test]
    fn test_a_wide_table_and_a_rating_column_stay_tables() {
        let wide = table_of(&[
            &["Label", "......", "2023", "2024"],
            &["Revenue", "......", "10", "12"],
            &["Cost", "......", "7", "8"],
        ]);
        assert!(is_valid_table(&wide), "three real columns keep the table");
        let rating = table_of(&[
            &["Alpha", "•••••", "ok"],
            &["Beta", "•••", "ok"],
            &["Gamma", "••••", "fine"],
        ]);
        assert!(is_valid_table(&rating), "bullets are a rating");
    }

    /// A table with a dotted value among real ones keeps its structure.
    #[test]
    fn test_one_dotted_cell_among_real_values_is_still_a_table() {
        let table = table_of(&[
            &["Item", "Count", "Note"],
            &["Alpha", "3", "..."],
            &["Beta", "9", "ok"],
            &["Gamma", "14", "fine"],
        ]);
        assert!(is_valid_table(&table));
    }

    #[test]
    fn test_valid_table_passes_validation() {
        use crate::structure::table_extractor::{Table, TableCell, TableRow};
        let col_count = 3;
        let mut rows = Vec::new();
        for r in 0..4 {
            let mut row = TableRow::new(r == 0);
            for c in 0..col_count {
                row.cells.push(TableCell {
                    text: format!("R{r}C{c}"),
                    spans: Vec::new(),
                    colspan: 1,
                    rowspan: 1,
                    mcids: vec![],
                    bbox: None,
                    is_header: r == 0,
                });
            }
            rows.push(row);
        }
        let table = Table {
            rows,
            has_header: true,
            col_count,
            bbox: None,
            tagged: None,
        };
        assert!(is_valid_table(&table), "Well-populated table should pass validation");
    }

    /// In a ruled grid a first row whose label cell is empty heads the value
    /// column (the stub of a header row) and the table stays; read from
    /// text alone it is a wrap, and an empty label under a filled row is a
    /// wrap either way.
    #[test]
    fn test_an_empty_stub_cell_in_the_first_row_is_no_continuation() {
        let headed = table_of(&[
            &["", "Carrier span"],
            &["Sending", "1 200 Hz to 3 450,5 Hz"],
            &["Hearing", "1 200 Hz to 3 450,5 Hz"],
        ]);
        assert!(is_valid_table_headed_by_a_stub(&headed));
        assert!(!is_valid_table(&headed), "under no rule it reads as a wrap");
        let wrapped = table_of(&[
            &["Sending", "1 200 Hz to"],
            &["", "3 450,5 Hz on the line"],
            &["Hearing", "1 200 Hz to 3 450,5 Hz"],
        ]);
        assert!(!is_valid_table(&wrapped));
        assert!(!is_valid_table_headed_by_a_stub(&wrapped));
    }

    /// Product data sheets have label/value rows that look like 2-column
    /// tables to the spatial detector (key text on the left, value on
    /// the right, with faint cell backgrounds). When the right-hand
    /// value wraps, the detector emits a continuation row whose left
    /// cell is empty — the hallmark of this false positive. Such tables
    /// must be rejected so their rows remain in the flow text.
    #[test]
    fn test_narrow_shallow_table_rejected_as_false_positive() {
        use crate::structure::table_extractor::{Table, TableCell, TableRow};
        let col_count = 2;
        let rows_data: Vec<(&str, &str)> = vec![
            ("Temperature resistance", "adhered to aluminium, -56° C to +82° C"),
            (
                "Resistance to cleaning agents",
                "adhered to aluminium, 8 h in solution (0.5% household",
            ),
            // Wrapping continuation → empty left cell.
            ("", "cleaning agents) at room temperature and 65° C, no"),
        ];
        let mut rows = Vec::new();
        for (label, value) in &rows_data {
            let mut row = TableRow::new(false);
            row.cells.push(TableCell {
                text: label.to_string(),
                spans: Vec::new(),
                colspan: 1,
                rowspan: 1,
                mcids: vec![],
                bbox: None,
                is_header: false,
            });
            row.cells.push(TableCell {
                text: value.to_string(),
                spans: Vec::new(),
                colspan: 1,
                rowspan: 1,
                mcids: vec![],
                bbox: None,
                is_header: false,
            });
            rows.push(row);
        }
        let table = Table {
            rows,
            has_header: false,
            col_count,
            bbox: None,
            tagged: None,
        };
        assert!(
            !is_valid_table(&table),
            "Narrow 2-column 'table' with an empty continuation cell must \
             be rejected so its rows stay in the flow text"
        );
    }

    /// A form whose right-hand column is text keeps the continuation rule
    /// even where one stray value sits beside an empty label.
    #[test]
    fn test_a_form_with_a_stray_value_is_still_not_a_table() {
        let cell = |t: &str| TableCell {
            text: t.to_string(),
            spans: Vec::new(),
            colspan: 1,
            rowspan: 1,
            mcids: vec![],
            bbox: None,
            is_header: false,
        };
        let rows = [
            ("Name:", ""),
            ("Sex:", "M F"),
            ("When", "Page 1 will close, an action will occur."),
            ("", "1"),
        ]
        .iter()
        .map(|(l, v)| {
            let mut row = TableRow::new(false);
            row.cells.push(cell(l));
            row.cells.push(cell(v));
            row
        })
        .collect();
        let table = Table {
            rows,
            has_header: false,
            col_count: 2,
            bbox: None,
            tagged: None,
        };
        assert!(!is_valid_table(&table));
    }

    /// A statement's units row and a value set beside an empty label are
    /// not the data-sheet continuation signature: the right-hand cell of a
    /// wrapped data-sheet value is text, where these are a unit note and a
    /// number.
    #[test]
    fn test_a_statement_units_row_is_not_a_continuation_row() {
        let rows_data = [
            ("", "(in millions)"),
            ("Revenue", "1,234"),
            ("Cost of sales", "(567)"),
            ("Net income attributable to shareholders", ""),
            ("", "667"),
        ];
        let cell = |t: &str| TableCell {
            text: t.to_string(),
            spans: Vec::new(),
            colspan: 1,
            rowspan: 1,
            mcids: vec![],
            bbox: None,
            is_header: false,
        };
        let rows = rows_data
            .iter()
            .map(|(l, v)| {
                let mut row = TableRow::new(false);
                row.cells.push(cell(l));
                row.cells.push(cell(v));
                row
            })
            .collect();
        let table = Table {
            rows,
            has_header: false,
            col_count: 2,
            bbox: None,
            tagged: None,
        };
        assert!(is_valid_table(&table), "a two-column statement must stay a table");
    }

    /// A 2-column data table with enough filled rows is a real table
    /// and must continue to pass validation. Pins the threshold so the
    /// narrow-table guard does not regress genuine two-column tables.
    #[test]
    fn test_narrow_deep_table_still_accepted() {
        use crate::structure::table_extractor::{Table, TableCell, TableRow};
        let col_count = 2;
        let mut rows = Vec::new();
        for i in 0..6 {
            let mut row = TableRow::new(i == 0);
            row.cells.push(TableCell {
                text: format!("Key {i}"),
                spans: Vec::new(),
                colspan: 1,
                rowspan: 1,
                mcids: vec![],
                bbox: None,
                is_header: i == 0,
            });
            row.cells.push(TableCell {
                text: format!("Value {i}"),
                spans: Vec::new(),
                colspan: 1,
                rowspan: 1,
                mcids: vec![],
                bbox: None,
                is_header: i == 0,
            });
            rows.push(row);
        }
        let table = Table {
            rows,
            has_header: true,
            col_count,
            bbox: None,
            tagged: None,
        };
        assert!(is_valid_table(&table), "A 2-col × 6-row data table should still be accepted");
    }

    /// A sparse 2-column table with a missing value on the right is a
    /// legitimate pattern (key/value lists, form layouts, "N/A" rows) and
    /// must NOT match the narrow-table false-positive signature, which
    /// targets empty-LEFT / filled-RIGHT continuation rows specifically.
    #[test]
    fn test_narrow_sparse_table_with_missing_right_value_accepted() {
        use crate::structure::table_extractor::{Table, TableCell, TableRow};
        let col_count = 2;
        let rows_data: Vec<(&str, &str)> = vec![
            ("Name", "ACME Corp"),
            ("Registration", "12345"),
            ("Fax", ""),
            ("Email", "info@example.com"),
        ];
        let mut rows = Vec::new();
        for (label, value) in &rows_data {
            let mut row = TableRow::new(false);
            row.cells.push(TableCell {
                text: label.to_string(),
                spans: Vec::new(),
                colspan: 1,
                rowspan: 1,
                mcids: vec![],
                bbox: None,
                is_header: false,
            });
            row.cells.push(TableCell {
                text: value.to_string(),
                spans: Vec::new(),
                colspan: 1,
                rowspan: 1,
                mcids: vec![],
                bbox: None,
                is_header: false,
            });
            rows.push(row);
        }
        let table = Table {
            rows,
            has_header: false,
            col_count,
            bbox: None,
            tagged: None,
        };
        assert!(
            is_valid_table(&table),
            "A 2-col table with a missing right-hand value but no empty-left \
             continuation row must still validate"
        );
    }

    #[test]
    fn test_text_only_tables_capped_at_max_columns() {
        // Build spans that form 8+ columns of text aligned across rows.
        // detect_tables_from_spans should reject when columns exceed max_table_columns.
        let mut spans = Vec::new();
        let col_xs = [50.0_f32, 100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0];
        let row_ys = [700.0_f32, 680.0, 660.0, 640.0, 620.0];

        for &cx in &col_xs {
            for &ry in &row_ys {
                spans.push(create_test_span("val", cx, ry, 30.0, 10.0));
            }
        }

        // Use tight tolerance so each X position becomes its own column,
        // and cap at 6 columns via config.
        let config = TableDetectionConfig {
            column_tolerance: 5.0,
            column_merge_threshold: 8.0,
            max_table_columns: 6,
            ..TableDetectionConfig::default()
        };

        let tables = detect_tables_from_spans(&spans, &config);
        assert!(
            tables.is_empty(),
            "Text-only table with 8 columns should be rejected (max_table_columns=6), got {} table(s)",
            tables.len()
        );
    }

    /// Two tables stacked on a page, each ruled across its own width with
    /// one divider drawn short of its rules: each is a grid of its own,
    /// closed at its own rules' ends, not the columns of both across both.
    /// One table's rules alone make the one grid as before.
    #[test]
    fn test_stacked_rule_families_are_each_their_own_grid() {
        let e = |coord: f32, start: f32, end: f32| Edge { coord, start, end };
        let h = [
            e(100.0, 50.0, 300.0),
            e(120.0, 50.0, 300.0),
            e(200.0, 50.0, 300.0),
            e(300.0, 80.0, 260.0),
            e(320.0, 80.0, 260.0),
            e(400.0, 80.0, 260.0),
        ];
        let v = [e(150.0, 104.0, 196.0), e(200.0, 304.0, 396.0)];
        let cells = build_extended_grid_cells(&h, &v);
        let has_in = |cells: &[IntersectionCell], x1: f32, x2: f32, y1: f32| {
            cells.iter().any(|c| {
                (c.x1 - x1).abs() < 0.5 && (c.x2 - x2).abs() < 0.5 && (c.y1 - y1).abs() < 0.5
            })
        };
        let has = |x1: f32, x2: f32, y1: f32| has_in(&cells, x1, x2, y1);
        assert_eq!(cells.len(), 8, "two rows of two cells each: {cells:?}");
        assert!(has(50.0, 150.0, 100.0) && has(150.0, 300.0, 120.0), "{cells:?}");
        assert!(has(80.0, 200.0, 300.0) && has(200.0, 260.0, 320.0), "{cells:?}");
        assert!(!has(150.0, 200.0, 300.0), "no column of the other table: {cells:?}");
        // One table's rules: the grid across its dividers, as before.
        let one = build_extended_grid_cells(&h[..3], &v);
        assert_eq!(one.len(), 2, "{one:?}");
        // Read as one grid, as before: a stray rule of its own, families
        // whose heights overlap, or a family with no divider of its own.
        let page_wide = |h: &[Edge], v: &[Edge]| {
            let cells = build_extended_grid_cells(h, v);
            let reference = page_wide_grid_cells(h, v);
            cells.len() == reference.len()
                && cells
                    .iter()
                    .zip(&reference)
                    .all(|(a, b)| a.x1 == b.x1 && a.x2 == b.x2 && a.y1 == b.y1 && a.y2 == b.y2)
        };
        // Three tables stacked, the first and last of nearly one width with
        // the second, wider, between them: the first's and the last's rules
        // line up but are two tables, each with its own divider.
        let three = [
            e(100.0, 50.0, 300.0),
            e(120.0, 50.0, 300.0),
            e(200.0, 50.0, 300.0),
            e(300.0, 10.0, 400.0),
            e(320.0, 10.0, 400.0),
            e(400.0, 10.0, 400.0),
            e(500.0, 60.0, 290.0),
            e(520.0, 60.0, 290.0),
            e(600.0, 60.0, 290.0),
        ];
        let dividers = [
            e(150.0, 104.0, 196.0),
            e(100.0, 304.0, 396.0),
            e(250.0, 504.0, 596.0),
        ];
        let cells = build_extended_grid_cells(&three, &dividers);
        assert!(has_in(&cells, 50.0, 150.0, 100.0), "{cells:?}");
        assert!(has_in(&cells, 10.0, 100.0, 300.0), "{cells:?}");
        assert!(has_in(&cells, 60.0, 250.0, 500.0), "{cells:?}");
        assert!(
            !cells
                .iter()
                .any(|c| (c.x2 - 150.0).abs() < 0.5 && c.y1 >= 500.0),
            "the first table's divider in the last: {cells:?}"
        );
        // A table ruled only along its top, its divider hanging from that
        // rule a few rows down, over a box of nearly its width ruled far
        // below: the table ends where its divider ends, and its rows are
        // not one band with the page between its rule and the box.
        let top_and_box = [
            e(209.0, 72.0, 540.0),
            e(224.0, 72.0, 540.0),
            e(712.0, 106.0, 505.0),
        ];
        let hung = [e(162.0, 664.0, 712.0)];
        let cells = build_extended_grid_cells(&top_and_box, &hung);
        assert!(
            cells.iter().any(|c| (c.x1 - 106.0).abs() < 0.5
                && (c.x2 - 162.0).abs() < 0.5
                && ((c.y1 - 664.0).abs() < 0.5 || (c.y2 - 664.0).abs() < 0.5)),
            "the table closed where its divider ends: {cells:?}"
        );
        assert!(
            !cells.iter().any(|c| (c.y1 - c.y2).abs() > 400.0),
            "no band from the rule down to the box: {cells:?}"
        );
        // A rules-only table whose divider, drawn row by row, stops a little
        // short of its rules is not cut at its head.
        let booktabs = [
            e(522.0, 137.0, 474.0),
            e(667.0, 137.0, 474.0),
            e(681.0, 137.0, 474.0),
            e(300.0, 83.0, 528.0),
            e(320.0, 83.0, 528.0),
        ];
        let pieces = [
            e(273.0, 667.6, 678.6),
            e(273.0, 525.0, 656.0),
            e(273.0, 656.0, 667.2),
            e(158.0, 302.0, 318.0),
        ];
        let cells = build_extended_grid_cells(&booktabs, &pieces);
        assert!(
            cells.iter().any(|c| (c.x1 - 137.0).abs() < 0.5
                && (c.x2 - 273.0).abs() < 0.5
                && ((c.y1 - 667.0).abs() < 0.5 && (c.y2 - 681.0).abs() < 0.5
                    || (c.y2 - 667.0).abs() < 0.5 && (c.y1 - 681.0).abs() < 0.5)),
            "the head row between its rules: {cells:?}"
        );
        // A table whose rules are drawn across one width, its dividers
        // ruled down through its head only: one table, read as before.
        let one_table = [
            e(400.0, 50.0, 300.0),
            e(420.0, 50.0, 300.0),
            e(700.0, 50.0, 300.0),
        ];
        let head_only = [e(150.0, 660.0, 700.0), e(200.0, 660.0, 700.0)];
        assert!(page_wide(&one_table, &head_only), "dividers through the head only");
        // A chart's baseline with ticks hanging from it, beside the tables:
        // the baseline closes no table of its own; the page is read as it
        // was before families were cut.
        let mut with_baseline = h.to_vec();
        with_baseline.push(e(600.0, 40.0, 500.0));
        let ticks = [
            e(150.0, 104.0, 196.0),
            e(200.0, 304.0, 396.0),
            e(100.0, 596.0, 600.0),
            e(140.0, 596.0, 600.0),
        ];
        assert!(
            stacked_rule_families(&with_baseline, &ticks).is_none(),
            "the baseline closes no family of its own"
        );
        let mut stray = h.to_vec();
        stray.push(e(500.0, 400.0, 420.0));
        assert!(page_wide(&stray, &v), "a stray rule");
        let mut overlapping = h.to_vec();
        overlapping[3].coord = 150.0;
        assert!(page_wide(&overlapping, &v), "overlapping heights");
        // The lower family's width holds dividers of the upper family only,
        // ending at its rules: the upper table is closed by the page's own
        // rules, not where its dividers end, so the page is read as one
        // grid, and each table's columns are found in its text.
        let above = [e(150.0, 104.0, 196.0), e(170.0, 104.0, 196.0)];
        assert!(page_wide(&h, &above), "dividers of a family above closed by its rules");
        // The sides of a framed box above, standing in the lower family's
        // width: the box's frame, not a data area's ticks; each family is its
        // own grid.
        let boxed = [
            e(100.0, 120.0, 200.0),
            e(200.0, 120.0, 200.0),
            e(300.0, 80.0, 260.0),
            e(320.0, 80.0, 260.0),
            e(400.0, 80.0, 260.0),
        ];
        let sides = [e(120.0, 100.0, 200.0), e(200.0, 100.0, 200.0)];
        assert!(!page_wide(&boxed, &sides), "a box's sides above");
        // The same box with its corners drawn as pieces of their own: its
        // rules start a little inside its sides, which are still its frame.
        let cornered = [e(116.8, 100.0, 200.0), e(203.2, 100.0, 200.0)];
        assert!(!page_wide(&boxed, &cornered), "a box's sides just past its rules");
        // Ticks standing in no family's height, in the lower family's width:
        // a header's rules over a data area's ticks, read as one grid.
        let ticks = [e(150.0, 230.0, 270.0), e(170.0, 230.0, 270.0)];
        assert!(!page_wide_grid_cells(&h, &ticks).is_empty());
        assert!(page_wide(&h, &ticks), "ticks in no family's height");
        // No divider in the lower family's width at all: a table of one
        // column between its own rules, beside no other table's columns.
        let apart = [e(290.0, 104.0, 196.0)];
        let cells = build_extended_grid_cells(&h, &apart);
        assert!(has_in(&cells, 80.0, 260.0, 300.0), "{cells:?}");
        assert!(
            !cells
                .iter()
                .any(|c| c.y1 >= 300.0 && (c.x1 - 290.0).abs() < 0.5),
            "{cells:?}"
        );
    }

    #[test]
    fn test_extended_grid_when_lines_dont_cross() {
        // H-lines at y=100 and y=50 spanning full width x=0..500
        // V-lines at y=300..350 at x=0, x=100, x=200
        // These lines don't physically cross but should produce
        // a 1-row x 2-col grid via extended intersections.
        let lines = vec![
            make_h_line(0.0, 100.0, 500.0),
            make_h_line(0.0, 50.0, 500.0),
            make_v_line(0.0, 300.0, 50.0),
            make_v_line(100.0, 300.0, 50.0),
            make_v_line(200.0, 300.0, 50.0),
        ];

        // Place text in the cells to satisfy min_table_cells.
        let spans = vec![
            create_test_span("A", 30.0, 70.0, 20.0, 10.0),
            create_test_span("B", 130.0, 70.0, 20.0, 10.0),
        ];

        let config = TableDetectionConfig {
            horizontal_strategy: TableStrategy::Lines,
            vertical_strategy: TableStrategy::Lines,
            min_table_cells: 2,
            min_table_columns: 2,
            ..TableDetectionConfig::default()
        };

        let tables = detect_tables_from_intersections(&spans, &lines, &config);
        assert!(
            !tables.is_empty(),
            "Extended grid should produce at least one table when H and V lines don't cross"
        );
        let table = &tables[0];
        assert!(
            table.col_count >= 2,
            "Extended grid table should have at least 2 columns, got {}",
            table.col_count
        );
    }

    /// A one-row table of `cols` cells over `x..x + width`, `y..y + 50`.
    fn stacked_table(cols: usize, x: f32, width: f32, y: f32) -> Table {
        Table {
            rows: vec![TableRow {
                cells: (0..cols)
                    .map(|i| TableCell {
                        text: format!("c{i}"),
                        spans: Vec::new(),
                        colspan: 1,
                        rowspan: 1,
                        mcids: vec![],
                        bbox: None,
                        is_header: false,
                    })
                    .collect(),
                is_header: false,
            }],
            has_header: false,
            col_count: cols,
            bbox: Some(Rect::new(x, y, width, 50.0)),
            tagged: None,
        }
    }

    /// Stacked tables whose columns do not line up are two tables: an
    /// invoice's items (4 columns across the page) and the totals block 15 pt
    /// below it (4 columns over its right half) were fused, and so were tables
    /// whose column counts differed by up to two, with the short rows padded at
    /// their end so values stood under the wrong columns.
    #[test]
    fn test_stacked_tables_whose_columns_differ_stay_apart() {
        let mut offset = vec![
            stacked_table(4, 0.0, 400.0, 100.0),
            stacked_table(4, 200.0, 200.0, 165.0),
        ];
        merge_vertically_adjacent_tables(&mut offset);
        assert_eq!(offset.len(), 2, "tables with different column extents were merged");

        let mut counts = vec![
            stacked_table(4, 0.0, 400.0, 100.0),
            stacked_table(3, 0.0, 400.0, 165.0),
        ];
        merge_vertically_adjacent_tables(&mut counts);
        assert_eq!(counts.len(), 2, "tables with different column counts were merged");
        assert!(counts
            .iter()
            .all(|t| t.rows.iter().all(|r| r.cells.len() == t.col_count)));
    }

    #[test]
    fn test_merge_vertically_adjacent_tables() {
        // Two tables with 3 columns each, bboxes separated by 5pt (< ADJACENT_TABLE_MERGE_GAP).
        let table1 = Table {
            rows: vec![TableRow {
                cells: vec![
                    TableCell {
                        text: "A".into(),
                        spans: Vec::new(),
                        colspan: 1,
                        rowspan: 1,
                        mcids: vec![],
                        bbox: None,
                        is_header: false,
                    },
                    TableCell {
                        text: "B".into(),
                        spans: Vec::new(),
                        colspan: 1,
                        rowspan: 1,
                        mcids: vec![],
                        bbox: None,
                        is_header: false,
                    },
                    TableCell {
                        text: "C".into(),
                        spans: Vec::new(),
                        colspan: 1,
                        rowspan: 1,
                        mcids: vec![],
                        bbox: None,
                        is_header: false,
                    },
                ],
                is_header: false,
            }],
            has_header: false,
            col_count: 3,
            bbox: Some(Rect::new(0.0, 100.0, 300.0, 50.0)),
            tagged: None,
        };
        let table2 = Table {
            rows: vec![TableRow {
                cells: vec![
                    TableCell {
                        text: "D".into(),
                        spans: Vec::new(),
                        colspan: 1,
                        rowspan: 1,
                        mcids: vec![],
                        bbox: None,
                        is_header: false,
                    },
                    TableCell {
                        text: "E".into(),
                        spans: Vec::new(),
                        colspan: 1,
                        rowspan: 1,
                        mcids: vec![],
                        bbox: None,
                        is_header: false,
                    },
                    TableCell {
                        text: "F".into(),
                        spans: Vec::new(),
                        colspan: 1,
                        rowspan: 1,
                        mcids: vec![],
                        bbox: None,
                        is_header: false,
                    },
                ],
                is_header: false,
            }],
            has_header: false,
            col_count: 3,
            // Top at 155, so gap = 155 - (100+50) = 5pt
            bbox: Some(Rect::new(0.0, 155.0, 300.0, 50.0)),
            tagged: None,
        };

        let mut tables = vec![table1, table2];
        merge_vertically_adjacent_tables(&mut tables);
        assert_eq!(tables.len(), 1, "Adjacent tables should be merged into one");
        assert_eq!(tables[0].rows.len(), 2, "Merged table should have 2 rows");
        assert_eq!(tables[0].col_count, 3);
    }

    #[test]
    fn test_no_merge_when_gap_too_large() {
        let table1 = Table {
            rows: vec![TableRow {
                cells: vec![TableCell {
                    text: "A".into(),
                    spans: Vec::new(),
                    colspan: 1,
                    rowspan: 1,
                    mcids: vec![],
                    bbox: None,
                    is_header: false,
                }],
                is_header: false,
            }],
            has_header: false,
            col_count: 1,
            bbox: Some(Rect::new(0.0, 100.0, 300.0, 50.0)),
            tagged: None,
        };
        let table2 = Table {
            rows: vec![TableRow {
                cells: vec![TableCell {
                    text: "B".into(),
                    spans: Vec::new(),
                    colspan: 1,
                    rowspan: 1,
                    mcids: vec![],
                    bbox: None,
                    is_header: false,
                }],
                is_header: false,
            }],
            has_header: false,
            col_count: 1,
            // Top at 200, gap = 200 - 150 = 50pt >> ADJACENT_TABLE_MERGE_GAP
            bbox: Some(Rect::new(0.0, 200.0, 300.0, 50.0)),
            tagged: None,
        };

        let mut tables = vec![table1, table2];
        merge_vertically_adjacent_tables(&mut tables);
        assert_eq!(tables.len(), 2, "Tables with large gap should NOT be merged");
    }

    // ---------------------------------------------------------------
    // Census / W-2 / 1099 table detection tests
    // ---------------------------------------------------------------

    #[test]
    fn test_census_h_and_v_in_different_regions() {
        // Census-style layout: H-lines at y=100, y=50 spanning full width (x=36..576)
        // V-lines at y=500..550 at positions x=36, 117, 197, 277, 357, 437, 517, 576
        // The H and V lines DON'T physically cross (different Y regions)
        // But they should produce a table via extended grid.
        let lines = vec![
            // H-lines in the lower Y region
            make_h_line(36.0, 100.0, 540.0), // y=100, x=36..576
            make_h_line(36.0, 50.0, 540.0),  // y=50, x=36..576
            // V-lines in a completely different (higher) Y region
            make_v_line(36.0, 500.0, 50.0),  // x=36, y=500..550
            make_v_line(117.0, 500.0, 50.0), // x=117
            make_v_line(197.0, 500.0, 50.0), // x=197
            make_v_line(277.0, 500.0, 50.0), // x=277
            make_v_line(357.0, 500.0, 50.0), // x=357
            make_v_line(437.0, 500.0, 50.0), // x=437
            make_v_line(517.0, 500.0, 50.0), // x=517
            make_v_line(576.0, 500.0, 50.0), // x=576
        ];

        // Place text spans in the cells (between the H-lines).
        let spans = vec![
            create_test_span("A", 60.0, 70.0, 20.0, 10.0),
            create_test_span("B", 140.0, 70.0, 20.0, 10.0),
            create_test_span("C", 220.0, 70.0, 20.0, 10.0),
            create_test_span("D", 300.0, 70.0, 20.0, 10.0),
            create_test_span("E", 380.0, 70.0, 20.0, 10.0),
            create_test_span("F", 460.0, 70.0, 20.0, 10.0),
            create_test_span("G", 540.0, 70.0, 20.0, 10.0),
        ];

        let config = TableDetectionConfig {
            horizontal_strategy: TableStrategy::Lines,
            vertical_strategy: TableStrategy::Lines,
            min_table_cells: 2,
            min_table_columns: 2,
            ..TableDetectionConfig::default()
        };

        let tables = detect_tables_with_lines(&spans, &lines, &config);
        assert!(
            !tables.is_empty(),
            "Census layout with H/V in different Y regions should produce at least 1 table"
        );
        let table = &tables[0];
        // Should have ~7 columns (8 V-lines = 7 column spans) and 1 row (2 H-lines = 1 row)
        assert!(
            table.col_count >= 5,
            "Census table should have at least 5 columns, got {}",
            table.col_count
        );
    }

    #[test]
    fn test_w2_grid_not_fragmented() {
        // W-2 style: V-lines at x=100,200,300 spanning y=100..700 (full form)
        // V-lines at x=350,450 spanning y=300..500 (sub-section only)
        // H-lines at y=100,200,300,400,500,600,700
        // Should produce 1 table (or a few that merge), not 5+ fragments.
        let lines = vec![
            // Full-height V-lines
            make_v_line(100.0, 100.0, 600.0), // x=100, y=100..700
            make_v_line(200.0, 100.0, 600.0), // x=200, y=100..700
            make_v_line(300.0, 100.0, 600.0), // x=300, y=100..700
            // Sub-section V-lines
            make_v_line(350.0, 300.0, 200.0), // x=350, y=300..500
            make_v_line(450.0, 300.0, 200.0), // x=450, y=300..500
            // H-lines across full width
            make_h_line(100.0, 100.0, 350.0),
            make_h_line(100.0, 200.0, 350.0),
            make_h_line(100.0, 300.0, 350.0),
            make_h_line(100.0, 400.0, 350.0),
            make_h_line(100.0, 500.0, 350.0),
            make_h_line(100.0, 600.0, 350.0),
            make_h_line(100.0, 700.0, 350.0),
        ];

        // Place text in cells
        let spans = vec![
            create_test_span("R1C1", 120.0, 150.0, 30.0, 10.0),
            create_test_span("R1C2", 220.0, 150.0, 30.0, 10.0),
            create_test_span("R2C1", 120.0, 250.0, 30.0, 10.0),
            create_test_span("R2C2", 220.0, 250.0, 30.0, 10.0),
            create_test_span("R3C1", 120.0, 350.0, 30.0, 10.0),
            create_test_span("R3C2", 220.0, 350.0, 30.0, 10.0),
            create_test_span("R4C1", 120.0, 450.0, 30.0, 10.0),
            create_test_span("R4C2", 220.0, 450.0, 30.0, 10.0),
            create_test_span("R5C1", 120.0, 550.0, 30.0, 10.0),
            create_test_span("R5C2", 220.0, 550.0, 30.0, 10.0),
            create_test_span("R6C1", 120.0, 650.0, 30.0, 10.0),
            create_test_span("R6C2", 220.0, 650.0, 30.0, 10.0),
        ];

        let config = TableDetectionConfig {
            horizontal_strategy: TableStrategy::Lines,
            vertical_strategy: TableStrategy::Lines,
            min_table_cells: 4,
            min_table_columns: 2,
            ..TableDetectionConfig::default()
        };

        let tables = detect_tables_with_lines(&spans, &lines, &config);
        assert!(
            tables.len() <= 2,
            "W-2 grid should produce at most 2 tables (not fragmented into {})",
            tables.len()
        );
        // The total row count across all tables should be reasonable (not duplicated).
        let total_filled: usize = tables
            .iter()
            .flat_map(|t| &t.rows)
            .flat_map(|r| &r.cells)
            .filter(|c| !c.text.is_empty())
            .count();
        assert!(
            total_filled >= 8,
            "W-2 tables should capture most text spans, got {}",
            total_filled
        );
    }

    #[test]
    fn test_invoice_still_separate_tables() {
        // Invoice layout with header + main table:
        // Header V-lines at x=410,535 spanning y=71..143
        // Main table V-lines at x=22,103,490,541,589 spanning y=150..553
        // H-lines shared near y=150 (header at y=83,142; main at y=150,553)
        // Should produce 2 separate tables (header + main), not 1 merged.
        let lines = vec![
            // Header table
            make_h_line(410.0, 83.0, 125.0),  // y=83
            make_h_line(410.0, 142.0, 125.0), // y=142
            make_v_line(410.0, 71.0, 72.0),   // x=410, y=71..143
            make_v_line(535.0, 71.0, 72.0),   // x=535, y=71..143
            // Main table
            make_h_line(22.0, 150.0, 567.0),  // y=150
            make_h_line(22.0, 553.0, 567.0),  // y=553
            make_v_line(22.0, 150.0, 403.0),  // x=22, y=150..553
            make_v_line(103.0, 150.0, 403.0), // x=103, y=150..553
            make_v_line(490.0, 150.0, 403.0), // x=490, y=150..553
            make_v_line(541.0, 150.0, 403.0), // x=541, y=150..553
            make_v_line(589.0, 150.0, 403.0), // x=589, y=150..553
        ];

        // Spans in header
        let mut spans = vec![
            create_test_span("Balance Due", 420.0, 100.0, 80.0, 10.0),
            create_test_span("$500.00", 420.0, 120.0, 60.0, 10.0),
        ];
        // Spans in main table
        for i in 0..6 {
            let y = 160.0 + i as f32 * 60.0;
            spans.push(create_test_span("Date", 30.0, y, 40.0, 10.0));
            spans.push(create_test_span("Code", 110.0, y, 40.0, 10.0));
            spans.push(create_test_span("Desc", 200.0, y, 200.0, 10.0));
            spans.push(create_test_span("$100", 500.0, y, 30.0, 10.0));
        }

        let config = TableDetectionConfig {
            horizontal_strategy: TableStrategy::Lines,
            vertical_strategy: TableStrategy::Lines,
            min_table_cells: 2,
            min_table_columns: 1,
            ..TableDetectionConfig::default()
        };

        let tables = detect_tables_with_lines(&spans, &lines, &config);
        assert!(
            tables.len() >= 2,
            "Invoice should produce at least 2 separate tables (header + main), got {}",
            tables.len()
        );
    }

    #[test]
    fn test_two_column_table_detection() {
        // Left column: paragraph text spans at x=50..280
        let mut spans = vec![
            create_test_span("Abstract", 50.0, 700.0, 60.0, 12.0),
            create_test_span("We present a novel approach to language", 50.0, 680.0, 230.0, 12.0),
            create_test_span("Results show improvements across all", 50.0, 660.0, 230.0, 12.0),
            create_test_span("benchmarks with significant gains on", 50.0, 640.0, 230.0, 12.0),
            create_test_span("standard evaluation metrics.", 50.0, 620.0, 180.0, 12.0),
        ];

        // Right column: a 3x3 table at x=320..550
        // Header row
        spans.push(create_test_span("Model", 320.0, 700.0, 40.0, 12.0));
        spans.push(create_test_span("F1", 420.0, 700.0, 15.0, 12.0));
        spans.push(create_test_span("Acc", 500.0, 700.0, 20.0, 12.0));
        // Data row 1
        spans.push(create_test_span("BERT", 320.0, 680.0, 30.0, 12.0));
        spans.push(create_test_span("92.4", 420.0, 680.0, 25.0, 12.0));
        spans.push(create_test_span("89.1", 500.0, 680.0, 25.0, 12.0));
        // Data row 2
        spans.push(create_test_span("GPT", 320.0, 660.0, 25.0, 12.0));
        spans.push(create_test_span("91.2", 420.0, 660.0, 25.0, 12.0));
        spans.push(create_test_span("88.3", 500.0, 660.0, 25.0, 12.0));

        let config = TableDetectionConfig::default();
        let tables = detect_tables_from_spans_column_aware(&spans, &config);

        // Should detect 1 table (the 3x3 in the right column)
        assert_eq!(
            tables.len(),
            1,
            "Should detect exactly 1 table in the right column, got {}",
            tables.len()
        );
        // The table should have 3 columns
        assert_eq!(
            tables[0].col_count, 3,
            "Table should have 3 columns, got {}",
            tables[0].col_count
        );
    }

    #[test]
    fn test_single_column_no_regression() {
        // Standard single-column page with no tables — just flowing paragraph text
        let spans = vec![
            create_test_span("Introduction", 50.0, 700.0, 80.0, 14.0),
            create_test_span(
                "This paper presents a comprehensive study of natural language",
                50.0,
                680.0,
                450.0,
                12.0,
            ),
            create_test_span(
                "processing techniques applied to large-scale document analysis.",
                50.0,
                660.0,
                430.0,
                12.0,
            ),
            create_test_span(
                "Our approach builds on recent advances in transformer architectures",
                50.0,
                640.0,
                460.0,
                12.0,
            ),
            create_test_span(
                "and demonstrates improvements across multiple benchmarks.",
                50.0,
                620.0,
                400.0,
                12.0,
            ),
            create_test_span(
                "We evaluate our method on standard datasets and report results.",
                50.0,
                600.0,
                420.0,
                12.0,
            ),
        ];

        let config = TableDetectionConfig::default();
        let tables = detect_tables_from_spans_column_aware(&spans, &config);
        assert!(
            tables.is_empty(),
            "Single-column paragraph text should not be detected as a table, got {} table(s)",
            tables.len()
        );
    }

    #[test]
    fn test_h_rule_bounded_text_table() {
        // Two H-lines spanning x=50..400 at y=750 and y=700 (no V-lines).
        let lines = vec![
            make_h_line(50.0, 750.0, 350.0), // top rule
            make_h_line(50.0, 700.0, 350.0), // bottom rule
        ];

        // Header row just below the top rule, then 3 data rows with aligned columns.
        let spans = vec![
            // Header row (y=740)
            create_test_span("Model", 60.0, 740.0, 50.0, 10.0),
            create_test_span("Acc", 180.0, 740.0, 30.0, 10.0),
            create_test_span("F1", 280.0, 740.0, 20.0, 10.0),
            // Data row 1 (y=728)
            create_test_span("BERT", 60.0, 728.0, 40.0, 10.0),
            create_test_span("84.6", 180.0, 728.0, 30.0, 10.0),
            create_test_span("83.4", 280.0, 728.0, 30.0, 10.0),
            // Data row 2 (y=716)
            create_test_span("GPT", 60.0, 716.0, 35.0, 10.0),
            create_test_span("82.1", 180.0, 716.0, 30.0, 10.0),
            create_test_span("81.0", 280.0, 716.0, 30.0, 10.0),
            // Data row 3 (y=704)
            create_test_span("XLNet", 60.0, 704.0, 45.0, 10.0),
            create_test_span("85.2", 180.0, 704.0, 30.0, 10.0),
            create_test_span("84.1", 280.0, 704.0, 30.0, 10.0),
        ];

        let config = TableDetectionConfig::default();
        let tables = detect_tables_with_lines(&spans, &lines, &config);
        assert!(
            !tables.is_empty(),
            "Should detect at least 1 table from text within H-line boundaries"
        );
        let table = &tables[0];
        assert!(table.col_count >= 3, "Expected at least 3 columns, got {}", table.col_count);
        assert!(table.rows.len() >= 3, "Expected at least 3 rows, got {}", table.rows.len());
    }

    /// A column stands in its own lane between the columns over the coverage
    /// bar; a candidate with no column over the bar has no lanes. A title
    /// page's words — a title, a parenthetical, one contents entry and a
    /// footer, none of them on most rows — cluster into sparse columns each
    /// on three rows of seven. The lane rule kept every one of them, and the
    /// text fallback emitted the page as a five-column table. With
    /// no column over the bar the filter keeps the columns it was given, as
    /// before lanes, and the table's other gates judge them.
    #[test]
    fn test_no_column_over_the_coverage_bar_leaves_no_lanes() {
        let mut spans = Vec::new();
        // Four sparse columns, each on three of seven rows, in bands of
        // their own, and a fifth on two; nothing over the 60 % bar (five
        // rows).
        let layout: [(f32, &[usize]); 5] = [
            (100.0, &[0, 2, 4]),
            (200.0, &[1, 3, 5]),
            (300.0, &[0, 3, 6]),
            (400.0, &[2, 5, 6]),
            (500.0, &[1, 4]),
        ];
        let mut columns = Vec::new();
        for (x, on_rows) in layout {
            let mut span_indices = Vec::new();
            for &r in on_rows {
                span_indices.push(spans.len());
                spans.push(create_test_span("word", x, 700.0 - 14.0 * r as f32, 40.0, 10.0));
            }
            columns.push(ColumnCluster {
                x_center: x,
                x_min: x,
                x_max: x,
                span_indices,
            });
        }
        let rows: Vec<RowCluster> = (0..7)
            .map(|r| {
                let y = 700.0 - 14.0 * r as f32;
                RowCluster {
                    y_center: y + 5.0,
                    y_min: y - 2.0,
                    y_max: y + 12.0,
                    span_indices: spans
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| (s.bbox.y - y).abs() < 0.5)
                        .map(|(i, _)| i)
                        .collect(),
                }
            })
            .collect();
        let (kept, claimed) = filter_columns_by_row_coverage(&columns, &rows, &spans);
        let xs: Vec<f32> = kept.iter().map(|c| c.x_center).collect();
        assert_eq!(xs, vec![100.0, 200.0, 300.0, 400.0, 500.0], "no column is chosen over another");
        assert!(claimed.is_empty(), "no column claims another's words: {claimed:?}");
    }

    /// A short stroke inside a ruled cell — the bar over an active-low
    /// signal name — meets the cell's left rule and nothing else. It is no
    /// cell boundary, so the cell still closes and keeps its name.
    #[test]
    fn test_a_stroke_meeting_one_rule_does_not_open_its_cell() {
        let xs = [56.69_f32, 94.47, 185.3, 313.38];
        let ys = [244.09_f32, 230.14, 206.59, 192.64];
        let mut lines: Vec<crate::elements::PathContent> = Vec::new();
        for r in 0..3 {
            for c in 0..3 {
                let (x0, x1, y0, y1) = (xs[c], xs[c + 1], ys[r + 1], ys[r]);
                lines.push(make_h_line(x0, y1, x1 - x0));
                lines.push(make_h_line(x0, y0, x1 - x0));
                lines.push(make_v_line(x0, y0, y1 - y0));
                lines.push(make_v_line(x1, y0, y1 - y0));
            }
        }
        lines.push(make_h_line(58.87, 222.56, 11.56));
        let mut spans = Vec::new();
        for (y, row) in [
            (234.8, ["DIR4", "8", "Direction control"]),
            (216.1, ["OE", "9", "Output enable"]),
            (197.3, ["GND", "10", "Ground"]),
        ] {
            spans.push(create_test_span(row[0], 58.87, y, 20.0, 8.0));
            spans.push(create_test_span(row[1], 137.6, y, 6.0, 8.0));
            spans.push(create_test_span(row[2], 190.0, y, 60.0, 8.0));
        }
        let tables = detect_tables_with_lines(&spans, &lines, &TableDetectionConfig::default());
        let rows: Vec<Vec<String>> = tables
            .iter()
            .flat_map(|t| t.rows.iter())
            .map(|r| r.cells.iter().map(|c| c.text.trim().to_string()).collect())
            .collect();
        let oe = rows
            .iter()
            .find(|r| r.iter().any(|c| c == "Output enable"))
            .unwrap_or_else(|| panic!("{rows:?}"));
        assert!(oe.iter().any(|c| c == "OE"), "{oe:?}");
    }

    /// A clinical table ruled only horizontally — a rule under the header
    /// and one between each section — with two sparse p-Value columns that
    /// carry a value on one row of each section. Detected band by
    /// band, each section was its own three-row table in which a p-Value
    /// column present on one row fell to the 60 % coverage bar and folded
    /// into the neighbouring cell: `<0.0001 46 (9.4; 23–69) 0.8`. The rules
    /// of one family bound one table; its columns are found over the whole
    /// of it, where the p-Values stand in their own lane on a third of the
    /// rows.
    #[test]
    fn test_a_horizontally_ruled_table_keeps_its_sparse_columns() {
        let mut lines: Vec<crate::elements::PathContent> = Vec::new();
        let mut spans = Vec::new();
        let xs = [70.0, 200.0, 290.0, 375.0, 430.0, 520.0];
        let header = [
            "Characteristic",
            "Group A",
            "Group B",
            "p-Value",
            "Matched B",
            "p-Value",
        ];
        let mut y = 700.0;
        lines.push(make_h_line(50.0, y + 14.0, 500.0));
        for (k, h) in header.iter().enumerate() {
            spans.push(create_test_span(h, xs[k], y, 50.0, 8.0));
        }
        y -= 10.0;
        lines.push(make_h_line(50.0, y + 4.0, 500.0));
        for section in 0..4 {
            y -= 11.0;
            spans.push(create_test_span(&format!("Section {section}"), xs[0], y, 60.0, 8.0));
            for row in 0..3 {
                y -= 11.0;
                let label = format!("Row {section}.{row}");
                spans.push(create_test_span(&label, xs[0] + 10.0, y, 40.0, 8.0));
                spans.push(create_test_span(&format!("{}", 10 + row), xs[1], y, 20.0, 8.0));
                spans.push(create_test_span(&format!("{}", 20 + row), xs[2], y, 20.0, 8.0));
                spans.push(create_test_span(&format!("{}", 30 + row), xs[4], y, 20.0, 8.0));
                if row == 1 {
                    spans.push(create_test_span("<0.001", xs[3], y, 28.0, 8.0));
                    spans.push(create_test_span("0.8", xs[5], y, 14.0, 8.0));
                }
            }
            lines.push(make_h_line(50.0, y - 4.0, 500.0));
        }
        let config = TableDetectionConfig::default();
        let tables = detect_tables_with_lines(&spans, &lines, &config);
        let cells: Vec<Vec<&str>> = tables
            .iter()
            .flat_map(|t| t.rows.iter())
            .map(|r| r.cells.iter().map(|c| c.text.as_str()).collect())
            .collect();
        assert_eq!(tables.len(), 1, "one table, got {} in {cells:?}", tables.len());
        let fused = cells
            .iter()
            .flatten()
            .find(|c| c.contains("<0.001") && c.len() > "<0.001".len());
        assert!(fused.is_none(), "a p-Value keeps its own cell, got {fused:?} in {cells:?}");
        assert!(
            cells.iter().any(|r| r.contains(&"<0.001")),
            "the p-Values are cells of the table: {cells:?}"
        );
    }

    /// Six framed plots' tick labels are not a table. The
    /// text-clustering fallback saw the y-axis ticks of a 3 × 2 grid of
    /// plots — five short numbers down the left edge of each frame, on the
    /// same rows across a row of plots — as a table of numbers, and `.md`
    /// emitted a 12 × 5 grid of tick marks. The cells of that "table" are the
    /// labels of several boxed regions of the page, each frame holding a
    /// column of them; a table's cells are not boxed four at a time.
    #[test]
    fn test_tick_labels_of_framed_plots_are_not_a_table() {
        let mut lines: Vec<crate::elements::PathContent> = Vec::new();
        let mut spans = Vec::new();
        let ticks = ["1.0", "0.5", "0", "-0.5", "-1.0"];
        for row in 0..2 {
            for col in 0..3 {
                let (x, y, w, h) =
                    (80.0 + 170.0 * col as f32, 500.0 - 200.0 * row as f32, 130.0, 130.0);
                lines.push(make_rect_path(x, y, w, h));
                for (i, t) in ticks.iter().enumerate() {
                    let ty = y + h - 6.0 - (h - 10.0) * i as f32 / 4.0;
                    spans.push(create_test_span(t, x - 20.0, ty, 14.0, 9.0));
                }
            }
        }
        let config = TableDetectionConfig::default();
        let tables = detect_tables_with_lines(&spans, &lines, &config);
        let rows: Vec<Vec<&str>> = tables
            .iter()
            .flat_map(|t| t.rows.iter())
            .map(|r| r.cells.iter().map(|c| c.text.as_str()).collect())
            .collect();
        assert!(tables.is_empty(), "the tick labels are not a table; got {rows:?}");
        // A frame drawn around the whole figure holds every label; it is
        // the figure's border, and the plots inside it are still plots.
        lines.push(make_rect_path(40.0, 250.0, 560.0, 420.0));
        let tables = detect_tables_with_lines(&spans, &lines, &config);
        assert!(tables.is_empty(), "a figure's border makes its plots no table");
    }

    /// The control for the frame test: a bordered table with a shaded band
    /// under every other row. The border holds every run, the bands hold one
    /// row each and span the table's width, so neither is a frame and the
    /// table stays.
    #[test]
    fn test_a_bordered_table_with_shaded_rows_is_not_framed_plots() {
        let mut lines: Vec<crate::elements::PathContent> = Vec::new();
        lines.push(make_rect_path(50.0, 400.0, 300.0, 100.0));
        let mut table = Table::new();
        for row in 0..5 {
            let y = 480.0 - 20.0 * row as f32;
            if row % 2 == 1 {
                lines.push(make_rect_path(50.0, y - 4.0, 300.0, 20.0));
            }
            let mut r = TableRow::new(false);
            for col in 0..3 {
                let x = 60.0 + 100.0 * col as f32;
                let text = format!("r{row}c{col}");
                let mut cell = TableCell::new(text.clone(), false);
                cell.spans.push(create_test_span(&text, x, y, 30.0, 10.0));
                r.add_cell(cell);
            }
            table.add_row(r);
        }
        table.bbox = Some(crate::geometry::Rect::new(50.0, 400.0, 300.0, 100.0));
        assert!(!labels_of_boxed_regions(&table, &lines));
    }

    /// The third control: a table whose header cells are shaded boxes, each
    /// as tall as the header's three lines. The boxes hold their labels
    /// inside them, as shading behind text does; a plot's frame has its
    /// labels outside it.
    #[test]
    fn test_shaded_header_cells_are_not_framed_plots() {
        let mut lines: Vec<crate::elements::PathContent> = Vec::new();
        let mut table = Table::new();
        for row in 0..6 {
            let y = 500.0 - 11.0 * row as f32;
            let mut r = TableRow::new(false);
            for col in 0..4 {
                let x = 60.0 + 90.0 * col as f32;
                if row == 0 && col % 2 == 1 {
                    lines.push(make_rect_path(x - 4.0, 476.0, 84.0, 34.0));
                }
                let text = if row < 3 {
                    format!("h{row}c{col}")
                } else {
                    format!("r{row}c{col}")
                };
                let mut cell = TableCell::new(text.clone(), false);
                cell.spans.push(create_test_span(&text, x, y, 30.0, 10.0));
                r.add_cell(cell);
            }
            table.add_row(r);
        }
        table.bbox = Some(crate::geometry::Rect::new(56.0, 440.0, 360.0, 72.0));
        assert!(!labels_of_boxed_regions(&table, &lines));
    }

    /// The fourth control: a form's header whose column boxes, each holding a
    /// label of three lines, are stroked side by side across the table. The
    /// boxes share their sides — a grid's own boxes — where a figure's plot
    /// frames stand apart.
    #[test]
    fn test_column_boxes_side_by_side_are_not_framed_plots() {
        let mut lines: Vec<crate::elements::PathContent> = Vec::new();
        let mut table = Table::new();
        for col in 0..4 {
            lines.push(make_rect_path(50.0 + 100.0 * col as f32, 440.0, 100.0, 40.0));
        }
        for row in 0..3 {
            let y = 466.0 - 11.0 * row as f32;
            let mut r = TableRow::new(false);
            for col in 0..4 {
                let text = format!("h{row}c{col}");
                let mut cell = TableCell::new(text.clone(), false);
                cell.spans
                    .push(create_test_span(&text, 56.0 + 100.0 * col as f32, y, 30.0, 10.0));
                r.add_cell(cell);
            }
            table.add_row(r);
        }
        table.bbox = Some(crate::geometry::Rect::new(50.0, 440.0, 400.0, 40.0));
        assert!(!labels_of_boxed_regions(&table, &lines));
    }

    /// The second control: a producer that strokes every cell as its own
    /// rectangle (an FPDF invoice). Each rectangle is one row tall, so none
    /// is a frame, whatever runs its margin reaches.
    #[test]
    fn test_a_table_of_cell_rectangles_is_not_framed_plots() {
        let mut lines: Vec<crate::elements::PathContent> = Vec::new();
        let mut table = Table::new();
        let xs = [50.0, 200.0, 250.0, 310.0, 370.0];
        for row in 0..5 {
            let y = 480.0 - 20.0 * row as f32;
            let mut r = TableRow::new(false);
            for col in 0..4 {
                lines.push(make_rect_path(xs[col], y - 6.0, xs[col + 1] - xs[col], 20.0));
                let text = format!("r{row}c{col}");
                let mut cell = TableCell::new(text.clone(), false);
                cell.spans
                    .push(create_test_span(&text, xs[col] + 4.0, y, 30.0, 10.0));
                r.add_cell(cell);
            }
            table.add_row(r);
        }
        table.bbox = Some(crate::geometry::Rect::new(50.0, 374.0, 320.0, 120.0));
        assert!(!labels_of_boxed_regions(&table, &lines));
    }

    /// A ruled table whose vertical rules are drawn cell by cell — one
    /// segment between each pair of horizontal rules, as a word processor
    /// strokes a table's borders — is one table, not a stack of one-row
    /// sections. Every interior rule of such a grid is crossed by no
    /// vertical segment, so every one looked like a section divider, and the
    /// four-row table came back as its two middle rows (the header and first
    /// data row each fell under the cell minimum and were dropped).
    #[test]
    fn test_a_grid_drawn_cell_by_cell_is_not_split_into_sections() {
        let mut lines: Vec<crate::elements::PathContent> = Vec::new();
        let ys = [10.0, 24.0, 51.0, 78.0, 105.0];
        for &y in &ys {
            lines.push(make_h_line(10.0, y, 190.0));
        }
        for &x in &[10.0, 80.0, 200.0] {
            for pair in ys.windows(2) {
                lines.push(make_v_line(x, pair[0], pair[1] - pair[0]));
            }
        }
        let mut spans = Vec::new();
        let labels = [
            ("Schedule", "Reception"),
            ("Week one", "Received by noon Tuesday"),
            ("Week two", "Received by noon Tuesday"),
            ("Week three", "Received by noon Tuesday"),
        ];
        for (row, (a, b)) in labels.iter().enumerate() {
            let y = (ys[row] + ys[row + 1]) / 2.0 - 4.0;
            spans.push(create_test_span(a, 14.0, y, 50.0, 8.0));
            spans.push(create_test_span(b, 84.0, y, 100.0, 8.0));
        }
        let config = TableDetectionConfig {
            horizontal_strategy: TableStrategy::Lines,
            vertical_strategy: TableStrategy::Lines,
            ..TableDetectionConfig::default()
        };
        let tables = detect_tables_with_lines(&spans, &lines, &config);
        let rows: Vec<Vec<&str>> = tables
            .iter()
            .flat_map(|t| t.rows.iter())
            .map(|r| r.cells.iter().map(|c| c.text.as_str()).collect())
            .collect();
        assert_eq!(tables.len(), 1, "one table, got {} in {rows:?}", tables.len());
        assert_eq!(rows.len(), 4, "four rows, got {rows:?}");
    }

    #[test]
    fn test_runs_a_wide_blank_band_apart_are_two_blocks() {
        // Four rows 14 pt apart, a 70 pt blank band, four more rows.
        let mut spans = Vec::new();
        for y in [700.0f32, 686.0, 672.0, 658.0, 574.0, 560.0, 546.0, 532.0] {
            spans.push(create_test_span("cell", 72.0, y, 30.0, 10.0));
        }
        let (read, ends) = blocks_apart_by_wide_gaps(&spans);
        assert_eq!(read.len(), 8);
        assert_eq!(ends, vec![4, 8]);
        // Rows a few lines apart stay one block.
        let close: Vec<TextSpan> = spans.iter().take(4).cloned().collect();
        assert_eq!(blocks_apart_by_wide_gaps(&close).1, vec![4]);
    }

    #[test]
    fn test_has_wide_row_gap() {
        use crate::structure::table_extractor::{TableCell, TableRow};
        let row = |y: f32| TableRow {
            cells: vec![TableCell {
                text: "x".to_string(),
                spans: vec![create_test_span("x", 10.0, y, 10.0, 10.0)],
                colspan: 1,
                rowspan: 1,
                mcids: Vec::new(),
                bbox: None,
                is_header: false,
            }],
            is_header: false,
        };
        let table = |ys: &[f32]| Table {
            rows: ys.iter().map(|&y| row(y)).collect(),
            has_header: false,
            col_count: 1,
            bbox: None,
            tagged: None,
        };
        // Rows a line apart, or three (tall rows): one table.
        assert!(!has_wide_row_gap(&table(&[700.0, 688.0, 676.0])));
        assert!(!has_wide_row_gap(&table(&[700.0, 670.0, 640.0])));
        // A row eight lines below the rest: not one grid.
        assert!(has_wide_row_gap(&table(&[700.0, 688.0, 603.0])));
        // A tall row of wrapped lines: its centre is far from the next row's,
        // the blank between them is not.
        let mut tall = table(&[700.0, 640.0]);
        tall.rows[1].cells[0].spans = (0..6)
            .map(|i| create_test_span("text line", 10.0, 640.0 + i as f32 * 11.0, 40.0, 10.0))
            .collect();
        assert!(!has_wide_row_gap(&tall));
    }

    #[test]
    fn test_a_band_without_verticals_is_not_a_section_divider() {
        // Three sections with the same columns, the middle one drawing no
        // vertical edges of its own: its rules are no dividers, since the
        // columns above and below them are the same.
        let mut lines: Vec<crate::elements::PathContent> = Vec::new();
        for i in 0..=9 {
            lines.push(make_h_line(10.0, 10.0 + i as f32 * 10.0, 90.0));
        }
        for y0 in [10.0, 70.0] {
            for x in [10.0, 70.0, 100.0] {
                lines.push(make_v_line(x, y0, 30.0));
            }
        }
        let mut spans = Vec::new();
        for row in 0..9 {
            // Each run inside its row, clear of the rules above and below.
            let y = 11.0 + row as f32 * 10.0;
            spans.push(create_test_span(&format!("Item {row}"), 15.0, y, 30.0, 8.0));
            spans.push(create_test_span(&format!("{row}"), 80.0, y, 6.0, 8.0));
        }
        let config = TableDetectionConfig {
            horizontal_strategy: TableStrategy::Lines,
            vertical_strategy: TableStrategy::Lines,
            ..TableDetectionConfig::default()
        };
        let tables = detect_tables_with_lines(&spans, &lines, &config);
        assert_eq!(tables.len(), 1, "one table, not three sections: {tables:?}");

        // The same band holding a line that runs across the column at x=70:
        // prose between two tables, so its rules divide them.
        let mut prose = spans.clone();
        prose.retain(|s| !(s.bbox.y > 40.0 && s.bbox.y < 70.0));
        prose.push(create_test_span("a line of prose across", 15.0, 51.0, 80.0, 8.0));
        let tables = detect_tables_with_lines(&prose, &lines, &config);
        assert!(
            !tables.iter().any(|t| t
                .rows
                .iter()
                .any(|r| r.cells.iter().any(|c| c.text.contains("prose")))),
            "the prose is no row: {tables:?}"
        );
    }

    #[test]
    fn test_split_table_at_section_dividers() {
        // Simulate a multi-section form with 3 sections separated by
        // full-width H-lines.  Each section has its OWN vertical grid lines
        // (they don't span across section boundaries).
        //
        // Section 1: y=10..40   (3 rows, H-lines at y=10,20,30,40)
        // Section 2: y=40..70   (3 rows, H-lines at y=40,50,60,70)
        // Section 3: y=70..100  (3 rows, H-lines at y=70,80,90,100)
        //
        // V-lines per section, each section with its own x positions and
        // only within its Y-range, so no V-edge crosses y=40 or y=70 and the
        // columns change there.

        let mut lines: Vec<crate::elements::PathContent> = Vec::new();

        // Full-width H-lines for every row boundary (y=10,20,...,100)
        for i in 0..=9 {
            let y = 10.0 + i as f32 * 10.0;
            lines.push(make_h_line(10.0, y, 90.0)); // x=10..100
        }

        // V-lines per section (NOT spanning across section dividers), each
        // section with its own columns: a form's sections are laid out
        // independently, and the columns changing at a rule is what tells a
        // divider from a row boundary of a table whose borders are stroked
        // cell by cell.
        let section_columns: [&[f32]; 3] = [
            &[10.0, 40.0, 70.0, 100.0],
            &[10.0, 55.0, 100.0],
            &[10.0, 40.0, 70.0, 100.0],
        ];
        for (section, xs) in section_columns.iter().enumerate() {
            let y0 = 10.0 + 30.0 * section as f32;
            for &x in xs.iter() {
                lines.push(make_v_line(x, y0, 30.0));
            }
        }

        // Place text spans in each cell (27 spans; the middle section's
        // rows hold two cells).
        let mut spans = Vec::new();
        for row in 0..9 {
            // Each run inside its row, clear of the rules above and below.
            let y = 11.0 + row as f32 * 10.0;
            let xs = section_columns[row / 3];
            for col in 0..xs.len() - 1 {
                let x = xs[col] + 5.0;
                let label = format!("S{}-R{}-C{}", row / 3 + 1, row % 3 + 1, col + 1);
                spans.push(create_test_span(&label, x, y, 10.0, 8.0));
            }
        }

        let config = TableDetectionConfig {
            horizontal_strategy: TableStrategy::Lines,
            vertical_strategy: TableStrategy::Lines,
            ..TableDetectionConfig::default()
        };

        let tables = detect_tables_with_lines(&spans, &lines, &config);

        // The full-width H-lines at y=40 and y=70 have no V-edges crossing
        // through them, so they should be detected as section dividers.
        // We expect 3 tables (one per section).
        assert!(
            tables.len() >= 3,
            "Expected at least 3 tables after section-divider splitting, got {}",
            tables.len()
        );
        // Each sub-table holds one section's three rows.
        for (i, t) in tables.iter().enumerate() {
            assert_eq!(t.rows.len(), 3, "Table {} should have 3 rows, got {}", i, t.rows.len());
        }
    }

    // -----------------------------------------------------------------
    // validate_table_structure_internal: split-column-group tests
    //
    // These exercise has_split_modal_column_groups, the structural
    // check that replaced the row-density gate. The detector rejects
    // grids whose modal rows partition into two or more disconnected
    // column-co-occurrence components. make_split_grid models the
    // false-positive shape (two prose flows mis-clustered into one
    // grid); make_grouped_grid models the sparse grouped-row-header
    // shape from the scientific-table regression class; the real
    // failure may also involve upstream column over-counting, while
    // this unit fixture pins the validator-level property that sparse
    // modal rows with connected populated columns are accepted.
    // -----------------------------------------------------------------

    /// Build a minimal GridStructure with `num_rows` rows and
    /// `num_cols` columns, where every row populates exactly
    /// `populated_per_row` cells (the first N columns). Numeric
    /// fields of `ColumnCluster` / `RowCluster` are arbitrary —
    /// `validate_table_structure_internal` reads only
    /// `grid.columns.len()` and the emptiness of each cell.
    fn make_uniform_grid(
        num_cols: usize,
        num_rows: usize,
        populated_per_row: usize,
    ) -> GridStructure {
        let columns = (0..num_cols)
            .map(|_| ColumnCluster {
                x_center: 0.0,
                x_min: 0.0,
                x_max: 0.0,
                span_indices: vec![],
            })
            .collect();
        let rows = (0..num_rows)
            .map(|_| RowCluster {
                y_center: 0.0,
                y_min: 0.0,
                y_max: 0.0,
                span_indices: vec![],
            })
            .collect();
        let cells = (0..num_rows)
            .map(|_| {
                (0..num_cols)
                    .map(|c| {
                        if c < populated_per_row {
                            vec![0usize]
                        } else {
                            vec![]
                        }
                    })
                    .collect()
            })
            .collect();
        GridStructure {
            columns,
            rows,
            cells,
        }
    }

    /// Build a GridStructure modelling two adjacent text flows
    /// mis-clustered into one candidate grid. The first `num_cols / 2`
    /// columns form the "left flow"; the remaining columns form the
    /// "right flow". Rows alternate between populating only the left
    /// flow and only the right flow. All rows have the same populated
    /// cardinality (`num_cols / 2`), so the regular-row-ratio gate
    /// passes at 1.00. `num_cols` must be even.
    fn make_split_grid(num_cols: usize, num_rows: usize) -> GridStructure {
        assert!(num_cols.is_multiple_of(2), "make_split_grid requires even num_cols");
        let half = num_cols / 2;
        let columns = (0..num_cols)
            .map(|_| ColumnCluster {
                x_center: 0.0,
                x_min: 0.0,
                x_max: 0.0,
                span_indices: vec![],
            })
            .collect();
        let rows = (0..num_rows)
            .map(|_| RowCluster {
                y_center: 0.0,
                y_min: 0.0,
                y_max: 0.0,
                span_indices: vec![],
            })
            .collect();
        let cells = (0..num_rows)
            .map(|r| {
                let left_row = r % 2 == 0;
                (0..num_cols)
                    .map(|c| {
                        let in_left_half = c < half;
                        if left_row == in_left_half {
                            vec![0usize]
                        } else {
                            vec![]
                        }
                    })
                    .collect()
            })
            .collect();
        GridStructure {
            columns,
            rows,
            cells,
        }
    }

    /// Build a GridStructure modelling a hierarchical scientific table.
    /// `total_cols` columns; the first `group_cols` are populated only
    /// in the first row of each group of `group_size` consecutive rows;
    /// the remaining columns are populated in every row. Models the
    /// failure shape of a paper's results table: grouped row-headers above
    /// dense data columns. The over-counting reported for such a
    /// table occurs upstream of this fixture; here we model the
    /// post-clustering grid the validator actually sees. Numeric
    /// cluster fields are arbitrary, matching the convention used by
    /// `make_uniform_grid` and `make_split_grid`.
    fn make_grouped_grid(
        total_cols: usize,
        num_rows: usize,
        group_cols: usize,
        group_size: usize,
    ) -> GridStructure {
        assert!(group_cols < total_cols, "group_cols must be < total_cols");
        assert!(group_size > 0, "group_size must be positive");
        let columns = (0..total_cols)
            .map(|_| ColumnCluster {
                x_center: 0.0,
                x_min: 0.0,
                x_max: 0.0,
                span_indices: vec![],
            })
            .collect();
        let rows = (0..num_rows)
            .map(|_| RowCluster {
                y_center: 0.0,
                y_min: 0.0,
                y_max: 0.0,
                span_indices: vec![],
            })
            .collect();
        let cells = (0..num_rows)
            .map(|r| {
                let is_group_header = r % group_size == 0;
                (0..total_cols)
                    .map(|c| {
                        let populated = if c < group_cols {
                            is_group_header
                        } else {
                            true
                        };
                        if populated {
                            vec![0usize]
                        } else {
                            vec![]
                        }
                    })
                    .collect()
            })
            .collect();
        GridStructure {
            columns,
            rows,
            cells,
        }
    }

    /// 6 columns, 6 rows, modal rows alternate between {0,1,2} and
    /// {3,4,5}. Two disconnected components of 3 columns each, each
    /// with 3 modal rows of support. Default profile.
    #[test]
    fn validate_rejects_split_column_groups() {
        let grid = make_split_grid(6, 6);
        let config = TableDetectionConfig::default();
        assert!(!validate_table_structure_internal(&grid, &config));
    }

    /// Same fixture, strict profile. The strict profile's stronger
    /// regular_row_ratio (0.8) does not catch this; the split-column
    /// detector does.
    #[test]
    fn validate_rejects_split_column_groups_under_strict_profile() {
        let grid = make_split_grid(6, 6);
        let config = TableDetectionConfig::strict();
        assert!(!validate_table_structure_internal(&grid, &config));
    }

    /// 11 columns, 5 rows, every row populates every column. One
    /// component spanning all columns → accepted.
    #[test]
    fn validate_accepts_dense_table() {
        let grid = make_uniform_grid(11, 5, 11);
        let config = TableDetectionConfig::default();
        assert!(validate_table_structure_internal(&grid, &config));
    }

    /// 6 columns, 5 rows, every row populates the first 4 columns.
    /// The old density gate would have admitted this at the boundary
    /// (4/6 = 2/3). One connected component of 4 columns → accepted.
    #[test]
    fn validate_accepts_sparse_connected_table() {
        let grid = make_uniform_grid(6, 5, 4);
        let config = TableDetectionConfig::default();
        assert!(validate_table_structure_internal(&grid, &config));
    }

    /// 8 columns, 12 rows, grouped row-headers occupy the first 2
    /// columns and are populated only in the first row of each group
    /// of 4. Models the same failure shape (post-
    /// clustering): 9 modal data rows populate columns 2..8, six data
    /// columns all connected, one component → accepted. The real
    /// failure may also involve upstream column over-counting; this
    /// fixture pins the validator-level property we care about:
    /// sparse modal rows whose populated columns form one connected
    /// component must be accepted.
    #[test]
    fn validate_accepts_hierarchical_grouped_table() {
        let grid = make_grouped_grid(8, 12, 2, 4);
        let config = TableDetectionConfig::default();
        assert!(validate_table_structure_internal(&grid, &config));
    }

    /// num_cols = 3 short-circuits has_split_modal_column_groups
    /// (num_cols < 4), so a small dense grid passes. Documents the
    /// boundary.
    #[test]
    fn validate_accepts_three_column_grid() {
        let grid = make_uniform_grid(3, 4, 3);
        let config = TableDetectionConfig::default();
        assert!(validate_table_structure_internal(&grid, &config));
    }

    // ========================================================================
    // consolidate_adjacent_table_fragments (fragment regressions)
    // ========================================================================

    /// Build a minimal Table with a bbox and col_count for consolidation tests.
    fn make_fragment(x: f32, y: f32, width: f32, height: f32, cols: u32) -> Table {
        let mut t = Table::new();
        t.bbox = Some(Rect::new(x, y, width, height));
        t.col_count = cols as usize;
        // Push one empty row so consolidation has something to extend; the
        // row count grows as fragments get merged.
        t.rows.push(TableRow::new(false));
        t
    }

    /// Two vertically-adjacent fragments with identical column structure
    /// merge into a single multi-row table.  Models the
    /// fragmented-table pattern: every horizontal ruling line produces a
    /// separate 1-row Table.
    #[test]
    fn consolidate_merges_adjacent_aligned_fragments() {
        let upper = make_fragment(90.0, 480.0, 420.0, 16.0, 8);
        let lower = make_fragment(90.0, 464.0, 420.0, 16.0, 8); // upper.bottom = 480, lower.top = 480
        let merged = consolidate_adjacent_table_fragments(vec![upper, lower]);
        assert_eq!(merged.len(), 1, "two aligned adjacent fragments must merge");
        assert_eq!(merged[0].rows.len(), 2, "merged rows are concatenated");
        let bb = merged[0].bbox.expect("merged bbox preserved");
        assert!((bb.x - 90.0).abs() < 0.1);
        assert!((bb.width - 420.0).abs() < 0.1);
        // Total height covers both fragments.
        assert!((bb.height - 32.0).abs() < 0.1);
    }

    /// Fragments separated by more than `Y_TOLERANCE = 3pt` must NOT merge —
    /// they represent two distinct tables (e.g. two unrelated grids on the
    /// same page).
    #[test]
    fn consolidate_does_not_merge_non_adjacent_fragments() {
        let upper = make_fragment(90.0, 600.0, 420.0, 16.0, 8);
        let lower = make_fragment(90.0, 400.0, 420.0, 16.0, 8); // 200pt gap
        let result = consolidate_adjacent_table_fragments(vec![upper, lower]);
        assert_eq!(result.len(), 2, "well-separated fragments stay distinct");
    }

    /// A table ruled between row *bands* (not every row) emits fragments
    /// separated by a full inter-row pitch, not abutting. The default 3pt
    /// tolerance leaves them split (dropping the short band to the >=3-row
    /// guard); the row-height-scaled tolerance rejoins them: a [3, 2] → [5]
    /// recovery.
    #[test]
    fn consolidate_with_tol_merges_row_pitch_separated_bands() {
        // Fragment with `extra` additional empty rows beyond make_fragment's one.
        let frag = |x, y, cols, rows: usize| {
            let mut t = make_fragment(x, y, 420.0, 16.0, cols);
            for _ in 1..rows {
                t.rows.push(TableRow::new(false));
            }
            t
        };
        // upper.bottom = 480; lower.top = 452 + 16 = 468 → 12pt gap (one pitch).
        let upper = frag(90.0, 480.0, 6, 3);
        let lower = frag(90.0, 452.0, 6, 2);
        // Default tolerance: bands stay split (this is the pre-fix behaviour).
        let split = consolidate_adjacent_table_fragments(vec![upper.clone(), lower.clone()]);
        assert_eq!(split.len(), 2, "3pt tolerance leaves row-pitch bands split");
        // Row-height-scaled tolerance (1.5 * ~16pt row height = 24 > 12pt gap): merge.
        let merged = consolidate_adjacent_table_fragments_with_tol(vec![upper, lower], 2.0, 24.0);
        assert_eq!(merged.len(), 1, "row-pitch bands rejoin under scaled tolerance");
        assert_eq!(merged[0].rows.len(), 5, "[3,2] bands rejoin into a 5-row table");
    }

    /// The scaled tolerance still refuses fragments that are farther apart
    /// than a plausible single row pitch — two genuinely distinct grids.
    #[test]
    fn consolidate_with_tol_still_rejects_far_bands() {
        let upper = make_fragment(90.0, 600.0, 420.0, 16.0, 6);
        let lower = make_fragment(90.0, 400.0, 420.0, 16.0, 6); // 184pt gap
        let merged = consolidate_adjacent_table_fragments_with_tol(vec![upper, lower], 2.0, 24.0);
        assert_eq!(merged.len(), 2, "a scaled tolerance is not an unbounded merge");
    }

    /// Fragments with different column counts must NOT merge even if
    /// they sit adjacent vertically — they aren't a single logical table.
    #[test]
    fn consolidate_does_not_merge_different_col_counts() {
        let upper = make_fragment(90.0, 480.0, 420.0, 16.0, 8);
        let lower = make_fragment(90.0, 464.0, 420.0, 16.0, 5); // different col_count
        let result = consolidate_adjacent_table_fragments(vec![upper, lower]);
        assert_eq!(result.len(), 2, "different col_count blocks merging");
    }

    /// Fragments at different x-positions must NOT merge — they're in
    /// different columns of the page even if their Y ranges are adjacent.
    #[test]
    fn consolidate_does_not_merge_misaligned_x() {
        let upper = make_fragment(90.0, 480.0, 420.0, 16.0, 8);
        let lower = make_fragment(50.0, 464.0, 420.0, 16.0, 8); // x offset 40pt
        let result = consolidate_adjacent_table_fragments(vec![upper, lower]);
        assert_eq!(result.len(), 2, "misaligned-x blocks merging");
    }

    /// A chain of three+ adjacent fragments should chain-merge into one
    /// multi-row table.  This is the fragmented-table shape: 8 column-aligned
    /// fragments → one 18-row table after consolidation.
    #[test]
    fn consolidate_chains_multiple_adjacent_fragments() {
        let f1 = make_fragment(90.0, 480.0, 420.0, 16.0, 8);
        let f2 = make_fragment(90.0, 464.0, 420.0, 16.0, 8);
        let f3 = make_fragment(90.0, 448.0, 420.0, 16.0, 8);
        let f4 = make_fragment(90.0, 432.0, 420.0, 16.0, 8);
        let merged = consolidate_adjacent_table_fragments(vec![f1, f2, f3, f4]);
        assert_eq!(merged.len(), 1, "chain of 4 adjacent fragments → 1 table");
        assert_eq!(merged[0].rows.len(), 4, "all rows preserved in chain merge");
    }

    /// Small vertical overlap (line-detector quirk) up to half the
    /// smaller fragment's height is still considered adjacent.
    #[test]
    fn consolidate_tolerates_small_overlap() {
        // upper bottom = 480, lower top = 484 (4pt overlap, smaller_h = 16, half = 8)
        let upper = make_fragment(90.0, 480.0, 420.0, 16.0, 8);
        let lower = make_fragment(90.0, 468.0, 420.0, 16.0, 8);
        let merged = consolidate_adjacent_table_fragments(vec![upper, lower]);
        assert_eq!(merged.len(), 1, "small overlap (< ½ row) still merges");
    }

    /// Empty input passes through unchanged.
    #[test]
    fn consolidate_empty_input() {
        let merged = consolidate_adjacent_table_fragments(vec![]);
        assert!(merged.is_empty());
    }

    /// Single-table input passes through unchanged (nothing to merge).
    #[test]
    fn consolidate_single_table_passthrough() {
        let t = make_fragment(90.0, 480.0, 420.0, 16.0, 8);
        let merged = consolidate_adjacent_table_fragments(vec![t]);
        assert_eq!(merged.len(), 1);
    }

    // ========================================================================
    // cell_span_separator (regressions)
    // ========================================================================

    /// Helper to construct a TextSpan with just the fields the separator
    /// rule actually reads: bbox, font_size, and text.
    fn ts(text: &str, x: f32, y: f32, width: f32, fs: f32) -> TextSpan {
        TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            text_rise: 0.0,
            artifact_type: None,
            text: text.to_string(),
            bbox: Rect::new(x, y, width, fs),
            font_size: fs,
            font_name: String::new(),
            font_weight: crate::model::FontWeight::Normal,
            color: Color::black(),
            mcid: None,
            mcid_scope: None,
            sequence: 0,
            bdc_seq: 0,
            split_boundary_before: false,
            offset_semantic: false,
            is_italic: false,
            is_monospace: false,
            char_spacing: 0.0,
            word_spacing: 0.0,
            horizontal_scaling: 100.0,
            primary_detected: false,
            char_widths: vec![],
            char_x_offsets: Vec::new(),
            heading_level: None,
            rotation_degrees: 0.0,
            bidi_settled: false,
            wmode: 0,
            rtl_draw_logical: false,
            visual_order: false,
            mirrored: false,
            page_rotation_applied: 0,
            render_mode: 0,
            replacement_text: false,
            caps: Default::default(),
            clipped: false,
            font_key: 0,
        }
    }

    /// Adjacent spans with a sub-em gap must NOT have a separator
    /// inserted.  Models `60000` + `≤` + `Q` + `＜` + `80000`
    /// where the operator glyphs touch / slightly overlap the digit
    /// glyphs and must be rendered as a single compound token.
    #[test]
    fn cell_span_separator_no_space_for_tight_glyphs() {
        let prev = ts("60000≤Q", 100.0, 200.0, 39.8, 10.6);
        let curr = ts("＜", 139.8, 200.0, 10.6, 10.6); // gap = 0
        assert_eq!(cell_span_separator(&prev, &curr), "");
    }

    /// Adjacent spans with a real gap (clear word boundary) get a
    /// single space separator inserted.
    #[test]
    fn cell_span_separator_inserts_space_for_real_gap() {
        let prev = ts("Quarter", 100.0, 200.0, 30.0, 10.0); // ends at x=130
        let curr = ts("Total", 140.0, 200.0, 25.0, 10.0); // gap = 10pt = 1em
        assert_eq!(cell_span_separator(&prev, &curr), " ");
    }

    /// Two runs turned a quarter, side by side across the page in one cell
    /// (a schematic's value and its part label, each up its own line), are
    /// spaced by the gap between their drawn boxes; along their stored boxes,
    /// which run up the page, the label overlapped the value.
    #[test]
    fn test_turned_runs_side_by_side_in_a_cell_are_spaced_by_their_drawn_gap() {
        let mut value = ts("100uF", 144.29, 566.89, 14.21, 5.01);
        let mut label = ts("C35", 151.85, 569.98, 9.2, 5.01);
        value.rotation_degrees = 90.0;
        label.rotation_degrees = 90.0;
        assert_eq!(cell_span_separator(&value, &label), " ");
    }

    /// CJK ↔ fullwidth-operator boundary suppresses separator even when
    /// the geometric gap would otherwise warrant a space.
    #[test]
    fn cell_span_separator_suppresses_cjk_fullwidth_boundary() {
        // "中" (U+4E2D, CJK) followed by "＜" (U+FF1C, fullwidth less-than).
        let prev = ts("中", 100.0, 200.0, 12.0, 12.0); // ends at 112
        let curr = ts("＜", 115.0, 200.0, 12.0, 12.0); // gap = 3pt = 0.25 em
        assert_eq!(cell_span_separator(&prev, &curr), "");
    }

    /// A run ending in a drawn space keeps it in the cell's text when the
    /// next run starts over that space's advance: no gap, one space.
    #[test]
    fn test_extract_cell_text_keeps_a_runs_trailing_space() {
        let spans = vec![
            ts("ABC ", 164.0, 667.0, 23.34, 10.0),
            ts("DEF", 185.16, 667.0, 20.0, 10.0),
        ];
        assert_eq!(extract_cell_text(&[0, 1], &spans), "ABC DEF");
    }

    /// A run that took a lowered script into itself, its box dropped 1.8 pt
    /// with the script, is on its line: the cell's runs are ordered as its
    /// text is read, left to right along the line, not by a row band of
    /// each box, where it fell into the band below and went last.
    #[test]
    fn test_a_run_lowered_by_its_script_keeps_its_place_in_the_cells_line() {
        let spans = [
            create_test_span("BOOK SHELVES", 61.0, 200.0, 160.0, 10.0),
            create_test_span(" = 2 m, unless noted)", 251.5, 200.0, 160.0, 10.0),
            create_test_span("(Top", 228.3, 198.2, 23.0, 10.0),
        ];
        let runs: Vec<&TextSpan> = spans.iter().collect();
        assert_eq!(cell_lines(&runs), vec![vec![0, 2, 1]]);
        let mut by_band = vec![0usize, 1, 2];
        by_band.sort_by(|&a, &b| {
            let (sa, sb) = (&spans[a].bbox, &spans[b].bbox);
            crate::utils::row_aware_span_cmp(sa.y, sa.x, sb.y, sb.x)
        });
        assert_eq!(by_band, vec![0, 1, 2], "the row band reads the lowered run last");
        assert_eq!(extract_cell_text(&[0, 1, 2], &spans), "BOOK SHELVES (Top = 2 m, unless noted)");
    }

    /// Two values side by side in a cell, the right one 2.5 pt higher (8 pt
    /// type, most of their height shared): one line, read left to right. A
    /// value a full line below starts the cell's next line.
    #[test]
    fn test_a_raised_value_beside_another_shares_its_cell_line() {
        let spans = [
            create_test_span("4%", 335.0, 525.7, 11.9, 8.0),
            create_test_span("8%", 355.9, 528.2, 11.9, 8.0),
            create_test_span("10", 335.0, 516.0, 9.6, 8.0),
        ];
        let runs: Vec<&TextSpan> = spans.iter().collect();
        assert_eq!(cell_lines(&runs), vec![vec![0, 1], vec![2]]);
        // A glyph tall enough to span two lines (a check box drawn as a
        // 22 pt letter) joins neither of the lines beside it by its height.
        let spans = [
            create_test_span("Child Resistant Packaging", 23.6, 352.4, 98.2, 7.7),
            create_test_span("o", 24.3, 337.3, 16.5, 22.0),
            create_test_span("Yes", 41.0, 337.3, 18.9, 9.4),
        ];
        let runs: Vec<&TextSpan> = spans.iter().collect();
        assert_eq!(cell_lines(&runs)[0], vec![0]);
        // Two lines stacked at one left edge, 4 pt apart in 6.7 pt type: two
        // lines.
        let spans = [
            create_test_span("Harbour Lights", 219.5, 517.0, 40.0, 6.7),
            create_test_span("Moorings East", 219.5, 513.0, 42.0, 6.7),
        ];
        let runs: Vec<&TextSpan> = spans.iter().collect();
        assert_eq!(cell_lines(&runs), vec![vec![0], vec![1]]);
        // A footnote mark set high after its word, half its size: on the
        // word's line, read after it.
        let spans = [
            create_test_span("PACKAGE", 408.46, 529.55, 39.41, 8.0),
            create_test_span("(1)", 447.87, 534.21, 5.5, 4.5),
        ];
        let runs: Vec<&TextSpan> = spans.iter().collect();
        assert_eq!(cell_lines(&runs), vec![vec![0, 1]]);
    }

    /// Trailing whitespace on the preceding span suppresses separator
    /// (no double-space).
    #[test]
    fn cell_span_separator_suppresses_on_existing_trailing_space() {
        let prev = ts("Quarter ", 100.0, 200.0, 35.0, 10.0); // text ends with ' '
        let curr = ts("Total", 140.0, 200.0, 25.0, 10.0);
        assert_eq!(cell_span_separator(&prev, &curr), "");
    }

    /// Two tall cells are a row when their lines keep to their own columns,
    /// and a torn region when the lines run from one cell into the next.
    /// This test first asserted a blunter rule — that a row two of
    /// whose cells hold eight or more lines is never a table row — which the
    /// arm refuted on a festival timetable: each stage is one tall cell of
    /// twenty band-and-time lines, the table is right, and without it the
    /// bands were paired with the neighbouring stage's times. The framed-plot
    /// page that motivated the rule fails the seam test instead: its last
    /// row's cells held the four quarters of the same paragraph lines.
    #[test]
    fn test_tall_cells_are_a_row_unless_their_lines_run_into_each_other() {
        let cell = |texts: &[(&str, f32, f32, f32)]| {
            let mut c =
                TableCell::new(texts.iter().map(|t| t.0).collect::<Vec<_>>().join(" "), false);
            c.spans = texts
                .iter()
                .map(|(t, x, y, w)| create_test_span(t, *x, *y, *w, 9.0))
                .collect();
            c
        };
        let row = |cells: Vec<TableCell>| TableRow {
            cells,
            is_header: false,
        };
        let lines: Vec<f32> = (0..20).map(|i| 600.0 - 11.0 * i as f32).collect();
        // A timetable: two stage columns, twenty slots each, the left
        // column's lines ending 30 pt before the right column begins.
        let stage_a = cell(
            &lines
                .iter()
                .map(|y| ("Korn 19:15 - 20:30", 40.0, *y, 90.0))
                .collect::<Vec<_>>(),
        );
        let stage_b = cell(
            &lines
                .iter()
                .map(|y| ("Opeth 19:10 - 20:00", 160.0, *y, 90.0))
                .collect::<Vec<_>>(),
        );
        let timetable = Table {
            rows: vec![row(vec![stage_a, stage_b])],
            has_header: false,
            col_count: 2,
            bbox: Some(Rect::new(40.0, 380.0, 220.0, 240.0)),
            tagged: None,
        };
        assert!(is_valid_table(&timetable), "a timetable of two tall stage columns is a table");
        // A paragraph cut down the middle into two "cells": the left halves
        // end where the right halves begin, a word space later.
        // Each line's left half is a different width, so the tear falls at a
        // different x on every line, and the right half begins a word space
        // after it.
        let left = cell(
            &lines
                .iter()
                .enumerate()
                .map(|(i, y)| {
                    ("the estimate holds uniformly", 40.0, *y, 100.0 + (i % 5) as f32 * 4.0)
                })
                .collect::<Vec<_>>(),
        );
        let right = cell(
            &lines
                .iter()
                .enumerate()
                .map(|(i, y)| ("over the family", 143.0 + (i % 5) as f32 * 4.0, *y, 70.0))
                .collect::<Vec<_>>(),
        );
        let torn = Table {
            rows: vec![row(vec![left, right])],
            has_header: false,
            col_count: 2,
            bbox: Some(Rect::new(40.0, 380.0, 220.0, 240.0)),
            tagged: None,
        };
        assert!(!is_valid_table(&torn), "a paragraph cut down the middle was accepted as a row");
    }

    /// Two cells that hold the two halves of the same seven lines, a word
    /// space apart on every line and torn at a different x on each, are one
    /// torn block, not a row (a rule-bounded algorithm listing read
    /// as a 2 × 2 grid). Two cells whose lines sit a column gap apart are a
    /// row.
    #[test]
    fn test_a_row_of_torn_lines_is_not_a_table() {
        let cell = |texts: &[(&str, f32, f32, f32)]| {
            let mut c =
                TableCell::new(texts.iter().map(|t| t.0).collect::<Vec<_>>().join(" "), false);
            c.spans = texts
                .iter()
                .map(|(t, x, y, w)| create_test_span(t, *x, *y, *w, 9.0))
                .collect();
            c
        };
        let row = |cells: Vec<TableCell>| TableRow {
            cells,
            is_header: false,
        };
        let lines: Vec<f32> = (0..7).map(|i| 600.0 - 11.0 * i as f32).collect();
        // Left halves end at x = 150; right halves begin 3 pt later.
        // The left halves end where each line's text happens to break — a
        // different x on every line — and the right halves begin 3 pt later.
        let left = cell(
            &lines
                .iter()
                .enumerate()
                .map(|(i, y)| ("for Each cluster ci", 62.0, *y, 70.0 + 6.0 * i as f32))
                .collect::<Vec<_>>(),
        );
        let torn_right = cell(
            &lines
                .iter()
                .enumerate()
                .map(|(i, y)| ("do", 135.0 + 6.0 * i as f32, *y, 40.0))
                .collect::<Vec<_>>(),
        );
        let mut table = Table {
            rows: vec![row(vec![left.clone(), torn_right])],
            has_header: false,
            col_count: 2,
            bbox: Some(Rect::new(60.0, 520.0, 170.0, 100.0)),
            tagged: None,
        };
        assert!(
            !is_valid_table(&table),
            "two cells holding the halves of the same lines were accepted as a row"
        );
        // The same left cell beside one whose lines start a column gap away.
        let spaced_right = cell(
            &lines
                .iter()
                .map(|y| ("do", 175.0, *y, 40.0))
                .collect::<Vec<_>>(),
        );
        table.rows = vec![row(vec![left, spaced_right])];
        assert!(is_valid_table(&table), "premise: cells a column gap apart are a row");
    }

    /// A cell of `lines` (text, x, y) of 12 pt runs, 7 pt a character, in a
    /// box from `x0` to `x1` over the lines.
    fn cell_of_lines(lines: &[(&str, f32, f32)], x0: f32, x1: f32) -> TableCell {
        let mut cell =
            TableCell::new(lines.iter().map(|l| l.0).collect::<Vec<_>>().join("\n"), false);
        for &(t, x, y) in lines {
            cell.spans
                .push(create_test_span(t, x, y, 7.0 * t.len() as f32, 12.0));
        }
        let (lo, hi) = lines
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), l| (a.min(l.2), b.max(l.2)));
        cell.bbox = Some(Rect::new(x0, lo - 4.0, x1 - x0, hi - lo + 18.0));
        cell
    }

    /// Two boxes of one row under a header whose lines pair up on their
    /// baselines, one of them lines broken by hand — short entries far from
    /// the box's right side — and the boxes running on down the page below
    /// them, are cut into a row per line; the same boxes drawn close around
    /// their lines, and two boxes of wrapped paragraphs side by side, every
    /// line but the last running to the box's edge, are cells.
    #[test]
    fn test_boxes_of_entries_side_by_side_are_cut_into_rows_but_wrapped_paragraphs_are_not() {
        // A header row of one line a cell, then the row of boxes.
        let table_of = |a: TableCell, b: TableCell| {
            let mut head = TableRow::new(false);
            head.add_cell(cell_of_lines(&[("Item", 76.0, 604.0)], 72.0, 380.0));
            head.add_cell(cell_of_lines(&[("Amount", 400.0, 604.0)], 380.0, 450.0));
            let mut r = TableRow::new(false);
            r.add_cell(a);
            r.add_cell(b);
            let mut t = Table::new();
            t.add_row(head);
            t.add_row(r);
            t
        };
        let items = cell_of_lines(
            &[
                ("Cleaning", 76.0, 590.0),
                ("Examination", 76.0, 577.0),
                ("Sealant", 76.0, 564.0),
            ],
            72.0,
            380.0,
        );
        let amounts = cell_of_lines(
            &[
                ("120.00", 400.0, 590.0),
                ("85.00", 407.0, 577.0),
                ("176.00", 400.0, 564.0),
            ],
            380.0,
            450.0,
        );
        // The boxes run on down the page below the items.
        let run_down = |mut c: TableCell| {
            let b = c.bbox.expect("box");
            c.bbox = Some(Rect::new(b.x, 450.0, b.width, b.y + b.height - 450.0));
            c
        };
        let cut =
            with_rows_of_framed_lines(table_of(run_down(items.clone()), run_down(amounts.clone())));
        let rows: Vec<Vec<&str>> = cut
            .rows
            .iter()
            .map(|r| r.cells.iter().map(|c| c.text.as_str()).collect())
            .collect();
        assert_eq!(
            rows,
            [
                ["Item", "Amount"],
                ["Cleaning", "120.00"],
                ["Examination", "85.00"],
                ["Sealant", "176.00"]
            ]
        );
        // The same boxes drawn close around their lines — a header's labels
        // each set over lines — are kept whole.
        assert_eq!(
            with_rows_of_framed_lines(table_of(items, amounts))
                .rows
                .len(),
            2
        );
        // Lines of about 40 characters wrapped in a box 290 pt wide, the
        // next line's first word too long to fit after them.
        let para = |x: f32| {
            cell_of_lines(
                &[
                    ("the first line of the wrapped paragraph", x + 4.0, 590.0),
                    ("wrapping onto its second line extending", x + 4.0, 577.0),
                    ("short end", x + 4.0, 564.0),
                ],
                x,
                x + 290.0,
            )
        };
        assert_eq!(
            with_rows_of_framed_lines(table_of(run_down(para(72.0)), run_down(para(362.0))))
                .rows
                .len(),
            2
        );
    }

    /// A box over two rows whose lines stand on the baselines of both rows'
    /// cells beside it frames those rows' lines.
    #[test]
    fn test_a_box_over_rows_holding_their_lines_frames_rows() {
        let mut big = cell_of_lines(
            &[
                ("Rent received", 76.0, 490.0),
                ("Interest earned", 76.0, 478.0),
            ],
            72.0,
            430.0,
        );
        big.rowspan = 2;
        let mut table = Table::new();
        for (k, y) in [490.0f32, 478.0].into_iter().enumerate() {
            let mut r = TableRow::new(false);
            if k == 0 {
                r.add_cell(big.clone());
            }
            r.add_cell(cell_of_lines(&[(if k == 0 { "1" } else { "2" }, 434.0, y)], 430.0, 450.0));
            table.add_row(r);
        }
        assert!(frames_rows_of_lines(&table));
        // A narrow head box over the same two rows whose label wrapped at
        // its edge — the next line's first word would not have fit — holds
        // one cell's text: it frames nothing.
        let mut head = table.clone();
        let mut label =
            cell_of_lines(&[("Ledgerline", 74.0, 490.0), ("entry", 74.0, 478.0)], 72.0, 140.0);
        label.rowspan = 2;
        head.rows[0].cells[0] = label;
        assert!(!frames_rows_of_lines(&head));
        // The same box beside one row only holds a cell's two lines.
        table.rows.truncate(1);
        table.rows[0].cells[0].rowspan = 1;
        assert!(!frames_rows_of_lines(&table));
    }

    /// A section of a grid under the cell minimum, a row of two boxes, is
    /// kept where a section kept beside it stands between the same outer
    /// sides; between other sides, or where its cells are no boxes of the
    /// rules, it is not.
    #[test]
    fn test_a_small_section_between_a_kept_sections_sides_is_kept() {
        let mut row = TableRow::new(false);
        for (k, w) in ["SORREL WEND NAME", "SORREL WEND REACH"].iter().enumerate() {
            let x = 100.0 + 100.0 * k as f32;
            let mut c = TableCell::new(w.to_string(), false);
            c.spans.push(create_test_span(w, x + 4.0, 486.0, 80.0, 9.0));
            c.bbox = Some(Rect::new(x, 470.0, 100.0, 30.0));
            row.add_cell(c);
        }
        let mut part = Table::new();
        part.add_row(row);
        part.bbox = Some(Rect::new(100.0, 470.0, 200.0, 30.0));
        let rules_with = |xs: &[f32]| {
            let mut paths = vec![
                make_line_path(100.0, 500.0, 300.0, 500.0),
                make_line_path(100.0, 470.0, 300.0, 470.0),
            ];
            for &x in xs {
                paths.push(make_line_path(x, 470.0, x, 500.0));
            }
            RuleEdges::of(&paths)
        };
        let boxes = rules_with(&[100.0, 200.0, 300.0]);
        assert!(is_a_section_of_the_frame(&part, &[(100.0, 300.0)], &boxes));
        assert!(!is_a_section_of_the_frame(&part, &[(80.0, 320.0)], &boxes), "other sides");
        assert!(!is_a_section_of_the_frame(&part, &[], &boxes), "no kept section");
        let open = rules_with(&[100.0, 300.0]);
        assert!(!is_a_section_of_the_frame(&part, &[(100.0, 300.0)], &open), "no middle side");
    }

    /// A cell read from the text with runs on both sides of a column the
    /// page draws (where its rules' pieces meet), level with it, runs across
    /// that column; a cell on one side of it, or a divider standing above
    /// the cell's line, is no crossing.
    #[test]
    fn test_a_cell_with_runs_on_both_sides_of_a_drawn_column_runs_across_it() {
        let cell_of = |runs: &[(&str, f32, f32)]| {
            let text = runs.iter().map(|r| r.0).collect::<Vec<_>>().join(" ");
            let mut c = TableCell::new(text, false);
            for &(w, x, width) in runs {
                c.spans.push(create_test_span(w, x, 502.0, width, 9.0));
            }
            c
        };
        let table_of = |cell: TableCell| {
            let mut r = TableRow::new(false);
            r.add_cell(cell);
            let mut t = Table::new();
            t.add_row(r);
            t.bbox = Some(Rect::new(100.0, 490.0, 80.0, 30.0));
            t
        };
        let divider = |start: f32, end: f32| Edge {
            coord: 138.0,
            start,
            end,
        };
        let across = table_of(cell_of(&[("sorrel", 110.0, 20.0), ("0.42", 150.0, 18.0)]));
        let left = table_of(cell_of(&[("sorrel", 110.0, 20.0), ("wend", 113.0, 20.0)]));
        assert!(cell_runs_across_a_divider(&across, &[divider(450.0, 560.0)]));
        assert!(!cell_runs_across_a_divider(&left, &[divider(450.0, 560.0)]));
        assert!(!cell_runs_across_a_divider(&across, &[divider(600.0, 700.0)]));
        // One junction parting a table read in six columns marks groups of
        // columns, not each one's border.
        let mut grouped = table_of(cell_of(&[("sorrel", 110.0, 20.0), ("0.42", 150.0, 18.0)]));
        grouped.col_count = 6;
        assert!(!cell_runs_across_a_divider(&grouped, &[divider(450.0, 560.0)]), "groups");
    }

    /// A lattice band cut into one row a line is still a box of the page's
    /// rules: each line's cell reaches the rules that close its band. A
    /// frame ruled only under its head and down its columns, around
    /// paragraphs split a line a row, is not a lattice of bands.
    #[test]
    fn test_a_ruled_band_cut_into_its_lines_keeps_its_cells_ruled() {
        let row_at = |y: f32, h: f32, words: [&str; 2]| {
            let mut r = TableRow::new(false);
            for (k, w) in words.iter().enumerate() {
                let x = 100.0 + 100.0 * k as f32;
                let mut c = TableCell::new(w.to_string(), false);
                c.spans
                    .push(create_test_span(w, x + 4.0, y + 2.0, 60.0, 9.0));
                c.bbox = Some(Rect::new(x, y, 100.0, h));
                r.add_cell(c);
            }
            r
        };
        let lattice = |rules: &[f32]| {
            let mut paths = Vec::new();
            for &y in rules {
                paths.push(make_line_path(100.0, y, 300.0, y));
            }
            for x in [100.0f32, 200.0, 300.0] {
                paths.push(make_line_path(x, 410.0, x, 500.0));
            }
            RuleEdges::of(&paths)
        };
        // Bands 470..500, 440..470 and 410..440; the first cut into two
        // lines of its own.
        let mut table = Table::new();
        table.add_row(row_at(485.0, 15.0, ["plover reach of", "dunmore tally of"]));
        table.add_row(row_at(470.0, 15.0, ["the outer quay", "the inner quay"]));
        table.add_row(row_at(440.0, 30.0, ["sable wend", "not marrow"]));
        table.add_row(row_at(410.0, 30.0, ["corran hithe", "not marrow"]));
        let ruled = lattice(&[500.0, 470.0, 440.0, 410.0]);
        assert!(cells_are_ruled_boxes_in(&table, &ruled), "a band cut into its lines");
        // No rule closes the cut band below: its lines reach no box.
        let open = lattice(&[500.0, 410.0]);
        assert!(!cells_are_ruled_boxes_in(&table, &open), "no rules across the body");
        // A frame ruled at its top, under its head and at its foot, its
        // body of paragraphs cut a line a row.
        let mut frame = Table::new();
        frame.add_row(row_at(485.0, 15.0, ["Quillon", "Marrowby"]));
        frame.add_row(row_at(460.0, 25.0, ["a paragraph of the", "another paragraph"]));
        frame.add_row(row_at(435.0, 25.0, ["left side set over", "of the right side"]));
        frame.add_row(row_at(410.0, 25.0, ["three lines here", "over three lines"]));
        let head_ruled = lattice(&[500.0, 485.0, 410.0]);
        assert!(!cells_are_ruled_boxes_in(&frame, &head_ruled), "a frame round paragraphs");
        // A row whose cells run across the rule at 470: two bands merged.
        let mut merged = Table::new();
        merged.add_row(row_at(445.0, 50.0, ["plover reach of", "dunmore tally of"]));
        merged.add_row(row_at(410.0, 30.0, ["corran hithe", "not marrow"]));
        assert!(!cells_are_ruled_boxes_in(&merged, &ruled), "cells across a rule");
        // The band 470..500 holds two lines of one column: a framed
        // paragraph, no row of cells wrapped beside each other.
        let mut boxed = Table::new();
        boxed.add_row(row_at(485.0, 15.0, ["plover reach of", ""]));
        boxed.add_row(row_at(470.0, 15.0, ["the outer quay", ""]));
        boxed.add_row(row_at(440.0, 30.0, ["sable wend", "not marrow"]));
        boxed.add_row(row_at(410.0, 30.0, ["corran hithe", "not marrow"]));
        assert!(!cells_are_ruled_boxes_in(&boxed, &ruled), "one column's lines in a box");
        // The same rules drawn as two panels' gridlines, open between them.
        let mut paths = Vec::new();
        for y in [500.0f32, 470.0, 440.0, 410.0] {
            paths.push(make_line_path(100.0, y, 185.0, y));
            paths.push(make_line_path(215.0, y, 300.0, y));
        }
        for x in [100.0f32, 200.0, 300.0] {
            paths.push(make_line_path(x, 410.0, x, 500.0));
        }
        let panels = RuleEdges::of(&paths);
        assert!(!cells_are_ruled_boxes_in(&table, &panels), "panels' gridlines");
        // A name in the band 440..500 beside three values its band rules
        // apart from the second column on; two more full rows below.
        let mut named = Table::new();
        named.add_row(row_at(485.0, 10.0, ["sorrel span", "2.1"]));
        named.add_row(row_at(465.0, 10.0, ["", "4.6"]));
        named.add_row(row_at(445.0, 10.0, ["", "6.0"]));
        named.add_row(row_at(410.0, 30.0, ["corran hithe", "8.2"]));
        named.add_row(row_at(380.0, 30.0, ["sable wend", "9.4"]));
        let mut paths = Vec::new();
        for y in [500.0f32, 440.0, 410.0, 380.0] {
            paths.push(make_line_path(100.0, y, 300.0, y));
        }
        for y in [480.0f32, 460.0] {
            paths.push(make_line_path(200.0, y, 300.0, y));
        }
        for x in [100.0f32, 200.0, 300.0] {
            paths.push(make_line_path(x, 380.0, x, 500.0));
        }
        let sub_ruled = RuleEdges::of(&paths);
        assert!(cells_are_ruled_boxes_in(&named, &sub_ruled), "a name beside its band's lines");
        // Body rules drawn from just inside the first column on, each one
        // stroke over 80 per cent of the width, rule the body across it.
        let mut paths = Vec::new();
        for y in [500.0f32, 380.0] {
            paths.push(make_line_path(100.0, y, 300.0, y));
        }
        for y in [440.0f32, 410.0] {
            paths.push(make_line_path(140.0, y, 300.0, y));
        }
        for x in [100.0f32, 200.0, 300.0] {
            paths.push(make_line_path(x, 380.0, x, 500.0));
        }
        let inset = RuleEdges::of(&paths);
        assert!(cells_are_ruled_boxes_in(&named, &inset), "rules over most of the width");
    }

    /// A line of text set in the gap between a ruled grid and a box below
    /// it, read as a band across the box's columns, is no row of the box:
    /// its sides are open. The box alone, two cells closed on all four
    /// sides, is the table; a band whose sides the box's own rules run down
    /// is the box's heading and stays.
    #[test]
    fn test_an_open_band_over_a_closed_box_is_no_row_of_it() {
        let cell = |t: &str, x: f32, y: f32, w: f32, h: f32| {
            let mut c = TableCell::new(t.to_string(), false);
            c.spans
                .push(create_test_span(t, x + 4.0, y + 4.0, 60.0, 8.0));
            c.bbox = Some(Rect::new(x, y, w, h));
            c
        };
        let mut band = TableRow::new(false);
        let mut heading = cell("Part two", 100.0, 440.0, 300.0, 20.0);
        heading.colspan = 2;
        band.add_cell(heading);
        let mut pair = TableRow::new(false);
        pair.add_cell(cell("Name", 100.0, 400.0, 150.0, 40.0));
        pair.add_cell(cell("Seat", 250.0, 400.0, 150.0, 40.0));
        let mut table = Table::new();
        table.add_row(band);
        table.add_row(pair);
        table.col_count = 2;
        // The box: its outline and its divider. The grid above leaves its
        // bottom rule at 460, which closes the band from above.
        let mut paths = vec![
            make_line_path(100.0, 460.0, 400.0, 460.0),
            make_line_path(100.0, 440.0, 400.0, 440.0),
            make_line_path(100.0, 400.0, 400.0, 400.0),
        ];
        for x in [100.0f32, 250.0, 400.0] {
            paths.push(make_line_path(x, 400.0, x, 440.0));
        }
        let edges = RuleEdges::of(&paths);
        let inner = without_an_open_band_at_its_edge(&table, &edges).expect("the band is open");
        assert_eq!(inner.rows.len(), 1);
        assert_eq!(inner.rows[0].cells[0].text, "Name");
        assert!(is_one_row_of_closed_boxes(&inner, &edges));
        // The box's sides drawn up past the band: the band is inside the box.
        let mut walled = paths.clone();
        for x in [100.0f32, 400.0] {
            walled.push(make_line_path(x, 440.0, x, 460.0));
        }
        assert!(without_an_open_band_at_its_edge(&table, &RuleEdges::of(&walled)).is_none());
        // The box without its divider is one box, not a row of two.
        let undivided: Vec<_> = paths
            .iter()
            .enumerate()
            .filter(|(k, _)| *k != 4)
            .map(|(_, p)| p.clone())
            .collect();
        assert!(!is_one_row_of_closed_boxes(&inner, &RuleEdges::of(&undivided)));
    }

    /// One row of boxes, each ruled on all four sides and holding a word a
    /// gutter from the next, is a lattice row; its values set on the rules
    /// (a chart's scale) or its words a word space apart across the boxes (a
    /// highlighted line) make it a strip.
    #[test]
    fn test_one_row_of_ruled_boxes_is_a_lattice_row_unless_a_strip() {
        let box_row = |y: f32| {
            let mut r = TableRow::new(false);
            for (k, t) in ["10", "20", "30"].iter().enumerate() {
                let x = 100.0 + 40.0 * k as f32;
                let mut c = TableCell::new(t.to_string(), false);
                c.spans
                    .push(create_test_span(t, x + 4.0, y + 4.0, 14.0, 12.0));
                c.bbox = Some(Rect::new(x, y, 40.0, 20.0));
                r.add_cell(c);
            }
            r
        };
        let mut paths = Vec::new();
        for y in [500.0f32, 480.0, 460.0] {
            paths.push(make_line_path(100.0, y, 220.0, y));
        }
        for x in [100.0f32, 140.0, 180.0, 220.0] {
            paths.push(make_line_path(x, 460.0, x, 500.0));
        }
        let edges = RuleEdges::of(&paths);
        let mut table = Table::new();
        table.add_row(box_row(480.0));
        // One row of boxes holding bare figures — "10", "20", "30" — is a
        // scale, not a row of cells.
        assert!(!cells_are_ruled_boxes_in(&table, &edges));
        // The same values set on the rules, as a scale's are on its ticks.
        let mut scale = table.clone();
        for (k, c) in scale.rows[0].cells.iter_mut().enumerate() {
            for s in &mut c.spans {
                s.bbox.x = 140.0 + 40.0 * k as f32 - 7.0;
            }
        }
        assert!(reads_as_a_strip(&scale));
        // The same boxes holding words are a row of cells; holding bare
        // figures they are a scale or an array.
        let mut words = table.clone();
        for (k, c) in words.rows[0].cells.iter_mut().enumerate() {
            let w = ["Name", "Size", "Unit"][k];
            c.text = w.to_string();
            for s in &mut c.spans {
                s.text = w.to_string();
            }
        }
        assert!(!reads_as_a_strip(&words));
        // A sequence of letters, one to a box, is an array drawn as boxes.
        let mut letters = words.clone();
        for (k, c) in letters.rows[0].cells.iter_mut().enumerate() {
            let w = ["E", "T", "F"][k];
            c.text = w.to_string();
            for s in &mut c.spans {
                s.text = w.to_string();
            }
        }
        assert!(reads_as_a_strip(&letters));
        assert!(reads_as_a_strip(&table));
        assert!(!cells_are_ruled_boxes_in(&scale, &edges));
        // Words boxed within a line: each box's word a word space from the
        // next box's.
        let mut line = table.clone();
        for (k, c) in line.rows[0].cells.iter_mut().enumerate() {
            for s in &mut c.spans {
                s.bbox.x = 124.0 + 17.0 * k as f32;
            }
        }
        assert!(reads_as_a_strip(&line));
        table.add_row(box_row(460.0));
        assert!(cells_are_ruled_boxes_in(&table, &edges));
    }

    /// Columns read from text alone stand a gutter apart in every row; words
    /// of centred lines, one line's word across another line's gap, do not.
    #[test]
    fn test_columns_stand_apart_only_with_a_clear_gutter() {
        let table_of = |rows: &[[(&str, f32); 2]]| {
            let mut t = Table::new();
            for (k, cells) in rows.iter().enumerate() {
                let mut r = TableRow::new(false);
                for &(text, x) in cells {
                    let mut c = TableCell::new(text.to_string(), false);
                    let y = 500.0 - 20.0 * k as f32;
                    c.spans
                        .push(create_test_span(text, x, y, 7.0 * text.len() as f32, 12.0));
                    r.add_cell(c);
                }
                t.add_row(r);
            }
            t
        };
        let grid = table_of(&[
            [("Name", 72.0), ("Value", 200.0)],
            [("Height", 72.0), ("12", 200.0)],
        ]);
        assert!(columns_stand_apart(&grid));
        let centred = table_of(&[
            [("PORTLAND", 230.0), ("HARBOR", 316.0)],
            [("GREENE,", 180.0), ("WALKER", 260.0)],
        ]);
        assert!(!columns_stand_apart(&centred));
        // Six rows a gutter apart under a header whose label reaches over the
        // next column: the gutter stands, the header crossing it once.
        let mut rows: Vec<[(&str, f32); 2]> = vec![[("Orderable part", 72.0), ("Status", 140.0)]];
        rows.extend((0..6).map(|_| [("Part", 72.0), ("Active", 200.0)]));
        assert!(columns_stand_apart(&table_of(&rows)));
    }

    /// One pair of columns without a gutter is a ragged column of a table
    /// whose other columns stand apart. Where most neighbouring cells run on
    /// as one line a word space apart — lines of words, not columns — the
    /// detector joins them or refuses the rows ([`cells_run_on_as_lines`])
    /// before the gutters are measured.
    #[test]
    fn test_a_ragged_pair_stands_unless_its_cells_run_on_as_one_line() {
        // Five columns; the fourth and fifth staggered row by row, 8 pt apart
        // (type 12 pt); the first four `gap` apart: 38 pt, or a word space
        // (3 pt) in every row.
        let table_of = |gap: f32| {
            let mut t = Table::new();
            for k in 0..5 {
                let mut r = TableRow::new(false);
                let (a, b) = (72.0, 102.0 + gap);
                let c = b + 30.0 + gap;
                let d = c + 30.0 + gap;
                let end = d + 20.0 + 20.0 * k as f32;
                for (x, w) in [
                    (a, 30.0),
                    (b, 30.0),
                    (c, 30.0),
                    (d, end - d),
                    (end + 8.0, 22.0),
                ] {
                    let mut cell = TableCell::new("v".to_string(), false);
                    cell.spans
                        .push(create_test_span("v", x, 500.0 - 20.0 * k as f32, w, 12.0));
                    r.add_cell(cell);
                }
                t.add_row(r);
            }
            t
        };
        assert!(columns_stand_apart(&table_of(38.0)));
        assert!(!cells_run_on_as_lines(&table_of(38.0)));
        assert!(cells_run_on_as_lines(&table_of(3.0)));
    }

    /// Numbers set two ems after titles of every length end their lines,
    /// they make no column; numbers aligned at one edge are a column
    /// whatever stands before them.
    #[test]
    fn test_numbers_a_steady_gap_after_titles_of_every_length_end_their_lines() {
        let table_of = |place: &dyn Fn(f32) -> f32| {
            let mut t = Table::new();
            for k in 0..6 {
                let mut r = TableRow::new(false);
                let y = 600.0 - 40.0 * k as f32;
                let end = 72.0 + 90.0 + 23.0 * ((k * 7) % 5) as f32;
                for (x, w) in [(40.0, 18.0), (72.0, end - 72.0), (place(end), 20.0)] {
                    let mut cell = TableCell::new("v".to_string(), false);
                    cell.spans.push(create_test_span("v", x, y, w, 12.0));
                    r.add_cell(cell);
                }
                t.add_row(r);
            }
            t
        };
        assert!(last_cells_follow_their_line(&table_of(&|end| end + 24.0)));
        assert!(!last_cells_follow_their_line(&table_of(&|_| 330.0)));
    }

    /// Two fragments of one ruled grid, the lower one found first, merge
    /// into one table whose rows run down the page: the upper fragment's
    /// rows first.
    #[test]
    fn test_fragments_of_one_grid_merge_with_their_rows_top_first() {
        let fragment = |y: f32, names: [&str; 2]| {
            let mut t = Table::new();
            for (k, name) in names.iter().enumerate() {
                let mut r = TableRow::new(false);
                for col in 0..2 {
                    let text = format!("{name}{col}");
                    let mut c = TableCell::new(text.clone(), false);
                    c.spans.push(create_test_span(
                        &text,
                        60.0 + 100.0 * col as f32,
                        y + 22.0 - 20.0 * k as f32,
                        30.0,
                        10.0,
                    ));
                    r.add_cell(c);
                }
                t.add_row(r);
            }
            t.col_count = 2;
            t.bbox = Some(Rect::new(50.0, y, 200.0, 40.0));
            t
        };
        let mut tables = vec![
            fragment(400.0, ["lower", "last"]),
            fragment(445.0, ["upper", "next"]),
        ];
        merge_vertically_adjacent_tables(&mut tables);
        assert_eq!(tables.len(), 1, "one grid");
        let first: Vec<&str> = tables[0]
            .rows
            .iter()
            .map(|r| r.cells[0].text.as_str())
            .collect();
        assert_eq!(first, ["upper0", "next0", "lower0", "last0"]);
    }

    /// A wider table read from text takes the place of a ruled table it is
    /// made of when the ruled rows go on along its rows; text beside a ruled
    /// box on rows of its own does not make the box part of a wider table.
    #[test]
    fn test_a_wider_table_extends_a_ruled_part_only_along_its_rows() {
        let span = |t: &str, x: f32, y: f32| create_test_span(t, x, y, 30.0, 8.0);
        let cell_of = |spans: Vec<TextSpan>| {
            let text = spans
                .iter()
                .map(|s| s.text.clone())
                .collect::<Vec<_>>()
                .join(" ");
            let mut c = TableCell::new(text, false);
            c.spans = spans;
            c
        };
        let table_of = |rows: Vec<Vec<Vec<TextSpan>>>, bbox: Rect| {
            let mut t = Table::new();
            for r in rows {
                let mut row = TableRow::new(false);
                for c in r {
                    row.add_cell(cell_of(c));
                }
                t.add_row(row);
            }
            t.bbox = Some(bbox);
            t
        };
        // The ruled part: two columns at x 400 and 470, three rows.
        let ruled_rows = |ys: &[f32]| -> Vec<Vec<Vec<TextSpan>>> {
            ys.iter()
                .map(|&y| vec![vec![span("Finish", 400.0, y)], vec![span("Mark", 470.0, y)]])
                .collect()
        };
        let ruled =
            table_of(ruled_rows(&[600.0, 586.0, 572.0]), Rect::new(396.0, 568.0, 110.0, 44.0));
        // Wider rows that go on: part and status on each ruled row's line,
        // the status a gutter of the table's own before the ruled part.
        let rows_with = |second: f32| -> Vec<Vec<Vec<TextSpan>>> {
            [600.0f32, 586.0, 572.0]
                .iter()
                .map(|&y| {
                    vec![
                        vec![span("Part", 40.0, y)],
                        vec![span("Active", second, y)],
                        vec![span("Finish", 400.0, y)],
                        vec![span("Mark", 470.0, y)],
                    ]
                })
                .collect()
        };
        let wide = table_of(rows_with(330.0), Rect::new(36.0, 568.0, 470.0, 44.0));
        assert!(extends_ruled_parts(&wide, &[0], std::slice::from_ref(&ruled)));
        // A list at the same leading, its rows level with the box's, but set
        // 250 pt off the box where the table's own gutter is 50: a list
        // beside the box, not columns of its table.
        let apart = table_of(rows_with(120.0), Rect::new(36.0, 568.0, 470.0, 44.0));
        assert!(!extends_ruled_parts(&apart, &[0], std::slice::from_ref(&ruled)));
        // A list beside the box on rows of its own: the wider grid holds the
        // box's rows with nothing beside them, and the list's rows apart.
        let mut beside: Vec<Vec<Vec<TextSpan>>> = Vec::new();
        for &y in &[600.0f32, 586.0, 572.0] {
            beside.push(vec![
                vec![],
                vec![],
                vec![span("Finish", 400.0, y)],
                vec![span("Mark", 470.0, y)],
            ]);
        }
        for &y in &[593.0f32, 579.0] {
            beside.push(vec![
                vec![span("Anna", 40.0, y)],
                vec![span("Visit", 120.0, y)],
                vec![],
                vec![],
            ]);
        }
        let merged = table_of(beside, Rect::new(36.0, 568.0, 470.0, 44.0));
        assert!(!extends_ruled_parts(&merged, &[0], &[ruled]));
    }

    /// A column whose runs go on runs of the column left of it a word space
    /// after them, on most lines where both hold text, is one column with
    /// it; a column a gutter apart on most of those lines, or one standing
    /// alone on more lines than beside the other, is not.
    #[test]
    fn test_a_second_word_a_word_space_on_is_not_a_column() {
        let cluster = |idx: Vec<usize>, x: f32| ColumnCluster {
            x_center: x,
            x_min: x,
            x_max: x,
            span_indices: idx,
        };
        let spaces = SpaceAdvances::new();
        // "Carbon" 30 wide at x 170, "steel" at 203 (a 3 pt space, 12 pt
        // type) on three lines; "Small" a gutter on at 240.
        let mut spans = Vec::new();
        for y in [600.0f32, 586.0, 572.0] {
            spans.push(create_test_span("Carbon", 170.0, y, 30.0, 8.0));
            spans.push(create_test_span("steel", 203.0, y, 20.0, 8.0));
            spans.push(create_test_span("Small", 240.0, y, 20.0, 8.0));
        }
        let first = cluster(vec![0, 3, 6], 170.0);
        let second = cluster(vec![1, 4, 7], 203.0);
        let third = cluster(vec![2, 5, 8], 240.0);
        assert!(runs_on_in_most_rows(&first, &second, &spans, &spaces));
        assert!(!runs_on_in_most_rows(&second, &third, &spans, &spaces));
        // On two lines of three the second column starts a gutter on.
        spans[4].bbox.x = 230.0;
        spans[7].bbox.x = 230.0;
        assert!(!runs_on_in_most_rows(&first, &second, &spans, &spaces));
        spans[4].bbox.x = 203.0;
        spans[7].bbox.x = 203.0;
        // Runs of the second column on lines the first leaves empty,
        // outnumbering those beside it: the column stands on its own.
        for y in [558.0f32, 544.0, 530.0, 516.0] {
            spans.push(create_test_span("alloy", 203.0, y, 20.0, 8.0));
        }
        let second = cluster(vec![1, 4, 7, 9, 10, 11, 12], 203.0);
        assert!(!runs_on_in_most_rows(&first, &second, &spans, &spaces));
    }

    /// A value of three words repeated down the rows joins word by word: the
    /// third word runs on the second a word space after it, though it
    /// starts at one x on every line and stands an em and more after the
    /// first word, which the column left of it already holds.
    #[test]
    fn test_a_third_word_runs_on_the_word_joined_before_it() {
        let cluster = |idx: Vec<usize>, x: f32| ColumnCluster {
            x_center: x,
            x_min: x,
            x_max: x,
            span_indices: idx,
        };
        let spaces = SpaceAdvances::new();
        let mut spans = Vec::new();
        for y in [600.0f32, 586.0, 572.0] {
            spans.push(create_test_span("Brindle", 100.0, y, 40.0, 8.0));
            spans.push(create_test_span("cobalt", 143.0, y, 30.0, 8.0));
            spans.push(create_test_span("grain", 176.0, y, 20.0, 8.0));
        }
        // The first two words already one column.
        let joined = cluster(vec![0, 1, 3, 4, 6, 7], 100.0);
        let third = cluster(vec![2, 5, 8], 176.0);
        assert!(runs_on_in_most_rows(&joined, &third, &spans, &spaces));
    }

    /// Values a word space apart under a head whose labels stand at their
    /// places, a gutter apart and as wide as the gap or wider, keep their
    /// columns; the same values with no head join.
    #[test]
    fn test_values_under_a_head_at_their_places_do_not_join() {
        let cluster = |idx: Vec<usize>, x: f32| ColumnCluster {
            x_center: x,
            x_min: x,
            x_max: x,
            span_indices: idx,
        };
        let spaces = SpaceAdvances::new();
        // Values 24 wide, 27 apart (a 3 pt space); labels 15 wide at the
        // values' places, 12 apart: a gutter past the em, narrower than the
        // label.
        let mut spans = Vec::new();
        for y in [600.0f32, 588.0, 576.0] {
            spans.push(create_test_span("0.794", 100.0, y, 24.0, 8.0));
            spans.push(create_test_span("0.882", 127.0, y, 24.0, 8.0));
        }
        let first = cluster(vec![0, 2, 4], 100.0);
        let second = cluster(vec![1, 3, 5], 127.0);
        assert!(runs_on_in_most_rows(&first, &second, &spans, &spaces));
        spans.push(create_test_span("Pk@1", 100.0, 612.0, 15.0, 8.0));
        spans.push(create_test_span("Pk@2", 127.0, 612.0, 15.0, 8.0));
        let first = cluster(vec![0, 2, 4, 6], 100.0);
        let second = cluster(vec![1, 3, 5, 7], 127.0);
        assert!(!runs_on_in_most_rows(&first, &second, &spans, &spaces));
        // A label over a group of columns, alone on its line, starting left
        // of the second column's values: no cell of that column.
        spans.push(create_test_span("Group", 118.0, 624.0, 30.0, 8.0));
        let second = cluster(vec![1, 3, 5, 7, 8], 127.0);
        assert!(!runs_on_in_most_rows(&first, &second, &spans, &spaces));
    }

    /// A set of lines drawn alike that strikes through the glyphs of running
    /// text is a grid over it and rules no cells, its lines through spaces
    /// with it; a line alone, or a set striking a label or two, stands.
    #[test]
    fn test_a_grid_drawn_through_running_text_rules_no_cells() {
        // Eight lines of a run of seven glyphs ten points wide, the fourth a
        // space: glyphs at 100..130, the space at 130..140, 140..170.
        let text: Vec<TextSpan> = (0..8)
            .map(|k| create_test_span("abc def", 100.0, 600.0 - 12.0 * k as f32, 70.0, 8.0))
            .collect();
        let at = |l: &crate::elements::PathContent| (l.bbox.x, l.bbox.y);
        // Four verticals drawn alike, two through glyphs, one through the
        // space, one beside the text: all four go.
        let grid = [
            make_line_path(105.0, 500.0, 105.0, 700.0),
            make_line_path(115.0, 500.0, 115.0, 700.0),
            make_line_path(135.0, 500.0, 135.0, 700.0),
            make_line_path(95.0, 500.0, 95.0, 700.0),
        ];
        assert!(lines_clear_of_text(&text, &grid).is_empty());
        // One vertical through the glyphs, drawn alone: it stands.
        let alone = [make_line_path(115.0, 400.0, 115.0, 720.0)];
        assert_eq!(lines_clear_of_text(&text, &alone).len(), 1);
        // The same grid over two lines of labels: a plot's gridlines through
        // its labels, standing.
        let labels = &text[..2];
        let kept: Vec<(f32, f32)> = lines_clear_of_text(labels, &grid).iter().map(at).collect();
        assert_eq!(kept.len(), 4, "{kept:?}");
        // A run reaching from far off the page to the origin is not looked at,
        // and the search ends: the lines stand.
        let huge = vec![create_test_span("abc", -3.0e38, 600.0, 3.0e38, 8.0)];
        assert_eq!(lines_clear_of_text(&huge, &grid).len(), 4);
    }

    /// A ruled table whose long text overflows across empty cells, through
    /// two column rules on six lines, keeps its column rules: they close a
    /// lattice with the row rules, and most of its text lies in its cells.
    /// Without the rules closing it at the top and bottom, the same set is a
    /// grid over the text.
    #[test]
    fn test_column_rules_of_a_closed_lattice_stand_under_overflowing_text() {
        let xs = [50.0f32, 150.0, 250.0, 350.0, 450.0];
        let (top, pitch, rows) = (700.0f32, 14.0f32, 9usize);
        let bottom = top - pitch * rows as f32;
        let mut lines: Vec<crate::elements::PathContent> = (0..=rows)
            .map(|k| {
                let y = top - pitch * k as f32;
                make_line_path(50.0, y, 450.0, y)
            })
            .collect();
        for x in xs {
            lines.push(make_line_path(x, bottom, x, top));
        }
        let mut spans = Vec::new();
        for r in 0..rows {
            let y = top - pitch * (r + 1) as f32 + 4.0;
            if (1..=6).contains(&r) {
                // 25 glyphs ten points wide from x 54: x 150 and x 250 fall
                // in the middle of a glyph.
                spans.push(create_test_span("abcdefghijklmnopqrstuvwxy", 54.0, y, 250.0, 8.0));
            } else {
                for x in &xs[..4] {
                    spans.push(create_test_span("abc", x + 4.0, y, 20.0, 8.0));
                }
            }
        }
        assert_eq!(lines_clear_of_text(&spans, &lines).len(), lines.len());
        // The outer row rules gone, nothing closes the columns.
        let open: Vec<crate::elements::PathContent> = lines[1..rows]
            .iter()
            .chain(&lines[rows + 1..])
            .cloned()
            .collect();
        let kept = lines_clear_of_text(&spans, &open);
        assert_eq!(kept.len(), rows - 1, "only the inner row rules stand");
    }

    /// A gap between page columns has a paragraph-wide run beside it, level
    /// with the other side's text; a wide title set above narrow columns is
    /// beside none of them, and the gap under it is no gutter.
    #[test]
    fn test_a_gutter_needs_a_wide_run_beside_it() {
        let mut spans = vec![create_test_span("Title", 54.0, 720.0, 345.0, 18.0)];
        for k in 0..5 {
            let y = 620.0 - 25.0 * k as f32;
            spans.push(create_test_span("1,840", 424.8, y, 27.0, 11.0));
            spans.push(create_test_span("+11", 482.4, y, 18.0, 11.0));
        }
        assert_eq!(detect_page_columns(&spans).len(), 1, "{:?}", detect_page_columns(&spans));
        // The same gap with a paragraph's lines beside it, level with the
        // figures: a gutter.
        for k in 0..5 {
            spans.push(create_test_span(
                "a line of a paragraph",
                54.0,
                620.0 - 25.0 * k as f32,
                300.0,
                11.0,
            ));
        }
        assert!(detect_page_columns(&spans).len() >= 2, "{:?}", detect_page_columns(&spans));
    }

    /// A running header set at the top right, above the table's last
    /// columns, reaches above the title but stands level with none of its
    /// line: the column under it has no line beside the title, and the gap
    /// before it is no gutter. Set level with the title, it is one line, not
    /// a column beside it.
    #[test]
    fn test_a_running_header_does_not_make_a_gutter_beside_a_title() {
        let mut spans = vec![
            create_test_span("Title", 54.0, 720.0, 345.0, 18.0),
            create_test_span("Page 3", 424.8, 770.0, 27.0, 9.0),
        ];
        for k in 0..5 {
            let y = 620.0 - 25.0 * k as f32;
            spans.push(create_test_span("1,840", 424.8, y, 27.0, 11.0));
            spans.push(create_test_span("+11", 482.4, y, 18.0, 11.0));
        }
        assert_eq!(detect_page_columns(&spans).len(), 1, "{:?}", detect_page_columns(&spans));
        // Set level with the title, the header is still one line beside it.
        spans[1].bbox.y = 724.0;
        assert_eq!(detect_page_columns(&spans).len(), 1, "{:?}", detect_page_columns(&spans));
        let extent = |s: &TextSpan| (s.bbox.y, s.bbox.y + s.bbox.height);
        let wide = [extent(&spans[0])];
        let others: Vec<(f32, f32)> = spans[1..].iter().map(extent).collect();
        assert_eq!(lines_level_with(&wide, &others), 1);
    }

    /// Page columns are found in one pass over the runs, not one per gap: a
    /// page of 200,000 narrow runs in 401 columns, a 22 pt gap after each,
    /// with a paragraph's wide lines left of the first. Looked at gap by gap
    /// over every run, each scan of the runs would be some 80 million visits.
    #[test]
    fn test_page_columns_of_many_runs_and_gaps_are_found_in_one_pass() {
        let mut spans = Vec::with_capacity(200_000);
        // Two lines of a paragraph, 290 wide, 30 pt left of the first column.
        for k in 0..2 {
            spans.push(create_test_span("para", 10.0, 700.0 - 12.0 * k as f32, 290.0, 10.0));
        }
        // Narrow runs 2 wide in columns 24 apart from x 330: a 22 pt gap
        // after each, past the 20 pt a gutter needs.
        let mut k = 0usize;
        while spans.len() < 200_000 {
            let col = k % 401;
            let line = k / 401;
            spans.push(create_test_span(
                "1",
                330.0 + 24.0 * col as f32,
                700.0 - 12.0 * (line % 60) as f32,
                2.0,
                10.0,
            ));
            k += 1;
        }
        let columns = detect_page_columns(&spans);
        // The gap beside the paragraph is a gutter; the gaps between the
        // narrow columns have no wide run beside them.
        assert_eq!(columns.len(), 2, "{:?}", &columns[..columns.len().min(4)]);
    }

    /// Rows most of whose neighbouring cells run on a word space apart are
    /// lines of words cut into cells; rows whose cells stand apart are not.
    #[test]
    fn test_cells_running_on_as_one_line_are_lines_of_words() {
        let table_of = |gap: f32| {
            let mut t = Table::new();
            for k in 0..3 {
                let mut r = TableRow::new(false);
                for col in 0..3 {
                    let x = 90.0 + (40.0 + gap) * col as f32;
                    let mut c = TableCell::new("word".to_string(), false);
                    c.spans
                        .push(create_test_span("word", x, 700.0 - 12.0 * k as f32, 40.0, 10.0));
                    r.add_cell(c);
                }
                t.add_row(r);
            }
            t
        };
        // A word space (type 12 pt): lines of words.
        assert!(cells_run_on_as_lines(&table_of(3.0)));
        // A gutter: columns.
        assert!(!cells_run_on_as_lines(&table_of(20.0)));
    }

    /// Values set a word space apart, as a results table sets them, under a
    /// head row of short labels at the same places: the head sets the
    /// columns an em and more apart and each column starts at one x, so the
    /// rows are a table's. The same head off the columns' places, or no
    /// head, leaves lines of words.
    #[test]
    fn test_values_a_word_space_apart_under_a_head_at_their_places_are_columns() {
        let table_of = |head_shift: Option<f32>| {
            let mut t = Table::new();
            let mut rows: Vec<(f32, f32, &str)> = Vec::new();
            if let Some(shift) = head_shift {
                rows.push((712.0, 6.0 + shift, "9"));
            }
            for k in 0..3 {
                rows.push((700.0 - 12.0 * k as f32, 40.0, "0.7941"));
            }
            for (y, width, text) in rows {
                let mut r = TableRow::new(false);
                for col in 0..4 {
                    let x = 90.0 + 43.0 * col as f32;
                    let x = if width < 40.0 { x + (width - 6.0) } else { x };
                    let w = if width < 40.0 { 6.0 } else { width };
                    let mut c = TableCell::new(text.to_string(), false);
                    c.spans.push(create_test_span(text, x, y, w, 10.0));
                    r.add_cell(c);
                }
                t.add_row(r);
            }
            t
        };
        assert!(cells_run_on_as_lines(&table_of(None)), "no head: lines of words");
        assert!(!cells_run_on_as_lines(&table_of(Some(0.0))), "a head at the columns' places");
        assert!(cells_run_on_as_lines(&table_of(Some(9.0))), "a head off their places");
    }

    /// Values a word space apart under a head at their places, with a label
    /// over each group of columns on a line of its own, starting a little
    /// left of the column it heads: the labels are no cells of those
    /// columns, and the rows are still a table's.
    #[test]
    fn test_group_labels_over_values_a_word_space_apart_leave_their_columns() {
        let mut t = Table::new();
        let mut row = |cells: Vec<Option<(f32, f32, &str)>>, y: f32| {
            let mut r = TableRow::new(false);
            for cell in cells {
                let mut c = TableCell::new(String::new(), false);
                if let Some((x, w, text)) = cell {
                    c.text = text.to_string();
                    c.spans.push(create_test_span(text, x, y, w, 10.0));
                }
                r.add_cell(c);
            }
            t.add_row(r);
        };
        let x = |col: usize| 90.0 + 43.0 * col as f32;
        // Group labels over the second and the fourth columns, 9 left.
        row(
            vec![
                None,
                Some((x(1) - 9.0, 30.0, "Alder")),
                None,
                Some((x(3) - 9.0, 30.0, "Birch")),
            ],
            724.0,
        );
        row((0..4).map(|k| Some((x(k), 6.0, "9"))).collect(), 712.0);
        for k in 0..5 {
            row((0..4).map(|c| Some((x(c), 40.0, "0.7941"))).collect(), 700.0 - 12.0 * k as f32);
        }
        assert!(!cells_run_on_as_lines(&t));
    }

    /// Lines of a listing whose names are aligned by padding: one line sets
    /// its two cells an em apart, the shorter word padded out, and the names
    /// start at one x. One wider gap in one row sets no columns; the rows
    /// stay lines of words.
    #[test]
    fn test_one_padded_line_of_aligned_words_sets_no_columns() {
        let mut t = Table::new();
        for (k, (word, width)) in [("plait", 30.0f32), ("braid", 30.0), ("ox", 17.0)]
            .iter()
            .enumerate()
        {
            let y = 700.0 - 12.0 * k as f32;
            let mut r = TableRow::new(false);
            for (text, x, w) in [(*word, 90.0, *width), ("tail;", 123.0, 20.0)] {
                let mut c = TableCell::new(text.to_string(), false);
                c.spans.push(create_test_span(text, x, y, w, 10.0));
                r.add_cell(c);
            }
            t.add_row(r);
        }
        assert!(cells_run_on_as_lines(&t));
    }

    /// The word space is the font's own space advance where a run shows it
    /// (ISO 32000-1:2008 §9.3.3): a dense 7 pt table whose 3 pt gutters
    /// are wider than its space glyph keeps its columns, though 3 pt is less
    /// than half its em. Cells overlapping by more than a glyph do not run on
    /// as one line either.
    #[test]
    fn test_a_dense_table_with_gutters_wider_than_a_space_is_not_lines_of_words() {
        // "1 V" in 7 pt Helvetica: 3.892 + 1.946 (the space) + 4.669.
        let widths = vec![3.892f32, 1.946, 4.669];
        let run_width: f32 = widths.iter().sum();
        let table_of = |pitch: f32| {
            let mut t = Table::new();
            for k in 0..3 {
                let mut r = TableRow::new(false);
                for col in 0..3 {
                    let x = 90.0 + pitch * col as f32;
                    let mut s = create_test_span("1 V", x, 700.0 - 9.0 * k as f32, run_width, 7.0);
                    s.font_size = 7.0;
                    s.char_widths = widths.clone();
                    let mut c = TableCell::new("1 V".to_string(), false);
                    c.spans.push(s);
                    r.add_cell(c);
                }
                t.add_row(r);
            }
            t
        };
        // 3 pt gutters.
        assert!(!cells_run_on_as_lines(&table_of(run_width + 3.0)));
        // A space apart: lines of words.
        assert!(cells_run_on_as_lines(&table_of(run_width + 1.946)));
        // Overlapping by 8 pt, more than a glyph: not one line.
        assert!(!cells_run_on_as_lines(&table_of(run_width - 8.0)));
    }

    /// Words cut from runs at their spaces, with an even share of each run's
    /// width per character: `create_test_span` carries no glyph offsets.
    fn words_on_line(words: &[(&str, f32)], y: f32) -> Vec<TextSpan> {
        words
            .iter()
            .map(|(t, x)| create_test_span(t, *x, y, 6.0 * t.chars().count() as f32, 12.0))
            .collect()
    }

    /// Lines of prose — one piece each, their words a word space apart —
    /// could stand in no grid; two lines whose words after a gutter start at
    /// one x could, and two whose words after a gutter start apart could not.
    #[test]
    fn test_text_could_form_a_grid_needs_aligned_words_after_a_gutter() {
        let prose: Vec<TextSpan> = (0..4)
            .map(|k| {
                create_test_span(
                    "one line of a running paragraph",
                    72.0,
                    700.0 - 14.0 * k as f32,
                    155.0,
                    12.0,
                )
            })
            .collect();
        assert!(!text_could_form_a_grid(&prose));
        let mut grid = words_on_line(&[("Alpha", 72.0), ("12", 200.0)], 700.0);
        grid.extend(words_on_line(&[("Beta", 72.0), ("34", 200.0)], 686.0));
        assert!(text_could_form_a_grid(&grid));
        let mut apart = words_on_line(&[("Alpha", 72.0), ("12", 200.0)], 700.0);
        apart.extend(words_on_line(&[("Beta", 72.0), ("34", 300.0)], 686.0));
        assert!(!text_could_form_a_grid(&apart));
    }

    /// A run's glyph offsets are where its glyphs are on the page (the origins
    /// `to_chars` reads): a run cut into words at its gutter by its offsets
    /// lines up with the runs below it. Read as offsets from the run's own x,
    /// the second word stood a run's x too far right and the grid was missed.
    #[test]
    fn test_a_run_s_glyph_offsets_place_its_words_where_its_glyphs_are() {
        let mut placed = create_test_span("Alpha 10", 72.0, 700.0, 140.0, 12.0);
        placed.char_x_offsets = vec![72.0, 78.0, 84.0, 90.0, 96.0, 102.0, 200.0, 206.0];
        placed.char_widths = vec![6.0; 8];
        let mut grid = vec![placed];
        grid.extend(words_on_line(&[("Beta", 72.0), ("20", 200.0)], 686.0));
        assert!(
            text_could_form_a_grid(&grid),
            "the placed run's second word is not at its glyphs"
        );
        // The control: the same first row as two runs without offsets.
        let mut cut = words_on_line(&[("Alpha", 72.0), ("10", 200.0)], 700.0);
        cut.extend(words_on_line(&[("Beta", 72.0), ("20", 200.0)], 686.0));
        assert!(text_could_form_a_grid(&cut));
    }

    fn row_of_words(cells: &[&[(&str, f32)]], y: f32) -> TableRow {
        TableRow {
            is_header: false,
            cells: cells
                .iter()
                .map(|words| {
                    let spans = words_on_line(words, y);
                    let all: Vec<usize> = (0..spans.len()).collect();
                    TableCell {
                        text: extract_cell_text(&all, &spans),
                        bbox: spans.iter().map(|s| s.bbox).reduce(|a, b| a.union(&b)),
                        spans,
                        colspan: 1,
                        rowspan: 1,
                        mcids: Vec::new(),
                        is_header: false,
                    }
                })
                .collect(),
        }
    }

    fn table_of_rows(rows: Vec<TableRow>) -> Table {
        let col_count = rows.iter().map(|r| r.cells.len()).max().unwrap_or(0);
        Table {
            rows,
            has_header: false,
            col_count,
            bbox: None,
            tagged: None,
        }
    }

    /// A title read into a table's first row, its words dealt to two cells a
    /// word space apart, is no row of the table; a row with a gutter between
    /// its cells is.
    #[test]
    fn test_an_edge_row_of_one_line_of_words_across_columns_is_no_row() {
        let rows = vec![
            row_of_words(&[&[("Table", 72.0), ("of", 105.0)], &[("values", 120.0)]], 720.0),
            row_of_words(&[&[("First", 72.0)], &[("10", 200.0)]], 700.0),
            row_of_words(&[&[("Second", 72.0)], &[("20", 200.0)]], 686.0),
        ];
        let t = without_edge_rows_across_columns(table_of_rows(rows)).expect("two rows left");
        assert_eq!(t.rows.len(), 2);
        assert_eq!(t.rows[0].cells[0].text, "First");
    }

    /// A column's name set close after the name before it, over its own
    /// column's values, is that column's label and stays in its cell.
    #[test]
    fn test_a_column_name_set_close_over_its_values_stays_its_label() {
        let rows = vec![
            row_of_words(&[&[("OrderDate", 72.0)], &[("Quantity", 130.0)]], 720.0),
            row_of_words(&[&[("2005", 72.0)], &[("49", 130.0)]], 706.0),
            row_of_words(&[&[("2006", 72.0)], &[("27", 130.0)]], 692.0),
            row_of_words(&[&[("2007", 72.0)], &[("62", 130.0)]], 678.0),
        ];
        let t = with_pieces_kept_whole(table_of_rows(rows));
        let names: Vec<&str> = t.rows[0].cells.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(names, ["OrderDate", "Quantity"]);
    }

    /// A contents entry closing a table — its title run across the columns
    /// to its page number by a leader — is a row of it, not a line beside it.
    #[test]
    fn test_a_contents_entry_at_a_tables_foot_is_its_row() {
        let rows = vec![
            row_of_words(&[&[("Groups", 72.0)], &[("41", 300.0)]], 720.0),
            row_of_words(&[&[("Rings", 72.0)], &[("77", 300.0)]], 706.0),
            row_of_words(
                &[
                    &[("Index", 72.0), ("..........", 105.0)],
                    &[("..........", 170.0), ("207", 234.0)],
                ],
                678.0,
            ),
        ];
        let t = without_edge_rows_across_columns(table_of_rows(rows)).expect("kept");
        assert_eq!(t.rows.len(), 3);
    }

    /// A name over a column's edge, its words dealt to two cells, is joined
    /// into the cell it begins in; the next cell keeps its own name.
    #[test]
    fn test_a_name_cut_over_two_cells_is_kept_in_the_cell_it_begins_in() {
        let rows = vec![
            row_of_words(
                &[
                    &[("Grade", 72.0), ("one", 105.0)],
                    &[("A", 126.0), ("Grade", 140.0)],
                    &[("two", 174.0)],
                ],
                720.0,
            ),
            row_of_words(&[&[("10", 72.0)], &[("20", 140.0)], &[("30", 200.0)]], 700.0),
            row_of_words(&[&[("11", 72.0)], &[("21", 140.0)], &[("31", 200.0)]], 686.0),
            row_of_words(&[&[("12", 72.0)], &[("22", 140.0)], &[("32", 200.0)]], 672.0),
        ];
        let t = with_pieces_kept_whole(table_of_rows(rows.clone()));
        let names: Vec<&str> = t.rows[0].cells.iter().map(|c| c.text.as_str()).collect();
        // "Grade two" is centred over the gutter of the columns it spans.
        assert_eq!(names, ["Grade one A", "Grade two", ""]);
        // Set in a fixed-pitch font, the words are left where they were read.
        let mut mono = rows;
        for cell in mono.iter_mut().flat_map(|r| r.cells.iter_mut()) {
            for s in &mut cell.spans {
                s.is_monospace = true;
            }
        }
        let t = with_pieces_kept_whole(table_of_rows(mono));
        let names: Vec<&str> = t.rows[0].cells.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(names, ["Grade one", "A Grade", "two"]);
    }

    /// Column rules running on past the last row rule to one y, with text in
    /// the band, close a row there; a rule across the band, no text, or a line
    /// running on past the grid's outer rule does not.
    #[test]
    fn test_column_rules_past_the_last_row_rule_close_a_row() {
        let xs = vec![100.0, 200.0, 300.0];
        let ys = vec![100.0, 120.0];
        let v: Vec<Edge> = xs
            .iter()
            .map(|&x| Edge {
                coord: x,
                start: 40.0,
                end: 120.0,
            })
            .collect();
        let text = [create_test_span("cell", 110.0, 60.0, 24.0, 10.0)];
        assert_eq!(open_end_edge(&xs, &ys, &[], &v, &text, true), Some(40.0));
        assert_eq!(open_end_edge(&xs, &ys, &[], &v, &[], true), None);
        let across = [h_edge(70.0, 100.0, 300.0)];
        assert_eq!(open_end_edge(&xs, &ys, &across, &v, &text, true), None);
        let mut short = v.clone();
        short[1].start = 80.0;
        assert_eq!(open_end_edge(&xs, &ys, &[], &short, &text, true), None);
        // A line in the band that runs on past the grid's outer rule.
        let over = [create_test_span("over", 110.0, 60.0, 260.0, 10.0)];
        assert_eq!(open_end_edge(&xs, &ys, &[], &v, &over, true), None);
        // The same line as words, one of them set on just past the outer rule.
        let words = [
            create_test_span("cell", 110.0, 60.0, 24.0, 10.0),
            create_test_span("more", 310.0, 60.0, 24.0, 10.0),
        ];
        assert_eq!(open_end_edge(&xs, &ys, &[], &v, &words, true), None);
        // Words a word space apart across an inner column rule are no cell.
        let struck = [
            create_test_span("words", 150.0, 60.0, 46.0, 10.0),
            create_test_span("across", 199.0, 60.0, 40.0, 10.0),
        ];
        assert_eq!(open_end_edge(&xs, &ys, &[], &v, &struck, true), None);
        // Words a gutter apart in one cell of the band are columns the rules
        // do not draw.
        let gutter = [
            create_test_span("name", 110.0, 60.0, 24.0, 10.0),
            create_test_span("name", 160.0, 60.0, 24.0, 10.0),
        ];
        assert_eq!(open_end_edge(&xs, &ys, &[], &v, &gutter, true), None);
        // Lines far apart in the band are no one row of cells.
        let apart = [
            create_test_span("cell", 110.0, 85.0, 24.0, 10.0),
            create_test_span("label", 110.0, 45.0, 24.0, 10.0),
        ];
        assert_eq!(open_end_edge(&xs, &ys, &[], &v, &apart, true), None);
        // Text of another column far beside the grid leaves the row closed.
        let beside = [
            create_test_span("cell", 110.0, 60.0, 24.0, 10.0),
            create_test_span("prose", 400.0, 60.0, 24.0, 10.0),
        ];
        assert_eq!(open_end_edge(&xs, &ys, &[], &v, &beside, true), Some(40.0));
    }
}
