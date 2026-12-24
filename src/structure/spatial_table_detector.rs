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
/// `table`: a vertical line that the text of fewer than a quarter of its rows
/// crosses, or of a quarter with the first row among them — the text of one
/// column ending left of it, the next column's beginning right of it. A
/// table's columns stand so, a wrapped header label reaching over its
/// neighbour at most; centred lines of a title page, a word of one line across
/// another line's gap, have no such line. With three rows or fewer no row may
/// cross. Every pair of neighbouring columns needs such a gutter, save one in
/// a table whose other columns — three pairs or more — stand apart. Cells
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
    // the left column's text ends and the right column's begins, and whether
    // the row is the table's first.
    let pair_rows: Vec<Vec<(Option<f32>, Option<f32>, bool)>> = filled
        .windows(2)
        .map(|w| {
            rows.iter()
                .enumerate()
                .filter(|(_, r)| r[w[0]].is_some() || r[w[1]].is_some())
                .map(|(i, r)| (r[w[0]].map(|e| e.1), r[w[1]].map(|e| e.0), i == 0))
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
            // The line crossed by the fewest rows lies at one of the edges.
            used.iter()
                .flat_map(|&(end, start, _)| end.into_iter().chain(start))
                .any(|x| {
                    let crosses = |&(end, start, _): &(Option<f32>, Option<f32>, bool)| {
                        end.is_some_and(|e| e > x + 0.5) || start.is_some_and(|b| b < x - 0.5)
                    };
                    let crossed = used.iter().filter(|row| crosses(row)).count();
                    // A full quarter only with the header among them: one of
                    // four lines that runs over the gap below another line is
                    // no wrapped label.
                    4 * crossed < used.len()
                        || (4 * crossed == used.len() && used[0].2 && crosses(&used[0]))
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

/// Whether `row` is one cell with text as wide as `table`: the band a table's
/// title is set in, above its columns.
fn is_title_band(row: &TableRow, table: &crate::geometry::Rect) -> bool {
    let [cell] = row.cells.as_slice() else {
        return false;
    };
    !crate::utils::is_blank(&cell.text)
        && cell
            .bbox
            .is_some_and(|b| (b.x - table.x).abs() <= 1.0 && (b.width - table.width).abs() <= 1.0)
}

/// Give a table that is its header alone the text rows set under it.
///
/// The header is up to `max_header_rows` rows of drawn cells: one for a
/// grid of closed boxes, whose second row would be a body row of its own, and
/// up to three for a header open at its sides, where group labels stand over
/// the columns they span. A title band, one cell across the whole table above
/// the others, names the table and is not counted; two rows must follow then.
/// The header's columns are the cells along its foot.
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
        let title_bands = table
            .rows
            .iter()
            .take(1)
            .filter(|row| is_title_band(row, &bbox))
            .count();
        let header = &table.rows[title_bands..];
        if header.is_empty() || header.len() > max_header_rows || table.tagged.is_some() {
            continue;
        }
        // The header's columns: the boxes of the cells along its foot, left
        // to right — the last row's, and those of the cells above that span
        // down to it. They must tile the foot without overlapping.
        let foot = bbox.y;
        let mut cols: Vec<(f32, f32)> = header
            .iter()
            .flat_map(|r| r.cells.iter())
            .filter_map(|c| c.bbox)
            .filter(|b| (b.y - foot).abs() <= 1.0)
            .map(|b| (b.x, b.x + b.width))
            .collect();
        cols.sort_by(|a, b| a.0.total_cmp(&b.0));
        let foot_height = header
            .iter()
            .flat_map(|r| r.cells.iter())
            .filter_map(|c| c.bbox)
            .filter(|b| (b.y - foot).abs() <= 1.0)
            .map(|b| b.height)
            .fold(f32::INFINITY, f32::min);
        let header_runs: Vec<&TextSpan> = header
            .iter()
            .flat_map(|r| r.cells.iter())
            .flat_map(|c| c.spans.iter())
            .filter(|s| !crate::utils::is_blank(&s.text))
            .collect();
        let tiled = cols.windows(2).all(|w| w[1].0 >= w[0].1 - 1.0);
        if cols.len() < 2 || !tiled || header_runs.len() < 2 {
            continue;
        }
        if header.len() == 1 && cols.len() != header[0].cells.len() {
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
        // A form's box as wide as the form stands over smaller ones as a title
        // stands over its labels, and one line of text may follow it by
        // chance.
        if rows.len() <= title_bands {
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
#[path = "_tests/spatial_table_detector__tests.rs"]
mod tests;
