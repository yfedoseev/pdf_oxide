//! Table extraction from PDF structure tree.
//!
//! Implements table detection and reconstruction according to ISO 32000-1:2008 Section 14.8.4.3.4
//! (Table Elements).
//!
//! Table structure hierarchy:
//! - Table: Top-level container
//!   - THead: Optional header row group
//!   - TBody: One or more body row groups
//!   - TFoot: Optional footer row group
//! - TR: Table row (contains TH and/or TD cells)
//!   - TH: Table header cell
//!   - TD: Table data cell

use crate::error::Error;
use crate::geometry::Rect;
use crate::layout::{Color, FontWeight, TextBlock, TextSpan};
use crate::structure::types::{StructChild, StructElem, StructType};
use std::collections::{HashMap, HashSet};

/// A complete extracted table with rows and optional header information.
#[derive(Debug, Clone)]
pub struct Table {
    /// Rows of the table (alternating between header and body rows)
    pub rows: Vec<TableRow>,

    /// Whether the table has an explicit header section
    pub has_header: bool,

    /// Number of columns (inferred from first row)
    pub col_count: usize,

    /// Bounding box of the table region (used to exclude table spans from normal rendering)
    pub bbox: Option<Rect>,

    /// What the structure tree says about the table beyond its text: set only
    /// for a table read from a structure element.
    pub tagged: Option<TaggedTableInfo>,
}

/// Which cells a header cell labels (`/Scope`, ISO 32000-1:2008 §14.8.5.7,
/// Table 349).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellScope {
    /// The cell labels the cells of its row.
    Row,
    /// The cell labels the cells of its column.
    Column,
    /// The cell labels both its row and its column.
    Both,
}

/// Structure-tree facts about one cell of a tagged table.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TaggedCellInfo {
    /// `/Scope` of a header cell.
    pub scope: Option<CellScope>,
    /// `/Headers`: the IDs of the header cells this cell belongs to.
    pub headers: Vec<String>,
    /// `/ID` of the cell, the target of other cells' `/Headers`.
    pub id: Option<String>,
}

/// Structure-tree facts about a tagged table.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TaggedTableInfo {
    /// `/Summary` (Table 349) of the table element.
    pub summary: Option<String>,
    /// Per row, per cell, parallel to `Table::rows` and `TableRow::cells`.
    pub cells: Vec<Vec<TaggedCellInfo>>,
}

/// A single row in a table.
#[derive(Debug, Clone)]
pub struct TableRow {
    /// Cells in this row
    pub cells: Vec<TableCell>,

    /// Whether this is a header row
    pub is_header: bool,
}

/// A single cell in a table.
#[derive(Debug, Clone)]
pub struct TableCell {
    /// Text content of the cell
    pub text: String,

    /// Original text spans that make up this cell's content, with
    /// font/style metadata preserved for format-aware rendering.
    pub spans: Vec<crate::model::TextSpan>,

    /// Number of columns this cell spans (default 1)
    pub colspan: u32,

    /// Number of rows this cell spans (default 1)
    pub rowspan: u32,

    /// MCID values that make up this cell's content
    pub mcids: Vec<u32>,

    /// Bounding box of the cell (v0.3.14)
    pub bbox: Option<Rect>,

    /// Whether this is a header cell
    pub is_header: bool,
}

impl Default for Table {
    fn default() -> Self {
        Self::new()
    }
}

impl Table {
    /// Create a new extracted table
    pub fn new() -> Self {
        Self {
            rows: Vec::new(),
            has_header: false,
            col_count: 0,
            bbox: None,
            tagged: None,
        }
    }

    /// Check whether this table looks like a real data grid as opposed to
    /// spurious spatial output (form layouts, label-colon-value pairs).
    ///
    /// A real grid (per an earlier report Step 4) has:
    /// - ≥2 rows
    /// - ≥2 columns
    /// - Consistent column population: at least 50% of rows must have
    ///   at least 2 non-empty cells. Filters out the common
    ///   form-as-table false positive where rows look like
    ///   `| Single label, all other slots empty | | | |`.
    pub fn is_real_grid(&self) -> bool {
        if self.col_count < 2 || self.rows.len() < 2 {
            return false;
        }
        let rows_with_two_or_more_filled_cells = self
            .rows
            .iter()
            .filter(|r| r.cells.iter().filter(|c| !c.text.trim().is_empty()).count() >= 2)
            .count();
        let ratio = rows_with_two_or_more_filled_cells as f32 / self.rows.len() as f32;

        // Wide tables (≥ 8 columns) are high-risk false positives: prose sentences
        // can be split into many single-phrase cells by decorative rule lines.
        // Real wide data tables have most rows densely filled (≥ 60% of columns);
        // prose-split false tables have highly variable row fill counts (some rows
        // have 1-2 filled cells, others have 10+), so the fraction of "dense" rows
        // is well below 70%.
        //
        // Exception: a consolidated multi-row table (issue 486) can contain a mix
        // of dense data rows and sparse header / multi-row-label rows.  The sparse
        // rows are legitimate table content (column headers split across multiple
        // visual rows, lane-count labels that only appear on the first row of a
        // sub-group), so a strict dense-row ratio rejects real tables.  Accept the
        // table if it has BOTH enough dense rows in absolute terms (≥ half the
        // column count) AND a meaningful dense-row ratio (≥ 40 %).
        // A table is wide by its columns of data: a column empty in every
        // row between columns filled down the table (a strip of padding
        // between painted cells) holds no data; prose cut into cells fills
        // its columns here and there, and every column counts.
        let width = self.columns_holding_text();
        if width >= 8 {
            let min_dense = ((width as f32 * 0.6) as usize).max(2);
            let dense_rows = self
                .rows
                .iter()
                .filter(|r| {
                    r.cells.iter().filter(|c| !c.text.trim().is_empty()).count() >= min_dense
                })
                .count();
            let dense_row_ratio = dense_rows as f32 / self.rows.len() as f32;
            if self.rows.len() >= 3 && ratio >= 0.7 && dense_row_ratio >= 0.70 {
                return true;
            }
            // Consolidated-table path: accept tables with many absolutely-dense
            // rows alongside sparse header/label rows (issue 486).
            let min_absolute_dense = (width / 2).max(3);
            if dense_rows >= min_absolute_dense && dense_row_ratio >= 0.40 {
                return true;
            }
            // A statement of changes in equity is wide and sparse by nature:
            // each row a label and two to four of its amount columns. What
            // tells it from prose split into cells is what fills them — past
            // the label column, amounts and nil dashes, where prose is words.
            return self.rows.len() >= 4
                && ratio >= 0.6
                && self.value_cells_are_amounts()
                && self.rows_are_labelled();
        }

        ratio >= 0.5
    }

    /// Whether the table is only a form's entry places: some cell holds
    /// runs found on the page that are all blank (spaces set for an entry),
    /// and every other cell holds such runs or marks nothing (a widget's
    /// field, an empty cell). A cell with text, or one marking content that
    /// is no run (a figure's image), keeps the table.
    pub fn marks_only_blank_runs(&self) -> bool {
        let cells = || self.rows.iter().flat_map(|r| r.cells.iter());
        let blank_run = |c: &TableCell| !c.spans.is_empty() && c.text.trim().is_empty();
        let marks_nothing = |c: &TableCell| c.mcids.is_empty() && c.spans.is_empty();
        cells().any(blank_run) && cells().all(|c| blank_run(c) || marks_nothing(c))
    }

    /// How wide the table is by its columns of data: when every column
    /// that holds text holds it down the table (in every row, or all but
    /// one, a head), the columns empty in every row are strips between
    /// them and are not counted; otherwise every column counts. Cells are
    /// placed at their columns as [`Self::placements`] places them.
    fn columns_holding_text(&self) -> usize {
        let (placed, width) = self.placements();
        let mut filled = vec![0usize; width.max(self.col_count)];
        for row in &placed {
            for &(col, cell) in row {
                if !cell.text.trim().is_empty() {
                    let span = (cell.colspan as usize).max(1);
                    for f in filled.iter_mut().skip(col).take(span) {
                        *f += 1;
                    }
                }
            }
        }
        // Filled down a table of a few rows at least: in two or three rows
        // every column is "filled down" by chance.
        let rows = placed.len();
        let holding: Vec<usize> = filled.iter().copied().filter(|&n| n > 0).collect();
        if rows >= 4 && holding.iter().all(|&n| n + 1 >= rows) {
            holding.len()
        } else {
            self.col_count
        }
    }

    /// Whether most rows open with a text label: a statement names every
    /// row, where a chart's tick labels, read as a table, are numbers.
    fn rows_are_labelled(&self) -> bool {
        let labelled = self
            .rows
            .iter()
            .filter(|r| {
                r.cells.first().is_some_and(|c| {
                    let t = c.text.trim();
                    t.chars().filter(|c| c.is_alphabetic()).count() >= 2
                })
            })
            .count();
        labelled * 5 >= self.rows.len() * 3
    }

    /// Whether at least 70% of the filled cells past each row's first are
    /// amounts: digits with `, . ( ) - − %`, or a nil dash on its own.
    fn value_cells_are_amounts(&self) -> bool {
        let is_amount = |t: &str| {
            matches!(t, "-" | "\u{2013}" | "\u{2014}" | "\u{2212}")
                || (t.chars().any(crate::text::numerals::is_digit)
                    && t.chars().all(|c| {
                        crate::text::numerals::is_digit(c)
                            || matches!(c, '(' | ')')
                            || (crate::text::numerals::is_number_mark(c) && !c.is_whitespace())
                    }))
        };
        let (mut filled, mut amounts) = (0usize, 0usize);
        for row in &self.rows {
            for cell in row.cells.iter().skip(1) {
                let t = cell.text.trim();
                if t.is_empty() {
                    continue;
                }
                filled += 1;
                if is_amount(t) {
                    amounts += 1;
                }
            }
        }
        filled > 0 && amounts * 10 >= filled * 7
    }

    /// Each row's cells with the column each starts at, and the table's
    /// width in columns.
    ///
    /// A cell spanning rows is written once, in its first row; the rows it
    /// covers carry no cell for those columns. Placing a row's cells one
    /// after another from column 0 therefore shifts every cell under a
    /// rowspan left. Cells are placed as HTML's table model places them:
    /// each at the first column no cell from a row above still covers.
    pub(crate) fn placements(&self) -> (Vec<Vec<(usize, &TableCell)>>, usize) {
        // For each column, how many more rows a cell above still covers.
        let mut covered: Vec<u32> = Vec::new();
        let mut width = 0;
        let mut rows = Vec::with_capacity(self.rows.len());
        for row in &self.rows {
            let mut placed = Vec::with_capacity(row.cells.len());
            let mut col = 0;
            for cell in &row.cells {
                while covered.get(col).is_some_and(|&n| n > 0) {
                    col += 1;
                }
                let span = cell.colspan.max(1) as usize;
                if covered.len() < col + span {
                    covered.resize(col + span, 0);
                }
                for c in &mut covered[col..col + span] {
                    *c = cell.rowspan.max(1);
                }
                placed.push((col, cell));
                col += span;
            }
            width = width
                .max(col)
                .max(covered.iter().rposition(|&n| n > 0).map_or(0, |i| i + 1));
            // This row is done: every cover counts one row down.
            for c in &mut covered {
                *c = c.saturating_sub(1);
            }
            rows.push(placed);
        }
        (rows, width)
    }

    /// Render the table as clean, space-padded plain text.
    pub fn render_text(&self) -> String {
        self.render_text_with(None, false)
    }

    /// [`Self::render_text`], a cell's wrap closed with the page's own
    /// witnesses: `attested` as given (the compounds the page draws
    /// mid-line, its tables' runs among them); when `None`, the compounds
    /// this table's own cells draw mid-line. `hyphens_declared`: whether the
    /// document declares its hyphens (ISO 32000-1:2008 §14.8.2.2.3).
    pub(crate) fn render_text_with(
        &self,
        attested: Option<&std::collections::HashSet<String>>,
        hyphens_declared: bool,
    ) -> String {
        let (placed, width) = self.placements();
        let col_count = self.col_count.max(width);
        if col_count == 0 || self.rows.is_empty() {
            return String::new();
        }

        // Each cell's lines, gathered once: the widths and the rows read them.
        let cell_lines_of: Vec<Vec<Vec<(Option<f32>, String)>>> = placed
            .iter()
            .map(|row| row.iter().map(|&(_, cell)| cell_lines(cell)).collect())
            .collect();

        // Calculate column widths from cell content
        let mut col_widths = vec![0usize; col_count];
        for (row, row_lines) in placed.iter().zip(&cell_lines_of) {
            for (&(col, cell), lines) in row.iter().zip(row_lines) {
                if cell.colspan <= 1 && col < col_count {
                    // The widest line: a cell of several lines is written a
                    // line at a time (see below).
                    let text_lines = cell
                        .text
                        .trim()
                        .split('\n')
                        .map(|l| l.trim().chars().count());
                    let run_lines = lines.iter().map(|(_, t)| t.chars().count());
                    let w = text_lines.chain(run_lines).max().unwrap_or(0);
                    col_widths[col] = col_widths[col].max(w);
                }
            }
        }

        // The compounds the table draws mid-line, gathered when a wrap first
        // asks: witnesses that a hyphen at a cell's line end is the word's.
        let witnesses = std::cell::OnceCell::new();
        let attested = || {
            attested.unwrap_or_else(|| {
                witnesses.get_or_init(|| {
                    let mut set = std::collections::HashSet::new();
                    crate::pipeline::converters::hyphenated_words_drawn_mid_line(
                        self.rows
                            .iter()
                            .flat_map(|r| &r.cells)
                            .flat_map(|c| &c.spans),
                        &mut set,
                    );
                    set
                })
            })
        };
        // A row whose cells stand on several baselines, each cell's text by
        // the row line it is written on (see below), its wraps closed; the
        // columns widened to the lines as written.
        let by_lines: Vec<Option<Vec<Vec<String>>>> = placed
            .iter()
            .zip(&cell_lines_of)
            .map(|(row, lines)| {
                let row_cells: Vec<&TableCell> = row.iter().map(|&(_, cell)| cell).collect();
                let baselines = row_baselines(&row_cells, lines);
                if baselines.len() <= 1 {
                    return None;
                }
                let mut by_slot: Vec<Vec<String>> = lines
                    .iter()
                    .map(|l| {
                        let mut slots = vec![String::new(); baselines.len()];
                        for ((_, t), slot) in l.iter().zip(line_slots(l, &baselines)) {
                            if !slots[slot].is_empty() {
                                slots[slot].push(' ');
                            }
                            slots[slot].push_str(t);
                        }
                        slots
                    })
                    .collect();
                close_wraps_read_after_another_cell(&mut by_slot, attested, hyphens_declared);
                for (&(col, cell), slots) in row.iter().zip(&by_slot) {
                    if cell.colspan <= 1 && col < col_count {
                        let w = slots.iter().map(|t| t.chars().count()).max().unwrap_or(0);
                        col_widths[col] = col_widths[col].max(w);
                    }
                }
                Some(by_slot)
            })
            .collect();

        // Ensure minimum width of 2 per column
        for w in &mut col_widths {
            if *w < 2 {
                *w = 2;
            }
        }

        // Trim trailing empty columns (no non-empty cell contributes content
        // to that column, including cells with colspan > 1 that cover it).
        let effective_cols = {
            let mut eff = col_widths.len();
            while eff > 0 {
                let col = eff - 1;
                let all_empty = placed.iter().all(|row| {
                    row.iter().all(|&(start, cell)| {
                        let covers = start <= col && col < start + cell.colspan.max(1) as usize;
                        !covers || cell.text.trim().is_empty()
                    })
                });
                if all_empty {
                    eff -= 1;
                } else {
                    break;
                }
            }
            eff
        };
        if effective_cols == 0 {
            return String::new();
        }
        let col_widths = &col_widths[..effective_cols];

        // A column is right-aligned where its cells are drawn so: the runs of
        // each cell end the same distance from the cell's right edge, and
        // begin different distances from its left. This is a layout
        // heuristic: the specification places each run by its text matrix
        // (§9.4.4) and has no alignment of its own, so the page's geometry is
        // what says how the text in a cell is aligned, whatever the characters
        // are. A cell with no measurable runs or box says nothing, a column of
        // fewer than two measured cells is left-aligned, and so is a column
        // whose cells are all one width, which left and right alignment draw
        // alike.
        let is_right_aligned: Vec<bool> = (0..effective_cols)
            .map(|c| {
                let mut lefts: Vec<f32> = Vec::new();
                let mut rights: Vec<f32> = Vec::new();
                let mut sizes: Vec<f32> = Vec::new();
                for row in &placed {
                    for &(start, cell) in row {
                        if start != c || cell.colspan > 1 || cell.text.trim().is_empty() {
                            continue;
                        }
                        let Some(bbox) = cell.bbox else {
                            return false;
                        };
                        let runs: Vec<&TextSpan> = cell
                            .spans
                            .iter()
                            .filter(|s| !s.text.trim().is_empty())
                            .collect();
                        if runs.is_empty() {
                            return false;
                        }
                        let first = runs
                            .iter()
                            .map(|s| s.bbox.left())
                            .fold(f32::INFINITY, f32::min);
                        let last = runs
                            .iter()
                            .map(|s| s.bbox.right())
                            .fold(f32::NEG_INFINITY, f32::max);
                        lefts.push(first - bbox.left());
                        rights.push(bbox.right() - last);
                        sizes.extend(runs.iter().map(|s| s.font_size));
                    }
                }
                if lefts.len() < 2 || sizes.is_empty() {
                    return false;
                }
                sizes.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
                let tolerance = 0.25 * sizes[sizes.len() / 2];
                let spread = |v: &[f32]| {
                    v.iter().copied().fold(f32::NEG_INFINITY, f32::max)
                        - v.iter().copied().fold(f32::INFINITY, f32::min)
                };
                let (left_spread, right_spread) = (spread(&lefts), spread(&rights));
                right_spread.is_finite()
                    && left_spread.is_finite()
                    && right_spread <= tolerance
                    && left_spread > tolerance
            })
            .collect();

        let mut output = String::new();

        // A row whose cells stand on several baselines — a two-line label
        // beside one-line values, or a coarse ruled box holding lines of a
        // table of its own — is written a line at a time: on each baseline,
        // the line every cell has there, in its column, as the page sets
        // them side by side. Written a cell at a time, each cell's lines
        // went down the page under one another and a row of columns came
        // out as columns of lines.
        let format_cell = |col: usize, colspan: u32, text: &str| -> String {
            // For colspan > 1, calculate merged width
            let width = if colspan > 1 {
                let end = (col + colspan as usize).min(effective_cols);
                let base: usize = col_widths[col..end].iter().sum();
                // Add 2 spaces per gap between merged columns
                base + (end - col).saturating_sub(1) * 2
            } else {
                col_widths[col]
            };
            if colspan <= 1 && is_right_aligned[col] {
                pad_to(text, width, true)
            } else {
                pad_to(text, width, false)
            }
        };
        for (row, written) in placed.iter().zip(&by_lines) {
            if let Some(by_slot) = written {
                for slot in 0..by_slot.first().map_or(0, Vec::len) {
                    let mut cells_text = Vec::new();
                    let mut next = 0;
                    for (k, &(col, cell)) in row.iter().enumerate() {
                        while next < col && next < effective_cols {
                            cells_text.push(" ".repeat(col_widths[next].min(MAX_PADDED_WIDTH)));
                            next += 1;
                        }
                        let on_line = by_slot[k][slot].as_str();
                        if col < effective_cols {
                            cells_text.push(format_cell(col, cell.colspan, on_line));
                        } else {
                            cells_text.push(on_line.to_string());
                        }
                        next = col + cell.colspan.max(1) as usize;
                    }
                    let line = cells_text.join("  ");
                    if !line.trim().is_empty() {
                        output.push_str(line.trim_end());
                        output.push('\n');
                    }
                }
                continue;
            }
            let mut cells_text = Vec::new();
            let mut next = 0;
            for &(col, cell) in row {
                // Columns a cell from a row above covers are blank here.
                while next < col && next < effective_cols {
                    cells_text.push(" ".repeat(col_widths[next].min(MAX_PADDED_WIDTH)));
                    next += 1;
                }
                let text = cell.text.trim();
                if col < effective_cols {
                    // For colspan > 1, calculate merged width
                    let width = if cell.colspan > 1 {
                        let end = (col + cell.colspan as usize).min(effective_cols);
                        let base: usize = col_widths[col..end].iter().sum();
                        // Add 2 spaces per gap between merged columns
                        base + (end - col).saturating_sub(1) * 2
                    } else {
                        col_widths[col]
                    };
                    let formatted = if cell.colspan <= 1 && is_right_aligned[col] {
                        pad_to(text, width, true)
                    } else {
                        pad_to(text, width, false)
                    };
                    cells_text.push(formatted);
                } else {
                    cells_text.push(text.to_string());
                }
                next = col + cell.colspan.max(1) as usize;
            }
            output.push_str(cells_text.join("  ").trim_end());
            output.push('\n');
        }

        output
    }

    /// Add a row to the table
    pub fn add_row(&mut self, row: TableRow) {
        if self.col_count == 0 && !row.cells.is_empty() {
            self.col_count = row.cells.len();
        }
        self.rows.push(row);
    }

    /// Add a row read from a structure element together with its cells'
    /// structure-tree facts.
    fn add_tagged_row(&mut self, row: TableRow, infos: Vec<TaggedCellInfo>) {
        self.add_row(row);
        if let Some(tagged) = self.tagged.as_mut() {
            tagged.cells.push(infos);
        }
    }

    /// Check if table is empty
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

/// How far apart, in ems of the larger run, two runs' baselines stand and
/// still share a line of a table row: a superscript beside its word, a
/// larger figure centred beside a label, are on the label's line.
const BASELINE_TOL_EM: f32 = 0.5;

/// A cell's text a line at a time, with the baseline each line stands on:
/// its runs grouped by baseline, top line first. Where the cell's own text
/// has as many lines, those are the lines — the text was joined from the
/// runs with care (no space inside a word drawn in two runs, none between
/// ideographs, right-to-left words in reading order) — otherwise each
/// line's runs left to right. A cell with no runs gives its text's lines
/// with no baseline.
fn cell_lines(cell: &TableCell) -> Vec<(Option<f32>, String)> {
    crate::work::add(crate::work::Work::CellLineGathers, 1);
    let text_lines: Vec<&str> = cell.text.trim().split('\n').map(str::trim).collect();
    // Runs turned alike off the upright (§9.4.2) are not lines by page y:
    // the cell's text reads them in their own frame.
    let turned = |s: &crate::model::TextSpan| {
        let r = s.rotation_degrees.rem_euclid(360.0);
        r > 0.5 && r < 359.5
    };
    let turned_alike = cell.spans.first().is_some_and(|f| {
        turned(f)
            && cell
                .spans
                .iter()
                .all(|s| (s.rotation_degrees - f.rotation_degrees).abs() <= 0.5)
    });
    if cell.spans.is_empty() || turned_alike {
        return text_lines
            .into_iter()
            .map(|l| (None, l.to_string()))
            .collect();
    }
    let mut runs: Vec<&crate::model::TextSpan> = cell
        .spans
        .iter()
        .filter(|s| !s.text.trim().is_empty())
        .collect();
    runs.sort_by(|a, b| {
        crate::utils::safe_float_cmp(b.bbox.y, a.bbox.y)
            .then(crate::utils::safe_float_cmp(a.bbox.x, b.bbox.x))
    });
    let mut lines: Vec<(f32, f32, Vec<&crate::model::TextSpan>)> = Vec::new();
    for run in runs {
        let tol = BASELINE_TOL_EM * run.font_size.max(1.0);
        // The runs come top line first: a run is on the last line or starts
        // the next.
        match lines
            .last_mut()
            .filter(|(y, size, _)| (*y - run.bbox.y).abs() <= tol.max(BASELINE_TOL_EM * *size))
        {
            Some((_, size, l)) => {
                *size = size.max(run.font_size);
                l.push(run)
            },
            None => lines.push((run.bbox.y, run.font_size, vec![run])),
        }
    }
    let own_lines = lines.len() == text_lines.len();
    lines
        .into_iter()
        .enumerate()
        .map(|(i, (y, _, mut l))| {
            let text = if own_lines {
                text_lines[i].to_string()
            } else {
                l.sort_by(|a, b| crate::utils::safe_float_cmp(a.bbox.x, b.bbox.x));
                l.iter()
                    .map(|s| s.text.trim())
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            (Some(y), text)
        })
        .collect()
}

/// Close a cell's wrap hyphen where the row, written a line at a time,
/// would put another cell's text between the two halves of the word.
///
/// `by_slot[k][line]` is cell `k`'s text on the row's line `line`. A cell
/// whose text ends its written line on a hyphen, whose own next line is on
/// that written line or one below it, and another cell's text opening the
/// next written line: the text is cleaned a line at a time, and the hyphen
/// was closed over that cell's text instead of the word's own end (`at-`
/// and the next row's label read `ataaa`). The word's end — the first word
/// of the cell's next line, where the two halves are letters of one word
/// (`wraps_one_word`) — is taken up into the cell's own line, as the cell's
/// lines read it, and whether its hyphen is a word division or part of a
/// compound is decided by the one hyphen policy (`hyphenated_wrap_len`),
/// with the compounds the table draws mid-line as `attested` witnesses.
/// Layout heuristic: a cell's lines are its own (ISO 32000-1:2008
/// §14.8.4.3.4, a cell is one element).
fn close_wraps_read_after_another_cell<'a>(
    by_slot: &mut [Vec<String>],
    attested: impl Fn() -> &'a std::collections::HashSet<String>,
    hyphens_declared: bool,
) {
    let lines = by_slot.iter().map(Vec::len).min().unwrap_or(0);
    let inked = |c: &Vec<String>, line: usize| !c[line].trim().is_empty();
    for line in 0..lines.saturating_sub(1) {
        // The last cell with text on the line, and the first on the next,
        // read as the slots stand now: a word taken up empties a slot.
        let Some(k) = by_slot.iter().rposition(|c| inked(c, line)) else {
            continue;
        };
        if by_slot
            .iter()
            .position(|c| inked(c, line + 1))
            .is_none_or(|c| c == k)
        {
            continue;
        }
        // The cell's own next line, a written line or more below.
        let Some(next_line) = (line + 1..lines).find(|&m| inked(&by_slot[k], m)) else {
            continue;
        };
        let own = by_slot[k][line].trim_end();
        let Some(head) = own.strip_suffix('-') else {
            continue;
        };
        let next = by_slot[k][next_line].trim_start();
        let joins = head
            .chars()
            .next_back()
            .zip(next.chars().next())
            .is_some_and(|(b, a)| crate::pipeline::converters::wraps_one_word(b, a));
        if !joins {
            continue;
        }
        let (word, rest) = match next.find(char::is_whitespace) {
            Some(i) => (&next[..i], next[i..].trim_start()),
            None => (next, ""),
        };
        use crate::pipeline::converters::{hyphenated_wrap_len, WrapClose};
        let joined = match hyphenated_wrap_len(own, next, attested(), hyphens_declared) {
            Some(WrapClose::KeepHyphen) => format!("{own}{word}"),
            Some(WrapClose::StripMarker(n)) if n <= own.len() => {
                format!("{}{word}", &own[..own.len() - n])
            },
            _ => continue,
        };
        let rest = rest.to_string();
        by_slot[k][line] = joined;
        by_slot[k][next_line] = rest;
    }
}

/// The baselines a row's cells stand on, top first, clustered at half an em
/// of the row's text; one or none where the row is one line.
fn row_baselines(cells: &[&TableCell], lines: &[Vec<(Option<f32>, String)>]) -> Vec<f32> {
    let mut sizes: Vec<f32> = cells
        .iter()
        .flat_map(|c| c.spans.iter())
        .map(|s| s.font_size)
        .filter(|f| f.is_finite() && *f > 0.0)
        .collect();
    sizes.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    let tol = BASELINE_TOL_EM * sizes.get(sizes.len() / 2).copied().unwrap_or(1.0);
    let mut ys: Vec<f32> = lines.iter().flatten().filter_map(|(y, _)| *y).collect();
    ys.sort_by(|a, b| crate::utils::safe_float_cmp(*b, *a));
    ys.dedup_by(|a, b| (*a - *b).abs() <= tol);
    ys
}

/// For each of a cell's lines, the row line it is written on: the nearest
/// baseline, or — a line with no runs to place it — the next line down
/// from the top.
fn line_slots(lines: &[(Option<f32>, String)], baselines: &[f32]) -> Vec<usize> {
    let mut next = 0;
    lines
        .iter()
        .map(|(y, _)| match y {
            // The baselines run top first (descending y): the nearest is at
            // the insertion point or just before it.
            Some(y) => {
                let at = baselines.partition_point(|&b| b > *y);
                [at.checked_sub(1), (at < baselines.len()).then_some(at)]
                    .into_iter()
                    .flatten()
                    .min_by(|&a, &b| {
                        crate::utils::safe_float_cmp(
                            (baselines[a] - y).abs(),
                            (baselines[b] - y).abs(),
                        )
                    })
                    .unwrap_or(0)
            },
            None => {
                let slot = next.min(baselines.len().saturating_sub(1));
                next += 1;
                slot
            },
        })
        .collect()
}

impl TableRow {
    /// Create a new table row
    pub fn new(is_header: bool) -> Self {
        Self {
            cells: Vec::new(),
            is_header,
        }
    }

    /// Check if any cell in this row has a colspan > 1 (v0.3.16).
    pub fn has_colspan(&self) -> bool {
        self.cells.iter().any(|c| c.colspan > 1)
    }

    /// Add a cell to the row
    pub fn add_cell(&mut self, cell: TableCell) {
        self.cells.push(cell);
    }
}

impl TableCell {
    /// Create a new table cell
    pub fn new(text: String, is_header: bool) -> Self {
        Self {
            text,
            spans: Vec::new(),
            colspan: 1,
            rowspan: 1,
            mcids: Vec::new(),
            bbox: None,
            is_header,
        }
    }

    /// Set colspan
    pub fn with_colspan(mut self, colspan: u32) -> Self {
        self.colspan = colspan;
        self
    }

    /// Set rowspan
    pub fn with_rowspan(mut self, rowspan: u32) -> Self {
        self.rowspan = rowspan;
        self
    }

    /// Add an MCID
    pub fn add_mcid(&mut self, mcid: u32) {
        self.mcids.push(mcid);
    }
}

/// Find all Table structure elements in the structure tree for a given page.
///
/// Recursively walks the structure tree to collect StructElem nodes where
/// `struct_type == StructType::Table` and the element (or any descendant)
/// has marked content on the specified page.
///
/// # Arguments
/// * `struct_tree` - The structure tree root
/// * `page_num` - Page number to match (0-based)
///
/// # Returns
/// * `Vec<&StructElem>` - Table elements found for the page
pub fn find_table_elements(
    struct_tree: &crate::structure::types::StructTreeRoot,
    page_num: u32,
) -> Vec<&StructElem> {
    let mut tables = Vec::new();
    for elem in &struct_tree.root_elements {
        collect_table_elements(elem, page_num, &mut tables);
    }
    tables
}

/// Recursively collect Table elements that have content on the given page.
fn collect_table_elements<'a>(
    elem: &'a StructElem,
    page_num: u32,
    tables: &mut Vec<&'a StructElem>,
) {
    if elem.struct_type == StructType::Table {
        if element_has_page_content(elem, page_num) {
            tables.push(elem);
        }
        return; // Don't recurse into table children looking for nested tables
    }

    for child in &elem.children {
        if let StructChild::StructElem(child_elem) = child {
            collect_table_elements(child_elem, page_num, tables);
        }
    }
}

/// Walk the structure tree once and bucket every `Table` element by each page
/// it has content on (owned clones), so the converter table path can do an
/// O(1) per-page lookup instead of `find_table_elements`'s per-page walk
/// (≈ O(pages²) on a tagged document). For a given page the result matches
/// `find_table_elements(tree, page)`: same DFS pre-order, and like
/// `collect_table_elements` it does not recurse into a Table's children.
///
/// Each page's bucket holds its own copy of every table; the document's cache
/// uses `find_shared_table_elements_all_pages`, which holds each once.
pub fn find_table_elements_all_pages(
    struct_tree: &crate::structure::types::StructTreeRoot,
) -> std::collections::HashMap<u32, Vec<StructElem>> {
    find_shared_table_elements_all_pages(struct_tree)
        .into_iter()
        .map(|(page, tables)| (page, tables.iter().map(|t| (**t).clone()).collect()))
        .collect()
}

/// [`find_table_elements_all_pages`] with each `Table` subtree held once,
/// however many pages it has content on: every page's bucket shares it. A
/// table spanning N pages is one subtree, not N copies of it.
pub(crate) fn find_shared_table_elements_all_pages(
    struct_tree: &crate::structure::types::StructTreeRoot,
) -> std::collections::HashMap<u32, Vec<std::sync::Arc<StructElem>>> {
    let mut by_page = std::collections::HashMap::new();
    for elem in &struct_tree.root_elements {
        collect_table_elements_all_pages(elem, &mut by_page);
    }
    by_page
}

fn collect_table_elements_all_pages(
    elem: &StructElem,
    by_page: &mut std::collections::HashMap<u32, Vec<std::sync::Arc<StructElem>>>,
) {
    if elem.struct_type == StructType::Table {
        // Pages this table (or any descendant) has content on — the exact set
        // for which `element_has_page_content(elem, page)` is true.
        let mut pages = std::collections::BTreeSet::new();
        collect_content_pages(elem, &mut pages);
        if !pages.is_empty() {
            let shared = std::sync::Arc::new(elem.clone());
            for p in pages {
                by_page
                    .entry(p)
                    .or_default()
                    .push(std::sync::Arc::clone(&shared));
            }
        }
        return; // mirror collect_table_elements: don't recurse into table children
    }

    for child in &elem.children {
        if let StructChild::StructElem(child_elem) = child {
            collect_table_elements_all_pages(child_elem, by_page);
        }
    }
}

/// Collect the set of pages on which `elem` (or any descendant) has content.
/// Mirrors the truth set of [`element_has_page_content`] across all pages.
fn collect_content_pages(elem: &StructElem, pages: &mut std::collections::BTreeSet<u32>) {
    if let Some(p) = elem.page {
        pages.insert(p);
    }
    for child in &elem.children {
        match child {
            StructChild::MarkedContentRef { page, .. } => {
                pages.insert(*page);
            },
            StructChild::StructElem(child_elem) => {
                collect_content_pages(child_elem, pages);
            },
            StructChild::ObjectRef(_, _) | StructChild::ObjectReference { .. } => {},
        }
    }
}

/// Check if a structure element or any descendant has marked content on the given page.
fn element_has_page_content(elem: &StructElem, page_num: u32) -> bool {
    // Check the element's own page attribute
    if elem.page == Some(page_num) {
        return true;
    }

    for child in &elem.children {
        match child {
            StructChild::MarkedContentRef { page, .. } => {
                if *page == page_num {
                    return true;
                }
            },
            StructChild::StructElem(child_elem) => {
                if element_has_page_content(child_elem, page_num) {
                    return true;
                }
            },
            StructChild::ObjectRef(_, _) | StructChild::ObjectReference { .. } => {},
        }
    }

    false
}

/// Extract a table from a structure element tree using TextSpans (MCID matching).
///
/// Converts TextSpans to a format suitable for MCID-based cell text extraction,
/// then delegates to the standard `extract_table` function.
///
/// # Arguments
/// * `table_elem` - The Table structure element
/// * `spans` - Text spans from the page (with MCID values)
///
/// # Returns
/// * `Table` containing all rows and cells
pub fn extract_table_from_spans(
    table_elem: &StructElem,
    spans: &[crate::model::TextSpan],
) -> Result<Table, Error> {
    extract_table_from_spans_on_page(table_elem, spans, None)
}

/// A page's text blocks, looked up by the marked-content id that owns them.
///
/// `extract_cell` used to answer "which blocks belong to this MCID?" by
/// scanning every block on the page, once per MCID the cell owns. Work per cell
/// is then (MCIDs it owns) × (blocks on the page), and summed over a table that
/// covers the page the MCID count approaches the block count — so **assembly was
/// quadratic in page content, and the pages holding the most table content paid
/// the most**.
///
/// Built once per page, in one forward pass. The per-MCID `Vec` keeps the
/// blocks in the order they appeared, because the cell text is assembled by
/// walking them in that order and a different order is a different cell.
///
/// The map is only ever *looked up*, never iterated, so its iteration order
/// cannot reach the output — the concern M11 exists for.
type BlockIndex<'a> = HashMap<u32, Vec<&'a TextBlock>>;

/// How many tables may have the text of one marked-content sequence: one is the content of
/// one structure element (§14.7.4.2), and of the tables around it, each in a cell of the next.
const MAX_TABLES_OF_A_SEQUENCE: u32 = 16;

/// The text of a page, for the cells of its tables.
pub(crate) struct CellText<'a> {
    blocks: BlockIndex<'a>,
    /// For a sequence, by its page and its number: the last table that took it, and how many
    /// did.
    taken: HashMap<(u32, u32), (usize, u32)>,
    /// The number of the table that is read.
    table: usize,
}

impl<'a> CellText<'a> {
    pub(crate) fn of(blocks: &'a [TextBlock]) -> Self {
        Self {
            blocks: index_blocks_by_mcid(blocks),
            taken: HashMap::new(),
            table: 0,
        }
    }

    /// Whether the cell that is read has the sequence `mcid` of page `page`: the first cell
    /// of its table that names it.
    fn take(&mut self, (mcid, page): (u32, u32)) -> bool {
        let (table, tables) = self.taken.entry((page, mcid)).or_default();
        if *table == self.table || *tables == MAX_TABLES_OF_A_SEQUENCE {
            return false;
        }
        (*table, *tables) = (self.table, *tables + 1);
        true
    }

    /// The box around the text of `mcids`, if it has an extent.
    pub(crate) fn bounds(&self, mcids: &HashSet<u32>) -> Option<crate::geometry::Rect> {
        let blocks = mcids.iter().filter_map(|mcid| self.blocks.get(mcid));
        let (min_x, min_y, max_x, max_y) = blocks.flatten().map(|block| block.bbox).fold(
            (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY),
            |(x0, y0, x1, y1), b| {
                (x0.min(b.x), y0.min(b.y), x1.max(b.x + b.width), y1.max(b.y + b.height))
            },
        );
        (min_x < max_x && min_y < max_y)
            .then(|| crate::geometry::Rect::new(min_x, min_y, max_x - min_x, max_y - min_y))
    }
}

/// Build the [`BlockIndex`] for one page's blocks. Linear.
fn index_blocks_by_mcid(blocks: &[TextBlock]) -> BlockIndex<'_> {
    let mut index: BlockIndex<'_> = HashMap::new();
    for block in blocks {
        if let Some(mcid) = block.mcid {
            index.entry(mcid).or_default().push(block);
        }
    }
    index
}

/// One span, as the [`TextBlock`] the cell matcher works in.
///
/// Named rather than inlined so the frame invariant below can be tested: a
/// rectangle and the page rotation folded into it travel together, and this is
/// one of the two points an earlier report found them separated at.
fn span_to_cell_block(s: &crate::model::TextSpan) -> TextBlock {
    TextBlock {
        chars: Vec::new(),
        bbox: s.bbox,
        text: span_text_for_cell(s),
        avg_font_size: s.font_size,
        dominant_font: s.font_name.clone(),
        is_bold: s.font_weight.is_bold(),
        is_italic: s.is_italic,
        mcid: s.mcid,
        sequence: s.sequence,
        bdc_seq: s.bdc_seq,
        rotation_degrees: s.rotation_degrees,
        // The half that was dropped here. `s.bbox` may already be in a rotated
        // page's displayed frame, and without this the span rebuilt by
        // [`cell_block_to_span`] claims the raw frame — so `page_bbox()` rotates
        // an already-mapped rect.
        page_rotation_applied: s.page_rotation_applied,
    }
}

/// A minimal [`TextSpan`] carrying a cell block's style and geometry.
///
/// Only the fields the markdown converter consults — text, `font_weight`,
/// `is_italic`, `font_size`, `bbox` — need real values; the rest are defaults.
/// The exception is the frame pair: `bbox` and `page_rotation_applied` describe
/// one rectangle between them, so a default `0` here is not a harmless
/// placeholder but a claim that the rectangle is in the raw frame. That claim
/// was false for every `/Rotate`d page and is what an earlier report's third item names.
fn cell_block_to_span(block: &TextBlock, span_text: String) -> TextSpan {
    TextSpan {
        provenance: None,
        artifact_type: None,
        text: span_text,
        bbox: block.bbox,
        font_name: block.dominant_font.clone(),
        font_size: block.avg_font_size,
        font_weight: if block.is_bold {
            FontWeight::Bold
        } else {
            FontWeight::Normal
        },
        is_italic: block.is_italic,
        is_monospace: false,
        color: Color::black(),
        mcid: block.mcid,
        mcid_scope: None,
        sequence: 0,
        bdc_seq: block.bdc_seq,
        offset_semantic: false,
        split_boundary_before: false,
        char_spacing: 0.0,
        word_spacing: 0.0,
        horizontal_scaling: 100.0,
        primary_detected: false,
        char_widths: vec![],
        char_x_offsets: Vec::new(),
        heading_level: None,
        rotation_degrees: block.rotation_degrees,
        bidi_settled: false,
        wmode: 0,
        snap_shift: 0.0,
        drawn_parts: Vec::new(),
        past_pen: Vec::new(),
        text_rise: 0.0,
        rtl_draw_logical: false,
        visual_order: false,
        mirrored: false,
        page_rotation_applied: block.page_rotation_applied,
        render_mode: 0,
        replacement_text: false,
        caps: Default::default(),
        clipped: false,
        font_key: 0,
    }
}

/// Extract a table from one page's spans, resolving marked-content references
/// against that page. See `extract_table_on_page`.
pub fn extract_table_from_spans_on_page(
    table_elem: &StructElem,
    spans: &[crate::model::TextSpan],
    page: Option<u32>,
) -> Result<Table, Error> {
    extract_table_on_page(table_elem, &cell_blocks(spans), page)
}

/// The spans that marked content has, as the blocks that cells are matched with. A decimal
/// that spans two columns is split, so that "12.11" of two scores becomes "12 11".
pub(crate) fn cell_blocks(spans: &[crate::model::TextSpan]) -> Vec<TextBlock> {
    spans
        .iter()
        .filter(|s| s.mcid.is_some())
        .map(span_to_cell_block)
        .collect()
}

/// Return the display text for a span when used as a table cell token.
/// Mirrors `PdfDocument::push_span_text`: splits column-spanning decimals
/// (e.g. "12.11" across adjacent score columns) at the decimal point.
pub(super) fn span_text_for_cell(span: &crate::model::TextSpan) -> String {
    let text = &span.text;
    // Must be an "N.M" pattern with all-digit parts and a single dot.
    let dot_pos = match text.find('.') {
        Some(p) if p > 0 && p < text.len() - 1 => p,
        _ => return text.clone(),
    };
    if text[dot_pos + 1..].contains('.') {
        return text.clone();
    }
    if !text[..dot_pos].chars().all(|c| c.is_ascii_digit()) {
        return text.clone();
    }
    if !text[dot_pos + 1..].chars().all(|c| c.is_ascii_digit()) {
        return text.clone();
    }
    let char_count = text.chars().count();
    // Signal 1: sparse char_widths array (cw.len < char_count) means the
    // span was assembled from two concatenated Tj runs — see the matching
    // `is_column_spanning_decimal` rule in document.rs.  Catches sailing-
    // score cells emitted as a single Tj like "1.10" (cw=[w]) where the
    // PDF actually means "1" followed by "10" in adjacent score columns
    // (issue 487 nougat_018).  bbox.width can still be tight here, so the
    // bbox-inflation check below isn't sufficient.
    if !span.char_widths.is_empty() && span.char_widths.len() < char_count {
        return format!("{} {}", &text[..dot_pos], &text[dot_pos + 1..]);
    }
    let expected_width = if !span.char_widths.is_empty() {
        let cw_sum: f32 = span.char_widths.iter().sum();
        cw_sum * (char_count as f32 / span.char_widths.len() as f32)
    } else if span.font_size > 0.0 {
        // 0.50em per char: digits are narrower than average; keeps the
        // fallback from producing false negatives on word_spans (char_widths=[]).
        span.font_size * 0.50 * char_count as f32
    } else {
        return text.clone();
    };
    let gap = span.bbox.width - expected_width;
    if span.font_size > 0.0 && gap > span.font_size * 1.0 {
        format!("{} {}", &text[..dot_pos], &text[dot_pos + 1..])
    } else {
        text.clone()
    }
}

/// Extract a table from a structure element tree.
///
/// According to PDF spec Section 14.8.4.3.4, a Table element may contain:
/// - Direct TR (table row) children, OR
/// - THead (optional) + TBody (one or more) + TFoot (optional)
///
/// # Arguments
/// * `table_elem` - The Table structure element
/// * `text_blocks` - All text blocks in the document (for MCID matching)
///
/// # Returns
/// * `Table` containing all rows and cells
pub fn extract_table(table_elem: &StructElem, text_blocks: &[TextBlock]) -> Result<Table, Error> {
    extract_table_on_page(table_elem, text_blocks, None)
}

/// Extract a table, resolving marked-content references against one page.
///
/// `page` is the page whose spans `text_blocks` came from. A `Table` element
/// covers the whole table however many pages it is laid out across
/// (§14.8.4.3.4, `docs/spec/pdf.md`:37818), so without the qualifier every page
/// emits every row of it — and, because MCID numbering restarts in each content
/// stream (§14.7.4.2, :35825-35827), each of those rows then fills itself from
/// whatever this page happens to have numbered the same.
pub fn extract_table_on_page(
    table_elem: &StructElem,
    text_blocks: &[TextBlock],
    page: Option<u32>,
) -> Result<Table, Error> {
    extract_table_of(table_elem, &mut CellText::of(text_blocks), page)
}

/// [`extract_table_on_page`], of a page whose tables all take their text from `text`.
pub(crate) fn extract_table_of(
    table_elem: &StructElem,
    text: &mut CellText<'_>,
    page: Option<u32>,
) -> Result<Table, Error> {
    text.table += 1;
    let mut table = Table::new();
    table.tagged = Some(TaggedTableInfo {
        summary: table_elem.attr_text("Summary"),
        cells: Vec::new(),
    });

    // Check table structure
    let has_thead = table_elem
        .children
        .iter()
        .any(|child| matches!(child, StructChild::StructElem(elem) if elem.struct_type == StructType::THead));

    if has_thead {
        table.has_header = true;
    }

    // Process all children
    for child in &table_elem.children {
        match child {
            StructChild::StructElem(elem) => match elem.struct_type {
                StructType::TR => {
                    // Direct row in table
                    if page.is_some_and(|p| !element_has_page_content(elem, p)) {
                        continue;
                    }
                    let (row, infos) = extract_row(elem, text, false, page)?;
                    table.add_tagged_row(row, infos);
                },
                StructType::THead => {
                    // Header row group
                    extract_row_group(elem, text, true, &mut table, page)?;
                },
                StructType::TBody => {
                    // Body row group
                    extract_row_group(elem, text, false, &mut table, page)?;
                },
                StructType::TFoot => {
                    // Footer row group
                    extract_row_group(elem, text, false, &mut table, page)?;
                },
                _ => {
                    // Skip other elements (caption, etc.)
                },
            },
            StructChild::MarkedContentRef { .. } => {
                // Skip direct content references
            },
            StructChild::ObjectRef(_, _) | StructChild::ObjectReference { .. } => {
                // Skip object references
            },
        }
    }

    // A cell spans the rows the table holds here: a span running on into
    // rows on the next page (or past the table's last row) ends with the
    // rows this table has.
    let rows = table.rows.len();
    for (r, row) in table.rows.iter_mut().enumerate() {
        for cell in &mut row.cells {
            cell.rowspan = cell.rowspan.min((rows - r) as u32).max(1);
        }
    }
    bound_spans(&mut table.rows);
    drop_spans_that_unmake_the_grid(&mut table);

    Ok(table)
}

/// How many columns each row of `table` fills: its cells' column spans, and
/// the columns a cell from a row above still covers, when `honour_rowspans`.
fn columns_filled_by_each_row(table: &Table, honour_rowspans: bool) -> Vec<usize> {
    let mut covered: Vec<u32> = Vec::new();
    let mut filled = Vec::with_capacity(table.rows.len());
    for row in &table.rows {
        let mut col = 0;
        let mut width = 0;
        for cell in &row.cells {
            while covered.get(col).is_some_and(|&n| n > 0) {
                col += 1;
                width += 1;
            }
            let span = cell.colspan.max(1) as usize;
            if covered.len() < col + span {
                covered.resize(col + span, 0);
            }
            if honour_rowspans {
                for c in &mut covered[col..col + span] {
                    *c = cell.rowspan.max(1);
                }
            }
            col += span;
            width += span;
        }
        // Columns still covered after the row's last cell.
        width += covered[col.min(covered.len())..]
            .iter()
            .filter(|&&n| n > 0)
            .count();
        filled.push(width);
        for c in &mut covered {
            *c = c.saturating_sub(1);
        }
    }
    filled
}

/// A table is a rectangular grid (ISO 32000-1:2008 §14.8.4.3.4, Table 349): its
/// rows fill the same number of columns once the cells that span rows are
/// counted in each row they cover. A `/RowSpan` that makes the rows unequal
/// where the rows are equal without any span contradicts the rows the table
/// holds: a span only ever adds to the rows below it, so where every row
/// already fills the grid no span can be right, and each is read as 1. The
/// specification does not say what to read instead; the repair is a layout one
/// and is reported.
fn drop_spans_that_unmake_the_grid(table: &mut Table) {
    if table
        .rows
        .iter()
        .all(|r| r.cells.iter().all(|c| c.rowspan <= 1))
    {
        return;
    }
    let equal = |v: &[usize]| v.windows(2).all(|w| w[0] == w[1]);
    let with_spans = columns_filled_by_each_row(table, true);
    if equal(&with_spans) || !equal(&columns_filled_by_each_row(table, false)) {
        return;
    }
    let mut repaired = 0usize;
    for row in &mut table.rows {
        for cell in &mut row.cells {
            if cell.rowspan > 1 {
                repaired += 1;
            }
            cell.rowspan = 1;
        }
    }
    crate::extractors::warnings::push_global_warning(crate::extractors::warnings::Warning {
        category: crate::extractors::warnings::WarningCategory::Layout,
        page: None,
        message: format!(
            "a table's /RowSpan makes its rows fill different numbers of columns, where they \
             fill the same number without it; {repaired} span(s) are read as 1"
        ),
        spec_section: None,
    });
}

/// Extract rows from a row group (THead, TBody, TFoot).
fn extract_row_group(
    group_elem: &StructElem,
    text: &mut CellText<'_>,
    is_header: bool,
    table: &mut Table,
    page_filter: Option<u32>,
) -> Result<(), Error> {
    for child in &group_elem.children {
        match child {
            StructChild::StructElem(elem) if elem.struct_type == StructType::TR => {
                if page_filter.is_some_and(|p| !element_has_page_content(elem, p)) {
                    continue;
                }
                let (row, infos) = extract_row(elem, text, is_header, page_filter)?;
                table.add_tagged_row(row, infos);
            },
            _ => {
                // Skip non-row elements
            },
        }
    }
    Ok(())
}

/// Extract a single row (TR element).
fn extract_row(
    tr_elem: &StructElem,
    text: &mut CellText<'_>,
    force_header: bool,
    page_filter: Option<u32>,
) -> Result<(TableRow, Vec<TaggedCellInfo>), Error> {
    let mut row = TableRow::new(force_header);
    let mut infos = Vec::new();

    for child in &tr_elem.children {
        match child {
            StructChild::StructElem(elem) => match elem.struct_type {
                StructType::TH => {
                    // Header cell
                    let cell = extract_cell(elem, text, true, page_filter)?;
                    row.add_cell(cell);
                    infos.push(cell_info(elem));
                },
                StructType::TD => {
                    // Data cell
                    let cell = extract_cell(elem, text, false, page_filter)?;
                    row.add_cell(cell);
                    infos.push(cell_info(elem));
                },
                _ => {
                    // Skip other elements
                },
            },
            StructChild::MarkedContentRef { .. } => {
                // Skip direct content references
            },
            StructChild::ObjectRef(_, _) | StructChild::ObjectReference { .. } => {
                // Skip object references
            },
        }
    }

    Ok((row, infos))
}

/// The structure-tree facts of one `TH`/`TD` element.
fn cell_info(cell_elem: &StructElem) -> TaggedCellInfo {
    let scope = match cell_elem.attributes.get("Scope").and_then(|s| s.as_name()) {
        Some("Row") => Some(CellScope::Row),
        Some("Column") => Some(CellScope::Column),
        Some("Both") => Some(CellScope::Both),
        _ => None,
    };
    // /Headers is an array of byte strings (ISO 32000-1:2008 Table 349).
    let headers = cell_elem
        .attributes
        .get("Headers")
        .and_then(|h| h.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_string())
                .map(crate::text_string::decode_text_string)
                .collect()
        })
        .unwrap_or_default();
    TaggedCellInfo {
        scope,
        headers,
        id: cell_elem
            .id
            .as_deref()
            .map(crate::text_string::decode_text_string),
    }
}

/// Extract a single cell (TH or TD element).
fn extract_cell(
    cell_elem: &StructElem,
    text: &mut CellText<'_>,
    is_header: bool,
    page_filter: Option<u32>,
) -> Result<TableCell, Error> {
    // Collect all marked-content references from this cell, each with the page
    // whose content stream its number belongs to.
    let mut mcid_refs = Vec::new();
    collect_mcids(cell_elem, &mut mcid_refs);
    // `text_blocks` are one page's spans, so a reference naming another page's
    // stream can never be satisfied here and must not be matched by number.
    if let Some(page) = page_filter {
        mcid_refs.retain(|(_, p)| *p == page);
    }
    mcid_refs.retain(|sequence| text.take(*sequence));
    let mcids: Vec<u32> = mcid_refs.iter().map(|(m, _)| *m).collect();

    // Find all text blocks that match these MCIDs, joining them with position-aware
    // spacing: insert a space only when there is a genuine horizontal gap between
    // adjacent spans on the same line, or when spans are on different lines.
    // This prevents spurious spaces inside CJK expressions like "Q（peu/d）" whose
    // glyphs are stored as separate marked-content runs that abut each other.
    let mut cell_text = String::new();
    // Issue #8 fix: also collect per-block style info as synthetic TextSpans
    // so the markdown renderer's `render_table_markdown` can emit bold /
    // italic markers per fragment. Without this, the tagged-PDF path
    // produced cells with empty `spans`, which the markdown renderer
    // falls back from to plain text — losing ~73% of inline formatting
    // in the reporter's 54-PDF corpus.
    let mut cell_spans: Vec<TextSpan> = Vec::new();
    let mut prev_block: Option<&TextBlock> = None;
    for mcid in &mcids {
        // Every block the identifier owns, not just the first.
        //
        // ISO 32000-1:2008 §14.7.4.2 makes a marked-content sequence the unit
        // of association and lets one structure element own several, so a
        // single /MCID routinely covers more than one show operation. This
        // read `.first()` — a lookup that replaced an earlier scan and
        // kept its "stop at the first match" behaviour on purpose, to stay
        // byte-identical — so a cell holding `Hello` then `World` extracted as
        // `Hello` and `World` left the table entirely.
        //
        // They are joined along the cell's reading axis rather than in
        // content-stream order: a producer is free to emit the right-hand run
        // first, and `blocks` preserves page order, which is not the same
        // thing. Rows first (higher y is earlier on an unrotated page), then
        // left to right within a row, with the row band taken from the tallest
        // block so one comparison key serves the whole set.
        let mut owned: Vec<&TextBlock> = text.blocks.get(mcid).cloned().unwrap_or_default();
        // One `/MCID` may cover several show ops inside one BDC (§14.7.4.2),
        // including nested BMC/BDC that inherit the MCID. `bdc_seq` is the
        // sequence that *declared* `/MCID`, not the innermost tag, so an inner
        // `/Span BMC` stays in the cell. A later BDC that redeclares the
        // number is a different sequence and must not join the cell.
        if let Some(first_seq) = owned.iter().map(|b| b.bdc_seq).min() {
            owned.retain(|b| b.bdc_seq == first_seq);
        }
        // Within a row the runs are read in the direction of the cell's
        // script, by the rule the tagged text path applies to one sequence
        // (`run_order`): a Hebrew or Arabic cell right to left, a cell that
        // mixes such a script with Latin in content order.
        let order = crate::text::rtl_detector::run_order(owned.iter().map(|b| b.text.as_str()));
        let rtl = order == crate::text::rtl_detector::RunOrder::RightToLeft;
        if owned.len() > 1 && order != crate::text::rtl_detector::RunOrder::AsDrawn {
            let band = owned.iter().map(|b| b.bbox.height).fold(1.0_f32, f32::max) * 0.5;
            let row_of = |b: &TextBlock| -(b.bbox.y / band).round() as i64;
            owned.sort_by(|a, b| {
                let along = crate::utils::safe_float_cmp(a.bbox.x, b.bbox.x);
                row_of(a)
                    .cmp(&row_of(b))
                    .then(if rtl { along.reverse() } else { along })
            });
        }
        for block in owned {
            {
                {
                    let mut leading_space = false;
                    if !cell_text.is_empty() {
                        let need_space = if let Some(prev) = prev_block {
                            let y_diff = (block.bbox.y - prev.bbox.y).abs();
                            let line_h = prev.bbox.height.max(block.bbox.height);
                            if y_diff > line_h * 0.5 {
                                // Different lines: a space, unless the line
                                // above ends a word with its wrap hyphen
                                // (`sam-` / `ple`), which continues here.
                                !crate::pipeline::converters::ends_with_word_hyphen(&cell_text)
                            } else {
                                // Same line — only insert a space when there is an actual
                                // horizontal gap (> 15% of font size, matching document.rs).
                                // Measured in the direction the runs are read.
                                let gap = if rtl {
                                    prev.bbox.x - (block.bbox.x + block.bbox.width)
                                } else {
                                    block.bbox.x - (prev.bbox.x + prev.bbox.width)
                                };
                                let font_size =
                                    prev.avg_font_size.max(block.avg_font_size).max(1.0);
                                if gap <= font_size * 0.15 {
                                    false
                                } else {
                                    // Suppress space insertion when one side is CJK and the
                                    // other is CJK or a fullwidth/math operator (e.g. ≤, ＜, μ).
                                    // This mirrors the CJK-pair suppression in document.rs and
                                    // converters/mod.rs.
                                    #[inline(always)]
                                    fn is_cjk(c: char) -> bool {
                                        crate::text::script_class::is_cjk_ideograph_or_kana(c)
                                    }
                                    #[inline(always)]
                                    fn is_fw_math(c: char) -> bool {
                                        crate::text::script_class::is_fullwidth_or_math_op(c)
                                    }
                                    let p_last = prev.text.chars().next_back();
                                    let b_first = block.text.chars().next();
                                    let suppress = if let (Some(p), Some(b)) = (p_last, b_first) {
                                        let p_cjk = is_cjk(p);
                                        let b_cjk = is_cjk(b);
                                        (p_cjk || is_fw_math(p))
                                            && (b_cjk || is_fw_math(b))
                                            && (p_cjk || b_cjk)
                                    } else {
                                        false
                                    };
                                    !suppress
                                }
                            }
                        } else {
                            !cell_text.ends_with(' ')
                        };
                        // A run that is or begins with a space already
                        // separates the words either side of it.
                        let spaced = cell_text.ends_with(char::is_whitespace)
                            || block.text.starts_with(char::is_whitespace);
                        if need_space && !spaced {
                            cell_text.push(' ');
                            leading_space = true;
                        }
                    }
                    cell_text.push_str(&block.text);
                    // Synthesize a minimal TextSpan capturing the block's
                    // style. Only the fields the markdown converter
                    // consults (text, font_weight, is_italic, font_size,
                    // bbox) need real values — everything else is filled
                    // from sensible defaults. Carry the inter-block space
                    // into the span text as well: the markdown/HTML table
                    // renderers reconstruct spacing from the spans (not from
                    // cell_text), and their horizontal-gap heuristic cannot
                    // see a line wrap, so without this they glue tokens
                    // across wrapped lines. Both renderers already treat a
                    // leading space in the span text as authoritative
                    // (their `already_has_space` guard), so this never
                    // double-spaces.
                    let span_text = if leading_space {
                        let mut s = String::with_capacity(block.text.len() + 1);
                        s.push(' ');
                        s.push_str(&block.text);
                        s
                    } else {
                        block.text.clone()
                    };
                    cell_spans.push(cell_block_to_span(block, span_text));
                    prev_block = Some(block);
                }
            }
        }
    }

    let mut cell = TableCell::new(cell_text.trim().to_string(), is_header);
    cell.mcids = mcids;
    cell.spans = cell_spans;
    // Table 349: a cell spans `/ColSpan` columns and `/RowSpan` rows (default
    // 1). Bounded, so a hostile value cannot ask a renderer for a million
    // columns.
    let span_attr = |key: &str| {
        cell_elem
            .attributes
            .get(key)
            .and_then(|v| v.as_integer())
            .filter(|&n| n >= 1)
            .map(|n| n.min(1000) as u32)
    };
    if let Some(n) = span_attr("ColSpan") {
        cell.colspan = n;
    }
    if let Some(n) = span_attr("RowSpan") {
        cell.rowspan = n;
    }

    Ok(cell)
}

/// The widest a column of a table is padded to in plain text. Wider cells are
/// written whole; the cells above and below them line up no further. Every row
/// padded to the widest cell of its column wrote one long cell's width once per
/// row, and the formatting machinery refuses a width over 65,535.
const MAX_PADDED_WIDTH: usize = 2_000;

/// The most cells that are written to give every row of a table as many as its widest. A
/// table with one wide row and very many short ones has no more content for it.
const MAX_FILLED_CELLS: usize = 1 << 20;

/// Whether the short rows of a table of `rows` rows and `columns` columns are filled with
/// empty cells up to the widest.
pub(crate) fn are_short_rows_filled(rows: usize, columns: usize) -> bool {
    rows.saturating_mul(columns) <= MAX_FILLED_CELLS
}

/// `text` padded with spaces to `width` characters, on its left if `right`.
fn pad_to(text: &str, width: usize, right: bool) -> String {
    let fill = " ".repeat(
        width
            .min(MAX_PADDED_WIDTH)
            .saturating_sub(text.chars().count()),
    );
    if right {
        fill + text
    } else {
        text.to_string() + &fill
    }
}

/// The most columns the `/ColSpan`s and `/RowSpan`s of a table may make.
const MAX_SPANNED_COLUMNS: usize = 1_000;

/// Hold the spans of `rows` to a table of [`MAX_SPANNED_COLUMNS`]. Each is
/// bounded where it is read, but not what they add up to — side by side in a
/// row, or row under row where cells from above push the next aside — and
/// every row is filled out to the widest. A cell always keeps its own column.
fn bound_spans(rows: &mut [TableRow]) {
    let mut covered: Vec<u32> = Vec::new();
    for row in rows {
        let mut col = 0;
        for cell in &mut row.cells {
            while covered.get(col).is_some_and(|&n| n > 0) {
                col += 1;
            }
            let room = MAX_SPANNED_COLUMNS.saturating_sub(col);
            if cell.colspan as usize > room.max(1) {
                cell.colspan = u32::try_from(room.max(1)).unwrap_or(1);
            }
            if room == 0 {
                cell.rowspan = cell.rowspan.min(1);
            }
            let end = col + cell.colspan.max(1) as usize;
            if covered.len() < end {
                covered.resize(end, 0);
            }
            covered[col..end].fill(cell.rowspan.max(1));
            col = end;
        }
        for c in &mut covered {
            *c = c.saturating_sub(1);
        }
    }
}

/// Recursively collect this element's marked-content references as
/// `(mcid, page)` pairs.
///
/// The page has to travel with the identifier. ISO 32000-1:2008 §14.7.4.2
/// (`docs/spec/pdf.md`:35825-35827) says an MCID "uniquely identifies the
/// marked-content sequence **within its content stream**", and Table 324
/// (:35912) repeats it for the marked-content reference dictionary — so the
/// number alone names nothing. `/Pg` (Table 324 at :35909, Table 323 at
/// :35712) is what names the stream, and a `Table` element legitimately spans
/// pages (§14.8.4.3.4, :37818). Dropping the page made every page's cells
/// resolve against every other page's numbering.
fn collect_mcids(elem: &StructElem, mcids: &mut Vec<(u32, u32)>) {
    for child in &elem.children {
        match child {
            StructChild::MarkedContentRef { mcid, page, .. } => {
                mcids.push((*mcid, *page));
            },
            StructChild::StructElem(child_elem) => {
                // Recursively collect from child elements
                collect_mcids(child_elem, mcids);
            },
            StructChild::ObjectRef(_, _) | StructChild::ObjectReference { .. } => {
                // Skip object references
            },
        }
    }
}

#[cfg(test)]
#[path = "_tests/table_extractor__tests.rs"]
mod tests;
