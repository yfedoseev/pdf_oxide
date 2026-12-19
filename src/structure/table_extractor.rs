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
use std::collections::HashMap;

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
                format!("{:>width$}", text, width = width)
            } else {
                format!("{:<width$}", text, width = width)
            }
        };
        for (row, written) in placed.iter().zip(&by_lines) {
            if let Some(by_slot) = written {
                for slot in 0..by_slot.first().map_or(0, Vec::len) {
                    let mut cells_text = Vec::new();
                    let mut next = 0;
                    for (k, &(col, cell)) in row.iter().enumerate() {
                        while next < col && next < effective_cols {
                            cells_text.push(" ".repeat(col_widths[next]));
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
                    cells_text.push(" ".repeat(col_widths[next]));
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
                        format!("{:>width$}", text, width = width)
                    } else {
                        format!("{:<width$}", text, width = width)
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
    // Convert spans to TextBlocks for MCID matching, applying column-spanning
    // decimal split so that "12.11" (sailing score columns) becomes "12 11".
    let text_blocks: Vec<TextBlock> = spans
        .iter()
        .filter(|s| s.mcid.is_some())
        .map(span_to_cell_block)
        .collect();
    extract_table_on_page(table_elem, &text_blocks, page)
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
    // One pass over the page's blocks, here rather than per cell: this
    // function "already sees the page once before it walks the rows", which
    // is where an earlier report says the index belongs.
    let blocks = index_blocks_by_mcid(text_blocks);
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
                    let (row, infos) = extract_row(elem, &blocks, false, page)?;
                    table.add_tagged_row(row, infos);
                },
                StructType::THead => {
                    // Header row group
                    extract_row_group(elem, &blocks, true, &mut table, page)?;
                },
                StructType::TBody => {
                    // Body row group
                    extract_row_group(elem, &blocks, false, &mut table, page)?;
                },
                StructType::TFoot => {
                    // Footer row group
                    extract_row_group(elem, &blocks, false, &mut table, page)?;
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
    blocks: &BlockIndex<'_>,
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
                let (row, infos) = extract_row(elem, blocks, is_header, page_filter)?;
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
    blocks: &BlockIndex<'_>,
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
                    let cell = extract_cell(elem, blocks, true, page_filter)?;
                    row.add_cell(cell);
                    infos.push(cell_info(elem));
                },
                StructType::TD => {
                    // Data cell
                    let cell = extract_cell(elem, blocks, false, page_filter)?;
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
    blocks: &BlockIndex<'_>,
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
        let mut owned: Vec<&TextBlock> = blocks.get(mcid).cloned().unwrap_or_default();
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
mod tests {
    use super::*;

    fn table_of(rows: &[&[u32]]) -> Table {
        // Each number is a cell's /RowSpan.
        let mut table = Table::new();
        for row in rows {
            let mut r = TableRow::new(false);
            for &span in *row {
                r.cells
                    .push(TableCell::new("x".to_string(), false).with_rowspan(span));
            }
            table.rows.push(r);
        }
        table
    }

    /// A row span that makes the rows fill different numbers of columns where
    /// they fill the same number without it is read as 1.
    #[test]
    fn test_a_row_span_that_unmakes_the_grid_is_read_as_one() {
        let mut table = table_of(&[&[3, 1, 1, 1], &[1, 1, 1, 1], &[1, 1, 1, 1]]);
        drop_spans_that_unmake_the_grid(&mut table);
        assert!(table
            .rows
            .iter()
            .all(|r| r.cells.iter().all(|c| c.rowspan == 1)));
    }

    /// A span the rows account for is kept: the cell covers its column in the
    /// row below, which has one cell fewer.
    #[test]
    fn test_a_row_span_the_rows_account_for_is_kept() {
        let mut table = table_of(&[&[2, 1, 1], &[1, 1], &[1, 1, 1]]);
        drop_spans_that_unmake_the_grid(&mut table);
        assert_eq!(table.rows[0].cells[0].rowspan, 2);
    }
    use crate::structure::types::StructTreeRoot;

    fn grid(rows: &[&[&str]], col_count: usize) -> Table {
        let rows = rows
            .iter()
            .map(|cells| {
                let mut row = TableRow::new(false);
                for t in *cells {
                    row.cells.push(TableCell {
                        text: t.to_string(),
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

    /// A statement of changes in equity is wide and sparse: most rows fill
    /// a label and two to four of ten amount columns. Its filled cells are
    /// amounts, where prose split into cells is words.
    #[test]
    fn test_a_sparse_wide_statement_is_a_grid() {
        let e = "";
        let table = grid(
            &[
                &[
                    "Balance at 1 January",
                    "1,000",
                    "250",
                    "(40)",
                    e,
                    e,
                    e,
                    e,
                    "1,210",
                    "1,210",
                ],
                &["Profit for the year", e, e, e, e, e, "320", e, "320", "320"],
                &[
                    "Other comprehensive income",
                    e,
                    e,
                    "(15)",
                    e,
                    e,
                    e,
                    e,
                    "(15)",
                    "(15)",
                ],
                &["Dividends paid", e, e, e, e, e, "(90)", e, "(90)", "(90)"],
                &["Share-based payments", e, "12", e, e, e, e, e, "12", "12"],
                &[
                    "Balance at 31 December",
                    "1,000",
                    "262",
                    "(55)",
                    e,
                    e,
                    "230",
                    e,
                    "1,437",
                    "1,437",
                ],
            ],
            10,
        );
        assert!(table.is_real_grid());
    }

    /// A table of painted cells with a strip of padding between them reads
    /// ten columns, six of them empty in every row: by the four that hold
    /// text it is no wide table, and each row's name and roles make it a
    /// grid.
    #[test]
    fn test_empty_padding_columns_do_not_make_a_table_wide() {
        let e = "";
        let rows: Vec<[&str; 10]> = vec![
            ["Ada Quill", e, "—", e, e, "—", e, e, "—", e],
            ["Bo Fenwick", e, "—", e, e, "—", e, e, "Member", e],
            ["Cy Marlow", e, "Member", e, e, "Chair", e, e, "—", e],
            ["Di Thorne", e, "Chair", e, e, "Member", e, e, "—", e],
        ];
        let rows: Vec<&[&str]> = rows.iter().map(|r| &r[..]).collect();
        let table = grid(&rows, 10);
        assert!(table.is_real_grid());
    }

    /// A row of cells each holding a blank run marks only blank runs, and
    /// so does one beside cells marking nothing (a widget's field); a cell
    /// with a word, or one marking a figure's image (content but no run),
    /// keeps the table, and a table of no run at all is no form's.
    #[test]
    fn test_a_table_of_blank_runs_marks_only_blank_runs() {
        let marked = |texts: &[&str]| {
            let mut t = grid(&[texts], texts.len());
            for (k, c) in t.rows[0].cells.iter_mut().enumerate() {
                c.mcids.push(k as u32);
                c.spans.push(crate::model::TextSpan {
                    text: c.text.clone(),
                    ..Default::default()
                });
            }
            t
        };
        assert!(marked(&[" ", " ", "   "]).marks_only_blank_runs());
        assert!(!marked(&[" ", " ", "Lantern"]).marks_only_blank_runs());
        let mut widget = marked(&[" ", " ", " "]);
        widget.rows[0].cells[1].mcids.clear();
        widget.rows[0].cells[1].spans.clear();
        assert!(widget.marks_only_blank_runs(), "a widget's field beside blank runs");
        let mut figure = marked(&[" ", " ", " "]);
        figure.rows[0].cells[1].spans.clear();
        assert!(!figure.marks_only_blank_runs(), "a figure's image");
        assert!(!grid(&[&["", "", ""]], 3).marks_only_blank_runs());
    }

    /// Two rows of prose cut into ten cells, three columns empty in both:
    /// two rows fill a column "down the table" by chance, so every column
    /// counts and the fragment is no table.
    #[test]
    fn test_two_rows_of_prose_with_empty_columns_are_not_a_grid() {
        let e = "";
        let table = grid(
            &[
                &[
                    "The council",
                    e,
                    "met",
                    "in",
                    e,
                    "the",
                    "hall",
                    e,
                    "on",
                    "time",
                ],
                &[
                    "and voted",
                    e,
                    "for",
                    "the",
                    e,
                    "new",
                    "plan",
                    e,
                    "by",
                    "hand",
                ],
            ],
            10,
        );
        assert!(!table.is_real_grid());
    }

    #[test]
    fn test_chart_tick_labels_are_not_a_grid() {
        // **The other side.** A chart's axis and value labels are numbers
        // in a sparse wide block, with no row labels.
        let e = "";
        let table = grid(
            &[
                &["0", "2", e, "4", e, "6", e, "8", e, e],
                &[e, "0.44", "0.76", e, "0.84", "0.02", e, e, e, e],
                &[e, "0.66", "0.82", e, "0.87", "0.01", e, e, e, e],
                &["15", e, "30", e, "45", e, "60", e, "75", "90"],
            ],
            10,
        );
        assert!(!table.is_real_grid());
    }

    #[test]
    fn test_sparse_wide_prose_is_not_a_grid() {
        // **The other side.** As sparse, but its cells are words.
        let e = "";
        let table = grid(
            &[
                &[
                    "The committee",
                    e,
                    "reviewed",
                    e,
                    e,
                    "the",
                    e,
                    e,
                    "report",
                    e,
                ],
                &["and agreed", e, e, "that", e, e, "the", e, e, "plan"],
                &[
                    "should be",
                    e,
                    "adopted",
                    e,
                    e,
                    e,
                    "without",
                    e,
                    "change",
                    e,
                ],
                &["in the", e, e, e, "coming", e, "year", e, e, "ahead"],
                &["subject to", e, "review", e, e, "by", e, e, "members", e],
            ],
            10,
        );
        assert!(!table.is_real_grid());
    }

    /// A block owning `mcid`, with `text` and a distinguishing x position.
    fn block_with(mcid: u32, text: &str, x: f32) -> TextBlock {
        TextBlock {
            chars: Vec::new(),
            bbox: Rect::new(x, 100.0, 20.0, 10.0),
            text: text.to_string(),
            avg_font_size: 10.0,
            dominant_font: "Helvetica".to_string(),
            is_bold: false,
            is_italic: false,
            mcid: Some(mcid),
            sequence: 0,
            bdc_seq: 0,
            rotation_degrees: 0.0,
            page_rotation_applied: 0,
        }
    }

    /// The index visits each block once and keeps them in page order.
    ///
    /// `extract_cell` answered "which blocks belong to this MCID?" by
    /// scanning every block on the page, once per MCID the cell owns — so work
    /// per cell was (MCIDs it owns) × (blocks on the page), and a table
    /// covering the page made both numbers large at the same time.
    ///
    /// The issue asks for "a **block-visit counter** grows linearly, not
    /// quadratically, over 10/50/200 blocks". **The counter is not needed,
    /// because the scan is no longer expressible**: `extract_cell` now takes a
    /// `BlockIndex` rather than a `&[TextBlock]`, so it has nothing to scan.
    /// That is a stronger statement than a measured count — a counter says the
    /// scan did not happen this time, the type says it cannot happen. What is
    /// left to check is that the index itself is one pass and preserves the
    /// order the scan walked in, which is what makes the output identical.
    #[test]
    fn test_mcid_index_is_one_pass_and_keeps_page_order() {
        let blocks = vec![
            block_with(7, "first", 10.0),
            block_with(3, "other", 30.0),
            block_with(7, "second", 50.0),
            block_with(7, "third", 70.0),
        ];
        let index = index_blocks_by_mcid(&blocks);

        assert_eq!(index.len(), 2, "one entry per distinct mcid");
        let seven: Vec<&str> = index[&7].iter().map(|b| b.text.as_str()).collect();
        assert_eq!(
            seven,
            ["first", "second", "third"],
            "blocks keep the order they appeared in — the scan walked the page \
             forwards, and `first` is the one it stopped at"
        );
        assert_eq!(index[&3].len(), 1);
    }

    /// A block with no `/MCID` is not indexed, and cannot be reached by any
    /// lookup. The scan skipped it the same way, via `if let Some(block_mcid)`.
    #[test]
    fn test_block_with_no_mcid_is_not_indexed() {
        let mut orphan = block_with(0, "untagged", 10.0);
        orphan.mcid = None;
        let blocks = vec![orphan, block_with(1, "tagged", 30.0)];
        let index = index_blocks_by_mcid(&blocks);
        assert_eq!(index.len(), 1, "only the tagged block is reachable");
        assert!(index.contains_key(&1));
    }

    /// The index answers nothing for an MCID no block owns, which is the case
    /// a cell hits when its marked-content reference names another page's
    /// stream — the scan's "no block matched" outcome.
    #[test]
    fn test_unowned_mcid_has_no_entry() {
        let blocks = [block_with(1, "a", 10.0)];
        let index = index_blocks_by_mcid(&blocks);
        assert!(!index.contains_key(&99));
    }

    /// A span drawn on a `/Rotate 90` page, whose `bbox` span postprocessing
    /// has already mapped into the displayed frame.
    fn rotated_page_span() -> crate::model::TextSpan {
        crate::model::TextSpan {
            text: "Cell".to_string(),
            mcid: Some(0),
            // Tall and narrow: the run displays reading up the page.
            bbox: Rect::new(200.0, 300.0, 18.0, 87.0),
            rotation_degrees: 90.0,
            page_rotation_applied: 90,
            ..Default::default()
        }
    }

    /// A rectangle and the page rotation folded into it are one fact in two
    /// fields, and both conversions in this module must carry both.
    ///
    /// An earlier report's third item: `bbox` was copied while the applied rotation was
    /// hardcoded to `0`, so the rebuilt span claimed a rectangle in the raw
    /// frame that was in fact already mapped. `TextSpan::page_bbox` then
    /// rotates it a second time and the cell lands somewhere plausible and
    /// wrong — silently, because every field involved still holds a legal
    /// value.
    ///
    /// The assertion is stated as the round trip rather than as field equality:
    /// what has to hold is that the rectangle survives, and `page_bbox()` is
    /// the accessor that reads the pair.
    #[test]
    fn test_frame_a_bbox_is_in_travels_with_it_through_a_cell() {
        let span = rotated_page_span();

        // The premise, and it is what makes the test discriminate: the applied
        // rotation changes where `page_bbox()` lands. `page_bbox` pivots the run
        // frame about the image of the run origin under the page rotation, so
        // dropping the field moves that pivot from one corner of the mapped rect
        // to another. If these two agreed, the assertions below would hold
        // however the conversions were written.
        let mut without = span.clone();
        without.page_rotation_applied = 0;
        assert_ne!(
            span.page_bbox(),
            without.page_bbox(),
            "the applied rotation must change the displayed rect, or this test \
             cannot tell a carried field from a dropped one"
        );

        let block = span_to_cell_block(&span);
        assert_eq!(
            block.page_rotation_applied, 90,
            "the block took the rectangle; it must take the frame with it"
        );

        let rebuilt = cell_block_to_span(&block, block.text.clone());
        assert_eq!(rebuilt.bbox, span.bbox, "the rectangle itself is copied unchanged");
        assert_eq!(
            rebuilt.page_bbox(),
            span.page_bbox(),
            "a cell span must display where its source span displays. Dropping \
             the applied rotation makes `page_bbox()` rotate an already-mapped \
             rect, which is the failure this pairing exists to prevent."
        );
    }

    /// The counter-case, and the reason the field cannot simply be forced to
    /// the source's value: a run rotated by its *text matrix* on an unrotated
    /// page has `rotation_degrees == 90` and `page_rotation_applied == 0`, and
    /// its `bbox` really is in the raw frame. `page_bbox()` must still rotate
    /// that one.
    #[test]
    fn test_text_matrix_rotation_on_an_unrotated_page_is_still_rotated() {
        let span = crate::model::TextSpan {
            text: "Cell".to_string(),
            mcid: Some(0),
            bbox: Rect::new(200.0, 300.0, 87.0, 18.0),
            rotation_degrees: 90.0,
            page_rotation_applied: 0,
            ..Default::default()
        };

        assert_ne!(
            span.page_bbox(),
            span.bbox,
            "premise: this rect is raw, so its displayed form differs"
        );

        let block = span_to_cell_block(&span);
        assert_eq!(block.page_rotation_applied, 0);
        let rebuilt = cell_block_to_span(&block, block.text.clone());
        assert_eq!(
            rebuilt.page_bbox(),
            span.page_bbox(),
            "carrying the pair must not turn an unmapped rect into a mapped one"
        );
    }

    #[test]
    fn test_table_new() {
        let table = Table::new();
        assert!(table.is_empty());
        assert_eq!(table.col_count, 0);
        assert!(!table.has_header);
        assert!(table.bbox.is_none());
    }

    #[test]
    fn test_table_bbox() {
        let mut table = Table::new();
        assert!(table.bbox.is_none());

        table.bbox = Some(Rect::new(10.0, 20.0, 100.0, 50.0));
        assert!(table.bbox.is_some());
        let bbox = table.bbox.unwrap();
        assert_eq!(bbox.x, 10.0);
        assert_eq!(bbox.y, 20.0);
        assert_eq!(bbox.width, 100.0);
        assert_eq!(bbox.height, 50.0);
    }

    #[test]
    fn test_table_row_new() {
        let header_row = TableRow::new(true);
        assert!(header_row.is_header);
        assert!(header_row.cells.is_empty());

        let body_row = TableRow::new(false);
        assert!(!body_row.is_header);
    }

    #[test]
    fn test_table_cell_new() {
        let cell = TableCell::new("Hello".to_string(), false);
        assert_eq!(cell.text, "Hello");
        assert!(!cell.is_header);
        assert_eq!(cell.colspan, 1);
        assert_eq!(cell.rowspan, 1);
        assert!(cell.mcids.is_empty());
    }

    #[test]
    fn test_table_cell_with_spans() {
        let cell = TableCell::new("Data".to_string(), false)
            .with_colspan(2)
            .with_rowspan(3);

        assert_eq!(cell.colspan, 2);
        assert_eq!(cell.rowspan, 3);
    }

    #[test]
    fn test_table_cell_header() {
        let cell = TableCell::new("Header".to_string(), true);
        assert!(cell.is_header);
    }

    #[test]
    fn test_table_row_add_cells() {
        let mut row = TableRow::new(false);
        row.add_cell(TableCell::new("Cell1".to_string(), false));
        row.add_cell(TableCell::new("Cell2".to_string(), false));

        assert_eq!(row.cells.len(), 2);
        assert_eq!(row.cells[0].text, "Cell1");
        assert_eq!(row.cells[1].text, "Cell2");
    }

    #[test]
    fn test_table_add_rows() {
        let mut table = Table::new();
        let mut row1 = TableRow::new(false);
        row1.add_cell(TableCell::new("A".to_string(), false));
        row1.add_cell(TableCell::new("B".to_string(), false));

        table.add_row(row1);
        assert_eq!(table.col_count, 2);
        assert_eq!(table.rows.len(), 1);
    }

    #[test]
    fn test_table_has_header() {
        let mut table = Table::new();
        assert!(!table.has_header);

        table.has_header = true;
        assert!(table.has_header);
    }

    // ============================================================================
    // find_table_elements() tests
    // ============================================================================

    /// Helper: create a minimal Table StructElem with MarkedContentRefs on a given page
    fn make_table_elem(page: u32, mcids: &[u32]) -> StructElem {
        let mut table = StructElem::new(StructType::Table);
        let mut tr = StructElem::new(StructType::TR);
        for &mcid in mcids {
            let mut td = StructElem::new(StructType::TD);
            td.add_child(StructChild::MarkedContentRef {
                mcid,
                page,
                scope: crate::structure::McidScope::Page(page),
            });
            tr.add_child(StructChild::StructElem(Box::new(td)));
        }
        table.add_child(StructChild::StructElem(Box::new(tr)));
        table
    }

    #[test]
    fn test_find_table_elements_finds_table_on_matching_page() {
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(make_table_elem(0, &[1, 2]));

        let tables = find_table_elements(&tree, 0);
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].struct_type, StructType::Table);
    }

    #[test]
    fn test_find_table_elements_skips_table_on_different_page() {
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(make_table_elem(1, &[1, 2]));

        let tables = find_table_elements(&tree, 0);
        assert!(tables.is_empty());
    }

    #[test]
    fn test_find_table_elements_empty_tree() {
        let tree = StructTreeRoot::new();
        let tables = find_table_elements(&tree, 0);
        assert!(tables.is_empty());
    }

    #[test]
    fn test_find_table_elements_multiple_tables() {
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(make_table_elem(0, &[1, 2]));
        tree.add_root_element(make_table_elem(0, &[3, 4]));

        let tables = find_table_elements(&tree, 0);
        assert_eq!(tables.len(), 2);
    }

    #[test]
    fn test_find_table_elements_nested_in_section() {
        let mut tree = StructTreeRoot::new();
        let mut sect = StructElem::new(StructType::Sect);
        sect.add_child(StructChild::StructElem(Box::new(make_table_elem(0, &[1]))));
        tree.add_root_element(sect);

        let tables = find_table_elements(&tree, 0);
        assert_eq!(tables.len(), 1);
    }

    #[test]
    fn test_find_table_elements_table_with_page_attribute() {
        let mut tree = StructTreeRoot::new();
        let mut table = StructElem::new(StructType::Table);
        table.page = Some(2);
        // No MarkedContentRef children, but page attribute matches
        tree.add_root_element(table);

        let tables = find_table_elements(&tree, 2);
        assert_eq!(tables.len(), 1);
    }

    #[test]
    fn test_find_table_elements_mixed_pages() {
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(make_table_elem(0, &[1]));
        tree.add_root_element(make_table_elem(1, &[2]));
        tree.add_root_element(make_table_elem(0, &[3]));

        let page0_tables = find_table_elements(&tree, 0);
        assert_eq!(page0_tables.len(), 2);

        let page1_tables = find_table_elements(&tree, 1);
        assert_eq!(page1_tables.len(), 1);
    }

    // ============================================================================
    // find_table_elements_all_pages() — equivalence with the per-page walk
    // ============================================================================

    /// The single-walk all-pages bucketing must match, per page, the per-page
    /// `find_table_elements` walk it replaces.
    #[test]
    fn test_find_table_elements_all_pages_matches_per_page() {
        let mut tree = StructTreeRoot::new();
        // page 0: two tables (one nested in a section), page 1: one table,
        // plus a page-attribute-only table on page 2.
        tree.add_root_element(make_table_elem(0, &[1, 2]));
        let mut sect = StructElem::new(StructType::Sect);
        sect.add_child(StructChild::StructElem(Box::new(make_table_elem(0, &[3]))));
        tree.add_root_element(sect);
        tree.add_root_element(make_table_elem(1, &[4]));
        let mut page_attr_table = StructElem::new(StructType::Table);
        page_attr_table.page = Some(2);
        tree.add_root_element(page_attr_table);

        let all = find_table_elements_all_pages(&tree);
        for page in 0..4u32 {
            let per_page = find_table_elements(&tree, page);
            let bucket = all.get(&page).cloned().unwrap_or_default();
            assert_eq!(
                bucket.len(),
                per_page.len(),
                "page {page}: bucket count must match per-page walk"
            );
            for (b, p) in bucket.iter().zip(per_page.iter()) {
                // same DFS pre-order ⇒ structurally identical elements
                assert_eq!(b.struct_type, p.struct_type);
                assert_eq!(b.page, p.page);
                assert_eq!(b.children.len(), p.children.len());
            }
        }
    }

    /// A table with content on several pages is held once: every page's
    /// bucket shares the one subtree.
    #[test]
    fn test_a_table_on_many_pages_is_held_once_for_all_of_them() {
        let mut tree = StructTreeRoot::new();
        let mut table = StructElem::new(StructType::Table);
        for page in 0..5u32 {
            let row = make_table_elem(page, &[page]);
            table.add_child(StructChild::StructElem(Box::new(row)));
        }
        tree.add_root_element(table);
        let shared = find_shared_table_elements_all_pages(&tree);
        assert_eq!(shared.len(), 5, "a bucket for each page the table is on");
        let first = &shared[&0][0];
        for page in 1..5u32 {
            assert!(
                std::sync::Arc::ptr_eq(first, &shared[&page][0]),
                "page {page} holds its own copy"
            );
        }
        // The owned form still gives each page its table.
        let owned = find_table_elements_all_pages(&tree);
        assert!((0..5u32).all(|p| owned[&p].len() == 1));
    }

    #[test]
    fn test_find_table_elements_all_pages_empty_tree() {
        let tree = StructTreeRoot::new();
        assert!(find_table_elements_all_pages(&tree).is_empty());
    }

    // ============================================================================
    // element_has_page_content() tests
    // ============================================================================

    #[test]
    fn test_element_has_page_content_via_mcid() {
        let mut elem = StructElem::new(StructType::P);
        elem.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 3,
            scope: crate::structure::McidScope::Page(3),
        });

        assert!(element_has_page_content(&elem, 3));
        assert!(!element_has_page_content(&elem, 0));
    }

    #[test]
    fn test_element_has_page_content_via_page_attribute() {
        let mut elem = StructElem::new(StructType::P);
        elem.page = Some(5);

        assert!(element_has_page_content(&elem, 5));
        assert!(!element_has_page_content(&elem, 0));
    }

    #[test]
    fn test_element_has_page_content_recursive() {
        let mut parent = StructElem::new(StructType::Sect);
        let mut child = StructElem::new(StructType::P);
        child.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 2,
            scope: crate::structure::McidScope::Page(2),
        });
        parent.add_child(StructChild::StructElem(Box::new(child)));

        assert!(element_has_page_content(&parent, 2));
        assert!(!element_has_page_content(&parent, 0));
    }

    #[test]
    fn test_element_has_page_content_empty() {
        let elem = StructElem::new(StructType::P);
        assert!(!element_has_page_content(&elem, 0));
    }

    #[test]
    fn test_element_has_page_content_object_ref_ignored() {
        let mut elem = StructElem::new(StructType::P);
        elem.add_child(StructChild::ObjectRef(1, 0));
        assert!(!element_has_page_content(&elem, 0));
    }

    // ============================================================================
    // extract_table_from_spans() tests
    // ============================================================================

    /// A row whose cells hold several lines is written a line at a time:
    /// each line holds what every cell has on that baseline.
    #[test]
    fn test_a_row_of_several_lines_is_written_a_line_at_a_time() {
        let run = |text: &str, x: f32, y: f32| {
            let mut s = make_text_span(text, None);
            s.bbox = Rect::new(x, y, 6.0 * text.len() as f32, 10.0);
            s
        };
        let cell = |runs: Vec<crate::model::TextSpan>| {
            let text = runs
                .iter()
                .map(|r| r.text.clone())
                .collect::<Vec<_>>()
                .join("\n");
            let mut c = TableCell::new(text, false);
            c.spans = runs;
            c
        };
        let mut row = TableRow::new(false);
        row.add_cell(cell(vec![run("Hires", 0.0, 700.0), run("Visitors", 0.0, 688.0)]));
        row.add_cell(cell(vec![run("290", 100.0, 700.0), run("70", 100.0, 688.0)]));
        row.add_cell(cell(vec![run("860", 200.0, 700.0), run("1210", 200.0, 688.0)]));
        let mut table = Table::new();
        table.add_row(row);
        let text = table.render_text();
        let lines: Vec<String> = text
            .lines()
            .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
            .collect();
        assert_eq!(lines, vec!["Hires 290 860", "Visitors 70 1210"], "{text}");
    }

    /// A row written a line at a time whose last cell wraps a word with a
    /// hyphen, and whose first cell has a line of its own on the cell's
    /// next line: the word is closed in its cell, not over the first
    /// cell's line that the written text puts after the hyphen; whether
    /// the hyphen stays is the one hyphen policy's to say.
    #[test]
    fn test_a_cells_wrap_is_closed_in_its_cell_before_another_cells_line() {
        let run = |text: &str, x: f32, y: f32| {
            let mut s = make_text_span(text, None);
            s.bbox = Rect::new(x, y, 6.0 * text.len() as f32, 10.0);
            s
        };
        let cell = |runs: Vec<crate::model::TextSpan>| {
            let text = runs
                .iter()
                .map(|r| r.text.clone())
                .collect::<Vec<_>>()
                .join("\n");
            let mut c = TableCell::new(text, false);
            c.spans = runs;
            c
        };
        let mut row = TableRow::new(false);
        row.add_cell(cell(vec![run("label", 0.0, 688.0)]));
        row.add_cell(cell(vec![
            run("lorem ipsum do-", 200.0, 700.0),
            run("lor sit.", 200.0, 688.0),
        ]));
        let mut table = Table::new();
        table.add_row(row);
        let text = table.render_text();
        let lines: Vec<String> = text
            .lines()
            .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
            .collect();
        assert_eq!(lines, vec!["lorem ipsum dolor", "label sit."], "{text}");
        // The first cell's line set between the cell's two lines, on a
        // baseline of its own.
        let mut row = TableRow::new(false);
        row.add_cell(cell(vec![run("label", 0.0, 692.5)]));
        row.add_cell(cell(vec![
            run("lorem ipsum do-", 200.0, 700.0),
            run("lor sit.", 200.0, 685.0),
        ]));
        let mut table = Table::new();
        table.add_row(row);
        let text = table.render_text();
        let lines: Vec<String> = text
            .lines()
            .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
            .collect();
        assert!(text.contains("dolor") && !text.contains("do-"), "{text}");
        // A compound the table draws whole elsewhere keeps its hyphen at the
        // wrap: the one hyphen policy decides, with the table's own words
        // as witnesses.
        let mut row = TableRow::new(false);
        row.add_cell(cell(vec![run("label", 0.0, 688.0)]));
        row.add_cell(cell(vec![
            run("a self-", 200.0, 700.0),
            run("contained unit", 200.0, 688.0),
        ]));
        let mut witness = TableRow::new(false);
        witness.add_cell(cell(vec![run("one", 0.0, 660.0)]));
        witness.add_cell(cell(vec![run("a self-contained part", 200.0, 660.0)]));
        let mut table = Table::new();
        table.add_row(row);
        table.add_row(witness);
        let text = table.render_text();
        let lines: Vec<String> = text
            .lines()
            .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
            .collect();
        assert!(
            lines.first().is_some_and(|l| l == "a self-contained") && lines[1] == "label unit",
            "{text}"
        );
        // A guard: the page's witnesses, given, are taken as given; the
        // page gathers its tables' runs into them itself, once.
        let none = std::collections::HashSet::new();
        let text = table.render_text_with(Some(&none), false);
        assert!(text.contains("a selfcontained"), "{text}");
        // A compound the page draws elsewhere keeps its hyphen, and a
        // document that declares its hyphens keeps every U+002D at a wrap.
        let mut row = TableRow::new(false);
        row.add_cell(cell(vec![run("label", 0.0, 688.0)]));
        row.add_cell(cell(vec![
            run("a self-", 200.0, 700.0),
            run("contained unit", 200.0, 688.0),
        ]));
        let mut table = Table::new();
        table.add_row(row);
        let page: std::collections::HashSet<String> = ["self-contained".to_string()].into();
        let text = table.render_text_with(Some(&page), false);
        assert!(text.contains("a self-contained"), "{text}");
        let text = table.render_text_with(None, true);
        assert!(text.contains("a self-contained"), "{text}");
        // A cell beside it on the line: the hyphen is not at a written
        // line's end, and stays.
        let mut row = TableRow::new(false);
        row.add_cell(cell(vec![run("label", 0.0, 688.0)]));
        row.add_cell(cell(vec![
            run("lorem ipsum do-", 200.0, 700.0),
            run("lor sit.", 200.0, 688.0),
        ]));
        row.add_cell(cell(vec![run("9", 400.0, 700.0)]));
        let mut table = Table::new();
        table.add_row(row);
        assert!(table.render_text().contains("do-"), "{}", table.render_text());
    }

    fn make_text_span(text: &str, mcid: Option<u32>) -> crate::model::TextSpan {
        use crate::layout::text_block::{Color, FontWeight};

        crate::model::TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            text_rise: 0.0,
            artifact_type: None,
            text: text.to_string(),
            bbox: Rect::new(0.0, 0.0, 50.0, 12.0),
            font_name: "Test".to_string(),
            font_size: 12.0,
            font_weight: FontWeight::Normal,
            is_italic: false,
            is_monospace: false,
            color: Color::black(),
            mcid,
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

    #[test]
    fn test_extract_table_from_spans_basic() {
        // Build a simple Table > TR > [TD, TD] structure
        let mut table_elem = StructElem::new(StructType::Table);
        let mut tr = StructElem::new(StructType::TR);
        let mut td1 = StructElem::new(StructType::TD);
        td1.add_child(StructChild::MarkedContentRef {
            mcid: 10,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        let mut td2 = StructElem::new(StructType::TD);
        td2.add_child(StructChild::MarkedContentRef {
            mcid: 11,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        tr.add_child(StructChild::StructElem(Box::new(td1)));
        tr.add_child(StructChild::StructElem(Box::new(td2)));
        table_elem.add_child(StructChild::StructElem(Box::new(tr)));

        let spans = vec![
            make_text_span("Hello", Some(10)),
            make_text_span("World", Some(11)),
            make_text_span("Unrelated", Some(99)),
        ];

        let result = extract_table_from_spans(&table_elem, &spans).unwrap();
        assert_eq!(result.rows.len(), 1);
        assert_eq!(result.rows[0].cells.len(), 2);
        assert_eq!(result.rows[0].cells[0].text, "Hello");
        assert_eq!(result.rows[0].cells[1].text, "World");
    }

    /// A tagged cell's `/ColSpan` and `/RowSpan` attributes (Table 349) are
    /// its spans; read as one-by-one, a merged header cell pushed every cell
    /// after it one column left.
    #[test]
    fn test_a_tagged_cells_col_and_row_span_are_read() {
        let mut table_elem = StructElem::new(StructType::Table);
        let mut tr = StructElem::new(StructType::TR);
        let mut th = StructElem::new(StructType::TH);
        th.attributes
            .insert("ColSpan".to_string(), crate::object::Object::Integer(2));
        th.attributes
            .insert("RowSpan".to_string(), crate::object::Object::Integer(3));
        th.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        tr.add_child(StructChild::StructElem(Box::new(th)));
        table_elem.add_child(StructChild::StructElem(Box::new(tr)));
        let spans = vec![make_text_span("Year", Some(1))];
        // One row: the span ends with the rows the table holds.
        let result = extract_table_from_spans(&table_elem, &spans).unwrap();
        assert_eq!(result.rows[0].cells[0].colspan, 2);
        assert_eq!(result.rows[0].cells[0].rowspan, 1);
        // The rows it spans, and it spans them.
        for _ in 0..2 {
            let mut row = StructElem::new(StructType::TR);
            row.add_child(StructChild::StructElem(Box::new(StructElem::new(StructType::TD))));
            table_elem.add_child(StructChild::StructElem(Box::new(row)));
        }
        let result = extract_table_from_spans(&table_elem, &spans).unwrap();
        assert_eq!(result.rows[0].cells[0].colspan, 2);
        assert_eq!(result.rows[0].cells[0].rowspan, 3);
    }

    /// A header cell tagged `/RowSpan 5` over a table of two rows of four
    /// cells each is not a span over its column: the second row has its four
    /// cells, so the span is read as 1 and the row stays under its headers.
    #[test]
    fn test_a_tagged_row_span_over_rows_that_have_all_their_cells_is_read_as_one() {
        let mut table_elem = StructElem::new(StructType::Table);
        let mut head = StructElem::new(StructType::TR);
        for k in 0..4 {
            let mut th = StructElem::new(StructType::TH);
            if k == 0 {
                th.attributes
                    .insert("RowSpan".to_string(), crate::object::Object::Integer(5));
            }
            head.add_child(StructChild::StructElem(Box::new(th)));
        }
        let mut body = StructElem::new(StructType::TR);
        for _ in 0..4 {
            body.add_child(StructChild::StructElem(Box::new(StructElem::new(StructType::TD))));
        }
        table_elem.add_child(StructChild::StructElem(Box::new(head)));
        table_elem.add_child(StructChild::StructElem(Box::new(body)));
        let result = extract_table_from_spans(&table_elem, &[]).unwrap();
        assert_eq!(result.rows[0].cells[0].rowspan, 1);
        let (placed, width) = result.placements();
        assert_eq!(width, 4);
        assert_eq!(placed[1][0].0, 0, "the body row begins in the first column");
    }

    /// A cell whose one run lies `left` points from its box's left edge and
    /// ends `right` points from its right edge (box 100 wide at x=0).
    fn drawn_cell(text: &str, run_left: f32, run_width: f32) -> TableCell {
        let mut cell = TableCell::new(text.to_string(), false);
        let mut span = make_text_span(text, None);
        span.bbox = Rect::new(run_left, 0.0, run_width, 12.0);
        cell.spans = vec![span];
        cell.bbox = Some(Rect::new(0.0, 0.0, 100.0, 12.0));
        cell
    }

    fn table_of_columns(rows: &[[TableCell; 2]]) -> Table {
        let mut table = Table::new();
        for r in rows {
            let mut row = TableRow::new(false);
            row.cells.extend(r.iter().cloned());
            table.rows.push(row);
        }
        table.col_count = 2;
        table
    }

    /// Alignment is read from where the runs are drawn: a column whose runs
    /// end on one line is right-aligned whatever its characters are
    /// (currency signs and digits of any script included), and a column
    /// whose runs begin on one line is not.
    #[test]
    fn test_a_column_is_right_aligned_where_its_runs_are_drawn_flush_right() {
        let flush_right = table_of_columns(&[
            [
                drawn_cell("Item", 2.0, 20.0),
                drawn_cell("\u{a5}9", 80.0, 18.0),
            ],
            [
                drawn_cell("Total", 2.0, 20.0),
                drawn_cell("\u{a5}1,234", 50.0, 48.0),
            ],
        ]);
        let text = flush_right.render_text();
        assert!(
            text.lines()
                .any(|l| l.ends_with("\u{a5}9") && l.contains("  ")),
            "{text:?}"
        );
        let digits = table_of_columns(&[
            [drawn_cell("a", 2.0, 5.0), drawn_cell("\u{661}", 85.0, 13.0)],
            [
                drawn_cell("b", 2.0, 5.0),
                drawn_cell("\u{661}\u{662}\u{663}\u{664}", 40.0, 58.0),
            ],
        ]);
        let text = digits.render_text();
        assert!(text.lines().next().unwrap().trim_end().ends_with('\u{661}'), "{text:?}");
        let first = text.lines().next().unwrap();
        let second = text.lines().nth(1).unwrap();
        assert_eq!(first.chars().count(), second.chars().count(), "{text:?}");
        // The first row's figure is pushed right of where the second begins.
        let col = |l: &str| {
            l.chars()
                .position(|c| ('\u{661}'..='\u{664}').contains(&c))
                .unwrap()
        };
        assert!(col(first) > col(second), "{text:?}");
    }

    /// A table's text gathers each cell's lines once, for its column's width
    /// and its row alike.
    #[test]
    fn test_each_cell_s_lines_are_gathered_once_to_render_a_table() {
        for rows in [3usize, 24] {
            let body: Vec<[TableCell; 2]> = (0..rows)
                .map(|r| {
                    [
                        drawn_cell(&format!("Row {r}"), 2.0, 30.0),
                        drawn_cell("1.5", 80.0, 15.0),
                    ]
                })
                .collect();
            let table = table_of_columns(&body);
            crate::work::reset();
            let text = table.render_text();
            assert_eq!(text.lines().count(), rows, "{text:?}");
            assert_eq!(
                crate::work::count(crate::work::Work::CellLineGathers),
                2 * rows,
                "{rows} rows of two cells"
            );
        }
    }

    #[test]
    fn test_a_column_whose_runs_begin_on_one_line_is_left_aligned() {
        let left = table_of_columns(&[
            [drawn_cell("a", 2.0, 5.0), drawn_cell("12", 4.0, 14.0)],
            [drawn_cell("b", 2.0, 5.0), drawn_cell("12345", 4.0, 35.0)],
        ]);
        let text = left.render_text();
        let start = |l: &str| l.chars().position(|c| c == '1').unwrap();
        let (first, second) = (text.lines().next().unwrap(), text.lines().nth(1).unwrap());
        assert_eq!(start(first), start(second), "{text:?}");
    }

    #[test]
    fn test_extract_table_from_spans_no_matching_mcids() {
        let mut table_elem = StructElem::new(StructType::Table);
        let mut tr = StructElem::new(StructType::TR);
        let mut td = StructElem::new(StructType::TD);
        td.add_child(StructChild::MarkedContentRef {
            mcid: 10,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        tr.add_child(StructChild::StructElem(Box::new(td)));
        table_elem.add_child(StructChild::StructElem(Box::new(tr)));

        // Spans have different MCIDs
        let spans = vec![make_text_span("Other", Some(99))];

        let result = extract_table_from_spans(&table_elem, &spans).unwrap();
        assert_eq!(result.rows.len(), 1);
        assert_eq!(result.rows[0].cells[0].text, ""); // No matching content
    }

    #[test]
    fn test_extract_table_from_spans_filters_no_mcid_spans() {
        let mut table_elem = StructElem::new(StructType::Table);
        let mut tr = StructElem::new(StructType::TR);
        let mut td = StructElem::new(StructType::TD);
        td.add_child(StructChild::MarkedContentRef {
            mcid: 5,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        tr.add_child(StructChild::StructElem(Box::new(td)));
        table_elem.add_child(StructChild::StructElem(Box::new(tr)));

        // Mix of spans with and without MCIDs
        let spans = vec![
            make_text_span("No MCID", None),
            make_text_span("Has MCID", Some(5)),
        ];

        let result = extract_table_from_spans(&table_elem, &spans).unwrap();
        assert_eq!(result.rows[0].cells[0].text, "Has MCID");
    }

    #[test]
    fn test_extract_table_from_spans_with_thead() {
        let mut table_elem = StructElem::new(StructType::Table);

        // THead > TR > TH
        let mut thead = StructElem::new(StructType::THead);
        let mut hdr_tr = StructElem::new(StructType::TR);
        let mut th = StructElem::new(StructType::TH);
        th.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        hdr_tr.add_child(StructChild::StructElem(Box::new(th)));
        thead.add_child(StructChild::StructElem(Box::new(hdr_tr)));
        table_elem.add_child(StructChild::StructElem(Box::new(thead)));

        // TBody > TR > TD
        let mut tbody = StructElem::new(StructType::TBody);
        let mut body_tr = StructElem::new(StructType::TR);
        let mut td = StructElem::new(StructType::TD);
        td.add_child(StructChild::MarkedContentRef {
            mcid: 2,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        body_tr.add_child(StructChild::StructElem(Box::new(td)));
        tbody.add_child(StructChild::StructElem(Box::new(body_tr)));
        table_elem.add_child(StructChild::StructElem(Box::new(tbody)));

        let spans = vec![
            make_text_span("Header", Some(1)),
            make_text_span("Data", Some(2)),
        ];

        let result = extract_table_from_spans(&table_elem, &spans).unwrap();
        assert!(result.has_header);
        assert_eq!(result.rows.len(), 2);
        assert!(result.rows[0].is_header);
        assert!(!result.rows[1].is_header);
        assert_eq!(result.rows[0].cells[0].text, "Header");
        assert_eq!(result.rows[1].cells[0].text, "Data");
    }

    #[test]
    fn test_extract_table_from_spans_empty_table() {
        let table_elem = StructElem::new(StructType::Table);
        let spans: Vec<crate::model::TextSpan> = vec![];

        let result = extract_table_from_spans(&table_elem, &spans).unwrap();
        assert!(result.is_empty());
    }

    /// Regression test for issue-336-example: adjacent MCID spans (gap ≤ 0) must NOT
    /// have a space inserted between them.  The PDF stores e.g. "Q" (MCID 1) and "（"
    /// (MCID 2) as separate marked-content runs that abut each other on the same line.
    /// Before the fix, extract_cell always inserted a space between any two MCID blocks,
    /// producing "Q （peu/d）" instead of the correct "Q（peu/d）".
    #[test]
    fn test_extract_cell_adjacent_mcid_spans_no_space() {
        use crate::layout::text_block::{Color, FontWeight};

        // Build TD > [MCID 1, MCID 2, MCID 3]  (three adjacent spans on the same line)
        let mut td = StructElem::new(StructType::TD);
        td.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        td.add_child(StructChild::MarkedContentRef {
            mcid: 2,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        td.add_child(StructChild::MarkedContentRef {
            mcid: 3,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        let mut tr = StructElem::new(StructType::TR);
        tr.add_child(StructChild::StructElem(Box::new(td)));
        let mut table_elem = StructElem::new(StructType::Table);
        table_elem.add_child(StructChild::StructElem(Box::new(tr)));

        // Exact coordinates from issue-336 page 0 (Q（peu/d） column header):
        //   "Q"     x=345.79 w=8.22  end=354.01
        //   "（"    x=353.83 w=10.56 end=364.39   gap=-0.18 (overlap → no space)
        //   "peu/d" x=364.39 w=25.24             gap=0.00  (touching → no space)
        let base = crate::model::TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            text_rise: 0.0,
            artifact_type: None,
            text: String::new(),
            bbox: Rect::new(0.0, 678.0, 0.0, 10.56),
            font_name: "Test".to_string(),
            font_size: 10.56,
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
        };
        let spans = vec![
            crate::model::TextSpan {
                text: "Q".into(),
                bbox: Rect::new(345.79, 678.0, 8.22, 10.56),
                mcid: Some(1),
                mcid_scope: None,
                ..base.clone()
            },
            crate::model::TextSpan {
                text: "（".into(),
                bbox: Rect::new(353.83, 678.0, 10.56, 10.56),
                mcid: Some(2),
                mcid_scope: None,
                ..base.clone()
            },
            crate::model::TextSpan {
                text: "peu/d".into(),
                bbox: Rect::new(364.39, 678.0, 25.24, 10.56),
                mcid: Some(3),
                mcid_scope: None,
                ..base.clone()
            },
        ];

        let result = extract_table_from_spans(&table_elem, &spans).unwrap();
        assert_eq!(
            result.rows[0].cells[0].text, "Q（peu/d",
            "adjacent MCID spans must not get a space inserted between them"
        );
    }

    /// Companion test: MCID spans on different lines (multi-line cell) DO get a space.
    #[test]
    fn test_extract_cell_multiline_mcid_spans_have_space() {
        let mut td = StructElem::new(StructType::TD);
        td.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        td.add_child(StructChild::MarkedContentRef {
            mcid: 2,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        let mut tr = StructElem::new(StructType::TR);
        tr.add_child(StructChild::StructElem(Box::new(td)));
        let mut table_elem = StructElem::new(StructType::Table);
        table_elem.add_child(StructChild::StructElem(Box::new(tr)));

        let base = crate::model::TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            text_rise: 0.0,
            artifact_type: None,
            text: String::new(),
            bbox: Rect::new(0.0, 0.0, 0.0, 12.0),
            font_name: "Test".to_string(),
            font_size: 12.0,
            font_weight: crate::model::FontWeight::Normal,
            is_italic: false,
            is_monospace: false,
            color: crate::model::Color::black(),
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
        };
        // Line 1: "Hello" ends at x=100, y=200.  Line 2: "World" starts at x=10, y=188.
        // y_diff = 12 > line_h * 0.5 = 6 → different lines → space inserted.
        let spans = vec![
            crate::model::TextSpan {
                text: "Hello".into(),
                bbox: Rect::new(10.0, 200.0, 90.0, 12.0),
                mcid: Some(1),
                mcid_scope: None,
                ..base.clone()
            },
            crate::model::TextSpan {
                text: "World".into(),
                bbox: Rect::new(10.0, 188.0, 90.0, 12.0),
                mcid: Some(2),
                mcid_scope: None,
                ..base.clone()
            },
        ];

        let result = extract_table_from_spans(&table_elem, &spans).unwrap();
        assert_eq!(result.rows[0].cells[0].text, "Hello World");
    }

    /// The synthesized `cell.spans` on the tagged-PDF (MCID→TextBlock) path must
    /// carry per-block `font_weight`/`is_italic`, otherwise the markdown/HTML
    /// table renderers can't emit bold/italic markers and silently fall back to
    /// plain text. Also asserts the inter-line space is carried into the span
    /// text so renderers reconstructing from spans don't glue tokens across a
    /// wrapped line.
    #[test]
    fn test_extract_cell_spans_carry_bold_italic_and_spacing() {
        use crate::layout::text_block::{Color, FontWeight};

        let mut td = StructElem::new(StructType::TD);
        td.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        td.add_child(StructChild::MarkedContentRef {
            mcid: 2,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        let mut tr = StructElem::new(StructType::TR);
        tr.add_child(StructChild::StructElem(Box::new(td)));
        let mut table_elem = StructElem::new(StructType::Table);
        table_elem.add_child(StructChild::StructElem(Box::new(tr)));

        let base = crate::model::TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            text_rise: 0.0,
            artifact_type: None,
            text: String::new(),
            bbox: Rect::new(0.0, 0.0, 0.0, 12.0),
            font_name: "Test".to_string(),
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
        };
        // Line 1: bold "Bold" (y=200).  Line 2 (wrapped): italic "Italic" (y=188).
        let spans = vec![
            crate::model::TextSpan {
                text: "Bold".into(),
                bbox: Rect::new(10.0, 200.0, 40.0, 12.0),
                font_weight: FontWeight::Bold,
                mcid: Some(1),
                mcid_scope: None,
                ..base.clone()
            },
            crate::model::TextSpan {
                text: "Italic".into(),
                bbox: Rect::new(10.0, 188.0, 40.0, 12.0),
                is_italic: true,
                mcid: Some(2),
                mcid_scope: None,
                ..base.clone()
            },
        ];

        let result = extract_table_from_spans(&table_elem, &spans).unwrap();
        let cell = &result.rows[0].cells[0];
        assert_eq!(cell.spans.len(), 2, "both MCID blocks must yield a span");
        assert_eq!(cell.spans[0].text, "Bold");
        assert!(
            matches!(cell.spans[0].font_weight, FontWeight::Bold),
            "bold block must propagate FontWeight::Bold into the synthesized span"
        );
        assert!(!cell.spans[0].is_italic, "non-italic block must not be italic");
        assert!(
            matches!(cell.spans[1].font_weight, FontWeight::Normal),
            "non-bold block must stay FontWeight::Normal"
        );
        assert!(
            cell.spans[1].is_italic,
            "italic block must propagate is_italic into the synthesized span"
        );
        assert_eq!(
            cell.spans[1].text, " Italic",
            "wrapped-line span must carry the leading inter-block space (review #533)"
        );
    }

    #[test]
    fn test_extract_cell_spans_carry_rotation_degrees() {
        use crate::layout::text_block::{Color, FontWeight};

        let mut td = StructElem::new(StructType::TD);
        td.add_child(StructChild::MarkedContentRef {
            mcid: 1,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        let mut tr = StructElem::new(StructType::TR);
        tr.add_child(StructChild::StructElem(Box::new(td)));
        let mut table_elem = StructElem::new(StructType::Table);
        table_elem.add_child(StructChild::StructElem(Box::new(tr)));

        let span = crate::model::TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            text_rise: 0.0,
            mirrored: false,
            page_rotation_applied: 0,
            artifact_type: None,
            text: "Rotated".into(),
            bbox: Rect::new(10.0, 200.0, 40.0, 12.0),
            font_name: "Test".to_string(),
            font_size: 12.0,
            font_weight: FontWeight::Normal,
            is_italic: false,
            is_monospace: false,
            color: Color::black(),
            mcid: Some(1),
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
            rotation_degrees: 90.0,
            bidi_settled: false,
            wmode: 0,
            rtl_draw_logical: false,
            visual_order: false,
            render_mode: 0,
            replacement_text: false,
            caps: Default::default(),
            clipped: false,
            font_key: 0,
        };

        let result = extract_table_from_spans(&table_elem, &[span]).unwrap();
        let cell = &result.rows[0].cells[0];
        assert_eq!(cell.spans.len(), 1);
        assert_eq!(
            cell.spans[0].rotation_degrees, 90.0,
            "cell span re-synthesis must carry the source block's rotation through, \
             not silently reset it to 0.0"
        );
    }

    /// CJK + fullwidth operator with a gap that *exceeds* the 0.15em threshold must
    /// still suppress space insertion — this exercises the new CJK-suppression branch
    /// added in fix an earlier report (the `test_extract_cell_adjacent_mcid_spans_no_space` test
    /// above only covers the gap ≤ threshold path, which never reaches this branch).
    #[test]
    fn test_extract_cell_cjk_fullwidth_gap_suppresses_space() {
        use crate::layout::text_block::{Color, FontWeight};

        // Build: TD with three MCIDs: "数" (CJK), "≤" (math op), "量" (CJK)
        // Place them with a gap of 3.0 pt (> font_size * 0.15 = 1.5 for 10 pt font)
        // so the gap branch fires, then the CJK suppression should prevent a space.
        let mut td = StructElem::new(StructType::TD);
        td.add_child(StructChild::MarkedContentRef {
            mcid: 10,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        td.add_child(StructChild::MarkedContentRef {
            mcid: 11,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        td.add_child(StructChild::MarkedContentRef {
            mcid: 12,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        let mut tr = StructElem::new(StructType::TR);
        tr.add_child(StructChild::StructElem(Box::new(td)));
        let mut table_elem = StructElem::new(StructType::Table);
        table_elem.add_child(StructChild::StructElem(Box::new(tr)));

        let base = crate::model::TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            text_rise: 0.0,
            artifact_type: None,
            text: String::new(),
            bbox: Rect::new(0.0, 100.0, 0.0, 10.0),
            font_name: "Test".to_string(),
            font_size: 10.0,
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
        };
        // "数" ends at x=10+10=20; "≤" starts at x=23 → gap=3.0 > 1.5 → gap branch fires
        // CJK("数")→math_op("≤") with at least one CJK side → suppress space
        // "≤" ends at x=23+10=33; "量" starts at x=36 → gap=3.0 → suppress space
        let spans = vec![
            crate::model::TextSpan {
                text: "数".into(),
                bbox: Rect::new(10.0, 100.0, 10.0, 10.0),
                mcid: Some(10),
                mcid_scope: None,
                ..base.clone()
            },
            crate::model::TextSpan {
                text: "≤".into(),
                bbox: Rect::new(23.0, 100.0, 10.0, 10.0),
                mcid: Some(11),
                mcid_scope: None,
                ..base.clone()
            },
            crate::model::TextSpan {
                text: "量".into(),
                bbox: Rect::new(36.0, 100.0, 10.0, 10.0),
                mcid: Some(12),
                mcid_scope: None,
                ..base.clone()
            },
        ];

        let result = extract_table_from_spans(&table_elem, &spans).unwrap();
        assert_eq!(
            result.rows[0].cells[0].text, "数≤量",
            "CJK + math-op + CJK with gap > 0.15em should not have spaces inserted: \
             got '{}'",
            result.rows[0].cells[0].text
        );
    }

    /// Counterpart: Latin + Latin with a gap exceeding the threshold MUST insert a space.
    /// This guards that the CJK-suppression branch does not affect non-CJK pairs.
    #[test]
    fn test_extract_cell_latin_gap_inserts_space() {
        use crate::layout::text_block::{Color, FontWeight};

        let mut td = StructElem::new(StructType::TD);
        td.add_child(StructChild::MarkedContentRef {
            mcid: 20,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        td.add_child(StructChild::MarkedContentRef {
            mcid: 21,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        let mut tr = StructElem::new(StructType::TR);
        tr.add_child(StructChild::StructElem(Box::new(td)));
        let mut table_elem = StructElem::new(StructType::Table);
        table_elem.add_child(StructChild::StructElem(Box::new(tr)));

        let base = crate::model::TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            text_rise: 0.0,
            artifact_type: None,
            text: String::new(),
            bbox: Rect::new(0.0, 100.0, 0.0, 10.0),
            font_name: "Test".to_string(),
            font_size: 10.0,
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
        };
        // "Hello" ends at 50; "world" starts at 53 → gap=3.0 > 1.5 → space inserted
        // Neither side is CJK, so the CJK suppression must NOT fire.
        let spans = vec![
            crate::model::TextSpan {
                text: "Hello".into(),
                bbox: Rect::new(0.0, 100.0, 50.0, 10.0),
                mcid: Some(20),
                mcid_scope: None,
                ..base.clone()
            },
            crate::model::TextSpan {
                text: "world".into(),
                bbox: Rect::new(53.0, 100.0, 30.0, 10.0),
                mcid: Some(21),
                mcid_scope: None,
                ..base.clone()
            },
        ];

        let result = extract_table_from_spans(&table_elem, &spans).unwrap();
        assert_eq!(
            result.rows[0].cells[0].text, "Hello world",
            "Latin→Latin with gap > 0.15em should insert a space: got '{}'",
            result.rows[0].cells[0].text
        );
    }
}
