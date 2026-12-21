//! Reading order of recognised text boxes.
//!
//! The detector returns one box per text line (or per word run), in no
//! particular order. This module turns the boxes into lines, and the lines
//! into reading order, from the boxes' own geometry:
//!
//! - Two boxes are on one line when their vertical extents overlap by half
//!   of the shorter one. The test is relative to the boxes' heights, so it
//!   holds at 100 dpi and at 600 dpi alike.
//! - A page set in columns is read column by column. A gutter is a gap in
//!   the horizontal projection of the boxes that is wider than a line is
//!   high; boxes wider than most of the text block (a heading, a footer)
//!   do not take part in finding it, and are read in their place between
//!   the column runs above and below them.
//! - A blank line (a paragraph break) is put where the space between two
//!   lines is wide compared to the space between the lines of the page.
//!
//! Every ordering step sorts on a numeric key and sweeps, so the order is
//! total whatever the input holds, and the cost is `O(n log n)`.

use crate::utils::safe_float_cmp;

/// A recognised text box: its extent with y growing downward, and whether
/// its text is written right to left.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TextBox {
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
    pub rtl: bool,
}

impl TextBox {
    fn is_valid(&self) -> bool {
        [self.left, self.top, self.right, self.bottom]
            .iter()
            .all(|v| v.is_finite())
    }

    fn normalised(&self) -> Self {
        Self {
            left: self.left.min(self.right),
            right: self.left.max(self.right),
            top: self.top.min(self.bottom),
            bottom: self.top.max(self.bottom),
            rtl: self.rtl,
        }
    }

    fn width(&self) -> f32 {
        self.right - self.left
    }

    fn height(&self) -> f32 {
        self.bottom - self.top
    }

    fn centre_y(&self) -> f32 {
        (self.top + self.bottom) * 0.5
    }
}

/// One line of the arrangement.
#[derive(Debug, Clone)]
pub(crate) struct Line {
    /// Indices into the input, in the order the line is read.
    pub members: Vec<usize>,
    /// Extent of the line, y growing downward.
    pub top: f32,
    pub bottom: f32,
    /// A paragraph (or column) break lies before this line.
    pub break_before: bool,
}

/// A gutter is this many median box heights wide at least.
const GUTTER_HEIGHTS: f32 = 1.5;
/// A column's boxes are this many median box heights wide, typically, at
/// least; narrower "columns" are the cells of a table or a form.
const COLUMN_HEIGHTS: f32 = 4.0;
/// A box wider than this fraction of the text block spans its columns.
const SPANNING_FRACTION: f32 = 0.6;
/// Two boxes share a line when they overlap by this fraction of the
/// shorter one's height.
const SAME_LINE_OVERLAP: f32 = 0.5;
/// A gap is a paragraph break when it is this many times the page's usual
/// gap between lines ...
const BREAK_GAP_RATIO: f32 = 1.8;
/// ... and at least this fraction of a median box height.
const BREAK_GAP_HEIGHTS: f32 = 0.5;

/// The lines of `boxes` in reading order. Every index of `boxes` appears
/// exactly once; a box with a non-finite coordinate cannot be placed and
/// is given a line of its own after the others, in input order.
///
/// `rtl_page` reads the columns right to left.
pub(crate) fn arrange(boxes: &[TextBox], rtl_page: bool) -> Vec<Line> {
    let norm: Vec<TextBox> = boxes.iter().map(TextBox::normalised).collect();
    let valid: Vec<usize> = (0..norm.len()).filter(|&i| norm[i].is_valid()).collect();

    let median_height = median(valid.iter().map(|&i| norm[i].height()).filter(|h| *h > 0.0));

    let mut lines = match columns(&norm, &valid, median_height) {
        Some(cols) => column_lines(&norm, &valid, &cols, rtl_page),
        None => group_lines(&norm, valid.clone(), median_height),
    };
    mark_breaks(&mut lines, median_height);

    for i in 0..norm.len() {
        if !norm[i].is_valid() {
            lines.push(Line {
                members: vec![i],
                top: f32::NAN,
                bottom: f32::NAN,
                break_before: false,
            });
        }
    }
    lines
}

fn median(values: impl Iterator<Item = f32>) -> f32 {
    let mut v: Vec<f32> = values.collect();
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| safe_float_cmp(*a, *b));
    v[v.len() / 2]
}

/// Whether two boxes sit on one line: their vertical extents overlap by
/// `SAME_LINE_OVERLAP` of the shorter one. Boxes without height are on a
/// line when their centres are within half a median height.
fn same_line(a: &TextBox, b: &TextBox, median_height: f32) -> bool {
    let shorter = a.height().min(b.height());
    if shorter <= 0.0 {
        return (a.centre_y() - b.centre_y()).abs() <= median_height * 0.5;
    }
    let overlap = a.bottom.min(b.bottom) - a.top.max(b.top);
    overlap >= shorter * SAME_LINE_OVERLAP
}

/// `indices` grouped into lines, top to bottom, each line left to right
/// (right to left when its text is).
fn group_lines(norm: &[TextBox], mut indices: Vec<usize>, median_height: f32) -> Vec<Line> {
    indices.sort_by(|&a, &b| {
        safe_float_cmp(norm[a].centre_y(), norm[b].centre_y())
            .then_with(|| safe_float_cmp(norm[a].left, norm[b].left))
            .then_with(|| a.cmp(&b))
    });
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for i in indices {
        match groups.last_mut() {
            Some(group)
                if group
                    .last()
                    .is_some_and(|&last| same_line(&norm[last], &norm[i], median_height)) =>
            {
                group.push(i)
            },
            _ => groups.push(vec![i]),
        }
    }
    groups
        .into_iter()
        .map(|mut members| {
            let rtl = members.iter().filter(|&&i| norm[i].rtl).count() * 2 > members.len();
            members.sort_by(|&a, &b| {
                let order = safe_float_cmp(norm[a].left, norm[b].left);
                (if rtl { order.reverse() } else { order }).then_with(|| a.cmp(&b))
            });
            let top = members
                .iter()
                .map(|&i| norm[i].top)
                .fold(f32::INFINITY, f32::min);
            let bottom = members
                .iter()
                .map(|&i| norm[i].bottom)
                .fold(f32::NEG_INFINITY, f32::max);
            Line {
                members,
                top,
                bottom,
                break_before: false,
            }
        })
        .collect()
}

/// The columns of the page as lists of box indices (left to right), or
/// `None` when the page is not set in columns.
fn columns(norm: &[TextBox], valid: &[usize], median_height: f32) -> Option<Vec<Vec<usize>>> {
    if median_height <= 0.0 || valid.len() < 4 {
        return None;
    }
    let block_left = valid
        .iter()
        .map(|&i| norm[i].left)
        .fold(f32::INFINITY, f32::min);
    let block_right = valid
        .iter()
        .map(|&i| norm[i].right)
        .fold(f32::NEG_INFINITY, f32::max);
    let block_width = block_right - block_left;
    if block_width <= 0.0 {
        return None;
    }
    let mut narrow: Vec<usize> = valid
        .iter()
        .copied()
        .filter(|&i| norm[i].width() <= block_width * SPANNING_FRACTION)
        .collect();
    narrow.sort_by(|&a, &b| safe_float_cmp(norm[a].left, norm[b].left).then_with(|| a.cmp(&b)));

    let mut cols: Vec<Vec<usize>> = Vec::new();
    let mut reach = f32::NEG_INFINITY;
    for i in narrow {
        let starts_column =
            cols.is_empty() || norm[i].left - reach >= median_height * GUTTER_HEIGHTS;
        if starts_column {
            cols.push(vec![i]);
        } else if let Some(col) = cols.last_mut() {
            col.push(i);
        }
        reach = reach.max(norm[i].right);
    }
    if cols.len() < 2 {
        return None;
    }
    // Every column must look like a column of text: several lines, each
    // wide. Narrow cells in rows are a table, which keeps its rows.
    for col in &cols {
        if col.len() < 2 {
            return None;
        }
        let width = median(col.iter().map(|&i| norm[i].width()));
        if width < median_height * COLUMN_HEIGHTS {
            return None;
        }
        if group_lines(norm, col.clone(), median_height).len() < 2 {
            return None;
        }
    }
    Some(cols)
}

/// The lines of a page in columns: runs of column text are read column by
/// column, and a spanning box is read where it stands between the runs.
fn column_lines(
    norm: &[TextBox],
    valid: &[usize],
    cols: &[Vec<usize>],
    rtl_page: bool,
) -> Vec<Line> {
    let mut column_of: Vec<Option<usize>> = vec![None; norm.len()];
    for (c, col) in cols.iter().enumerate() {
        for &i in col {
            column_of[i] = Some(c);
        }
    }
    let median_height = median(valid.iter().map(|&i| norm[i].height()).filter(|h| *h > 0.0));
    let mut by_height: Vec<usize> = valid.to_vec();
    by_height.sort_by(|&a, &b| {
        safe_float_cmp(norm[a].centre_y(), norm[b].centre_y()).then_with(|| a.cmp(&b))
    });

    let mut order: Vec<usize> = (0..cols.len()).collect();
    if rtl_page {
        order.reverse();
    }

    let mut out: Vec<Line> = Vec::new();
    let mut run: Vec<Vec<usize>> = vec![Vec::new(); cols.len()];
    let mut spanning: Vec<usize> = Vec::new();

    fn flush_columns(
        out: &mut Vec<Line>,
        run: &mut [Vec<usize>],
        order: &[usize],
        norm: &[TextBox],
        median_height: f32,
    ) {
        for &c in order {
            let members = std::mem::take(&mut run[c]);
            if members.is_empty() {
                continue;
            }
            let mut lines = group_lines(norm, members, median_height);
            if let Some(first) = lines.first_mut() {
                first.break_before = true;
            }
            out.append(&mut lines);
        }
    }
    fn flush_spanning(
        out: &mut Vec<Line>,
        spanning: &mut Vec<usize>,
        norm: &[TextBox],
        median_height: f32,
    ) {
        if spanning.is_empty() {
            return;
        }
        let mut lines = group_lines(norm, std::mem::take(spanning), median_height);
        out.append(&mut lines);
    }

    for i in by_height {
        match column_of[i] {
            Some(c) => {
                flush_spanning(&mut out, &mut spanning, norm, median_height);
                run[c].push(i);
            },
            None => {
                flush_columns(&mut out, &mut run, &order, norm, median_height);
                spanning.push(i);
            },
        }
    }
    flush_columns(&mut out, &mut run, &order, norm, median_height);
    flush_spanning(&mut out, &mut spanning, norm, median_height);
    out
}

/// Set `break_before` on the lines that open a paragraph: the first line
/// after a column change or after a gap wide against the page's usual one.
fn mark_breaks(lines: &mut [Line], median_height: f32) {
    let gaps: Vec<f32> = lines
        .windows(2)
        .filter(|w| w[1].top >= w[0].top)
        .map(|w| (w[1].top - w[0].bottom).max(0.0))
        .collect();
    let usual = median(gaps.into_iter());
    for k in 1..lines.len() {
        let (prev_top, prev_bottom) = (lines[k - 1].top, lines[k - 1].bottom);
        let moved_up = lines[k].top < prev_top;
        let gap = (lines[k].top - prev_bottom).max(0.0);
        let wide = gap >= median_height * BREAK_GAP_HEIGHTS && gap >= usual * BREAK_GAP_RATIO;
        if moved_up || wide {
            lines[k].break_before = true;
        }
    }
    if let Some(first) = lines.first_mut() {
        first.break_before = false;
    }
}

/// The text of `lines`: the words of a line joined by a space, the lines
/// by a newline, and an empty line where a paragraph or column begins.
/// `text_of` gives the text of one input index.
pub(crate) fn join_lines<'a>(lines: &[Line], text_of: impl Fn(usize) -> &'a str) -> String {
    let mut out = String::new();
    for (n, line) in lines.iter().enumerate() {
        if n > 0 {
            out.push('\n');
            if line.break_before {
                out.push('\n');
            }
        }
        for (k, &member) in line.members.iter().enumerate() {
            if k > 0 {
                out.push(' ');
            }
            out.push_str(text_of(member));
        }
    }
    out
}

#[cfg(test)]
#[path = "_tests/reading_order__tests.rs"]
mod tests;
