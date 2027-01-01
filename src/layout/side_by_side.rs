//! Columns of prose standing side by side on part of a page, read one after
//! the other.
//!
//! ISO 32000-1:2008 §14.8.2.3 has the content of a page normally proceed "from top to
//! bottom (and, in a multiple-column layout, from column to column)". The
//! page-wide detectors answer for columns that make up the page. A few lines
//! in two columns under a figure, below a table or between two sections are
//! too small a part of it for them, and were read across, a line of each
//! column in turn. Here the columns are found from their own lines, wherever
//! they stand, and only an order that weaves them is changed.

use crate::geometry::Rect;
use crate::layout::TextSpan;
use crate::pipeline::converters::LINE_OF_TEXT_MIN_EM;
use crate::utils::safe_float_cmp;
use std::ops::Range;

/// The fewest lines a column has, and the fewest of them that are lines of
/// text (the rest are a paragraph's short last lines).
const MIN_LINES: usize = 4;
const MIN_TEXT_LINES: usize = 3;
/// The narrowest gutter, in em: wider than a word space.
const GUTTER_MIN_EM: f32 = 1.0;
/// The largest pitch between two lines of one column, in em: a paragraph's
/// space is within it, a row of a spread-out table is not.
const PITCH_MAX_EM: f32 = 2.2;
/// How much of its column's width more than half of a column's lines fill.
/// Prose is set to its measure; labels, and the cells of a table's column,
/// end where they end.
const MIN_FILL: f32 = 0.8;
/// How near its column's right edge a line ends that is set to the edge, in em.
const AT_THE_EDGE_EM: f32 = 0.3;
/// How far a line may stand out of the lines above it, in em, and still be
/// of their column.
const OUTDENT_MAX_EM: f32 = 3.0;
/// The space, in line pitches, that ends a section when every column has it
/// at one height: a heading's place, or the space between rows of blocks.
const SECTION_GAP: f32 = 1.5;
/// The space, in line pitches, between the rows of a table without rules
/// whose cells hold paragraphs. Columns of a text open their paragraphs each
/// at heights of its own; rows open in every column at once.
const ROW_GAP: f32 = 1.2;
/// More runs than a page of text sets, and more columns than stand side by
/// side: such a page is left as it is.
const MAX_RUNS: usize = 20_000;
const MAX_OPEN: usize = 200;

/// A stretch of a printed line without a gutter in it.
struct Piece {
    x0: f32,
    x1: f32,
    y: f32,
    /// The size of its widest run, and of its last.
    em: f32,
    widest: f32,
    last_em: f32,
}

/// Lines under one another.
struct Column {
    x0: f32,
    x1: f32,
    top: f32,
    last: f32,
    em: f32,
    /// Where each stands on the page, its width, and where it ends.
    lines: Vec<(f32, f32, f32)>,
}

impl Column {
    fn is_prose(&self) -> bool {
        let measure = MIN_FILL * (self.x1 - self.x0);
        self.is_prose_without(0..0, measure)
            || self.is_prose_without(self.beside_a_picture(measure), measure)
    }

    /// Whether the lines but those `set_apart` are prose, more than half of
    /// them filling `measure`.
    fn is_prose_without(&self, set_apart: Range<usize>, measure: f32) -> bool {
        let (mut lines, mut text_lines, mut full) = (0, 0, 0);
        for (k, l) in self.lines.iter().enumerate() {
            if !set_apart.contains(&k) {
                lines += 1;
                text_lines += usize::from(l.1 >= LINE_OF_TEXT_MIN_EM * self.em);
                full += usize::from(l.1 >= measure);
            }
        }
        lines >= MIN_LINES && text_lines >= MIN_TEXT_LINES && 2 * full > lines
    }

    /// The lines set around a picture at the column's left, which say nothing
    /// of its measure: one stretch without a full line in it, from the first
    /// short line that ends at the right edge to the last. A layout heuristic:
    /// cells set to the right edge mostly have the short among the full, and
    /// make no such stretch, but cells in the order of their length do. A
    /// column with a second such stretch, or one short line at its edge
    /// elsewhere, has none.
    fn beside_a_picture(&self, measure: f32) -> Range<usize> {
        let to_the_edge =
            |l: &(f32, f32, f32)| l.1 < measure && self.x1 - l.2 <= AT_THE_EDGE_EM * self.em;
        let first = self.lines.iter().position(to_the_edge);
        let last = self.lines.iter().rposition(to_the_edge);
        match first.zip(last) {
            Some((a, b)) if self.lines[a..=b].iter().all(|l| l.1 < measure) => a..b + 1,
            _ => 0..0,
        }
    }

    /// The median distance from line to line.
    fn pitch(&self) -> f32 {
        let mut steps: Vec<f32> = self.lines.windows(2).map(|w| w[0].0 - w[1].0).collect();
        steps.sort_by(|a, b| safe_float_cmp(*a, *b));
        steps.get(steps.len() / 2).copied().unwrap_or(0.0)
    }

    fn lines_within(&self, lo: f32, hi: f32) -> usize {
        self.lines.iter().filter(|l| l.0 >= lo && l.0 <= hi).count()
    }
}

/// Whether `s` is a horizontal run with ink and a finite place.
fn on_a_line(s: &TextSpan) -> bool {
    s.rotation_degrees == 0.0
        && !s.mirrored
        && s.wmode == 0
        && s.font_size > 0.0
        && [s.bbox.x, s.bbox.y, s.bbox.width, s.font_size]
            .iter()
            .all(|v| v.is_finite())
        && !s.text.trim().is_empty()
}

/// The page's lines, top first, each cut at its gutters.
fn pieces(spans: &[&TextSpan]) -> Vec<Piece> {
    let mut runs: Vec<&TextSpan> = spans.iter().copied().filter(|s| on_a_line(s)).collect();
    runs.sort_by(|a, b| safe_float_cmp(b.bbox.y, a.bbox.y));
    let mut out = Vec::new();
    let mut from = 0;
    while from < runs.len() {
        let (y, size) = (runs[from].bbox.y, runs[from].font_size);
        let mut to = from + 1;
        while to < runs.len() && y - runs[to].bbox.y <= 0.3 * size.min(runs[to].font_size) {
            to += 1;
        }
        let row = &mut runs[from..to];
        row.sort_by(|a, b| safe_float_cmp(a.bbox.x, b.bbox.x));
        for s in row.iter() {
            let end = s.bbox.x + s.bbox.width - s.trailing_space_advance();
            match out.last_mut() {
                Some(p) if goes_on(p, s, y) => {
                    p.x1 = p.x1.max(end);
                    p.last_em = s.font_size;
                    if end - s.bbox.x > p.widest {
                        (p.widest, p.em) = (end - s.bbox.x, s.font_size);
                    }
                },
                _ => out.push(Piece {
                    x0: s.bbox.x,
                    x1: end,
                    y,
                    em: s.font_size,
                    widest: end - s.bbox.x,
                    last_em: s.font_size,
                }),
            }
        }
        from = to;
    }
    out
}

/// Whether run `s` goes on with the piece before it on the row at `y`. The
/// smaller of the two runs' sizes measures the space: a drop capital or a
/// large operator does not hide a gutter.
fn goes_on(p: &Piece, s: &TextSpan, y: f32) -> bool {
    p.y == y && s.bbox.x - p.x1 < GUTTER_MIN_EM * p.last_em.min(s.font_size)
}

/// The columns of prose among `pieces` (top first).
fn columns(pieces: &[Piece]) -> Vec<Column> {
    let mut open: Vec<Column> = Vec::new();
    let mut done: Vec<Column> = Vec::new();
    for p in pieces {
        if open.len() > MAX_OPEN {
            return Vec::new();
        }
        let (mut k, mut under) = (0, None::<(usize, f32)>);
        while k < open.len() {
            let c = &open[k];
            let overlap = c.x1.min(p.x1) - c.x0.max(p.x0);
            let beyond = c.last - p.y > PITCH_MAX_EM * c.em.max(p.em);
            let slack = OUTDENT_MAX_EM * c.em;
            let one_type = p.em <= 1.25 * c.em && c.em <= 1.25 * p.em;
            // A line across the column and past it ends the column.
            let fits = p.x0 >= c.x0 - slack && p.x1 <= c.x1 + slack && one_type;
            let long = p.x1 - p.x0 >= LINE_OF_TEXT_MIN_EM * p.em;
            if beyond || (overlap > 0.0 && !fits && long) {
                done.push(open.swap_remove(k));
                continue;
            }
            // Below its last line, not another piece of it.
            if overlap > 0.0
                && fits
                && c.last - p.y > 0.5 * c.em
                && under.is_none_or(|(_, o)| overlap > o)
            {
                under = Some((k, overlap));
            }
            k += 1;
        }
        match under {
            Some((k, _)) => {
                let c = &mut open[k];
                c.x0 = c.x0.min(p.x0);
                c.x1 = c.x1.max(p.x1);
                c.last = p.y;
                c.lines.push((p.y, p.x1 - p.x0, p.x1));
            },
            None => open.push(Column {
                x0: p.x0,
                x1: p.x1,
                top: p.y,
                last: p.y,
                em: p.em,
                lines: vec![(p.y, p.x1 - p.x0, p.x1)],
            }),
        }
    }
    done.extend(open);
    done.retain(Column::is_prose);
    done
}

/// The order that reads columns of prose standing side by side each to its
/// end, where `spans` reads across them: for each place, the run to put
/// there. `None` where nothing moves. A run in one of `tables` is read by its
/// row (§14.8.4.3.4), and so is a form field's value.
pub(crate) fn columns_read_down(spans: &[&TextSpan], tables: &[Rect]) -> Option<Vec<usize>> {
    if spans.len() < 2 * MIN_LINES || spans.len() > MAX_RUNS {
        return None;
    }
    let mut columns = columns(&pieces(spans));
    if columns.len() < 2 {
        return None;
    }
    columns.sort_by(|a, b| safe_float_cmp(b.top, a.top).then(safe_float_cmp(a.x0, b.x0)));
    // Columns a gutter apart with three lines each beside the other are one
    // set.
    let beside = |a: &Column, b: &Column| {
        let em = a.em.max(b.em);
        let (lo, hi) = (a.last.max(b.last) - 0.5 * em, a.top.min(b.top) + 0.5 * em);
        (a.x1 + GUTTER_MIN_EM * em <= b.x0 || b.x1 + GUTTER_MIN_EM * em <= a.x0)
            && a.lines_within(lo, hi) >= MIN_TEXT_LINES
            && b.lines_within(lo, hi) >= MIN_TEXT_LINES
    };
    let mut set: Vec<usize> = (0..columns.len()).collect();
    for a in 0..columns.len() {
        for b in a + 1..columns.len() {
            if columns[b].top < columns[a].last {
                break;
            }
            if set[a] != set[b] && beside(&columns[a], &columns[b]) {
                let (keep, gone) = (set[a], set[b]);
                set.iter_mut()
                    .filter(|s| **s == gone)
                    .for_each(|s| *s = keep);
            }
        }
    }
    let runs: Vec<Run> = spans
        .iter()
        .enumerate()
        .filter(|(_, s)| s.rotation_degrees == 0.0 && !s.mirrored)
        .map(|(at, s)| Run {
            at,
            x0: s.bbox.x,
            x1: s.bbox.x + s.bbox.width - s.trailing_space_advance(),
            y: s.bbox.y,
        })
        .collect();
    let mut order: Vec<usize> = (0..spans.len()).collect();
    for id in 0..columns.len() {
        let of: Vec<&Column> = (0..columns.len())
            .filter(|&k| set[k] == id)
            .map(|k| &columns[k])
            .collect();
        if of.len() >= 2 {
            read_set_down(spans, &runs, &of, tables, &mut order);
        }
    }
    order
        .iter()
        .enumerate()
        .any(|(k, &o)| k != o)
        .then_some(order)
}

/// Where a run stands, and its place in the order.
struct Run {
    at: usize,
    x0: f32,
    x1: f32,
    y: f32,
}

/// Order the runs of one set of side-by-side columns column by column, in the
/// places they hold.
fn read_set_down(
    spans: &[&TextSpan],
    runs: &[Run],
    columns: &[&Column],
    tables: &[Rect],
    order: &mut [usize],
) {
    // Columns over one another are one lane.
    let mut lanes: Vec<(f32, f32)> = columns.iter().map(|c| (c.x0, c.x1)).collect();
    lanes.sort_by(|a, b| safe_float_cmp(a.0, b.0));
    lanes.dedup_by(|b, a| {
        let one = b.0 < a.1;
        if one {
            a.1 = a.1.max(b.1);
        }
        one
    });
    if lanes.len() < 2 {
        return;
    }
    let em = columns.iter().map(|c| c.em).fold(0.0, f32::max);
    let top = columns.iter().map(|c| c.top).fold(f32::MIN, f32::max) + 0.7 * em;
    let bottom = columns.iter().map(|c| c.last).fold(f32::MAX, f32::min) - 0.5 * em;
    let pitch = columns.iter().map(|c| c.pitch()).fold(0.0, f32::max);
    let lane_of = |r: &Run| {
        lanes
            .iter()
            .position(|l| r.x0 >= l.0 - em && r.x1 <= l.1 + em)
    };
    // The runs of the lanes: each one's place in the order, lane and height.
    let mut held: Vec<(usize, usize, f32)> = Vec::new();
    let mut others: Vec<usize> = Vec::new();
    for r in runs.iter().filter(|r| r.y <= top && r.y >= bottom) {
        match lane_of(r) {
            Some(lane) => {
                let of_a_row = crate::document::is_widget_span(spans[r.at])
                    || tables.iter().any(|t| {
                        r.y >= t.y && r.y <= t.y + t.height && r.x1 > t.x && r.x0 < t.x + t.width
                    });
                if of_a_row {
                    return;
                }
                held.push((r.at, lane, r.y));
            },
            None if !spans[r.at].text.trim().is_empty() => others.push(r.at),
            None => {},
        }
    }
    // Something else stands in the columns' rows and is read among them (a
    // third cell, a key, a line across): the columns are not all there is.
    let (Some(first), Some(last)) = (held.first(), held.last()) else {
        return;
    };
    if others.iter().any(|&o| o > first.0 && o < last.0) {
        return;
    }
    let rtl = crate::text::rtl_detector::is_rtl_dominant(
        held.iter().map(|&(k, ..)| spans[k].text.as_str()),
    );
    // Each section, between the spaces every column has at one height, is
    // read on its own: what stands over such a space comes before what
    // stands under it, in every column (§14.8.2.3).
    let mut heights: Vec<f32> = held.iter().map(|h| h.2).collect();
    heights.sort_by(|a, b| safe_float_cmp(*b, *a));
    let spaces = |heights: &[f32]| {
        heights
            .windows(2)
            .filter(|w| w[0] - w[1] > ROW_GAP * pitch)
            .count()
    };
    let shared = spaces(&heights);
    let in_rows = shared >= 2
        && (0..lanes.len()).all(|lane| {
            let mut own: Vec<f32> = held.iter().filter(|h| h.1 == lane).map(|h| h.2).collect();
            own.sort_by(|a, b| safe_float_cmp(*b, *a));
            spaces(&own) == shared
        });
    let gap = if in_rows { ROW_GAP } else { SECTION_GAP };
    let mut from = 0;
    let mut sections: Vec<Vec<(usize, usize)>> = Vec::new();
    for k in 1..=heights.len() {
        if k < heights.len() && heights[k - 1] - heights[k] <= gap * pitch {
            continue;
        }
        let (hi, lo) = (heights[from], heights[k - 1]);
        from = k;
        let section = held.iter().filter(|h| h.2 <= hi && h.2 >= lo);
        sections.push(section.map(|&(at, lane, _)| (at, lane)).collect());
    }
    // Where a column is already read on past such a space before the next
    // column begins, the space parts nothing: the two stretches are one, or
    // what is moved in the one would land inside the other.
    sections.retain(|s| !s.is_empty());
    sections.sort_by_key(|s| s[0].0);
    let mut stretches: Vec<Vec<(usize, usize)>> = Vec::new();
    for section in sections {
        match stretches.last_mut() {
            Some(open) if open.iter().any(|o| o.0 > section[0].0) => {
                open.extend(section);
                open.sort_by_key(|o| o.0);
            },
            _ => stretches.push(section),
        }
    }
    let mut moved: Vec<(usize, usize)> = Vec::new();
    for section in stretches {
        let turns = section.windows(2).filter(|w| w[0].1 != w[1].1).count();
        if turns < lanes.len() {
            continue;
        }
        let mut read = section.clone();
        read.sort_by_key(|&(_, lane)| if rtl { lanes.len() - lane } else { lane });
        moved.extend(
            section
                .iter()
                .zip(&read)
                .map(|(&(place, _), &(run, _))| (place, run)),
        );
    }
    // Two lines of a lane already read one after the other stay so: where a
    // move would part them, text that runs into the columns from outside
    // would be cut.
    let mut run_at: Vec<usize> = (0..spans.len()).collect();
    for &(place, run) in &moved {
        run_at[place] = run;
    }
    let shown = |k: &usize| !spans[*k].text.trim().is_empty();
    let now: Vec<usize> = run_at.into_iter().filter(shown).collect();
    let mut after = vec![usize::MAX; spans.len()];
    for w in now.windows(2) {
        after[w[0]] = w[1];
    }
    let mut run_of: Vec<Option<&Run>> = vec![None; spans.len()];
    for r in runs {
        run_of[r.at] = Some(r);
    }
    let before: Vec<usize> = (0..spans.len()).filter(shown).collect();
    let parted = before
        .windows(2)
        .filter(|w| after[w[0]] != w[1])
        .filter_map(|w| run_of[w[0]].zip(run_of[w[1]]))
        .any(|(a, b)| {
            (0.0..=SECTION_GAP * pitch).contains(&(a.y - b.y))
                && lane_of(a).is_some_and(|lane| lane_of(b) == Some(lane))
        });
    if parted {
        return;
    }
    for (place, run) in moved {
        order[place] = run;
    }
}

#[cfg(test)]
#[path = "_tests/side_by_side__tests.rs"]
mod tests;
