//! Inline text flow: the runs of text in a block become lines.
//!
//! A block whose content is all inline-level (text, `<br>`, inline elements,
//! images and inline blocks) establishes an inline formatting context (CSS 2.1
//! §9.4.2). This module fills it: it collapses white space as `white-space`
//! asks (CSS Text 3 §4), finds the break opportunities (UAX #14), breaks
//! greedily at the width it is given using the advances a caller measures,
//! shortens the lines that sit beside a float (CSS 2.1 §9.5), aligns each line
//! (`text-align`) and reports where every piece sits.
//!
//! Widths come from a caller's measure function, so that the width a block is
//! laid out at and the width the text is painted at come from the same font.

use unicode_linebreak::linebreaks;

use super::box_tree::BoxId;
use super::inline::{TextAlign, WhiteSpace};

/// A run of text in one style.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FlowRun {
    /// The text box the run comes from; the measure function and the painter
    /// look the run's font and colour up from it.
    pub source: BoxId,
    /// The run's text as written.
    pub text: String,
    /// Font size in px.
    pub font_size_px: f32,
    /// Line height in px.
    pub line_height_px: f32,
}

impl FlowRun {
    /// A run of `text` from the text box `source`.
    pub fn new(
        source: BoxId,
        text: impl Into<String>,
        font_size_px: f32,
        line_height_px: f32,
    ) -> Self {
        Self {
            source,
            text: text.into(),
            font_size_px,
            line_height_px,
        }
    }
}

/// One item of an inline formatting context.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum FlowItem {
    /// Text.
    Run(FlowRun),
    /// A forced line break (`<br>`). It ends a line, which is as tall as the
    /// style the break is in makes it, even when the line holds nothing else.
    Break {
        /// The box of the break.
        source: BoxId,
        /// Font size in px.
        font_size_px: f32,
        /// Line height in px.
        line_height_px: f32,
    },
    /// An atomic inline-level box (an image, an inline block): one unbreakable
    /// box of a known size that sits on the baseline (CSS 2.1 §10.8.1). The
    /// line may break before and after it (CSS Text 3 §5.1).
    Atomic {
        /// The box.
        source: BoxId,
        /// Width of its margin box, px.
        width: f32,
        /// Height of its margin box, px.
        height: f32,
        /// Distance from the top of its margin box to its baseline, px.
        ascent: f32,
    },
    /// The start or end edge of an inline box: its margin, border and padding
    /// on that side, which take room in the line (CSS 2.1 §10.3.1) but are no
    /// place to break it.
    Edge {
        /// The inline box.
        source: BoxId,
        /// Margin, border and padding on that side, px.
        width: f32,
        /// The start edge (else the end edge).
        start: bool,
    },
}

impl FlowItem {
    /// A forced line break in the style of `source`.
    pub fn line_break(source: BoxId, font_size_px: f32, line_height_px: f32) -> Self {
        Self::Break {
            source,
            font_size_px,
            line_height_px,
        }
    }

    /// An atomic inline of `width` x `height` (margin box) whose baseline is
    /// `ascent` below its top.
    pub fn atomic(source: BoxId, width: f32, height: f32, ascent: f32) -> Self {
        Self::Atomic {
            source,
            width,
            height,
            ascent,
        }
    }

    /// The start (`start`) or end edge of the inline box `source`.
    pub fn edge(source: BoxId, width: f32, start: bool) -> Self {
        Self::Edge {
            source,
            width,
            start,
        }
    }
}

/// What a line needs to know of the item a character came from.
#[derive(Clone, Copy)]
struct Metric {
    source: BoxId,
    font_size_px: f32,
    line_height_px: f32,
    /// A box of a fixed width rather than text: an atomic inline or an edge.
    fixed: Option<f32>,
    /// `(height, ascent)` of an atomic inline.
    atomic: Option<(f32, f32)>,
}

impl Metric {
    /// Ascent above and descent below the baseline the item adds to a line:
    /// the half-leading model for text (CSS 2.1 §10.8.1), the margin box for
    /// an atomic inline, nothing for an edge.
    fn extent(&self) -> Option<(f32, f32)> {
        if let Some((height, ascent)) = self.atomic {
            return Some((ascent, height - ascent));
        }
        if self.fixed.is_some() {
            return None;
        }
        Some(text_extent(self.font_size_px, self.line_height_px))
    }
}

/// Ascent and descent of text at `font_size_px` in a line `line_height_px`
/// tall: the em box is set 0.8 em above the baseline and the leading is split
/// evenly above and below it.
fn text_extent(font_size_px: f32, line_height_px: f32) -> (f32, f32) {
    let ascent = (line_height_px - font_size_px) / 2.0 + 0.8 * font_size_px;
    (ascent, line_height_px - ascent)
}

/// A piece of a line: text in one style that is painted from one point, or a
/// box of a fixed width (an atomic inline, the edge of an inline box) whose
/// text is empty.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FlowPiece {
    /// The text box the piece comes from.
    pub source: BoxId,
    /// The text.
    pub text: String,
    /// Distance from the left edge of the content box, px.
    pub x: f32,
    /// Advance width, px.
    pub width: f32,
    /// Font size, px.
    pub font_size_px: f32,
    /// Index of the item the piece comes from.
    pub item: usize,
}

/// One line of the context.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FlowLine {
    /// Distance from the top of the content box, px.
    pub y: f32,
    /// Line height, px.
    pub height: f32,
    /// Distance from the line's top to its baseline, px.
    pub baseline: f32,
    /// Width of the line's content before alignment, px.
    pub width: f32,
    /// The pieces, in visual order from left to right.
    pub pieces: Vec<FlowPiece>,
}

/// Advance width in px of `text` at `font_size_px` for the text box `source`.
pub type Measure<'a> = dyn Fn(BoxId, &str, f32) -> f32 + 'a;

/// A float beside the content box, which the lines it is beside are kept clear
/// of (CSS 2.1 §9.5). Coordinates are px from the content box's top-left.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Exclusion {
    /// Top of the float's margin box.
    pub top: f32,
    /// Bottom of the float's margin box.
    pub bottom: f32,
    /// How far the float reaches in from the left edge (a left float), px.
    pub left: f32,
    /// How far the float reaches in from the right edge (a right float), px.
    pub right: f32,
}

/// What else shapes the lines of a context.
#[derive(Debug, Clone, Copy, Default)]
pub struct FlowOptions<'a> {
    /// `(font size, line height)` of the block itself: every line is at least
    /// as tall as text in it would make it (the strut, CSS 2.1 §10.8.1).
    pub strut: Option<(f32, f32)>,
    /// The floats the lines are kept clear of.
    pub exclusions: &'a [Exclusion],
}

/// How wide a tab is, in spaces (CSS Text 3 `tab-size` initial value).
const TAB_SPACES: usize = 8;

/// U+00AD: a place a word may break, shown as a hyphen when it does and not
/// at all when it does not (CSS Text 3 §5.1).
const SOFT_HYPHEN: char = '\u{ad}';

/// The character a box of a fixed width stands as in the flow: U+FFFC, which
/// UAX #14 lets a line break before and after, as an atomic inline does.
const OBJECT: char = '\u{fffc}';

/// The character the edge of an inline box stands as. It is left out of the
/// text the break opportunities are found in.
const EDGE: char = '\u{2060}';

/// One character of the flow, with the run it came from.
#[derive(Clone, Copy)]
struct Cell {
    ch: char,
    run: usize,
    /// The character is a forced break.
    hard: bool,
}

/// Fill an inline formatting context.
///
/// `width_px` is the width of the content box; `f32::INFINITY` lays the text
/// out on as few lines as its forced breaks leave, and `0.0` puts every
/// breakable word on a line of its own (the min-content layout). `rtl` is the
/// paragraph's direction: it makes `start` mean right and orders the pieces of
/// a line from right to left.
pub fn flow_text(
    items: &[FlowItem],
    width_px: f32,
    align: TextAlign,
    white_space: WhiteSpace,
    rtl: bool,
    measure: &Measure<'_>,
) -> Vec<FlowLine> {
    flow_text_with(items, width_px, align, white_space, rtl, measure, FlowOptions::default())
}

/// [`flow_text`] with a strut and floats to keep clear of.
///
/// A line beside a float is shortened by the part of the width the float
/// takes; a line whose first piece does not fit beside the floats moves down
/// to where the lowest of them that is in its way ends, until it fits or no
/// float is left beside it (CSS 2.1 §9.5). Floats are only kept clear of at a
/// finite width.
pub fn flow_text_with(
    items: &[FlowItem],
    width_px: f32,
    align: TextAlign,
    white_space: WhiteSpace,
    rtl: bool,
    measure: &Measure<'_>,
    options: FlowOptions<'_>,
) -> Vec<FlowLine> {
    let runs: Vec<Metric> = items
        .iter()
        .map(|i| match i {
            FlowItem::Run(r) => Metric {
                source: r.source,
                font_size_px: r.font_size_px,
                line_height_px: r.line_height_px,
                fixed: None,
                atomic: None,
            },
            FlowItem::Break {
                source,
                font_size_px,
                line_height_px,
            } => Metric {
                source: *source,
                font_size_px: *font_size_px,
                line_height_px: *line_height_px,
                fixed: None,
                atomic: None,
            },
            FlowItem::Atomic {
                source,
                width,
                height,
                ascent,
            } => Metric {
                source: *source,
                font_size_px: 0.0,
                line_height_px: 0.0,
                fixed: Some(width.max(0.0)),
                atomic: Some((height.max(0.0), ascent.clamp(0.0, height.max(0.0)))),
            },
            FlowItem::Edge { source, width, .. } => Metric {
                source: *source,
                font_size_px: 0.0,
                line_height_px: 0.0,
                fixed: Some(*width),
                atomic: None,
            },
        })
        .collect();
    let cells = collect_cells(items, white_space);
    if cells.is_empty() || runs.is_empty() {
        return Vec::new();
    }
    let wraps = !matches!(white_space, WhiteSpace::Pre | WhiteSpace::Nowrap);
    let collapses = !matches!(white_space, WhiteSpace::Pre | WhiteSpace::PreWrap);
    let exclusions: &[Exclusion] = if width_px.is_finite() {
        options.exclusions
    } else {
        &[]
    };

    // Segments: the cells between two break opportunities. A segment's
    // trailing spaces hang: they take no part in whether it fits.
    let ends = segment_ends(&cells, items, wraps);
    let width_of = |from: usize, to: usize| -> f32 { span_width(&cells, from, to, &runs, measure) };
    let trimmed = |from: usize, to: usize| -> (usize, usize) {
        let (mut from, mut to) = (from, to);
        if collapses {
            while to > from && cells[to - 1].ch == ' ' {
                to -= 1;
            }
            while from < to && cells[from].ch == ' ' {
                from += 1;
            }
        }
        (from, to)
    };
    // Height and baseline of a line: the strut and every item on it, aligned
    // on one baseline; an empty line takes the item it sits in.
    let metrics_of = |from: usize, to: usize| -> (f32, f32) {
        let (mut ascent, mut descent) = options
            .strut
            .map_or((0.0f32, 0.0f32), |(size, lh)| text_extent(size, lh));
        let mut take = |r: usize| {
            if let Some((a, d)) = runs[r.min(runs.len() - 1)].extent() {
                ascent = ascent.max(a);
                descent = descent.max(d);
            }
        };
        if from < to {
            let mut last = usize::MAX;
            for c in &cells[from..to] {
                if c.run != last {
                    take(c.run);
                    last = c.run;
                }
            }
        } else {
            take(cells.get(from).map_or(0, |c| c.run));
        }
        ((ascent + descent).max(1.0), ascent)
    };
    // Where a line `height` tall may start at `y` or below, and how much room
    // it has there: the band beside the floats, moved down past them until
    // `need` px fit.
    let band = |y: f32, height: f32, need: f32| -> (f32, f32, f32) {
        let mut y = y;
        for _ in 0..=exclusions.len() {
            let (mut left, mut right) = (0.0f32, 0.0f32);
            let mut clear_at: Option<f32> = None;
            for e in exclusions {
                if e.top < y + height - 1e-3 && e.bottom > y + 1e-3 {
                    left = left.max(e.left);
                    right = right.max(e.right);
                    clear_at = Some(clear_at.map_or(e.bottom, |c: f32| c.min(e.bottom)));
                }
            }
            let avail = (width_px - left - right).max(0.0);
            match clear_at {
                Some(next) if need > avail + 1e-3 && next > y => y = next,
                _ => return (y, left.min(width_px), avail),
            }
        }
        (y, 0.0, width_px)
    };

    struct Line {
        from: usize,
        to: usize,
        hard: bool,
        y: f32,
        left: f32,
        avail: f32,
        height: f32,
        baseline: f32,
    }
    let mut lines: Vec<Line> = Vec::new();
    let mut y = 0.0f32;
    let (mut line_from, mut line_used, mut line_end) = (0usize, 0.0f32, 0usize);
    let (mut line_y, mut line_left, mut line_avail) = (0.0f32, 0.0f32, width_px);
    // A soft hyphen the line was last filled up to, whose hyphen does not fit:
    // the segment it ends, and the line as it was before that segment.
    let mut overfull_hyphen: Option<(usize, usize, f32)> = None;
    let seg_start = |i: usize| if i == 0 { 0 } else { ends[i - 1] };
    let close = |lines: &mut Vec<Line>,
                 y: &mut f32,
                 from: usize,
                 to: usize,
                 hard: bool,
                 line_y: f32,
                 left: f32,
                 avail: f32| {
        let (f, t) = trimmed(from, to);
        let (height, baseline) = metrics_of(f, t);
        lines.push(Line {
            from,
            to,
            hard,
            y: line_y,
            left,
            avail,
            height,
            baseline,
        });
        *y = line_y + height;
    };
    let mut i = 0usize;
    while i < ends.len() {
        let start = seg_start(i);
        let end = ends[i];
        let hard = cells[end - 1].hard;
        // Visible part of the segment and its trailing spaces.
        let mut visible_end = if hard { end - 1 } else { end };
        while visible_end > start && cells[visible_end - 1].ch == ' ' {
            visible_end -= 1;
        }
        let visible = width_of(start, visible_end);
        let hang = width_of(visible_end, if hard { end - 1 } else { end });
        let at_line_start = line_end == line_from;
        // A segment of nothing but spaces opens no line (collapsed white
        // space at a line's start is dropped).
        if collapses && at_line_start && visible_end == start && !hard {
            line_from = end;
            line_end = end;
            i += 1;
            continue;
        }
        if at_line_start {
            let (h, _) = metrics_of(start, visible_end.max(start + 1).min(cells.len()));
            let (by, left, avail) = if exclusions.is_empty() {
                (y, 0.0, width_px)
            } else {
                band(y, h, visible)
            };
            line_y = by;
            line_left = left;
            line_avail = avail;
        }
        if wraps
            && !at_line_start
            && line_avail.is_finite()
            && line_used + visible > line_avail + 1e-3
            && line_end > line_from
        {
            // The line ends before this segment; if it would end at a soft
            // hyphen whose hyphen does not fit, it ends before that word part.
            let (to, resume) = match overfull_hyphen.take() {
                Some((seg, end_before, _)) if end_before > line_from => (end_before, seg),
                _ => (line_end, i),
            };
            close(&mut lines, &mut y, line_from, to, false, line_y, line_left, line_avail);
            line_from = seg_start(resume);
            line_end = line_from;
            line_used = 0.0;
            i = resume;
            continue;
        }
        let last_char = last_before_edges(&cells, start, visible_end);
        let ends_in_hyphen = !hard && last_char.is_some_and(|k| cells[k].ch == SOFT_HYPHEN);
        overfull_hyphen = if ends_in_hyphen && wraps && !at_line_start && line_avail.is_finite() {
            let run = &runs[cells[last_char.expect("a soft hyphen")]
                .run
                .min(runs.len() - 1)];
            let hyphen = measure(run.source, "-", run.font_size_px);
            (line_used + visible + hyphen > line_avail + 1e-3).then_some((i, line_end, line_used))
        } else {
            None
        };
        line_used += visible + hang;
        line_end = if hard { end - 1 } else { end };
        if hard {
            close(&mut lines, &mut y, line_from, line_end, true, line_y, line_left, line_avail);
            line_from = end;
            line_end = end;
            line_used = 0.0;
            overfull_hyphen = None;
        }
        i += 1;
    }
    if line_end > line_from {
        close(&mut lines, &mut y, line_from, line_end, true, line_y, line_left, line_avail);
    }

    // Build the lines.
    let mut out: Vec<FlowLine> = Vec::with_capacity(lines.len());
    let last_index = lines.len().saturating_sub(1);
    for (index, line) in lines.iter().enumerate() {
        let (from, to) = trimmed(line.from, line.to);
        let mut pieces = pieces_of(&cells, from, to, &runs);
        if last_before_edges(&cells, from, to).is_some_and(|k| cells[k].ch == SOFT_HYPHEN) {
            if let Some(last) = pieces
                .iter_mut()
                .rev()
                .find(|p| runs[p.item].fixed.is_none())
            {
                last.text.push('-');
            }
        }
        if rtl {
            pieces = split_by_direction(pieces);
        }
        for piece in &mut pieces {
            piece.width = match runs[piece.item.min(runs.len() - 1)].fixed {
                Some(w) => w,
                None => measure(piece.source, &piece.text, piece.font_size_px),
            };
        }
        let natural: f32 = pieces.iter().map(|p| p.width).sum();
        let room = line.avail;
        let finite = room.is_finite();
        let extra = if finite {
            (room - natural).max(0.0)
        } else {
            0.0
        };
        let justify = matches!(align, TextAlign::Justify)
            && wraps
            && !line.hard
            && index != last_index
            && extra > 0.0;
        let (shift, per_space) = if justify {
            let spaces: usize = pieces
                .iter()
                .map(|p| p.text.chars().filter(|&c| c == ' ').count())
                .sum();
            if spaces == 0 {
                (0.0, 0.0)
            } else {
                (0.0, extra / spaces as f32)
            }
        } else {
            let start_is_right = rtl;
            let shift = match align {
                TextAlign::Left => 0.0,
                TextAlign::Right => extra,
                TextAlign::Center => extra / 2.0,
                TextAlign::Start | TextAlign::Justify => {
                    if start_is_right {
                        extra
                    } else {
                        0.0
                    }
                },
                TextAlign::End => {
                    if start_is_right {
                        0.0
                    } else {
                        extra
                    }
                },
            };
            (shift, 0.0)
        };
        if per_space > 0.0 {
            pieces = split_at_spaces(pieces, per_space, measure);
        }
        if rtl {
            visual_order_right_to_left(&mut pieces);
        }
        let mut x = line.left + shift;
        for piece in &mut pieces {
            piece.x = x;
            x += piece.width;
        }
        let width = if per_space > 0.0 { room } else { natural };
        out.push(FlowLine {
            y: line.y,
            height: line.height,
            baseline: line.baseline,
            width,
            pieces,
        });
    }
    out
}

/// The most pieces a line is split into by direction: past it the rest of the
/// text stays one piece, which is painted in the paragraph's direction.
const MAX_DIRECTION_PIECES: usize = 4096;

/// Split each piece where its strong direction changes, so that a phrase in
/// one direction inside text in the other is a piece of its own that can be
/// ordered, and painted, in its own direction (UAX #9). Neutral characters stay
/// with the run before them. The text is walked once and each part takes its
/// own slice, so the cost follows the length of the text, not the number of
/// changes.
fn split_by_direction(pieces: Vec<FlowPiece>) -> Vec<FlowPiece> {
    use unicode_bidi::{bidi_class, BidiClass};
    let mut out: Vec<FlowPiece> = Vec::with_capacity(pieces.len());
    for piece in pieces {
        let mut starts: Vec<usize> = Vec::new();
        let mut dir: Option<bool> = None;
        for (at, c) in piece.text.char_indices() {
            let strong = match bidi_class(c) {
                BidiClass::L | BidiClass::EN | BidiClass::AN => Some(true),
                BidiClass::R | BidiClass::AL => Some(false),
                _ => None,
            };
            if let (Some(now), Some(before)) = (strong, dir) {
                if now != before {
                    if out.len() + starts.len() + 1 >= MAX_DIRECTION_PIECES {
                        super::taffy_style::warn_once(
                            "a line of text changes direction more often than is laid out: the \
                             rest of it is set in the paragraph's direction"
                                .into(),
                        );
                        break;
                    }
                    starts.push(at);
                }
            }
            if strong.is_some() {
                dir = strong;
            }
        }
        if starts.is_empty() {
            out.push(piece);
            continue;
        }
        let mut from = 0usize;
        for &at in starts.iter().chain(std::iter::once(&piece.text.len())) {
            if at > from {
                out.push(FlowPiece {
                    source: piece.source,
                    text: piece.text[from..at].to_string(),
                    x: piece.x,
                    width: piece.width,
                    font_size_px: piece.font_size_px,
                    item: piece.item,
                });
            }
            from = at;
        }
    }
    out
}

/// Whether a piece of text reads left to right inside a right-to-left line: its
/// first strong character is a left-to-right letter, or a digit (UAX #9,
/// W2 and W7: numbers keep their order). A piece with no strong character
/// takes the paragraph's direction.
fn reads_left_to_right(text: &str) -> bool {
    use unicode_bidi::{bidi_class, BidiClass};
    for c in text.chars() {
        match bidi_class(c) {
            BidiClass::L | BidiClass::EN | BidiClass::AN => return true,
            BidiClass::R | BidiClass::AL => return false,
            _ => {},
        }
    }
    false
}

/// Put the pieces of a right-to-left line in visual order (UAX #9, L2): the
/// line runs from right to left, but each run of left-to-right pieces keeps
/// its own order, so an English phrase in a Hebrew line is not read backwards.
fn visual_order_right_to_left(pieces: &mut [FlowPiece]) {
    let levels: Vec<bool> = pieces
        .iter()
        .map(|p| reads_left_to_right(&p.text))
        .collect();
    pieces.reverse();
    let mut levels = levels;
    levels.reverse();
    let mut i = 0;
    while i < pieces.len() {
        if levels[i] {
            let mut j = i;
            while j < pieces.len() && levels[j] {
                j += 1;
            }
            pieces[i..j].reverse();
            i = j;
        } else {
            i += 1;
        }
    }
}

/// The widest line of `lines`, px.
pub fn widest(lines: &[FlowLine]) -> f32 {
    lines.iter().map(|l| l.width).fold(0.0f32, f32::max)
}

/// The height of `lines` stacked, px.
pub fn total_height(lines: &[FlowLine]) -> f32 {
    lines.last().map_or(0.0, |l| l.y + l.height)
}

/// The index of the last cell of `from..to` that is not the edge of an inline
/// box.
fn last_before_edges(cells: &[Cell], from: usize, to: usize) -> Option<usize> {
    (from..to).rev().find(|&k| cells[k].ch != EDGE)
}

/// The characters of the flow with white space processed (CSS Text 3 §4.1).
/// A box of a fixed width is one cell: [`OBJECT`] for an atomic inline,
/// [`EDGE`] for the edge of an inline box, which white space collapses across.
fn collect_cells(items: &[FlowItem], ws: WhiteSpace) -> Vec<Cell> {
    let mut cells: Vec<Cell> = Vec::new();
    let mut previous_space = true;
    for (item_index, item) in items.iter().enumerate() {
        match item {
            FlowItem::Atomic { .. } => {
                cells.push(Cell {
                    ch: OBJECT,
                    run: item_index,
                    hard: false,
                });
                previous_space = false;
            },
            FlowItem::Edge { start, .. } => {
                let edge = Cell {
                    ch: EDGE,
                    run: item_index,
                    hard: false,
                };
                // A collapsible space just before an end edge is kept after
                // it, so that at the end of a line it hangs and is trimmed
                // like any other (CSS Text 3 §4.1.3).
                let collapsing = !matches!(ws, WhiteSpace::Pre | WhiteSpace::PreWrap);
                if !start && collapsing && cells.last().is_some_and(|c| c.ch == ' ' && !c.hard) {
                    let space = cells.pop().expect("a space");
                    cells.push(edge);
                    cells.push(space);
                } else {
                    cells.push(edge);
                }
            },
            FlowItem::Break { .. } => {
                // Spaces before a forced break are dropped when white space
                // collapses.
                if !matches!(ws, WhiteSpace::Pre | WhiteSpace::PreWrap) {
                    while cells.last().is_some_and(|c| c.ch == ' ' && !c.hard) {
                        cells.pop();
                    }
                }
                cells.push(Cell {
                    ch: '\n',
                    run: item_index,
                    hard: true,
                });
                previous_space = true;
            },
            FlowItem::Run(run) => {
                let index = item_index;
                for ch in run.text.chars() {
                    match ws {
                        WhiteSpace::Pre | WhiteSpace::PreWrap => {
                            if ch == '\n' {
                                cells.push(Cell {
                                    ch,
                                    run: index,
                                    hard: true,
                                });
                            } else if ch == '\t' {
                                for _ in 0..TAB_SPACES {
                                    cells.push(Cell {
                                        ch: ' ',
                                        run: index,
                                        hard: false,
                                    });
                                }
                            } else if ch != '\r' {
                                cells.push(Cell {
                                    ch,
                                    run: index,
                                    hard: false,
                                });
                            }
                        },
                        WhiteSpace::PreLine if ch == '\n' => {
                            while cells.last().is_some_and(|c| c.ch == ' ' && !c.hard) {
                                cells.pop();
                            }
                            cells.push(Cell {
                                ch,
                                run: index,
                                hard: true,
                            });
                            previous_space = true;
                        },
                        _ => {
                            if matches!(ch, ' ' | '\t' | '\n' | '\r' | '\u{c}') {
                                if !previous_space {
                                    // A space just after a start edge goes
                                    // before it, so that at the start of a
                                    // line it is trimmed.
                                    let mut at = cells.len();
                                    while at > 0
                                        && cells[at - 1].ch == EDGE
                                        && matches!(
                                            items.get(cells[at - 1].run),
                                            Some(FlowItem::Edge { start: true, .. })
                                        )
                                    {
                                        at -= 1;
                                    }
                                    cells.insert(
                                        at,
                                        Cell {
                                            ch: ' ',
                                            run: index,
                                            hard: false,
                                        },
                                    );
                                }
                                previous_space = true;
                            } else {
                                cells.push(Cell {
                                    ch,
                                    run: index,
                                    hard: false,
                                });
                                previous_space = false;
                            }
                        },
                    }
                }
            },
        }
    }
    cells
}

/// The end (exclusive) of every segment: after each break opportunity, and
/// after each forced break. Without wrapping, only forced breaks end one.
///
/// The edges of inline boxes are left out of the text UAX #14 reads, so that
/// they neither make nor take away a break opportunity; a break next to one
/// goes before a start edge and after an end edge, keeping each with the
/// content of its box.
fn segment_ends(cells: &[Cell], items: &[FlowItem], wraps: bool) -> Vec<usize> {
    let mut ends: Vec<usize> = Vec::new();
    let is_start_edge = |c: &Cell| {
        c.ch == EDGE && matches!(items.get(c.run), Some(FlowItem::Edge { start: true, .. }))
    };
    if wraps {
        let mut text = String::with_capacity(cells.len());
        // Cell index of each character of `text`, by byte offset.
        let mut offsets: Vec<(usize, usize)> = Vec::with_capacity(cells.len() + 1);
        for (i, c) in cells.iter().enumerate() {
            if c.ch == EDGE {
                continue;
            }
            offsets.push((text.len(), i));
            text.push(if c.hard { '\u{2028}' } else { c.ch });
        }
        offsets.push((text.len(), cells.len()));
        for (byte, _) in linebreaks(&text) {
            if byte == 0 {
                continue;
            }
            if let Ok(at) = offsets.binary_search_by_key(&byte, |&(b, _)| b) {
                let mut cell = offsets[at].1;
                while cell > 0 && is_start_edge(&cells[cell - 1]) {
                    cell -= 1;
                }
                if cell > 0 && cell <= cells.len() && ends.last() != Some(&cell) {
                    ends.push(cell);
                }
            }
        }
    }
    // A forced break always ends a segment, whatever the break rules said.
    let mut with_hard: Vec<usize> = Vec::with_capacity(ends.len() + 1);
    let mut next_end = ends.iter().copied().peekable();
    for (i, c) in cells.iter().enumerate() {
        while let Some(&e) = next_end.peek() {
            if e <= i {
                next_end.next();
            } else {
                break;
            }
        }
        if c.hard {
            with_hard.push(i + 1);
        } else if next_end.peek() == Some(&(i + 1)) {
            with_hard.push(i + 1);
            next_end.next();
        }
    }
    if with_hard.last() != Some(&cells.len()) {
        with_hard.push(cells.len());
    }
    with_hard.dedup();
    with_hard
}

/// Advance width of cells `from..to`, measured run by run; a box of a fixed
/// width counts its width.
fn span_width(
    cells: &[Cell],
    from: usize,
    to: usize,
    runs: &[Metric],
    measure: &Measure<'_>,
) -> f32 {
    let mut width = 0.0f32;
    let mut i = from;
    while i < to {
        let run = cells[i].run.min(runs.len() - 1);
        if let Some(fixed) = runs[run].fixed {
            width += fixed;
            i += 1;
            continue;
        }
        let mut j = i;
        let mut text = String::new();
        while j < to && cells[j].run.min(runs.len() - 1) == run {
            if !cells[j].hard && cells[j].ch != SOFT_HYPHEN {
                text.push(cells[j].ch);
            }
            j += 1;
        }
        if !text.is_empty() {
            width += measure(runs[run].source, &text, runs[run].font_size_px);
        }
        i = j;
    }
    width
}

/// The pieces of cells `from..to`: maximal stretches of one run, and a piece
/// with no text for each box of a fixed width.
fn pieces_of(cells: &[Cell], from: usize, to: usize, runs: &[Metric]) -> Vec<FlowPiece> {
    let mut pieces: Vec<FlowPiece> = Vec::new();
    let mut i = from;
    while i < to {
        let run = cells[i].run.min(runs.len() - 1);
        if runs[run].fixed.is_some() {
            pieces.push(FlowPiece {
                source: runs[run].source,
                text: String::new(),
                x: 0.0,
                width: 0.0,
                font_size_px: runs[run].font_size_px,
                item: run,
            });
            i += 1;
            continue;
        }
        let mut text = String::new();
        let mut j = i;
        while j < to && cells[j].run.min(runs.len() - 1) == run {
            if !cells[j].hard && cells[j].ch != SOFT_HYPHEN {
                text.push(cells[j].ch);
            }
            j += 1;
        }
        if !text.is_empty() {
            pieces.push(FlowPiece {
                source: runs[run].source,
                text,
                x: 0.0,
                width: 0.0,
                font_size_px: runs[run].font_size_px,
                item: run,
            });
        }
        i = j;
    }
    pieces
}

/// Cut each piece after every space so the spaces can be widened: a
/// justified line is painted word by word. A piece with no text (a box of a
/// fixed width) is kept as it is.
fn split_at_spaces(
    pieces: Vec<FlowPiece>,
    per_space: f32,
    measure: &Measure<'_>,
) -> Vec<FlowPiece> {
    let mut out: Vec<FlowPiece> = Vec::new();
    for piece in pieces {
        if piece.text.is_empty() {
            out.push(piece);
            continue;
        }
        let mut word = String::new();
        let flush = |word: &mut String, space: bool, out: &mut Vec<FlowPiece>| {
            if word.is_empty() {
                return;
            }
            let text = std::mem::take(word);
            let mut width = measure(piece.source, &text, piece.font_size_px);
            if space {
                width += per_space;
            }
            out.push(FlowPiece {
                source: piece.source,
                text,
                x: 0.0,
                width,
                font_size_px: piece.font_size_px,
                item: piece.item,
            });
        };
        for ch in piece.text.chars() {
            word.push(ch);
            if ch == ' ' {
                flush(&mut word, true, &mut out);
            }
        }
        flush(&mut word, false, &mut out);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every character is 10 px wide, a space 4 px: unlike the old
    /// fixed-width formatter, widths differ by character.
    fn measure(_: BoxId, text: &str, _: f32) -> f32 {
        text.chars()
            .map(|c| if c == ' ' { 4.0 } else { 10.0 })
            .sum()
    }

    fn run(text: &str) -> FlowItem {
        FlowItem::Run(FlowRun::new(7, text, 10.0, 12.0))
    }

    fn texts(lines: &[FlowLine]) -> Vec<String> {
        lines
            .iter()
            .map(|l| l.pieces.iter().map(|p| p.text.as_str()).collect::<String>())
            .collect()
    }

    #[test]
    fn a_paragraph_wraps_at_the_width_with_the_widths_it_is_given() {
        // "aaa bbb ccc": words of 30 px and spaces of 4 px. Two fit in 70 px.
        let lines = flow_text(
            &[run("aaa bbb ccc")],
            70.0,
            TextAlign::Left,
            WhiteSpace::Normal,
            false,
            &measure,
        );
        assert_eq!(texts(&lines), vec!["aaa bbb", "ccc"]);
        assert_eq!(lines[1].y, 12.0);
    }

    #[test]
    fn trailing_spaces_neither_count_nor_show() {
        let lines = flow_text(
            &[run("aaa   bbb ")],
            1000.0,
            TextAlign::Right,
            WhiteSpace::Normal,
            false,
            &measure,
        );
        assert_eq!(texts(&lines), vec!["aaa bbb"]);
        // Right aligned: the line ends at the content box's right edge, not
        // a space beyond it.
        let piece = &lines[0].pieces[0];
        assert!((piece.x + piece.width - 1000.0).abs() < 1e-3, "{piece:?}");
    }

    #[test]
    fn the_last_line_and_a_line_ended_by_a_break_are_not_justified() {
        let items = [
            run("aa bb cc dd"),
            FlowItem::line_break(7, 10.0, 12.0),
            run("ee ff"),
        ];
        let lines =
            flow_text(&items, 50.0, TextAlign::Justify, WhiteSpace::Normal, false, &measure);
        let last = lines.last().unwrap();
        assert_eq!(texts(std::slice::from_ref(last)), vec!["ee ff"]);
        assert!(last.width < 50.0, "the last line keeps its natural width");
        // The first line wrapped (not ended by a break), so it fills the width.
        assert_eq!(lines[0].width, 50.0);
        let line_ending_in_break = lines
            .iter()
            .find(|l| l.pieces.iter().any(|p| p.text.starts_with("cc")))
            .unwrap();
        assert!(line_ending_in_break.width < 50.0);
    }

    #[test]
    fn white_space_pre_keeps_spaces_and_newlines_and_does_not_wrap() {
        let lines =
            flow_text(&[run("a  b\n  c")], 10.0, TextAlign::Left, WhiteSpace::Pre, false, &measure);
        assert_eq!(texts(&lines), vec!["a  b", "  c"]);
    }

    #[test]
    fn nowrap_collapses_but_stays_on_one_line() {
        let lines = flow_text(
            &[run("one   two three")],
            5.0,
            TextAlign::Left,
            WhiteSpace::Nowrap,
            false,
            &measure,
        );
        assert_eq!(texts(&lines), vec!["one two three"]);
    }

    #[test]
    fn min_content_puts_each_word_on_its_own_line() {
        let lines = flow_text(
            &[run("aaa bbbbb cc")],
            0.0,
            TextAlign::Left,
            WhiteSpace::Normal,
            false,
            &measure,
        );
        assert_eq!(texts(&lines), vec!["aaa", "bbbbb", "cc"]);
        assert_eq!(widest(&lines), 50.0);
    }

    #[test]
    fn centre_and_start_in_a_right_to_left_paragraph() {
        let centred =
            flow_text(&[run("ab")], 100.0, TextAlign::Center, WhiteSpace::Normal, false, &measure);
        assert!((centred[0].pieces[0].x - 40.0).abs() < 1e-3);
        let start_rtl =
            flow_text(&[run("ab")], 100.0, TextAlign::Start, WhiteSpace::Normal, true, &measure);
        assert!((start_rtl[0].pieces[0].x - 80.0).abs() < 1e-3);
    }

    #[test]
    fn a_break_makes_an_empty_line_and_a_space_before_it_is_dropped() {
        let items = [
            run("a "),
            FlowItem::line_break(7, 10.0, 12.0),
            FlowItem::line_break(7, 10.0, 12.0),
            run("b"),
        ];
        let lines = flow_text(&items, 100.0, TextAlign::Left, WhiteSpace::Normal, false, &measure);
        assert_eq!(texts(&lines), vec!["a", "", "b"]);
    }

    #[test]
    fn pieces_of_two_runs_keep_their_sources() {
        let items = [
            run("hello "),
            FlowItem::Run(FlowRun::new(9, "world", 20.0, 24.0)),
        ];
        let lines = flow_text(&items, 1000.0, TextAlign::Left, WhiteSpace::Normal, false, &measure);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].pieces.len(), 2);
        assert_eq!(lines[0].pieces[1].source, 9);
        assert_eq!(lines[0].height, 24.0);
    }

    fn piece_of(text: String) -> FlowPiece {
        FlowPiece {
            source: 7,
            text,
            x: 0.0,
            width: 0.0,
            font_size_px: 10.0,
            item: 0,
        }
    }

    #[test]
    fn a_phrase_in_the_other_direction_is_a_piece_of_its_own() {
        let parts = split_by_direction(vec![piece_of("\u{5d0}\u{5d1} red green \u{5d2}".into())]);
        let texts: Vec<&str> = parts.iter().map(|p| p.text.as_str()).collect();
        assert_eq!(texts, vec!["\u{5d0}\u{5d1} ", "red green ", "\u{5d2}"]);
        // A line of one direction is not split.
        assert_eq!(split_by_direction(vec![piece_of("red green".into())]).len(), 1);
    }

    #[test]
    fn a_line_alternating_direction_at_every_character_is_split_in_linear_time() {
        let alternating = |n: usize| -> String {
            (0..n)
                .map(|i| if i % 2 == 0 { '\u{5d0}' } else { 'a' })
                .collect()
        };
        let time = |n: usize| {
            let started = std::time::Instant::now();
            let parts = split_by_direction(vec![piece_of(alternating(n))]);
            assert!(parts.len() <= MAX_DIRECTION_PIECES);
            // Nothing is lost.
            assert_eq!(parts.iter().map(|p| p.text.chars().count()).sum::<usize>(), n);
            started.elapsed()
        };
        let small = time(25_000).min(time(25_000));
        let large = time(100_000);
        assert!(large.as_secs_f64() < small.as_secs_f64() * 9.0 + 0.5, "{small:?} {large:?}");
    }

    #[test]
    fn a_line_with_only_a_break_is_one_line_tall() {
        let lines = flow_text(
            &[FlowItem::line_break(7, 10.0, 12.0)],
            100.0,
            TextAlign::Left,
            WhiteSpace::Normal,
            false,
            &measure,
        );
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].height, 12.0);
    }

    #[test]
    fn only_spaces_tabs_and_segment_breaks_collapse() {
        // U+3000 and U+202F are characters: they are kept, not folded into one
        // breakable space.
        let lines = flow_text(
            &[run("a\u{3000}\u{3000}b\u{202f}c  d")],
            1000.0,
            TextAlign::Left,
            WhiteSpace::Normal,
            false,
            &measure,
        );
        assert_eq!(texts(&lines), vec!["a\u{3000}\u{3000}b\u{202f}c d"]);
    }

    #[test]
    fn a_soft_hyphen_has_no_width_and_shows_only_where_the_line_breaks() {
        // "ab\u{ad}cd" at 40 px: the word is 40 px, so it fits whole with no
        // hyphen painted; at 25 px it breaks at the soft hyphen and ends with one.
        let whole = flow_text(
            &[run("ab\u{ad}cd")],
            40.0,
            TextAlign::Left,
            WhiteSpace::Normal,
            false,
            &measure,
        );
        assert_eq!(texts(&whole), vec!["abcd"]);
        assert_eq!(widest(&whole), 40.0);
        let broken = flow_text(
            &[run("ab\u{ad}cd")],
            25.0,
            TextAlign::Left,
            WhiteSpace::Normal,
            false,
            &measure,
        );
        assert_eq!(texts(&broken), vec!["ab-", "cd"]);
    }

    #[test]
    fn an_english_phrase_in_a_justified_right_to_left_line_keeps_its_order() {
        // Hebrew words, an English phrase, a Hebrew word; wide enough to justify
        // across two lines.
        let text = "\u{5d0}\u{5d1} red green blue \u{5d2}\u{5d3} \u{5d4}\u{5d5} \u{5d6}\u{5d7}";
        let lines =
            flow_text(&[run(text)], 90.0, TextAlign::Justify, WhiteSpace::Normal, true, &measure);
        for line in &lines {
            let shown: String = line.pieces.iter().map(|p| p.text.as_str()).collect();
            if let Some(at) = shown.find("red") {
                let phrase = &shown[at..];
                let order = ["red", "green", "blue"];
                let found: Vec<usize> = order.iter().filter_map(|w| phrase.find(w)).collect();
                assert!(found.windows(2).all(|w| w[0] < w[1]), "{shown:?}");
            }
        }
    }

    #[test]
    fn a_long_text_flows_in_linear_time() {
        let words = vec!["word"; 50_000].join(" ");
        let started = std::time::Instant::now();
        let lines = flow_text(
            &[run(&words)],
            300.0,
            TextAlign::Justify,
            WhiteSpace::Normal,
            false,
            &measure,
        );
        assert!(lines.len() > 1000);
        assert!(started.elapsed().as_secs() < 10);
    }

    #[test]
    fn test_a_soft_hyphen_whose_hyphen_does_not_fit_breaks_the_line_before_the_word() {
        // "xx aaaa" is 64 px; at 70 px "xx aaaa-" (74 px) does not fit, so the
        // line breaks after "xx" and the word breaks at its soft hyphen on the
        // next line.
        let lines = flow_text(
            &[run("xx aaaa\u{ad}bbbbbbb")],
            70.0,
            TextAlign::Left,
            WhiteSpace::Normal,
            false,
            &measure,
        );
        assert_eq!(texts(&lines), vec!["xx", "aaaa-", "bbbbbbb"]);
        assert!(lines.iter().all(|l| l.width <= 70.0 + 1e-3), "{lines:?}");
    }

    #[test]
    fn test_a_soft_hyphen_whose_hyphen_fits_breaks_there() {
        let lines = flow_text(
            &[run("xx aaaa\u{ad}bbbbbbb")],
            90.0,
            TextAlign::Left,
            WhiteSpace::Normal,
            false,
            &measure,
        );
        assert_eq!(texts(&lines), vec!["xx aaaa-", "bbbbbbb"]);
    }

    #[test]
    fn test_an_atomic_inline_takes_its_width_and_sits_on_the_baseline() {
        let items = [
            run("ab "),
            FlowItem::atomic(3, 30.0, 40.0, 40.0),
            run(" cd"),
        ];
        let lines = flow_text(&items, 1000.0, TextAlign::Left, WhiteSpace::Normal, false, &measure);
        assert_eq!(lines.len(), 1);
        let line = &lines[0];
        let boxed = line
            .pieces
            .iter()
            .find(|p| p.source == 3)
            .expect("the box is a piece");
        assert_eq!(boxed.x, 24.0);
        assert_eq!(boxed.width, 30.0);
        let after = line.pieces.iter().find(|p| p.text.contains("cd")).unwrap();
        assert_eq!(after.x, 54.0);
        // Text: ascent 9, descent 3; the box: ascent 40, descent 0.
        assert_eq!(line.baseline, 40.0);
        assert_eq!(line.height, 43.0);
    }

    #[test]
    fn test_a_line_may_break_before_and_after_an_atomic_inline() {
        let items = [
            run("aaa"),
            FlowItem::atomic(3, 30.0, 10.0, 10.0),
            run("bbb"),
        ];
        let lines = flow_text(&items, 40.0, TextAlign::Left, WhiteSpace::Normal, false, &measure);
        assert_eq!(lines.len(), 3, "{lines:?}");
    }

    #[test]
    fn test_the_edges_of_an_inline_box_take_room_but_are_no_break() {
        let items = [
            run("aa "),
            FlowItem::edge(4, 6.0, true),
            FlowItem::Run(FlowRun::new(5, "bb", 10.0, 12.0)),
            FlowItem::edge(4, 6.0, false),
            run(" cc"),
        ];
        let lines = flow_text(&items, 1000.0, TextAlign::Left, WhiteSpace::Normal, false, &measure);
        let bb = lines[0].pieces.iter().find(|p| p.text == "bb").unwrap();
        assert_eq!(bb.x, 24.0 + 6.0);
        let cc = lines[0]
            .pieces
            .iter()
            .find(|p| p.text.contains("cc"))
            .unwrap();
        assert_eq!(cc.x, 24.0 + 6.0 + 20.0 + 6.0);
        // At 30 px the line breaks after "aa ", and the start edge goes with "bb".
        let narrow = flow_text(&items, 30.0, TextAlign::Left, WhiteSpace::Normal, false, &measure);
        let first: Vec<usize> = narrow[0].pieces.iter().map(|p| p.item).collect();
        assert_eq!(first, vec![0], "{narrow:?}");
        assert_eq!(narrow[1].pieces[0].item, 1, "{narrow:?}");
    }

    #[test]
    fn test_lines_beside_a_float_are_shortened_and_return_to_full_width_below_it() {
        let float = [Exclusion {
            top: 0.0,
            bottom: 24.0,
            left: 50.0,
            right: 0.0,
        }];
        let lines = flow_text_with(
            &[run("aaa bbb ccc ddd eee fff")],
            100.0,
            TextAlign::Left,
            WhiteSpace::Normal,
            false,
            &measure,
            FlowOptions {
                strut: None,
                exclusions: &float,
            },
        );
        assert_eq!(lines[0].pieces[0].x, 50.0, "beside the float: {lines:?}");
        assert_eq!(texts(&lines[..2]), vec!["aaa", "bbb"]);
        assert_eq!(lines[2].y, 24.0);
        assert_eq!(lines[2].pieces[0].x, 0.0, "below it: {lines:?}");
        assert_eq!(texts(&lines[2..]), vec!["ccc ddd eee", "fff"]);
    }

    #[test]
    fn test_a_word_too_wide_beside_a_float_moves_down_below_it() {
        let float = [Exclusion {
            top: 0.0,
            bottom: 30.0,
            left: 0.0,
            right: 80.0,
        }];
        let lines = flow_text_with(
            &[run("aaaaa")],
            100.0,
            TextAlign::Left,
            WhiteSpace::Normal,
            false,
            &measure,
            FlowOptions {
                strut: None,
                exclusions: &float,
            },
        );
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].y, 30.0);
    }

    #[test]
    fn test_the_strut_makes_a_line_of_smaller_text_as_tall_as_the_block() {
        let lines = flow_text_with(
            &[run("ab")],
            100.0,
            TextAlign::Left,
            WhiteSpace::Normal,
            false,
            &measure,
            FlowOptions {
                strut: Some((20.0, 24.0)),
                exclusions: &[],
            },
        );
        assert_eq!(lines[0].height, 24.0);
        assert_eq!(lines[0].baseline, 18.0);
    }

    #[test]
    fn test_a_space_at_the_end_of_an_inline_box_hangs_at_the_end_of_a_justified_line() {
        // "aaaa <b>bbbb </b>cccc": the line breaks after "bbbb ", whose space
        // is inside the box; it hangs, so the justified line ends flush at the
        // width and the space before the break is not widened.
        let items = [
            run("aaaa "),
            FlowItem::edge(4, 0.0, true),
            FlowItem::Run(FlowRun::new(5, "bbbb ", 10.0, 12.0)),
            FlowItem::edge(4, 0.0, false),
            run("cccc dddd"),
        ];
        let lines =
            flow_text(&items, 90.0, TextAlign::Justify, WhiteSpace::Normal, false, &measure);
        assert_eq!(texts(&lines[..1]), vec!["aaaa bbbb"], "{lines:?}");
        let last = lines[0]
            .pieces
            .iter()
            .rev()
            .find(|p| !p.text.is_empty())
            .unwrap();
        assert!((last.x + last.width - 90.0).abs() < 1e-3, "{lines:?}");
        // Right aligned, the line ends at the edge, not a space before it.
        let right = flow_text(&items, 90.0, TextAlign::Right, WhiteSpace::Normal, false, &measure);
        let last = right[0]
            .pieces
            .iter()
            .rev()
            .find(|p| !p.text.is_empty())
            .unwrap();
        assert!((last.x + last.width - 90.0).abs() < 1e-3, "{right:?}");
    }

    #[test]
    fn test_a_soft_hyphen_at_the_end_of_an_inline_box_shows_where_the_line_breaks() {
        let items = [
            run("xx "),
            FlowItem::edge(4, 0.0, true),
            FlowItem::Run(FlowRun::new(5, "aaaa\u{ad}", 10.0, 12.0)),
            FlowItem::edge(4, 0.0, false),
            run("bbbbbbb"),
        ];
        let lines = flow_text(&items, 70.0, TextAlign::Left, WhiteSpace::Normal, false, &measure);
        assert_eq!(texts(&lines), vec!["xx", "aaaa-", "bbbbbbb"], "{lines:?}");
    }
}
