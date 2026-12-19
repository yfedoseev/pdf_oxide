//! Rows of runs: the dominant rotation of a page's runs, which runs continue
//! which on a line (a script after its base, the rest of a word), and the
//! snapping of baselines to rows that orders a page's runs. It works on runs
//! of text and calls the converters' gap test, so it lives with the pipeline;
//! the shared helpers it builds on are `crate::foundation::helpers`.

use crate::foundation::helpers::*;

/// Dominant text-matrix rotation of a page's spans, if any.
///
/// Returns the snapped rotation (`90` / `180` / `-90`) shared by at
/// least half of the page's text, or `None` when the page is
/// predominantly upright (or empty). The half-or-more majority mirrors
/// the existing vertical-CJK (tategaki) vote: at most one rotation
/// group can dominate, and a marginal stamp or figure label can never
/// hijack the page frame. Rotations are grouped with the same 0.5°
/// tolerance `order_rotated_blocks` uses, so free-angle (skewed) text
/// never forms a quadrant group.
///
/// A rotation dominates only when it holds at least half of the page's
/// text by **both** measures — spans and non-whitespace characters. Each
/// alone is fooled by a shape real pages have: a drawing frame's vertical
/// margin labels, set one glyph per `Tj` with a matrix each, made 69
/// rotated spans against 38 upright ones on a page whose upright text was
/// half again as long, so a span vote assembled every upright word on its
/// own line; and a single 25-letter rotated spine stamp outweighs
/// three short body fragments by characters, so a character vote would
/// rotate a page that is upright by any reading. Requiring both keeps a
/// landscape table typeset on a portrait page — many rotated words, most
/// of the text — in its rotated frame.
pub(crate) fn dominant_rotation(spans: &[crate::model::TextSpan]) -> Option<f32> {
    // (rotation, spans, characters)
    let mut groups: Vec<(f32, usize, usize)> = Vec::new();
    let (mut total_spans, mut total_chars) = (0usize, 0usize);
    for s in spans {
        let chars = s.text.chars().filter(|c| !c.is_whitespace()).count();
        if chars == 0 {
            continue;
        }
        total_spans += 1;
        total_chars += chars;
        if s.rotation_degrees == 0.0 {
            continue;
        }
        match groups
            .iter_mut()
            .find(|(k, _, _)| (*k - s.rotation_degrees).abs() < 0.5)
        {
            Some(g) => {
                g.1 += 1;
                g.2 += chars;
            },
            None => groups.push((s.rotation_degrees, 1, chars)),
        }
    }
    groups
        .into_iter()
        .max_by_key(|&(_, _, chars)| chars)
        .filter(|&(_, n, chars)| {
            total_spans > 0 && n * 2 >= total_spans && chars * 2 >= total_chars
        })
        .map(|(deg, _, _)| deg)
}

/// The entries of a rail among the runs `indices` of `spans`: short entries
/// set flush at one right edge, each the last run of a line of text. A
/// contents page's page numbers are one, after titles that stop well short
/// of them. `None` when there is none.
///
/// This is a layout heuristic; the specification places each run by its
/// own text matrix (ISO 32000-1 §9.4.4) and says nothing of rows or rails.
/// A column of text has lines of its own, longer than a few ems and falling
/// between its neighbour's; a rail's entries are each a word or a number
/// wide, share one right edge, and stand each on the baseline of a line of
/// text that ends with them, so entry and row are one line of the page.
/// The empty channel before a rail is no gutter between columns. What it
/// cannot tell from a rail is the last column of an unruled two-column
/// table (a description and an amount), and need not: that is read row by
/// row too.
///
/// Its limits: only a rail flush at a right edge is found, so the page
/// numbers of a right-to-left contents page, standing at the left margin,
/// are not; and only the first rail qualifying is returned, though a page
/// can hold two.
pub(crate) fn row_paired_rail(
    spans: &[crate::model::TextSpan],
    indices: &[usize],
) -> Option<std::collections::HashSet<usize>> {
    row_paired_rail_of(&|i| &spans[i], indices)
}

/// Whether a run can be one of a rail's entries ([`row_paired_rail`]):
/// drawn ink, at a place and width that are numbers, of a size, and no
/// longer than a rail's entry.
pub(crate) fn could_be_rail_entry(s: &crate::model::TextSpan) -> bool {
    rail_live(s) && s.bbox.width < RAIL_ENTRY_MAX_EM * s.font_size
}

/// The longest line, in em, of a rail's entry: the bar the block order's
/// narrow column applies, below which a line is no text.
const RAIL_ENTRY_MAX_EM: f32 = 5.0;

/// Whether a run is read at all by the rail search.
fn rail_live(s: &crate::model::TextSpan) -> bool {
    !is_blank(&s.text)
        && s.bbox.x.is_finite()
        && s.bbox.y.is_finite()
        && s.bbox.width.is_finite()
        && s.font_size > 0.0
        && s.bbox.width > 0.0
}

/// [`row_paired_rail`] over runs reached through `span`, for a caller
/// whose runs are wrapped in a type of its own.
pub(crate) fn row_paired_rail_of<'a>(
    span: &dyn Fn(usize) -> &'a crate::model::TextSpan,
    indices: &[usize],
) -> Option<std::collections::HashSet<usize>> {
    /// How far apart, in em, the right edges of one rail's entries lie.
    const FLUSH_EM: f32 = 0.25;
    /// How many entries make a rail and not a stray number.
    const RAIL_MIN_ENTRIES: usize = 3;
    /// The gap, in em, between an entry and the text before it on its
    /// line that is wider than any word space.
    const RAIL_GAP_EM: f32 = 2.0;
    /// The shortest run, in em, that is a line of text before an entry.
    const RAIL_LINE_MIN_EM: f32 = 10.0;
    /// How far, in em, two baselines may differ and be one line.
    const SAME_LINE_EM: f32 = 0.3;
    /// How far, in em, a rail's right edge may stand short of the right
    /// edge of the page's text.
    /// How near the page's right edge of text, in em, a rail must stand: a
    /// contents list's numbers stand at the right margin, so a cluster
    /// further in is some other column's edge. A layout heuristic.
    const RAIL_EDGE_EM: f32 = 1.0;
    let live = rail_live;
    let mut narrow: Vec<usize> = indices
        .iter()
        .copied()
        .filter(|&i| could_be_rail_entry(span(i)))
        .collect();
    if narrow.len() < RAIL_MIN_ENTRIES {
        return None;
    }
    narrow.sort_by(|&a, &b| safe_float_cmp(span(a).bbox.right(), span(b).bbox.right()));
    // A rail stands at the right edge of the text: nothing reaches further
    // right than an em beyond it. The clusters not there are skipped
    // before the page's lines are looked up.
    let page_right = indices
        .iter()
        .map(|&i| span(i))
        .filter(|t| live(t))
        .map(|t| t.bbox.right())
        .fold(f32::NEG_INFINITY, f32::max);
    // The page's runs by baseline, built when a cluster asks for them: an
    // entry's line is the slice of it within a fraction of an em.
    let mut by_baseline: Option<Vec<usize>> = None;
    let mut start = 0;
    while start < narrow.len() {
        let mut end = start + 1;
        while end < narrow.len()
            && span(narrow[end]).bbox.right() - span(narrow[end - 1]).bbox.right()
                <= FLUSH_EM * span(narrow[end]).font_size
        {
            end += 1;
        }
        let cluster = &narrow[start..end];
        start = end;
        if cluster.len() < RAIL_MIN_ENTRIES {
            continue;
        }
        let last = span(cluster[cluster.len() - 1]);
        if last.bbox.right() + RAIL_EDGE_EM * last.font_size < page_right {
            continue;
        }
        let lines = by_baseline.get_or_insert_with(|| {
            let mut all: Vec<usize> = indices.iter().copied().filter(|&i| live(span(i))).collect();
            all.sort_by(|&a, &b| safe_float_cmp(span(a).bbox.y, span(b).bbox.y));
            all
        });
        // Each entry is the last run of its line, and the nearest run
        // before it stands more than a word space away and is itself as
        // long as a line of text: a justified line's last word is one
        // space from the word before it, a leader of dots fills the space
        // entirely, and a table's short label column is no line.
        let standing: Vec<usize> = cluster
            .iter()
            .copied()
            .filter(|&k| {
                let s = span(k);
                let tol = SAME_LINE_EM * s.font_size;
                let from = lines.partition_point(|&o| span(o).bbox.y < s.bbox.y - tol);
                let mut nearest_before: Option<usize> = None;
                for &o in lines[from..]
                    .iter()
                    .take_while(|&&o| span(o).bbox.y <= s.bbox.y + tol)
                {
                    let t = span(o);
                    if o == k {
                        continue;
                    }
                    if t.bbox.left() >= s.bbox.right() {
                        return false;
                    }
                    if t.bbox.right() <= s.bbox.x
                        && nearest_before.is_none_or(|b| t.bbox.right() > span(b).bbox.right())
                    {
                        nearest_before = Some(o);
                    }
                }
                nearest_before.is_some_and(|o| {
                    s.bbox.x - span(o).bbox.right() >= RAIL_GAP_EM * s.font_size
                        && span(o).bbox.width >= RAIL_LINE_MIN_EM * s.font_size
                })
            })
            .collect();
        // The cluster is the rail where its entries that stand on a line of
        // text are three and a third of it: the rest are numbers whose
        // lines are filled to them with a leader, or a stray run (a colon
        // ending a footnote line) that shares the right edge.
        if standing.len() >= RAIL_MIN_ENTRIES && standing.len() * 3 >= cluster.len() {
            return Some(cluster.iter().copied().collect());
        }
    }
    None
}

/// Whether `next` was set as the continuation of `prev`: it begins where
/// `prev`'s advance ends, with no gap beyond kerning, and the two boxes
/// share height on the page.
///
/// ISO 32000-1:2008 §9.4.4 advances the text position along the writing
/// axis by each glyph's displacement, so a run that begins where another's
/// displacement ends was drawn from where that run left the pen. A
/// subscript is such a run moved down by a rise or a `Td` (`n` + `0` of
/// `n₀`), and so is the tail of a word a producer broke in two around a
/// kern (`Perturbed V` + `elocity`). Neither is a line of its own, and no
/// cut or row assignment may separate it from the run it continues.
///
/// The seam is `has_horizontal_gap`'s, the test the text surfaces use for
/// a word space, and a step back of more than kerning's overlap is not a
/// continuation. Blank runs continue nothing: they carry no ink to place.
/// Runs on different writing axes are not comparable.
pub fn continues_run(prev: &crate::model::TextSpan, next: &crate::model::TextSpan) -> bool {
    // Invisible text (`Tr` 3 or 7, ISO 32000-1:2008 §9.3.6) is an OCR
    // layer over a scan: its sizes and positions are the recogniser's
    // estimates of the image, not a typesetter's pen. Runs of one line
    // there sit a point or two apart in size and baseline at random, and
    // one ends where the next column's begins by chance; a newspaper's
    // neighbouring column and a Japanese page's per-glyph runs in four
    // sizes were read as continuations and drawn onto the wrong line.
    let invisible = |s: &crate::model::TextSpan| matches!(s.render_mode, 3 | 7);
    // Horizontal runs only: the test reads the writing axis as page x,
    // which a rotated run's box does not (§9.4.4 advances along the run's
    // own axis). A rotated sidebar `Proc. R. Soc. B 288: 20210355` set
    // one run per word in two sizes was read as scripts of each other.
    if prev.rotation_degrees != 0.0
        || next.rotation_degrees != 0.0
        || invisible(prev)
        || invisible(next)
        || is_blank(&prev.text)
        || is_blank(&next.text)
    {
        return false;
    }
    let (p, n) = (&prev.bbox, &next.bbox);
    if !(p.x.is_finite() && p.width.is_finite() && n.x.is_finite() && n.width.is_finite()) {
        return false;
    }
    let fs = prev.font_size.max(next.font_size).max(1.0);
    let gap = n.x - (p.x + p.width);
    let vertical_overlap = n.y < p.y + p.height.abs() && p.y < n.y + n.height.abs();
    if !(n.x > p.x && vertical_overlap) {
        return false;
    }
    // Within kerning of where `prev`'s advance ends, either way: a
    // writing system set without word spaces leaves no space test to
    // fail, and a table's next cell 29 pt on, `步骤中明确提示输入数据` then
    // `作用`, was read as the rest of the cell before it.
    //
    // No further back either. A script set at a glyph boundary inside a
    // run belongs to the glyph before the boundary, and the run's text goes on after it: the
    // `p` of `ε_p^{KS}` under a run `εKS and KS orbitals`, the `1` of
    // `x₁x₂` under a run `xx`. A run is read whole, so the script read
    // after it was glued to the run's last word (`orbitalsp`, `xx1 2`);
    // it continues no run as a whole.
    gap.abs() <= 0.15 * fs && !crate::pipeline::converters::has_horizontal_gap(prev, next)
}

/// Whether `script` is set as a sub- or superscript of `base`: smaller, by
/// no more than `SCRIPT_MIN_SIZE_RATIO`, its baseline moved off the base's
/// by `SCRIPT_SHIFT_EM`, and beginning
/// where one of the base's glyphs begins or ends (`continues_run`).
///
/// The baseline is the box's, rise included: a script raised by `Ts`
/// (ISO 32000-1:2008 §9.3.7) is moved off its line as much as one moved
/// by `Td`.
pub fn is_script_of(script: &crate::model::TextSpan, base: &crate::model::TextSpan) -> bool {
    let shift = (script.bbox.y - base.bbox.y).abs();
    let em = base.font_size;
    script.font_size < base.font_size
        && script.font_size >= SCRIPT_MIN_SIZE_RATIO * base.font_size
        && shift >= SCRIPT_SHIFT_EM.0 * em
        && shift <= SCRIPT_SHIFT_EM.1 * em
        && continues_run(base, script)
}

/// Whether `script` is set as a sub- or superscript of one of the parts a
/// reading pass joined into `run` ([`crate::model::TextSpan::drawn_parts`]):
/// `is_script_of` against that part where it was drawn.
///
/// A superscript moved onto its base's line is merged into the base, and
/// the subscript stacked under it then begins inside the merged run, where
/// the run's own test does not reach it ("no further back",
/// `continues_run`): `F r` with `s` over `q`, merged into `F rs`, left `q`
/// on a row of its own, and it was read with the next line's first word.
/// The part it begins at the end of is its base. A run read whole has no
/// parts, so a script inside such a run stays no script of it.
pub fn script_of_a_drawn_part(
    script: &crate::model::TextSpan,
    run: &crate::model::TextSpan,
) -> bool {
    if run.drawn_parts.is_empty() {
        return false;
    }
    // The script where it was drawn: its own first part when it is a merged
    // run itself, else its box with the snap's shift taken back.
    let (script_x, script_y) = match script.drawn_parts.first() {
        Some(p) => (p.rect.x, p.rect.y),
        None => (script.bbox.x, script.bbox.y + script.snap_shift),
    };
    let fs = script.font_size;
    run.drawn_parts.iter().enumerate().any(|(k, p)| {
        // The run ends with the stack: every part after this one is
        // smaller (the stack's other scripts). A part followed by more of
        // the base's text has that text read after the script, which glued
        // the script to the run's last word.
        let ends_the_run = run.drawn_parts[k + 1..]
            .iter()
            .all(|n| n.font_size < p.font_size);
        let em = p.font_size;
        let shift = (script_y - p.rect.y).abs();
        // Cheap tests first: a script's size and shift, beginning where
        // the part ends.
        let candidate = ends_the_run
            && fs < em
            && fs >= SCRIPT_MIN_SIZE_RATIO * em
            && shift >= SCRIPT_SHIFT_EM.0 * em
            && shift <= SCRIPT_SHIFT_EM.1 * em
            && (script_x - (p.rect.x + p.rect.width)).abs() <= 0.15 * em.max(fs).max(1.0);
        candidate && {
            let mut drawn = script.clone();
            drawn.bbox.x = script_x;
            drawn.bbox.y = script_y;
            drawn.drawn_parts = Vec::new();
            let mut part = run.clone();
            part.drawn_parts = Vec::new();
            part.char_widths = Vec::new();
            part.bbox = p.rect;
            part.font_size = p.font_size;
            part.snap_shift = 0.0;
            is_script_of(&drawn, &part)
        }
    })
}

/// Whether `next` continues `prev` in the same type: the same size within
/// a tenth, the same baseline within a fifth of an em, beginning where
/// `prev`'s advance ends (`continues_run`) — the rest of a word or line,
/// `Perturbed V` and `elocity`.
pub fn continues_in_same_type(
    prev: &crate::model::TextSpan,
    next: &crate::model::TextSpan,
) -> bool {
    let fs = prev.font_size.max(next.font_size).max(1.0);
    (prev.font_size - next.font_size).abs() <= 0.1 * fs
        && (prev.bbox.y - next.bbox.y).abs() <= 0.2 * fs
        && continues_run(prev, next)
}

/// Content-stream order, except that a run which continues another run
/// on its line is emitted right after it.
///
/// Stream order is the producer's drawing order, which is a fair guide to
/// which line or column comes next and no guide at all to where a run sits
/// within its line: pdfTeX draws a subscript after the other column's run
/// on the same baseline, so `T` + `16` + `to fail` came out
/// `T to fail … 16`. A run continues another when it starts where that
/// run's advance ends — on the same row (`snap_baselines_to_rows`, which
/// reads a sub- or superscript onto its base's line), with no gap beyond
/// kerning (`has_horizontal_gap`, the seam test the text surfaces use).
/// ISO 32000-1:2008 §9.4.4 advances the text position by each glyph's
/// displacement, so a run that begins where another's displacement ends
/// was set as its continuation, whenever the producer drew it.
pub fn keep_continuations_with_their_run(
    all_spans: &[crate::model::TextSpan],
    stream: Vec<usize>,
) -> Vec<usize> {
    let rows = crate::utils::snap_baselines_to_rows(all_spans, &stream);
    let row_of: std::collections::HashMap<usize, f32> =
        stream.iter().copied().zip(rows.iter().copied()).collect();
    let continues = |prev: usize, next: usize| -> bool {
        let (p, n) = (&all_spans[prev], &all_spans[next]);
        let tol = p.font_size.max(n.font_size).max(1.0) * 0.5;
        (row_of[&prev] - row_of[&next]).abs() <= tol
            && n.bbox.x >= p.bbox.x
            && p.rotation_degrees == n.rotation_degrees
            && !crate::pipeline::converters::has_horizontal_gap(p, n)
            && n.bbox.x - (p.bbox.x + p.bbox.width) >= -p.font_size.max(n.font_size) * 0.15
    };
    // The run each span continues, if any: the nearest one to its left.
    let mut parent: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for &n in &stream {
        let best = stream
            .iter()
            .copied()
            .filter(|&p| p != n && continues(p, n))
            .max_by(|&a, &b| {
                crate::utils::safe_float_cmp(
                    all_spans[a].bbox.x + all_spans[a].bbox.width,
                    all_spans[b].bbox.x + all_spans[b].bbox.width,
                )
            });
        if let Some(p) = best {
            parent.insert(n, p);
        }
    }
    // A chain must end at a span that continues nothing, or the spans
    // in a cycle keep stream order rather than vanish.
    let mut children: std::collections::HashMap<usize, Vec<usize>> =
        std::collections::HashMap::new();
    for &n in &stream {
        if let Some(&p) = parent.get(&n) {
            let mut seen = std::collections::HashSet::from([n]);
            let mut root = p;
            let mut cyclic = false;
            while let Some(&q) = parent.get(&root) {
                if !seen.insert(root) {
                    cyclic = true;
                    break;
                }
                root = q;
            }
            if cyclic || !seen.insert(root) {
                parent.remove(&n);
            } else {
                children.entry(p).or_default().push(n);
            }
        }
    }
    let mut out = Vec::with_capacity(stream.len());
    fn emit(
        i: usize,
        children: &std::collections::HashMap<usize, Vec<usize>>,
        out: &mut Vec<usize>,
    ) {
        out.push(i);
        if let Some(kids) = children.get(&i) {
            for &k in kids {
                emit(k, children, out);
            }
        }
    }
    for &i in &stream {
        if !parent.contains_key(&i) {
            emit(i, &children, &mut out);
        }
    }
    debug_assert_eq!(out.len(), stream.len());
    out
}

/// Give every span the baseline of the row it is printed on, so a row-band
/// comparator sees one row per printed line.
///
/// Quantizing each baseline onto a fixed grid decides row membership by
/// which side of an arbitrary boundary a baseline lands on, and that is
/// wrong wherever a row mixes font sizes. A timetable sets its times at
/// 5 pt and its band names at 8 pt on the same rows; the name's baseline
/// sits 3.3 pt below its own time's and only 2.0 pt above the next one's,
/// so the name bands with the row *below* the one it is printed on.
///
/// Neither edge of the box settles it alone. Producers align mixed sizes
/// sometimes on the baseline and sometimes on the cap top — this very page
/// does both — so two runs are taken to be aligned when *either* their
/// baselines or their tops agree, whichever agrees better. ISO 32000-1:2008
/// §9.4.4 computes the glyph displacement along the writing axis and sets
/// the component for the other axis to 0: a horizontal run does not move
/// vertically as it is painted, so both edges are fixed by the font and
/// either may be the one the producer aligned on.
///
/// The page's dominant text size defines the row grid. Rows are seeded
/// from spans at that size, in descending baseline order; every remaining
/// span then joins the row it aligns with *best*, rather than the first
/// row within tolerance — a name centred between two rows is close to
/// both, and only the better match is the row it is printed on. A span's
/// distance to a row is measured at the row's nearest member, so a skewed
/// scan's line that drifts a few points across the column stays one row.
/// A span that aligns with no row seeds one of its own.
///
/// Rows are formed per writing-axis quadrant, so a rotated run never joins
/// a horizontal row.
pub fn snap_baselines_to_rows(all_spans: &[crate::model::TextSpan], indices: &[usize]) -> Vec<f32> {
    snap_rows(all_spans, indices).0
}

/// Which spans [`snap_rows`] moved onto a base's row as its script, by
/// position in `indices`, beside the rows and their seeds.
pub fn snap_rows_with_scripts(
    all_spans: &[crate::model::TextSpan],
    indices: &[usize],
) -> (Vec<f32>, Vec<usize>, Vec<bool>) {
    let mut moved = Vec::new();
    let (rows, seeds) = snap_rows_impl(all_spans, indices, Some(&mut moved));
    (rows, seeds, moved)
}

/// [`snap_baselines_to_rows`], with each span's row also named by the
/// span that seeded it. Two rows can share a baseline value — a run kept
/// off a line by the space test opens a row of its own at the line's
/// baseline, and rows are formed per writing axis — so the value alone
/// does not say that two spans are on one row; the seed does.
pub fn snap_rows(
    all_spans: &[crate::model::TextSpan],
    indices: &[usize],
) -> (Vec<f32>, Vec<usize>) {
    let key = row_memo::key(all_spans, indices);
    if let Some(hit) = key.and_then(|k| row_memo::lookup(k, indices)) {
        // A kept result is the one these runs give: checked in the tests,
        // without counting the check as a snapping.
        #[cfg(test)]
        assert_eq!(
            hit,
            snap_probe::paused(|| snap_rows_impl(all_spans, indices, None)),
            "a kept row result"
        );
        return hit;
    }
    let rows = snap_rows_impl(all_spans, indices, None);
    if let Some(k) = key {
        row_memo::store(k, indices, &rows);
    }
    rows
}

/// Run `f` with the rows [`snap_rows`] finds for runs of `spans` kept,
/// so a set of runs asked about again inside `f` is not snapped again.
///
/// The rows of a set depend on the runs and on which of them are asked
/// about, nothing else, and a result is kept by exactly those (see
/// `row_memo`): the answer to a repeated question is the one already found,
/// whichever copy of the runs asks it. A reading-order pass asks it many
/// times — the heading search and the region's own sort both snap every
/// run of the page, and each valley tried for a row cut snaps the same
/// region again.
/// Keep the rows [`snap_rows`] finds while the guard lives: a page's passes
/// (its text, its tables, its words, its reading order) each snap the page's
/// runs, from copies of them, and a set of runs asked about again in any of
/// them is not snapped again. Results are kept by the runs and the question
/// (see `row_memo`), so a copy of the page's runs finds them.
pub(crate) struct PageRowScope {
    _scope: row_memo::Open,
}

/// Open a [`PageRowScope`].
pub(crate) fn page_row_scope() -> PageRowScope {
    PageRowScope {
        _scope: row_memo::open(&[]),
    }
}

pub fn with_row_memo<R>(spans: &[crate::model::TextSpan], f: impl FnOnce() -> R) -> R {
    let _scope = row_memo::open(spans);
    f()
}

/// The kept rows of [`with_row_memo`]: one table per open scope, the
/// innermost last. A result is kept by what it was computed from: the runs
/// asked about (each run's box, size, rise, rotation, font and text, all a
/// snapping reads) and the positions asked. A pass that holds its own copy of
/// the page's runs asks about the same runs at another address; keyed by the
/// address, every such question missed and was snapped again.
mod row_memo {
    use std::cell::RefCell;
    use std::hash::Hash;

    /// Results kept per scope; past it the oldest goes first.
    const KEPT_PER_SCOPE: usize = 16;

    type Rows = (Vec<f32>, Vec<usize>);

    struct Scope {
        kept: Vec<((u64, u64), Vec<usize>, Rows)>,
        /// The runs the scope was opened over (address and length), borrowed
        /// unchanged for the scope's life, and each run's digest once worked
        /// out: a question about them reads these, not every field again.
        runs: Option<(usize, usize)>,
        run_digests: Vec<Option<(u64, u64)>>,
    }

    thread_local! {
        static SCOPES: RefCell<Vec<Scope>> = const { RefCell::new(Vec::new()) };
    }

    /// Closes its scope when dropped, unwinding included.
    pub(super) struct Open;

    impl Drop for Open {
        fn drop(&mut self) {
            SCOPES.with(|s| {
                s.borrow_mut().pop();
            });
        }
    }

    pub(super) fn open(spans: &[crate::model::TextSpan]) -> Open {
        let runs = (!spans.is_empty()).then_some((spans.as_ptr() as usize, spans.len()));
        SCOPES.with(|s| {
            s.borrow_mut().push(Scope {
                kept: Vec::new(),
                runs,
                run_digests: Vec::new(),
            })
        });
        Open
    }

    /// Feeds formatted text to a hasher without allocating.
    struct HashWriter<'a, H: std::hash::Hasher>(&'a mut H);

    impl<H: std::hash::Hasher> std::fmt::Write for HashWriter<'_, H> {
        fn write_str(&mut self, s: &str) -> std::fmt::Result {
            self.0.write(s.as_bytes());
            Ok(())
        }
    }

    /// Feed every field of `s` to `h`. The struct is taken apart field by
    /// field with nothing left out, so a field added to `TextSpan` is not
    /// built until it is hashed here: a result is kept only for runs equal in
    /// everything, whatever snapping comes to read of them.
    fn hash_span<H: std::hash::Hasher>(s: &crate::model::TextSpan, h: &mut H) {
        use std::fmt::Write;
        let crate::model::TextSpan {
            text,
            bbox,
            font_name,
            font_size,
            font_weight,
            is_italic,
            is_monospace,
            color,
            mcid,
            mcid_scope,
            sequence,
            bdc_seq,
            split_boundary_before,
            offset_semantic,
            char_spacing,
            word_spacing,
            horizontal_scaling,
            primary_detected,
            artifact_type,
            char_widths,
            char_x_offsets,
            heading_level,
            rotation_degrees,
            bidi_settled,
            wmode,
            render_mode,
            text_rise,
            snap_shift,
            drawn_parts,
            rtl_draw_logical,
            visual_order,
            mirrored,
            page_rotation_applied,
            provenance,
            replacement_text,
            caps,
            clipped,
            font_key,
        } = s;
        for part in drawn_parts {
            for v in [
                part.rect.x,
                part.rect.y,
                part.rect.width,
                part.rect.height,
                part.font_size,
            ] {
                v.to_bits().hash(h);
            }
        }
        text.hash(h);
        font_name.hash(h);
        for v in [
            bbox.x,
            bbox.y,
            bbox.width,
            bbox.height,
            *font_size,
            *char_spacing,
            *word_spacing,
            *horizontal_scaling,
            *rotation_degrees,
            *text_rise,
            *snap_shift,
        ] {
            v.to_bits().hash(h);
        }
        for w in char_widths.iter().chain(char_x_offsets.iter()) {
            w.to_bits().hash(h);
        }
        (char_widths.len(), char_x_offsets.len()).hash(h);
        (
            *is_italic,
            *is_monospace,
            *split_boundary_before,
            *offset_semantic,
            *primary_detected,
            *bidi_settled,
            *rtl_draw_logical,
            *visual_order,
            *mirrored,
            *replacement_text,
            *clipped,
        )
            .hash(h);
        (*mcid, *sequence, *bdc_seq, *heading_level, *wmode, *render_mode).hash(h);
        (*page_rotation_applied, *font_key).hash(h);
        // Hashed as values, not formatted: a weight and the caps by their
        // discriminants, a colour by its channels' bits (at least as fine as
        // their text), the scope and the mapping by their own hashes; only an
        // artifact's type, which carries data and is rarely there, is
        // formatted.
        (*font_weight as u16, *caps as u8).hash(h);
        (color.r.to_bits(), color.g.to_bits(), color.b.to_bits()).hash(h);
        mcid_scope.hash(h);
        provenance.hash(h);
        match artifact_type {
            None => 0u8.hash(h),
            Some(artifact) => {
                1u8.hash(h);
                let _ = write!(HashWriter(h), "{artifact:?}");
            },
        }
    }

    /// A 128-bit digest of the runs at `indices` and the positions asked: two
    /// independently seeded hashes, so two different questions are not taken
    /// for one.
    ///
    /// Each run is digested on its own (both seeded hashes of all its
    /// fields), and the question's digest is taken over the count and those
    /// run digests in order: a run's digest does not depend on where it is
    /// held, so a copy of the runs elsewhere asks under the same key. The
    /// runs of an open scope are digested once for the scope.
    fn digest(spans: &[crate::model::TextSpan], indices: &[usize]) -> (u64, u64) {
        let both = || {
            Both([
                Mix::seeded(0x243f_6a88_85a3_08d3, 0x9fb2_1c65_1e98_df25, 29),
                Mix::seeded(0x1319_8a2e_0370_7344, 0xc2b2_ae3d_27d4_eb4f, 31),
            ])
        };
        let run_digest = |s: &crate::model::TextSpan| {
            crate::work::add(crate::work::Work::MemoRunWalks, 1);
            let mut h = both();
            hash_span(s, &mut h);
            (std::hash::Hasher::finish(&h.0[0]), std::hash::Hasher::finish(&h.0[1]))
        };
        let mut h = both();
        indices.len().hash(&mut h);
        let at = (spans.as_ptr() as usize, spans.len());
        SCOPES.with(|scopes| {
            let mut scopes = scopes.borrow_mut();
            let held = scopes.iter_mut().rev().find(|scope| scope.runs == Some(at));
            match held {
                Some(scope) => {
                    if scope.run_digests.len() != spans.len() {
                        scope.run_digests = vec![None; spans.len()];
                    }
                    for &i in indices {
                        match spans.get(i) {
                            Some(s) => {
                                let d = *scope.run_digests[i].get_or_insert_with(|| run_digest(s));
                                (1u8, d.0, d.1).hash(&mut h);
                            },
                            None => 0u8.hash(&mut h),
                        }
                    }
                },
                None => {
                    for &i in indices {
                        match spans.get(i) {
                            Some(s) => {
                                let d = run_digest(s);
                                (1u8, d.0, d.1).hash(&mut h);
                            },
                            None => 0u8.hash(&mut h),
                        }
                    }
                },
            }
        });
        (std::hash::Hasher::finish(&h.0[0]), std::hash::Hasher::finish(&h.0[1]))
    }

    /// A 64-bit multiply-and-rotate hash of the bytes it is fed, finished
    /// with a full avalanche: a key for the page's own memo, which needs no
    /// keyed hash (the question asked is matched too), at a fraction of the
    /// cost of SipHash over every byte of every run.
    struct Mix {
        state: u64,
        len: u64,
        multiplier: u64,
        rotation: u32,
    }

    impl Mix {
        /// A state of its own seed, multiplier and rotation, so two states
        /// fed the same bytes are independent hashes, not one twice.
        fn seeded(seed: u64, multiplier: u64, rotation: u32) -> Self {
            Self {
                state: seed,
                len: 0,
                multiplier,
                rotation,
            }
        }

        fn take(&mut self, word: u64) {
            self.state = (self.state ^ word)
                .wrapping_mul(self.multiplier)
                .rotate_left(self.rotation);
        }
    }

    impl std::hash::Hasher for Mix {
        fn write(&mut self, bytes: &[u8]) {
            self.len = self.len.wrapping_add(bytes.len() as u64);
            let (words, rest) = bytes.as_chunks::<8>();
            for word in words {
                self.take(u64::from_le_bytes(*word));
            }
            if !rest.is_empty() {
                let mut word = [0u8; 8];
                word[..rest.len()].copy_from_slice(rest);
                // The length of a short tail is part of it.
                self.take(u64::from_le_bytes(word) ^ ((rest.len() as u64) << 59));
            }
        }

        fn finish(&self) -> u64 {
            let mut x = self.state ^ self.len.rotate_left(32);
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
            x ^= x >> 33;
            x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
            x ^ (x >> 33)
        }
    }

    /// Two hash states fed the same bytes: one walk of the fields serves
    /// both of the digest's independently seeded hashes.
    struct Both([Mix; 2]);

    impl std::hash::Hasher for Both {
        fn write(&mut self, bytes: &[u8]) {
            for state in &mut self.0 {
                std::hash::Hasher::write(state, bytes);
            }
        }
        // Only the two states' own values are read (`digest`).
        fn finish(&self) -> u64 {
            self.0[0].finish()
        }
    }

    /// The key of a question asked inside an open scope, `None` outside one
    /// (nothing is kept there).
    pub(super) fn key(spans: &[crate::model::TextSpan], indices: &[usize]) -> Option<(u64, u64)> {
        let open = SCOPES.with(|s| !s.borrow().is_empty());
        (open && !spans.is_empty()).then(|| digest(spans, indices))
    }

    pub(super) fn lookup(key: (u64, u64), indices: &[usize]) -> Option<Rows> {
        SCOPES.with(|s| {
            let scopes = s.borrow();
            scopes.iter().rev().find_map(|scope| {
                scope
                    .kept
                    .iter()
                    .find(|(k, asked, _)| *k == key && asked.as_slice() == indices)
                    .map(|(_, _, rows)| rows.clone())
            })
        })
    }

    pub(super) fn store(key: (u64, u64), indices: &[usize], rows: &Rows) {
        SCOPES.with(|s| {
            // Kept in the innermost scope, for the pass asking, and in the
            // outermost, for the page's other passes.
            let mut scopes = s.borrow_mut();
            let last = scopes.len().saturating_sub(1);
            for at in if last == 0 { vec![0] } else { vec![last, 0] } {
                let Some(scope) = scopes.get_mut(at) else {
                    return;
                };
                if scope.kept.len() >= KEPT_PER_SCOPE {
                    scope.kept.remove(0);
                }
                scope.kept.push((key, indices.to_vec(), rows.clone()));
            }
        });
    }
}

#[cfg(test)]
thread_local! {
    /// Set by a test to gather every row in reach by baseline and top, as
    /// the snapping did before [`rows_nearest`], to compare the rows.
    static FULL_GATHERING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
/// Whether a test has asked for every row in reach; never outside tests.
#[cfg(test)]
fn full_gathering() -> bool {
    FULL_GATHERING.with(std::cell::Cell::get)
}
#[cfg(not(test))]
fn full_gathering() -> bool {
    false
}
#[cfg(test)]
thread_local! {
    /// Set by a test to walk every run near a baseline for the per-run
    /// checks, as the snapping did before their indexes, to compare the rows.
    static LINEAR_BASELINE_WALKS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
/// Whether a test has asked for the linear baseline walks; never outside tests.
#[cfg(test)]
fn linear_baseline_walks() -> bool {
    LINEAR_BASELINE_WALKS.with(std::cell::Cell::get)
}
#[cfg(not(test))]
fn linear_baseline_walks() -> bool {
    false
}
#[cfg(test)]
thread_local! {
    /// Set by a test to enter every run's end in the end sets, as the
    /// snapping did before they were keyed by row, to compare the rows.
    static KEEP_EVERY_END: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
/// Whether a test has asked for an end entry per run; never outside tests.
#[cfg(test)]
fn keep_every_end() -> bool {
    KEEP_EVERY_END.with(std::cell::Cell::get)
}
#[cfg(not(test))]
fn keep_every_end() -> bool {
    false
}

/// Adds to `near` the rows of the runs placed by baseline and by top
/// (`sets`, each with the edge of the run being placed) that can be that
/// run's nearest row; `seen[row] == pass` once a row is there.
///
/// The rows in reach (within `reach` of the run's edge, as the full lookup
/// takes them) are read outward from the run's edges, nearest value
/// first, and the entries of one value by row. A row's distance
/// (`row_distance`, `None` for a row the run cannot be placed on) is one of
/// its edges' distances, so a value farther than the best distance found
/// so far holds no nearer row, and at the best distance only an earlier
/// row can tie and win. Every row further out is left out: a row is the
/// run's nearest only by distance, and a row the run may take as a script
/// is reached by its members' ends, which are gathered whole. Runs drawn
/// over one another at one point each open a row (a line drawn over
/// another is not one line); every later run read all of them.
///
/// The search stops early only while the best distance lies well inside
/// the reach. Near its edge, where rounding decides which values the full
/// lookup takes, every value in reach is read, so the rows left out are
/// exactly rows that are not the nearest.
fn rows_nearest(
    sets: [(&std::collections::BTreeSet<PlacedAt>, f32); 2],
    reach: f32,
    row_distance: &dyn Fn(usize) -> Option<f32>,
    near: &mut Vec<usize>,
    seen: &mut [u32],
    pass: u32,
) {
    use std::cmp::Ordering;
    // Where a frontier stands in its set: past every entry it has read,
    // in its own direction. A set is sought once per direction.
    enum Cursor<'a> {
        Up(std::iter::Peekable<std::collections::btree_set::Range<'a, PlacedAt>>),
        Down(std::iter::Peekable<std::iter::Rev<std::collections::btree_set::Range<'a, PlacedAt>>>),
    }
    impl Cursor<'_> {
        fn peek(&mut self) -> Option<f32> {
            match self {
                Cursor::Up(c) => c.peek().map(|p| p.0),
                Cursor::Down(c) => c.peek().map(|p| p.0),
            }
        }
        // The entries at value `v`, by row (the set's order within a value),
        // into `out`; the cursor is left past them.
        fn take_value(&mut self, v: f32, out: &mut Vec<PlacedAt>) {
            out.clear();
            let at_v = |p: &&PlacedAt| p.0.total_cmp(&v) == Ordering::Equal;
            match self {
                Cursor::Up(c) => {
                    while let Some(p) = c.next_if(at_v) {
                        out.push(*p);
                    }
                },
                Cursor::Down(c) => {
                    while let Some(p) = c.next_if(at_v) {
                        out.push(*p);
                    }
                    out.reverse();
                },
            }
        }
    }
    // A frontier: one set, one direction, and the value it reads next.
    struct Frontier<'a> {
        at: f32,
        lo: f32,
        hi: f32,
        cursor: Cursor<'a>,
        next: Option<f32>,
    }
    let in_reach = |v: f32, lo: f32, hi: f32| {
        v.total_cmp(&lo) != Ordering::Less && v.total_cmp(&hi) != Ordering::Greater
    };
    let mut frontiers: Vec<Frontier<'_>> = Vec::with_capacity(4);
    let mut safe = f32::INFINITY;
    for (set, at) in sets {
        let (lo, hi) = (at - reach, at + reach);
        // An empty or undefined range (a NaN bound) holds no row.
        if lo.partial_cmp(&hi).is_none_or(|o| o == Ordering::Greater) {
            continue;
        }
        // Well inside the reach: rounding of the bounds cannot move a
        // value this near out of it.
        let slack = (at.abs() + reach).max(1.0) * 8.0 * f32::EPSILON;
        safe = safe.min(reach - slack);
        crate::work::add(crate::work::Work::RowSeeks, 2);
        let up = Cursor::Up(set.range(PlacedAt(at, 0, 0)..).peekable());
        let down = Cursor::Down(set.range(..PlacedAt(at, 0, 0)).rev().peekable());
        for mut cursor in [up, down] {
            let next = cursor.peek().filter(|&v| in_reach(v, lo, hi));
            frontiers.push(Frontier {
                at,
                lo,
                hi,
                cursor,
                next,
            });
        }
    }
    // The nearest row so far, by distance and then row.
    let mut best: Option<(f32, usize)> = None;
    // The frontier whose next value is nearest its edge.
    let nearest_frontier = |frontiers: &[Frontier<'_>]| {
        (0..frontiers.len())
            .filter(|&k| frontiers[k].next.is_some())
            .min_by(|&a, &b| {
                let da = (frontiers[a].next.unwrap_or(0.0) - frontiers[a].at).abs();
                let db = (frontiers[b].next.unwrap_or(0.0) - frontiers[b].at).abs();
                da.total_cmp(&db)
            })
    };
    // One value's entries, reused from value to value.
    let mut entries: Vec<PlacedAt> = Vec::new();
    while let Some(k) = nearest_frontier(&frontiers) {
        let f = &mut frontiers[k];
        let Some(v) = f.next else { break };
        let delta = (v - f.at).abs();
        let prunable = best.is_some_and(|(d, _)| d <= safe);
        if prunable && best.is_some_and(|(d, _)| delta > d) {
            break;
        }
        f.cursor.take_value(v, &mut entries);
        f.next = f.cursor.peek().filter(|&w| in_reach(w, f.lo, f.hi));
        for p in &entries {
            crate::work::add(crate::work::Work::RowsGathered, 1);
            let r = p.2;
            // With the best as it stands: a row found earlier in this
            // value's entries may already be the nearest.
            // The best row's own entries are read past too: it is in already.
            if best.is_some_and(|(d, row)| d <= safe && delta == d && r >= row) {
                break;
            }
            if seen[r] == pass {
                continue;
            }
            seen[r] = pass;
            near.push(r);
            if let Some(d) = row_distance(r) {
                if best.is_none_or(|(bd, row)| d < bd || (d == bd && r < row)) {
                    best = Some((d, r));
                }
            }
        }
    }
}

/// Work counter for the row-snapping tests: the members of every candidate
/// row a run is measured against.
#[cfg(test)]
pub(crate) mod snap_probe {
    use std::cell::{Cell, RefCell};
    thread_local! {
        static VISITED: Cell<usize> = const { Cell::new(0) };
        static SNAPPED: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
        static PAUSED: Cell<bool> = const { Cell::new(false) };
    }
    /// Run `f` without counting its work.
    pub(super) fn paused<R>(f: impl FnOnce() -> R) -> R {
        let was = PAUSED.with(|p| p.replace(true));
        let out = f();
        PAUSED.with(|p| p.set(was));
        out
    }
    fn counting() -> bool {
        !PAUSED.with(Cell::get)
    }
    pub(super) fn add(n: usize) {
        if counting() {
            VISITED.with(|c| c.set(c.get() + n));
        }
    }
    pub(super) fn take() -> usize {
        VISITED.with(|c| c.replace(0))
    }
    thread_local! {
        static RUN_WALKS: Cell<usize> = const { Cell::new(0) };
    }
    /// A run was compared with every run of the set being snapped.
    pub(super) fn walked_runs() {
        if counting() {
            RUN_WALKS.with(|c| c.set(c.get() + 1));
        }
    }
    pub(crate) fn take_run_walks() -> usize {
        RUN_WALKS.with(|c| c.replace(0))
    }
    thread_local! {
        static MEMBER_WALKS: Cell<usize> = const { Cell::new(0) };
    }
    /// A run was compared with each member of a row in turn.
    pub(super) fn walked_members() {
        if counting() {
            MEMBER_WALKS.with(|c| c.set(c.get() + 1));
        }
    }
    pub(crate) fn take_member_walks() -> usize {
        MEMBER_WALKS.with(|c| c.replace(0))
    }
    /// A set of `n` runs was snapped to rows.
    pub(super) fn snapped(n: usize) {
        if counting() {
            SNAPPED.with(|s| s.borrow_mut().push(n));
        }
    }
    /// The sizes of the sets snapped since the last call, in order.
    pub(crate) fn take_snapped() -> Vec<usize> {
        SNAPPED.with(|s| std::mem::take(&mut *s.borrow_mut()))
    }
}

/// A placed run in an ordered index of [`snap_rows_impl`]: the edge or
/// end it is ordered by, the run, and its row. Ordered by `total_cmp`, so
/// a run with no finite position sorts to an end and is never in range,
/// and the runs at one value by row, so the earliest row at a value is
/// read first ([`rows_nearest`]).
#[derive(Clone, Copy, Debug)]
struct PlacedAt(f32, usize, usize);

impl PartialEq for PlacedAt {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}
impl Eq for PlacedAt {}
impl PartialOrd for PlacedAt {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for PlacedAt {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0
            .total_cmp(&other.0)
            .then(self.2.cmp(&other.2))
            .then(self.1.cmp(&other.1))
    }
}

/// Placed runs' ends by size group: the group's largest size and its
/// members ordered by where each run's advance ends.
type EndsBySize = std::collections::BTreeMap<i32, (f32, std::collections::BTreeSet<PlacedAt>)>;

fn snap_rows_impl(
    all_spans: &[crate::model::TextSpan],
    indices: &[usize],
    moved_out: Option<&mut Vec<bool>>,
) -> (Vec<f32>, Vec<usize>) {
    // Baseline and top of a span. A degenerate box falls back to the font
    // size so it still gets a row rather than becoming one.
    //
    // The baseline is the box's, with the text rise taken back out: `Ts`
    // (ISO 32000-1:2008 §9.3.7) raises or lowers a run for a superscript
    // or subscript without moving it off its line, and a producer that
    // animates a heading's letters up and down does it with `Ts` too.
    // A heading set one glyph per run with rises walking up a few points
    // and back down: keyed on the risen box, every rise level was a row of
    // its own and the words came out in pieces on the converters.
    // `text_rise` is the ratio `Ts ÷ font size`.
    let edges = |i: usize| -> (f32, f32) {
        let s = &all_spans[i];
        let b = &s.bbox;
        let h = if b.height.is_finite() && b.height > 0.0 {
            b.height
        } else {
            s.font_size.max(1.0)
        };
        let rise = if s.text_rise.is_finite() && s.font_size.is_finite() {
            s.text_rise * s.font_size
        } else {
            0.0
        };
        (b.y - rise, b.y - rise + h)
    };
    let quadrant = |i: usize| -> i32 {
        let r = all_spans[i].rotation_degrees;
        if !r.is_finite() {
            return 0;
        }
        (r / 90.0).round().rem_euclid(4.0) as i32
    };
    // How far apart two runs are, taking the better-agreeing edge — but
    // only between runs of comparable height.
    //
    // Reading the better-agreeing edge is what lets a superscript, a drop
    // capital or a run whose box carries a descender join the line it
    // belongs to: at similar heights, agreement on either edge implies
    // agreement on the other. That implication fails once one run is much
    // taller than the other. A 19 pt centred title spanning three lines of
    // an 8 pt stamp beside it had a top edge 0.4 pt from the stamp's first
    // line and a baseline 11 pt away, so the better-agreeing edge put the
    // title *inside* the stamp's opening phrase and pushed the phrase's
    // second half onto the following line: `Prescribed by Treasury` /
    // title / `Department Treasury Dept. Cir. 1076`.
    //
    // Sharing a row means sharing a baseline. Above twice the height the
    // top edge stops being evidence of that and only the baseline counts.
    const COMPARABLE_HEIGHT_RATIO: f32 = 2.0;
    let distance_of_edges = |(a_base, a_top): (f32, f32), (b_base, b_top): (f32, f32)| -> f32 {
        let by_baseline = (a_base - b_base).abs();
        let (short, tall) = {
            let (ha, hb) = (a_top - a_base, b_top - b_base);
            (ha.min(hb), ha.max(hb))
        };
        if short > 0.0 && tall > short * COMPARABLE_HEIGHT_RATIO {
            return by_baseline;
        }
        by_baseline.min((a_top - b_top).abs())
    };
    let distance = |a: usize, b: usize| -> f32 { distance_of_edges(edges(a), edges(b)) };

    #[cfg(test)]
    snap_probe::snapped(indices.len());
    let mut snapped: Vec<f32> = indices.iter().map(|&i| edges(i).0).collect();
    if indices.is_empty() {
        return (snapped, Vec::new());
    }

    // The dominant text size, to 0.5 pt. Seeding rows from one size keeps
    // the grid regular; mixing every size in would let a run centred
    // between two rows define a row of its own between them.
    let mut tally: std::collections::HashMap<i32, usize> = std::collections::HashMap::new();
    for &i in indices {
        let fs = all_spans[i].font_size;
        if fs.is_finite() && fs > 0.0 {
            *tally.entry((fs * 2.0).round() as i32).or_insert(0) += 1;
        }
    }
    let modal = tally
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(k, _)| k);

    // Positions within `indices`, topmost baseline first, so a row is
    // always seeded by its upper edge.
    let mut order: Vec<usize> = (0..indices.len()).collect();
    order.sort_by(|&a, &b| {
        safe_float_cmp(all_spans[indices[b]].bbox.y, all_spans[indices[a]].bbox.y)
    });

    // Two runs cannot share a line and also share the space on it.
    //
    // Row membership is decided from vertical evidence alone, which is
    // right for runs printed side by side and wrong for runs printed on
    // top of each other. A page footer stamped over an earlier footer sits
    // within a fraction of a point of it — 0.145 pt between the cap tops of
    // a 7 pt and a 9 pt run — so every vertical test accepts the pair, the
    // row is then ordered by left edge, and the two footers come back
    // shuffled into one another: `The Molecular Probes The Molecular
    // Probes(R) Handbook: (TM) Handbook: A Guide to ...`.
    //
    // Horizontal extent settles it, and nothing else does. ISO 32000-1:2008
    // §9.4.4 advances the text position along the writing axis by each
    // glyph's displacement, so a run occupies one unbroken interval on that
    // axis; two runs whose intervals overlap substantially cannot both be
    // reading matter on one line, and one is drawn over the other.
    //
    // Substantially, because extractor boxes overreach to the right on
    // trailing whitespace and stretched advances, and adjacent runs on a
    // real line touch or overlap slightly through kerning. The bar is a
    // quarter of the shorter run and at least two points; the stamped
    // footers above overlap by 69.7 pt, which is 95% of the shorter one.
    const MIN_OVERLAP_PT: f32 = 2.0;
    const OVERLAP_FRACTION: f32 = 0.25;
    let x_extent = |i: usize| -> (f32, f32) {
        let b = &all_spans[i].bbox;
        let w = if b.width.is_finite() && b.width > 0.0 {
            b.width
        } else {
            0.0
        };
        (b.x, b.x + w)
    };
    // Whether a run is one accent glyph: a spacing accent or a combining
    // mark (ISO 32000-1 §9.10 maps the glyph to its character), such as
    // `ˆ`, `˜`, `¯`, `˙`, `¨`, a vector's arrow, or their ASCII forms `^`
    // and `~`. Only such a glyph is stretched over several letters as
    // their accent. The tilde operator `∼` counts as one: TeX builds `≅`
    // and `≃` by drawing it over `=` or `−` at the line's own size.
    let is_accent_glyph = |text: &str| -> bool {
        let mut chars = text.trim().chars();
        let (Some(c), None) = (chars.next(), chars.next()) else {
            return false;
        };
        matches!(c,
            '^' | '`' | '~' | '\u{A8}' | '\u{AF}' | '\u{B4}' | '\u{B8}'
            | '\u{2C6}'..='\u{2FF}'
            | '\u{300}'..='\u{36F}'
            | '\u{20D0}'..='\u{20FF}'
            | '\u{2190}'..='\u{2194}'
            | '\u{223C}'
            | '\u{FE20}'..='\u{FE2F}')
    };
    let occupies_the_same_space = |i: usize, j: usize| -> bool {
        // A blank run competes for no reading space. Producers emit
        // space-only runs freely, and one drawn a fraction of a point under
        // a heading at the same left edge belongs to that heading's row —
        // separating it there would undo the rule that keeps a two-line
        // section title whole.
        let ((li, ri), (lj, rj)) = (x_extent(i), x_extent(j));
        if !(li.is_finite() && ri.is_finite() && lj.is_finite() && rj.is_finite()) {
            return false;
        }
        // Runs drawn on either side of one line and moved onto it (the two
        // bounds of a stack, `snap_shift` of opposite signs) are stacked,
        // not drawn over each other.
        let (a, b) = (&all_spans[i], &all_spans[j]);
        if a.snap_shift * b.snap_shift < 0.0
            && ((a.bbox.y + a.snap_shift) - (b.bbox.y + b.snap_shift)).abs()
                >= 0.1 * a.font_size.min(b.font_size)
        {
            return false;
        }
        let overlap = ri.min(rj) - li.max(lj);
        if overlap <= 0.0 {
            return false;
        }
        let shorter = (ri - li).min(rj - lj).max(0.0);
        overlap > MIN_OVERLAP_PT.max(shorter * OVERLAP_FRACTION)
            && !is_blank(&all_spans[i].text)
            && !is_blank(&all_spans[j].text)
    };

    // A row is remembered by the span that seeded it, and by everything
    // assigned to it — a candidate has to clear the space of every member,
    // not just the seed's, because the run it collides with may have joined
    // the row later.
    let mut rows: Vec<usize> = Vec::new();
    let mut members: Vec<Vec<usize>> = Vec::new();
    // Each member's baseline and top, measured once: a run is compared with
    // every member of every row in reach.
    let mut member_edges: Vec<Vec<(f32, f32)>> = Vec::new();
    // Of each row's members: the largest size, the furthest right edge,
    // and whether one was placed as a script. They answer for the row
    // when no member could pass the tests made of each below.
    let mut row_max_size: Vec<f32> = Vec::new();
    let mut row_max_right: Vec<f32> = Vec::new();
    let mut row_has_script: Vec<bool> = Vec::new();
    let note_member = |max_size: &mut f32, max_right: &mut f32, i: usize| {
        *max_size = max_size.max(all_spans[i].font_size);
        let right = x_extent(i).1;
        if right.is_finite() {
            *max_right = max_right.max(right);
        }
    };
    let mut row_of: Vec<Option<usize>> = vec![None; indices.len()];
    // Each row's seed baseline, by row: a row is a candidate for a run
    // only while its seed is within a window of the run's baseline.
    //
    // `distance` is the smaller of the baseline gap and the top-edge gap,
    // and a top-edge gap differs from the baseline gap by at most the two
    // runs' heights, so `d <= ROW_BAND_TOLERANCE_PT` implies
    // `|baseline_i - baseline_seed| <= ROW_BAND_TOLERANCE_PT + h_i + h_max`.
    // Every row that could win is inside that window; the ones outside it
    // could only lose, and a loss and an absence take the same branch.
    let mut seed_base: Vec<f32> = Vec::new();
    let h_max = indices
        .iter()
        .map(|&i| {
            let (b, t) = edges(i);
            (t - b).abs()
        })
        .filter(|h| h.is_finite())
        .fold(0.0f32, f32::max);
    let is_modal = |i: usize| -> bool {
        modal.is_some_and(|m| ((all_spans[i].font_size * 2.0).round() as i32) == m)
    };
    // The placed runs, each beside its row, ordered by baseline, by top
    // and by where its advance ends. The seed window above is as wide as
    // the tallest run, so on a page of very large type it holds most of
    // the rows; a row there can only win if one of its members is within
    // the tolerance of `i` on an edge (`distance` takes the smaller of
    // the two gaps) or is a run `i` continues (`continues_run`, which
    // every script test requires, needs `i` to begin within 0.15 em of
    // where that member's advance ends). Any other row in the window has
    // no continued member and a distance past the tolerance, and such a
    // row changes neither the nearest row within reach nor the script
    // row, so it is left out.
    let mut by_base = std::collections::BTreeSet::<PlacedAt>::new();
    let mut by_top = std::collections::BTreeSet::<PlacedAt>::new();
    // Ends are kept per size group (a quarter apart on a log scale), each
    // with its largest size: the reach of `continues_run` is 0.15 em of
    // the larger of the two runs, so one large heading widens the search
    // only through its own group.
    //
    // Read only when a script row's nearness is undecided (below), so it is
    // built from the rows' members the first time it is read, and kept from
    // then on: a page whose runs begin no continuation never builds it.
    let mut by_end: Option<EndsBySize> = None;
    // The ends a script row can be found by, in the same size groups, so a
    // group of either holds no end the full index's group would not reach:
    // the ends of runs that can begin a continuation, and of those, the runs
    // placed as scripts (which a run of their own type continues whatever
    // its size). See the end lookup below.
    let mut by_end_able: EndsBySize = std::collections::BTreeMap::new();
    let mut by_end_scripts: EndsBySize = std::collections::BTreeMap::new();
    let size_group = |fs: f32| -> i32 {
        if fs.is_nan() || fs <= 1.0 {
            // `continues_run` reads a size below one, or none, as one.
            0
        } else {
            // `as` saturates an infinite size to the top group.
            ((fs.ln() / 1.25f32.ln()).floor() as i32).saturating_add(1)
        }
    };
    // A row's baseline and top are entered once for each distinct pair:
    // a lookup asks which rows are in reach, and a line of one size has
    // one pair however many runs it holds.
    // Whether a run's end can begin a continuation (`continues_run`, which
    // both script tests require): a visible, unrotated, non-blank run with a
    // finite box. No other run's end can make its row the script row of a
    // later run.
    let end_can_continue = |i: usize| -> bool {
        let s = &all_spans[i];
        s.rotation_degrees == 0.0
            && !matches!(s.render_mode, 3 | 7)
            && !crate::foundation::helpers::is_blank(&s.text)
            && s.bbox.x.is_finite()
            && s.bbox.width.is_finite()
    };
    // Adds the end of run `i` of row `r` to a set of ends by size group.
    let enter_end = |ends_by: &mut EndsBySize, i: usize, r: usize| {
        let s = &all_spans[i];
        let group = ends_by
            .entry(size_group(s.font_size))
            .or_insert((1.0, std::collections::BTreeSet::new()));
        if !s.font_size.is_nan() {
            group.0 = group.0.max(s.font_size);
        }
        // An end set is read for the rows it reaches (`rows_near` reads
        // the end and the row), so a row's ends at one place are one entry:
        // runs stacked at one point no longer read as many entries as runs.
        let run = if keep_every_end() { i } else { 0 };
        group.1.insert(PlacedAt(s.bbox.x + s.bbox.width, run, r));
    };
    let place = |by_base: &mut std::collections::BTreeSet<PlacedAt>,
                 by_top: &mut std::collections::BTreeSet<PlacedAt>,
                 by_end: &mut Option<EndsBySize>,
                 by_end_able: &mut EndsBySize,
                 i: usize,
                 r: usize,
                 new_edges: bool,
                 continuable: bool| {
        if new_edges {
            let (b, t) = edges(i);
            by_base.insert(PlacedAt(b, i, r));
            by_top.insert(PlacedAt(t, i, r));
        }
        if let Some(by_end) = by_end {
            crate::work::add(crate::work::Work::EndEntries, 1);
            enter_end(by_end, i, r);
        }
        if continuable && end_can_continue(i) {
            enter_end(by_end_able, i, r);
        }
    };
    // A little wider than the tests it stands for, so that rounding at
    // the edge of a range never leaves out a row the test would accept.
    // Adds to `near` the rows of the runs in reach, each row once however
    // many of its runs are: `seen[row] == pass` once it is there.
    let rows_near = |set: &std::collections::BTreeSet<PlacedAt>,
                     at: f32,
                     reach: f32,
                     near: &mut Vec<usize>,
                     seen: &mut [u32],
                     pass: u32| {
        let reach = reach * 1.001 + 0.01;
        let (lo, hi) = (at - reach, at + reach);
        // An empty or undefined range (a NaN bound) holds no row.
        if lo
            .partial_cmp(&hi)
            .is_none_or(|o| o == std::cmp::Ordering::Greater)
        {
            return;
        }
        for p in set.range(PlacedAt(lo, 0, 0)..=PlacedAt(hi, usize::MAX, usize::MAX)) {
            // Counted as read, whether or not its row is new.
            crate::work::add(crate::work::Work::RowsGathered, 1);
            if seen[p.2] != pass {
                seen[p.2] = pass;
                near.push(p.2);
            }
        }
    };
    let mut reachable: Vec<usize> = Vec::new();
    let mut row_seen: Vec<u32> = Vec::new();
    // A row's distance to the run being placed, measured by the nearest-row
    // search, kept for this lookup (`.0 == lookup`) so it is not measured
    // again below.
    let mut row_distances: Vec<std::cell::Cell<(u32, f32)>> = Vec::new();
    let mut lookup = 0u32;

    // A blank run draws nothing, so it is no evidence of where a line
    // lies. Producers emit one between the runs of a line freely, a point
    // or two off that line's baseline and often at another size; let it
    // seed a row and the line's own runs can chain to it instead of to
    // each other. A form page's `Font Size: Auto` and `Font Size: 12`,
    // 2.3 pt apart on one printed line, landed on two rows that way
    // because the space before the first sat 0.03 pt from it and 3.1 pt
    // from the rest. Blank runs attach last, to the rows ink has laid
    // down.
    //
    // Blank means space. A glyph a font maps to a control character — a
    // norm's bars that came out as `\r` — is drawn ink under a wrong
    // mapping, and `trim()` would count it blank: held back, the bars no
    // longer carried a numerator raised over its line onto that line's
    // row, and the numerator read ahead of the line.
    let is_blank = |i: usize| {
        all_spans[i]
            .text
            .chars()
            .all(|c| c.is_whitespace() && !c.is_control())
    };
    // The pieces of an extensible delimiter: one-glyph runs of one font
    // stacked at one x, each touching the next. A tall brace or bracket is
    // built that way (ISO 32000-1:2008 draws each piece as its own glyph),
    // and its pieces span the lines beside them and belong to none.
    //
    // Read only for a run that may be a script, so built when first asked.
    let stacked_piece_cell: std::cell::OnceCell<std::collections::HashSet<usize>> =
        std::cell::OnceCell::new();
    let stacked_piece = || {
        stacked_piece_cell.get_or_init(|| {
            let mut by_column: std::collections::HashMap<(i64, &str), Vec<usize>> =
                std::collections::HashMap::new();
            for &i in indices {
                let s = &all_spans[i];
                if s.text.trim().chars().count() == 1 && s.bbox.x.is_finite() {
                    crate::work::add(crate::work::Work::SnapIndexEntries, 1);
                    by_column
                        .entry(((s.bbox.x * 2.0).round() as i64, s.font_name.as_str()))
                        .or_default()
                        .push(i);
                }
            }
            let mut out = std::collections::HashSet::new();
            for column in by_column.values().filter(|c| c.len() > 1) {
                // The column's runs at a baseline that is a number, by baseline:
                // a piece is looked for only in the two bands where it can lie,
                // more than 0.1 pt and at most 1.05 heights off (a little wider,
                // for rounding; the exact test decides). A run at no number's
                // baseline is a piece of none and has none.
                let mut by_y: Vec<(f32, usize)> = column
                    .iter()
                    .map(|&b| (all_spans[b].bbox.y, b))
                    .filter(|p| p.0.is_finite())
                    .collect();
                by_y.sort_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)));
                for &a in column {
                    let (ya, ha) = (all_spans[a].bbox.y, all_spans[a].bbox.height.abs());
                    let touches = |b: usize| {
                        crate::work::add(crate::work::Work::StackedPieceComparisons, 1);
                        let yb = all_spans[b].bbox.y;
                        b != a && (ya - yb).abs() > 0.1 && (ya - yb).abs() <= ha * 1.05
                    };
                    let reach = ha * 1.05;
                    let found = if !linear_baseline_walks() && ya.is_finite() && reach.is_finite() {
                        let slack = 1e-3 + 8.0 * f32::EPSILON * (ya.abs() + reach);
                        let (far, near) = (reach + slack, (0.1 - slack).max(0.0));
                        let at = |v: f32| by_y.partition_point(|p| p.0 < v);
                        let after = |v: f32| by_y.partition_point(|p| p.0 <= v);
                        let below = at(ya - far)..after(ya - near);
                        let above = at(ya + near)..after(ya + far);
                        by_y[below.start..below.end.max(below.start)]
                            .iter()
                            .chain(&by_y[above.start..above.end.max(above.start)])
                            .any(|&(_, b)| touches(b))
                    } else {
                        // A height or baseline that is no number: as before.
                        column.iter().any(|&b| touches(b))
                    };
                    if found {
                        out.insert(a);
                    }
                }
            }
            out
        })
    };

    // Runs the space test kept off the row they are printed on: a letter
    // under an accent drawn as its own glyph (`K̂`, `F̂`) is vetoed from
    // the row the accent laid down and opens a row of its own. That row
    // is an artefact, not the base's line, and a script does not follow
    // its base there: the hat and the rest of the line are on the line.
    let mut displaced: std::collections::HashSet<usize> = std::collections::HashSet::new();
    // Whether a run continues another run in its own type. Such a run is
    // the middle of a script, not its head, and goes where the head goes:
    // `´₁` of `Bₚⁿ´¹` begins where the `p`'s advance ends and is set
    // smaller and higher, but it is the rest of the `n` that begins
    // inside the `Bp` run. Taken as a script of `Bp` on its own, it was
    // read on the line and the `n` a line below it.
    //
    // Both this and `stack_mates` below ask about the runs within an em of
    // `i`'s baseline, so they look only there: the runs sorted by baseline,
    // the stretch within the page's largest size of `i`'s found by a binary
    // search. A pass over every run for every run asked was quadratic in the
    // page's runs.
    let largest_size = indices
        .iter()
        .map(|&i| all_spans[i].font_size)
        .fold(1.0f32, f32::max);
    // Read only for a run that may be a script, so built when first asked.
    let by_baseline_cell: std::cell::OnceCell<Vec<(f32, usize)>> = std::cell::OnceCell::new();
    let by_baseline = || {
        by_baseline_cell.get_or_init(|| {
            let mut by_baseline: Vec<(f32, usize)> = indices
                .iter()
                .filter_map(|&i| {
                    let y = all_spans[i].bbox.y;
                    y.is_finite().then_some((y, i))
                })
                .collect();
            crate::work::add(crate::work::Work::SnapIndexEntries, by_baseline.len());
            by_baseline.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            by_baseline
        })
    };
    // The runs whose baseline is within `reach` of `y` (and a little more,
    // so no run the exact tests below accept is left out by rounding).
    let near_baseline = |y: f32, reach: f32| -> &[(f32, usize)] {
        if !y.is_finite() {
            return &[];
        }
        let reach = reach * 1.001 + 1e-3;
        let by_baseline = by_baseline();
        let lo = by_baseline.partition_point(|p| p.0 < y - reach);
        let hi = by_baseline.partition_point(|p| p.0 <= y + reach);
        &by_baseline[lo..hi.max(lo)]
    };
    // The runs by baseline band, each band's runs by x (finite places only):
    // `continues_in_same_type(j, i)` asks for a finite `x_j` left of `x_i`,
    // so only a band's runs left of `i` are read. Built when first asked.
    let continuation_reach = 0.2 * largest_size * 1.001 + 1e-3;
    let by_band_then_x: std::cell::OnceCell<std::collections::BTreeMap<i64, Vec<(f32, usize)>>> =
        std::cell::OnceCell::new();
    let band_of = |y: f32| (y / continuation_reach).floor() as i64;
    let continues_a_run_of_its_type = |i: usize| -> bool {
        let s = &all_spans[i];
        let (x, y) = (s.bbox.x, s.bbox.y);
        if linear_baseline_walks() || !(continuation_reach.is_finite() && continuation_reach > 0.0)
        {
            let near = near_baseline(y, 0.2 * largest_size);
            crate::work::add(crate::work::Work::BaselineNeighbours, near.len());
            return near
                .iter()
                .any(|&(_, j)| j != i && continues_in_same_type(&all_spans[j], s));
        }
        // As `near_baseline`: no run is near a baseline that is no number.
        if !y.is_finite() || !x.is_finite() {
            return false;
        }
        let bands = by_band_then_x.get_or_init(|| {
            let mut m: std::collections::BTreeMap<i64, Vec<(f32, usize)>> =
                std::collections::BTreeMap::new();
            for &(by, j) in by_baseline() {
                let bx = all_spans[j].bbox.x;
                if by.is_finite() && bx.is_finite() {
                    m.entry(band_of(by)).or_default().push((bx, j));
                }
            }
            for v in m.values_mut() {
                v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            }
            m
        });
        let reach = 0.2 * largest_size * 1.001 + 1e-3;
        let (lo, hi) = (y - reach, y + reach);
        // The bands that hold a baseline in [lo, hi] (the division and floor
        // keep order, so those are the bands from lo's to hi's).
        bands
            .range(band_of(lo)..=band_of(hi))
            .map(|(_, band)| band)
            .any(|band| {
                let left = band.partition_point(|&(bx, _)| bx < x);
                crate::work::add(crate::work::Work::BaselineNeighbours, left);
                band[..left].iter().any(|&(_, j)| {
                    let by = all_spans[j].bbox.y;
                    j != i && by >= lo && by <= hi && continues_in_same_type(&all_spans[j], s)
                })
            })
    };
    // Whether another run set beside the same point stands over or under
    // `i`, within an em: the numerator and denominator of an inline
    // fraction (`½` after `exp −`, both at x=119.03, 3.4 pt apart), or a
    // superscript over a subscript. A run at the same x a line or two
    // away is another line's, not a piece of `i`'s stack. A stack is read as the producer drew it, top to bottom;
    // moving one of its pieces onto the base's row read the denominator
    // before the numerator (`exp −21`).
    let is_stack_mate = |i: usize, j: usize| -> bool {
        let (s, o) = (&all_spans[i], &all_spans[j]);
        j != i
            && (o.bbox.x - s.bbox.x).abs() <= 0.5
            && (o.bbox.y - s.bbox.y).abs() >= 0.1 * s.font_size
            && (o.bbox.y - s.bbox.y).abs() <= s.font_size.max(o.font_size)
            && !crate::utils::is_blank(&o.text)
    };
    // The runs by half-point column, each column's by baseline (finite
    // places only): a stack mate stands within half a point across and at
    // least a tenth of an em off the baseline, so only the near columns and,
    // in them, the two bands off the baseline are read. Built when first
    // asked; the order of the mates found is not read (they are tested for
    // being on a row).
    let by_column_then_y: std::cell::OnceCell<std::collections::BTreeMap<i64, Vec<(f32, usize)>>> =
        std::cell::OnceCell::new();
    let column_of = |x: f32| (x * 2.0).floor() as i64;
    let stack_mates = |i: usize| -> Vec<usize> {
        #[cfg(test)]
        snap_probe::walked_runs();
        let s = &all_spans[i];
        let (x, y, fs) = (s.bbox.x, s.bbox.y, s.font_size);
        if linear_baseline_walks() {
            let near = near_baseline(y, largest_size);
            crate::work::add(crate::work::Work::BaselineNeighbours, near.len());
            return near
                .iter()
                .map(|&(_, j)| j)
                .filter(|&j| is_stack_mate(i, j))
                .collect();
        }
        // `is_stack_mate` holds for no run beside one at no number's place.
        if !x.is_finite() || !y.is_finite() {
            return Vec::new();
        }
        let columns = by_column_then_y.get_or_init(|| {
            let mut m: std::collections::BTreeMap<i64, Vec<(f32, usize)>> =
                std::collections::BTreeMap::new();
            for &(by, j) in by_baseline() {
                let bx = all_spans[j].bbox.x;
                if by.is_finite() && bx.is_finite() {
                    m.entry(column_of(bx)).or_default().push((by, j));
                }
            }
            for v in m.values_mut() {
                v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            }
            m
        });
        // `near_baseline(y, largest_size)`'s reach, then the tenth of an em
        // left out around the baseline, narrowed by a rounding slack.
        let reach = largest_size * 1.001 + 1e-3;
        let (lo, hi) = (y - reach, y + reach);
        let slack = 1e-3 + 8.0 * f32::EPSILON * (y.abs() + fs.abs());
        let off = 0.1 * fs - slack;
        let gap = if off.is_finite() && off > 0.0 {
            off
        } else {
            0.0
        };
        // The columns that hold an x within half a point of `x`, a little
        // wider for the rounding of the difference `is_stack_mate` takes.
        let x_slack = 1e-3 + 8.0 * f32::EPSILON * x.abs();
        let mut mates = Vec::new();
        for column in columns
            .range(column_of(x - 0.5 - x_slack)..=column_of(x + 0.5 + x_slack))
            .map(|(_, column)| column)
        {
            let from = column.partition_point(|&(by, _)| by < lo);
            let to = column.partition_point(|&(by, _)| by <= hi).max(from);
            // The band off the baseline left out, when there is one.
            let (below, above) = if gap > 0.0 {
                let below = column
                    .partition_point(|&(by, _)| by <= y - gap)
                    .clamp(from, to);
                let above = column
                    .partition_point(|&(by, _)| by < y + gap)
                    .clamp(below, to);
                (below, above)
            } else {
                (to, to)
            };
            for &(by, j) in column[from..below].iter().chain(&column[above..to]) {
                crate::work::add(crate::work::Work::BaselineNeighbours, 1);
                if by >= lo && by <= hi && is_stack_mate(i, j) {
                    mates.push(j);
                }
            }
        }
        mates
    };
    // Whether a run is a lone binary operator or relation. TeX sets no
    // subscript on one; what begins where its advance ends, smaller and
    // lower, is the head of a fraction's denominator: `exp −` over
    // `β²/n`, whose `β` was lifted onto the line as a subscript of the
    // `−` and read `exp − β2 2 (…)` over `/n`. (A numerator set after an
    // operator, smaller and higher, is still read on the line: `−x/2`
    // as `−x` over `2`.)
    let lone_operator = |i: usize| -> bool {
        let mut chars = all_spans[i].text.trim().chars();
        matches!(
            (chars.next(), chars.next()),
            (
                Some('+' | '−' | '-' | '=' | '×' | '÷' | '·' | '<' | '>' | '≤' | '≥' | '±' | '∓'),
                None
            )
        )
    };
    // Runs placed on a row as the script of a run there.
    let mut placed_as_script: std::collections::HashSet<usize> = std::collections::HashSet::new();

    // Three passes over the same order: the dominant size lays down the
    // grid, everything else with ink attaches to it, then the blank runs.
    for (modal_pass, blank_pass) in [(true, false), (false, false), (false, true)] {
        for &pos in &order {
            let i = indices[pos];
            if row_of[pos].is_some() || is_blank(i) != blank_pass {
                continue;
            }
            if !blank_pass && is_modal(i) != modal_pass {
                continue;
            }
            if !all_spans[i].bbox.y.is_finite() {
                continue;
            }
            let q = quadrant(i);
            let (base_i, top_i) = edges(i);
            let window = ROW_BAND_TOLERANCE_PT + (top_i - base_i).abs() + h_max;
            let (lo_b, hi_b) = (base_i - window, base_i + window);
            reachable.clear();
            row_seen.resize(rows.len(), 0);
            row_distances.resize(rows.len(), std::cell::Cell::new((0, 0.0)));
            lookup += 1;
            if full_gathering() {
                rows_near(
                    &by_base,
                    base_i,
                    ROW_BAND_TOLERANCE_PT,
                    &mut reachable,
                    &mut row_seen,
                    lookup,
                );
                rows_near(
                    &by_top,
                    top_i,
                    ROW_BAND_TOLERANCE_PT,
                    &mut reachable,
                    &mut row_seen,
                    lookup,
                );
            } else {
                // The row a run is nearest to, measured as `best` measures
                // it below, of the rows its window admits; `None` for a row
                // the window or quadrant leaves out.
                let row_distance = |r: usize| -> Option<f32> {
                    if quadrant(rows[r]) != q || !(lo_b <= seed_base[r] && seed_base[r] <= hi_b) {
                        return None;
                    }
                    let mut d = f32::INFINITY;
                    for &member in &member_edges[r] {
                        crate::work::add(crate::work::Work::SnapMembers, 1);
                        d = d.min(distance_of_edges((base_i, top_i), member));
                        if d == 0.0 {
                            break;
                        }
                    }
                    row_distances[r].set((lookup, d));
                    Some(d)
                };
                rows_nearest(
                    [(&by_base, base_i), (&by_top, top_i)],
                    ROW_BAND_TOLERANCE_PT * 1.001 + 0.01,
                    &row_distance,
                    &mut reachable,
                    &mut row_seen,
                    lookup,
                );
            }
            let x_i = all_spans[i].bbox.x;
            let size_i = all_spans[i].font_size;
            // The ends a script row of `i` can be found by. A row reached only
            // by its ends is farther than the baseline and top lookups reach,
            // so it changes the outcome only as the row `i` continues as a
            // script (`continued`), which needs a member whose end `i` begins
            // at (`continues_run`: both runs visible, unrotated and not blank)
            // and that member larger than `i` (`is_script_of`) or placed as a
            // script itself: those ends alone are read first. A size group
            // whose largest run is no larger than `i` holds no base of it.
            // The one other way such a row counts is as the nearest row
            // beyond the tolerance, which decides whether `i` is placed on
            // its script row (that row must be the nearest, below): when the
            // script row is the nearest of the rows read, the ends are read in
            // full and the rows compared again. Runs drawn narrower than
            // 0.15 em over one another at one point all end in reach of the
            // point, and every later run read every earlier run's end.
            let mut ends_in_full = full_gathering();
            let (nearest, as_script) = loop {
                if x_i.is_finite() {
                    if ends_in_full {
                        // Every run placed so far is a member of its row
                        // (`place` and the members are written together).
                        let by_end = by_end.get_or_insert_with(|| {
                            let mut built: EndsBySize = std::collections::BTreeMap::new();
                            for (r, ms) in members.iter().enumerate() {
                                for &m in ms {
                                    crate::work::add(crate::work::Work::EndEntries, 1);
                                    enter_end(&mut built, m, r);
                                }
                            }
                            built
                        });
                        for (largest, ends) in by_end.values() {
                            let reach = 0.15 * size_i.max(*largest).max(1.0);
                            rows_near(ends, x_i, reach, &mut reachable, &mut row_seen, lookup);
                        }
                    } else if end_can_continue(i) {
                        for (largest, ends) in by_end_able.values() {
                            if size_i.partial_cmp(largest) != Some(std::cmp::Ordering::Less) {
                                continue;
                            }
                            let reach = 0.15 * size_i.max(*largest).max(1.0);
                            rows_near(ends, x_i, reach, &mut reachable, &mut row_seen, lookup);
                        }
                        for (largest, ends) in by_end_scripts.values() {
                            let reach = 0.15 * size_i.max(*largest).max(1.0);
                            rows_near(ends, x_i, reach, &mut reachable, &mut row_seen, lookup);
                        }
                    }
                }
                // Row order, so a tie still resolves to the row seeded first.
                reachable.sort_unstable();
                // Of those, the rows whose seed is in the window.
                let candidates: Vec<usize> = reachable
                    .iter()
                    .copied()
                    .filter(|&r| lo_b <= seed_base[r] && seed_base[r] <= hi_b)
                    .collect();
                // A script of a run already placed (`is_script_of`) is on that
                // run's row where its edges would put it on another printed
                // line's. A subscript is the case: `0` of `n₀` set 1.8 pt under
                // its base's baseline had its top edge 1.65 pt from that of a
                // tall brace piece on the line below, and joined the brace's
                // row; `if n < n ≤ 2n₀` lost its `0` to the next line. Agreement
                // of edges is evidence of a shared row; a pen position carried
                // over from the base is the stronger evidence where the two
                // disagree.
                //
                // Only there, or where its nearest row, within the tolerance,
                // is its base's (below). Where the nearest row is that of the
                // base's other scripts, or none at all, it is placed as any
                // run is, and the line is read as it always was: moving a
                // formula's scripts onto the base's row from elsewhere read
                // them in between the base's other scripts and glyphs, `εᵉᵛ_p`
                // as `εevp` and `X^{(n)}_{TDA}` as `TDAXTDA (n)`.
                //
                // Not the script of a piece of a stacked delimiter: a tall
                // brace's pieces span the lines beside them and are on none of
                // them, and the numerator `1` set just after the lower piece is
                // on the line its edges put it on — `1 if n > 2n₀`. Nor of a
                // run the space test kept off its line (`displaced`), nor of a
                // run with no text of its size on its row: a large operator set
                // between two lines, `∏_r` under `if and only if`, is on
                // neither, and its `r` is read where the operator is.
                //
                // A span's distance to a row is its distance to the row's
                // nearest member, not to the seed. A skewed scan's OCR line
                // rises a few points across the column, word by word; measured
                // from the seed, the far end of the line fell past the
                // tolerance and became a row of its own that sorted after the
                // line. The drift within a line is gradual and the next line
                // is a whole pitch away, so a chain of near neighbours stays
                // within the line.
                // Both ask about `i` alone, by a pass over every run on the page:
                // asked once, however many rows and members are tried.
                let continues_a_run = std::cell::OnceCell::new();
                let stacked_with = std::cell::OnceCell::new();
                let best: Vec<(Option<usize>, f32, usize, usize)> = candidates
                    .into_iter()
                    .filter(|&r| quadrant(rows[r]) == q)
                    .map(|r| {
                        // The nearest member's distance; no member can be nearer
                        // than none apart, so the scan stops there.
                        #[cfg(test)]
                        snap_probe::add(member_edges[r].len());
                        let mut d = f32::INFINITY;
                        match row_distances[r].get() {
                            // Measured by the nearest-row search, the same way.
                            (at, known) if at == lookup => d = known,
                            _ => {
                                for &member in &member_edges[r] {
                                    // Counted as read: the scan stops at a member
                                    // no distance apart.
                                    crate::work::add(crate::work::Work::SnapMembers, 1);
                                    d = d.min(distance_of_edges((base_i, top_i), member));
                                    if d == 0.0 {
                                        break;
                                    }
                                }
                            },
                        }
                        // The run of this row that `i` continues as a script,
                        // or continues in the same type when that run is a
                        // script placed here: the rest of a script follows
                        // it — `¹` after the `−` of `F̂⁻¹`.
                        // No member can have this run as a script unless one is
                        // larger, nor be a script it continues unless one was
                        // placed as a script: the walk would find none.
                        let may_continue =
                            all_spans[i].font_size < row_max_size[r] || row_has_script[r];
                        #[cfg(test)]
                        if may_continue {
                            snap_probe::walked_members();
                        }
                        let continued = may_continue
                            .then(|| {
                                members[r].iter().copied().find(|&m| {
                                    ((is_script_of(&all_spans[i], &all_spans[m])
                                        || script_of_a_drawn_part(&all_spans[i], &all_spans[m]))
                                && !(lone_operator(m) && all_spans[i].bbox.y < all_spans[m].bbox.y)
                                && !stacked_piece().contains(&m)
                                && !displaced.contains(&m)
                                && !*continues_a_run.get_or_init(|| continues_a_run_of_its_type(i))
                                // A stack is kept whole: a piece is not moved onto
                                // the row while the piece it is stacked with is
                                // left off it. Where that piece is on this row
                                // already (the prime of `µ′ᵣ`, which stands on
                                // its base's line), the other joins it there.
                                && stacked_with
                                    .get_or_init(|| stack_mates(i))
                                    .iter()
                                    .all(|j| members[r].contains(j)))
                                        || (placed_as_script.contains(&m)
                                            && continues_in_same_type(&all_spans[m], &all_spans[i]))
                                })
                            })
                            .flatten();
                        (continued, d, r, rows[r])
                    })
                    .collect::<Vec<_>>();
                let nearest = best
                    .iter()
                    .min_by(|a, b| safe_float_cmp(a.1, b.1))
                    .map(|&(_, d, r, seed)| (None, d, r, seed));
                let as_script = best
                    .iter()
                    .filter(|c| c.0.is_some())
                    .min_by(|a, b| safe_float_cmp(a.1, b.1))
                    .copied();
                // The script row is the nearest of the rows read and beyond the
                // tolerance: a row reached only by an end might be nearer.
                let undecided = !ends_in_full
                    && as_script.is_some_and(|c: (Option<usize>, f32, usize, usize)| {
                        nearest.is_some_and(|n: (Option<usize>, f32, usize, usize)| n.2 == c.2)
                            && !matches!(
                                c.1.partial_cmp(&ROW_BAND_TOLERANCE_PT),
                                Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
                            )
                    });
                if !undecided {
                    break (nearest, as_script);
                }
                ends_in_full = true;
            };
            // Whether the row nearest `i` is another printed line's: it
            // holds, within reach of `i`, a run at its base's size whose
            // baseline is further from the base's than any script's is
            // (`SCRIPT_SHIFT_EM`) — the piece of a brace on the line below.
            // A row of the base's other scripts, or of an accent drawn over
            // the base's own line, is not; a row of a tall delimiter's
            // pieces, which stands beside lines and is on none, is.
            let nearest_is_another_line = |r: usize, base: Option<usize>| -> bool {
                let Some(base) = base else { return false };
                let b = &all_spans[base];
                let another_line = members[r].iter().any(|&m| {
                    let o = &all_spans[m];
                    o.font_size >= 0.9 * b.font_size
                        && distance(i, m) <= ROW_BAND_TOLERANCE_PT
                        && (o.bbox.y - b.bbox.y).abs() > SCRIPT_SHIFT_EM.1 * b.font_size
                });
                // Or a row `i` is nearest by a piece of a stacked
                // delimiter, which is on no line: `𝑢ᵢ(𝑡) = 0` beside the
                // middle of a tall brace had its `𝑖` 0.9 pt from a brace
                // piece's row and 1.5 pt from its base's, and was read on
                // the brace's row, apart from the line.
                let delimiter_row = members[r]
                    .iter()
                    .copied()
                    .min_by(|&a, &c| safe_float_cmp(distance(i, a), distance(i, c)))
                    .is_some_and(|m| stacked_piece().contains(&m));
                // Or a line of another block: a line at the base's size whose
                // runs all stand more than two of the base's ems to the side
                // of `i`. A caption set beside a column has its lines between
                // the column's, a few points apart, and a subscript at the end
                // of a caption line can be nearer the column's line by its top
                // than its base's line by its baseline; the column's line
                // stands far off, and the script begins where its base ends.
                let off_to_the_side = || {
                    let b = &all_spans[base];
                    let em = b.font_size.max(1.0);
                    let (left, right) = x_extent(i);
                    left.is_finite()
                        && right.is_finite()
                        && members[r]
                            .iter()
                            .any(|&m| all_spans[m].font_size >= 0.9 * b.font_size)
                        && members[r].iter().all(|&m| {
                            let (ml, mr) = x_extent(m);
                            ml - right > 2.0 * em || left - mr > 2.0 * em
                        })
                };
                another_line || delimiter_row || off_to_the_side()
            };
            // A script whose nearest row holds a run it is a script of
            // is on its base's row already, even where that base is not
            // a candidate above (the space test kept it off the accent's
            // row, and the rest of its line followed it). An accent drawn
            // over the base ends where the base does, so the subscript
            // `12` of `Ψ̃₁₂` reads as a script of the tilde too; moved to
            // the tilde's row, a matrix row's subscripts were read with
            // its accents.
            let nearest_holds_a_base = |r: usize| {
                members[r].iter().any(|&m| {
                    is_script_of(&all_spans[i], &all_spans[m])
                        || script_of_a_drawn_part(&all_spans[i], &all_spans[m])
                })
            };
            let best = match (nearest, as_script) {
                (Some(n), Some(c))
                    if c.2 != n.2
                        && !nearest_holds_a_base(n.2)
                        && n.1 <= ROW_BAND_TOLERANCE_PT
                        && c.0.is_some_and(|base| {
                            members[c.2].iter().any(|&m| {
                                m != base
                                    && all_spans[m].font_size >= 0.9 * all_spans[base].font_size
                            })
                        })
                        && nearest_is_another_line(n.2, c.0) =>
                {
                    Some(c)
                },
                // The nearest row is the base's own: the script is placed
                // there as the script it is, so it shares the space beside
                // its base with the base's other scripts. `₁` of `w₁,₁`
                // under the superscript `(0)` it is stacked with was kept
                // off the line by that superscript, and `,₁` followed it
                // to a line of its own.
                (Some(n), Some(c)) if c.2 == n.2 => Some(c),
                (n, _) => n,
            };
            // The space test is applied to the row that wins on distance,
            // not to every row that might have. Scanning each candidate's
            // members for every span is quadratic in the spans on a page
            // and doubled the time to convert a 725-page book; a run is
            // only ever placed on its nearest row, so that is the only one
            // whose space it can be competing for. A run vetoed there opens
            // a row of its own, which is what it needs.
            let row_in_reach = best.is_some_and(|(_, d, _, _)| d <= ROW_BAND_TOLERANCE_PT);
            // The figures the accent test reads off the candidate row,
            // measured at most once for this run however many members
            // it overlaps.
            let row_stats: std::cell::OnceCell<(Vec<f32>, f32, f32)> = std::cell::OnceCell::new();
            match best {
                Some((continued, d, r, seed))
                    if (continued.is_some() || d <= ROW_BAND_TOLERANCE_PT)
                        // Every test here needs the run to share space with a
                        // member, which it cannot if it starts past them all,
                        // nor if it is no wider than the overlap that counts
                        // (`occupies_the_same_space`): narrow runs stacked
                        // at one point join one row, which every later run
                        // walked whole.
                        && !(x_extent(i).0 < row_max_right[r]
                            && {
                                let (left, right) = x_extent(i);
                                !(left.is_finite() && right.is_finite())
                                    || right - left > MIN_OVERLAP_PT
                            }
                            && {
                            #[cfg(test)]
                            snap_probe::walked_members();
                            true
                        } && members[r].iter().any(|&m| {
                            // A script shares the space beside its base
                            // with the base and with the base's other
                            // scripts: `A∗ₘ` sets the `∗` over the `m`.
                            // The rest of a script shares it too: the
                            // `,₁` after the `₁` of `w₁,₁`, under the
                            // superscript `(0)` stacked over them.
                            let beside_its_base = continued.is_some_and(|base| {
                                m == base
                                    || all_spans[m].font_size < all_spans[base].font_size
                                    || (placed_as_script.contains(&base)
                                        && all_spans[m].font_size <= all_spans[base].font_size)
                            });
                            // An accent drawn over a letter before the
                            // letter is a mark on the letter's space,
                            // not a run the letter is drawn over. The
                            // row's baseline is that of its other
                            // members, not its seed's: an accent drawn
                            // first seeds the row it is a mark on.
                            // Measured only for a run that overlaps `i`.
                            let marks = |under: usize| {
                                let (a, b) = (&all_spans[m], &all_spans[under]);
                                let em = b.font_size.max(1.0);
                                let centre = a.bbox.x + a.bbox.width / 2.0;
                                // The shape first, from the two runs alone:
                                // no larger than the letter, and over it. A
                                // glyph up to an em wide is centred over
                                // the letter that opens the run under it. A
                                // wide accent (a hat or tilde over several
                                // letters, a few ems at most) spans the run
                                // under it: that run's centre is under it.
                                let sized = a.font_size <= b.font_size * 1.15;
                                // An accent glyph is set over the letter it
                                // marks wherever that letter falls in the
                                // run: a bar over a run's last letter, a
                                // tilde over the `=` that ends `U(1) =`.
                                let reach = if is_accent_glyph(&a.text) {
                                    b.bbox.width
                                } else {
                                    b.bbox.width.min(em)
                                };
                                // A one-glyph mark is no wider than an em,
                                // or than the letter that opens the run
                                // under it: a hat over a wide capital is
                                // as wide as the capital.
                                let first_glyph = match b.char_widths.first() {
                                    Some(&w) if b.char_widths.len() == b.text.chars().count() => w,
                                    _ if b.text.chars().count() == 1 => b.bbox.width,
                                    _ => 0.0,
                                };
                                let one_glyph = a.text.trim().chars().count() == 1;
                                let mark_width = if one_glyph { em.max(first_glyph) } else { em };
                                let narrow = a.bbox.width <= mark_width
                                    && centre >= b.bbox.x - 0.25 * em
                                    && centre <= b.bbox.x + reach + 0.25 * em;
                                let b_centre = b.bbox.x + b.bbox.width / 2.0;
                                // A wide accent is one accent glyph at the
                                // letters' own size stretched over them; a
                                // raised run that wide and smaller is a
                                // script (`(n)`, a subscripted name), and a
                                // run of letters or figures (a chart's tick
                                // label over another) is no mark at all.
                                let wide = quadrant(under) == 0
                                    && is_accent_glyph(&a.text)
                                    && a.bbox.width > em
                                    && a.font_size >= 0.9 * b.font_size
                                    && a.bbox.width <= 3.0 * em
                                    && b_centre >= a.bbox.x
                                    && b_centre <= a.bbox.x + a.bbox.width;
                                if !(sized && (narrow || wide)) {
                                    return false;
                                }
                                // The row's other members: their median
                                // baseline and largest size, from figures
                                // measured once per placed run.
                                let (ys, size1, size2) = row_stats.get_or_init(|| {
                                    let mut ys: Vec<f32> =
                                        members[r].iter().map(|&k| all_spans[k].bbox.y).collect();
                                    ys.sort_by(|p, q| safe_float_cmp(*p, *q));
                                    let (mut s1, mut s2) = (0.0f32, 0.0f32);
                                    for &k in &members[r] {
                                        let f = all_spans[k].font_size;
                                        if f > s1 {
                                            s2 = s1;
                                            s1 = f;
                                        } else if f > s2 {
                                            s2 = f;
                                        }
                                    }
                                    (ys, s1, s2)
                                });
                                if ys.len() < 2 {
                                    return false;
                                }
                                // The median of the others: the sorted
                                // baselines with `m`'s taken out.
                                let q = (ys.len() - 1) / 2;
                                let at = ys.partition_point(|&y| y < a.bbox.y);
                                let row_y = if q < at { ys[q] } else { ys[q + 1] };
                                let body = if a.font_size >= *size1 { *size2 } else { *size1 };
                                // An accent's place: above the line, over
                                // a run on the line at the line's body
                                // size. A denominator
                                // or a limit below the line, a script
                                // over a script, a drop cap, a hyphen at
                                // a line's end over the next line, or a
                                // line of text drawn over another is none.
                                // Or the row is one of marks: several hats
                                // drawn before their letters make a row at
                                // their own height, one glyph each and set
                                // apart (a line drawn a glyph at a time has
                                // its glyphs touching), and a letter set
                                // just under one of them (within half an
                                // em, in the mark's size) is the letter it
                                // marks.
                                let row_of_marks = (a.bbox.y - row_y).abs() <= 0.1 * em && {
                                    let mut at_height: Vec<(f32, f32)> =
                                        vec![(a.bbox.x, a.bbox.x + a.bbox.width)];
                                    let mut glyphs = true;
                                    for &k in members[r].iter().filter(|&&k| k != m) {
                                        let s = &all_spans[k];
                                        if (s.bbox.y - a.bbox.y).abs() <= 0.1 * em {
                                            glyphs &= s.text.trim().chars().count() == 1;
                                            at_height.push((s.bbox.x, s.bbox.x + s.bbox.width));
                                        }
                                    }
                                    at_height.sort_by(|p, q| safe_float_cmp(p.0, q.0));
                                    glyphs
                                        && at_height.len() >= 2
                                        && at_height
                                            .windows(2)
                                            .all(|w| w[1].0 - w[0].1 >= 0.5 * em)
                                };
                                (a.bbox.y - row_y > 0.1 * em
                                    && (b.bbox.y - row_y).abs() <= 0.1 * em
                                    && b.font_size >= 0.9 * body)
                                    // A mark is centred over its letter, its
                                    // left edge inside the letter's; a script
                                    // over a script set after one base starts
                                    // where the one under it starts.
                                    || (row_of_marks
                                        && a.bbox.x - b.bbox.x > 0.1 * em
                                        && a.text.trim().chars().count() == 1
                                        && a.bbox.y - b.bbox.y > 0.1 * em
                                        && a.bbox.y - b.bbox.y <= 0.5 * em
                                        && b.font_size >= 0.9 * a.font_size)
                            };
                            let marks_it = || {
                                marks(i)
                                    // A script of a run the accent is over
                                    // shares the accent's space as it shares
                                    // its base's: the subscript `B` of a `Q`
                                    // under a hat over `QB`.
                                    || continued.is_some_and(|base| {
                                        base != m && marks(base)
                                    })
                            };
                            // The pieces of a stack are drawn at one x, one above
                            // the other: that is how a superscript prime and a
                            // subscript stand, not a run drawn over another.
                            // Of a script of a run of the row: a numerator over its
                            // denominator, the same size as their line, are two
                            // pieces of a fraction and keep their own rows.
                            let stacked_on_it = || {
                                is_stack_mate(i, m)
                                    && members[r]
                                        .iter()
                                        .any(|&b| is_script_of(&all_spans[i], &all_spans[b]))
                            };
                            // A script set at the end of a run of the
                            // line, at a script's size and shift, whose
                            // box reaches into the run's last glyph: the
                            // run's box runs on past its ink (a trailing
                            // advance), not a run drawn over it. The `3`
                            // raised after a name whose box ran 3.3 pt
                            // past its last letter kept the name off its
                            // line. Less than half an em of the run is
                            // shared, and the script stands out past the
                            // run's end (or start); lines drawn over each
                            // other share far more.
                            let script_at_its_end = || {
                                // Page x is the writing axis only for an
                                // unrotated run.
                                if quadrant(i) != 0 {
                                    return false;
                                }
                                let (p, q) = (&all_spans[m], &all_spans[i]);
                                let (sc, run, (sl, sr), (rl, rr)) = if p.font_size < q.font_size
                                {
                                    (p, q, x_extent(m), x_extent(i))
                                } else {
                                    (q, p, x_extent(i), x_extent(m))
                                };
                                let em = run.font_size.max(1.0);
                                let shift = (sc.bbox.y - run.bbox.y).abs();
                                sc.font_size >= SCRIPT_MIN_SIZE_RATIO * run.font_size
                                    && sc.font_size <= 0.85 * run.font_size
                                    && shift >= SCRIPT_SHIFT_EM.0 * em
                                    && shift <= SCRIPT_SHIFT_EM.1 * em
                                    && sr.min(rr) - sl.max(rl) <= 0.5 * em
                                    && (sr > rr || sl < rl)
                            };
                            !beside_its_base
                                && occupies_the_same_space(i, m)
                                && !marks_it()
                                && !stacked_on_it()
                                && !script_at_its_end()
                        })) =>
                {
                    row_of[pos] = Some(seed);
                    members[r].push(i);
                    let new_edges = !member_edges[r].iter().any(|&(b, t)| {
                        b.to_bits() == base_i.to_bits() && t.to_bits() == top_i.to_bits()
                    });
                    if new_edges {
                        member_edges[r].push((base_i, top_i));
                    }
                    place(
                        &mut by_base,
                        &mut by_top,
                        &mut by_end,
                        &mut by_end_able,
                        i,
                        r,
                        new_edges,
                        true,
                    );
                    note_member(&mut row_max_size[r], &mut row_max_right[r], i);
                    if continued.is_some() {
                        placed_as_script.insert(i);
                        row_has_script[r] = true;
                        if end_can_continue(i) {
                            enter_end(&mut by_end_scripts, i, r);
                        }
                    }
                },
                _ => {
                    if row_in_reach {
                        displaced.insert(i);
                    }
                    let r = rows.len();
                    // A displaced seed is continued by no run (`continued`
                    // asks for a member not displaced, or one placed as a
                    // script, which a seed is not): its end is left out of
                    // the reduced set; the full set keeps it.
                    place(
                        &mut by_base,
                        &mut by_top,
                        &mut by_end,
                        &mut by_end_able,
                        i,
                        r,
                        true,
                        !row_in_reach,
                    );
                    seed_base.push(base_i);
                    rows.push(i);
                    members.push(vec![i]);
                    member_edges.push(vec![(base_i, top_i)]);
                    row_max_size.push(f32::NEG_INFINITY);
                    row_max_right.push(f32::NEG_INFINITY);
                    row_has_script.push(false);
                    note_member(&mut row_max_size[r], &mut row_max_right[r], i);
                    row_of[pos] = Some(i);
                },
            }
        }
    }

    if let Some(out) = moved_out {
        *out = indices
            .iter()
            .map(|i| placed_as_script.contains(i))
            .collect();
    }
    let mut seeds: Vec<usize> = indices.to_vec();
    for (pos, seed) in row_of.iter().enumerate() {
        if let Some(seed) = seed {
            snapped[pos] = all_spans[*seed].bbox.y;
            seeds[pos] = *seed;
        }
    }
    keep_drawn_pieces_on_one_row(all_spans, indices, &mut snapped, &mut seeds);
    keep_a_glyph_between_pieces_of_a_line(all_spans, indices, &mut snapped, &mut seeds);
    (snapped, seeds)
}

/// A run drawn between two pieces of one line, its left edge where the
/// first one's advance ends and its own advance ending where the second
/// begins (ISO 32000-1:2008 §9.4.4: the pen went from one to the other
/// through it), is on that line, raised as it is. A radical sign raised
/// over its radicand (`/√2`) stands nearer the line above by its baseline
/// and was read into that line's words. The two pieces share a baseline
/// and a row, and the run stands above it by less than an em, alone on its
/// own row, and no larger than the pieces: two ends meeting by chance across
/// lines do not both meet, a glyph with neighbours on its row is a piece of
/// that row's text, and a sign over smaller pieces stands over its limits.
fn keep_a_glyph_between_pieces_of_a_line(
    all_spans: &[crate::model::TextSpan],
    indices: &[usize],
    snapped: &mut [f32],
    seeds: &mut [usize],
) {
    let n = indices.len();
    if n < 3 {
        return;
    }
    let edges = |key: fn(&crate::geometry::Rect) -> f32| {
        let mut v: Vec<(f32, usize)> = indices
            .iter()
            .enumerate()
            .filter_map(|(pos, &i)| {
                let s = &all_spans[i];
                let k = key(&s.bbox);
                (k.is_finite() && !is_blank(&s.text) && s.rotation_degrees == 0.0)
                    .then_some((k, pos))
            })
            .collect();
        v.sort_unstable_by(|a, b| safe_float_cmp(a.0, b.0));
        v
    };
    let by_end = edges(|b| b.x + b.width);
    let by_start = edges(|b| b.x);
    // Runs within `tol` of `x` in a list sorted by its edge, the first
    // few only: a page of runs stacked on one edge (a hostile file, or a
    // column of overprinted copies) bounds the work per run, not by the
    // stack's height.
    const NEAR_CAP: usize = 4;
    // The nearest first, outward from `x` on both sides.
    let near = |list: &[(f32, usize)], x: f32, tol: f32| -> ([usize; NEAR_CAP], usize) {
        let mut out = [0usize; NEAR_CAP];
        let mut len = 0;
        let mid = list.partition_point(|&(e, _)| e < x);
        let (mut lo, mut hi) = (mid, mid);
        while len < NEAR_CAP {
            let left = (lo > 0 && list[lo - 1].0 >= x - tol).then(|| x - list[lo - 1].0);
            let right = (hi < list.len() && list[hi].0 <= x + tol).then(|| list[hi].0 - x);
            let take_left = match (left, right) {
                (Some(l), Some(r)) => l <= r,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => break,
            };
            if take_left {
                lo -= 1;
                out[len] = list[lo].1;
            } else {
                out[len] = list[hi].1;
                hi += 1;
            }
            len += 1;
        }
        (out, len)
    };
    let mut moves: Vec<(usize, usize)> = Vec::new();
    for q in 0..n {
        let run = &all_spans[indices[q]];
        let b = &run.bbox;
        if is_blank(&run.text) || run.rotation_degrees != 0.0 || !b.x.is_finite() {
            continue;
        }
        let em = run.font_size.max(1.0);
        let tol = 0.15 * em;
        let (before, nb) = near(&by_end, b.x, tol);
        let (after, na) = near(&by_start, b.x + b.width, tol);
        let (before, after) = (&before[..nb], &after[..na]);
        // A glyph set alone on its row: where runs of its own row meet its
        // edges it is a piece of that row's text, as each glyph of a line
        // drawn one glyph at a time is.
        let same_row = |p: usize| p != q && (snapped[p] - snapped[q]).abs() <= 0.05 * em;
        if before.iter().any(|&p| same_row(p)) || after.iter().any(|&p| same_row(p)) {
            continue;
        }
        let piece = before.iter().find_map(|&p| {
            let ps = &all_spans[indices[p]];
            let on_another_row = (snapped[p] - snapped[q]).abs() > 0.05 * em;
            // Raised over the pieces, as a radical over its radicand or a
            // superscript over its base's row: a run below them is the next
            // line's (its period), and a sign larger than the pieces stands
            // over its limits (a sum, `lim`), whose row they are.
            let rise = b.y - ps.bbox.y;
            let larger = run.font_size > 1.1 * ps.font_size;
            let placed = rise > 0.0 && rise < em && !larger;
            (p != q && on_another_row && placed)
                .then(|| {
                    after.iter().find(|&&r| {
                        let rs = &all_spans[indices[r]];
                        // The pen went from one piece through the run to
                        // the other: drawn after one and before the other,
                        // whichever of the two was drawn first (a line set
                        // right to left, or its pieces drawn out of order).
                        // Words placed one by one, each on its own line's
                        // baseline (a scan's text layer), meet runs of the
                        // next line edge to edge by chance and are drawn
                        // with their own line, before both or after both.
                        // A run or piece that carries no drawing order (at
                        // 0: merged or added after the content stream's
                        // runs) gives no evidence either way, and the run is
                        // taken as drawn between, as before.
                        let (first, last) = if ps.sequence <= rs.sequence {
                            (ps.sequence, rs.sequence)
                        } else {
                            (rs.sequence, ps.sequence)
                        };
                        let unordered = run.sequence == 0 || first == 0;
                        let drawn_between =
                            unordered || (first <= run.sequence && run.sequence <= last);
                        r != q
                            && r != p
                            && drawn_between
                            && (rs.bbox.y - ps.bbox.y).abs() <= 0.05 * em
                            && (snapped[r] - snapped[p]).abs() <= 0.05 * em
                    })
                })
                .flatten()
                .map(|_| p)
        });
        if let Some(p) = piece {
            moves.push((q, p));
        }
    }
    for (q, p) in moves {
        snapped[q] = snapped[p];
        seeds[q] = seeds[p];
    }
}

/// The pieces of one run drawn on one baseline, each beginning where the
/// last one's advance ends in its type (`continues_in_same_type`, ISO
/// 32000-1:2008 §9.4.4), are read on one row. Where some piece stands on a
/// row at the pieces' baseline, every piece goes to the row of the first
/// such piece: the first glyph of a limit `n-m` overlapped the sign under it
/// less than the rest did, joined the sign's row, and was read after the
/// rest of the limit (`-mn`). Where no piece does, the rows stay.
///
/// Each run is linked to one piece only, the nearest it continues, so the
/// links are at most one per run, and the pieces are gathered by union-find:
/// the work grows with the runs, however many are drawn over one another.
fn keep_drawn_pieces_on_one_row(
    all_spans: &[crate::model::TextSpan],
    indices: &[usize],
    snapped: &mut [f32],
    seeds: &mut [usize],
) {
    let n = indices.len();
    if n < 2 {
        return;
    }
    // Positions by the x where each run's advance ends, to find the run a
    // run continues by its left edge.
    let mut by_end: Vec<(f32, usize)> = indices
        .iter()
        .enumerate()
        .filter_map(|(pos, &i)| {
            let b = &all_spans[i].bbox;
            let end = b.x + b.width;
            end.is_finite().then_some((end, pos))
        })
        .collect();
    if by_end.len() < 2 {
        return;
    }
    by_end.sort_unstable_by(|a, b| safe_float_cmp(a.0, b.0));
    fn root(parent: &mut [usize], mut k: usize) -> usize {
        while parent[k] != k {
            parent[k] = parent[parent[k]];
            k = parent[k];
        }
        k
    }
    let mut parent: Vec<usize> = (0..n).collect();
    let mut linked = false;
    for q in 0..n {
        let next = &all_spans[indices[q]];
        if !next.bbox.x.is_finite() {
            continue;
        }
        let em = next.font_size.max(1.0);
        // The run whose end is nearest the left edge, if it is a piece this
        // run continues: one end read, whatever is drawn there.
        let at = by_end.partition_point(|&(end, _)| end < next.bbox.x);
        let nearest = [at.checked_sub(1), Some(at)]
            .into_iter()
            .flatten()
            .filter_map(|k| by_end.get(k).copied())
            .inspect(|_| crate::work::add(crate::work::Work::RowPieceLinks, 1))
            .filter(|&(_, p)| p != q)
            .min_by(|a, b| safe_float_cmp((a.0 - next.bbox.x).abs(), (b.0 - next.bbox.x).abs()));
        let Some((_, p)) = nearest else { continue };
        let prev = &all_spans[indices[p]];
        // Pieces are linked as drawn: a piece the extractor moved onto its
        // base's line keeps the baseline it was drawn on in `snap_shift`, and
        // the rest of its run, left where it was drawn, continues it there.
        let linked_as_drawn = if prev.snap_shift == 0.0 && next.snap_shift == 0.0 {
            (prev.bbox.y - next.bbox.y).abs() <= 0.05 * em && continues_in_same_type(prev, next)
        } else {
            let drawn = |s: &crate::model::TextSpan| {
                let mut d = s.clone();
                d.bbox.y += d.snap_shift;
                d
            };
            let (pd, nd) = (drawn(prev), drawn(next));
            (pd.bbox.y - nd.bbox.y).abs() <= 0.05 * em && continues_in_same_type(&pd, &nd)
        };
        if linked_as_drawn {
            let (a, b) = (root(&mut parent, p), root(&mut parent, q));
            if a != b {
                parent[b] = a;
                linked = true;
            }
        }
    }
    if !linked {
        return;
    }
    // For each group of pieces, the leftmost piece on a row at its baseline.
    let at_baseline = |k: usize, snapped: &[f32]| -> bool {
        let s = &all_spans[indices[k]];
        (snapped[k] - s.bbox.y).abs() <= 0.1 * s.font_size.max(1.0)
    };
    let mut target: Vec<Option<usize>> = vec![None; n];
    let mut size: Vec<usize> = vec![0; n];
    for k in 0..n {
        let r = root(&mut parent, k);
        size[r] += 1;
        if at_baseline(k, snapped)
            && target[r].is_none_or(|t| all_spans[indices[k]].bbox.x < all_spans[indices[t]].bbox.x)
        {
            target[r] = Some(k);
        }
    }
    for k in 0..n {
        let r = root(&mut parent, k);
        if size[r] < 2 {
            continue;
        }
        if let Some(t) = target[r] {
            snapped[k] = snapped[t];
            seeds[k] = seeds[t];
        }
    }
}

/// Whether a run is turned at an angle other than a quarter turn: its box
/// no longer lies along its advances, while a quarter-turned run's does.
fn turned_off_the_quarters(degrees: f32) -> bool {
    let r = degrees.rem_euclid(90.0);
    r > 0.5 && r < 89.5
}

/// Where run `s`'s ink begins: its left edge past the blanks it opens
/// with, measured by their own advances (§9.4.4). A blank leaves no ink, so
/// a run that opens with a word space (` = 2kΩ` after a letter whose
/// subscript is drawn in that space) is read where its first glyph stands,
/// not level with the subscript. Its left edge when its advances are not
/// known glyph by glyph, or when it is turned: a turned run's advances run
/// along its own direction, not along the page's rows.
fn inked_left(s: &crate::model::TextSpan) -> f32 {
    let blanks = s.text.chars().take_while(|c| c.is_whitespace()).count();
    if blanks == 0
        || turned_off_the_quarters(s.rotation_degrees)
        || blanks == s.text.chars().count()
        || s.char_widths.len() != s.text.chars().count()
    {
        return s.bbox.x;
    }
    let advance: f32 = s.char_widths[..blanks]
        .iter()
        .copied()
        .filter(|w| w.is_finite())
        .sum();
    s.bbox.x + advance.max(0.0)
}

/// The position along its row at which each run of `indices` is read:
/// its left edge past any blanks it opens with (`inked_left`), except for the lower piece of a stack, which is read
/// after the whole of the upper piece.
///
/// A stack is two pieces set smaller than their row's body type, one over
/// the other within about an em and sharing some of their width: a superscript
/// over a subscript (`a⁻¹ⱼ,ᵢ`), a numerator over its denominator. ISO
/// 32000-1:2008 §9.4.4 moves the pen along the writing axis only, so a
/// piece drawn as several runs, each beginning where the last one's
/// advance ends (`continues_run`) in the first one's type or as a script
/// of the run before, is one piece: `−` and `1` of `⁻¹`, `r`, `(`, `C`,
/// `L` and `)` of `r(C_L)`. Read by left edge alone, two such pieces
/// interleave, the lower one's runs between the upper one's: `a− j,i 1`,
/// a numerator `n` inside its denominator `α(G n n,d)`. Only where they
/// do is the order changed: the lower piece is given positions just after
/// the start of the upper piece's last run, in its own order, so it is
/// read after the upper piece and before whatever follows the stack. Two
/// pieces that do not interleave (a subscript set a little left of its
/// superscript) are read by left edge, as before.
///
/// `rows` is parallel to `indices` and holds each run's row
/// (`snap_baselines_to_rows`); only runs of one row are compared. A
/// per-run key, so a sort on it stays a total order.
pub fn reading_x_in_rows(
    all_spans: &[crate::model::TextSpan],
    indices: &[usize],
    rows: &[f32],
) -> Vec<f32> {
    let mut keys: Vec<f32> = indices.iter().map(|&i| inked_left(&all_spans[i])).collect();
    // Where two runs stand one over the other: on the baselines they were
    // drawn on when they were moved onto their row from either side of it
    // (the two bounds of a stack, `snap_shift` of opposite signs), on
    // their rows otherwise.
    let y_pair = |a: &crate::model::TextSpan, b: &crate::model::TextSpan| {
        if a.snap_shift * b.snap_shift < 0.0 {
            (a.bbox.y + a.snap_shift, b.bbox.y + b.snap_shift)
        } else {
            (a.bbox.y, b.bbox.y)
        }
    };
    let usable = |i: usize| {
        let s = &all_spans[i];
        s.rotation_degrees == 0.0
            && !is_blank(&s.text)
            && s.bbox.x.is_finite()
            && s.bbox.y.is_finite()
            && s.bbox.width.is_finite()
            && s.bbox.width > 0.0
            && s.font_size.is_finite()
            && s.font_size > 0.0
    };
    let mut by_row: std::collections::BTreeMap<u32, Vec<usize>> = std::collections::BTreeMap::new();
    for (pos, &i) in indices.iter().enumerate() {
        if pos < rows.len() && rows[pos].is_finite() && usable(i) {
            by_row.entry(rows[pos].to_bits()).or_default().push(pos);
        }
    }
    for members in by_row.values_mut() {
        // A row longer than any printed line keeps its left edges: the
        // stack test is for a line of text, and a row of this many runs
        // is a table's or a hostile page's, where it would only cost time.
        if members.len() < 2 || members.len() > STACK_ROW_MAX_RUNS {
            continue;
        }
        let at = |p: usize| &all_spans[indices[p]];
        members.sort_by(|&a, &b| safe_float_cmp(at(a).bbox.x, at(b).bbox.x).then(a.cmp(&b)));
        let n = members.len();
        // The row's body size: a stack's pieces are set smaller.
        let body = members
            .iter()
            .map(|&p| at(p).font_size)
            .fold(0.0f32, f32::max);
        let small = |k: usize| at(members[k]).font_size < 0.95 * body;
        // The row cut into pieces, left to right: a run and every run
        // continuing it, nearest first, in the first run's type or, in a
        // piece set smaller than the row's body, as a script of the run
        // before (the `L` of a superscript `r(C_L)`, and the `)` after it).
        // A run continuing another starts after it, within a fraction of
        // an em of its end (`continues_run`), so only the next few runs
        // in x order are looked at.
        let in_type_of = |head: usize, q: usize| {
            let (h, s) = (at(members[head]), at(members[q]));
            let fs = h.font_size.max(s.font_size);
            // Or a prime mark, set smaller on the head's baseline beside
            // its letter (`i′` of `σ(i′)`). Only the prime glyphs
            // (U+2032 to U+2037, U+2057): any other smaller run there is
            // a script of its own, as the `1` after a superscript `−`.
            let is_prime = |t: &str| {
                let t = t.trim();
                !t.is_empty()
                    && t.chars()
                        .all(|c| matches!(c, '\u{2032}'..='\u{2037}' | '\u{2057}'))
            };
            let primed = is_prime(&s.text)
                && s.font_size < h.font_size
                && s.font_size >= SCRIPT_MIN_SIZE_RATIO * h.font_size;
            ((h.font_size - s.font_size).abs() <= 0.1 * fs || primed) && {
                let (hy, sy) = y_pair(h, s);
                (hy - sy).abs() <= 0.2 * fs
            }
        };
        let mut assigned = vec![false; n];
        // Each piece: its runs (as positions in `members`) and x extent.
        let mut pieces: Vec<(Vec<usize>, f32, f32)> = Vec::new();
        for k in 0..n {
            if assigned[k] {
                continue;
            }
            assigned[k] = true;
            let mut piece = vec![k];
            let mut last = k;
            loop {
                let reach = at(members[last]).bbox.x + at(members[last]).bbox.width + 0.15 * body;
                let next = (last + 1..n)
                    .take(STACK_SCAN_RUNS)
                    .take_while(|&q| at(members[q]).bbox.x <= reach)
                    .inspect(|_| {
                        #[cfg(test)]
                        stack_probe::add(1);
                    })
                    .filter(|&q| {
                        !assigned[q]
                            && continues_run(at(members[last]), at(members[q]))
                            && (in_type_of(k, q)
                                || (small(k) && is_script_of(at(members[q]), at(members[last]))))
                    })
                    .min_by(|&a, &b| safe_float_cmp(at(members[a]).bbox.x, at(members[b]).bbox.x));
                let Some(next) = next else { break };
                assigned[next] = true;
                piece.push(next);
                last = next;
            }
            let (l, r) = piece
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(l, r), &q| {
                    let s = at(members[q]);
                    (l.min(s.bbox.x), r.max(s.bbox.x + s.bbox.width))
                });
            pieces.push((piece, l, r));
        }
        // Pairs of pieces that share some width, by a sweep in order of
        // their left edges; each piece is paired with a bounded number of
        // the pieces that start inside it.
        let mut order: Vec<usize> = (0..pieces.len()).collect();
        order.sort_by(|&a, &b| safe_float_cmp(pieces[a].1, pieces[b].1).then(a.cmp(&b)));
        for (k, &a) in order.iter().enumerate() {
            for &b in order[k + 1..].iter().take(STACK_SCAN_RUNS) {
                #[cfg(test)]
                stack_probe::add(1);
                if pieces[b].1 >= pieces[a].2 {
                    break;
                }
                let (pa, pb) = (&pieces[a].0, &pieces[b].0);
                let (ha, hb) = (at(members[pa[0]]), at(members[pb[0]]));
                let (ya, yb) = y_pair(ha, hb);
                let (up, low, hu, hl) = if ya > yb {
                    (pa, pb, ha, hb)
                } else {
                    (pb, pa, hb, ha)
                };
                // Both pieces are set smaller than the line: a large
                // operator under its limit is read where it stands (the
                // limit `M−¹` over a `Σ`, moved ahead of it, broke the
                // display line at the operator).
                if !small(up[0]) || !small(low[0]) {
                    continue;
                }
                // An upper piece that is a script of a run of the lower one
                // is that run's script, not its partner in a stack: the
                // `(0)` of `Q⁽⁰⁾` in a subscript `Q⁽⁰⁾_w`, the `ν` of a limit
                // `B^ν_{h,α}`. Read before its base, it read `(0) Q`.
                if low.iter().any(|&q| is_script_of(hu, at(members[q]))) {
                    continue;
                }
                // So is a lower piece that is a script of a run of the
                // upper one: the `₁` of `t^n_1` inside a subscript
                // `(t^n_1, t^m_2)`. Moved after the whole subscript, it
                // was read past the run it is set under.
                if up.iter().any(|&q| is_script_of(hl, at(members[q]))) {
                    continue;
                }
                // One over the other, a tenth of an em to an em and a
                // quarter apart: an inline fraction's numerator stands
                // just over an em of its size above its denominator. A
                // superscript and a subscript of one base both begin where
                // the base's advance ends (§9.4.4), at one x, and may stand
                // further apart, up to the line's own em (`1/2` over
                // `L2(Ω)` after `⟨u,u⟩`).
                let dy = {
                    let (yu, yl) = y_pair(hu, hl);
                    yu - yl
                };
                let one_base = (hu.bbox.x - hl.bbox.x).abs() <= 0.5 && dy <= body;
                if dy < 0.1 * hu.font_size.min(hl.font_size)
                    || (dy > 1.25 * hu.font_size.max(hl.font_size) && !one_base)
                {
                    continue;
                }
                // Read by left edge (the higher first at one x), the two
                // pieces interleave: one, the other, the first again. Both
                // are in x order already, so they are merged, not sorted.
                let (mut i, mut j, mut turns, mut side) = (0, 0, 0usize, None);
                while i < up.len() || j < low.len() {
                    #[cfg(test)]
                    stack_probe::add(1);
                    let take_up = j >= low.len()
                        || (i < up.len()
                            && at(members[up[i]]).bbox.x <= at(members[low[j]]).bbox.x);
                    if side.is_some_and(|s| s != take_up) {
                        turns += 1;
                    }
                    side = Some(take_up);
                    if take_up {
                        i += 1;
                    } else {
                        j += 1;
                    }
                }
                if turns < 2 {
                    continue;
                }
                let end = at(members[*up.last().expect("a piece holds its first run")]);
                let end_x = end.bbox.x + end.bbox.width;
                let step = (0.25 * end.bbox.width).min(0.05) / (low.len() + 1) as f32;
                for (m, &q) in low.iter().enumerate() {
                    let p = members[q];
                    if at(p).bbox.x < end_x {
                        keys[p] = keys[p].max(end.bbox.x + step * (m + 1) as f32);
                    }
                }
            }
        }
    }

    // A run drawn over a line's words, off the line's baseline — a link or
    // a stamp set at another baseline, over a fair part of the line's runs —
    // is no word of the line. It may stand in a row of its own, but in the
    // row band the sorters read as one line it was read by its left edge
    // between the words it covers (`word //link word`). It is read after the
    // words it covers and the words joined to them, before the next stretch
    // of the band (a second column's line). A glyph advances along its own
    // line (§9.4.4); one drawn over another line is not on it. Left alone:
    // runs set smaller than the line (scripts, a stack's pieces, tested
    // above), runs of accents only, and a run no wider than an em (one
    // glyph, a mark over a letter).
    let mut by_band: std::collections::BTreeMap<i32, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (pos, &i) in indices.iter().enumerate() {
        if pos < rows.len() && rows[pos].is_finite() && usable(i) {
            by_band
                .entry((rows[pos] / ROW_BAND_TOLERANCE_PT).round() as i32)
                .or_default()
                .push(pos);
        }
    }
    let accents_only = |s: &crate::model::TextSpan| {
        let t = s.text.trim();
        !t.is_empty()
            && t.chars().all(|c| {
                unicode_normalization::char::is_combining_mark(c)
                    || crate::extractors::separate_accents::combining_form(c, false).is_some()
            })
    };
    for members in by_band.values_mut() {
        if members.len() < 2 || members.len() > STACK_ROW_MAX_RUNS {
            continue;
        }
        let at = |p: usize| &all_spans[indices[p]];
        members.sort_by(|&a, &b| safe_float_cmp(at(a).bbox.x, at(b).bbox.x).then(a.cmp(&b)));
        let body = members
            .iter()
            .map(|&p| at(p).font_size)
            .fold(0.0f32, f32::max);
        // The line's level: the baseline most of the band's runs share,
        // within a tenth of the line's em (a long link may be the band's
        // widest run, never its most common baseline).
        let tol = 0.1 * body;
        let mut ys: Vec<f32> = members.iter().map(|&p| at(p).bbox.y).collect();
        ys.sort_by(|a, b| safe_float_cmp(*a, *b));
        let (mut most, mut row_y, mut lo) = (0usize, ys[0], 0usize);
        for hi in 0..ys.len() {
            while ys[hi] - ys[lo] > tol {
                lo += 1;
            }
            if hi + 1 - lo > most {
                most = hi + 1 - lo;
                row_y = 0.5 * (ys[lo] + ys[hi]);
            }
        }
        let n = members.len();
        let on_line = |o: &crate::model::TextSpan| (o.bbox.y - row_y).abs() <= tol;
        for k in 0..n {
            let s = at(members[k]);
            let off = (s.bbox.y - row_y).abs();
            if s.font_size < 0.95 * body
                || off < 0.1 * s.font_size
                || accents_only(s)
                || s.bbox.width <= s.font_size
            {
                continue;
            }
            let (s0, s1) = (s.bbox.x, s.bbox.x + s.bbox.width);
            let (t0, t1) = (s.bbox.y, s.bbox.y + s.bbox.height);
            // The line's runs it covers, in x order around it: those before
            // it reach into it, those after it start inside it.
            let covers = |q: usize| {
                let o = at(members[q]);
                let wide = s1.min(o.bbox.x + o.bbox.width) - s0.max(o.bbox.x);
                let tall = t1.min(o.bbox.y + o.bbox.height) - t0.max(o.bbox.y);
                (q != k && on_line(o) && !accents_only(o) && wide > 0.0 && tall > 0.0)
                    .then_some((wide * tall, o.bbox.x + o.bbox.width))
            };
            let before = (0..k)
                .rev()
                .take(STACK_SCAN_RUNS)
                .filter_map(|q| covers(q).map(|c| (q, c)));
            let after = (k + 1..n)
                .take(STACK_SCAN_RUNS)
                .take_while(|&q| at(members[q]).bbox.x < s1)
                .filter_map(|q| covers(q).map(|c| (q, c)));
            let (mut area, mut last, mut end) = (0.0f32, None, f32::NEG_INFINITY);
            for (q, (a, right)) in before.chain(after) {
                #[cfg(test)]
                stack_probe::add(1);
                area += a;
                if right > end {
                    (last, end) = (Some(q), right);
                }
            }
            let Some(last) = last else { continue };
            if area < 0.25 * s.bbox.width * s.bbox.height {
                continue;
            }
            // The covered words and the words joined to them: runs of the
            // line that start within an em of the stretch's end.
            for q in (last + 1..n).take(STACK_SCAN_RUNS) {
                #[cfg(test)]
                stack_probe::add(1);
                let o = at(members[q]);
                if q == k || !on_line(o) {
                    continue;
                }
                if o.bbox.x > end + s.font_size {
                    break;
                }
                end = end.max(o.bbox.x + o.bbox.width);
            }
            keys[members[k]] = end + 0.01;
        }
    }
    keys
}

/// The most runs a row may hold for `reading_x_in_rows` to look for
/// stacks on it. A printed line holds a few hundred runs at most, even
/// set one glyph per run; past this the row is a table's or a hostile
/// page's, and its runs keep their left edges.
pub const STACK_ROW_MAX_RUNS: usize = 4096;

/// How many runs ahead, in x order, `reading_x_in_rows` looks for the
/// run continuing a piece, and how many pieces starting inside a piece it
/// pairs it with. A run continues another within a fraction of an em of
/// its end, where a line sets a handful of runs; this keeps the pass
/// linear in the row however many runs are drawn at one place.
pub const STACK_SCAN_RUNS: usize = 32;

/// Work counter for the stack-order tests: the runs and piece pairs
/// `reading_x_in_rows` looks at.
#[cfg(test)]
mod stack_probe {
    use std::cell::Cell;
    thread_local! {
        static SEEN: Cell<usize> = const { Cell::new(0) };
    }
    pub(super) fn add(n: usize) {
        SEEN.with(|c| c.set(c.get() + n));
    }
    pub(super) fn take() -> usize {
        SEEN.with(|c| c.replace(0))
    }
}

/// Total-order wrapper over `f32` for use as a sort key. For finite values
/// `total_cmp` is identical to `safe_float_cmp` / `partial_cmp`.
#[cfg(test)]
mod tests {
    fn sized_at(text: &str, x: f32, w: f32, y: f32, size: f32) -> crate::model::TextSpan {
        crate::model::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, y, w, size),
            font_size: size,
            ..Default::default()
        }
    }

    /// The pieces of a raised run, the first ones moved onto the line (their
    /// drawn baseline kept in `snap_shift`) and the last left where it was
    /// drawn: the last continues the one before as drawn and shares its row,
    /// and the run under them keeps its own.
    #[test]
    fn test_the_rest_of_a_raised_run_goes_to_the_row_of_its_moved_pieces() {
        let mut p1 = sized_at("ab", 120.0, 8.0, 500.0, 7.0);
        p1.snap_shift = 4.0;
        let mut p2 = sized_at("c", 128.0, 4.0, 500.0, 7.0);
        p2.snap_shift = 4.0;
        let spans = vec![
            sized_at("the line", 70.0, 40.0, 500.0, 10.0),
            sized_at("x", 112.0, 4.0, 500.0, 10.0),
            p1,
            p2,
            sized_at("de", 132.0, 8.0, 504.0, 7.0),
            sized_at("fg", 120.0, 14.0, 496.0, 7.0),
            sized_at("goes on", 145.0, 30.0, 500.0, 10.0),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let (rows, seeds) = snap_rows(&spans, &idx);
        assert_eq!(seeds[4], seeds[2], "the last piece is left on a row of its own: {rows:?}");
        assert_ne!(seeds[5], seeds[2], "the run under them joined the line: {rows:?}");
    }

    /// A radical sign raised over its radicand on the line below, drawn
    /// from where the line's `/` ends to where its `2` begins, nearer the
    /// line above by its baseline: it is read on the line its pen went
    /// through.
    #[test]
    fn test_a_glyph_between_two_pieces_of_a_line_is_on_that_line() {
        let spans = vec![
            sized_at("assemble the rows from the single parts", 316.69, 245.4, 154.12, 9.96),
            sized_at("\u{221a}", 312.97, 8.30, 150.41, 9.96),
            sized_at("of parts. We set out a method to", 54.0, 261.19, 154.12, 9.96),
            sized_at(")", 302.46, 3.87, 142.17, 9.96),
            sized_at("/", 307.99, 4.98, 142.17, 9.96),
            sized_at("2 (up to the small terms) is made by", 321.27, 240.82, 142.17, 9.96),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(rows[1], rows[4], "the sign is on the line below: {rows:?}");
        assert_ne!(rows[1], rows[0], "{rows:?}");
        // A glyph meeting only one piece's end stays where its baseline is.
        let lone = vec![
            sized_at("assemble the rows from the single parts", 316.69, 245.4, 154.12, 9.96),
            sized_at("\u{221a}", 312.97, 8.30, 150.41, 9.96),
            sized_at("/", 307.99, 4.98, 142.17, 9.96),
            sized_at("2 (up to the small terms) is made by", 340.0, 200.0, 142.17, 9.96),
        ];
        let idx: Vec<usize> = (0..lone.len()).collect();
        let rows = snap_baselines_to_rows(&lone, &idx);
        assert_ne!(rows[1], rows[2], "{rows:?}");
    }

    /// A glyph whose edges meet two pieces of a line but which stands below
    /// it, as the next line's period or an index under a sign does, is not
    /// lifted into the line.
    #[test]
    fn test_a_glyph_below_two_pieces_of_a_line_stays_on_its_own_line() {
        let spans = vec![
            sized_at("assemble the rows from the single parts", 316.69, 245.4, 154.12, 9.96),
            sized_at(".", 312.97, 8.30, 134.0, 9.96),
            sized_at("of parts. We set out a method to", 54.0, 261.19, 154.12, 9.96),
            sized_at(")", 302.46, 3.87, 142.17, 9.96),
            sized_at("/", 307.99, 4.98, 142.17, 9.96),
            sized_at("2 (up to the small terms) is made by", 321.27, 240.82, 142.17, 9.96),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_ne!(rows[1], rows[4], "the glyph below was lifted into the line: {rows:?}");
    }

    /// A sign over smaller pieces whose edges meet its own, as a sum over
    /// its limits, stays on its line: the pieces are its limits' row.
    #[test]
    fn test_a_sign_over_its_smaller_limits_stays_on_its_line() {
        let spans = vec![
            sized_at("we write the sum of the terms as", 72.0, 150.0, 154.15, 9.96),
            sized_at("[i]q =", 226.0, 30.0, 154.15, 9.96),
            sized_at("S", 262.0, 10.52, 154.15, 9.96),
            sized_at("itqt.", 278.0, 20.0, 154.15, 9.96),
            sized_at("t", 259.0, 3.0, 146.4, 6.97),
            sized_at("in[D]", 272.52, 16.0, 146.4, 6.97),
            sized_at("and the next line of the text runs on", 72.0, 200.0, 136.0, 9.96),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(rows[2], rows[1], "the sum left its line: {rows:?}");
        assert_ne!(rows[2], rows[4], "the sum went down to its limits: {rows:?}");
    }

    /// A word of a tightly set text layer, placed word by word, whose edges
    /// meet two words of the next line by chance, was drawn with its own
    /// line, before the next line's words: it stays on its line.
    #[test]
    fn test_a_word_drawn_before_the_next_lines_pieces_stays_on_its_line() {
        let word = |text: &str, x: f32, w: f32, y: f32, seq: usize| crate::model::TextSpan {
            sequence: seq,
            ..sized_at(text, x, w, y, 6.0)
        };
        let spans = vec![
            word("Pebble", 90.2, 17.1, 501.2, 0),
            word("on", 109.0, 8.4, 501.2, 1),
            word("Harbour,", 121.8, 23.2, 501.2, 2),
            word("rests", 147.4, 15.0, 501.2, 3),
            word("by the", 106.0, 15.8, 495.4, 4),
            word("Grey", 124.0, 18.3, 495.4, 5),
            word("Shore", 145.0, 20.0, 495.4, 6),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(rows[2], rows[0], "the word stays on its line: {rows:?}");
        assert_ne!(rows[2], rows[4], "{rows:?}");
        // Drawn between the two pieces, it is on their line.
        let mut between = spans.clone();
        between[2].sequence = 5;
        between[5].sequence = 6;
        between[6].sequence = 7;
        let rows = snap_baselines_to_rows(&between, &idx);
        assert_eq!(rows[2], rows[4], "{rows:?}");
        // The two pieces drawn in the other order, the run between them in
        // the drawing as well: it is on their line just the same.
        let mut reversed = spans.clone();
        reversed[6].sequence = 4;
        reversed[2].sequence = 5;
        reversed[4].sequence = 6;
        let rows = snap_baselines_to_rows(&reversed, &idx);
        assert_eq!(rows[2], rows[4], "{rows:?}");
        // A run with no drawing order beside drawn pieces gives no evidence:
        // it is on their line, as before the drawing order was read.
        let mut unordered = spans.clone();
        unordered[2].sequence = 0;
        let rows = snap_baselines_to_rows(&unordered, &idx);
        assert_eq!(rows[2], rows[4], "{rows:?}");
    }

    /// A glyph drawn with runs of its own row meeting its edges, as each
    /// glyph of a line drawn one at a time is, stays on its row even where
    /// its edges also meet two pieces of the line under it.
    #[test]
    fn test_a_glyph_with_neighbours_on_its_row_stays_on_it() {
        let spans = vec![
            sized_at("ab", 300.0, 12.97, 150.41, 9.96),
            sized_at("c", 312.97, 8.30, 150.41, 9.96),
            sized_at("de", 321.27, 12.0, 150.41, 9.96),
            sized_at("of parts. We set out a method to", 54.0, 261.19, 154.12, 9.96),
            sized_at("/", 307.99, 4.98, 142.17, 9.96),
            sized_at("2 (up to the small terms) is made by", 321.27, 240.82, 142.17, 9.96),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_ne!(rows[1], rows[4], "a glyph of its own row was moved: {rows:?}");
    }

    /// Thousands of runs drawn on one pair of edges, on alternating
    /// baselines, are placed without comparing every pair: the pass looks
    /// at a few runs on each edge.
    #[test]
    fn test_runs_stacked_on_one_edge_are_placed_in_bounded_work() {
        let n = 6000usize;
        let mut spans = Vec::with_capacity(n);
        for k in 0..n {
            let y = if k % 2 == 0 { 700.0 } else { 693.0 };
            spans.push(sized_at("ab", 100.0 + (k % 3) as f32 * 10.0, 10.0, y, 10.0));
        }
        let idx: Vec<usize> = (0..n).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(rows.len(), n);
    }

    /// A long line of one size, drawn left to right, has one baseline and
    /// top: finding its row visits each edge once, not each run so far.
    #[test]
    fn test_a_long_row_of_one_size_visits_each_edge_once() {
        let n = 2000usize;
        let spans: Vec<crate::model::TextSpan> = (0..n)
            .map(|k| crate::model::TextSpan {
                text: "w".to_string(),
                bbox: crate::geometry::Rect::new(k as f32 * 8.0, 700.0, 6.0, 10.0),
                font_size: 10.0,
                ..Default::default()
            })
            .collect();
        let idx: Vec<usize> = (0..n).collect();
        let _ = snap_probe::take();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert!(rows.windows(2).all(|w| w[0] == w[1]), "one row");
        let visits = snap_probe::take();
        assert!(visits < n * 4, "{visits} visits for {n} runs");
    }

    /// Runs drawn over one another at one point each keep a row of their own
    /// (a line drawn over another is not one line), all at one baseline. A
    /// later run's nearest is the first of them, so the others need not be
    /// gathered: the rows gathered grow with the runs, not their square.
    #[test]
    fn test_runs_drawn_over_one_another_gather_rows_in_linear_work() {
        let gathered = |n: usize| {
            let spans: Vec<crate::model::TextSpan> = (0..n)
                .map(|k| sized_at(&format!("w{k}"), 100.0, 12.0, 400.0, 9.0))
                .collect();
            let idx: Vec<usize> = (0..n).collect();
            crate::work::reset();
            let (_, seeds) = snap_rows(&spans, &idx);
            let opened: std::collections::HashSet<usize> = seeds.iter().copied().collect();
            assert_eq!(opened.len(), n, "each run drawn over another opens a row of its own");
            crate::work::count(crate::work::Work::RowsGathered)
        };
        let (small, large) = (gathered(250), gathered(2_000));
        assert!(
            large <= 11 * small.max(1),
            "250 runs gathered {small} rows, 2,000 gathered {large}"
        );
    }

    /// The nearest-row search leaves out only rows that cannot win: on pages
    /// of runs drawn over one another at a few points, in several sizes and
    /// in sizes a thousandth of a point apart, some raised or lowered as
    /// scripts, some on lines a little apart, the rows are those of the full
    /// gathering.
    #[test]
    fn test_rows_snapped_by_the_nearest_search_are_the_full_gathering_s() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for page in 0..300 {
            let n = 20 + next(60) as usize;
            // On some pages far out, where a point is wider than the search's
            // rounding slack.
            let far = if page % 5 == 0 { 300_000.0 } else { 0.0 };
            let points: Vec<(f32, f32)> = (0..1 + next(4))
                .map(|_| (50.0 + next(8) as f32 * 30.0, far + 700.0 - next(6) as f32 * 11.0))
                .collect();
            let spans: Vec<crate::model::TextSpan> = (0..n)
                .map(|k| {
                    let (x, y) = points[next(points.len() as u64) as usize];
                    // Sizes from 6 to 30 pt (heights more than twice apart,
                    // whose distance is the baseline's alone), and sizes a
                    // thousandth apart.
                    let size = [
                        6.0,
                        9.0,
                        9.0,
                        9.0,
                        12.0,
                        9.001,
                        9.0 + next(9) as f32 * 0.001,
                        24.0,
                        30.0,
                    ][next(9) as usize];
                    // Some a tenth of an em of 9 pt off, the edge of the band
                    // a stack mate is not looked for in.
                    let shift = [0.0, 0.0, 0.0, 2.5, -2.0, 0.4, 1.0, 9.6, -3.6, 0.9, -0.9]
                        [next(11) as usize];
                    // Some on a half-point column's edge or just either side
                    // of it, where the stack-mate search's columns begin.
                    let dx = [0.0, 0.0, 0.0, 7.0, 13.0, 0.25, 0.49, 0.5, 0.51][next(9) as usize];
                    // Some narrower than 0.15 em, so their ends are in reach
                    // of a run drawn at the same point.
                    let width = [0.5, 1.5, 3.0, 6.0, 10.0, 14.0][next(6) as usize];
                    // Some one glyph long, which may be pieces of a stacked
                    // delimiter.
                    let text = if next(5) == 0 {
                        "x".to_string()
                    } else {
                        format!("r{k}")
                    };
                    let mut span = sized_at(&text, x + dx, width, y + shift, size);
                    // Some rotated, some raised by a rise.
                    span.rotation_degrees = [0.0, 0.0, 0.0, 0.0, 90.0][next(5) as usize];
                    span.text_rise = [0.0, 0.0, 0.0, 0.1][next(4) as usize];
                    // Some invisible (an OCR layer's), whose ends begin no
                    // continuation.
                    span.render_mode = [0, 0, 0, 0, 3][next(5) as usize];
                    span
                })
                .collect();
            // Some pages with a run at no number's place or an endless one.
            let mut spans = spans;
            if page % 7 == 3 {
                let k = next(n as u64) as usize;
                match next(4) {
                    0 => spans[k].bbox.x = f32::NAN,
                    1 => spans[k].bbox.y = f32::NAN,
                    2 => spans[k].bbox.y = f32::INFINITY,
                    _ => spans[k].bbox.height = f32::NAN,
                }
            }
            let idx: Vec<usize> = (0..n).collect();
            let with = snap_rows_impl(&spans, &idx, None);
            // The snapping as it was: every row in reach gathered, every run
            // near a baseline walked.
            FULL_GATHERING.with(|c| c.set(true));
            LINEAR_BASELINE_WALKS.with(|c| c.set(true));
            KEEP_EVERY_END.with(|c| c.set(true));
            let without = snap_rows_impl(&spans, &idx, None);
            FULL_GATHERING.with(|c| c.set(false));
            LINEAR_BASELINE_WALKS.with(|c| c.set(false));
            KEEP_EVERY_END.with(|c| c.set(false));
            // Compared as printed: a row's baseline may be no number, which
            // equals nothing.
            assert_eq!(format!("{with:?}"), format!("{without:?}"), "page {page}: the rows differ");
        }
    }

    /// Runs drawn over one another in two sizes, the larger first, and in
    /// sizes that drift by a thousandth of a point from run to run: each
    /// still opens a row of its own at one point, and the rows gathered for
    /// them grow with the runs, not their square.
    #[test]
    fn test_runs_drawn_over_one_another_in_several_sizes_gather_rows_in_linear_work() {
        let gathered = |n: usize, size_of: &dyn Fn(usize) -> f32| {
            let spans: Vec<crate::model::TextSpan> = (0..n)
                .map(|k| sized_at(&format!("w{k}"), 100.0, 12.0, 400.0, size_of(k)))
                .collect();
            let idx: Vec<usize> = (0..n).collect();
            crate::work::reset();
            let (_, seeds) = snap_rows(&spans, &idx);
            let opened: std::collections::HashSet<usize> = seeds.iter().copied().collect();
            assert_eq!(opened.len(), n, "each run drawn over another opens a row of its own");
            crate::work::count(crate::work::Work::RowsGathered)
        };
        // Two runs in three of the larger size, so that size is the modal
        // one and its rows are laid down first.
        let two_sizes = |k: usize| if k.is_multiple_of(3) { 9.0 } else { 12.0f32 };
        let drifting = |k: usize| 9.0f32 + k as f32 * 0.001;
        for (name, size_of) in [
            ("two sizes", &two_sizes as &dyn Fn(usize) -> f32),
            ("drifting", &drifting),
        ] {
            let (small, large) = (gathered(250, size_of), gathered(2_000, size_of));
            assert!(
                large <= 11 * small.max(1),
                "{name}: 250 runs gathered {small} rows, 2,000 gathered {large}"
            );
        }
    }

    /// Narrow runs drawn at one point in sizes a thousandth of a point
    /// apart overlap too little to keep apart, so they join one row whose
    /// entries at their common baseline grow with every run; reading them
    /// for each later run made the search quadratic. The row is the
    /// nearest at that baseline, so its other entries are not read.
    #[test]
    fn test_narrow_runs_joining_one_row_at_one_point_are_placed_in_linear_work() {
        let gathered = |n: usize| {
            let spans: Vec<crate::model::TextSpan> = (0..n)
                .map(|k| sized_at(&format!("w{k}"), 100.0, 1.5, 400.0, 6.0 + k as f32 * 0.001))
                .collect();
            let idx: Vec<usize> = (0..n).collect();
            crate::work::reset();
            let (_, seeds) = snap_rows(&spans, &idx);
            let opened: std::collections::HashSet<usize> = seeds.iter().copied().collect();
            assert_eq!(opened.len(), 1, "the runs join one row");
            crate::work::count(crate::work::Work::RowsGathered)
        };
        let (small, large) = (gathered(250), gathered(2_000));
        assert!(large <= 11 * small.max(1), "250 runs read {small} entries, 2,000 read {large}");
    }

    /// Runs narrower than 0.15 em drawn at one point end within the reach
    /// of the end lookup from the point, so every later run read every
    /// earlier run's end: whether each opens a row of its own (3 pt wide at
    /// 24 pt, past the overlap a row keeps apart) or all join one (0.5 pt
    /// at 6 pt), the entries read grow with the runs, not their square.
    #[test]
    fn test_narrow_runs_stacked_at_one_point_read_ends_in_linear_work() {
        let read = |n: usize, width: f32, size: f32| {
            let spans: Vec<crate::model::TextSpan> = (0..n)
                .map(|k| sized_at(&format!("w{k}"), 100.0, width, 400.0, size))
                .collect();
            let idx: Vec<usize> = (0..n).collect();
            crate::work::reset();
            let _ = snap_rows(&spans, &idx);
            crate::work::count(crate::work::Work::RowsGathered)
                + crate::work::count(crate::work::Work::SnapMembers)
        };
        for (name, width, size) in [("own rows", 3.0, 24.0), ("one row", 0.5, 6.0)] {
            let (small, large) = (read(250, width, size), read(2_000, width, size));
            assert!(
                large <= 11 * small.max(1),
                "{name}: 250 runs read {small}, 2,000 read {large}"
            );
        }
    }

    /// Pairs stacked at one point, a narrow base and a smaller run beginning
    /// at its end, raised past the row tolerance as a script is. With as many
    /// runs of each size the smaller is the modal one and its runs are laid
    /// down first, so no base's end is read for them: a run's end is read
    /// only for a later run smaller than its size group's largest. The ends
    /// read grow with the pairs, not their square. (Laid down the other way
    /// round, bases first, every script reads every base's end.)
    #[test]
    fn test_scripts_beyond_the_tolerance_over_stacked_narrow_bases_read_ends_in_linear_work() {
        let read = |pairs: usize| {
            let mut spans: Vec<crate::model::TextSpan> = Vec::new();
            for k in 0..pairs {
                spans.push(sized_at(&format!("b{k}"), 100.0, 1.5, 400.0, 24.0));
                spans.push(sized_at(&format!("s{k}"), 101.5, 1.0, 409.6, 14.0));
            }
            let idx: Vec<usize> = (0..spans.len()).collect();
            crate::work::reset();
            let _ = snap_rows(&spans, &idx);
            crate::work::count(crate::work::Work::RowsGathered)
                + crate::work::count(crate::work::Work::SnapMembers)
        };
        let (small, large) = (read(250), read(2_000));
        assert!(large <= 11 * small.max(1), "250 pairs read {small}, 2,000 read {large}");
    }

    /// Narrow runs of two sizes stacked at one point, the larger size laid
    /// down first (it is the modal one): the bases, no wider than the
    /// overlap a space test needs, join one row, and each smaller run
    /// beginning at their end is read against that row. Every placed base
    /// entered its own end, so each smaller run read every base's end and
    /// every run on its baseline. The work grows with the runs, not their
    /// square; and the same with bases 3 pt wide, each a row of its own.
    #[test]
    fn test_narrow_runs_of_two_sizes_stacked_at_one_point_are_snapped_in_linear_work() {
        for (name, width, script_x) in [("narrow", 1.5f32, 101.5f32), ("3 pt", 3.0, 103.0)] {
            let read = |bases: usize| {
                let mut spans: Vec<crate::model::TextSpan> = Vec::new();
                for k in 0..bases {
                    spans.push(sized_at(&format!("b{k}"), 100.0, width, 400.0, 24.0));
                }
                for k in 0..bases / 2 {
                    spans.push(sized_at(&format!("s{k}"), script_x, 1.0, 409.6, 14.0));
                }
                let idx: Vec<usize> = (0..spans.len()).collect();
                crate::work::reset();
                let rows = snap_rows(&spans, &idx);
                let work = crate::work::count(crate::work::Work::RowsGathered)
                    + crate::work::count(crate::work::Work::SnapMembers)
                    + crate::work::count(crate::work::Work::BaselineNeighbours);
                (rows, work)
            };
            let (rows_small, small) = read(250);
            let (rows_large, large) = read(2_000);
            assert_eq!(rows_small.0.len(), 375);
            assert_eq!(rows_large.0.len(), 3_000);
            assert!(
                large <= 11 * small.max(1),
                "{name}: 250 bases cost {small}, 2,000 cost {large}"
            );
        }
    }

    /// A page of invisible text (an OCR layer, `Tr` 3) begins no
    /// continuation, so no row is ever looked for by a run's end in full:
    /// the full end index is never filled.
    #[test]
    fn test_a_page_of_invisible_runs_fills_no_full_end_index() {
        let spans: Vec<crate::model::TextSpan> = (0..400)
            .map(|k| {
                let mut s = sized_at(
                    &format!("w{k}"),
                    72.0 + (k % 8) as f32 * 60.0,
                    40.0,
                    700.0 - (k / 8) as f32 * 12.0,
                    10.0,
                );
                s.render_mode = 3;
                s
            })
            .collect();
        let idx: Vec<usize> = (0..spans.len()).collect();
        crate::work::reset();
        let rows = snap_rows(&spans, &idx);
        assert_eq!(rows.0.len(), spans.len(), "every run gets a row");
        assert_eq!(
            crate::work::count(crate::work::Work::EndEntries),
            0,
            "run ends entered in a full end index nothing reads"
        );
    }

    /// Lines of runs set side by side: the nearest row of each run is
    /// found by reading the sets by baseline and top outward from its edges,
    /// each set and direction sought once, not once more for every value read.
    #[test]
    fn test_the_nearest_row_is_found_seeking_each_set_once_per_direction() {
        let mut spans: Vec<crate::model::TextSpan> = Vec::new();
        for line in 0..60 {
            for k in 0..5 {
                spans.push(sized_at(
                    &format!("w{line}x{k}"),
                    72.0 + 60.0 * k as f32,
                    40.0,
                    700.0 - 11.0 * line as f32,
                    10.0,
                ));
            }
        }
        let idx: Vec<usize> = (0..spans.len()).collect();
        crate::work::reset();
        let _ = snap_rows(&spans, &idx);
        let seeks = crate::work::count(crate::work::Work::RowSeeks);
        assert!(
            seeks <= 4 * spans.len(),
            "{seeks} seeks for {} runs: more than one per set and direction",
            spans.len()
        );
    }

    /// Lines of words in one size, one-glyph words among them: no run is a
    /// script of another, so the indexes kept for scripts (the runs by
    /// baseline, the one-glyph runs by column) are never read and never
    /// built.
    #[test]
    fn test_a_page_without_scripts_builds_no_script_index() {
        let mut spans: Vec<crate::model::TextSpan> = Vec::new();
        for line in 0..40 {
            for k in 0..6 {
                let text = if k == 2 {
                    "a".to_string()
                } else {
                    format!("w{line}x{k}")
                };
                spans.push(sized_at(
                    &text,
                    72.0 + 70.0 * k as f32,
                    40.0,
                    700.0 - 14.0 * line as f32,
                    10.0,
                ));
            }
        }
        let idx: Vec<usize> = (0..spans.len()).collect();
        crate::work::reset();
        let _ = snap_rows(&spans, &idx);
        assert_eq!(
            crate::work::count(crate::work::Work::SnapIndexEntries),
            0,
            "runs entered in script indexes on a page without scripts"
        );
    }

    /// A column of one-glyph runs of one font at one x: the pieces of a
    /// stacked delimiter are found with work that grows with the pieces,
    /// not their square, whether the pieces touch (each one a piece) or are
    /// drawn over one another (none).
    #[test]
    fn test_the_pieces_of_a_tall_column_of_one_glyph_runs_are_found_in_linear_work() {
        for (name, pitch) in [("touching", 9.0f32), ("overprinted", 0.0)] {
            let read = |pieces: usize| {
                let spans: Vec<crate::model::TextSpan> = (0..pieces)
                    .map(|k| sized_at("x", 100.0, 5.0, 700.0 - pitch * k as f32, 10.0))
                    .collect();
                let idx: Vec<usize> = (0..spans.len()).collect();
                crate::work::reset();
                let _ = snap_rows(&spans, &idx);
                crate::work::count(crate::work::Work::StackedPieceComparisons)
            };
            let (small, large) = (read(250), read(2_000));
            assert!(
                large <= 11 * small.max(1),
                "{name}: 250 pieces compared {small}, 2,000 compared {large}"
            );
        }
    }

    /// A run of the row's size, starting past everything on the row, is no
    /// script of any member and overlaps none: nothing needs comparing.
    #[test]
    fn test_runs_drawn_left_to_right_are_not_compared_with_their_row() {
        let n = 500usize;
        let spans: Vec<crate::model::TextSpan> = (0..n)
            .map(|k| crate::model::TextSpan {
                text: "word".to_string(),
                bbox: crate::geometry::Rect::new(k as f32 * 30.0, 700.0, 25.0, 10.0),
                font_size: 10.0,
                ..Default::default()
            })
            .collect();
        let idx: Vec<usize> = (0..n).collect();
        let _ = snap_probe::take_member_walks();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert!(rows.windows(2).all(|w| w[0] == w[1]), "one row");
        assert_eq!(snap_probe::take_member_walks(), 0);
    }

    /// A smaller run overlapping earlier ones on the row, a script above
    /// its base and runs set back are still judged as they were.
    #[test]
    fn test_a_script_and_an_overlap_are_still_found_on_a_row() {
        let run = |text: &str, x: f32, y: f32, width: f32, size: f32| crate::model::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, y, width, size),
            font_size: size,
            ..Default::default()
        };
        let spans = vec![
            run("base", 72.0, 700.0, 40.0, 10.0),
            run("2", 112.0, 703.0, 4.0, 7.0),
            run("next", 117.0, 700.0, 30.0, 10.0),
            run("overprinted", 72.0, 700.2, 40.0, 10.0),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let _ = snap_probe::take_member_walks();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(rows[0], rows[1], "the script joins its base's row");
        assert_eq!(rows[0], rows[2], "the rest of the line joins it");
        assert_ne!(rows[0], rows[3], "a run over the same space keeps its own row");
        assert!(snap_probe::take_member_walks() > 0, "those were compared");
    }

    /// A run is blank exactly when trimming it leaves nothing, for every
    /// character, alone and beside a letter.
    #[test]
    fn test_a_blank_run_is_what_trimming_empties() {
        assert!(is_blank(""));
        for c in (0..=0x10FFFFu32).filter_map(char::from_u32) {
            let alone = c.to_string();
            assert_eq!(is_blank(&alone), alone.trim().is_empty(), "{c:?}");
            let beside = format!("{c}x{c}");
            assert_eq!(is_blank(&beside), beside.trim().is_empty(), "{c:?}");
        }
    }

    /// Two overlapping runs ask whether they are stacked: a question about
    /// the pair, not one to answer by walking every run of the set.
    #[test]
    fn test_overlapping_runs_are_compared_as_a_pair_without_walking_the_set() {
        let spans: Vec<crate::model::TextSpan> = (0..60)
            .map(|k| {
                let x = 72.0 + 20.0 * k as f32;
                crate::model::TextSpan {
                    text: "overlaps".to_string(),
                    bbox: crate::geometry::Rect::new(x, 700.0, 40.0, 10.0),
                    font_size: 10.0,
                    ..Default::default()
                }
            })
            .collect();
        let idx: Vec<usize> = (0..spans.len()).collect();
        let _ = snap_probe::take_run_walks();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(rows.len(), 60);
        assert_eq!(snap_probe::take_run_walks(), 0);
    }

    /// The memo's key walks each run's fields once per question: both of its
    /// seeded hashes are fed from one walk. It walked them once per seed,
    /// formatting six fields each time, on every snap an XY-cut asks for.
    #[test]
    fn test_the_row_memo_walks_each_run_once_to_key_a_question() {
        let n = 300usize;
        let spans: Vec<crate::model::TextSpan> = (0..n)
            .map(|k| {
                sized_at(
                    &format!("w{k}"),
                    (k % 30) as f32 * 20.0,
                    15.0,
                    700.0 - (k / 30) as f32 * 12.0,
                    10.0,
                )
            })
            .collect();
        let idx: Vec<usize> = (0..n).collect();
        let _scope = page_row_scope();
        crate::work::reset();
        let _ = snap_rows(&spans, &idx);
        let walks = crate::work::count(crate::work::Work::MemoRunWalks);
        assert!(walks > 0, "the question is keyed");
        assert!(walks <= n, "{walks} walks of {n} runs to key one question");
    }

    /// Inside one row memo, questions about the whole page and then about
    /// each half of it walk each run once to key them all: a run's digest is
    /// worked out once for the scope, not once by every question it is in.
    #[test]
    fn test_overlapping_row_questions_in_one_memo_walk_each_run_once() {
        let n = 200usize;
        let spans: Vec<crate::model::TextSpan> = (0..n)
            .map(|k| {
                sized_at(
                    &format!("w{k}"),
                    (k % 20) as f32 * 25.0,
                    15.0,
                    700.0 - (k / 20) as f32 * 12.0,
                    10.0,
                )
            })
            .collect();
        let all: Vec<usize> = (0..n).collect();
        let (first, second) = all.split_at(n / 2);
        crate::work::reset();
        crate::utils::with_row_memo(&spans, || {
            let _ = snap_rows(&spans, &all);
            let _ = snap_rows(&spans, first);
            let _ = snap_rows(&spans, second);
        });
        let walks = crate::work::count(crate::work::Work::MemoRunWalks);
        assert!(walks <= n, "{walks} run walks to key three questions over {n} runs");
    }

    /// Inside one row memo a set asked about again is answered with the
    /// rows found for it, which are the rows a fresh snap finds, and a
    /// slice of the same length elsewhere is snapped on its own.
    #[test]
    fn test_rows_asked_again_in_a_memo_equal_a_fresh_snap() {
        let spans = vec![
            sized_at("first", 72.0, 30.0, 700.0, 10.0),
            sized_at("line", 104.0, 20.0, 700.4, 10.0),
            sized_at("second", 72.0, 36.0, 686.0, 10.0),
            sized_at("line", 110.0, 20.0, 686.0, 10.0),
        ];
        let other: Vec<crate::model::TextSpan> = spans
            .iter()
            .map(|s| {
                let mut s = s.clone();
                s.bbox.y -= 100.0;
                s
            })
            .collect();
        let all: Vec<usize> = (0..spans.len()).collect();
        let part = vec![0, 2];
        let fresh_all = snap_rows(&spans, &all);
        let fresh_part = snap_rows(&spans, &part);
        let fresh_other = snap_rows(&other, &all);
        let _ = snap_probe::take_snapped();
        let (a, b, again, o) = with_row_memo(&spans, || {
            (
                snap_rows(&spans, &all),
                snap_rows(&spans, &part),
                snap_rows(&spans, &all),
                snap_rows(&other, &all),
            )
        });
        assert_eq!(a, fresh_all);
        assert_eq!(b, fresh_part);
        assert_eq!(again, fresh_all);
        assert_eq!(o, fresh_other);
        assert_eq!(snap_probe::take_snapped(), vec![4, 2, 4], "sets snapped");
    }

    /// The same runs asked about again from another copy of the page (a pass
    /// that holds its own clone of the spans) are not snapped again: the
    /// kept rows are found by the runs and the question, not by where the
    /// slice stands in memory. Keyed by address, every copy missed, and an
    /// OCR page snapped the same sets once per pass.
    #[test]
    fn test_the_same_runs_asked_about_from_a_copy_are_snapped_once() {
        let spans: Vec<crate::model::TextSpan> = (0..6)
            .map(|i| {
                run(10.0 + 30.0 * (i % 3) as f32, 25.0, 700.0 - 14.0 * (i / 3) as f32, 10.0, "word")
            })
            .collect();
        let copy = spans.clone();
        let all: Vec<usize> = (0..spans.len()).collect();
        let fresh = snap_rows(&spans, &all);
        let _ = snap_probe::take_snapped();
        let (first, again) =
            with_row_memo(&spans, || (snap_rows(&spans, &all), snap_rows(&copy, &all)));
        assert_eq!(first, fresh);
        assert_eq!(again, fresh, "the copy's rows are the page's rows");
        assert_eq!(snap_probe::take_snapped(), vec![6], "the set is snapped once");
    }

    /// A wide accent, a few ems across and drawn before the letters under
    /// it, is a mark on their space: the letters join the line's row.
    #[test]
    fn test_letters_under_a_wide_accent_join_their_row() {
        let spans = vec![
            sized_at("with the pair in (", 126.7, 132.2, 665.46, 9.96),
            sized_at("^", 262.32, 23.22, 668.34, 9.96),
            sized_at(")", 284.64, 3.32, 665.46, 9.96),
            sized_at("Q", 259.44, 7.19, 665.46, 9.96),
            sized_at("(", 273.24, 3.32, 665.46, 9.96),
            sized_at("Z", 277.08, 5.54, 665.46, 9.96),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let (_, seeds) = snap_rows(&spans, &idx);
        for k in 2..spans.len() {
            let what = &spans[k].text;
            assert_eq!(seeds[k], seeds[0], "{what:?} is on its line's row: {seeds:?}");
        }
    }

    use super::*;
    use std::cmp::Ordering;

    /// The quickselect medians agree with the sort they replace on every
    /// length and on ties, NaNs and negative values.
    #[test]
    fn test_medians_match_the_sorted_definition() {
        let mut seed = 0x9E37_79B9u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for len in 1..40usize {
            for _ in 0..20 {
                let values: Vec<f32> = (0..len)
                    .map(|_| match next() % 7 {
                        0 => f32::NAN,
                        1 => 0.0,
                        2 => -((next() % 5) as f32),
                        _ => (next() % 9) as f32 * 0.5,
                    })
                    .collect();
                let mut sorted = values.clone();
                sorted.sort_by(|a, b| safe_float_cmp(*a, *b));
                let mid = len / 2;
                let expect_upper = sorted[mid];
                let expect_interp = if len % 2 == 0 {
                    (sorted[mid - 1] + sorted[mid]) / 2.0
                } else {
                    sorted[mid]
                };
                let mut v = values.clone();
                let got_upper = median_upper(&mut v);
                let mut v = values.clone();
                let got_interp = median_interpolated(&mut v);
                // Elements the comparator calls equal (0.0 and -0.0) may
                // land at `mid` in either order; both answers are the
                // same number.
                let same = |a: f32, b: f32| a == b || (a.is_nan() && b.is_nan());
                assert!(same(got_upper, expect_upper), "{values:?}: {got_upper} vs {expect_upper}");
                assert!(
                    same(got_interp, expect_interp),
                    "{values:?}: {got_interp} vs {expect_interp}"
                );
            }
        }
    }

    /// Build a span at an explicit baseline/height for the row-snapping
    /// tests below.
    fn row_span(y: f32, height: f32, text: &str) -> crate::model::TextSpan {
        row_span_at(0.0, y, height, text)
    }

    /// As [`row_span`], at an explicit left edge — for cases where the
    /// horizontal extents matter and must not overlap.
    fn row_span_at(x: f32, y: f32, height: f32, text: &str) -> crate::model::TextSpan {
        crate::model::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, y, 10.0, height),
            font_size: height,
            ..Default::default()
        }
    }

    /// An accent drawn over a letter before the letter, and before the rest
    /// of its line, seeds the line's row; the letter it overlaps still
    /// joins that row, the accent being the run set off the row's common
    /// baseline.
    #[test]
    fn test_a_letter_under_an_accent_drawn_first_joins_its_row() {
        let at = |text: &str, x: f32, w: f32, y: f32| crate::model::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, y, w, 10.0),
            font_size: 10.0,
            ..Default::default()
        };
        let spans = vec![
            at("~", 250.0, 5.8, 702.7),
            at("elements that are good for", 72.0, 175.0, 700.0),
            at("f", 250.0, 2.8, 700.0),
            at(".", 256.0, 2.8, 700.0),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(rows[2], rows[1], "the letter is on its line's row: {rows:?}");
    }

    /// A raised digit after a name whose box runs a few points past its
    /// last letter does not keep the name off the line: the digit is a
    /// script at the run's end, not a run drawn over it.
    #[test]
    fn test_a_script_reaching_into_the_end_of_a_run_shares_its_line() {
        // The digits outnumber the names, so they are the page's commonest
        // size and lay the row down before the names join it.
        let spans = vec![
            sized_at("3", 347.32, 3.88, 617.25, 6.97),
            sized_at("Ada Placeholder", 134.81, 73.08, 613.64, 9.96),
            sized_at("1", 207.9, 3.88, 617.25, 6.97),
            sized_at(", Mira Testname", 278.7, 71.95, 613.64, 9.96),
            sized_at(", Bea Specimen", 351.8, 70.0, 613.64, 9.96),
            sized_at("4", 421.8, 3.88, 617.25, 6.97),
            sized_at("2", 274.3, 3.88, 617.25, 6.97),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let (_, seeds) = snap_rows(&spans, &idx);
        assert_eq!(seeds[3], seeds[1], "the name is on its line's row: {seeds:?}");
        assert_eq!(seeds[3], seeds[4], "{seeds:?}");
        assert_eq!(seeds[3], seeds[0], "{seeds:?}");
    }

    /// Two lines drawn over each other still keep their rows, though one is
    /// set at a script's size: they share far more than a glyph.
    #[test]
    fn test_a_small_line_drawn_over_a_line_is_no_script_at_its_end() {
        let spans = vec![
            sized_at("a footer stamped over the first one", 72.0, 120.0, 52.0, 7.0),
            sized_at("the first footer of the page here", 72.0, 140.0, 50.0, 9.0),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let (_, seeds) = snap_rows(&spans, &idx);
        assert_ne!(seeds[1], seeds[0], "{seeds:?}");
    }

    /// The subscript list `₁,₁` set under a superscript `(0)` stacked over
    /// it stays on its base's row whole: the first `₁` as a script of the
    /// base, and the rest after it, however the superscript overlaps them.
    #[test]
    fn test_a_subscript_list_under_a_stacked_superscript_stays_on_its_bases_row() {
        let spans = vec![
            sized_at("The value of", 89.56, 103.04, 468.91, 11.96),
            sized_at("w", 197.14, 8.37, 468.91, 11.96),
            sized_at("is found at once", 221.68, 217.67, 468.91, 11.96),
            sized_at("(0)", 205.83, 10.82, 475.02, 7.97),
            sized_at("1", 205.51, 4.23, 465.98, 7.97),
            sized_at(",", 209.74, 2.35, 465.98, 7.97),
            sized_at("1", 212.09, 4.23, 465.98, 7.97),
            // The lines above and below, in the body's size.
            sized_at("of the ideal named in the previous section", 89.56, 300.0, 486.5, 11.96),
            sized_at("and the next line of the paragraph", 72.0, 300.0, 451.34, 11.96),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let (_, seeds, moved) = snap_rows_with_scripts(&spans, &idx);
        for k in 3..7 {
            let what = &spans[k].text;
            assert_eq!(seeds[k], seeds[1], "{what:?} is on the base's row: {seeds:?}");
        }
        assert!(moved[4], "the first subscript is placed as the base's script: {moved:?}");
    }

    /// An upper and a lower bound put on their base's row from either side
    /// of it (`snap_shift` of opposite signs) are one row and read upper
    /// bound first, though their pieces interleave by left edge. Runs moved
    /// from one side only keep the order and the rows they had.
    #[test]
    fn test_a_stack_put_on_its_row_from_either_side_is_read_upper_bound_first() {
        let shifted = |text: &str, x: f32, w: f32, shift: f32| {
            let mut s = sized_at(text, x, w, 700.0, 7.97);
            s.snap_shift = shift;
            s
        };
        let spans = vec![
            sized_at("1.5", 100.0, 16.0, 700.0, 11.96),
            shifted("+0", 116.0, 8.0, 4.9),
            shifted(".42", 124.0, 9.0, 4.9),
            shifted("\u{2212}0", 116.0, 9.0, -2.9),
            shifted(".31", 124.0, 9.0, -2.9),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert!(rows[1..].iter().all(|r| *r == rows[1]), "one row: {rows:?}");
        assert_eq!(
            read_along_rows(&spans),
            ["1.5", "+0", ".42", "\u{2212}0", ".31"],
            "upper bound whole, then lower"
        );
        // Moved from one side only (a superscript over a subscript left
        // where it was drawn): read by left edge, as before.
        let one_side = vec![
            sized_at("1.5", 100.0, 16.0, 700.0, 11.96),
            shifted("+0", 116.0, 8.0, 4.9),
            shifted(".42", 124.0, 9.0, 4.9),
            shifted("\u{2212}0", 116.0, 9.0, 0.0),
            shifted(".31", 124.0, 9.0, 0.0),
        ];
        let order = read_along_rows(&one_side);
        assert_ne!(order, ["1.5", "+0", ".42", "\u{2212}0", ".31"], "{order:?}");
    }

    /// Runs taken as one row, in the order `reading_x_in_rows` reads them.
    fn read_along_rows(spans: &[crate::model::TextSpan]) -> Vec<String> {
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = vec![spans[0].bbox.y; spans.len()];
        let keys = reading_x_in_rows(spans, &idx, &rows);
        let mut order = idx;
        order.sort_by(|&a, &b| {
            row_band_then_x(rows[a], keys[a], rows[b], keys[b])
                .then_with(|| safe_float_cmp(spans[b].bbox.y, spans[a].bbox.y))
        });
        order.into_iter().map(|k| spans[k].text.clone()).collect()
    }

    /// A superscript drawn as two runs, `−` and `1`, over a subscript
    /// `j,i` at the first one's x: the superscript is read whole, then the
    /// subscript, then the rest of the row.
    #[test]
    fn test_a_stacks_lower_piece_is_read_after_the_whole_upper_piece() {
        let spans = vec![
            sized_at("=", 330.8, 8.5, 471.2, 10.9),
            sized_at("a", 342.4, 5.8, 471.2, 10.9),
            sized_at("\u{2212}", 348.1, 6.6, 471.2, 8.0),
            sized_at("1", 354.7, 4.2, 471.2, 8.0),
            sized_at("j,i", 348.1, 8.8, 468.0, 8.0),
            sized_at("and so on", 362.0, 40.0, 471.2, 10.9),
        ];
        assert_eq!(read_along_rows(&spans), ["=", "a", "\u{2212}", "1", "j,i", "and so on"]);
    }

    /// A superscript `1/2` over a subscript `L2(Ω)` of one base, both
    /// beginning at the base's end, set further apart than a fraction's
    /// halves: the superscript is read whole, then the subscript. Read by
    /// left edge they interleaved, `1 L 2 /2 (Ω)`.
    #[test]
    fn test_a_superscript_over_a_subscript_of_one_base_is_read_whole_first() {
        let spans = vec![
            sized_at("u", 330.0, 15.0, 172.80, 11.96),
            sized_at("1", 345.36, 3.98, 178.92, 7.97),
            sized_at("/2", 349.56, 6.20, 178.92, 7.97),
            sized_at("L", 345.36, 5.40, 168.84, 7.97),
            sized_at("2", 351.12, 3.00, 171.12, 5.98),
            sized_at("(\u{3a9})", 355.32, 12.0, 168.84, 7.97),
            sized_at(".", 370.44, 3.0, 172.80, 11.96),
        ];
        assert_eq!(read_along_rows(&spans), ["u", "1", "/2", "L", "2", "(\u{3a9})", "."]);
        // Two pieces a line's em or more apart are not one base's scripts.
        let mut apart = spans.clone();
        for s in &mut apart[3..6] {
            s.bbox.y -= 4.0;
        }
        assert_ne!(read_along_rows(&apart), ["u", "1", "/2", "L", "2", "(\u{3a9})", "."]);
    }

    /// The lower piece drawn as several runs starting a little left of the
    /// upper piece (`w⁽⁰⁾₁,₁`): all of it is read after the upper piece,
    /// in its own order.
    #[test]
    fn test_a_stacks_lower_piece_drawn_as_runs_keeps_its_own_order() {
        let spans = vec![
            sized_at("w", 197.14, 8.37, 468.91, 11.96),
            sized_at("(0)", 205.83, 10.82, 475.02, 7.97),
            sized_at("1", 205.51, 4.23, 465.98, 7.97),
            sized_at(",", 209.74, 2.35, 465.98, 7.97),
            sized_at("1", 212.09, 4.23, 465.98, 7.97),
            sized_at("is found", 221.68, 40.0, 468.91, 11.96),
        ];
        assert_eq!(read_along_rows(&spans), ["w", "(0)", "1", ",", "1", "is found"]);
    }

    /// A row of thousands of runs, all drawn at one place in two sizes
    /// one over the other, or each continuing the one before: the stack
    /// order looks at a bounded number of neighbours per run, so its work
    /// grows with the row, not with its square.
    #[test]
    fn test_stack_order_work_is_linear_in_a_long_row() {
        let n = 4000;
        let piled: Vec<crate::model::TextSpan> = (0..n)
            .map(|k| {
                let y = if k % 2 == 0 { 100.0 } else { 96.0 };
                sized_at("x", 50.0, 4.0, y, 7.0)
            })
            .chain(std::iter::once(sized_at("base", 10.0, 30.0, 98.0, 10.0)))
            .collect();
        // Two long pieces, one over the other, within the row bound.
        let half = n / 2;
        let chained: Vec<crate::model::TextSpan> = (0..half)
            .map(|k| sized_at("x", 10.0 + 4.0 * k as f32, 4.0, 100.0, 7.0))
            .chain((0..half).map(|k| sized_at("y", 10.0 + 4.0 * k as f32, 4.0, 96.0, 7.0)))
            .chain(std::iter::once(sized_at("base", 0.0, 8.0, 98.0, 10.0)))
            .collect();
        for spans in [piled, chained] {
            let idx: Vec<usize> = (0..spans.len()).collect();
            let rows = vec![98.0; spans.len()];
            stack_probe::take();
            let keys = reading_x_in_rows(&spans, &idx, &rows);
            let work = stack_probe::take();
            assert_eq!(keys.len(), spans.len());
            assert!(work <= 200 * spans.len(), "{work} steps for {} runs", spans.len());
        }
    }

    /// A letter, its subscript drawn where its advance ends, and the rest
    /// of the label opening with a word space at that same place: the
    /// subscript is read before the rest, which is read where its ink
    /// begins. Without glyph advances the rest keeps its left edge.
    #[test]
    fn test_a_run_opening_with_a_space_is_read_where_its_ink_begins() {
        let mut rest = sized_at(" = 2kΩ", 119.62, 21.17, 375.86, 6.3);
        rest.char_widths = vec![1.75, 3.68, 1.75, 3.5, 3.15, 4.84];
        let spans = vec![
            sized_at("R", 115.07, 4.55, 375.86, 6.3),
            rest.clone(),
            sized_at("L", 119.62, 2.5, 374.06, 4.5),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = vec![375.86; spans.len()];
        let keys = reading_x_in_rows(&spans, &idx, &rows);
        assert!(keys[2] < keys[1], "the subscript read after the rest: {keys:?}");
        assert!((keys[1] - 121.37).abs() < 0.01, "the rest not read at its ink: {keys:?}");
        rest.char_widths.clear();
        assert_eq!(inked_left(&rest), 119.62);
    }

    /// A turned run opening with a blank is read at its left edge: its
    /// advances run along its own direction, so the blank's width says
    /// nothing about where along the row its ink begins.
    #[test]
    fn test_a_turned_run_opening_with_a_blank_is_read_at_its_edge() {
        let mut turned = crate::model::TextSpan {
            text: " shade!".to_string(),
            bbox: crate::geometry::Rect::new(100.0, 100.0, 34.0, 12.0),
            font_size: 12.0,
            char_widths: vec![3.0, 6.0, 6.0, 5.0, 5.0, 5.0, 4.0],
            rotation_degrees: 135.0,
            ..Default::default()
        };
        assert_eq!(inked_left(&turned), 100.0);
        turned.rotation_degrees = 0.0;
        assert_eq!(inked_left(&turned), 103.0);
        // A quarter-turned run's box lies along its advances: its blank
        // places its ink as an upright run's does.
        turned.rotation_degrees = 90.0;
        assert_eq!(inked_left(&turned), 103.0);
        turned.rotation_degrees = 270.0;
        assert_eq!(inked_left(&turned), 103.0);
    }

    /// An inline fraction whose numerator `n` is centred over a wider
    /// denominator `α(G_{n,d})` on the line's row: the numerator is read,
    /// then the denominator whole, not the numerator inside it.
    #[test]
    fn test_a_numerator_inside_its_denominators_width_is_read_before_it() {
        let spans = vec![
            sized_at("= (1 +", 270.7, 39.4, 104.9, 10.9),
            sized_at("(1))", 317.8, 18.2, 104.9, 10.9),
            sized_at("n", 348.8, 5.1, 109.2, 8.0),
            sized_at("\u{3b1}", 337.2, 5.4, 101.0, 8.0),
            sized_at("(", 342.6, 3.3, 101.0, 8.0),
            sized_at("G", 345.9, 5.0, 101.0, 8.0),
            sized_at("n,d", 351.0, 10.7, 99.6, 6.0),
            sized_at(")", 362.2, 3.3, 101.0, 8.0),
            sized_at("= (1 +", 369.7, 32.1, 104.9, 10.9),
        ];
        let order = read_along_rows(&spans);
        let at = |t: &str| order.iter().position(|s| s == t).unwrap();
        assert!(at("n") < at("\u{3b1}"), "{order:?}");
        assert_eq!(
            order[at("\u{3b1}")..at("\u{3b1}") + 4],
            ["\u{3b1}", "(", "G", "n,d"],
            "{order:?}"
        );
    }

    /// A script of a run inside a script, `Q⁽⁰⁾` in the subscript of a `P`:
    /// the `(0)` stands over the `w` after `Q` but is `Q`'s script, so `Q`
    /// is read first, as drawn.
    /// A subscript list `(t^n_1, t^m_2)` whose letter has a superscript
    /// over a subscript of its own: the lower script is that letter's,
    /// read with it, not after the whole list.
    #[test]
    fn test_a_script_under_a_letter_of_a_subscript_is_read_with_that_letter() {
        let spans = vec![
            sized_at("Since", 70.92, 26.52, 607.68, 11.96),
            sized_at("c", 101.52, 5.04, 607.68, 11.96),
            sized_at("(", 106.56, 3.24, 605.88, 7.97),
            sized_at("t", 109.80, 3.00, 605.88, 7.97),
            sized_at("n", 112.80, 4.56, 607.68, 5.98),
            sized_at(",tm", 117.96, 11.88, 605.88, 7.97),
            sized_at(")", 130.44, 3.24, 605.88, 7.97),
            sized_at("1", 112.80, 3.60, 603.36, 5.98),
            sized_at("2", 123.36, 3.60, 603.36, 5.98),
            sized_at("= 0, we get", 137.64, 60.0, 607.68, 11.96),
        ];
        let order = read_along_rows(&spans);
        let at = |t: &str| order.iter().position(|s| s == t).unwrap();
        assert!(at("n") < at("1") && at("1") < at(",tm"), "{order:?}");
        assert!(at(")") < at("= 0, we get"), "{order:?}");
    }

    #[test]
    fn test_a_script_of_a_run_inside_a_script_is_read_after_that_run() {
        let spans = vec![
            sized_at("P", 100.0, 7.0, 500.0, 10.0),
            sized_at("Q", 107.2, 5.6, 497.5, 7.0),
            sized_at("(0)", 113.0, 6.0, 500.5, 5.0),
            sized_at("w", 113.0, 3.6, 496.0, 5.0),
            sized_at("is the projection", 125.0, 70.0, 500.0, 10.0),
        ];
        let order = read_along_rows(&spans);
        let at = |t: &str| order.iter().position(|s| s == t).unwrap();
        assert!(at("Q") < at("(0)"), "{order:?}");
    }

    /// An upper piece with a script of its own, `r(C_L)` over `p`: the
    /// script and the bracket after it are part of the upper piece, which
    /// is read whole before the lower one.
    #[test]
    fn test_a_stacks_upper_piece_takes_its_own_script_along() {
        let spans = vec![
            sized_at("in F", 147.6, 20.3, 516.9, 9.0),
            sized_at("r", 167.8, 3.7, 521.7, 7.0),
            sized_at("p", 167.8, 4.1, 515.5, 7.0),
            sized_at("(", 171.7, 3.1, 521.7, 7.0),
            sized_at("C", 174.9, 5.7, 521.7, 7.0),
            sized_at("L", 180.6, 4.8, 520.7, 5.0),
            sized_at(")", 185.8, 3.1, 521.7, 7.0),
            sized_at("(as a coset) is given", 193.5, 90.0, 516.9, 9.0),
        ];
        assert_eq!(
            read_along_rows(&spans),
            [
                "in F",
                "r",
                "(",
                "C",
                "L",
                ")",
                "p",
                "(as a coset) is given"
            ]
        );
    }

    /// A wide accent one glyph over a broad capital, a hair over an em wide
    /// and no wider than the capital, is a mark on it: the capital stays on
    /// its line whatever character the font maps the accent to.
    #[test]
    fn test_a_wide_accent_no_wider_than_its_letter_keeps_the_letter_on_its_line() {
        let at = |text: &str, x: f32, w: f32, y: f32, size: f32| crate::model::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, y, w, size),
            font_size: size,
            ..Default::default()
        };
        // One glyph a hair over an em wide, raised over a broad capital, its
        // character mapped to a letter (a font's wrong ToUnicode).
        let spans = vec![
            at("\u{103}", 101.08, 10.92, 702.76, 10.91),
            at("W", 100.0, 13.08, 700.0, 10.91),
            at("words on the line", 116.0, 80.0, 700.0, 10.91),
        ];
        let rows = snap_baselines_to_rows(&spans, &[0, 1, 2]);
        assert_eq!(rows[1], rows[2], "the letter left its line: {rows:?}");
        // The capital drawn after the rest of its line, as a producer may.
        let rows = snap_baselines_to_rows(&spans, &[0, 2, 1]);
        assert_eq!(rows[1], rows[2], "the letter drawn last left its line: {rows:?}");
        // A glyph a little wider than the capital, or over an em wide over a
        // narrow letter, is no mark on it: the letter keeps a row apart.
        for (w, letter, lw) in [(13.5, "W", 13.08), (11.5, "i", 3.03)] {
            let spans = vec![
                at("\u{103}", 100.0 + 0.5 * (lw - w), w, 702.76, 10.91),
                at(letter, 100.0, lw, 700.0, 10.91),
                at("words on the line", 116.0, 80.0, 700.0, 10.91),
            ];
            let rows = snap_baselines_to_rows(&spans, &[0, 1, 2]);
            assert_ne!(rows[0], rows[1], "a glyph {w} wide over {letter} was a mark: {rows:?}");
        }
    }

    /// Hats set apart along a line make a row of their own before the
    /// letters under them are placed: a letter under one of them is the one
    /// its hat marks, and keeps its line.
    #[test]
    fn test_a_letter_under_one_of_a_row_of_hats_keeps_its_line() {
        let at = |text: &str, x: f32, w: f32, y: f32, size: f32| crate::model::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, y, w, size),
            font_size: size,
            ..Default::default()
        };
        // The line's first piece and two hats along it placed, then the
        // capital under the first hat: the row holds two hats at their own
        // height and one piece of the line, and the capital is weighed
        // against it.
        let spans = vec![
            at("words before the mark", 72.0, 137.64, 168.22, 10.91),
            at("\u{102}", 216.48, 10.92, 170.98, 10.91),
            at("\u{102}", 321.48, 10.92, 170.98, 10.91),
            at("W", 213.84, 13.08, 168.22, 10.91),
            at("words between", 231.12, 83.64, 168.22, 10.91),
            at("W", 318.84, 13.08, 168.22, 10.91),
        ];
        let order: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &order);
        assert_eq!(rows[3], rows[0], "the capital under the first hat left its line: {rows:?}");
        assert_eq!(rows[5], rows[0], "the capital under the second hat left its line: {rows:?}");
    }

    /// A superscript stacked over a subscript after one base starts where
    /// the subscript starts: it is no hat over it, though other one-glyph
    /// scripts set apart stand at its height. Both stay on the base's line.
    #[test]
    fn test_a_script_stacked_over_a_script_is_no_mark_over_it() {
        let at = |text: &str, x: f32, w: f32, y: f32, size: f32| crate::model::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, y, w, size),
            font_size: size,
            ..Default::default()
        };
        let spans = vec![
            at("words before the base", 72.0, 120.0, 600.0, 9.96),
            at("1", 268.02, 3.97, 604.75, 6.97),
            at("2", 330.0, 3.97, 604.75, 6.97),
            at("00", 268.02, 7.94, 602.28, 6.97),
            at("words after", 280.0, 50.0, 600.0, 9.96),
        ];
        let order: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &order);
        assert_ne!(
            rows[3], rows[1],
            "the subscript was taken for the superscript's letter: {rows:?}"
        );
    }

    /// Glyphs drawn one per run, touching, over a lower run make a line,
    /// not a row of marks: the run under them keeps a row of its own.
    #[test]
    fn test_touching_glyphs_drawn_one_per_run_are_no_row_of_marks() {
        let at = |text: &str, x: f32, w: f32, y: f32, size: f32| crate::model::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, y, w, size),
            font_size: size,
            ..Default::default()
        };
        let spans = vec![
            at("a", 100.0, 5.4, 702.76, 10.91),
            at("b", 105.4, 5.4, 702.76, 10.91),
            at("c", 110.8, 5.4, 702.76, 10.91),
            at("x", 100.0, 5.4, 700.0, 10.91),
            at("lower words", 106.0, 60.0, 700.0, 10.91),
        ];
        let order: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &order);
        assert_ne!(rows[0], rows[3], "a touching glyph was a mark: {rows:?}");
    }

    /// Only an accent's shape is a mark on the run under it. A line of text
    /// drawn over another a little higher, a drop cap beside the line, and
    /// a denominator under its numerator each keep the run they overlap
    /// on a row of its own, as before.
    #[test]
    fn test_only_an_accents_shape_is_a_mark_on_the_run_under_it() {
        let at = |text: &str, x: f32, w: f32, y: f32, size: f32| crate::model::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, y, w, size),
            font_size: size,
            ..Default::default()
        };
        let idx = |n: usize| (0..n).collect::<Vec<usize>>();
        // A line of text drawn over another, 2 pt higher.
        let overlaid = vec![
            at("the first line of the page", 72.0, 120.0, 702.0, 10.0),
            at("words drawn over it", 72.0, 100.0, 700.0, 10.0),
        ];
        let rows = snap_baselines_to_rows(&overlaid, &idx(2));
        assert_ne!(rows[1], rows[0], "a line over a line: {rows:?}");
        // A drop cap a little above the line's baseline.
        let drop_cap = vec![
            at("L", 72.0, 20.0, 702.0, 30.0),
            at("ine beside it", 75.0, 60.0, 700.0, 10.0),
        ];
        let rows = snap_baselines_to_rows(&drop_cap, &idx(2));
        assert_ne!(rows[1], rows[0], "a drop cap: {rows:?}");
        // A numerator glyph over a denominator under the line.
        let fraction = vec![
            at("a =", 60.0, 18.0, 700.0, 10.0),
            at("m", 80.0, 6.0, 702.5, 10.0),
            at("1", 80.5, 5.0, 697.5, 10.0),
        ];
        let rows = snap_baselines_to_rows(&fraction, &idx(3));
        assert_ne!(rows[2], rows[1], "a denominator under its numerator: {rows:?}");
        // A line's closing hyphen over the middle of the next line's run.
        let hyphen = vec![
            at("producing a long run of words on the line", 72.0, 200.0, 700.0, 10.0),
            at("-", 200.0, 3.3, 702.0, 10.0),
        ];
        let rows = snap_baselines_to_rows(&hyphen, &idx(2));
        assert_ne!(rows[1], rows[0], "a hyphen over a run's middle: {rows:?}");
    }

    /// A fraction's denominator, set under its numerator below the line's
    /// baseline, is no run of that line: it gets a row of its own, so the
    /// line's runs are not sorted around it by x.
    #[test]
    fn test_a_fractions_denominator_is_not_on_its_lines_row() {
        let at = |text: &str, x: f32, w: f32, y: f32, size: f32| crate::model::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, y, w, size),
            font_size: size,
            ..Default::default()
        };
        let spans = vec![
            at("such that |S| \u{2264}", 400.0, 97.0, 685.7, 12.0),
            at("2(", 500.8, 7.5, 685.7, 8.0),
            at("n", 508.4, 5.1, 685.7, 8.0),
            at("\u{2212}", 513.5, 6.6, 685.7, 8.0),
            at("4)", 520.1, 7.5, 685.7, 8.0),
            at("5", 512.1, 4.2, 681.6, 8.0),
            at(", which", 528.8, 36.3, 685.7, 12.0),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_ne!(rows[5], rows[0], "the denominator's row: {rows:?}");
    }

    /// A government form's masthead, at the geometry the file draws. A
    /// 19 pt centred title spans all three lines of an 8 pt stamp beside
    /// it, so its top edge lands 0.4 pt from the stamp's first line while
    /// its baseline sits 11.5 pt away.
    ///
    /// Taking the better-agreeing edge put the title on the stamp's
    /// opening row, which sorted it between `Prescribed by Treasury` and
    /// `Department` — splitting one phrase and gluing its second half to
    /// the line below.
    /// Snapping a page of runs in very large type does not measure each run
    /// against most of the page: a row is visited only when one of its
    /// members is within reach on an edge or is a run this one can
    /// continue, not because its seed is within the tallest run's height
    /// (which, at 2,500 pt on the largest page, is a third of the rows).
    #[test]
    fn test_very_large_type_visits_about_as_many_rows_as_small_type() {
        let visits = |size: f32| {
            let spans: Vec<crate::model::TextSpan> = (0..3000usize)
                .map(|i| {
                    let x = ((i * 7919) % 14_000) as f32;
                    let y = 200.0 + ((i * 104_729) % 13_900) as f32;
                    row_span_at(x, y, size, "ab")
                })
                .collect();
            let idx: Vec<usize> = (0..spans.len()).collect();
            let _ = snap_probe::take();
            let rows = snap_baselines_to_rows(&spans, &idx);
            assert_eq!(rows.len(), spans.len());
            snap_probe::take()
        };
        let n = 3000usize;
        let (small, large) = (visits(10.0), visits(2500.0));
        assert!(small < n * 10, "10 pt runs visited {small} placed runs");
        assert!(
            large < n * n / 10,
            "2500 pt runs visited {large} placed runs, most of the page for each"
        );
    }

    /// A run of infinite or huge size is placed like any other: the size
    /// group of a size past every finite group is the top one, not an
    /// overflow.
    #[test]
    fn test_runs_of_infinite_and_huge_size_get_rows() {
        let mut spans = vec![
            row_span(700.0, 10.0, "body"),
            row_span(700.0, f32::INFINITY, "inf"),
            row_span(650.0, f32::MAX, "max"),
            row_span(600.0, f32::NAN, "nan"),
        ];
        spans[1].bbox.x = 100.0;
        spans[2].bbox.x = 200.0;
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(rows.len(), 4);
    }

    #[test]
    fn test_tall_centred_run_does_not_join_a_short_row_beside_it() {
        let spans = vec![
            row_span(723.0, 8.2, "Prescribed by Treasury"),
            row_span(716.0, 8.3, "Department"),
            row_span(709.1, 8.2, "Treasury Dept. Cir. 1076"),
            row_span(711.5, 19.3, "DIRECT DEPOSIT SIGN-UP FORM"),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_ne!(
            rows[3], rows[0],
            "a run 2.4x the height of the line beside it does not share its row"
        );
    }

    /// A skewed scan's OCR line, word by word: the baseline rises 3.1 pt
    /// from the first word to the last across a 200 pt column. Measured
    /// from the row's seed — its highest word — the first word fell
    /// 3.07 pt away, past the 3 pt tolerance, and became a row of its own
    /// that sorted after the line: `records had not been taken.
    /// Recording,` then `written`, on every line of the page. A word
    /// belongs to a row it is within tolerance of at its nearest member;
    /// the drift across a line is gradual, and the next line is a whole
    /// pitch away.
    #[test]
    fn test_a_skewed_ocr_line_is_one_row_however_far_it_drifts() {
        let words = ["written", "records had", "not been taken.", "Recording,"];
        let spans: Vec<crate::model::TextSpan> = words
            .iter()
            .enumerate()
            .map(|(k, w)| row_span_at(130.0 + 55.0 * k as f32, 727.91 + 1.03 * k as f32, 9.9, w))
            .chain([
                row_span_at(130.0, 716.0, 9.9, "as discussed,"),
                row_span_at(185.0, 717.0, 9.9, "was initiated on the following day."),
            ])
            .collect();
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert!(
            rows[..4].iter().all(|r| *r == rows[0]),
            "the four words of one line share a row; got {rows:?}"
        );
        assert_ne!(rows[4], rows[0], "the next line is its own row; got {rows:?}");
    }

    /// A run at an explicit left edge, width and font size, for the
    /// continuation tests below.
    fn run(x: f32, width: f32, y: f32, size: f32, text: &str) -> crate::model::TextSpan {
        crate::model::TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(x, y, width, size),
            font_size: size,
            ..Default::default()
        }
    }

    /// A run drawn over a line of body text — a link at another size, its
    /// baseline a fifth of an em below the line's, its box over the line's
    /// second and third runs — is not one of the line's runs: the line's own
    /// runs follow one another along it, and this one lies over them. It is
    /// seeded a row of its own (guard for the row sort that reads it inside
    /// the line, document.rs).
    #[test]
    fn test_a_run_drawn_over_a_lines_words_keeps_a_row_of_its_own() {
        let spans = vec![
            run(36.86, 147.14, 397.27, 11.0, "people us only in street was "),
            run(182.05, 20.12, 394.86, 11.41, "//must"),
            run(185.48, 13.86, 397.27, 11.0, "on "),
            run(200.82, 326.04, 397.27, 11.0, "always know more halfway, is of should"),
            run(36.86, 489.99, 385.17, 11.0, "from was also instrument sentence made"),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let (rows, seeds) = snap_rows(&spans, &idx);
        assert_eq!(seeds[0], seeds[2], "the line's runs share a row: {rows:?}");
        assert_eq!(seeds[0], seeds[3], "the line's runs share a row: {rows:?}");
        assert_ne!(seeds[1], seeds[0], "the run over the line is not on it: {rows:?}");
    }

    /// An upper limit `n-m` drawn in three pieces over a sign at the line's
    /// size: the first piece overlaps the sign by 3 pt, the rest stands over
    /// it whole. The pieces are read on one row, the first with the rest;
    /// and a limit whose last piece is the one reaching past the sign keeps
    /// that piece with the others.
    #[test]
    fn test_the_pieces_of_a_limit_over_a_sign_share_one_row() {
        let spans = vec![
            run(72.0, 200.0, 540.0, 9.96, "a line of text above the display"),
            run(300.0, 200.0, 540.0, 9.96, "and the rest of that line"),
            run(250.0, 30.0, 512.71, 9.96, "value ="),
            run(305.0, 40.0, 512.71, 9.96, "f(A)"),
            run(285.20, 14.39, 522.17, 9.96, "S"),
            run(283.28, 4.92, 525.16, 6.97, "n"),
            run(288.20, 6.23, 525.16, 6.97, "-"),
            run(294.43, 7.07, 525.16, 6.97, "m"),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let (rows, seeds) = snap_rows(&spans, &idx);
        assert_eq!(seeds[5], seeds[6], "the limit's first piece left its rest: {rows:?}");
        assert_eq!(seeds[6], seeds[7], "the limit was split: {rows:?}");
        // A limit `b-2` whose last piece ends past the sign under it.
        let spans = vec![
            run(72.0, 200.0, 260.0, 8.97, "a line of text above the display"),
            run(300.0, 200.0, 260.0, 8.97, "and the rest of that line"),
            run(230.0, 100.0, 233.32, 8.97, "value = 1 + n"),
            run(370.0, 50.0, 233.32, 8.97, "(b + s)"),
            run(350.00, 13.0, 239.97, 8.97, "S"),
            run(349.81, 3.5, 242.70, 6.97, "b"),
            run(353.31, 6.23, 242.70, 6.97, "-"),
            run(359.54, 3.97, 242.70, 6.97, "2"),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let (rows, seeds) = snap_rows(&spans, &idx);
        assert!(seeds[5] == seeds[6] && seeds[6] == seeds[7], "the limit was split: {rows:?}");
    }

    /// The pieces of drawn runs are linked with work that grows with the
    /// runs, whether the runs follow one another along a line or are drawn
    /// over one another at one point.
    #[test]
    fn test_the_pieces_of_runs_are_linked_in_linear_work() {
        for (name, step) in [("along a line", 5.0f32), ("drawn over one another", 0.0)] {
            let read = |runs: usize| {
                let spans: Vec<crate::model::TextSpan> = (0..runs)
                    .map(|k| run(100.0 + step * k as f32, 5.0, 700.0, 10.0, "x"))
                    .collect();
                let idx: Vec<usize> = (0..spans.len()).collect();
                crate::work::reset();
                let _ = snap_rows(&spans, &idx);
                crate::work::count(crate::work::Work::RowPieceLinks)
            };
            let (small, large) = (read(250), read(2_000));
            assert!(
                large <= 9 * small.max(1),
                "{name}: 250 runs read {small} ends, 2,000 read {large}"
            );
        }
    }

    /// `if n₀ < n` beside a tall brace, at the geometry the file draws.
    /// The subscript `0` begins where `n` ends, 1.8 pt under its baseline;
    /// its top edge sits 1.65 pt from the top of the brace piece on the
    /// line below, and the better-agreeing edge put it on the brace's row:
    /// the line read `if n < n` and the `0` stood under it with the
    /// fraction's denominator.
    #[test]
    fn test_a_subscript_is_on_its_base_line_not_on_a_row_whose_top_agrees() {
        let spans = vec![
            run(299.76, 6.84, 176.52, 11.96, "if"),
            run(310.44, 6.96, 176.52, 11.96, "n"),
            run(325.44, 19.44, 176.52, 11.96, "< n"),
            run(270.36, 10.68, 169.08, 11.96, "\u{23aa}"),
            run(282.24, 4.2, 169.08, 7.97, "2"),
            run(317.40, 4.2, 174.72, 7.97, "0"),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(rows[5], rows[1], "`0` is on the row of `n`; got {rows:?}");
        assert_ne!(rows[3], rows[1], "the brace piece is a row below; got {rows:?}");
    }

    /// `µ′ᵣ(t)` at the geometry the file draws: the prime stands on the
    /// base's line, the subscript `r` under it at the same x, 2.46 pt
    /// lower. The pair is a stack, and the prime on the base's row is no
    /// run the subscript is drawn over; kept off that row, the `r` was
    /// read on a line of its own after the whole line.
    #[test]
    fn test_a_subscript_stacked_under_a_mark_is_on_its_base_row() {
        let spans = vec![
            run(148.71, 156.44, 602.57, 10.0, "It can be seen that"),
            run(309.01, 6.0, 602.57, 10.0, "\u{3bc}"),
            run(315.01, 2.3, 602.57, 7.0, "\u{2032}"),
            run(315.01, 3.7, 600.11, 7.0, "r"),
            run(319.42, 3.87, 602.57, 10.0, "("),
            run(323.30, 3.6, 602.57, 10.0, "t"),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(rows[3], rows[1], "`r` is on the row of `\u{3bc}`; got {rows:?}");
        assert_eq!(rows[2], rows[1], "the prime is on it too; got {rows:?}");
    }

    /// A script set at a glyph boundary inside a run is that glyph's, and
    /// the run's text goes on after it: the `p` of `ε_p^{KS}` begins where
    /// the `ε` of a run `εKS and KS orbitals` ends. It is no script of the
    /// run as a whole; read after the run on the run's line, it was glued
    /// to the run's last word, `orbitalsp`.
    #[test]
    fn test_a_script_inside_a_run_is_not_a_script_of_the_run() {
        let mut base = run(152.35, 82.21, 122.61, 9.96, "εKS and KS orbitals");
        base.char_widths = vec![5.32; 19];
        let p = run(157.67, 3.49, 120.15, 6.97, "p");
        assert!(!is_script_of(&p, &base));
    }

    /// A run `F rs` merged from `F r` and its superscript `s`, with the
    /// subscript `q` stacked under the `s`, drawn where the `F r` part ends.
    fn merged_stack() -> (crate::model::TextSpan, crate::model::TextSpan) {
        let mut base = run(230.0, 30.8, 500.0, 11.96, "F rs");
        base.drawn_parts = vec![
            crate::model::DrawnPart {
                rect: crate::geometry::Rect::new(230.0, 500.0, 26.43, 11.96),
                font_size: 11.96,
            },
            crate::model::DrawnPart {
                rect: crate::geometry::Rect::new(256.8, 504.32, 4.0, 7.97),
                font_size: 7.97,
            },
        ];
        let q = run(256.44, 4.0, 497.0, 7.97, "q");
        (base, q)
    }

    /// A subscript beginning where a part of a merged run ends is a script
    /// of that part; a run with no parts keeps refusing a script inside it.
    #[test]
    fn test_a_script_at_the_end_of_a_merged_runs_part_is_its_script() {
        let (base, q) = merged_stack();
        assert!(!is_script_of(&q, &base), "inside the run as a whole");
        assert!(script_of_a_drawn_part(&q, &base), "at the end of the `F r` part");
        let mut whole = base.clone();
        whole.drawn_parts.clear();
        assert!(!script_of_a_drawn_part(&q, &whole), "a run read whole has no parts");
        // The same stack in a run whose base text goes on after it: the
        // script would be read after the run's last word.
        let mut goes_on = base.clone();
        goes_on.drawn_parts.push(crate::model::DrawnPart {
            rect: crate::geometry::Rect::new(262.0, 500.0, 30.0, 11.96),
            font_size: 11.96,
        });
        assert!(!script_of_a_drawn_part(&q, &goes_on), "the run goes on past the stack");
    }

    /// The subscript under a superscript merged into its base stays on the
    /// base's row, not on a row of its own.
    #[test]
    fn test_a_subscript_under_a_merged_superscript_stays_on_its_bases_row() {
        let (base, q) = merged_stack();
        let spans = vec![
            run(72.0, 155.0, 500.0, 11.96, "consider a composition"),
            base,
            run(266.0, 120.0, 500.0, 11.96, "where it is an integer"),
            run(72.0, 200.0, 485.0, 11.96, "the next line of the paragraph"),
            q,
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(rows[4], rows[1], "`q` stays on its base's row; got {rows:?}");
    }

    /// A script set as several runs is placed by its first. `n´₁`, the
    /// superscript of `Bₚ`, begins inside the `Bp` run, and its `´₁`
    /// begins where the run ends; taken alone as a script of `Bp`, the
    /// `´₁` was read on the line and the `n` on a line under it.
    #[test]
    fn test_the_rest_of_a_script_stays_with_its_first_run() {
        let mut base = run(199.92, 11.88, 316.54, 10.91, "Bp");
        base.char_widths = vec![7.5, 4.38];
        let spans = vec![
            run(72.0, 65.76, 316.54, 10.91, "we know that"),
            base,
            run(227.76, 120.6, 316.54, 10.91, "is an isomorphism"),
            run(352.8, 5.52, 316.54, 10.91, "p"),
            run(362.28, 5.76, 316.54, 10.91, "P"),
            run(207.12, 5.16, 313.42, 7.97, "n"),
            run(212.28, 6.6, 313.42, 7.97, "´"),
            run(218.88, 4.2, 313.42, 7.97, "₁"),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(rows[6], rows[5], "`´` stays with `n`; got {rows:?}");
        assert_eq!(rows[7], rows[5], "`₁` stays with `n`; got {rows:?}");
    }

    /// The counter-case: a run that begins where a piece of a stacked
    /// brace ends is not thereby on the piece's row. The pieces of a tall
    /// brace are one-glyph runs stacked at one x and span the lines beside
    /// them; the numerator `1` after the lowest one belongs to
    /// `if n > 2n₀`, the line its top edge agrees with.
    #[test]
    fn test_a_run_after_a_stacked_brace_piece_keeps_the_row_its_edges_give() {
        let spans = vec![
            run(299.76, 6.84, 159.84, 11.96, "if"),
            run(310.44, 19.44, 159.84, 11.96, "n >"),
            run(333.12, 5.88, 159.84, 11.96, "2"),
            run(270.36, 10.68, 165.60, 11.96, "\u{23a9}"),
            run(282.36, 4.2, 164.52, 7.97, "1"),
            run(270.36, 10.68, 169.08, 11.96, "\u{23aa}"),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(rows[4], rows[0], "`1` is on the row of `if`; got {rows:?}");
    }

    /// A wide hat drawn as its own glyph over `K`, before it, is a mark
    /// on the `K`'s space: it stands off the line's baseline, the `K` on
    /// it, so the `K` stays on the line rather than opening a row of its
    /// own. The subscript `mmv` set after the `K` stays on the line too:
    /// following its base to an artefact row took it off the line, and
    /// `E (K̂ₘₘᵥ)ᵀ` was read `E ( b` / `)T ,` / `Kmmv`.
    #[test]
    fn test_a_script_does_not_follow_its_base_off_the_line_under_an_accent() {
        let spans = vec![
            run(304.72, 6.13, 615.74, 10.91, "E"),
            run(316.64, 4.24, 615.74, 10.91, "("),
            run(323.48, 6.06, 618.49, 10.91, "b"),
            run(320.88, 9.27, 615.74, 10.91, "K"),
            run(330.93, 16.79, 618.49, 7.97, "mmv"),
            run(348.31, 4.24, 615.74, 10.91, ")"),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(rows[3], rows[1], "`K` is on the line under its hat; got {rows:?}");
        assert_eq!(rows[4], rows[1], "`mmv` is on the line; got {rows:?}");
    }

    /// A script whose nearest row is a row of other scripts stays there.
    /// `X^{(n)}_{TDA}`: the `TDA` begins where `X` ends and sits 3.4 pt
    /// under it, on the row of the line's other subscripts. Moved onto
    /// the base's row it was read in among the base line's runs —
    /// `TDAXTDA (n)` — rather than with the scripts the line is read with.
    #[test]
    fn test_a_script_on_a_row_of_scripts_is_not_moved_to_its_base() {
        let spans = vec![
            run(54.0, 30.0, 335.0, 9.96, "matrices"),
            run(226.16, 9.81, 335.0, 9.96, "εev"),
            run(300.0, 60.0, 335.0, 9.96, "are built"),
            run(396.75, 15.49, 335.0, 9.96, "AX"),
            run(412.24, 2.32, 335.0, 6.97, "("),
            run(230.92, 2.99, 331.61, 6.97, "p"),
            run(412.24, 14.05, 331.61, 6.97, "TDA"),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(rows[6], rows[5], "`TDA` stays with the scripts' row; got {rows:?}");
    }

    /// The subscript of a large operator set between two lines is read
    /// where the operator is read. `∏_r` stands under `if and only if`,
    /// alone on its row; its `r` begins where the `∏` ends, but moved
    /// onto the `∏`'s row it made a row of two the line regrouping took
    /// for a second line, and the scripts of the line above were read
    /// after it: `T T = T i` / `τi ω τω`.
    #[test]
    fn test_a_script_of_a_lone_operator_is_not_moved_to_its_row() {
        let spans = vec![
            run(81.6, 85.5, 544.40, 9.96, "On the other hand,"),
            run(232.6, 57.5, 544.40, 9.96, "if and only if"),
            run(268.8, 9.4, 539.92, 9.96, "Q"),
            run(278.2, 3.8, 537.46, 6.97, "r"),
            run(81.6, 150.0, 532.45, 9.96, "random walk on Hecke algebra"),
            run(302.4, 60.0, 532.45, 9.96, ", where each"),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_ne!(rows[3], rows[2], "`r` is not moved onto the row of `Q`; got {rows:?}");
    }

    /// A run that begins a cell's width after another is no continuation
    /// of it, whatever the writing system. Chinese is set without word
    /// spaces, so the space test finds no gap between two table cells,
    /// `步骤中明确提示输入数据` and `作用` 29 pt on; read as one run continuing
    /// the other, `作用` was drawn across a column cut ahead of its own
    /// cell's `2.`.
    #[test]
    fn test_a_run_a_cell_away_is_no_continuation() {
        let cell = run(121.46, 119.41, 668.86, 10.56, "步骤中明确提示输入数据");
        let next = run(269.57, 21.12, 668.86, 10.56, "作用");
        assert!(!continues_run(&cell, &next));
    }

    /// The numerator and denominator of an inline fraction stand at one x
    /// after the `−` of `exp −½`; the denominator begins where the `−`
    /// ends and sits 3.4 pt under the line, like a subscript. Moved onto
    /// the `−`'s row as one, it was read before the numerator: `exp −21`.
    /// A stack is read as drawn.
    #[test]
    fn test_a_piece_of_a_stacked_fraction_is_not_moved_as_a_script() {
        let spans = vec![
            run(89.05, 15.22, 661.99, 9.96, "exp"),
            run(110.08, 7.75, 661.99, 9.96, "−"),
            run(119.03, 3.97, 658.56, 6.97, "2"),
            run(119.03, 3.97, 661.99, 6.97, "1"),
            run(124.19, 3.87, 661.99, 9.96, "("),
            run(128.07, 17.73, 661.99, 9.96, "yobs"),
            run(89.05, 9.0, 654.5, 9.96, "L"),
            run(100.0, 9.0, 654.5, 9.96, "= √"),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let (_, _, moved) = snap_rows_with_scripts(&spans, &idx);
        assert!(!moved[2], "the denominator is not moved as a script; got {moved:?}");
    }

    /// A subscript at the end of a caption's line, the caption set beside a
    /// column of text whose lines fall between the caption's: the script's
    /// top is nearer the top of the column's line beside it than its
    /// baseline is to its base's, but that line's runs stand far to the
    /// left, and the script begins where its base ends. It is on its base's
    /// row; on the column's line it was read between a broken word's halves.
    #[test]
    fn test_a_script_beside_another_blocks_line_is_on_its_base_line() {
        let spans = vec![
            run(108.0, 170.0, 296.33, 9.95, "the lines of words"),
            run(108.0, 170.0, 285.42, 10.06, "of another block here and"),
            run(286.2, 218.0, 300.8, 10.0, "a caption set at the side"),
            run(286.2, 192.0, 289.76, 10.0, "its last line ends with"),
            run(478.2, 9.4, 289.76, 10.0, "L"),
            run(487.6, 7.3, 288.26, 7.0, "sc"),
            run(495.4, 2.5, 289.76, 10.0, "."),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(rows[5], rows[4], "`sc` is on the row of `L`; got {rows:?}");
        assert_ne!(rows[5], rows[1], "`sc` is not on the column's line; got {rows:?}");
    }

    /// A subscript beside the middle of a tall brace: `𝑢ᵢ(𝑡) = 0` with its
    /// `𝑖` 0.9 pt from the baseline of a brace piece's row and 1.5 pt from
    /// its base's. The brace's pieces are on no line; read on their row,
    /// the `𝑖` was set on a line of its own under the equation.
    #[test]
    fn test_a_script_nearest_a_brace_piece_is_on_its_base_line() {
        let mut spans: Vec<crate::model::TextSpan> = [577.69, 574.70, 571.71, 568.72, 565.73]
            .iter()
            .map(|&y| run(82.11, 5.5, y, 9.96, "\u{23aa}"))
            .collect();
        let base = spans.len();
        spans.push(run(257.48, 4.98, 572.31, 9.96, "𝑢"));
        let script = spans.len();
        spans.push(run(262.80, 2.33, 570.81, 7.27, "𝑖"));
        spans.push(run(266.42, 3.32, 572.31, 9.96, "("));
        spans.push(run(270.09, 2.77, 572.31, 9.96, "𝑡"));
        spans.push(run(273.44, 40.0, 572.31, 9.96, ") = 0 on"));
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(rows[script], rows[base], "`𝑖` is on the row of `𝑢`; got {rows:?}");
    }

    /// A run at the same x a line away is not a piece of a script's
    /// stack. `Ω¹` with a brace piece's row nearer the `¹` than the line
    /// and, 13.7 pt under it, the next line's `(` at the same x: taken for
    /// the denominator of a fraction, the `¹` was not moved to its base's
    /// line and was read under the display.
    #[test]
    fn test_a_run_a_line_away_at_the_same_x_does_not_stack_a_script() {
        let mut spans: Vec<crate::model::TextSpan> = [339.60, 336.61, 333.62, 330.64]
            .iter()
            .map(|&y| run(64.13, 5.5, y, 9.96, "\u{23aa}"))
            .collect();
        spans.push(run(313.19, 9.96, 337.21, 9.96, "on"));
        let base = spans.len();
        spans.push(run(331.46, 7.41, 337.21, 9.96, "Ω"));
        let script = spans.len();
        spans.push(run(338.87, 3.64, 335.72, 7.27, "¹"));
        spans.push(run(343.5, 3.32, 337.21, 9.96, "("));
        spans.push(run(338.87, 3.32, 322.0, 9.96, "("));
        spans.push(run(300.0, 60.0, 322.0, 9.96, "the next line"));
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(rows[script], rows[base], "`¹` is on the row of `Ω`; got {rows:?}");
    }

    /// An OCR layer (invisible text, `Tr` 3) carries the recogniser's
    /// estimates of size and baseline. A 7 pt run that happens to begin
    /// where an 8 pt run ends, 3 pt under that run's baseline and 1.5 pt
    /// over the next row's, is on the row its edges give, not lifted to
    /// the run it abuts as if it were a subscript: lifting such runs drew
    /// a newspaper's neighbouring column, and a Japanese page's per-glyph
    /// runs, onto the wrong lines.
    #[test]
    fn test_an_ocr_run_abutting_a_larger_one_is_not_its_script() {
        let ocr = |x: f32, w: f32, y: f32, size: f32, text: &str| {
            let mut s = run(x, w, y, size, text);
            s.render_mode = 3;
            s
        };
        let spans = vec![
            ocr(0.0, 40.0, 100.0, 8.0, "resides"),
            ocr(60.0, 40.0, 100.0, 8.0, "nanely-"),
            ocr(110.0, 30.0, 100.0, 8.0, "and"),
            ocr(150.0, 40.0, 95.5, 8.0, "first page,"),
            ocr(40.0, 12.0, 97.0, 7.0, "as"),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(rows[4], rows[3], "`as` is on the 95.5 row; got {rows:?}");
        // Drawn in ink, the same run is a subscript of the run it continues.
        let inked: Vec<crate::model::TextSpan> = spans
            .into_iter()
            .map(|mut s| {
                s.render_mode = 0;
                s
            })
            .collect();
        let rows = snap_baselines_to_rows(&inked, &idx);
        assert_eq!(rows[4], rows[0], "an inked script joins its base; got {rows:?}");
    }

    /// The counter-case that keeps the narrowing honest. Two runs of
    /// comparable height whose tops agree exactly and whose baselines do
    /// not — a superscript, a drop capital, a box carrying a descender —
    /// must still snap together. This is the case the better-agreeing-edge
    /// rule exists for, and it passes with or without the height guard.
    #[test]
    fn test_comparable_runs_still_snap_on_their_better_edge() {
        // Side by side, as a superscript actually sits: sharing a line
        // means sharing neither ink nor the space it occupies.
        let spans = vec![
            row_span_at(0.0, 700.0, 10.0, "body"),
            row_span_at(12.0, 703.0, 7.0, "sup"),
        ];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(rows[0], rows[1], "runs of similar height still join on whichever edge agrees");
    }

    #[test]
    fn test_safe_float_cmp_normal() {
        assert_eq!(safe_float_cmp(1.0, 2.0), Ordering::Less);
        assert_eq!(safe_float_cmp(2.0, 1.0), Ordering::Greater);
        assert_eq!(safe_float_cmp(1.5, 1.5), Ordering::Equal);
    }

    #[test]
    fn test_safe_float_cmp_nan() {
        assert_eq!(safe_float_cmp(f32::NAN, f32::NAN), Ordering::Equal);
        assert_eq!(safe_float_cmp(f32::NAN, 0.0), Ordering::Greater);
        assert_eq!(safe_float_cmp(0.0, f32::NAN), Ordering::Less);
    }

    fn tategaki_rect(x: f32, y: f32, w: f32) -> crate::geometry::Rect {
        crate::geometry::Rect::new(x, y, w, 12.0)
    }

    /// Two well-separated columns: rightmost column first, top-to-bottom
    /// within each (the ordering the pre-fix comparator also produced
    /// for the well-behaved case — this must not regress).
    /// A page offering a cut at every column — groups standing ever
    /// further apart — is still read whole and in column order, with
    /// the nesting bounded.
    /// Columns of Mongolian progress left to right; the same columns of
    /// Japanese right to left.
    #[test]
    fn test_vertical_columns_follow_their_script() {
        let r = |x: f32, y: f32| crate::geometry::Rect::new(x, y, 12.0, 12.0);
        let items = vec![
            ("b1", r(130.0, 700.0)),
            ("a1", r(100.0, 700.0)),
            ("a2", r(100.0, 688.0)),
        ];
        assert!(vertical_columns_run_left_to_right(["ᠠᠡᠢᠣ", "ᠤᠥᠦᠧ"]));
        assert!(!vertical_columns_run_left_to_right(["あかるい", "そら"]));
        let ltr: Vec<&str> = sort_vertical_columns(items.clone(), |it| &it.1, true)
            .iter()
            .map(|it| it.0)
            .collect();
        assert_eq!(ltr, ["a1", "a2", "b1"]);
        let rtl: Vec<&str> = sort_vertical_columns(items, |it| &it.1, false)
            .iter()
            .map(|it| it.0)
            .collect();
        assert_eq!(rtl, ["b1", "a1", "a2"]);
    }

    #[test]
    fn test_sort_vertical_tategaki_bounds_its_cuts() {
        let mut x = 10_000.0f32;
        let mut gap = 20.0f32;
        let mut items = Vec::new();
        for k in 0..2000usize {
            items.push((k, tategaki_rect(x, 700.0, 12.0)));
            x -= gap;
            gap *= 1.002;
        }
        let sorted = sort_vertical_columns(items, |it| &it.1, false);
        assert_eq!(sorted.len(), 2000);
        assert!(sorted.windows(2).all(|w| w[0].1.x > w[1].1.x));
    }

    /// A vertical table of contents: each column a title at the top and
    /// its page number at the foot, the band between them empty. The
    /// numbers are short and stand at the foot, so the page is one block
    /// and each column reads title then number.
    #[test]
    fn test_sort_vertical_tategaki_keeps_a_contents_column_whole() {
        let mut items = Vec::new();
        for (k, x) in [320.0, 300.0, 280.0].iter().enumerate() {
            let title = ["A", "C", "E"][k];
            let number = ["B", "D", "F"][k];
            items.push((title, tategaki_rect(*x, 700.0, 12.0)));
            items.push((title, tategaki_rect(*x, 688.0, 12.0)));
            items.push((number, tategaki_rect(*x, 400.0, 12.0)));
        }
        let sorted = sort_vertical_columns(items, |it| &it.1, false);
        let order: String = sorted.iter().map(|it| it.0).collect();
        assert_eq!(order, "AABCCDEEF");
    }

    /// A headline column standing apart at the right, running the height
    /// of two tiers beside it: the headline first, then the tiers one
    /// after the other.
    #[test]
    fn test_sort_vertical_tategaki_cuts_a_headline_off_before_the_tiers() {
        let mut items = vec![
            ("H", tategaki_rect(400.0, 700.0, 12.0)),
            ("H", tategaki_rect(400.0, 388.0, 12.0)),
        ];
        for (label, top) in [("A", 700.0), ("B", 540.0)] {
            for x in [320.0, 300.0] {
                for k in 0..10 {
                    items.push((label, tategaki_rect(x, top - 12.0 * k as f32, 12.0)));
                }
            }
        }
        // The headline's middle, so it crosses the band between the tiers.
        for k in 1..26 {
            items.push(("H", tategaki_rect(400.0, 700.0 - 12.0 * k as f32, 12.0)));
        }
        let sorted = sort_vertical_columns(items, |it| &it.1, false);
        let order: String = sorted.iter().map(|it| it.0).collect();
        let expected: String = "H".repeat(27) + &"A".repeat(20) + &"B".repeat(20);
        assert_eq!(order, expected);
    }

    /// Two tiers of vertical writing stacked down the page, their
    /// columns at the same x: the upper tier's columns are read right to
    /// left, then the lower tier's, never a column of one joined to the
    /// column of the other under it.
    #[test]
    fn test_sort_vertical_tategaki_reads_stacked_tiers_one_after_the_other() {
        // Two tiers of two columns, four characters each, 32 pt apart;
        // listed scrambled.
        let mut items = Vec::new();
        for (tier, top) in [(0, 700.0), (1, 620.0)] {
            for (col, x) in [(0, 320.0), (1, 300.0)] {
                for k in 0..4 {
                    let label = (b'A' + (tier * 8 + col * 4 + k) as u8) as char;
                    items.push((label, tategaki_rect(x, top - 12.0 * k as f32, 12.0)));
                }
            }
        }
        items.reverse();
        items.swap(3, 11);
        let sorted = sort_vertical_columns(items, |it| &it.1, false);
        let order: String = sorted.iter().map(|it| it.0).collect();
        assert_eq!(order, "ABCDEFGHIJKLMNOP");
    }

    #[test]
    fn test_sort_vertical_tategaki_two_columns() {
        let items = vec![
            ("D", tategaki_rect(300.0, 700.0, 12.0)),
            ("F", tategaki_rect(300.0, 676.0, 12.0)),
            ("B", tategaki_rect(500.0, 688.0, 12.0)),
            ("C", tategaki_rect(500.0, 676.0, 12.0)),
            ("A", tategaki_rect(500.0, 700.0, 12.0)),
            ("E", tategaki_rect(300.0, 688.0, 12.0)),
        ];
        let sorted = sort_vertical_columns(items, |it| &it.1, false);
        let order: String = sorted.iter().map(|it| it.0).collect();
        assert_eq!(order, "ABCDEF");
    }

    /// A chain of X-centers each within `tol` of its neighbor but
    /// spanning far more than `tol` overall made the old pairwise
    /// `|a - b| <= tol` comparator non-transitive (A<B, B<C, C<A),
    /// which panicked `sort_by` on Rust 1.81+. Single-linkage
    /// clustering must read the whole chain as one column, top to
    /// bottom, without panicking.
    #[test]
    fn test_sort_vertical_tategaki_chained_centers() {
        // Centers step by 8pt across 64 spans (630pt total span) — every
        // adjacent pair is "same column" under a naive tolerance check,
        // but the first and last are 500+pt apart.
        let items: Vec<(usize, crate::geometry::Rect)> = (0..64)
            .map(|i| (i, tategaki_rect(i as f32 * 8.0, ((i * 37) % 64) as f32 * 7.0, 10.0)))
            .collect();
        let sorted = sort_vertical_columns(items, |it| &it.1, false);
        assert_eq!(sorted.len(), 64);
        assert!(
            sorted.windows(2).all(|w| w[0].1.y >= w[1].1.y),
            "one chained column must read top-to-bottom"
        );
    }

    /// Two spans only 2pt apart (well within `tol`) must land in the
    /// same column even when their absolute X-centers straddle what
    /// would be a fixed quantization-bucket boundary (e.g. `tol`
    /// multiples of 100 straddling x=250). Single-linkage clustering
    /// only looks at the gap between neighbors, so it has no such
    /// boundary effect — unlike banding each center independently via
    /// `round(x / tol)`.
    #[test]
    fn test_sort_vertical_tategaki_no_boundary_straddle_effect() {
        let items = vec![
            ("near", tategaki_rect(249.0, 700.0, 100.0)),
            ("straddle", tategaki_rect(251.0, 690.0, 100.0)),
            ("far", tategaki_rect(10.0, 680.0, 100.0)),
        ];
        let sorted = sort_vertical_columns(items, |it| &it.1, false);
        // "near" and "straddle" are 2pt apart (tol = 100) so they must
        // share a column and sort top-to-bottom relative to each other,
        // both ahead of the genuinely distant "far" column.
        let order: Vec<&str> = sorted.iter().map(|it| it.0).collect();
        assert_eq!(order, vec!["near", "straddle", "far"]);
    }

    /// Non-finite coordinates must not panic the sort, and every item
    /// must survive the permutation exactly once.
    #[test]
    fn test_sort_vertical_tategaki_non_finite() {
        let mut items: Vec<(usize, crate::geometry::Rect)> = (0..32)
            .map(|i| (i, tategaki_rect((i % 8) as f32 * 40.0, i as f32 * 5.0, 12.0)))
            .collect();
        items[3].1.x = f32::NAN;
        items[11].1.y = f32::NAN;
        items[17].1.width = f32::NAN;
        items[23].1.x = f32::INFINITY;
        let sorted = sort_vertical_columns(items, |it| &it.1, false);
        let mut ids: Vec<usize> = sorted.iter().map(|it| it.0).collect();
        ids.sort_unstable();
        assert_eq!(ids, (0..32).collect::<Vec<_>>());
    }

    #[test]
    fn test_safe_float_cmp_infinity() {
        assert_eq!(safe_float_cmp(f32::INFINITY, f32::INFINITY), Ordering::Equal);
        assert_eq!(safe_float_cmp(f32::INFINITY, 1.0), Ordering::Greater);
        assert_eq!(safe_float_cmp(f32::NEG_INFINITY, f32::INFINITY), Ordering::Less);
    }

    /// Verify that sort_by using safe_float_cmp never panics with NaN values.
    /// This is a regression test for the "total order" panic that affected 42
    /// PDFs across 5 test datasets (issue found in v0.3.11-pre).
    #[test]
    fn test_sort_with_nan_does_not_panic() {
        let mut values = [3.0_f32, f32::NAN, 1.0, f32::NAN, 2.0, f32::NAN, 0.5];
        values.sort_by(|a, b| safe_float_cmp(*a, *b));
        // NaN values should sort to the end (NaN > all numbers)
        assert!(values[0..4].iter().all(|v| !v.is_nan()));
        assert!(values[4..].iter().all(|v| v.is_nan()));
    }

    /// Verify transitivity: if a < b and b < c then a < c.
    /// The previous `partial_cmp().unwrap_or(Equal)` pattern violated this
    /// when NaN was involved, causing Rust's sort to panic.
    #[test]
    fn test_safe_float_cmp_transitivity() {
        let a = 1.0_f32;
        let b = 2.0_f32;
        let nan = f32::NAN;

        // a < b
        assert_eq!(safe_float_cmp(a, b), Ordering::Less);
        // b < NaN
        assert_eq!(safe_float_cmp(b, nan), Ordering::Less);
        // Therefore a < NaN (transitivity)
        assert_eq!(safe_float_cmp(a, nan), Ordering::Less);
    }

    /// Cells in the same tabular row with slightly-different Y values
    /// must stay together and be ordered by X, not interleaved with
    /// cells from other rows.
    #[test]
    fn test_row_aware_span_cmp_tolerates_y_jitter() {
        // Row 1 at y ≈ 100 with small per-cell jitter.
        // Row 2 at y ≈ 86 (14pt leading below).
        // A strict Y sort would interleave them because some row-1
        // cells have lower Y than some row-2 cells.
        #[derive(Debug, Clone, Copy)]
        struct Cell {
            y: f32,
            x: f32,
            id: &'static str,
        }
        let mut cells = [
            Cell {
                y: 100.5,
                x: 50.0,
                id: "r1-c1",
            },
            Cell {
                y: 99.7,
                x: 150.0,
                id: "r1-c2",
            },
            Cell {
                y: 100.2,
                x: 250.0,
                id: "r1-c3",
            },
            Cell {
                y: 86.4,
                x: 50.0,
                id: "r2-c1",
            },
            Cell {
                y: 85.8,
                x: 150.0,
                id: "r2-c2",
            },
            Cell {
                y: 86.1,
                x: 250.0,
                id: "r2-c3",
            },
        ];
        cells.sort_by(|a, b| row_aware_span_cmp(a.y, a.x, b.y, b.x));
        let order: Vec<&str> = cells.iter().map(|c| c.id).collect();
        assert_eq!(
            order,
            vec!["r1-c1", "r1-c2", "r1-c3", "r2-c1", "r2-c2", "r2-c3"],
            "cells from the same row must stay contiguous and X-sorted"
        );
    }

    /// Row-aware comparator must still put distinct-leading rows in
    /// top-to-bottom reading order.
    #[test]
    fn test_row_aware_span_cmp_distinct_rows_descending() {
        let mut rows = [
            (100.0f32, 0.0f32, "top"),
            (50.0, 0.0, "middle"),
            (10.0, 0.0, "bottom"),
        ];
        rows.sort_by(|a, b| row_aware_span_cmp(a.0, a.1, b.0, b.1));
        assert_eq!(rows[0].2, "top");
        assert_eq!(rows[1].2, "middle");
        assert_eq!(rows[2].2, "bottom");
    }

    /// The comparator is used by sort_by, which requires a valid total
    /// order. Run a randomized stress test to confirm no transitivity
    /// panics.
    #[test]
    fn test_row_aware_span_cmp_is_total_order() {
        let mut v: Vec<(f32, f32)> = (0..200)
            .map(|i| ((i as f32) * 0.73, ((i * 17) % 500) as f32))
            .collect();
        v.sort_by(|a, b| row_aware_span_cmp(a.0, a.1, b.0, b.1));
    }

    /// The RTL variant keeps rows top-to-bottom but orders
    /// X *descending* (right-to-left) within a row — a pure-RTL line's
    /// logical reading order.
    /// Two spans in one band at the same x still order by baseline.
    #[test]
    fn test_sub_band_baseline_difference_still_decides() {
        assert_eq!(
            row_aware_span_cmp(98.36, 232.08, 98.21, 232.08),
            Ordering::Less,
            "one band, one x: the baseline must decide, or sort stability does"
        );
        assert_eq!(row_aware_span_cmp(98.21, 232.08, 98.36, 232.08), Ordering::Greater);
    }

    /// The banding still does its job: within a band, x decides whatever
    /// the baselines are doing. This is the case banding exists for and the
    /// tiebreak must not disturb it.
    #[test]
    fn test_x_still_decides_within_a_band() {
        assert_eq!(row_aware_span_cmp(98.36, 100.0, 98.21, 200.0), Ordering::Less);
        assert_eq!(row_aware_span_cmp(98.21, 100.0, 98.36, 200.0), Ordering::Less);
    }

    /// `row_band_then_x` deliberately stops before the baseline, so a
    /// caller sorting on a synthetic key can apply its own tiebreak on the
    /// real geometry. The two comparators must differ in exactly this way,
    /// or the split has no effect and the hazard comes back.
    #[test]
    fn test_band_and_x_comparator_leaves_a_same_x_tie_open() {
        assert_eq!(row_band_then_x(98.21, 232.08, 98.36, 232.08), Ordering::Equal);
        assert_eq!(row_aware_span_cmp(98.21, 232.08, 98.36, 232.08), Ordering::Greater);
        // Wherever x differs the two agree, so swapping one for the other
        // moves nothing except the tie.
        assert_eq!(
            row_band_then_x(98.36, 100.0, 98.21, 200.0),
            row_aware_span_cmp(98.36, 100.0, 98.21, 200.0)
        );
    }

    /// Two spans in one row share a row key — that is what the key is
    /// for — so any tiebreak read back from it compares them equal and
    /// hands their order to the sequence they arrived in. A space-only run
    /// drawn a fifth of a point under a heading, at the same left edge and
    /// emitted first, then sorted ahead of the heading's own text and broke
    /// a two-line section title into body text plus its last word.
    ///
    /// The row key settles the band and `x`; the baseline the page draws
    /// settles what is left.
    #[test]
    fn test_shared_row_key_leaves_the_baseline_to_decide() {
        use crate::model::TextSpan;
        let span = |y: f32, text: &str| TextSpan {
            text: text.to_string(),
            bbox: crate::geometry::Rect::new(36.0, y, 100.0, 12.0),
            font_size: 12.0,
            ..Default::default()
        };
        // Emitted in the order a producer drew them: the space first.
        let spans = vec![span(745.73, " "), span(745.93, "Section Title")];
        let idx: Vec<usize> = (0..spans.len()).collect();
        let key = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(key[0], key[1], "the two runs are one row, so the hazard this guards is real");

        // Ordering on the key alone cannot separate them.
        assert_eq!(row_band_then_x_axis(0.0, key[0], 36.0, 0.0, key[1], 36.0), Ordering::Equal);
        // Adding the drawn baseline does, and puts the heading first.
        let ordered = row_band_then_x_axis(0.0, key[0], 36.0, 0.0, key[1], 36.0)
            .then_with(|| safe_float_cmp(spans[1].bbox.y, spans[0].bbox.y));
        assert_eq!(
            ordered,
            Ordering::Greater,
            "the run drawn higher on the page must be read first"
        );
    }

    /// A different band still wins over x.
    #[test]
    fn test_different_band_still_wins_over_x() {
        assert_eq!(row_aware_span_cmp(120.0, 400.0, 98.0, 50.0), Ordering::Less);
    }

    /// Identical geometry is genuinely equal — the comparator must not
    /// invent an order where there is no evidence for one.
    #[test]
    fn test_identical_geometry_is_equal() {
        assert_eq!(row_aware_span_cmp(98.36, 232.08, 98.36, 232.08), Ordering::Equal);
    }

    #[test]
    fn test_row_aware_span_cmp_rtl_within_row_is_descending() {
        // Same row (Y within band), laid out left-to-right by X.
        let mut row = [
            (100.0f32, 10.0f32, "leftmost"),
            (100.0, 50.0, "mid"),
            (100.0, 90.0, "rightmost"),
        ];
        row.sort_by(|a, b| row_aware_span_cmp_rtl(a.0, a.1, b.0, b.1));
        // Rightmost (highest X) reads first in RTL.
        assert_eq!(["rightmost", "mid", "leftmost"], [row[0].2, row[1].2, row[2].2]);
    }

    /// Rows still order top-to-bottom regardless of the within-row flip.
    #[test]
    fn test_row_aware_span_cmp_rtl_rows_top_to_bottom() {
        let mut rows = [
            (10.0f32, 0.0f32, "bottom"),
            (100.0, 0.0, "top"),
            (50.0, 0.0, "middle"),
        ];
        rows.sort_by(|a, b| row_aware_span_cmp_rtl(a.0, a.1, b.0, b.1));
        assert_eq!(["top", "middle", "bottom"], [rows[0].2, rows[1].2, rows[2].2]);
    }

    /// Must be a valid total order for `sort_by` (no transitivity panic).
    #[test]
    fn test_row_aware_span_cmp_rtl_is_total_order() {
        let mut v: Vec<(f32, f32)> = (0..200)
            .map(|i| ((i as f32) * 0.73, ((i * 17) % 500) as f32))
            .collect();
        v.sort_by(|a, b| row_aware_span_cmp_rtl(a.0, a.1, b.0, b.1));
    }

    /// Sort a large array with mixed NaN/normal values to stress-test.
    #[test]
    fn test_sort_stress_with_nan() {
        let mut values: Vec<f32> = (0..100).map(|i| i as f32).collect();
        // Insert NaN at various positions
        for i in (0..100).step_by(7) {
            values[i] = f32::NAN;
        }
        // Must not panic
        values.sort_by(|a, b| safe_float_cmp(*a, *b));
    }

    #[test]
    fn test_safe_prefix_ascii() {
        assert_eq!(safe_prefix("hello", 3), "hel");
        assert_eq!(safe_prefix("hello", 10), "hello");
        assert_eq!(safe_prefix("", 5), "");
        assert_eq!(safe_prefix("hi", 0), "");
    }

    #[test]
    fn test_safe_prefix_multibyte() {
        let text = "✚✳★✵"; // 4 × 3-byte chars = 12 bytes
        assert_eq!(safe_prefix(text, 10), "✚✳★"); // rounds down from 10 to 9
        assert_eq!(safe_prefix(text, 9), "✚✳★"); // exact boundary
        assert_eq!(safe_prefix(text, 12), "✚✳★✵"); // full string
    }

    #[test]
    fn test_safe_suffix_ascii() {
        assert_eq!(safe_suffix("hello", 3), "llo");
        assert_eq!(safe_suffix("hello", 10), "hello");
        assert_eq!(safe_suffix("", 5), "");
        assert_eq!(safe_suffix("hi", 0), "");
    }

    #[test]
    fn test_safe_suffix_multibyte() {
        let text = "AB✚✳★✵"; // 14 bytes: A(0) B(1) ✚(2..5) ✳(5..8) ★(8..11) ✵(11..14)
                             // 14 - 10 = 4, byte 4 is inside ✚ → rounds up to 5
        assert_eq!(safe_suffix(text, 10), "✳★✵");
    }

    /// Runs drawn in `order` (their `sequence`), each `(text, x, width, y, size)`.
    fn drawn(runs: &[(&str, f32, f32, f32, f32)], order: &[usize]) -> Vec<crate::model::TextSpan> {
        runs.iter()
            .zip(order)
            .map(|(&(t, x, w, y, s), &q)| {
                let mut span = sized_at(t, x, w, y, s);
                span.sequence = q;
                span
            })
            .collect()
    }

    /// A list `( K, ∂, ∂` and the sentence going on after it share one
    /// baseline (580.86, 10.91 pt); a bar accent of the same size rides
    /// 2.88 pt up over the last item, ending 1.06 pt past it. The sentence's
    /// runs are on the list's row, not the bar's.
    #[test]
    fn test_runs_on_a_baseline_stay_on_its_row_past_a_raised_bar() {
        let spans = drawn(
            &[
                ("=", 479.38, 5.94, 593.81, 10.91),
                ("(", 126.67, 4.85, 580.86, 10.91),
                ("K, ∂, ∂", 131.52, 29.66, 580.86, 10.91),
                ("¯", 156.77, 5.45, 583.74, 10.91),
                (", are motilusan ", 166.64, 70.48, 580.86, 10.91),
                ("epovidager obi nutefalomi:", 238.28, 119.89, 580.86, 10.91),
            ],
            &[0, 1, 2, 5, 7, 13],
        );
        let all: Vec<usize> = (0..spans.len()).collect();
        let row = snap_baselines_to_rows(&spans, &all);
        assert_eq!(row[4], row[1], "the sentence goes on on the list's row: {row:?}");
        assert_eq!(row[5], row[1], "the sentence goes on on the list's row: {row:?}");
    }

    /// `R(1) =` is followed by a tilde drawn 2.8 pt over the line (9.96 pt)
    /// at the equals sign's x, then `E` with a raised `¹` and the rest of the
    /// sentence on the baseline: every run on the baseline is one row.
    #[test]
    fn test_a_tilde_over_an_equals_sign_leaves_its_line_one_row() {
        let spans = drawn(
            &[
                ("ka", 548.18, 7.13, 360.54, 9.96),
                ("remotilusane povidag ero ", 56.69, 316.21, 349.08, 9.96),
                ("umeka", 373.51, 22.02, 349.08, 9.96),
                ("R(1) =", 398.63, 30.72, 349.08, 9.96),
                ("∼", 421.6, 7.75, 351.88, 9.96),
                ("E", 432.12, 6.11, 349.08, 9.96),
                ("¹", 438.8, 3.97, 352.7, 6.97),
                ("mot ilusane. Pov ", 446.37, 76.88, 349.08, 9.96),
                ("idagero", 523.86, 31.44, 349.08, 9.96),
            ],
            &[0, 1, 21, 22, 23, 25, 26, 27, 33],
        );
        let all: Vec<usize> = (0..spans.len()).collect();
        let row = snap_baselines_to_rows(&spans, &all);
        for k in [3, 5, 7, 8] {
            assert_eq!(row[k], row[2], "run {k} is on the line's row: {row:?}");
        }
    }

    /// A norm `kar` (11.96 pt) followed by its subscript group: `E` 7.97 pt
    /// set 2.52 pt low, a stacked `1` over `0` (5.98 pt), `(Ω)` 7.97 pt, then
    /// `=` back on the baseline. The subscript group is moved onto the norm's
    /// row; the raised `1` does not take the row alone.
    #[test]
    #[ignore = "open: a stacked script pair splits its base off the line"]
    fn test_a_subscript_group_with_a_stacked_pair_joins_its_base_row() {
        let spans = drawn(
            &[
                ("kar", 238.32, 18.72, 172.8, 11.96),
                ("E", 257.04, 6.96, 170.28, 7.97),
                ("1", 264.6, 3.6, 173.04, 5.98),
                ("0", 264.0, 3.6, 167.76, 5.98),
                ("(Ω)", 268.68, 12.6, 170.28, 7.97),
                ("=", 285.12, 9.12, 172.8, 11.96),
            ],
            &[0, 3, 4, 5, 6, 7],
        );
        let all: Vec<usize> = (0..spans.len()).collect();
        let row = snap_baselines_to_rows(&spans, &all);
        assert_eq!(row[1], row[0], "the letter is on the norm's row: {row:?}");
        assert_eq!(row[4], row[0], "the argument is on the norm's row: {row:?}");
    }

    /// A sentence line (9.96 pt, baseline 154.12) over a formula line
    /// (142.17) whose radical sign, the same size, is drawn 8.24 pt above the
    /// formula's baseline and 3.71 pt under the sentence's. A glyph of the
    /// line's own size that far off its baseline is not on that row.
    #[test]
    #[ignore = "open: a tall radical is read into the line above it"]
    fn test_a_radical_of_the_body_size_off_the_baseline_is_not_on_that_row() {
        let spans = drawn(
            &[
                ("ka REM ", 54.0, 35.89, 154.12, 9.96),
                (
                    "otilus. An epovida g erobinute falomipe surakod en ",
                    91.39,
                    223.79,
                    154.12,
                    9.96,
                ),
                (
                    "ibatuvolegasirume karemotil usa-nepov idag erobin utefalo",
                    316.69,
                    245.4,
                    154.12,
                    9.96,
                ),
                ("mi Pes.", 54.0, 28.85, 142.17, 9.96),
                ("/", 307.99, 4.98, 142.17, 9.96),
                ("√", 312.97, 8.3, 150.41, 9.96),
            ],
            &[0, 4, 20, 31, 34, 35],
        );
        let all: Vec<usize> = (0..spans.len()).collect();
        let row = snap_baselines_to_rows(&spans, &all);
        assert_ne!(row[5], row[1], "the radical is not on the sentence's row: {row:?}");
    }

    /// A 7.82 pt figure label sits 3.54 pt above a 9.96 pt body line that
    /// ends in a hyphen, 107 pt right of the line's end. It touches no run of
    /// the line, so it is not one of its scripts and not on its row.
    #[test]
    #[ignore = "open: a figure label beside a hyphenated line end keeps the word apart"]
    fn test_a_label_far_past_a_lines_end_is_not_on_its_row() {
        let spans = drawn(
            &[
                ("Karemotil Usane", 364.95, 54.12, 702.67, 7.82),
                ("pov idagero binutefal om ipesu rakod-", 108.0, 150.09, 699.13, 9.96),
                ("enib atuvol. Egas, irumekar emotil usa", 108.0, 148.43, 688.22, 9.96),
            ],
            &[0, 1, 12],
        );
        let all: Vec<usize> = (0..spans.len()).collect();
        let row = snap_baselines_to_rows(&spans, &all);
        assert_ne!(row[0], row[1], "the label is not on the line's row: {row:?}");
    }

    /// A 10.91 pt line holds a barless inline fraction: a 7.97 pt numerator
    /// raised 4.32 pt and a 7.97 pt denominator lowered 3.72 pt over the same
    /// x span. Numerator and denominator are not one row.
    #[test]
    #[ignore = "open: a barless inline fraction is read glyph by glyph across its parts"]
    fn test_a_barless_fractions_numerator_and_denominator_are_two_rows() {
        let spans = drawn(
            &[
                ("·", 342.12, 3.02, 264.48, 10.91),
                ("g", 354.36, 3.92, 268.8, 7.97),
                ("−", 362.28, 6.58, 268.8, 7.97),
                ("1", 368.88, 4.23, 268.8, 7.97),
                ("-oBIN ute", 386.4, 48.0, 264.48, 10.91),
                ("e", 348.72, 3.92, 260.76, 7.97),
                ("+", 356.64, 6.58, 260.76, 7.97),
                ("r", 363.24, 4.41, 260.76, 7.97),
                ("−", 367.92, 6.58, 260.76, 7.97),
                ("1", 374.52, 4.23, 260.76, 7.97),
            ],
            &[7, 8, 10, 11, 17, 12, 13, 14, 15, 16],
        );
        let all: Vec<usize> = (0..spans.len()).collect();
        let row = snap_baselines_to_rows(&spans, &all);
        assert_ne!(row[1], row[5], "numerator and denominator are two rows: {row:?}");
    }

    /// A superscript set between two pieces of a smaller row under a line
    /// (a name `G`, its `0` lowered and its `1` raised, then `(V)`) goes
    /// with that row and not up to the line above it.
    #[test]
    fn test_a_superscript_over_two_pieces_of_a_lower_row_stays_with_that_row() {
        let spans = vec![
            sized_at("|u|", 200.0, 18.0, 500.0, 12.0),
            sized_at("G", 219.0, 7.0, 497.0, 8.0),
            sized_at("0", 226.0, 3.5, 494.5, 6.0),
            sized_at("1", 226.5, 3.5, 500.5, 6.0),
            sized_at("(V)", 230.0, 12.5, 497.0, 8.0),
            sized_at("=", 246.0, 9.0, 500.0, 12.0),
            sized_at("5", 258.0, 7.0, 500.0, 12.0),
        ];
        // As the rows leave it: the name's pieces on one row, the `1` alone
        // on a baseline of its own, nearer the line above than the name's.
        let idx: Vec<usize> = (0..spans.len()).collect();
        let mut rows: Vec<f32> = spans.iter().map(|s| s.bbox.y).collect();
        let mut seeds = idx.clone();
        for p in [2, 4] {
            rows[p] = rows[1];
            seeds[p] = 1;
        }
        keep_a_glyph_between_pieces_of_a_line(&spans, &idx, &mut rows, &mut seeds);
        assert_eq!(rows[3], rows[1], "the superscript left its row: {rows:?}");
        assert_eq!(seeds[3], 1, "{seeds:?}");
    }

    /// A subscript on its base's row stays there, though an accent over the
    /// base ends where the subscript begins: a letter with a tilde over it
    /// and the subscript `12` after it, three times along a row, is read
    /// with the subscripts on the letters' row, not the accents'.
    #[test]
    fn test_a_subscript_on_its_base_row_is_not_moved_to_an_accent_over_the_base() {
        let mut spans = Vec::new();
        for x in [100.0_f32, 160.0, 220.0] {
            spans.push(run(x + 1.5, 5.5, 503.0, 11.0, "~"));
        }
        let base = spans.len();
        for x in [100.0_f32, 160.0, 220.0] {
            spans.push(run(x, 8.5, 500.0, 11.0, "P"));
        }
        let subs = spans.len();
        for (x, t) in [(100.0_f32, "12"), (160.0, "22"), (220.0, "32")] {
            spans.push(run(x + 8.5, 8.5, 498.5, 8.0, t));
        }
        spans.push(run(250.0, 30.0, 500.0, 11.0, "= 0"));
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        for k in subs..subs + 3 {
            assert_eq!(
                rows[k], rows[base],
                "`{}` is on the letters' row; got {rows:?}",
                spans[k].text
            );
        }
    }

    /// A lone operator carries no script. A fraction's denominator `b2/n`
    /// begins where a minus sign ends, smaller and lower, beside the rows of
    /// a stacked fraction earlier on the line: it stays on its own row, not
    /// lifted onto the line as the minus sign's subscript.
    #[test]
    fn test_a_denominator_after_an_operator_is_not_its_script() {
        let mut spans = vec![
            run(200.0, 16.0, 300.0, 11.0, "2 +"),
            run(220.0, 5.5, 304.0, 8.0, "a"),
            run(225.5, 6.5, 304.0, 8.0, "-"),
            run(232.0, 5.0, 304.0, 8.0, "b"),
            run(220.0, 5.5, 296.0, 8.0, "a"),
            run(225.5, 6.5, 296.0, 8.0, "+"),
            run(232.0, 5.0, 296.0, 8.0, "b"),
            run(240.0, 17.0, 300.0, 11.0, "log"),
            run(260.0, 8.5, 300.0, 11.0, "-"),
            run(277.0, 4.0, 304.0, 8.0, "2"),
            run(290.0, 4.0, 300.0, 11.0, "("),
            run(294.0, 9.0, 300.0, 11.0, "Y"),
        ];
        for k in 0..6 {
            let y = 360.0 - 14.0 * k as f32 - if k > 2 { 80.0 } else { 0.0 };
            spans.push(run(72.0, 400.0, y, 11.0, "a plain line of words near the formula"));
        }
        let script = spans.len();
        spans.push(run(268.5, 5.0, 296.0, 8.0, "b"));
        spans.push(run(273.5, 3.5, 296.0, 5.0, "2"));
        let rest = spans.len();
        spans.push(run(277.0, 9.5, 296.0, 8.0, "/n"));
        let idx: Vec<usize> = (0..spans.len()).collect();
        let rows = snap_baselines_to_rows(&spans, &idx);
        assert_eq!(rows[script], rows[rest], "`b` is on the row of `/n`; got {rows:?}");
    }

    /// An exponent group of five small runs raised over a line, and past the
    /// equals sign a second group: a letter set higher with small scripts of
    /// its own. Every run of the first group is on one row; its last runs do
    /// not join the second group.
    #[test]
    fn test_an_exponent_group_keeps_its_runs_on_one_row() {
        let spans = drawn(
            &[
                (") = (", 200.0, 24.0, 500.0, 10.0),
                ("-", 224.0, 8.0, 500.0, 10.0),
                ("1)", 232.0, 9.0, 500.0, 10.0),
                ("|", 241.0, 2.5, 504.0, 7.0),
                ("B", 243.5, 6.5, 504.0, 7.0),
                ("n{", 250.0, 9.5, 504.0, 7.0),
                ("q", 259.5, 4.5, 504.0, 7.0),
                ("}|", 264.0, 6.5, 504.0, 7.0),
                ("e", 271.0, 4.5, 500.0, 10.0),
                ("=", 305.0, 8.0, 500.0, 10.0),
                ("m", 328.0, 4.5, 506.0, 10.0),
                ("P", 333.0, 6.5, 504.0, 7.0),
                ("u{", 340.0, 9.5, 504.0, 7.0),
            ],
            &[10, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26],
        );
        let all: Vec<usize> = (0..spans.len()).collect();
        let row = snap_baselines_to_rows(&spans, &all);
        assert_eq!(row[6], row[3], "the group's later runs share its row: {row:?}");
        assert_eq!(row[7], row[3], "the group's later runs share its row: {row:?}");
    }
}
