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
    if let Some((rows, seeds)) = rows_set_apart(all_spans, indices) {
        return (rows, seeds, vec![false; indices.len()]);
    }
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
    if let Some(rows) = rows_set_apart(all_spans, indices) {
        return rows;
    }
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

/// The rows of runs already set in rows: every run upright, unraised, inked
/// and as drawn; the runs of one row of one size, on one baseline exactly,
/// one after another; each row's boxes wholly under the row above; and rows
/// further apart than the snap tolerance and than the em of the row above, the
/// furthest a run is moved into a gap of the line under it. Then no run is
/// within reach of another row, none is a script of another, and each is on the row its baseline says, seeded by the row's first run: what
/// [`snap_rows_impl`] finds, without looking. `None` where any of that does
/// not hold.
fn rows_set_apart(
    all_spans: &[crate::model::TextSpan],
    indices: &[usize],
) -> Option<(Vec<f32>, Vec<usize>)> {
    /// How far two runs of a row may overlap and stand side by side: the
    /// least overlap [`snap_rows_impl`] takes for one drawn over the other.
    const MAX_OVERLAP_PT: f32 = 2.0;
    let set_plainly = |s: &crate::model::TextSpan| {
        s.rotation_degrees == 0.0
            && s.text_rise == 0.0
            && s.snap_shift == 0.0
            && s.drawn_parts.is_empty()
            && s.font_size.is_finite()
            && s.bbox.x.is_finite()
            && s.bbox.y.is_finite()
            && s.bbox.width.is_finite()
            && s.bbox.width >= 0.0
            && s.bbox.height.is_finite()
            && s.bbox.height > ROW_BAND_TOLERANCE_PT
            && s.text.chars().next().is_some_and(|c| !c.is_whitespace())
    };
    let runs = || indices.iter().map(|&i| &all_spans[i]);
    if !runs().all(set_plainly) {
        return None;
    }
    let mut order: Vec<usize> = (0..indices.len()).collect();
    let y = |k: usize| all_spans[indices[k]].bbox.y;
    if !runs().is_sorted_by(|a, b| a.bbox.y >= b.bbox.y) {
        order.sort_by(|&a, &b| safe_float_cmp(y(b), y(a)));
    }
    let mut rows = vec![0.0f32; indices.len()];
    let mut seeds = vec![0usize; indices.len()];
    // The open row: its first run, the furthest right edge and the lowest top
    // in it; and the baseline, em and lowest top of the row above.
    let mut row: Option<(usize, f32, f32)> = None;
    let mut above = (f32::INFINITY, 1.0f32, f32::INFINITY);
    for k in order {
        let s = &all_spans[indices[k]];
        let right = s.bbox.x + s.bbox.width;
        let top = s.bbox.y + s.bbox.height;
        let seed = match row {
            Some((seed, reached, lowest)) if all_spans[seed].bbox.y == s.bbox.y => {
                let first = &all_spans[seed];
                if s.font_size != first.font_size || reached - s.bbox.x > MAX_OVERLAP_PT {
                    return None;
                }
                row = Some((seed, reached.max(right), lowest.min(top)));
                seed
            },
            _ => {
                if let Some((seed, _, lowest)) = row {
                    let first = &all_spans[seed];
                    above = (first.bbox.y, first.font_size.max(1.0), lowest);
                }
                row = Some((indices[k], right, top));
                indices[k]
            },
        };
        let (over, em, lowest) = above;
        let apart = over - s.bbox.y;
        // The tops are compared as well as the baselines: far from the origin
        // a sum rounds by more than the tolerance.
        if top > over
            || apart < em
            || apart <= ROW_BAND_TOLERANCE_PT
            || lowest - top <= ROW_BAND_TOLERANCE_PT
        {
            return None;
        }
        rows[k] = all_spans[seed].bbox.y;
        seeds[k] = seed;
    }
    #[cfg(test)]
    {
        let searched = snap_probe::paused(|| snap_rows_impl(all_spans, indices, None));
        assert_eq!((&rows, &seeds), (&searched.0, &searched.1), "rows set apart");
    }
    Some((rows, seeds))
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
            past_pen,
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
        for glyph in past_pen {
            for v in [glyph.x, glyph.y, glyph.width, glyph.height] {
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
        // into `out`; the cursor is left past them. `false` when they are more
        // than `FEW_AT_ONE_VALUE`, and some of them are not read.
        fn take_value(&mut self, v: f32, out: &mut Vec<PlacedAt>) -> bool {
            out.clear();
            let at_v = |p: &&PlacedAt| p.0.total_cmp(&v) == Ordering::Equal;
            match self {
                Cursor::Up(c) => {
                    while let Some(p) = c.next_if(at_v) {
                        out.push(*p);
                        if out.len() > FEW_AT_ONE_VALUE {
                            return false;
                        }
                    }
                },
                Cursor::Down(c) => {
                    while let Some(p) = c.next_if(at_v) {
                        out.push(*p);
                        if out.len() > FEW_AT_ONE_VALUE {
                            return false;
                        }
                    }
                    out.reverse();
                },
            }
            true
        }
        // The cursor, set past every entry at value `v` of `set`.
        fn past<'s>(&self, set: &'s std::collections::BTreeSet<PlacedAt>, v: f32) -> Cursor<'s> {
            use std::ops::Bound::{Excluded, Unbounded};
            match self {
                Cursor::Up(_) => Cursor::Up(
                    set.range((Excluded(PlacedAt(v, usize::MAX, usize::MAX)), Unbounded))
                        .peekable(),
                ),
                Cursor::Down(_) => Cursor::Down(set.range(..PlacedAt(v, 0, 0)).rev().peekable()),
            }
        }
    }
    // A frontier: one set, one direction, and the value it reads next.
    struct Frontier<'a> {
        set: &'a std::collections::BTreeSet<PlacedAt>,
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
                set,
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
        // Thousands of runs may be drawn at one place, and the first row there is
        // most often the only one looked at: the others are passed over.
        let (few, many) = if f.cursor.take_value(v, &mut entries) {
            (Some(entries.iter()), None)
        } else {
            crate::work::add(crate::work::Work::RowSeeks, 2);
            f.cursor = f.cursor.past(f.set, v);
            let all = PlacedAt(v, 0, 0)..=PlacedAt(v, usize::MAX, usize::MAX);
            (None, Some(f.set.range(all)))
        };
        f.next = f.cursor.peek().filter(|&w| in_reach(w, f.lo, f.hi));
        for p in few.into_iter().flatten().chain(many.into_iter().flatten()) {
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

/// The entries of one value that [`rows_nearest`] gathers; where there are more, they are
/// sought and read one by one.
const FEW_AT_ONE_VALUE: usize = 16;

/// Work counter for the row-snapping tests: the members of every candidate
/// row a run is measured against.
#[cfg(test)]
#[path = "_tests/rows__snap_probe.rs"]
pub(crate) mod snap_probe;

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
///
/// Each group holds its ends by band of the baseline their row was seeded at, which is where
/// a row in the window of a run is looked for: on a tall page whose lines start at the same
/// few places, every row has an end at the start of every run.
type EndsBySize = std::collections::BTreeMap<i32, (f32, EndsByBand)>;
type EndsByBand = std::collections::BTreeMap<i64, std::collections::BTreeSet<PlacedAt>>;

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
    // No run's window is higher than twice this, so it meets three bands at most. (`as`
    // takes a baseline past every band to the last, and none is asked for where it is NaN.)
    let band_height = ROW_BAND_TOLERANCE_PT + 2.0 * h_max;
    let seed_band = |base: f32| (base / band_height).floor() as i64;
    // Adds the end of run `i` of row `r`, seeded at `seed`, to a set of ends by size group.
    let enter_end = |ends_by: &mut EndsBySize, i: usize, r: usize, seed: f32| {
        let s = &all_spans[i];
        let group = ends_by
            .entry(size_group(s.font_size))
            .or_insert((1.0, EndsByBand::new()));
        if !s.font_size.is_nan() {
            group.0 = group.0.max(s.font_size);
        }
        // An end set is read for the rows it reaches (`rows_near` reads
        // the end and the row), so a row's ends at one place are one entry:
        // runs stacked at one point no longer read as many entries as runs.
        let run = if keep_every_end() { i } else { 0 };
        group.1.entry(seed_band(seed)).or_default().insert(PlacedAt(
            s.bbox.x + s.bbox.width,
            run,
            r,
        ));
    };
    let place = |by_base: &mut std::collections::BTreeSet<PlacedAt>,
                 by_top: &mut std::collections::BTreeSet<PlacedAt>,
                 by_end: &mut Option<EndsBySize>,
                 by_end_able: &mut EndsBySize,
                 i: usize,
                 (r, seed): (usize, f32),
                 new_edges: bool,
                 continuable: bool| {
        if new_edges {
            let (b, t) = edges(i);
            by_base.insert(PlacedAt(b, i, r));
            by_top.insert(PlacedAt(t, i, r));
        }
        if let Some(by_end) = by_end {
            crate::work::add(crate::work::Work::EndEntries, 1);
            enter_end(by_end, i, r, seed);
        }
        if continuable && end_can_continue(i) {
            enter_end(by_end_able, i, r, seed);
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
            // A character that is a bracket's piece says so itself, however
            // far apart the pieces of a brace stretched over many lines are.
            // One alone in its column is no stack: some faces draw a whole
            // tall bracket as one glyph and call it by a piece's name.
            let piece = |i: usize| {
                let mut ink = all_spans[i].text.trim().chars();
                ink.next().filter(|c| {
                    ink.next().is_none()
                        && matches!(c, '\u{239B}'..='\u{23AE}' | '\u{23B0}'..='\u{23B3}')
                })
            };
            let mut out: std::collections::HashSet<usize> = std::collections::HashSet::new();
            for column in by_column.values().filter(|c| c.len() > 1) {
                let first = column.iter().find_map(|&i| piece(i));
                if column
                    .iter()
                    .any(|&i| piece(i).is_some_and(|c| Some(c) != first))
                {
                    out.extend(column.iter().copied().filter(|&i| piece(i).is_some()));
                }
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
            // The rows with an end near `x_i`, of those that can be in the window.
            let bands = if full_gathering() {
                Some((i64::MIN, i64::MAX))
            } else {
                (lo_b <= hi_b).then(|| (seed_band(lo_b), seed_band(hi_b)))
            };
            let ends_near =
                |ends: &EndsByBand, reach: f32, near: &mut Vec<usize>, seen: &mut [u32]| {
                    let Some((first, last)) = bands else { return };
                    for ends in ends.range(first..=last).map(|(_, ends)| ends) {
                        rows_near(ends, x_i, reach, near, seen, lookup);
                    }
                };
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
                                    enter_end(&mut built, m, r, seed_base[r]);
                                }
                            }
                            built
                        });
                        for (largest, ends) in by_end.values() {
                            let reach = 0.15 * size_i.max(*largest).max(1.0);
                            ends_near(ends, reach, &mut reachable, &mut row_seen);
                        }
                    } else if end_can_continue(i) {
                        for (largest, ends) in by_end_able.values() {
                            if size_i.partial_cmp(largest) != Some(std::cmp::Ordering::Less) {
                                continue;
                            }
                            let reach = 0.15 * size_i.max(*largest).max(1.0);
                            ends_near(ends, reach, &mut reachable, &mut row_seen);
                        }
                        for (largest, ends) in by_end_scripts.values() {
                            let reach = 0.15 * size_i.max(*largest).max(1.0);
                            ends_near(ends, reach, &mut reachable, &mut row_seen);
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
                        (r, seed_base[r]),
                        new_edges,
                        true,
                    );
                    note_member(&mut row_max_size[r], &mut row_max_right[r], i);
                    if continued.is_some() {
                        placed_as_script.insert(i);
                        row_has_script[r] = true;
                        if end_can_continue(i) {
                            enter_end(&mut by_end_scripts, i, r, seed_base[r]);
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
                        (r, base_i),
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
#[path = "_tests/rows__stack_probe.rs"]
mod stack_probe;

/// Total-order wrapper over `f32` for use as a sort key. For finite values
/// `total_cmp` is identical to `safe_float_cmp` / `partial_cmp`.
#[cfg(test)]
#[path = "_tests/rows__tests.rs"]
mod tests;
