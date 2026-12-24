//! Shared helpers: float comparison and medians, the row-band and
//! vertical-column ordering of boxes, the script-size constants, string
//! slicing at character boundaries. They name no run of text and no reading
//! or layout layer, so every layer may use them.

use std::cmp::Ordering;

/// A count of the elementary steps a bounded pass takes, so a test can
/// bound the work itself and not the time it takes on a loaded machine.
/// Counting is compiled in for tests only; `note` is a no-op otherwise.
pub(crate) mod work_count {
    #[cfg(test)]
    thread_local! {
        static STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// Count one step.
    #[inline(always)]
    pub(crate) fn note() {
        #[cfg(test)]
        STEPS.with(|c| c.set(c.get() + 1));
    }

    /// Steps counted on this thread since the last [`reset`].
    #[cfg(test)]
    pub(crate) fn steps() -> usize {
        STEPS.with(|c| c.get())
    }

    /// Start counting from zero on this thread.
    #[cfg(test)]
    pub(crate) fn reset() {
        STEPS.with(|c| c.set(0));
    }
}

/// Safely truncate a string to at most `max_bytes` from the start
/// without splitting a multi-byte UTF-8 character.
///
/// Returns the full string if it is shorter than `max_bytes`.
/// When truncation lands inside a multi-byte character, the boundary
/// is rounded **down** to the nearest char boundary (floor).
#[inline]
pub fn safe_prefix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Safely take the last `max_bytes` of a string without splitting
/// a multi-byte UTF-8 character.
///
/// Returns the full string if it is shorter than `max_bytes`.
/// When the computed start offset lands inside a multi-byte character,
/// the boundary is rounded **up** to the nearest char boundary (ceil).
#[inline]
pub fn safe_suffix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let start = s.len() - max_bytes;
    let mut safe_start = start;
    while safe_start < s.len() && !s.is_char_boundary(safe_start) {
        safe_start += 1;
    }
    &s[safe_start..]
}

/// Y-band tolerance used by `row_aware_span_cmp`.
///
/// Two spans whose top-Y differs by less than this amount are treated
/// as lying on the same row. Chosen to absorb typographic baseline
/// jitter for 10-12pt body text and glyph-cluster offsets in CJK
/// fonts without merging adjacent 14pt-leading lines.
pub const ROW_BAND_TOLERANCE_PT: f32 = 3.0;

/// Row-aware reading-order comparator for spans.
///
/// Sorts primarily by "row band" (top-Y quantized to
/// `ROW_BAND_TOLERANCE_PT`, larger Y first per PDF Spec ISO 32000-1:2008
/// §8.3.2.3) and secondarily by X (left-to-right within a row). This
/// keeps tabular layouts where cells in the same logical row have
/// slightly different Y values (font-metric jitter, superscripts, CJK
/// glyph centering) from being interleaved by a strict Y sort.
///
/// Uses `i32` band keys so the ordering is a valid total order —
/// comparing raw Y values with tolerance is non-transitive and would
/// break `sort_by`.
#[inline]
/// Row band descending, then `x` ascending. No baseline tiebreak.
///
/// Callers that sort on a *synthetic* key — one derived from a span's
/// position rather than read from it — want this rather than
/// `row_aware_span_cmp`, because a baseline tiebreak applied to a made-up
/// value decides an order from bookkeeping instead of from the page.
pub fn row_band_then_x(a_y: f32, a_x: f32, b_y: f32, b_x: f32) -> Ordering {
    // Non-finite Y (NaN/±Inf) cannot be quantized into an i32 band —
    // `as i32` saturates, collapsing distinct non-finite values into
    // the same band and reordering them unpredictably against finite
    // spans. Fall back to `safe_float_cmp` so non-finite values follow
    // the same NaN-last / total-order policy used everywhere else.
    if !a_y.is_finite() || !b_y.is_finite() {
        return safe_float_cmp(b_y, a_y).then_with(|| safe_float_cmp(a_x, b_x));
    }
    let band_a = (a_y / ROW_BAND_TOLERANCE_PT).round() as i32;
    let band_b = (b_y / ROW_BAND_TOLERANCE_PT).round() as i32;
    // Larger Y = higher on page → descending band order.
    band_b.cmp(&band_a).then_with(|| safe_float_cmp(a_x, b_x))
}

/// Reading order for two spans: row band descending, then `x` ascending,
/// then the baseline descending.
///
/// Without the third key, two spans sharing a band and an `x` compare
/// `Equal` and `sort_by`'s stability settles them — which is the XY-cut
/// leaf's incoming order, not reading order. Two OCR words from different
/// columns drawn at the same x, 0.15 pt apart, came out as
/// `who con- who lodge. was waiting`, a fragment injected mid-sentence.
///
/// `(band desc, x asc, y desc)` is a lexicographic composition of total
/// orders and changes nothing wherever `x` differs.
///
/// The baseline key is only meaningful when `a_y`/`b_y` are baselines the
/// page actually draws. A caller passing a synthetic key must use
/// `row_band_then_x` and apply its own tiebreak on the real geometry:
/// feeding a promoted label's `anchor + 1.0` in here let a bookkeeping
/// offset outrank a real baseline and put a wrapped table cell's
/// continuation line ahead of the line it continues.
pub fn row_aware_span_cmp(a_y: f32, a_x: f32, b_y: f32, b_x: f32) -> Ordering {
    row_band_then_x(a_y, a_x, b_y, b_x).then_with(|| safe_float_cmp(b_y, a_y))
}

/// Writing-axis quadrant, then row band, then `x`, with no baseline
/// tiebreak.
///
/// Row banding compares baselines along page-y and orders within a band
/// along page-x. Both only mean something for runs that share a writing
/// axis. ISO 32000-1:2008 §9.4.4: "Both the glyph's shape and its
/// displacement (horizontal or vertical) shall be interpreted in text
/// space", so a run at 90° to the body advances along a different page
/// axis — its `bbox.width` is an extent the body's x arithmetic cannot
/// compare against.
///
/// Without this, a rotated marginal stamp whose baseline happened to fall
/// inside a body line's 3 pt band sorted to the front of that band on x
/// (its origin is near the page edge) and was emitted *inside* the
/// sentence, with no separator because the gap test computed
/// `72 − (32 + 343.30)` between two perpendicular runs.
///
/// Quadrants rather than raw angles, so jitter around a right angle does
/// not split a group. Pages whose content is *dominantly* rotated are
/// rewritten into their reading frame upstream, which zeroes
/// `rotation_degrees`; there this key is constant and changes nothing. It
/// separates only a minority run that disagrees with its neighbours.
///
/// For callers ordering on a row key rather than on each span's own
/// baseline. Giving two spans the same row key is the point of such a key,
/// but it also makes them compare equal on any tiebreak read from that key,
/// which silently hands the order back to whatever sequence the spans
/// arrived in — a space-only run drawn 0.2 pt under a heading then came out
/// ahead of the heading and broke it in two. Pair this with a tiebreak on
/// the baseline the page actually draws.
pub fn row_band_then_x_axis(
    a_rot: f32,
    a_y: f32,
    a_x: f32,
    b_rot: f32,
    b_y: f32,
    b_x: f32,
) -> Ordering {
    quadrant_key(a_rot)
        .cmp(&quadrant_key(b_rot))
        .then_with(|| row_band_then_x(a_y, a_x, b_y, b_x))
}

/// [`row_band_then_x_axis`] over keys worked out once per run
/// ([`RowBandKey::of`]): the same order, without working out a run's
/// quadrant and band in every comparison.
#[derive(Clone, Copy, Debug)]
pub struct RowBandKey {
    quadrant: i32,
    /// The band of a finite `y`; `None` for a `y` that is no number.
    band: Option<i32>,
    y: f32,
    x: f32,
}

impl RowBandKey {
    /// The key of a run at rotation `rot`, row key `y` and reading `x`.
    pub fn of(rot: f32, y: f32, x: f32) -> Self {
        Self {
            quadrant: quadrant_key(rot),
            band: y
                .is_finite()
                .then_some((y / ROW_BAND_TOLERANCE_PT).round() as i32),
            y,
            x,
        }
    }

    /// `row_band_then_x_axis(a_rot, a_y, a_x, b_rot, b_y, b_x)`.
    pub fn cmp(&self, other: &Self) -> Ordering {
        self.quadrant
            .cmp(&other.quadrant)
            .then_with(|| match (self.band, other.band) {
                (Some(a), Some(b)) => b.cmp(&a).then_with(|| safe_float_cmp(self.x, other.x)),
                _ => safe_float_cmp(other.y, self.y).then_with(|| safe_float_cmp(self.x, other.x)),
            })
    }
}

/// Writing-axis bucket for a run's rotation: 0/90/180/270, or a distinct
/// bucket for anything that is not within half a degree of a right angle.
#[inline]
fn quadrant_key(rot: f32) -> i32 {
    crate::work::add(crate::work::Work::QuadrantKeys, 1);
    if !rot.is_finite() {
        return i32::MAX;
    }
    let norm = rot.rem_euclid(360.0);
    for (q, angle) in [(0, 0.0), (1, 90.0), (2, 180.0), (3, 270.0)] {
        if (norm - angle).abs() <= 0.5 || (norm - (angle + 360.0)).abs() <= 0.5 {
            return q;
        }
    }
    // Off-axis runs get their own bucket, ordered by angle so the result
    // stays a total order.
    4 + (norm as i32)
}

/// Right-to-left variant of [`row_aware_span_cmp`] (issues an earlier report/an earlier report).
///
/// Identical row banding (lines top-to-bottom), but orders spans
/// **right-to-left within a row** (X descending). A pure-RTL line's
/// logical reading order *is* its rightmost-first geometric order, so
/// sorting word-spans by descending X reconstructs logical order
/// directly from page geometry — independent of whether the producer
/// stored the run in visual or logical order. Used by the tagged
/// struct-tree assemblers, which otherwise have no span-order pass for
/// RTL (the untagged `reverse_rtl_visual_order_runs` is never reached
/// on tagged pages).
///
/// Retained as a tested geometric utility: the tagged RTL assembler now
/// orders pure-RTL spans via `document::PdfDocument::order_pure_rtl_spans`
/// (font-relative line grouping), which subsumes the fixed-band comparator,
/// so this has no production caller at present.
#[inline]
#[allow(dead_code)]
pub fn row_aware_span_cmp_rtl(a_y: f32, a_x: f32, b_y: f32, b_x: f32) -> Ordering {
    if !a_y.is_finite() || !b_y.is_finite() {
        return safe_float_cmp(b_y, a_y).then_with(|| safe_float_cmp(b_x, a_x));
    }
    let band_a = (a_y / ROW_BAND_TOLERANCE_PT).round() as i32;
    let band_b = (b_y / ROW_BAND_TOLERANCE_PT).round() as i32;
    match band_b.cmp(&band_a) {
        Ordering::Equal => safe_float_cmp(b_x, a_x).then_with(|| safe_float_cmp(b_y, a_y)),
        other => other,
    }
}

/// Sort spans into tategaki (vertical-writing) reading order:
/// right-to-left across columns, top-to-bottom within each column (PDF
/// user-space Y increases upward, so top-first means Y descending).
///
/// Columns are found by single-linkage clustering of X-centers: order
/// the centers right-to-left, then start a new column whenever the gap
/// to the previous center exceeds `tol` (the median span width —
/// tategaki CJK body text is functionally monospaced, so this
/// approximates the column pitch: wide enough to keep one column
/// together, narrow enough to separate the next).
///
/// Comparing raw X-centers against a `|a - b| <= tol` tolerance
/// *inside* a sort comparator is not transitive — a chain of spans
/// each within `tol` of its neighbor can span far more than `tol`
/// overall, so "same column" isn't an equivalence relation and
/// `sort_by` can panic with "does not correctly implement a total
/// order". Clustering into columns first and sorting by `(column, Y)`
/// avoids this: every comparison is between two discrete, precomputed
/// keys, which is transitive by construction. It's also more accurate
/// than quantizing each X-center into a fixed-size band independently
/// (e.g. `round(x / tol)`) — banding can split two spans that are only
/// a couple points apart into different buckets if they straddle a
/// bucket boundary, even though they're well within `tol` of each
/// other; single-linkage clustering only looks at the gap between
/// neighbors, so it has no such boundary effect.
///
/// Its columns progress left to right when `left_to_right` — as vertical
/// Mongolian is written — and right to left otherwise, as Chinese and
/// Japanese are. The boxes are mirrored
/// across the y axis for a left-to-right page, so the clustering and the
/// block cuts read them as they read a right-to-left one.
pub fn sort_vertical_columns<T>(
    items: Vec<T>,
    get_bbox: impl Fn(&T) -> &crate::geometry::Rect,
    left_to_right: bool,
) -> Vec<T> {
    if items.len() < 2 {
        return items;
    }

    let boxes: Vec<crate::geometry::Rect> = items
        .iter()
        .map(|it| {
            let b = *get_bbox(it);
            if left_to_right {
                crate::geometry::Rect::new(-(b.x + b.width), b.y, b.width, b.height)
            } else {
                b
            }
        })
        .collect();

    let mut widths: Vec<f32> = boxes.iter().map(|b| b.width.max(1.0)).collect();
    let tol = median_upper(&mut widths).max(1.0);

    let centers: Vec<f32> = boxes.iter().map(|b| b.x + b.width * 0.5).collect();

    // Right-to-left pass assigning column ids. Stable sort keeps ties
    // in input order, so clustering is deterministic.
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| safe_float_cmp(centers[b], centers[a]));

    let mut column = vec![0u32; items.len()];
    let mut current = 0u32;
    let mut prev = centers[order[0]];
    for &idx in &order[1..] {
        let center = centers[idx];
        // A NaN gap (either end non-finite) never chains, so a
        // non-finite center always starts its own column.
        let gap = prev - center;
        if gap.is_nan() || gap > tol {
            current += 1;
        }
        column[idx] = current;
        prev = center;
    }

    // Blocks: a page of vertical writing may be set in tiers (段組),
    // bands of columns stacked down the page and read one after the
    // other, or open with a column group set apart (a headline). The
    // page is cut recursively, as the XY-cut does: a tier cut where an
    // empty band crosses the whole region, else a cut between column
    // groups standing apart, else the region is one block read column
    // by column. Without the cuts, a column of the upper tier was joined
    // to the column under it in the lower one.
    let mut order: Vec<usize> = Vec::with_capacity(items.len());
    let all: Vec<usize> = (0..items.len()).collect();
    order_vertical_region(&all, &boxes, &column, tol, 0, &mut order);
    let mut slots: Vec<Option<T>> = items.into_iter().map(Some).collect();
    order
        .into_iter()
        .map(|i| slots[i].take().expect("each index appears once"))
        .collect()
}

/// Whether the columns of vertical writing in `texts` — the runs set in
/// vertical writing mode, not a horizontal heading or caption beside
/// them — progress left to right: whether most of their letters are of a
/// script written in
/// columns from the left — Mongolian (with Manchu, Todo and Sibe, which
/// it encodes) and Phags-pa (Unicode Standard, ch. 13). Chinese,
/// Japanese and Korean columns, and those of any other script, progress
/// right to left.
pub fn vertical_columns_run_left_to_right<'a>(texts: impl IntoIterator<Item = &'a str>) -> bool {
    use unicode_script::{Script, UnicodeScript};
    let (mut from_left, mut other) = (0usize, 0usize);
    for c in texts.into_iter().flat_map(str::chars) {
        match c.script() {
            Script::Mongolian | Script::Phags_Pa => from_left += 1,
            Script::Common | Script::Inherited | Script::Unknown => {},
            _ => other += 1,
        }
    }
    from_left > other
}

/// Read the runs `region` of a page of vertical writing in block order
/// into `out` (see [`sort_vertical_columns`]): a tier cut first, then a
/// cut between column groups, then the region's columns right to left,
/// each top to bottom. Past [`VERTICAL_CUT_MAX_DEPTH`] cuts a region is
/// read column by column, so the stack and the work stay bounded however
/// many cuts a page offers.
fn order_vertical_region(
    region: &[usize],
    boxes: &[crate::geometry::Rect],
    column: &[u32],
    tol: f32,
    depth: usize,
    out: &mut Vec<usize>,
) {
    if region.len() > 1 && depth < VERTICAL_CUT_MAX_DEPTH {
        if let Some((upper, lower)) = vertical_tier_cut(region, boxes, column, tol) {
            order_vertical_region(&upper, boxes, column, tol, depth + 1, out);
            order_vertical_region(&lower, boxes, column, tol, depth + 1, out);
            return;
        }
        if let Some((right, left)) = vertical_group_cut(region, boxes, column, tol) {
            order_vertical_region(&right, boxes, column, tol, depth + 1, out);
            order_vertical_region(&left, boxes, column, tol, depth + 1, out);
            return;
        }
    }
    let mut block = region.to_vec();
    block.sort_by(|&a, &b| {
        column[a]
            .cmp(&column[b])
            .then_with(|| safe_float_cmp(boxes[b].y, boxes[a].y))
    });
    out.extend(block);
}

/// How many nested cuts the vertical block order makes: a page in tiers
/// with a headline beside them needs two or three.
const VERTICAL_CUT_MAX_DEPTH: usize = 8;

/// Split `region` at the widest empty band across it, upper part first,
/// where the page is set in tiers: the band is wider than two character
/// advances, each side is at least as tall as the band, and on each side
/// most columns start their lines at that side's top. A vertical table
/// of contents — titles at the top of each column, numbers at its foot —
/// has short ragged-topped numbers below its gap and stays one block.
fn vertical_tier_cut(
    region: &[usize],
    boxes: &[crate::geometry::Rect],
    column: &[u32],
    tol: f32,
) -> Option<(Vec<usize>, Vec<usize>)> {
    let finite = |i: &usize| boxes[*i].y.is_finite() && boxes[*i].height.is_finite();
    let mut by_top: Vec<usize> = region.iter().copied().filter(finite).collect();
    if by_top.len() < 2 {
        return None;
    }
    let top = |i: usize| boxes[i].y + boxes[i].height.max(0.0);
    by_top.sort_by(|&a, &b| safe_float_cmp(top(b), top(a)));
    // The widest stretch no run crosses, as (gap, y just above it).
    let (mut best, mut reach) = (None::<(f32, f32)>, f32::INFINITY);
    for &i in &by_top {
        if reach.is_finite() && reach - top(i) > 2.0 * tol {
            let gap = reach - top(i);
            if best.is_none_or(|(g, _)| gap > g) {
                best = Some((gap, reach));
            }
        }
        reach = reach.min(boxes[i].y);
    }
    let (gap, cut_y) = best?;
    let (upper, lower): (Vec<usize>, Vec<usize>) = region
        .iter()
        .copied()
        .partition(|&i| boxes[i].y >= cut_y - 0.5);
    if upper.is_empty() || lower.is_empty() {
        return None;
    }
    let band_ok = |band: &[usize]| {
        let band_top = band
            .iter()
            .map(|&i| top(i))
            .fold(f32::NEG_INFINITY, f32::max);
        let band_bottom = band
            .iter()
            .map(|&i| boxes[i].y)
            .fold(f32::INFINITY, f32::min);
        if band_top - band_bottom < gap {
            return false;
        }
        let mut tops: std::collections::HashMap<u32, f32> = std::collections::HashMap::new();
        for &i in band {
            let t = tops.entry(column[i]).or_insert(f32::NEG_INFINITY);
            *t = t.max(top(i));
        }
        let aligned = tops.values().filter(|&&t| band_top - t <= tol).count();
        aligned * 2 >= tops.len()
    };
    (band_ok(&upper) && band_ok(&lower)).then_some((upper, lower))
}

/// Split `region` between two groups of columns that stand apart — the
/// gap between their neighbouring columns more than twice the region's
/// usual column pitch — the right group first.
fn vertical_group_cut(
    region: &[usize],
    boxes: &[crate::geometry::Rect],
    column: &[u32],
    tol: f32,
) -> Option<(Vec<usize>, Vec<usize>)> {
    // Each column's centre (the mean of its runs' centres), right to left.
    let mut centres: std::collections::BTreeMap<u32, (f32, u32)> =
        std::collections::BTreeMap::new();
    for &i in region {
        let c = boxes[i].x + boxes[i].width * 0.5;
        if c.is_finite() {
            let e = centres.entry(column[i]).or_insert((0.0, 0));
            e.0 += c;
            e.1 += 1;
        }
    }
    let cols: Vec<(u32, f32)> = centres
        .into_iter()
        .map(|(k, (sum, n))| (k, sum / n as f32))
        .collect();
    if cols.len() < 3 {
        return None;
    }
    // The usual pitch, the lower median: with three columns the upper
    // one would be the very gap in question.
    let mut pitches: Vec<f32> = cols.windows(2).map(|w| (w[0].1 - w[1].1).abs()).collect();
    pitches.sort_by(|a, b| safe_float_cmp(*a, *b));
    let pitch = pitches[(pitches.len() - 1) / 2].max(tol);
    let (at, widest) = cols
        .windows(2)
        .enumerate()
        .map(|(k, w)| (k, (w[0].1 - w[1].1).abs()))
        .max_by(|a, b| safe_float_cmp(a.1, b.1))?;
    if widest <= 2.0 * pitch {
        return None;
    }
    let split = cols[at].0;
    let (right, left): (Vec<usize>, Vec<usize>) =
        region.iter().copied().partition(|&i| column[i] <= split);
    (!right.is_empty() && !left.is_empty()).then_some((right, left))
}

/// Safely compare two floating point numbers, handling NaN cases.
///
/// NaN values are treated as equal to each other and greater than all other values.
/// This ensures that sorting operations never panic due to NaN comparisons.
///
/// # Examples
///
/// ```ignore
/// # use std::cmp::Ordering;
/// # use pdf_oxide::utils::safe_float_cmp;
/// assert_eq!(safe_float_cmp(1.0, 2.0), Ordering::Less);
/// assert_eq!(safe_float_cmp(2.0, 1.0), Ordering::Greater);
/// assert_eq!(safe_float_cmp(1.0, 1.0), Ordering::Equal);
///
/// // NaN handling
/// assert_eq!(safe_float_cmp(f32::NAN, f32::NAN), Ordering::Equal);
/// assert_eq!(safe_float_cmp(f32::NAN, 1.0), Ordering::Greater);
/// assert_eq!(safe_float_cmp(1.0, f32::NAN), Ordering::Less);
/// ```
#[inline]
pub fn safe_float_cmp(a: f32, b: f32) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater, // NaN > all numbers
        (false, true) => Ordering::Less,    // all numbers < NaN
        (false, false) => {
            // Both are normal numbers, safe to unwrap
            a.partial_cmp(&b).unwrap()
        },
    }
}

/// The upper median of `values` — the element a sort would put at
/// `len / 2` — found by quickselect in O(n) rather than by sorting.
///
/// `select_nth_unstable_by` leaves exactly that element at `len / 2`, so
/// the answer is the one the sort gave, bit for bit; only the work
/// changes. Seven sort-for-median sites read `sorted[len / 2]`,
/// each an O(n log n) sort of a vector to read one element; this is the
/// idiom `layout::document_analyzer` already used. `values` is reordered.
/// Panics on an empty slice, as the indexing it replaces did.
pub fn median_upper(values: &mut [f32]) -> f32 {
    let mid = values.len() / 2;
    values.select_nth_unstable_by(mid, |a, b| safe_float_cmp(*a, *b));
    values[mid]
}

/// The median of `values` with the two middle elements averaged when the
/// count is even — the definition `converters::markdown` uses — by
/// quickselect. After the partition at `len / 2` every element before
/// it is no greater, so the lower middle is the largest of that half.
/// `values` is reordered. Panics on an empty slice.
pub fn median_interpolated(values: &mut [f32]) -> f32 {
    let mid = values.len() / 2;
    let upper = median_upper(values);
    if values.len().is_multiple_of(2) {
        let lower = values[..mid]
            .iter()
            .copied()
            .max_by(|a, b| safe_float_cmp(*a, *b))
            .unwrap_or(upper);
        (lower + upper) / 2.0
    } else {
        upper
    }
}

/// How far a script's baseline sits from its base's, in ems of the base,
/// at least and at most. TeX lowers a subscript by about a seventh of an
/// em (`0` of `n₀`, 1.8 pt under a 12 pt line; a second-level `i` 1 pt
/// under a 7 pt `τ`) and up to a third under a superscript, and raises a
/// superscript by up to about four tenths. A run on its neighbour's
/// baseline is no script of it, whatever its size: a calendar's 10 pt
/// `10:00` set beside the 22 pt day number `10` on one baseline is the
/// next cell's text.
pub const SCRIPT_SHIFT_EM: (f32, f32) = (0.1, 0.5);

/// How small a script is set against its base, at least. TeX sets a
/// first-level script at 0.7 of its base and a second-level one at 0.5 of
/// the text, 0.7 of the first; a word processor's at about 0.6. A run at
/// under half its neighbour's size is no script of it: a calendar's 10 pt
/// `3:00 Study Session` beside a 22 pt day number `4` is the cell's text.
pub const SCRIPT_MIN_SIZE_RATIO: f32 = 0.5;

/// Whether `text` holds only white space: `text.trim().is_empty()`, which
/// stops at the first character that is not.
#[inline]
pub(crate) fn is_blank(text: &str) -> bool {
    text.chars().all(char::is_whitespace)
}

/// Escape special XML characters, and replace the characters XML 1.0 cannot
/// carry at all.
///
/// The `Char` production of XML 1.0 (§2.2) excludes the C0 controls other
/// than tab, line feed and carriage return, and U+FFFE/U+FFFF; not even a
/// character reference may name them, so a value holding one makes the whole
/// document malformed. They are written as U+FFFD, which keeps it parseable
/// and leaves the substitution visible.
pub(crate) fn escape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '\t' | '\n' | '\r' => out.push(c),
            c if (c as u32) < 0x20 || c == '\u{FFFE}' || c == '\u{FFFF}' => out.push('\u{FFFD}'),
            c => out.push(c),
        }
    }
    out
}
