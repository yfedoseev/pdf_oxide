//! Column-aware geometric reading order strategy.

use crate::error::Result;
use crate::layout::TextSpan;
use crate::pipeline::{OrderedTextSpan, ReadingOrderInfo};

use super::{ReadingOrderContext, ReadingOrderStrategy};

/// Column-aware geometric reading order strategy.
///
/// This strategy finds the gutters between a page's columns and reads each
/// column from top to bottom before moving to the next. A headline or deck
/// set across columns is read before them, and a banner across the page
/// between two stories parts the columns above it from those below.
///
/// This is useful for multi-column documents like academic papers,
/// newspapers, and magazines.
pub struct GeometricStrategy {
    /// Minimum gap between columns (in points); `None` is one em of the
    /// region's median type size.
    column_gap_threshold: Option<f32>,
}

impl GeometricStrategy {
    /// Create a new geometric strategy with default settings: a gutter is
    /// a clear strip one em of the region's median type size wide or more.
    pub fn new() -> Self {
        Self {
            column_gap_threshold: None,
        }
    }

    /// Create a geometric strategy whose gutters are at least `threshold`
    /// points wide.
    pub fn with_column_gap(threshold: f32) -> Self {
        Self {
            column_gap_threshold: Some(threshold),
        }
    }

    /// The least width of a gutter in a region whose median type size is
    /// `median_size`.
    fn gutter_min(&self, median_size: f32) -> f32 {
        self.column_gap_threshold
            .unwrap_or(median_size * GUTTER_MIN_EM)
    }
}

impl Default for GeometricStrategy {
    fn default() -> Self {
        Self::new()
    }
}

/// The least width of a gutter, in ems of the region's median type size.
///
/// A gutter is measured between the merged horizontal extents of every line
/// on either side of it, so a word space (a quarter to a third of an em)
/// survives as a gap only where it falls at the same place on every line,
/// which prose does not do. A newspaper sets 9 pt type a pica apart, a
/// little over one em.
const GUTTER_MIN_EM: f32 = 1.0;

/// The share of a region's text extent a single run must span to be a
/// banner: a headline or a deck set across the columns under it.
const BANNER_SHARE_OF_PAGE: f32 = 0.55;

/// The widest line pitch, in ems of a band's median type size, at which the
/// band's lines are read as one column of text. A paragraph is set at one to
/// one and a half times its size; a form's labels or a table's rows stand
/// several lines apart, and a form read column by column parts every label
/// from its value.
const COLUMN_PITCH_MAX_EM: f32 = 2.0;

/// The narrowest a column may be, in ems of its median type size. A column
/// of prose holds a dozen words or more to the line; a list's markers, a
/// margin's line numbers and a table's figures stand in bands a few ems wide.
pub(crate) const COLUMN_MIN_EM: f32 = 8.0;

/// The share of a column's width its median line fills. A column of prose
/// is set to its measure, every line but a paragraph's last reaching across
/// it; the labels and cells of a form or a table are ragged and short.
const COLUMN_MIN_FILL: f32 = 0.7;

/// How deep the region split recurses. Each level takes a banner row or a
/// column apart, so a real page is a few levels deep.
const MAX_SPLIT_DEPTH: usize = 24;

/// A merged horizontal extent of a region's runs: its left and right edges
/// and the runs in it.
struct Band {
    lo: f32,
    hi: f32,
    members: Vec<usize>,
}

/// Whether a run has a finite box with text in it.
fn placed(s: &TextSpan) -> bool {
    !s.text.trim().is_empty()
        && s.bbox.x.is_finite()
        && s.bbox.y.is_finite()
        && s.bbox.width.is_finite()
        && s.bbox.height.is_finite()
}

/// The runs of `indices` merged into bands: runs whose horizontal extents
/// overlap or touch are one band. Bands come left to right.
fn bands_of(spans: &[TextSpan], indices: &[usize]) -> Vec<Band> {
    let mut sorted: Vec<usize> = indices.to_vec();
    sorted.sort_by(|&a, &b| crate::utils::safe_float_cmp(spans[a].bbox.x, spans[b].bbox.x));
    let mut bands: Vec<Band> = Vec::new();
    for i in sorted {
        let (lo, hi) = (spans[i].bbox.x, spans[i].bbox.x + spans[i].bbox.width);
        match bands.last_mut() {
            Some(last) if lo <= last.hi => {
                last.hi = last.hi.max(hi);
                last.members.push(i);
            },
            _ => bands.push(Band {
                lo,
                hi,
                members: vec![i],
            }),
        }
    }
    bands
}

/// The median type size of the runs of `indices`.
fn median_size(spans: &[TextSpan], indices: &[usize]) -> f32 {
    let mut sizes: Vec<f32> = indices.iter().map(|&i| spans[i].font_size).collect();
    if sizes.is_empty() {
        return 0.0;
    }
    crate::utils::median_upper(&mut sizes).max(1.0)
}

/// The lines of a band, top of the page first: each a baseline (runs more
/// than half an em apart begin a new one) and the width from its leftmost
/// run's left edge to its rightmost run's right edge.
fn lines_of(spans: &[TextSpan], band: &Band, em: f32) -> Vec<(f32, f32)> {
    let mut runs: Vec<usize> = band.members.clone();
    runs.sort_by(|&a, &b| crate::utils::safe_float_cmp(spans[b].bbox.y, spans[a].bbox.y));
    let mut lines: Vec<(f32, f32, f32)> = Vec::new();
    for i in runs {
        let (y, lo, hi) = (spans[i].bbox.y, spans[i].bbox.x, spans[i].bbox.x + spans[i].bbox.width);
        match lines.last_mut() {
            Some(line) if line.0 - y <= em * 0.5 => {
                line.1 = line.1.min(lo);
                line.2 = line.2.max(hi);
            },
            _ => lines.push((y, lo, hi)),
        }
    }
    lines.into_iter().map(|(y, lo, hi)| (y, hi - lo)).collect()
}

/// The gutters between a region's bands: `(left band, right band)` pairs of
/// neighbouring bands at least `gutter_min` apart, each of them a column.
///
/// A band is a column when it is a column of prose: its lines stand at a
/// paragraph's pitch (see [`COLUMN_PITCH_MAX_EM`]), it is wide enough to
/// hold prose ([`COLUMN_MIN_EM`]) and its median line fills it
/// ([`COLUMN_MIN_FILL`]). A list's markers, a margin's line numbers, a
/// table's or a form's ragged cells are no columns, and are read with the
/// rows they stand on. A band is a column too when it is one line that fills
/// four fifths of the median width of the region's columns of several lines,
/// of which there are two at least: the last line of an article's last
/// column, or a one-line sidebar set to the measure. A heading, a folio, a
/// date or a signature standing alone in the margin is narrower.
fn gutters(spans: &[TextSpan], bands: &[Band], gutter_min: f32) -> Vec<usize> {
    let shape: Vec<(usize, bool)> = bands
        .iter()
        .map(|b| {
            let em = median_size(spans, &b.members);
            let lines = lines_of(spans, b, em);
            let mut pitches: Vec<f32> = lines.windows(2).map(|w| w[0].0 - w[1].0).collect();
            let mut widths: Vec<f32> = lines.iter().map(|l| l.1).collect();
            let width = b.hi - b.lo;
            let prose = !pitches.is_empty()
                && crate::utils::median_upper(&mut pitches) <= COLUMN_PITCH_MAX_EM * em
                && width >= COLUMN_MIN_EM * em
                && crate::utils::median_upper(&mut widths) >= COLUMN_MIN_FILL * width;
            (lines.len(), prose)
        })
        .collect();
    let mut measures: Vec<f32> = bands
        .iter()
        .zip(&shape)
        .filter(|(_, &(lines, close))| lines >= 2 && close)
        .map(|(b, _)| b.hi - b.lo)
        .collect();
    let measure = if measures.len() >= 2 {
        crate::utils::median_upper(&mut measures)
    } else {
        f32::INFINITY
    };
    let is_column = |k: usize| {
        let (lines, close) = shape[k];
        lines >= 2 && close || lines == 1 && bands[k].hi - bands[k].lo >= 0.8 * measure
    };
    (1..bands.len())
        .filter(|&k| {
            bands[k].lo - bands[k - 1].hi >= gutter_min && is_column(k - 1) && is_column(k)
        })
        .collect()
}

impl GeometricStrategy {
    /// Split a region of runs into the pieces it is read in, in reading
    /// order. Each piece is read row by row.
    ///
    /// A region whose bands stand a gutter apart is read column by column
    /// (from the right on a right-to-left page), each column split again. A
    /// region with no gutter between its bands may still be columns under a
    /// banner: a headline or a deck set across them joins their bands into
    /// one. Then the region's widest runs (over [`BANNER_SHARE_OF_PAGE`] of
    /// its extent) are left out and the gutters looked for again; when they
    /// are found, each run over a gutter is a banner, and the region is cut
    /// across above and below each banner's row and read band by band, top
    /// to bottom. A banner set across the page between two stories so parts
    /// the columns above it from those below, and a headline over two of
    /// three columns is read with the two, before the third: a gutter no
    /// banner reaches across from one side to the other is cut first, down
    /// the whole region, so a headline that runs a little into the gutter
    /// beside its columns keeps the column past that gutter out of its row.
    /// This is a recursive XY-cut taken on the region's gutters.
    fn split(
        &self,
        spans: &[TextSpan],
        region: Vec<usize>,
        rtl: bool,
        depth: usize,
    ) -> Vec<Vec<usize>> {
        if region.len() < 2 || depth >= MAX_SPLIT_DEPTH {
            return vec![region];
        }
        let gutter_min = self.gutter_min(median_size(spans, &region));
        let bands = bands_of(spans, &region);
        let cuts = gutters(spans, &bands, gutter_min);
        if !cuts.is_empty() {
            let mut columns: Vec<Vec<usize>> = Vec::new();
            let mut from = 0;
            for &k in cuts.iter().chain(std::iter::once(&bands.len())) {
                columns.push(
                    bands[from..k]
                        .iter()
                        .flat_map(|b| b.members.iter().copied())
                        .collect(),
                );
                from = k;
            }
            if rtl {
                columns.reverse();
            }
            return columns
                .into_iter()
                .flat_map(|c| self.split(spans, c, rtl, depth + 1))
                .collect();
        }

        let (lo, hi) = region
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &i| {
                (lo.min(spans[i].bbox.x), hi.max(spans[i].bbox.x + spans[i].bbox.width))
            });
        let banner_min = BANNER_SHARE_OF_PAGE * (hi - lo);
        let narrow: Vec<usize> = region
            .iter()
            .copied()
            .filter(|&i| spans[i].bbox.width < banner_min)
            .collect();
        if narrow.len() == region.len() {
            return vec![region];
        }
        let narrow_bands = bands_of(spans, &narrow);
        let gaps: Vec<(f32, f32)> = gutters(spans, &narrow_bands, gutter_min)
            .into_iter()
            .map(|k| (narrow_bands[k - 1].hi, narrow_bands[k].lo))
            .collect();
        // A gutter that no run reaches across, from the band on its left to
        // the band on its right (a point's tolerance: a title's second piece
        // drawn from where its first ended starts at the gutter's edge), runs
        // down the whole region: the region is
        // cut there first, each run going to the side its middle stands on.
        let open: Vec<f32> = gaps
            .iter()
            .filter(|&&(g0, g1)| {
                !region.iter().any(|&i| {
                    spans[i].bbox.x <= g0 + 1.0 && spans[i].bbox.x + spans[i].bbox.width >= g1 - 1.0
                })
            })
            .map(|&(g0, g1)| 0.5 * (g0 + g1))
            .collect();
        if !open.is_empty() {
            let mut sides: Vec<Vec<usize>> = vec![Vec::new(); open.len() + 1];
            for &i in &region {
                let mid = spans[i].bbox.x + 0.5 * spans[i].bbox.width;
                sides[open.partition_point(|&x| x < mid)].push(i);
            }
            let mut sides: Vec<Vec<usize>> = sides.into_iter().filter(|s| !s.is_empty()).collect();
            if sides.len() >= 2 {
                if rtl {
                    sides.reverse();
                }
                return sides
                    .into_iter()
                    .flat_map(|side| self.split(spans, side, rtl, depth + 1))
                    .collect();
            }
        }
        // Every gutter is reached by a banner: a wide run that reaches into
        // it (the narrow runs make up the bands, and stand within them).
        let crosses = |i: usize| {
            let (a, b) = (spans[i].bbox.x, spans[i].bbox.x + spans[i].bbox.width);
            spans[i].bbox.width >= banner_min && gaps.iter().any(|&(g0, g1)| a < g1 && b > g0)
        };
        // The vertical extent of each banner row, top of the page first;
        // banners whose extents overlap are one row.
        let mut rows: Vec<(f32, f32)> = region
            .iter()
            .copied()
            .filter(|&i| crosses(i))
            .map(|i| (spans[i].bbox.y, spans[i].bbox.y + spans[i].bbox.height))
            .collect();
        if rows.is_empty() {
            return vec![region];
        }
        rows.sort_by(|a, b| crate::utils::safe_float_cmp(b.1, a.1));
        let mut merged: Vec<(f32, f32)> = Vec::new();
        for (bottom, top) in rows {
            match merged.last_mut() {
                Some(last) if top >= last.0 => last.0 = last.0.min(bottom),
                _ => merged.push((bottom, top)),
            }
        }
        // Slab 2k is what stands above banner row k (and below row k-1),
        // slab 2k+1 is the row itself; the last slab is under the last row.
        // A run is placed by the middle of its box, so a run beside a banner
        // on its row is read with it. The rows come top first and do not
        // overlap, so each run's place is a binary search.
        let mut slabs: Vec<Vec<usize>> = vec![Vec::new(); 2 * merged.len() + 1];
        for &i in &region {
            let y = spans[i].bbox.y + spans[i].bbox.height * 0.5;
            // The rows wholly above the run's middle; the next row holds it
            // or stands below it.
            let k = merged.partition_point(|&(bottom, _)| bottom > y);
            let slot = if k < merged.len() && y <= merged[k].1 {
                2 * k + 1
            } else {
                2 * k
            };
            slabs[slot].push(i);
        }
        let slabs: Vec<Vec<usize>> = slabs.into_iter().filter(|s| !s.is_empty()).collect();
        if slabs.len() < 2 {
            return vec![region];
        }
        slabs
            .into_iter()
            .flat_map(|s| self.split(spans, s, rtl, depth + 1))
            .collect()
    }

    /// The pieces a page is read in (see [`Self::split`]).
    fn pieces(&self, spans: &[TextSpan]) -> Vec<Vec<usize>> {
        let (with_text, blank): (Vec<usize>, Vec<usize>) =
            (0..spans.len()).partition(|&i| placed(&spans[i]));
        let rtl = crate::text::rtl_detector::is_rtl_dominant(spans.iter().map(|s| s.text.as_str()));
        let mut pieces = self.split(spans, with_text, rtl, 0);
        if pieces.len() < 2 {
            return vec![(0..spans.len()).collect()];
        }
        // A run with no text or no place is read with the piece of the run
        // drawn just before it (the first piece when it opens the page).
        let mut piece_of: Vec<Option<usize>> = vec![None; spans.len()];
        for (k, p) in pieces.iter().enumerate() {
            for &i in p {
                piece_of[i] = Some(k);
            }
        }
        for i in blank {
            let k = i
                .checked_sub(1)
                .and_then(|before| piece_of[before])
                .unwrap_or(0);
            piece_of[i] = Some(k);
            pieces[k].push(i);
        }
        pieces
    }
}

/// The runs of `indices` in reading order row by row: by row band, top of
/// the page first, then along the row.
///
/// Row keys come from `snap_baselines_to_rows` rather than each span's own
/// baseline: a row that mixes font sizes puts the larger run's baseline below
/// the smaller run's, near enough to the next row to band with it.
fn row_order(spans: &[TextSpan], indices: &[usize]) -> Vec<usize> {
    let mut sorted = indices.to_vec();
    let row_baseline = crate::utils::snap_baselines_to_rows(spans, &sorted);
    let along = crate::utils::reading_x_in_rows(spans, &sorted, &row_baseline);
    let along_of: std::collections::HashMap<usize, f32> =
        sorted.iter().copied().zip(along).collect();
    let row_of: std::collections::HashMap<usize, f32> =
        sorted.iter().copied().zip(row_baseline).collect();
    sorted.sort_by(|&a, &b| {
        crate::utils::row_band_then_x_axis(
            spans[a].rotation_degrees,
            row_of[&a],
            along_of[&a],
            spans[b].rotation_degrees,
            row_of[&b],
            along_of[&b],
        )
        .then_with(|| crate::utils::safe_float_cmp(spans[b].bbox.y, spans[a].bbox.y))
    });
    sorted
}

impl ReadingOrderStrategy for GeometricStrategy {
    fn apply(
        &self,
        spans: Vec<TextSpan>,
        _context: &ReadingOrderContext,
    ) -> Result<Vec<OrderedTextSpan>> {
        if spans.is_empty() {
            return Ok(Vec::new());
        }

        let pieces = self.pieces(&spans);
        // One piece: the page is one column, read row by row (per ISO
        // 32000-1:2008 §14.8.2.3.1 reading order proceeds top to bottom, and
        // from column to column only in a multiple-column layout).
        if pieces.len() == 1 {
            let order = row_order(&spans, &pieces[0]);
            let mut slots: Vec<Option<TextSpan>> = spans.into_iter().map(Some).collect();
            return Ok(order
                .into_iter()
                .enumerate()
                .filter_map(|(n, i)| {
                    slots[i].take().map(|span| {
                        OrderedTextSpan::with_info(span, n, ReadingOrderInfo::geometric())
                    })
                })
                .collect());
        }

        // Several pieces: each is read row by row, and split again by large
        // vertical gaps into groups (a column's header far above its text is
        // a group of its own).
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for piece in &pieces {
            let sorted = row_order(&spans, piece);
            if sorted.len() == 1 {
                groups.push(sorted);
                continue;
            }
            // Three times the median line pitch, or four and a half ems. A
            // pitch is a step between rows, over half an em: a script raised
            // on its line, or the runs of one line drawn a fraction apart,
            // are no lines, and would draw the bar under the pitch.
            let em = median_size(&spans, piece);
            let mut gaps: Vec<f32> = sorted
                .windows(2)
                .map(|w| spans[w[0]].bbox.y - spans[w[1]].bbox.y)
                .filter(|&g| g > 0.5 * em)
                .collect();
            let threshold = if gaps.is_empty() {
                spans[sorted[0]].font_size * 4.5
            } else {
                crate::utils::median_upper(&mut gaps) * 3.0
            };
            let mut current = vec![sorted[0]];
            for w in sorted.windows(2) {
                if spans[w[0]].bbox.y - spans[w[1]].bbox.y > threshold {
                    groups.push(std::mem::take(&mut current));
                }
                current.push(w[1]);
            }
            groups.push(current);
        }

        let mut slots: Vec<Option<TextSpan>> = spans.into_iter().map(Some).collect();
        let mut ordered = Vec::with_capacity(slots.len());
        for (group_id, group) in groups.into_iter().enumerate() {
            for i in group {
                if let Some(span) = slots[i].take() {
                    let order = ordered.len();
                    ordered.push(
                        OrderedTextSpan::with_info(span, order, ReadingOrderInfo::geometric())
                            .with_group(group_id),
                    );
                }
            }
        }
        Ok(ordered)
    }

    fn name(&self) -> &'static str {
        "GeometricStrategy"
    }
}

#[cfg(test)]
#[path = "_tests/geometric__tests.rs"]
mod tests;
