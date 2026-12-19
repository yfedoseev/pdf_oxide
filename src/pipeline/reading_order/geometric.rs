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
mod tests {
    use super::*;

    use crate::geometry::Rect;
    use crate::layout::{Color, FontWeight};

    fn make_span(text: &str, x: f32, y: f32) -> TextSpan {
        TextSpan {
            provenance: None,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            text_rise: 0.0,
            artifact_type: None,
            text: text.to_string(),
            bbox: Rect::new(x, y, 50.0, 12.0),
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
            offset_semantic: false,
            split_boundary_before: false,
            char_spacing: 0.0,
            word_spacing: 0.0,
            horizontal_scaling: 100.0,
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
    fn test_single_column() {
        let spans = vec![
            make_span("Line 3", 50.0, 50.0),
            make_span("Line 1", 50.0, 100.0),
            make_span("Line 2", 50.0, 75.0),
        ];

        let strategy = GeometricStrategy::new();
        let context = ReadingOrderContext::new();
        let ordered = strategy.apply(spans, &context).unwrap();

        assert_eq!(ordered[0].span.text, "Line 1");
        assert_eq!(ordered[1].span.text, "Line 2");
        assert_eq!(ordered[2].span.text, "Line 3");
    }

    /// Two columns of two lines each, the lines four ems apart: no paragraph
    /// is set so loose, so they are rows (a form's labels and values), read
    /// row by row: same-y items together left to right, then the next row.
    #[test]
    fn test_two_columns_of_lines_far_apart_are_read_row_by_row() {
        let spans = vec![
            make_span("Left 1", 50.0, 100.0),
            make_span("Left 2", 50.0, 50.0),
            make_span("Right 1", 200.0, 100.0),
            make_span("Right 2", 200.0, 50.0),
        ];

        let strategy = GeometricStrategy::new();
        let context = ReadingOrderContext::new();
        let ordered = strategy.apply(spans, &context).unwrap();

        // Top row first (y=100, x=50 then x=200), then bottom row (y=50).
        assert_eq!(ordered[0].span.text, "Left 1");
        assert_eq!(ordered[1].span.text, "Right 1");
        assert_eq!(ordered[2].span.text, "Left 2");
        assert_eq!(ordered[3].span.text, "Right 2");
    }

    /// The number of pieces a page is read in.
    fn pieces(spans: &[TextSpan]) -> usize {
        GeometricStrategy::new().pieces(spans).len()
    }

    #[test]
    fn test_two_and_four_columns_at_a_paragraphs_pitch_are_columns() {
        // Two columns of three lines 1.7 em apart, each line ten ems wide.
        let col = |x: f32, rows: &[f32]| -> Vec<TextSpan> {
            rows.iter()
                .map(|&y| span_at("a column line", x, 110.0, y))
                .collect()
        };
        let mut two_col = col(50.0, &[100.0, 80.0, 60.0]);
        two_col.extend(col(200.0, &[100.0, 80.0, 60.0]));
        assert_eq!(pieces(&two_col), 2, "two columns are read column by column");

        let mut four_col = Vec::new();
        for x in [50.0, 200.0, 350.0, 500.0] {
            four_col.extend(col(x, &[100.0, 80.0]));
        }
        assert_eq!(pieces(&four_col), 4);

        // One row of four runs: no band is a column.
        let mut one_row = Vec::new();
        for x in [50.0, 200.0, 350.0, 500.0] {
            one_row.extend(col(x, &[100.0]));
        }
        assert_eq!(pieces(&one_row), 1, "one row is no columns");
    }

    /// A list whose markers are runs of their own, and a table of labels and
    /// figures, set at a paragraph's pitch: the markers' band and the
    /// figures' band are a few ems wide, the labels ragged, so neither is a
    /// column and each item is read with its marker, each label with its
    /// figure.
    #[test]
    fn test_a_list_of_markers_and_a_table_of_labels_are_read_row_by_row() {
        let mut list = Vec::new();
        for (k, width) in [300.0, 240.0, 320.0, 280.0].into_iter().enumerate() {
            let y = 700.0 - 15.0 * k as f32;
            list.push(span_at(&format!("{}.", k + 1), 72.0, 10.0, y));
            list.push(span_at(&format!("item {k}"), 96.0, width, y));
        }
        assert_eq!(pieces(&list), 1, "a list is no columns");

        let mut table = Vec::new();
        for (k, width) in [140.0, 60.0, 200.0, 90.0, 120.0].into_iter().enumerate() {
            let y = 700.0 - 15.0 * k as f32;
            table.push(span_at(&format!("label {k}"), 72.0, width, y));
            table.push(span_at(&format!("{k}0.5"), 320.0, 40.0, y));
        }
        assert_eq!(pieces(&table), 1, "a table of labels and figures is no columns");
    }

    /// A gutter narrower than one em is no gutter; a caller's own gutter
    /// width decides instead when given.
    #[test]
    fn test_a_gutter_is_one_em_wide_unless_the_caller_says_otherwise() {
        let mut spans = Vec::new();
        for i in 0..4 {
            let y = 700.0 - 14.0 * i as f32;
            spans.push(span_at("left", 50.0, 100.0, y));
            spans.push(span_at("right", 158.0, 100.0, y));
        }
        // Eight points apart at 12 pt: one column.
        assert_eq!(pieces(&spans), 1);
        assert_eq!(GeometricStrategy::with_column_gap(6.0).pieces(&spans).len(), 2);
    }

    /// A right-to-left page's columns are read from its right edge.
    #[test]
    fn test_a_right_to_left_page_reads_its_rightmost_column_first() {
        let word = |k: u32| -> String {
            (0..3)
                .map(|i| char::from_u32(0x05D0 + (k * 3 + i) % 22).unwrap())
                .collect()
        };
        let mut spans = Vec::new();
        for (col, x) in [50.0, 200.0, 350.0, 500.0].into_iter().enumerate() {
            for row in 0..6 {
                // Each column's first line is indented, as a paragraph's is.
                let indent = if row == 0 { 10.0 } else { 0.0 };
                let y = 300.0 - 14.0 * row as f32;
                spans.push(span_at(&word((col * 6 + row) as u32), x + indent, 100.0, y));
            }
        }
        let ordered = GeometricStrategy::new()
            .apply(spans, &ReadingOrderContext::new())
            .unwrap();
        // The rightmost column's lines come first, the leftmost's last.
        assert_eq!(ordered[0].span.text, word(18));
        assert_eq!(ordered[23].span.text, word(5));
    }

    #[test]
    fn test_single_column_y_gap_does_not_split_under_strict_criterion() {
        // A single x-band with a large y-gap is not partitioned into
        // separate "groups" by the geometric strategy. The
        // strategy is now responsible only for ordering — paragraph / section
        // breaks are derived elsewhere (struct tree on tagged docs, line
        // clustering on untagged). Output is simple top-to-bottom.
        let spans = vec![
            make_span("Header1", 50.0, 700.0),
            make_span("Header2", 50.0, 690.0),
            make_span("Header3", 50.0, 680.0),
            make_span("Content1", 50.0, 280.0),
            make_span("Content2", 50.0, 270.0),
            make_span("Content3", 50.0, 260.0),
        ];

        let strategy = GeometricStrategy::new();
        let context = ReadingOrderContext::new();
        let ordered = strategy.apply(spans, &context).unwrap();

        // Headers come first (higher y), content second.
        assert_eq!(ordered.len(), 6);
        assert_eq!(ordered[0].span.text, "Header1");
        assert_eq!(ordered[5].span.text, "Content3");
    }

    #[test]
    fn test_two_column_form_does_not_trigger_column_aware() {
        // Form-style 2-column label/value layout: 1 gutter, narrower than
        // a column's measure and four ems apart. Must read row by row, each
        // label with its value.
        let spans = vec![
            make_span("Word1", 50.0, 100.0),
            make_span("Word2", 55.0, 100.0),
            make_span("Word3", 60.0, 100.0),
            make_span("Word4", 50.0, 50.0),
            make_span("Word5", 55.0, 50.0),
            // "Right column" — but only 140pt away with a single gutter.
            make_span("RightWord1", 200.0, 100.0),
            make_span("RightWord2", 200.0, 50.0),
        ];

        let strategy = GeometricStrategy::new();
        let context = ReadingOrderContext::new();
        let ordered = strategy.apply(spans, &context).unwrap();

        // Same-y items must be adjacent (row-aware), so RightWord1 (y=100)
        // appears immediately after Word1..Word3 in the y=100 row, not at
        // the very end of the list.
        let pos = |t: &str| ordered.iter().position(|s| s.span.text == t).unwrap();
        assert!(
            pos("RightWord1") < pos("Word4"),
            "RightWord1 (y=100) must precede Word4 (y=50) in row-aware order"
        );
    }

    // ========================================================================
    // A line's continuation point is not a column
    // ========================================================================

    /// A span at an explicit left edge, width and baseline.
    fn span_at(text: &str, x: f32, w: f32, y: f32) -> TextSpan {
        let mut s = make_span(text, x, y);
        s.bbox.width = w;
        s
    }

    /// A full-measure title drawn as two fragments laid end to end, above two
    /// columns of body text.
    ///
    /// The geometry is the one a two-column paper's title page carries and is reproduced in
    /// `tests/test_differential_text_surfaces.rs`: the title's second fragment
    /// begins at x=253.89, which is where the first fragment's advance ended —
    /// a continuation point, not the start of anything.
    fn title_above_two_columns() -> Vec<TextSpan> {
        let mut spans = vec![
            span_at("Graph based Path in Tree ", 60.0, 193.89, 700.0),
            span_at("Form Representation for Dynamic", 253.89, 239.25, 700.0),
            span_at("Languages", 60.0, 81.84, 678.0),
        ];
        for (i, (left, right)) in [
            ("Aldenor Bex and Corvath Dume", "Elvarine Fennimore"),
            ("Gord Hallem and Imrie Jarnvick", "Kenth Lorbeq and Mivrent"),
            ("Imrie Norvalle and Oskin", "Pelna and Quell Rendvik"),
        ]
        .iter()
        .enumerate()
        {
            let y = 640.0 - i as f32 * 15.0;
            spans.push(span_at(left, 60.0, 140.0, y));
            spans.push(span_at(right, 330.0, 120.0, y));
        }
        spans
    }

    /// A column is a place where *lines begin*. One span starting mid-line, at
    /// the point where the previous fragment's advance ended, is a
    /// continuation — and taking it for a column boundary put the two halves
    /// of one title in two different columns, so the converters emitted them
    /// far apart and `Representation for Dynamic` was separated from the
    /// heading it belongs to.
    #[test]
    fn test_line_continuation_point_is_not_a_column_boundary() {
        let spans = title_above_two_columns();
        let got = GeometricStrategy::new().pieces(&spans);
        let piece_of = |t: &str| {
            got.iter()
                .position(|p| p.iter().any(|&i| spans[i].text == t))
                .unwrap()
        };
        assert_eq!(
            piece_of("Graph based Path in Tree "),
            piece_of("Form Representation for Dynamic"),
            "253.89 is where the title's first fragment ended, not a column: {got:?}"
        );
        assert_ne!(
            piece_of("Aldenor Bex and Corvath Dume"),
            piece_of("Elvarine Fennimore"),
            "the page has two columns under its title: {got:?}"
        );
    }

    /// The consequence, on the reading order itself: the title's two fragments
    /// must stay adjacent, ahead of the body.
    #[test]
    fn test_fragmented_title_is_not_split_across_the_columns() {
        let strategy = GeometricStrategy::new();
        let ordered = strategy
            .apply(title_above_two_columns(), &ReadingOrderContext::new())
            .expect("apply");
        let pos = |t: &str| {
            ordered
                .iter()
                .position(|s| s.span.text == t)
                .unwrap_or_else(|| panic!("{t} missing from the reading order"))
        };
        let first = pos("Graph based Path in Tree ");
        let second = pos("Form Representation for Dynamic");
        assert_eq!(
            second,
            first + 1,
            "the title's halves must stay adjacent, got {first} and {second}"
        );
        assert!(
            second < pos("Aldenor Bex and Corvath Dume"),
            "the whole title must precede the body"
        );
        assert_eq!(
            ordered[first].group_id, ordered[second].group_id,
            "the title's halves must share a reading-order group"
        );
    }

    /// The control that keeps the rule from erasing genuine columns: two
    /// columns whose lines each begin at their own left edge still produce two
    /// boundaries. Without this, "ignore a lone left edge" could degenerate
    /// into "never split a page".
    #[test]
    fn test_two_real_columns_are_read_in_two_pieces() {
        let mut spans = Vec::new();
        for i in 0..4 {
            let y = 700.0 - i as f32 * 15.0;
            spans.push(span_at("left column line", 60.0, 200.0, y));
            spans.push(span_at("right column line", 330.0, 200.0, y));
        }
        let got = GeometricStrategy::new().pieces(&spans);
        assert_eq!(got.len(), 2, "two real columns: {got:?}");
        assert!(got[0].iter().all(|&i| spans[i].bbox.x < 100.0), "left column first");
    }

    /// A banner headline across the measure bridges the gutters between four
    /// columns beneath it; the page is still columnar.
    #[test]
    fn test_a_banner_over_four_columns_does_not_hide_their_gutters() {
        let mut spans = vec![span_at(
            "A banner headline across all of the columns",
            40.0,
            520.0,
            740.0,
        )];
        for c in 0..4 {
            for i in 0..6 {
                let y = 700.0 - i as f32 * 12.0;
                spans.push(span_at(&format!("c{c} line {i}"), 40.0 + 135.0 * c as f32, 110.0, y));
            }
        }
        assert_eq!(pieces(&spans), 5, "the banner, then each of the four columns");
    }

    /// A banner headline over four columns, the last of them a single line
    /// (the end of an article): that line fills a column's measure, so it is
    /// a column and its gutter counts, as the others' do.
    #[test]
    fn test_a_one_line_column_under_a_banner_still_counts_as_a_column() {
        let mut spans = vec![span_at(
            "A banner headline across all of the columns",
            40.0,
            520.0,
            740.0,
        )];
        for (c, lines) in [6usize, 6, 6, 1].into_iter().enumerate() {
            for i in 0..lines {
                let y = 700.0 - i as f32 * 12.0;
                spans.push(span_at(&format!("c{c} line {i}"), 40.0 + 135.0 * c as f32, 110.0, y));
            }
        }
        assert_eq!(pieces(&spans), 5, "a one-line column fills its measure");
    }

    /// A banner over three columns, and a date set half a column wide beyond
    /// the last of them: the date is no column, and is read with the last
    /// column beside it.
    #[test]
    fn test_a_date_half_a_column_wide_under_a_banner_is_no_column() {
        let mut spans = vec![span_at(
            "A banner headline across all of the columns",
            40.0,
            520.0,
            740.0,
        )];
        for c in 0..3 {
            for i in 0..6 {
                let y = 700.0 - i as f32 * 12.0;
                spans.push(span_at(&format!("c{c} line {i}"), 40.0 + 135.0 * c as f32, 110.0, y));
            }
        }
        spans.push(span_at("12 March 2026", 445.0, 60.0, 700.0));
        assert_eq!(pieces(&spans), 4, "the banner and three columns; the date is no column");
    }

    /// A letter whose body lines all run wider than the banner share of the
    /// page's text extent, with a few short lines standing in the margins (a
    /// heading, a page number, a date, a signature): the short lines are no
    /// columns and the page reads top to bottom.
    #[test]
    fn test_a_letter_with_wide_body_lines_and_short_stray_lines_is_one_column() {
        let mut spans = vec![
            span_at("12 March", 480.0, 60.0, 745.0),
            span_at("Dear Sir", 72.0, 60.0, 730.0),
            span_at("Re: your note", 180.0, 40.0, 715.0),
        ];
        for i in 0..20 {
            let y = 690.0 - i as f32 * 14.0;
            spans.push(span_at(&format!("body line {i}"), 72.0, 468.0, y));
        }
        spans.push(span_at("Yours faithfully", 360.0, 100.0, 380.0));
        spans.push(span_at("3", 290.0, 20.0, 60.0));
        assert_eq!(pieces(&spans), 1, "stray short lines beside wide body lines are not columns");
        let mut expected: Vec<(f32, String)> =
            spans.iter().map(|s| (s.bbox.y, s.text.clone())).collect();
        expected.sort_by(|a, b| b.0.total_cmp(&a.0));
        let ordered = GeometricStrategy::new()
            .apply(spans, &ReadingOrderContext::new())
            .unwrap();
        let got: Vec<&str> = ordered.iter().map(|o| o.span.text.as_str()).collect();
        let want: Vec<&str> = expected.iter().map(|(_, t)| t.as_str()).collect();
        assert_eq!(got, want);
    }

    /// The other control: a single-column page stays one column, whatever
    /// fragments its lines are drawn in.
    #[test]
    fn test_single_column_of_fragmented_lines_stays_one_column() {
        let mut spans = Vec::new();
        for i in 0..4 {
            let y = 700.0 - i as f32 * 15.0;
            spans.push(span_at("the first fragment of ", 60.0, 120.0, y));
            spans.push(span_at("the second fragment", 180.0, 110.0, y));
        }
        assert_eq!(pieces(&spans), 1, "one column drawn in fragments is still one column");
    }

    /// Three columns of `lines` lines each under nothing, 12 pt type at a
    /// 14 pt pitch from `top`, 110 pt wide, 135 pt apart from `x0`.
    fn columns(tag: &str, x0: f32, top: f32, count: usize, lines: usize) -> Vec<TextSpan> {
        let mut spans = Vec::new();
        for c in 0..count {
            for i in 0..lines {
                let y = top - 14.0 * i as f32;
                spans.push(span_at(&format!("{tag}{c}-{i}"), x0 + 135.0 * c as f32, 110.0, y));
            }
        }
        spans
    }

    fn order_of(spans: Vec<TextSpan>) -> Vec<String> {
        GeometricStrategy::new()
            .apply(spans, &ReadingOrderContext::new())
            .unwrap()
            .into_iter()
            .map(|o| o.span.text)
            .collect()
    }

    /// A headline over the first two of three columns is read with them,
    /// and the third column's own story after.
    #[test]
    fn test_a_headline_over_two_of_three_columns_is_read_with_those_two() {
        let mut spans = vec![span_at("headline", 40.0, 240.0, 740.0)];
        spans.extend(columns("a", 40.0, 710.0, 2, 8));
        spans.push(span_at("second", 310.0, 80.0, 740.0));
        spans.extend(columns("b", 310.0, 720.0, 1, 10));
        let got = order_of(spans);
        let at = |t: &str| got.iter().position(|s| s == t).unwrap();
        assert_eq!(at("headline"), 0, "{got:?}");
        assert!(at("a0-7") < at("a1-0"), "the first column whole first: {got:?}");
        assert!(at("a1-7") < at("second"), "the lead story before the second: {got:?}");
        assert!(at("second") < at("b0-0"), "{got:?}");
    }

    /// A banner across the page between two stories: the columns above it,
    /// then the banner, then the columns under it.
    #[test]
    fn test_a_banner_between_two_stories_parts_the_columns() {
        let mut spans = columns("u", 40.0, 740.0, 3, 6);
        spans.push(span_at("banner", 40.0, 380.0, 640.0));
        spans.extend(columns("d", 40.0, 610.0, 3, 6));
        let got = order_of(spans);
        let at = |t: &str| got.iter().position(|s| s == t).unwrap();
        assert!(at("u0-5") < at("u1-0") && at("u2-5") < at("banner"), "{got:?}");
        assert!(at("banner") < at("d0-0") && at("d0-5") < at("d1-0"), "{got:?}");
    }
}
