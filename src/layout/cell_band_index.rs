//! An index of table cells by horizontal band, for finding the cells near a
//! text span. Its size follows the page's content, not its coordinates.
//!
//! A cell is listed in every band its box crosses, up to [`MAX_BANDS`]
//! bands; a taller cell is kept on a short list of its own and checked by
//! overlap. A query visits only the bands that hold cells, so a cell or a
//! span whose box reaches far up or down the page (a ruling drawn at an
//! extreme coordinate joins its table's grid) costs no more than one of
//! ordinary height.
//!
//! [`CellBandIndex::near`] returns the cells whose bands meet a span's,
//! ordered as a walk of the span's bands from the lowest would first meet
//! them (by the first band they share with the span, then by cell index),
//! each cell once.

use std::collections::BTreeMap;

/// The most bands a cell is listed in. 64 bands of 18 pt reach past 1,100
/// pt, taller than any ordinary page; only a cell stretched by a far ruling
/// goes past it.
pub(crate) const MAX_BANDS: i64 = 64;

/// The furthest band from zero a position is put in. 2^40 bands of 18 pt
/// reach past any coordinate a page can hold, and keep every difference of
/// two bands, plus one, far inside `i64`.
const BAND_LIMIT: i64 = 1 << 40;

/// Cells by band.
pub(crate) struct CellBandIndex {
    band_height: f32,
    bands: BTreeMap<i64, Vec<usize>>,
    /// Cells taller than [`MAX_BANDS`]: (first band, last band, cell).
    tall: Vec<(i64, i64, usize)>,
    /// Each cell's first and last band, by cell index.
    extent: Vec<(i64, i64)>,
}

impl CellBandIndex {
    /// The index of `cells`, each given as its bottom and top y, in
    /// `band_height`-high bands.
    pub(crate) fn new(cells: impl IntoIterator<Item = (f32, f32)>, band_height: f32) -> Self {
        let mut index = Self {
            band_height,
            bands: BTreeMap::new(),
            tall: Vec::new(),
            extent: Vec::new(),
        };
        for (ci, (bottom, top)) in cells.into_iter().enumerate() {
            let (lo, hi) = (index.band(bottom), index.band(top));
            index.extent.push((lo, hi));
            if hi.saturating_sub(lo) >= MAX_BANDS {
                index.tall.push((lo, hi, ci));
            } else {
                for b in lo..=hi {
                    index.bands.entry(b).or_default().push(ci);
                }
            }
        }
        index
    }

    /// The band `y` falls in, within [-`BAND_LIMIT`, `BAND_LIMIT`]: a
    /// position past the limit (or infinite) is in the last band, one that is
    /// not a number in band 0.
    pub(crate) fn band(&self, y: f32) -> i64 {
        // Divided in f32, as the bands were always computed, so a position
        // falls in the same band at any magnitude.
        let b = (y / self.band_height).floor();
        if b.is_nan() {
            0
        } else {
            (f64::from(b).clamp(-(BAND_LIMIT as f64), BAND_LIMIT as f64)) as i64
        }
    }

    /// The cells in bands `lo..=hi`, in the order described in the module
    /// documentation.
    pub(crate) fn near(&self, lo: i64, hi: i64) -> Vec<usize> {
        let mut found = Vec::new();
        self.near_into(lo, hi, &mut found);
        found
    }

    /// [`Self::near`] into a list of the caller's, which is emptied first: a
    /// caller asking once per run of a page keeps one list.
    pub(crate) fn near_into(&self, lo: i64, hi: i64, found: &mut Vec<usize>) {
        found.clear();
        // An empty range holds no cell, as a walk from `lo` up to a lower
        // `hi` visits none.
        if lo > hi {
            return;
        }
        if self.tall.is_empty() {
            // A cell is listed in every band of its extent, and each band
            // lists its cells by index: a cell met in band `b` for the first
            // time within the range (its first band, or `lo`) sorts by
            // `(b, index)`, so taking each cell only there gives the order
            // ascending and each cell once, with nothing to sort.
            for (&b, cells) in self.bands.range(lo..=hi) {
                found.extend(
                    cells
                        .iter()
                        .copied()
                        .filter(|&ci| self.extent[ci].0.max(lo) == b),
                );
            }
            return;
        }
        // Only the bands that hold cells within the range are visited,
        // however wide the range.
        for cells in self.bands.range(lo..=hi).map(|(_, cells)| cells) {
            found.extend_from_slice(cells);
        }
        found.extend(
            self.tall
                .iter()
                .filter(|&&(tlo, thi, _)| tlo <= hi && thi >= lo)
                .map(|&(_, _, ci)| ci),
        );
        found.sort_unstable_by_key(|&ci| (self.extent[ci].0.max(lo), ci));
        found.dedup();
    }

    /// How many (band, cell) entries the index holds: a measure of its size.
    #[cfg(test)]
    pub(crate) fn entries(&self) -> usize {
        self.bands.values().map(Vec::len).sum::<usize>() + self.tall.len()
    }
}

#[cfg(test)]
#[path = "_tests/cell_band_index__tests.rs"]
mod tests;
