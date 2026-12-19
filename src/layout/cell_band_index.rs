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
        // An empty range holds no cell, as a walk from `lo` up to a lower
        // `hi` visits none.
        if lo > hi {
            return Vec::new();
        }
        if self.tall.is_empty() {
            // A cell is listed in every band of its extent, and each band
            // lists its cells by index: a cell met in band `b` for the first
            // time within the range (its first band, or `lo`) sorts by
            // `(b, index)`, so taking each cell only there gives the order
            // ascending and each cell once, with nothing to sort.
            let mut found: Vec<usize> = Vec::new();
            for (&b, cells) in self.bands.range(lo..=hi) {
                found.extend(
                    cells
                        .iter()
                        .copied()
                        .filter(|&ci| self.extent[ci].0.max(lo) == b),
                );
            }
            return found;
        }
        let mut found: Vec<usize> = Vec::new();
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
        found
    }

    /// How many (band, cell) entries the index holds: a measure of its size.
    #[cfg(test)]
    pub(crate) fn entries(&self) -> usize {
        self.bands.values().map(Vec::len).sum::<usize>() + self.tall.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a walk of every band, with each cell listed in every band it
    /// crosses, would visit first: the reference the index must match.
    fn walk(cells: &[(f32, f32)], h: f32, lo: i64, hi: i64) -> Vec<usize> {
        let band = |y: f32| (y / h).floor() as i64;
        let mut seen = Vec::new();
        for b in lo..=hi {
            for (ci, &(bottom, top)) in cells.iter().enumerate() {
                if (band(bottom)..=band(top)).contains(&b) && !seen.contains(&ci) {
                    seen.push(ci);
                }
            }
        }
        seen
    }

    /// Cells of ordinary height, in random places and sizes, including
    /// cells sharing bands and edges on band lines: the walk's order.
    #[test]
    fn test_near_without_tall_cells_matches_the_band_walk() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |m: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % m
        };
        for _ in 0..200 {
            let n = 1 + next(40) as usize;
            let cells: Vec<(f32, f32)> = (0..n)
                .map(|_| {
                    let bottom = next(400) as f32 - 100.0 + if next(3) == 0 { 0.0 } else { 0.5 };
                    let top = bottom + next(60) as f32;
                    (bottom, top)
                })
                .collect();
            let index = CellBandIndex::new(cells.iter().copied(), 18.0);
            assert!(index.tall.is_empty());
            for _ in 0..20 {
                let lo = next(30) as i64 - 8;
                let hi = lo + next(8) as i64 - 1;
                assert_eq!(index.near(lo, hi), walk(&cells, 18.0, lo, hi), "bands {lo}..={hi}");
            }
        }
    }

    #[test]
    fn test_near_visits_the_cells_a_band_walk_would_in_its_order() {
        let cells = [
            (100.0, 140.0),
            (100.0, 140.0),
            (140.0, 200.0),
            (60.0, 2500.0), // taller than the band limit
            (300.0, 320.0),
            (90.0, 101.0),
        ];
        let index = CellBandIndex::new(cells, 18.0);
        for (lo, hi) in [(4, 9), (5, 5), (0, 20), (16, 18), (130, 140), (-3, 2)] {
            assert_eq!(index.near(lo, hi), walk(&cells, 18.0, lo, hi), "bands {lo}..={hi}");
        }
    }

    /// A ruling at an extreme coordinate stretches a cell across millions of
    /// bands; the index still holds one entry for it.
    #[test]
    fn test_a_cell_stretched_by_a_far_ruling_takes_one_entry() {
        let index = CellBandIndex::new([(100.0, 200.0), (200.0, 2.0e8)], 18.0);
        assert!(index.entries() <= 8, "{} entries", index.entries());
        let top = index.band(2.0e8 - 50.0);
        assert_eq!(index.near(top - 1, top + 1), vec![1]);
        assert_eq!(index.near(5, 6), vec![0]);
    }

    /// A span's range reaching across the whole coordinate space is answered
    /// from the bands the index holds, not by walking the range.
    #[test]
    fn test_a_query_over_a_huge_range_is_answered_from_the_bands_held() {
        let index = CellBandIndex::new([(100.0, 140.0), (300.0, 320.0)], 18.0);
        assert_eq!(index.near(i64::MIN / 4, i64::MAX / 4), vec![0, 1]);
        let index = CellBandIndex::new([(f32::NAN, 10.0), (1.0e30, f32::INFINITY)], 18.0);
        assert_eq!(index.near(-1, 1).len(), 1, "no panic and no overflow");
        // A cell from the lowest band to the highest is one tall entry, and
        // a query across the whole range finds it, without overflow.
        let index =
            CellBandIndex::new([(f32::NEG_INFINITY, f32::INFINITY), (-f32::MAX, f32::MAX)], 18.0);
        assert_eq!(index.entries(), 2);
        assert_eq!(index.near(i64::MIN, i64::MAX), vec![0, 1]);
        assert_eq!(index.near(0, 0), vec![0, 1]);
        // An empty range holds none of them, tall or not.
        assert!(index.near(10, 5).is_empty());
        // A position falls in the band f32 division gives it, at any size.
        let index = CellBandIndex::new([(0.0, 1.0)], 18.0);
        let y = 158_400_016.0f32;
        assert_eq!(index.band(y), (y / 18.0).floor() as i64);
    }
}
