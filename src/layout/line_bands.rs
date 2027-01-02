//! The runs near a run's line, for searches that compare a run with its neighbours.

use crate::layout::TextSpan;
use std::cell::Cell;
use std::collections::HashMap;

/// The runs of a page by the line they stand on, and how many more of them may be looked
/// at: a page may set all its runs on one line, where each has all the others near it.
pub(crate) struct LineBands {
    /// The height of a band.
    band: f32,
    runs: HashMap<i32, Vec<usize>>,
    /// The comparisons left; `None` once more were asked for.
    left: Cell<Option<usize>>,
}

impl LineBands {
    /// The runs of `spans` in bands of `band` points, `most` of them to be looked at in all.
    pub(crate) fn new(spans: &[TextSpan], band: f32, most: usize) -> Self {
        let mut runs: HashMap<i32, Vec<usize>> = HashMap::new();
        for (i, span) in spans.iter().enumerate() {
            runs.entry(Self::band_of(span.bbox.y, band))
                .or_default()
                .push(i);
        }
        Self {
            band,
            runs,
            left: Cell::new(Some(most)),
        }
    }

    fn band_of(y: f32, band: f32) -> i32 {
        (y / band).round() as i32
    }

    /// Every run within a band's height of `y`, and some a little farther; none once the
    /// runs looked at are as many as allowed ([`Self::is_spent`]).
    pub(crate) fn near(&self, y: f32) -> impl Iterator<Item = usize> + '_ {
        let middle = Self::band_of(y, self.band);
        let bands = (middle.saturating_sub(2)..=middle.saturating_add(2))
            .filter_map(|band| self.runs.get(&band));
        let count: usize = bands.clone().map(Vec::len).sum();
        self.left
            .set(self.left.get().and_then(|left| left.checked_sub(count)));
        let allowed = !self.is_spent();
        bands.filter(move |_| allowed).flatten().copied()
    }

    /// Whether a search was given nothing because of the limit: what it found is not known.
    pub(crate) fn is_spent(&self) -> bool {
        self.left.get().is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Rect;

    fn runs_at(heights: &[f32]) -> Vec<TextSpan> {
        heights
            .iter()
            .map(|&y| TextSpan {
                bbox: Rect::new(0.0, y, 5.0, 10.0),
                ..Default::default()
            })
            .collect()
    }

    #[test]
    fn test_every_run_within_a_band_is_near() {
        let heights: Vec<f32> = (0..400).map(|i| i as f32 * 0.37 - 60.0).collect();
        let lines = LineBands::new(&runs_at(&heights), 4.0, usize::MAX);
        for &y in &heights {
            let near: Vec<usize> = lines.near(y).collect();
            let missing: Vec<usize> = (0..heights.len())
                .filter(|i| (heights[*i] - y).abs() <= 4.0 && !near.contains(i))
                .collect();
            assert_eq!(missing, Vec::<usize>::new(), "near {y}");
        }
    }

    #[test]
    fn test_a_search_past_the_limit_finds_nothing_and_is_told() {
        let lines = LineBands::new(&runs_at(&[10.0; 5]), 4.0, 12);
        let found: Vec<(usize, bool)> = (0..3)
            .map(|_| (lines.near(10.0).count(), lines.is_spent()))
            .collect();
        assert_eq!(found, [(5, false), (5, false), (0, true)]);
    }

    #[test]
    fn test_a_run_at_no_height_is_looked_for_without_overflow() {
        let heights = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0];
        let lines = LineBands::new(&runs_at(&heights), 4.0, usize::MAX);
        let near = |y: f32| lines.near(y).collect::<Vec<_>>();
        assert_eq!(heights.map(near), [vec![0, 3], vec![1], vec![2], vec![0, 3]]);
    }
}
