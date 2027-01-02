//! Searches among the heights of a page's runs, each in logarithmic time.

use std::ops::Range;

/// The places in `heights`, which are in order and hold no NaN, of those at most `reach`
/// from `y`.
pub(crate) fn near(heights: &[f32], y: f32, reach: f32) -> Range<usize> {
    let from = heights.partition_point(|height| height - y < -reach);
    let to = heights.partition_point(|height| height - y <= reach);
    from..to.max(from)
}

/// Runs by height, each with a number, for the highest number of those near a height.
pub(crate) struct NumbersByHeight {
    heights: Vec<f32>,
    /// Where in `heights` each run is; none for one at no height.
    places: Vec<Option<usize>>,
    /// The numbers, from the middle on, and before them the higher of each two: the two of
    /// `n` are at `2n` and `2n + 1`.
    highest: Vec<f32>,
}

impl NumbersByHeight {
    /// The runs at `heights`, none of them with a number yet.
    pub(crate) fn new(heights: &[f32]) -> Self {
        let mut order: Vec<usize> = (0..heights.len()).collect();
        order.retain(|&run| !heights[run].is_nan());
        order.sort_by(|&a, &b| heights[a].total_cmp(&heights[b]));
        let mut places = vec![None; heights.len()];
        for (place, &run) in order.iter().enumerate() {
            places[run] = Some(place);
        }
        Self {
            highest: vec![f32::NEG_INFINITY; 2 * order.len()],
            heights: order.into_iter().map(|run| heights[run]).collect(),
            places,
        }
    }

    /// Gives `run` its `number`, if that is one.
    pub(crate) fn set(&mut self, run: usize, number: f32) {
        let Some(place) = self.places[run] else {
            return;
        };
        let mut at = place + self.heights.len();
        while at > 0 {
            self.highest[at] = self.highest[at].max(number);
            at /= 2;
        }
    }

    /// The highest number of the runs at most `reach` from `y`; minus infinity where none
    /// has one.
    pub(crate) fn highest_near(&self, y: f32, reach: f32) -> f32 {
        let near = near(&self.heights, y, reach);
        let (mut from, mut to) = (near.start + self.heights.len(), near.end + self.heights.len());
        let mut highest = f32::NEG_INFINITY;
        while from < to {
            if from % 2 == 1 {
                highest = highest.max(self.highest[from]);
                from += 1;
            }
            if to % 2 == 1 {
                to -= 1;
                highest = highest.max(self.highest[to]);
            }
            from /= 2;
            to /= 2;
        }
        highest
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each search finds what a walk over all the runs does, with heights in common, at
    /// the edge of the reach, and without a number.
    #[test]
    fn test_the_highest_number_near_a_height_is_that_of_a_walk() {
        const ODD: [f32; 4] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0];
        for len in [0usize, 1, 2, 7, 64, 100] {
            let heights: Vec<f32> = (0..len)
                .map(|i| {
                    if i % 9 == 8 {
                        ODD[i % 4]
                    } else {
                        (i * 37 % 50) as f32 * 0.5
                    }
                })
                .collect();
            let mut runs = NumbersByHeight::new(&heights);
            let mut numbers = vec![f32::NEG_INFINITY; len];
            for run in (0..len).filter(|run| run % 3 != 0) {
                numbers[run] = (run * 61 % 101) as f32;
                runs.set(run, numbers[run]);
            }
            for y in (-4..60).map(|y| y as f32 * 0.5).chain(ODD) {
                for reach in [0.0, 0.5, 1.2, 100.0, f32::INFINITY, f32::NAN] {
                    let of_a_walk = (0..len)
                        .filter(|&run| (heights[run] - y).abs() <= reach)
                        .map(|run| numbers[run])
                        .fold(f32::NEG_INFINITY, f32::max);
                    let found = runs.highest_near(y, reach);
                    assert_eq!(found, of_a_walk, "{reach} around {y} among {len}");
                }
            }
        }
    }
}
