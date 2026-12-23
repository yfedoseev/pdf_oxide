use super::*;

/// A run whose centre is within the snap tolerance outside the grid is in
/// it only when a quarter of its extent or more is inside: a line set just
/// under the bottom rule, its em box over the rule by a point, is not.
#[test]
fn test_a_run_just_under_a_grid_is_outside_it() {
    let ys = [289.1, 317.9, 359.6];
    // An 8 pt line on baseline 282.24: centre 286.24, box 282.24..290.24.
    assert_eq!(grid_interval_for_extent(286.24, 282.24, 290.24, &ys, true), None);
    assert_eq!(grid_interval_for_extent(286.24, 282.24, 290.24, &ys, false), None);
    // A run straddling the rule, half of it inside, is in the first row.
    assert_eq!(grid_interval_for_extent(287.6, 284.1, 294.1, &ys, true), Some(0));
    // A run inside is in its row whatever its extent.
    assert_eq!(grid_interval_for_extent(300.0, 296.0, 304.0, &ys, true), Some(0));
}

/// The points of a grid are kept alike as flags and, past the size flags are
/// kept to, as a set.
#[test]
fn test_grid_points_are_kept_alike_at_any_size() {
    for (nx, ny) in [(5, 4), (1 << 20, 1 << 20), (usize::MAX, 2)] {
        let mut points = GridPoints::of(nx, ny);
        assert_eq!(matches!(points, GridPoints::Flags(_)), nx == 5);
        for k in [7, 3, 12, 3] {
            points.insert(k);
        }
        points.remove(7);
        assert!(points.contains(3) && !points.contains(7) && !points.contains(8));
        assert_eq!(points.all(), [3, 12]);
    }
}
