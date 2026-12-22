/// Keys follow float order, and a negative zero takes the key of zero.
#[test]
fn test_an_ordered_key_follows_float_order_and_joins_the_zeros() {
    assert_eq!(super::ordered_key(-0.0), super::ordered_key(0.0));
    let xs = [-1e6f32, -2.5, -1e-6, 0.0, 1e-6, 2.5, 1e6];
    for w in xs.windows(2) {
        assert!(super::ordered_key(w[0]) < super::ordered_key(w[1]), "{w:?}");
    }
}

use super::*;

/// A value from a small set of awkward ones, or a number in ±1000.
fn value(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let r = (*state >> 33) as u32;
    match r % 23 {
        0 => f32::NAN,
        1 => f32::INFINITY,
        2 => f32::NEG_INFINITY,
        3 => -0.0,
        4 => 1e7,
        _ => ((r >> 5) % 2000) as f32 / 1.0 - 1000.0 + ((r >> 16) % 8) as f32 * 0.75,
    }
}

#[test]
fn test_edges_strictly_between_two_bounds_are_those_a_scan_accepts() {
    let mut state = 23u64;
    for _ in 0..400 {
        let n = 1 + (value(&mut state).abs() as usize % 40);
        let edges: Vec<Edge> = (0..n)
            .map(|_| Edge {
                coord: value(&mut state),
                start: value(&mut state),
                end: value(&mut state),
            })
            .collect();
        let index = EdgesByCoord::new(&edges);
        for _ in 0..20 {
            let (lo, hi) = (value(&mut state), value(&mut state));
            let mut scan: Vec<usize> = (0..n)
                .filter(|&i| edges[i].coord > lo && edges[i].coord < hi)
                .collect();
            let mut found: Vec<usize> = index
                .strictly_between(lo, hi)
                .filter(|&i| edges[i].coord > lo && edges[i].coord < hi)
                .collect();
            scan.sort_unstable();
            found.sort_unstable();
            assert_eq!(
                found,
                scan,
                "({lo}, {hi}) over {:?}",
                edges.iter().map(|e| e.coord).collect::<Vec<_>>()
            );
            // A scan's `any` and the index's agree.
            assert_eq!(found.is_empty(), scan.is_empty());
        }
    }
}

#[test]
fn test_the_edges_near_a_line_and_the_first_boundary_near_it_are_those_a_scan_finds() {
    let mut state = 37u64;
    for _ in 0..400 {
        let n = 1 + (value(&mut state).abs() as usize % 40);
        let edges: Vec<Edge> = (0..n)
            .map(|_| Edge {
                coord: value(&mut state),
                start: 0.0,
                end: 1.0,
            })
            .collect();
        let index = EdgesByCoord::new(&edges);
        let mut sorted: Vec<f32> = edges
            .iter()
            .map(|e| e.coord)
            .filter(|v| v.is_finite())
            .collect();
        sorted.sort_by(f32::total_cmp);
        for _ in 0..20 {
            let at = value(&mut state);
            let near: Vec<usize> = index
                .near(at)
                .into_iter()
                .filter(|&i| (edges[i].coord - at).abs() <= SNAP_TOL)
                .collect();
            let scan: Vec<usize> = (0..n)
                .filter(|&i| (edges[i].coord - at).abs() <= SNAP_TOL)
                .collect();
            assert_eq!(near, scan, "near {at}");
            let ascending = finite_ascending(&sorted);
            let first = first_within_tol(&sorted, sorted.len(), at, ascending);
            let scan_first = (0..sorted.len()).find(|&i| (sorted[i] - at).abs() <= SNAP_TOL);
            assert_eq!(first, scan_first, "first within tolerance of {at} in {sorted:?}");
        }
    }
}
