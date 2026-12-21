use super::*;

/// The corridors as a pass over every box at every sample point finds them.
fn corridors_by_counting(
    cols: &[(f32, f32)],
    lo: f32,
    hi: f32,
    step: f32,
    empty_max: usize,
    min_w: f32,
) -> Vec<(f32, f32)> {
    let straddle_at = |x: f32| {
        cols.iter()
            .filter(|(l, r)| *l + 2.0 < x && *r - 2.0 > x)
            .count()
    };
    let mut out = Vec::new();
    let (mut run_start, mut in_run) = (lo, false);
    let mut x = lo;
    while x <= hi {
        if straddle_at(x) <= empty_max {
            if !in_run {
                run_start = x;
                in_run = true;
            }
        } else if in_run {
            if x - run_start >= min_w {
                out.push((run_start, x));
            }
            in_run = false;
        }
        x += step;
    }
    if in_run && hi - run_start >= min_w {
        out.push((run_start, hi));
    }
    out
}

#[test]
fn test_a_page_placed_far_from_the_origin_ends_the_sweep_instead_of_stalling_it() {
    // At 1e9 a step of one point does not move an `f32`.
    let cols = [(1.0e9f32, 1.0e9 + 50.0)];
    let found = PdfDocument::empty_corridors(&cols, 1.0e9, 1.0e9 + 200.0, 1.0, 0, 6.0);
    assert!(found.len() <= 1, "{found:?}");
}

#[test]
fn test_corridors_found_by_a_sweep_match_those_found_by_counting_at_each_sample() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 10_000) as f32 / 10_000.0
    };
    for round in 0..300 {
        let n = 1 + (next() * 60.0) as usize;
        let cols: Vec<(f32, f32)> = (0..n)
            .map(|_| {
                let l = next() * 500.0;
                (l, l + next() * 120.0)
            })
            .collect();
        let step = 0.5 + next() * 2.5;
        let empty_max = (next() * 3.0) as usize;
        let (lo, hi) = (next() * 20.0, 400.0 + next() * 200.0);
        assert_eq!(
            PdfDocument::empty_corridors(&cols, lo, hi, step, empty_max, 6.0),
            corridors_by_counting(&cols, lo, hi, step, empty_max, 6.0),
            "round {round}"
        );
    }
}
