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
