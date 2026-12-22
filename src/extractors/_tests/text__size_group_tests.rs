use super::SizeGroups;

/// The windows hold every span a full scan would let through the size
/// and depth gates, in the page-wide order.
#[test]
fn test_size_group_windows_hold_every_base_a_full_scan_finds_in_order() {
    let mut seed = 0x2545_F491u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for round in 0..200 {
        let n = 1 + (next() % 60) as usize;
        let spans: Vec<(f32, f32)> = (0..n)
            .map(|_| {
                let y = (next() % 400) as f32 / 2.0;
                let size = match next() % 12 {
                    0 => f32::NAN,
                    1 => 0.0,
                    2 => f32::INFINITY,
                    k => [4.0, 6.0, 6.5, 9.0, 10.0, 12.0, 24.0, 60.0, 500.0, 7.9][k as usize - 3],
                };
                (y, size)
            })
            .collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| crate::utils::safe_float_cmp(spans[a].0, spans[b].0));
        let groups = SizeGroups::new(&order, |k| spans[k]);
        let page_max = spans.iter().map(|s| s.1).fold(0.0f32, f32::max);
        for probe in 0..n {
            let (y, size) = spans[probe];
            let above = size * 1.15;
            let mut got = Vec::new();
            groups.window(above, y, 0.75, page_max * 0.75, &mut got);
            // Every base the gates can accept is in the window.
            let wanted: Vec<usize> = order
                .iter()
                .copied()
                .filter(|&k| {
                    let (by, bfs) = spans[k];
                    let deep = bfs * 0.75;
                    // The pass's gate skips a base no larger than 1.15 em.
                    let gate = bfs.is_nan() || above.is_nan() || bfs > above;
                    let reach = if bfs.is_nan() { page_max * 0.75 } else { deep };
                    let reach = if bfs > 0.0 { reach } else { page_max * 0.75 };
                    gate && by >= y - reach && by <= y
                })
                .collect();
            for k in &wanted {
                assert!(got.contains(k), "round {round}: base {k} missing for {probe}");
            }
            // In the page-wide order.
            let rank = |k: usize| order.iter().position(|&o| o == k).unwrap();
            assert!(got.windows(2).all(|w| rank(w[0]) < rank(w[1])), "round {round}");
        }
    }
}
