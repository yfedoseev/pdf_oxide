use super::*;

/// The indexed search finds what the scan finds, examines as many
/// candidates and spends as much of the budget: random pages of boxes on
/// a grid of whole points (so distances tie), from a few to hundreds of
/// boxes, with budgets small enough that each cut-off is reached.
#[test]
fn test_the_indexed_search_is_the_scan() {
    let mut state = 41u64;
    let mut r = |m: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % m
    };
    let area = |b: &Bx| b.width() * b.height();
    let tall = |b: &Bx| if b.width() >= 4.0 { b.height() } else { 0.0 };
    for page in 0..300 {
        let count = match r(3) {
            0 => 1 + r(40),
            1 => 60 + r(80),
            _ => 150 + r(400),
        } as usize;
        let bound = Bx::new(0.0, 0.0, 200.0 + r(400) as f32, 200.0 + r(600) as f32);
        let obstacles: Vec<Bx> = (0..count)
            .map(|_| {
                let (x, y) = (r(600) as f32 - 50.0, r(800) as f32 - 50.0);
                Bx::new(x, y, x + 1.0 + r(40) as f32, y + 1.0 + r(12) as f32)
            })
            .collect();
        let budgets = (20 + r(3_000) as usize, 50 + r(40_000) as usize);
        let results = 1 + r(64) as usize;
        let qualities: [(&str, &dyn Fn(&Bx) -> f32); 2] = [("area", &area), ("tall", &tall)];
        for (name, q) in qualities {
            let scan = search_by_scan(bound, &obstacles, q, results, 0.0, budgets);
            let indexed = search_indexed(bound, &obstacles, q, results, 0.0, budgets);
            assert_eq!(indexed, scan, "page {page} ({name}, {count} boxes, budgets {budgets:?})");
        }
    }
}

/// A small repeatable random sequence for the property below.
fn next(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*state >> 40) as f32) / ((1u64 << 24) as f32)
}

/// What the text alone rules out, nothing drawn can bring back: whenever
/// the cheap test says no separator can stand, the full search finds none,
/// whatever else the page draws. Pages of lines, of columns and of scattered
/// boxes, in several sizes of type.
#[test]
fn test_a_page_ruled_out_by_its_text_has_no_separators_whatever_is_drawn() {
    let mut state = 7u64;
    let (mut ruled_out, mut found) = (0, 0);
    for page in 0..3000 {
        let em = 6.0 + next(&mut state) * 10.0;
        let lines = 8 + (next(&mut state) * 50.0) as usize;
        let mut boxes = Vec::new();
        for line in 0..lines {
            let y = 700.0 - line as f32 * em * 1.2;
            let pieces: &[(f32, f32)] = match page % 4 {
                0 => &[(72.0, 540.0)],
                1 => &[(72.0, 290.0), (310.0, 540.0)],
                2 => &[(72.0, 150.0), (170.0, 540.0)],
                _ => &[(72.0, 72.0 + 468.0 * 0.5)],
            };
            for &(x0, x1) in pieces {
                let jitter = next(&mut state);
                let right = if page % 4 == 3 {
                    x0 + (x1 - x0) * jitter.max(0.1)
                } else {
                    x1 - jitter * 40.0
                };
                boxes.push((Bx::new(x0, y, right, y + em), em));
            }
        }
        // Some boxes on the grid's own lines, below the origin and thin.
        if page % 5 == 0 {
            let (w, h) = (em * 0.5, em * 1.2);
            let offset = -300.0 * next(&mut state);
            for b in &mut boxes {
                let x0 = (b.0.x0 / w).round() * w + offset;
                let y0 = (b.0.y0 / h).round() * h + offset;
                let thin = if next(&mut state) < 0.1 {
                    0.015
                } else {
                    b.0.width()
                };
                b.0 = Bx::new(x0, y0, x0 + thin, y0 + b.0.height());
            }
        }
        let drawn: Vec<Bx> = (0..(next(&mut state) * 6.0) as usize)
            .map(|_| {
                let (x, y) = (next(&mut state) * 500.0, next(&mut state) * 700.0);
                Bx::new(x, y, x + next(&mut state) * 300.0, y + next(&mut state) * 40.0)
            })
            .collect();
        let separators = column_separators(&boxes, &drawn);
        if !could_have_separators(&boxes) {
            ruled_out += 1;
            assert!(separators.is_empty(), "page {page} ruled out, found {separators:?}");
        }
        found += usize::from(!separators.is_empty());
    }
    assert!(ruled_out > 500, "the test ruled out only {ruled_out} pages");
    assert!(found > 500, "the search found separators on only {found} pages");
}

/// Lines of one column have no separator, and that takes no search.
#[test]
fn test_lines_of_one_column_are_ruled_out_by_their_text() {
    let boxes: Vec<(Bx, f32)> = (0..30)
        .map(|i| (Bx::new(72.0, 700.0 - i as f32 * 12.0, 500.0, 710.0 - i as f32 * 12.0), 10.0))
        .collect();
    assert!(!could_have_separators(&boxes));
}

/// Thousands of boxes over one another would mark the same cells again and
/// again: past a bound, the test leaves it to the search, whose own work is
/// bounded. Every cell is touched, so a test that ran on would say no.
#[test]
fn test_many_large_overlapping_boxes_are_left_to_the_search() {
    let boxes = vec![(Bx::new(0.0, 0.0, 1_000.0, 1_000.0), 10.0); 6_000];
    assert!(could_have_separators(&boxes));
}

/// So are boxes too thin to mark a cell, which still take work per row.
#[test]
fn test_many_tall_thin_boxes_are_left_to_the_search() {
    let boxes = vec![(Bx::new(100.0, -15_000.0, 100.01, 15_000.0), 0.02); 6_000];
    assert!(could_have_separators(&boxes));
}

/// Positions too large to measure to a hundredth of a point are left to
/// the search too.
#[test]
fn test_boxes_too_far_out_to_measure_are_left_to_the_search() {
    let boxes: Vec<(Bx, f32)> = (0..30)
        .map(|i| {
            let y = 700.0 - i as f32 * 12.0;
            (Bx::new(50_000.0, y, 50_400.0, y + 10.0), 10.0)
        })
        .collect();
    assert!(could_have_separators(&boxes));
}

/// Two columns can have one.
#[test]
fn test_two_columns_are_not_ruled_out_by_their_text() {
    let boxes: Vec<(Bx, f32)> = (0..60)
        .map(|i| {
            let x = if i % 2 == 0 { 72.0 } else { 320.0 };
            let y = 700.0 - (i / 2) as f32 * 12.0;
            (Bx::new(x, y, x + 200.0, y + 10.0), 10.0)
        })
        .collect();
    assert!(could_have_separators(&boxes));
    assert!(!column_separators(&boxes, &[]).is_empty());
}

/// A candidate of the reference search, holding its own list of obstacles.
struct Open {
    quality: f32,
    bx: Bx,
    obstacles: Vec<usize>,
    seen: usize,
}

impl PartialEq for Open {
    fn eq(&self, other: &Self) -> bool {
        self.quality == other.quality
    }
}

impl Eq for Open {}

impl PartialOrd for Open {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Open {
    fn cmp(&self, other: &Self) -> Ordering {
        self.quality.total_cmp(&other.quality)
    }
}

/// The search as it was written before its lists were cut down in place:
/// the reference the faster one must agree with exactly.
fn maximal_empty_rectangles_by_draining(
    bound: Bx,
    obstacles: &[Bx],
    quality: impl Fn(&Bx) -> f32,
    max_results: usize,
    min_quality: f32,
) -> Vec<Bx> {
    let mut obs: Vec<Bx> = obstacles
        .iter()
        .copied()
        .filter(|o| {
            o.x0.is_finite()
                && o.x1.is_finite()
                && o.y0.is_finite()
                && o.y1.is_finite()
                && o.width() > 0.0
                && o.height() > 0.0
                && o.overlaps(&bound)
        })
        .collect();
    let mut found: Vec<Bx> = Vec::new();
    let mut heap = BinaryHeap::new();
    let q = quality(&bound);
    if q > 0.0 && q >= min_quality {
        heap.push(Open {
            quality: q,
            bx: bound,
            obstacles: (0..obs.len()).collect(),
            seen: 0,
        });
    }
    let mut examined = 0;
    let mut refs = obs.len();
    while let Some(c) = heap.pop() {
        if found.len() >= max_results || examined >= MAX_CANDIDATES || refs > MAX_OBSTACLE_REFS {
            break;
        }
        examined += 1;
        // Pivot on the obstacle nearest the centre: splitting around it
        // makes the four pieces as even as the obstacles allow.
        let inside: Vec<usize> = c
            .obstacles
            .iter()
            .copied()
            .filter(|&i| obs[i].overlaps(&c.bx))
            .collect();
        let Some(&pivot) = inside.iter().min_by(|&&a, &&b| {
            obs[a]
                .centre_distance(&c.bx)
                .total_cmp(&obs[b].centre_distance(&c.bx))
        }) else {
            // Nothing inside: a maximal empty rectangle. It becomes an
            // obstacle to every later candidate.
            found.push(c.bx);
            obs.push(c.bx);
            let id = obs.len() - 1;
            let rest: Vec<Open> = heap.drain().collect();
            for mut r in rest {
                if r.bx.overlaps(&c.bx) {
                    r.obstacles.push(id);
                }
                heap.push(r);
            }
            continue;
        };
        let p = obs[pivot];
        let b = c.bx;
        for piece in [
            Bx::new(b.x0, b.y0, p.x0.max(b.x0), b.y1),
            Bx::new(p.x1.min(b.x1), b.y0, b.x1, b.y1),
            Bx::new(b.x0, b.y0, b.x1, p.y0.max(b.y0)),
            Bx::new(b.x0, p.y1.min(b.y1), b.x1, b.y1),
        ] {
            if piece.width() <= 0.0 || piece.height() <= 0.0 {
                continue;
            }
            let q = quality(&piece);
            if q <= 0.0 || q < min_quality {
                continue;
            }
            let obstacles: Vec<usize> = inside
                .iter()
                .copied()
                .filter(|&i| obs[i].overlaps(&piece))
                .collect();
            refs += obstacles.len();
            heap.push(Open {
                quality: q,
                bx: piece,
                obstacles,
                seen: 0,
            });
        }
    }
    found
}

#[test]
fn test_the_search_finds_what_the_draining_search_finds() {
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    for round in 0..2000 {
        // Integer coordinates, so that qualities and distances tie.
        let n = 1 + next(40) as usize;
        let obstacles: Vec<Bx> = (0..n)
            .map(|_| {
                let (x, y) = (next(30) as f32 * 10.0, next(30) as f32 * 10.0);
                Bx::new(x, y, x + 5.0 + next(8) as f32 * 10.0, y + 5.0 + next(4) as f32 * 10.0)
            })
            .collect();
        let bound = Bx::new(0.0, 0.0, 300.0, 300.0);
        let min_w = 10.0 + next(3) as f32 * 10.0;
        let tall = move |b: &Bx| if b.width() >= min_w { b.height() } else { 0.0 };
        let max_results = 1 + next(12) as usize;
        let min_quality = next(4) as f32 * 20.0;
        assert_eq!(
            maximal_empty_rectangles(bound, &obstacles, tall, max_results, min_quality),
            maximal_empty_rectangles_by_draining(bound, &obstacles, tall, max_results, min_quality),
            "round {round}"
        );
    }
}

/// The search reads each obstacle of a candidate twice: once to pick
/// the pivot, once to give it to the pieces that it reaches into. A page
/// of three columns of lines.
#[test]
fn test_the_search_reads_a_candidates_obstacles_twice() {
    let mut obstacles = Vec::new();
    for k in 0..60 {
        let y = 700.0 - 12.0 * k as f32;
        for x in [72.0, 230.0, 388.0] {
            obstacles.push(Bx::new(x, y, x + 140.0, y + 10.0));
        }
    }
    let bound = Bx::new(72.0, 0.0, 528.0, 710.0);
    let tall = |b: &Bx| if b.width() >= 10.0 { b.height() } else { 0.0 };
    OBSTACLE_READS.with(|n| n.set(0));
    CANDIDATE_OBSTACLES.with(|n| n.set(0));
    let found = maximal_empty_rectangles(bound, &obstacles, tall, 64, 48.0);
    assert!(found.len() >= 2, "{found:?}");
    let (reads, held) = (OBSTACLE_READS.with(|n| n.get()), CANDIDATE_OBSTACLES.with(|n| n.get()));
    assert!(held > 0);
    assert!(reads <= 2 * held, "{reads} reads of {held} obstacles held");
}

/// Two columns of lines with a gutter between them: the tallest empty
/// rectangle at least a gutter wide is the gutter, running the height of
/// the columns.
#[test]
fn test_the_gutter_of_two_columns_is_found() {
    let mut obstacles = Vec::new();
    for k in 0..20 {
        let y = 700.0 - 12.0 * k as f32;
        obstacles.push(Bx::new(72.0, y, 290.0, y + 10.0));
        obstacles.push(Bx::new(310.0, y, 530.0, y + 10.0));
    }
    let bound = Bx::new(72.0, 472.0, 530.0, 710.0);
    let tall = |b: &Bx| if b.width() >= 12.0 { b.height() } else { 0.0 };
    let found = maximal_empty_rectangles(bound, &obstacles, tall, 1, 0.0);
    assert_eq!(found.len(), 1);
    let g = found[0];
    assert!((g.x0 - 290.0).abs() < 0.01 && (g.x1 - 310.0).abs() < 0.01, "{g:?}");
    assert!(g.height() > 230.0, "{g:?}");
}

/// A rule drawn across a gutter closes it: the separators beside two
/// sections stop at the rule, where without it one runs past.
#[test]
fn test_a_rule_across_the_gutter_ends_its_separators() {
    let mut boxes = Vec::new();
    for k in 0..20 {
        let y = 700.0 - 12.0 * k as f32;
        boxes.push((Bx::new(72.0, y, 290.0, y + 10.0), 10.0));
        boxes.push((Bx::new(310.0, y, 530.0, y + 10.0), 10.0));
    }
    let rule = Bx::new(72.0, 586.0, 530.0, 586.0);
    let open = column_separators(&boxes, &[]);
    assert!(open.iter().any(|g| g.y0 < 586.0 && g.y1 > 586.0), "{open:?}");
    let closed = column_separators(&boxes, &[rule]);
    assert!(
        !closed.is_empty() && closed.iter().all(|g| g.y0 >= 586.0 || g.y1 <= 586.0),
        "{closed:?}"
    );
}

/// No rectangle reported overlaps an obstacle or another reported
/// rectangle.
#[test]
fn test_no_found_rectangle_overlaps_text_or_another() {
    let mut obstacles = Vec::new();
    for k in 0..30 {
        let x = 50.0 + (k * 37 % 400) as f32;
        let y = 100.0 + (k * 53 % 500) as f32;
        obstacles.push(Bx::new(x, y, x + 40.0, y + 10.0));
    }
    let bound = Bx::new(0.0, 0.0, 600.0, 700.0);
    let area = |b: &Bx| b.width() * b.height();
    let found = maximal_empty_rectangles(bound, &obstacles, area, 25, 0.0);
    assert!(!found.is_empty());
    for (i, a) in found.iter().enumerate() {
        assert!(obstacles.iter().all(|o| !a.overlaps(o)), "{a:?} covers text");
        for b in &found[i + 1..] {
            assert!(!a.overlaps(b), "{a:?} and {b:?} overlap");
        }
    }
    // Best first.
    assert!(found.windows(2).all(|w| area(&w[0]) >= area(&w[1])));
}

/// A page built to make every split a new candidate — a grid of tiny
/// boxes — returns in bounded time with what the budget allowed, and no
/// result overlaps a box.
#[test]
fn test_a_shattered_page_stays_bounded() {
    let mut obstacles = Vec::new();
    for i in 0..120 {
        for j in 0..120 {
            let (x, y) = (i as f32 * 5.0, j as f32 * 5.0);
            obstacles.push(Bx::new(x, y, x + 2.0, y + 2.0));
        }
    }
    let bound = Bx::new(0.0, 0.0, 600.0, 600.0);
    let start = crate::test_clock::thread_cpu();
    let found = maximal_empty_rectangles(bound, &obstacles, |b| b.width() * b.height(), 64, 0.0);
    assert!(
        crate::test_clock::thread_cpu().saturating_sub(start) < std::time::Duration::from_secs(20),
        "bounded"
    );
    for f in &found {
        assert!(obstacles.iter().all(|o| !f.overlaps(o)));
    }
    let boxes: Vec<(Bx, f32)> = obstacles.iter().map(|b| (*b, 2.0)).collect();
    assert!(column_separators(&boxes, &[]).is_empty(), "past the box cap no search runs");
}

/// A page with no text is one empty rectangle; degenerate and
/// non-finite boxes are not obstacles.
#[test]
fn test_an_empty_page_is_one_rectangle() {
    let bound = Bx::new(0.0, 0.0, 100.0, 100.0);
    let junk = [
        Bx::new(10.0, 10.0, 10.0, 50.0),
        Bx::new(f32::NAN, 0.0, 5.0, 5.0),
    ];
    let area = |b: &Bx| b.width() * b.height();
    assert_eq!(maximal_empty_rectangles(bound, &junk, area, 5, 0.0), vec![bound]);
}
