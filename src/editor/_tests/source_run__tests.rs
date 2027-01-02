use super::*;

const PAGE: Rect = Rect {
    x: 10.0,
    y: 20.0,
    width: 600.0,
    height: 800.0,
};

fn run(angle: f32, turned: i32) -> SourceRun {
    SourceRun {
        angle,
        mirrored: false,
        goes_back: false,
        hangs: false,
        turned,
        page: PAGE,
        elsewhere: Vec::new(),
        past_pen: Vec::new(),
        is_unsure: false,
    }
}

/// The boxes `run` is drawn in for a box, to the nearest point.
fn boxes(run: SourceRun, bbox: Rect) -> Vec<[i32; 4]> {
    run.areas(&bbox)
        .iter()
        .map(|region| region.bbox.map(|n| n.round() as i32))
        .collect()
}

#[test]
fn test_an_upright_run_stands_in_its_box() {
    let bbox = Rect::new(100.0, 200.0, 50.0, 12.0);
    assert_eq!(boxes(SourceRun::UPRIGHT, bbox), [[100, 200, 150, 212]]);
    assert_eq!(SourceRun::UPRIGHT.matrix(&bbox), None);
}

#[test]
fn test_a_run_set_sideways_stands_up_from_its_origin() {
    let bbox = Rect::new(100.0, 200.0, 50.0, 12.0);
    assert_eq!(boxes(run(90.0, 0), bbox), [[88, 200, 100, 250]]);
    assert_eq!(boxes(run(-90.0, 0), bbox), [[100, 150, 112, 200]]);
}

/// The box of a run on a page shown turned is turned with the page.
#[test]
fn test_a_run_of_a_turned_page_is_turned_back() {
    for turned in [90, 180, 270] {
        let user_space = Rect::new(100.0 - PAGE.x, 200.0 - PAGE.y, 50.0, 12.0);
        let shown = crate::document::PdfDocument::rotate_span_bbox(
            user_space,
            turned,
            PAGE.width,
            PAGE.height,
        );
        let bbox = Rect::new(shown.x + PAGE.x, shown.y + PAGE.y, shown.width, shown.height);
        assert_eq!(boxes(run(90.0, turned), bbox), [[88, 200, 100, 250]], "{turned}");
    }
}

#[test]
fn test_a_run_a_page_is_turned_half_way_for_is_drawn_upside_down() {
    let bbox = Rect::new(470.0, 628.0, 50.0, 12.0);
    assert_eq!(boxes(run(180.0, 180), bbox), [[100, 200, 150, 212]]);
    assert_eq!(run(180.0, 180).matrix(&bbox), Some([-1.0, 0.0, 0.0, -1.0, 150.0, 212.0]));
    // An upright one on the same page is shown upside down.
    assert_eq!(boxes(run(0.0, 180), bbox), [[100, 200, 150, 212]]);
    assert_eq!(run(0.0, 180).matrix(&bbox), Some([1.0, 0.0, 0.0, 1.0, 100.0, 200.0]));
}

/// Text beside a leaning run, inside the box around all of it, stays.
#[test]
fn test_a_leaning_run_is_taken_in_pieces_along_it() {
    let pieces = boxes(run(45.0, 0), Rect::new(0.0, 0.0, 40.0, 10.0));
    assert_eq!(
        pieces,
        [
            [-7, 0, 7, 14],
            [0, 7, 14, 21],
            [7, 14, 21, 28],
            [14, 21, 28, 35]
        ]
    );
}

/// The nearest origin is found over the edges of the grid, and none that is far.
#[test]
fn test_the_nearest_origin_is_found_in_every_direction() {
    let origins = Origins::of(vec![(4.0, 4.0), (4.0, 4.0), (-3.0, 9.5), (500.0, 4.0)]);
    for (x, y, expected) in [
        (4.0, 4.0, 0.0),
        (3.5, 4.0, 0.5),
        (4.0, 2.5, 1.5),
        (-3.0, 11.0, 1.5),
        (-1.5, 9.5, 1.5),
        (4.0, 6.5, f32::INFINITY),
        (100.0, 100.0, f32::INFINITY),
    ] {
        assert_eq!(origins.distance_to(x, y), expected, "{x} {y}");
    }
    let held: usize = origins.0.values().map(Vec::len).sum();
    assert_eq!(held, 3, "a point that is there twice is held once");
}

fn upright(x: f32, y: f32, width: f32) -> ReplacedRun {
    ReplacedRun {
        bbox: Rect::new(x, y, width, 10.0),
        rotation_degrees: 0.0,
        mirrored: false,
        goes_back: false,
        hangs: false,
    }
}

/// A text read at `(x, y)` and drawn in `runs`.
fn replaced(x: f32, y: f32, runs: &[ReplacedRun]) -> ReplacedText {
    ReplacedText {
        opened: Some(upright(x, y, 0.0)),
        runs: runs.to_vec(),
        is_cut: false,
    }
}

/// What a run with the box `bbox` takes in: the boxes, and whether it is unsure.
fn taken_in(bbox: Rect, texts: &[ReplacedText]) -> (Vec<[i32; 4]>, bool) {
    let [taken] = taken_in_by([(SourceRun::UPRIGHT, bbox)], texts);
    taken
}

/// What each of `runs`, which are on one page, takes in.
fn taken_in_by<const N: usize>(
    mut runs: [(SourceRun, Rect); N],
    texts: &[ReplacedText],
) -> [(Vec<[i32; 4]>, bool); N] {
    let mut replaced: Vec<_> = runs.iter_mut().map(|(run, bbox)| (run, *bbox)).collect();
    SourceRun::share_out(&mut replaced, texts);
    runs.map(|(run, _)| {
        let boxes = run.elsewhere.iter();
        let boxes = boxes.map(|(area, _)| area.bbox.map(|n| n.round() as i32));
        (boxes.collect(), run.is_unsure())
    })
}

/// The text is known by the place it is read at, where nothing may be drawn.
#[test]
fn test_a_run_takes_in_the_texts_that_are_read_in_its_box() {
    let here = Rect::new(20.0, 100.0, 50.0, 10.0);
    let below = upright(20.0, 80.0, 30.0);
    let others = [
        replaced(20.0, 60.0, &[upright(20.0, 60.0, 5.0)]),
        replaced(90.0, 100.0, &[upright(90.0, 100.0, 5.0)]),
    ];
    let mut texts = vec![replaced(20.0, 100.0, &[below])];
    texts.extend(others.clone());
    assert_eq!(taken_in(here, &texts), (vec![[20, 80, 50, 90]], false));
    // A box may hold more than one text, in the order they are read.
    texts.push(replaced(50.0, 100.0, &[upright(50.0, 40.0, 5.0)]));
    assert_eq!(taken_in(here, &texts), (vec![[20, 80, 50, 90], [50, 40, 55, 50]], false));
    // None is read there.
    assert_eq!(taken_in(here, &others), (vec![], true));
    // The last run of a text that was cut reaches around other text.
    texts[0].is_cut = true;
    assert!(taken_in(here, &texts).1);
}

/// Texts that are all read in one place are not looked through for each other without end.
#[test]
fn test_texts_piled_up_are_looked_at_as_often_as_allowed() {
    let texts = vec![replaced(20.0, 100.0, &[]); 1000];
    let mut by_place = TextsByPlace::of(&texts);
    by_place.looks = 2 * 1000 * (1 + LOOKS_PER_TEXT) + 500;
    let here = [RedactionRegion::from_rect(20.0, 100.0, 70.0, 110.0, None)];
    let found = [(); 4].map(|()| by_place.read_in(&here).map(|found| found.len()));
    assert_eq!(found, [Some(1000), Some(1000), None, None]);
}

/// Where two runs touch, the text of the second is read at the end of the first. It is that
/// of the run its glyphs begin in, however the line lies on the page.
#[test]
fn test_a_run_leaves_the_text_of_the_one_it_touches() {
    for angle in [0.0, 30.0, 90.0, 180.0, 270.0] {
        let (sin, cos) = f32::to_radians(angle).sin_cos();
        let at = |along: f32, width: f32| ReplacedRun {
            bbox: Rect::new(300.0 + along * cos, 300.0 + along * sin, width, 10.0),
            rotation_degrees: angle,
            mirrored: false,
            goes_back: false,
            hangs: false,
        };
        let text = |along: f32, first: ReplacedRun, farther: f32| ReplacedText {
            opened: Some(at(along, 0.0)),
            runs: vec![first, upright(20.0, farther, 30.0)],
            is_cut: false,
        };
        let texts = [
            text(0.0, at(0.0, 50.0), 100.0),
            text(50.0, at(50.0, 40.0), 60.0),
        ];
        let runs = [at(0.0, 50.0), at(50.0, 40.0)].map(|run| (SourceRun::drawn_at(&run), run.bbox));
        let farther = |taken: &(Vec<[i32; 4]>, bool)| (taken.0.last().copied(), taken.1);
        let taken = taken_in_by(runs, &texts);
        assert_eq!(
            [farther(&taken[0]), farther(&taken[1])],
            [
                (Some([20, 100, 50, 110]), false),
                (Some([20, 60, 50, 70]), false)
            ],
            "{angle}"
        );
        let lower = |taken: &(Vec<[i32; 4]>, bool)| taken.0.iter().any(|b| b[1] == 60);
        assert!(!lower(&taken[0]), "{angle}: {:?}", taken[0].0);
    }
}

/// A text that is read where two runs touch and begins in neither may be that of either.
#[test]
fn test_a_text_that_begins_in_neither_of_two_runs_leaves_both_unsure() {
    let runs = [
        (SourceRun::UPRIGHT, Rect::new(20.0, 100.0, 50.0, 10.0)),
        (SourceRun::UPRIGHT, Rect::new(70.0, 100.0, 50.0, 10.0)),
    ];
    let own = |x: f32| replaced(x, 100.0, &[upright(x, 100.0, 50.0)]);
    let texts = [own(20.0), own(70.0)];
    assert_eq!(taken_in_by(runs.clone(), &texts), [(vec![], false), (vec![], false)]);
    let texts = [
        own(20.0),
        replaced(70.0, 100.0, &[upright(20.0, 80.0, 9.0)]),
        own(70.0),
    ];
    assert_eq!(taken_in_by(runs, &texts).map(|taken| taken.1), [true, true]);
}

/// What is redacted for a run ends half way up, where it is turned too: the line above
/// stands on the top of its box.
#[test]
fn test_a_run_is_redacted_on_its_own_line() {
    let bbox = Rect::new(100.0, 200.0, 50.0, 12.0);
    for (run, expected) in [
        (SourceRun::UPRIGHT, [100, 200, 150, 206]),
        (run(90.0, 0), [94, 200, 100, 250]),
        (run(-90.0, 0), [100, 150, 106, 200]),
        (run(180.0, 0), [50, 194, 100, 200]),
    ] {
        let regions: Vec<[i32; 4]> = run
            .regions(&bbox)
            .iter()
            .map(|region| region.bbox.map(|n| n.round() as i32))
            .collect();
        assert_eq!(regions, [expected]);
    }
}
