use super::*;

fn run(x: f32, y: f32, width: f32) -> ReplacedRun {
    ReplacedRun {
        bbox: Rect::new(x, y, width, 10.0),
        rotation_degrees: 0.0,
        mirrored: false,
        goes_back: false,
        hangs: false,
    }
}

fn text_of(runs: impl IntoIterator<Item = ReplacedRun>) -> Vec<Rect> {
    let mut text = ReplacedText::default();
    for run in runs {
        text.add(run);
    }
    text.runs.iter().map(|run| run.bbox).collect()
}

/// Strings that follow each other on a line are one run; another line, or a place farther
/// along, is another.
#[test]
fn test_strings_that_go_on_are_one_run() {
    assert_eq!(
        text_of([
            run(0.0, 0.0, 20.0),
            run(25.0, 0.0, 20.0),
            run(90.0, 0.0, 5.0),
            run(90.0, -12.0, 5.0),
        ]),
        [
            Rect::new(0.0, 0.0, 45.0, 10.0),
            Rect::new(90.0, 0.0, 5.0, 10.0),
            Rect::new(90.0, -12.0, 5.0, 10.0),
        ]
    );
}

/// The runs have a limit, and none is left out at it.
#[test]
fn test_the_last_run_takes_in_those_past_the_limit() {
    let lines = |count: usize| {
        let mut text = ReplacedText::default();
        for line in 0..count {
            text.add(run(0.0, line as f32 * 20.0, 5.0));
        }
        (text.runs.len(), text.runs.last().map(|run| run.bbox), text.is_cut)
    };
    let last = (MOST_RUNS - 1) as f32 * 20.0;
    assert_eq!(lines(MOST_RUNS), (MOST_RUNS, Some(Rect::new(0.0, last, 5.0, 10.0)), false));
    assert_eq!(lines(MOST_RUNS + 10), (MOST_RUNS, Some(Rect::new(0.0, last, 5.0, 210.0)), true));
}
