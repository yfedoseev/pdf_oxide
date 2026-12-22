use super::*;
use crate::model::{ArtifactType, PaginationSubtype};

fn run(text: &str, x: f32, y: f32, chrome: bool) -> TextSpan {
    TextSpan {
        text: text.to_string(),
        font_size: 10.0,
        bbox: crate::geometry::Rect::new(x, y, 60.0, 10.0),
        artifact_type: chrome.then_some(ArtifactType::Pagination(PaginationSubtype::Header)),
        ..TextSpan::default()
    }
}

#[test]
fn test_chrome_and_content_part_between_lines_and_never_within_one() {
    let head = run("Running head", 72.0, 760.0, true);
    let body = run("Body under it", 72.0, 748.0, false);
    let next_head = run("Second head line", 72.0, 748.0, true);
    let beside = run("label", 20.0, 760.0, false);
    assert!(chrome_meets_content(&body, &head), "chrome, then body on the next line");
    assert!(!chrome_meets_content(&next_head, &head), "two lines of one running element");
    assert!(!chrome_meets_content(&head, &beside), "one line, chrome beside content");
    assert!(!chrome_meets_content(&body, &run("Body above", 72.0, 762.0, false)));
    // A repeated cell and the row's values a few points off its baseline.
    let cell = run("Band name", 72.0, 500.0, true);
    let values = run("2440 | 17", 200.0, 506.0, false);
    assert!(!chrome_meets_content(&values, &cell), "one row of a table");
    // White space between two lines of chrome parts nothing.
    let blank = run(" ", 72.0, 738.0, false);
    assert!(!chrome_meets_content(&blank, &head));
    assert!(!chrome_meets_content(&next_head, &blank));
    // A running line inferred from repetition parts nothing.
    let mut inferred = run("Repeated terms line", 72.0, 748.0, false);
    inferred.artifact_type = Some(ArtifactType::InferredRunningLine);
    assert!(!chrome_meets_content(&inferred, &run("Body above", 72.0, 762.0, false)));
}

#[cfg(test)]
mod line_separation_tests {
    use super::*;

    /// A word turned 48° clockwise (text matrix 2.10 −2.35 2.35 2.10, 3.15 pt
    /// glyphs): its first letter is one run, the rest a second run starting
    /// where the letter's advance ends. Both runs share one baseline, so they
    /// are on one line however long each run is; the hull of a longer run
    /// reaches further down the page, which is no line step.
    #[test]
    fn test_two_runs_on_one_slanted_baseline_are_one_line() {
        let run = |text: &str, x: f32, y: f32, width: f32| TextSpan {
            text: text.to_string(),
            font_size: 3.15,
            bbox: crate::geometry::Rect::new(x, y, width, 3.15),
            rotation_degrees: -48.26,
            ..TextSpan::default()
        };
        let letter = run("k", 363.86, 492.6, 2.1);
        let rest = run("aremotil us", 365.2, 491.16, 18.48);
        let step = line_separation_y(&letter, &rest);
        assert!(step < 0.5 * 3.15, "a line step of {step} between runs on one baseline");
    }

    /// An axis's tick labels each turned 45°, set side by side along the
    /// axis: their baselines are parallel and a label apart, but the page
    /// sets them on one row, and they stay on it.
    #[test]
    fn test_slanted_tick_labels_side_by_side_stay_on_one_row() {
        let tick = |text: &str, x: f32| TextSpan {
            text: text.to_string(),
            font_size: 7.0,
            bbox: crate::geometry::Rect::new(x, 100.0, 18.0, 7.0),
            rotation_degrees: 45.0,
            ..TextSpan::default()
        };
        let step = line_separation_y(&tick("0.0025", 130.0), &tick("0.0050", 160.0));
        assert!(step < 0.5 * 7.0, "a line step of {step} between ticks on one row");
    }
}
