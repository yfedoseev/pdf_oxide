//! Every artifact upload declares how long it keeps what it uploads.
//!
//! 125.45 GB of live GitHub Actions artifacts across 8,807 artifacts, 88.11 GB
//! of it older than seven days. Five `actions/upload-artifact` steps in
//! `python.yml` set no `retention-days`, so they inherited the repository
//! default of **90**, and that workflow runs on every push and every PR across
//! a wheel matrix — a dozen ~10 MB wheels per run, sitting for three months.
//! Those five families alone were **50.68 GB across 5,868 artifacts**: 40% of
//! storage and 67% of the artifact count.
//!
//! Nothing was broken. A default was inherited, once, in one file.
//!
//! ## Why this is a test and not a one-line fix
//!
//! `python.yml` was the outlier, not the rule — `release.yml` caps 14 of 16
//! uploads at 7 days, `ci.yml` uses 1 and 7, `ruby.yml`, `php.yml` and
//! `scorecard.yml` all cap themselves. The project's habit was already right;
//! one file missed it and nothing noticed for three months, because an
//! uncapped upload is invisible until a bill or a quota arrives.
//!
//! the `fuzz` and `mutants` jobs of `quality.yml` were uncapped too and hold **0 bytes live** —
//! they run rarely enough that the gap never bit. That is the argument for
//! fixing the class rather than the instance: the two harmless ones are the
//! same defect as the 50 GB one, and which of them is expensive is decided by
//! how often the workflow happens to run.
//!
//! ## What this does not assert
//!
//! **Not a particular number.** `fips-packages.yml` uses 30 days deliberately,
//! for post-release debugging, and that is a choice rather than an oversight
//! even though it makes `pdf_oxide_fips-go` the largest single family at
//! 35.43 GB. Requiring 7 everywhere would overwrite a decision with a habit.
//! What is asserted is that a window was *chosen*.
//!
//! **Not the backlog.** The 88 GB already on the books ages out on its old
//! 90-day clock; reclaiming it needs `DELETE /repos/:owner/:repo/actions/
//! artifacts/:id` against the live repository, which no test can or should do.
//! Nor does this touch the repository-wide default, which applies to logs as
//! well as artifacts and is a judgement call.
//!
//! **Not the 403s.** an earlier report records two artifact-service 403s inside a
//! ~15-second window on 2026-09-08, with uploads succeeding either side and
//! githubstatus.com clean. That looks transient and is **not** established as
//! related to storage volume. An earlier report handles them as transients, with retries.

use std::path::{Path, PathBuf};

fn workflows_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(".github/workflows")
}

/// Every `actions/upload-artifact` step, as `(file, 1-based line, has a
/// window)`.
///
/// A step's inputs follow its `uses:` line, so the window is looked for in the
/// lines that follow — 14 is comfortably more than the longest `with:` block in
/// this repository and comfortably less than the distance to the next step.
fn upload_steps() -> Vec<(String, usize, bool)> {
    let mut out = Vec::new();
    let mut files: Vec<PathBuf> = std::fs::read_dir(workflows_dir())
        .expect("workflows directory")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "yml"))
        .collect();
    files.sort();
    for path in files {
        let text = std::fs::read_to_string(&path).expect("readable workflow");
        let lines: Vec<&str> = text.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            if line.contains("uses:") && line.contains("upload-artifact") {
                let window = lines[i..(i + 14).min(lines.len())].join("\n");
                out.push((
                    path.file_name().unwrap().to_string_lossy().into_owned(),
                    i + 1,
                    window.contains("retention-days"),
                ));
            }
        }
    }
    out
}

/// The scan sees an uncapped step when there is one to see.
///
/// Without this, the assertion below could pass because the scan found no
/// upload steps at all — which is exactly what a renamed action or a moved
/// directory would cause.
#[test]
fn test_the_scan_finds_upload_steps_and_can_tell_them_apart() {
    let steps = upload_steps();
    assert!(
        steps.len() >= 30,
        "expected the repository's ~37 artifact uploads; found {}. A scan that \
         finds nothing passes every assertion below",
        steps.len()
    );
    let capped = steps.iter().filter(|(_, _, c)| *c).count();
    assert!(
        capped >= 30,
        "only {capped} of {} upload steps carry a window, which suggests the \
         scan is looking in the wrong place rather than that the repository \
         regressed",
        steps.len()
    );
}

#[test]
fn test_no_artifact_upload_inherits_the_ninety_day_default() {
    let uncapped: Vec<String> = upload_steps()
        .into_iter()
        .filter(|(_, _, capped)| !capped)
        .map(|(file, line, _)| format!("{file}:{line}"))
        .collect();
    assert!(
        uncapped.is_empty(),
        "these artifact uploads set no `retention-days`, so they inherit the \
         repository default of 90. Five such steps in python.yml held \
         50.68 GB across 5,868 artifacts. Pick a window — 7 days unless the \
         artifact has a consumer past its own run:\n  {}",
        uncapped.join("\n  ")
    );
}

/// The window has to be a number a human chose, not a leftover.
#[test]
fn test_every_declared_window_is_a_plausible_number_of_days() {
    let dir = workflows_dir();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("workflows directory")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "yml"))
        .collect();
    files.sort();
    let mut bad = Vec::new();
    for path in files {
        let text = std::fs::read_to_string(&path).expect("readable workflow");
        for (i, line) in text.lines().enumerate() {
            let Some(value) = line.trim().strip_prefix("retention-days:") else {
                continue;
            };
            let value = value.trim();
            // GitHub allows 1-90 for a public repository; anything outside that
            // is silently clamped, which is a setting that does not do what it
            // says.
            match value.parse::<u32>() {
                Ok(days) if (1..=90).contains(&days) => {},
                _ => bad.push(format!(
                    "{}:{} -> {value:?}",
                    path.file_name().unwrap().to_string_lossy(),
                    i + 1
                )),
            }
        }
    }
    assert!(
        bad.is_empty(),
        "`retention-days` must be a literal 1-90; GitHub clamps anything else \
         without saying so:\n  {}",
        bad.join("\n  ")
    );
}
