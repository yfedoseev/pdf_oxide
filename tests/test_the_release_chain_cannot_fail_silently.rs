//! The release chain fails loudly, and every artifact step retries.
//!
//! Four jobs across four workflows failed on a transient **403** from the
//! artifact service. The release then sat there with a published GitHub Release
//! and **no packages on any registry**.
//!
//! The reason it went unnoticed is the interesting part, and it is the N2
//! silent-loss shape in CI form: a failed upload fails one job, every job
//! downstream of it is then *skipped*, and GitHub renders a skipped job as a
//! grey tick. **The run does not look failed.**
//!
//! ## Three properties, measured over the YAML
//!
//! No clause governs this — it is CI. What makes it testable is that all three
//! properties are countable facts about the workflow files, the same shape as
//! the `--crate-type` gate that already caught a missed site.
//!
//! 1. **Every artifact step in every workflow retries.** `actions/upload-artifact`
//!    has no retry input, and `nick-fields/retry` runs shell commands rather
//!    than wrapping a `uses:` step, so the retry is spelled out in two local
//!    composite actions — two attempts under `continue-on-error`, then a third
//!    that is allowed to fail. Three is the count the repository's existing
//!    hand-rolled retries already use (`curl --retry 3`, `for n in 1 2 3`
//!    around `brew install`).
//!
//!    `release.yml`'s 35 sites were converted first — the file whose failure
//!    mode the issue singles out, because it is the one where a skip is
//!    invisible *and* consequential — and the other 35 across eight workflows
//!    were held in a debt list. The list is gone: there is nothing left on it,
//!    and the gate is now a boundary over the whole directory rather than a
//!    note about part of it.
//!
//! 2. **A job that uses a local action checks the repository out first.** A
//!    `uses: ./.github/actions/…` step is read from the workspace, so in a job
//!    with no `actions/checkout` it fails before the first download with
//!    "Can't find 'action.yml'". Four publish jobs in `release.yml` were
//!    converted that way, which would have failed the publish chain on its
//!    first run — the loud failure this issue asked for, but for the wrong
//!    reason, and on every run rather than on a 403. The publish jobs need
//!    nothing from the tree but the composites, so they check out
//!    `.github/actions` alone.
//!
//! 3. **A job that cannot legitimately skip, and skipped, fails the release.**
//!    `release-guard` runs `if: always()`, needs every job, and separates the
//!    two kinds of skip — a job carrying its own `if:` may skip by design
//!    (pre-release versions and pull requests are meant to skip publishing),
//!    while a job with **no** `if:` can only have been skipped because
//!    something upstream failed.
//!
//! **These tests verify the YAML, not the behaviour.** Nothing here executes a
//! workflow, so "the retry fires on a 403" is *not* asserted — only that every
//! site routes through an action whose definition retries, that the action can
//! be found when it runs, and that every input survived the conversion. The
//! input-equivalence check was run mechanically at conversion time over the
//! parsed YAML: 70 sites, every job, kind and `with:` mapping identical before
//! and after.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn workflows_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(".github/workflows")
}

fn read(name: &str) -> String {
    let p = workflows_dir().join(name);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// Every `*.yml` / `*.yaml` under `.github/workflows`, sorted.
fn workflow_files() -> Vec<String> {
    let dir = std::fs::read_dir(workflows_dir()).expect("read .github/workflows");
    let mut names: Vec<String> = dir
        .flatten()
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.ends_with(".yml") || n.ends_with(".yaml"))
        .collect();
    names.sort();
    assert!(names.len() >= 9, "found only {} workflow files — the walk drifted", names.len());
    names
}

/// The `uses:` target of a step line, in either spelling (`uses: …` or
/// `- uses: …`), or `None` for any other line.
fn uses_target(line: &str) -> Option<&str> {
    let t = line.trim().trim_start_matches("- ").trim_start();
    t.strip_prefix("uses:").map(str::trim)
}

/// Bare `uses: actions/{upload,download}-artifact@…` occurrences in `yaml`.
///
/// **Both spellings.** A step may be written `uses: …` or `- uses: …`, and a
/// first version of this helper required the trimmed line to *start with*
/// `uses:` — so it silently missed every `- uses:` and reported
/// `release-fips.yml` as 10 sites where it has 13. The undercount showed up
/// only because the debt-list test printed when a count fell: a debt list that
/// quietly reads low is worse than none.
fn bare_artifact_uses(yaml: &str) -> usize {
    yaml.lines()
        .filter_map(uses_target)
        .filter(|u| {
            u.contains("actions/upload-artifact@") || u.contains("actions/download-artifact@")
        })
        .count()
}

/// Uses of the local retry actions in `yaml`, both spellings.
fn retry_action_uses(yaml: &str) -> usize {
    yaml.lines()
        .filter_map(uses_target)
        .filter(|u| u.contains("/.github/actions/") && u.contains("-artifact-retry"))
        .count()
}

/// Sites the two conversions covered: 35 in `release.yml`, 35 elsewhere. A
/// converted step is one retry-action use, so the directory-wide count of
/// those is the number of steps that were converted rather than deleted.
const CONVERTED_SITES: usize = 70;

#[test]
fn test_no_workflow_has_a_bare_artifact_step() {
    // The boundary. Every artifact step in every workflow file routes through
    // a retry; a new workflow, or a new step in an old one, that reaches for
    // actions/upload-artifact directly fails here with the file named.
    let mut offenders = Vec::new();
    for name in workflow_files() {
        let n = bare_artifact_uses(&read(&name));
        if n > 0 {
            offenders.push(format!("{name} ({n})"));
        }
    }
    assert!(
        offenders.is_empty(),
        "workflows with artifact steps that have no retry: {offenders:?}. A \
         transient 403 there fails the job outright; use \
         ./.github/actions/upload-artifact-retry or download-artifact-retry \
        "
    );
}

#[test]
fn test_every_artifact_step_routes_through_a_retry() {
    // The positive half: the sites did not simply disappear. 70 steps were
    // converted across nine files; a big drop means steps were deleted rather
    // than converted.
    let via_retry: usize = workflow_files()
        .iter()
        .map(|n| retry_action_uses(&read(n)))
        .sum();
    assert!(
        via_retry >= CONVERTED_SITES,
        "the workflows route only {via_retry} steps through a retry action; \
         the conversions covered {CONVERTED_SITES} sites, so a big drop means \
         steps were deleted rather than converted"
    );
}

#[test]
fn test_release_yml_routes_every_artifact_step_through_a_retry() {
    // release.yml on its own, because it is the file the issue is about: the
    // directory-wide count above could be satisfied while release.yml lost
    // steps and another file gained them.
    let via_retry = retry_action_uses(&read("release.yml"));
    assert!(
        via_retry >= 30,
        "release.yml routes only {via_retry} steps through a retry action; the \
         conversion covered 35 sites"
    );
}

#[test]
fn test_both_retry_actions_make_three_attempts() {
    // The definition has to actually retry. Two attempts under
    // continue-on-error and a third that is allowed to fail — a third attempt
    // that also swallowed its failure would turn a loud failure back into the
    // silent skip this exists to prevent.
    for dir in ["upload-artifact-retry", "download-artifact-retry"] {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(".github/actions")
            .join(dir)
            .join("action.yml");
        let yaml = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        let attempts = yaml.matches("uses: actions/").count();
        assert_eq!(attempts, 3, "{dir} makes {attempts} attempt(s), expected 3");
        let tolerated = yaml.matches("continue-on-error: true").count();
        assert_eq!(
            tolerated, 2,
            "{dir} tolerates {tolerated} failures; the last attempt must fail \
             the job"
        );
    }
}

/// `(job, line, uses-target)` for every step in `yaml` that uses a local
/// action (`./.github/actions/…`) before any `actions/checkout` in its job.
///
/// Job headers are two-space-indented keys under `jobs:`. Steps are matched
/// by their `uses:` line in either spelling, so the walk sees the same lines
/// `bare_artifact_uses` and `retry_action_uses` count.
fn local_actions_without_checkout(yaml: &str) -> Vec<(String, usize, String)> {
    let mut out = Vec::new();
    let mut job: Option<String> = None;
    let mut checked_out = false;
    let mut in_jobs = false;
    for (i, line) in yaml.lines().enumerate() {
        if line.starts_with("jobs:") {
            in_jobs = true;
            continue;
        }
        if !in_jobs {
            continue;
        }
        let two = line.starts_with("  ") && !line.starts_with("   ");
        if two && line.trim_end().ends_with(':') && !line.trim_start().starts_with('#') {
            job = Some(line.trim().trim_end_matches(':').to_string());
            checked_out = false;
            continue;
        }
        let Some(target) = uses_target(line) else {
            continue;
        };
        if target.starts_with("actions/checkout@") {
            checked_out = true;
        } else if target.starts_with("./.github/actions/") && !checked_out {
            out.push((job.clone().unwrap_or_default(), i + 1, target.to_string()));
        }
    }
    out
}

#[test]
fn test_the_checkout_walker_sees_what_it_looks_for() {
    // The premise: a job with a local action and no checkout is reported, and
    // one with a checkout first is not. Without this a walker that reported
    // nothing would pass the gate below forever.
    let yaml = "jobs:\n  a:\n    steps:\n      - uses: ./.github/actions/x\n\
                \x20 b:\n    steps:\n      - uses: actions/checkout@sha # v7\n\
                \x20     - name: y\n        uses: ./.github/actions/x\n";
    let found = local_actions_without_checkout(yaml);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].0, "a");
    assert_eq!(found[0].1, 4);
}

#[test]
fn test_every_job_using_a_local_action_checks_the_repository_out_first() {
    // A local composite is read from the workspace. In a job with no
    // checkout the runner fails at the `uses:` line — "Can't find
    // 'action.yml'" — which is a loud failure on every run rather than a
    // retry on a 403. Four release.yml publish jobs were converted that way.
    let mut offenders = Vec::new();
    for name in workflow_files() {
        for (job, line, target) in local_actions_without_checkout(&read(&name)) {
            offenders.push(format!("{name}:{line} job {job:?} uses {target}"));
        }
    }
    assert!(
        offenders.is_empty(),
        "jobs that use a local action with no actions/checkout before it — \
         the runner cannot find the action's definition and the job fails \
         before its first artifact step:\n  {}",
        offenders.join("\n  ")
    );
}

#[test]
fn test_every_unconditional_release_job_is_guarded() {
    // The property the guard exists for, checked against the workflow's own job
    // graph rather than a copied list. A new job with no `if:` that is missing
    // from the guard's `needs` would be unguarded — skipped silently, exactly
    // as before.
    let yaml = read("release.yml");

    // Job headers are two-space-indented keys under `jobs:`; a job-level `if:`
    // is four-space-indented within one.
    let mut jobs: BTreeMap<String, bool> = BTreeMap::new(); // name -> has `if:`
    let mut current: Option<String> = None;
    let mut in_jobs = false;
    for line in yaml.lines() {
        if line.starts_with("jobs:") {
            in_jobs = true;
            continue;
        }
        if !in_jobs {
            continue;
        }
        let two = line.starts_with("  ") && !line.starts_with("   ");
        if two && line.trim_end().ends_with(':') && !line.trim_start().starts_with('#') {
            let name = line.trim().trim_end_matches(':').to_string();
            current = Some(name.clone());
            jobs.insert(name, false);
        } else if let Some(j) = current.as_deref() {
            let t = line.trim_start();
            let four = line.starts_with("    ") && !line.starts_with("     ");
            if four && (t.starts_with("if:")) {
                jobs.insert(j.to_string(), true);
            }
        }
    }
    jobs.remove("release-guard");
    assert!(jobs.len() > 20, "parsed only {} jobs — the parser drifted", jobs.len());

    let needs_block = yaml
        .split("release-guard:")
        .nth(1)
        .expect("release.yml must define release-guard");
    let unconditional: Vec<&String> = jobs
        .iter()
        .filter(|(_, has_if)| !**has_if)
        .map(|(n, _)| n)
        .collect();
    assert!(!unconditional.is_empty(), "no unconditional job found — the parser drifted");
    for job in unconditional {
        assert!(
            needs_block.contains(&format!("- {job}\n")),
            "job {job:?} has no `if:` of its own, so it can only be skipped \
             because something upstream failed — but it is not in \
             release-guard's `needs`, so that skip would go unreported"
        );
    }
}

#[test]
fn test_the_guard_runs_even_when_a_job_fails() {
    // Without a status function in its `if:` the guard is itself skipped by
    // the failure it exists to report, which is the defect wearing a hat. At a
    // tag it always runs. On a pull request's dry run it gives way to a
    // cancelled run only: a superseded run waiting for a runner to say so held
    // back the run that replaced it.
    let yaml = read("release.yml");
    let guard = yaml
        .split("release-guard:")
        .nth(1)
        .expect("release-guard must exist");
    let condition = guard
        .lines()
        .find_map(|l| l.strip_prefix("    if: "))
        .expect("release-guard has an `if:`");
    assert_eq!(
        condition, "${{ !cancelled() || github.event_name != 'pull_request' }}",
        "release-guard must run after a failure, and after anything at a tag"
    );
}

/// The guard's shell script, cut from release.yml: the `run: |` block of its
/// one step, with the YAML indentation removed.
#[cfg(unix)]
fn guard_script() -> String {
    let yaml = read("release.yml");
    let guard = yaml
        .split("release-guard:")
        .nth(1)
        .expect("release-guard must exist");
    let body = guard
        .split_once("        run: |\n")
        .expect("the guard's step runs a script")
        .1;
    body.lines()
        .take_while(|l| l.is_empty() || l.starts_with("          "))
        .map(|l| l.get(10..).unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Runs the guard's script on a `needs` result map; true when it passes.
#[cfg(unix)]
fn guard_passes(needs: &str) -> bool {
    let dir = std::env::temp_dir().join(format!("release_guard_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let summary = dir.join(format!("summary_{}", needs.len()));
    let status = std::process::Command::new("bash")
        .arg("-c")
        .arg(guard_script())
        .env("NEEDS", needs)
        .env("GITHUB_STEP_SUMMARY", &summary)
        .status()
        .expect("bash runs the guard (it needs bash and jq, as the runner has)");
    status.success()
}

#[cfg(unix)]
#[test]
fn test_the_guard_passes_an_event_its_validate_job_does_not_release() {
    // A pull request from a branch outside release/ skips `validate` by its
    // own `if:`, and with it every job that needs it: nothing failed, so the
    // guard passes.
    let needs = r#"{"validate":{"result":"skipped"},"build-binaries":{"result":"skipped"},"license-texts":{"result":"skipped"}}"#;
    assert!(guard_passes(needs), "a release the event does not run is no failure");
}

#[cfg(unix)]
#[test]
fn test_the_guard_still_fails_a_chain_skipped_after_validate_ran() {
    let needs = r#"{"validate":{"result":"success"},"build-binaries":{"result":"skipped"},"license-texts":{"result":"success"}}"#;
    assert!(!guard_passes(needs), "a build skipped after validate ran is a silent failure");
    let failed = r#"{"validate":{"result":"success"},"build-binaries":{"result":"failure"}}"#;
    assert!(!guard_passes(failed), "a failed job fails the guard");
    let fine = r#"{"validate":{"result":"success"},"build-binaries":{"result":"success"},"publish-pypi":{"result":"skipped"}}"#;
    assert!(guard_passes(fine), "a publish job with its own `if:` may skip");
}
