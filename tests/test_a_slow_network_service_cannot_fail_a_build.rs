//! A network call CI makes before any project code runs must not be able to
//! turn a passing branch red.
//!
//! Three shapes of this were reported, and they share one
//! property: the failure happens before the change under test is exercised, so
//! the red tells a contributor nothing, and re-pushing an identical commit
//! makes it green. The last 40 `python.yml` runs at the time of the report:
//! 19 success, 5 failure, 14 cancelled.
//!
//! | call | how it failed | how it is held |
//! |---|---|---|
//! | artifact upload / download | transient 403 from the artifact service | `./.github/actions/{upload,download}-artifact-retry`, three attempts |
//! | `actions/cache` restore | *"The operation was aborted due to timeout"* | `continue-on-error: true` — a cache is an optimisation |
//! | `docker run`'s implicit image pull | daemon timeout, exit 125 | an explicit `docker pull` loop, three attempts |
//!
//! The distinction the third row turns on: the step *inside* that container
//! had retried its own package fetch (`apt-get -o Acquire::Retries=3`) since
//! it was written. The pull that has to succeed before any of that runs had
//! none.
//!
//! This is a workflow-text gate rather than a behavioural one, which is worth
//! naming: it cannot prove CI is reliable, only that these three mitigations
//! are still present. That is the thing that silently disappears in an edit.

use std::path::{Path, PathBuf};

/// Every workflow, and every action of this repository the workflows share,
/// but for the wrappers that do the retrying.
fn workflows() -> Vec<(String, String)> {
    let github = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(".github");
    let mut out = Vec::new();
    for dir in ["workflows", "actions"] {
        let dir = github.join(dir);
        let entries = std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()));
        for entry in entries.flatten() {
            let name = file_name(&entry.path());
            let path = if entry.path().is_dir() {
                entry.path().join("action.yml")
            } else {
                entry.path()
            };
            if name.ends_with("-artifact-retry") || path.extension().is_none_or(|e| e != "yml") {
                continue;
            }
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
            out.push((name, text));
        }
    }
    out.sort();
    out
}

fn file_name(p: &Path) -> String {
    p.file_name().unwrap_or_default().to_string_lossy().into()
}

/// The step-level keys attached to the `uses:` line at `idx`, looking back far
/// enough to cover a comment block and the `- name:` above it.
fn step_window(lines: &[&str], idx: usize) -> String {
    let start = idx.saturating_sub(12);
    lines[start..=idx].join("\n")
}

#[test]
fn test_a_cache_timeout_cannot_fail_a_job() {
    let mut missing = Vec::new();
    let mut found = 0usize;
    for (name, text) in workflows() {
        let lines: Vec<&str> = text.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            // The action whole, or its restore or save half.
            let is_cache = [
                "actions/cache@",
                "actions/cache/restore@",
                "actions/cache/save@",
            ]
            .iter()
            .any(|action| line.contains(action));
            if is_cache && line.contains("uses:") {
                found += 1;
                if !step_window(&lines, i).contains("continue-on-error: true") {
                    missing.push(format!("{name}:{}", i + 1));
                }
            }
        }
    }
    assert!(
        found > 15,
        "premise: expected the workflows to restore caches, found {found} steps"
    );
    assert!(
        missing.is_empty(),
        "these cache steps can fail their job when the cache service times out. \
         A cache is an optimisation: missing it costs time, it cannot make a \
         correct build wrong. Add `continue-on-error: true`:\n  {}",
        missing.join("\n  ")
    );
}

#[test]
fn test_a_container_image_is_pulled_with_a_retry_before_it_is_run() {
    for (name, text) in workflows() {
        for (i, line) in text.lines().enumerate() {
            let trimmed = line.trim_start();
            if !trimmed.starts_with("docker run") {
                continue;
            }
            // A `docker run` whose failure is swallowed cannot redden a branch.
            // The advisory scans end their pipeline with `|| true` for exactly
            // that reason, and need no pull of their own.
            let rest: String = text.lines().skip(i).take(8).collect::<Vec<_>>().join("\n");
            if rest.contains("|| true") {
                continue;
            }
            assert!(
                text.contains("docker pull"),
                "{name}:{}: `docker run` pulls its image implicitly and that pull \
                 has no retry — a slow Docker Hub exits 125 before any project \
                 code runs. Pull the image in its own retried step \
                 first, or make this step's failure non-fatal.",
                i + 1
            );
        }
    }
}

/// The artifact half, which an earlier report showed is worse than a red build: in
/// `release.yml` every job downstream of a failed upload is *skipped*, so the
/// release looked finished from the outside while the publish chain had not
/// run.
#[test]
fn test_artifact_transfers_go_through_the_retrying_wrappers() {
    let mut bare = Vec::new();
    for (name, text) in workflows() {
        for (i, line) in text.lines().enumerate() {
            let t = line.trim_start();
            if t.starts_with("uses: actions/upload-artifact@")
                || t.starts_with("uses: actions/download-artifact@")
            {
                bare.push(format!("{name}:{}: {t}", i + 1));
            }
        }
    }
    assert!(
        bare.is_empty(),
        "these steps call the artifact actions directly, with no retry. A \
         transient 403 from the artifact service then fails the job, and in \
         release.yml every downstream job is skipped — the release looks \
         finished while the publish chain did not run. Use \
         `./.github/actions/upload-artifact-retry` or \
         `./.github/actions/download-artifact-retry`:\n  {}",
        bare.join("\n  ")
    );
}
