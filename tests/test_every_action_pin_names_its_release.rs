//! Every third-party action is pinned to one commit, and the comment beside the
//! pin names that commit's release.
//!
//! A pin reads `uses: owner/repo@<40-hex sha> # vX.Y.Z`. The SHA is what runs.
//! The comment is what a reviewer reads, and what Dependabot rewrites when it
//! bumps the pin. A comment of `# v4` beside a `v6.1.0` commit, or the same
//! action pinned to two commits in two workflows, makes a review approve one
//! thing while another runs. The SHA-to-tag match itself needs the network.
//! It was checked against each action's repository when the pins were set,
//! and Dependabot keeps it. These tests hold what can be read offline:
//!
//! - every `uses:` of a remote action is pinned to a full SHA;
//! - its comment is an exact release (`v1.17.0`, `2.37.2`), not a moving
//!   major tag (`v1`) or a branch;
//! - every workflow and local action pins an action to the same SHA, with
//!   the same comment.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn yaml_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .flatten()
    {
        let p = entry.path();
        if p.is_dir() {
            yaml_files(&p, out);
        } else if p.extension().is_some_and(|e| e == "yml" || e == "yaml") {
            out.push(p);
        }
    }
}

/// `(file, line, action, ref, comment)` for every remote `uses:`.
fn pins() -> Vec<(String, usize, String, String, String)> {
    let mut files = Vec::new();
    yaml_files(&repo().join(".github"), &mut files);
    files.sort();
    assert!(files.len() >= 20, "found only {} YAML files under .github", files.len());
    let mut out = Vec::new();
    for f in files {
        let text = std::fs::read_to_string(&f).unwrap();
        let rel = f.strip_prefix(repo()).unwrap().display().to_string();
        for (n, line) in text.lines().enumerate() {
            let t = line.trim_start().trim_start_matches("- ");
            let Some(rest) = t.strip_prefix("uses:") else {
                continue;
            };
            let rest = rest.trim();
            if rest.starts_with("./") || rest.starts_with("docker://") {
                continue;
            }
            let (target, comment) = match rest.split_once('#') {
                Some((t, c)) => (t.trim(), c.trim()),
                None => (rest, ""),
            };
            let (action, git_ref) = target.split_once('@').unwrap_or((target, ""));
            out.push((
                rel.clone(),
                n + 1,
                action.to_string(),
                git_ref.to_string(),
                comment.to_string(),
            ));
        }
    }
    assert!(
        out.len() >= 100,
        "found only {} remote action uses — the scan drifted",
        out.len()
    );
    out
}

fn is_exact_release(comment: &str) -> bool {
    let v = comment.strip_prefix('v').unwrap_or(comment);
    let parts: Vec<&str> = v.split('.').collect();
    parts.len() >= 2
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
}

#[test]
fn test_every_remote_action_is_pinned_to_a_full_commit() {
    let bad: Vec<String> = pins()
        .into_iter()
        .filter(|(_, _, _, r, _)| !(r.len() == 40 && r.bytes().all(|b| b.is_ascii_hexdigit())))
        .map(|(f, n, a, r, _)| format!("{f}:{n}: {a}@{r}"))
        .collect();
    assert!(bad.is_empty(), "actions not pinned to a commit SHA:\n{}", bad.join("\n"));
}

#[test]
fn test_every_pin_comment_names_an_exact_release() {
    let bad: Vec<String> = pins()
        .into_iter()
        .filter(|(_, _, _, _, c)| !is_exact_release(c))
        .map(|(f, n, a, _, c)| format!("{f}:{n}: {a} # {c}"))
        .collect();
    assert!(
        bad.is_empty(),
        "pin comments that name a moving tag or branch, not the pinned release:\n{}",
        bad.join("\n")
    );
}

#[test]
fn test_each_action_is_pinned_to_one_commit_everywhere() {
    let mut seen: BTreeMap<String, BTreeMap<(String, String), Vec<String>>> = BTreeMap::new();
    for (f, n, a, r, c) in pins() {
        seen.entry(a)
            .or_default()
            .entry((r, c))
            .or_default()
            .push(format!("{f}:{n}"));
    }
    let split: Vec<String> = seen
        .into_iter()
        .filter(|(_, pins)| pins.len() > 1)
        .map(|(a, pins)| {
            let variants: Vec<String> = pins
                .iter()
                .map(|((r, c), at)| {
                    format!("  {}… # {c} at {}", &r[..r.len().min(12)], at.join(", "))
                })
                .collect();
            format!("{a}:\n{}", variants.join("\n"))
        })
        .collect();
    assert!(
        split.is_empty(),
        "actions pinned differently in different places:\n{}",
        split.join("\n")
    );
}
