//! A test must not report success because its fixture is missing.
//!
//! The idiom, from `test_page_classification_accuracy.rs` before this issue:
//!
//! ```ignore
//! let p = "tests/fixtures/real/wiki_cat_ja.pdf";
//! if !std::path::Path::new(p).exists() {
//!     eprintln!("[classification] CJK fixture missing, skipping: {p}");
//!     return;
//! }
//! ```
//!
//! The `eprintln!` is why it survived: it *looks* like a skip. The harness
//! records a **pass**. The fixtures are large and gitignored, so on any machine
//! without the corpus these tests are green while asserting nothing — and
//! `real_japanese_article_is_not_misclassified_scanned` is then a name claiming
//! a property nothing checked.
//!
//! CONTRIBUTING §7 is the governing text and this is its sharpest case: *"If a
//! test's name says what it proves, it proves that."*
//!
//! **Why this one matters more than its size suggests.** It is a reporting
//! defect, not a behaviour defect, so it sets the confidence level for every
//! other test in the suite — including every revert-gate in this milestone. A
//! "red on baseline" claim is worth exactly what the runner's honesty is worth.
//!
//! The remedy is `#[ignore]`, not `panic!`: a fresh clone stays usable and the
//! runner *reports* the skip, so the count is visible. `panic!` would make a
//! corpus-less `cargo test` red for every contributor.
//!
//! **The issue's own reproduction grep returns zero** —
//! `grep -rn "if !path.exists() { return" tests/` — because the idiom is
//! written across four lines. Anyone re-checking with it would conclude the
//! issue was stale. This test uses a multi-line scan, which is also why its
//! count is higher than the reported 50: **60 sites across 25 files** before
//! this change, **53 across 22** after the seven the issue singles out were
//! converted, and **none** once the rest were: tests on tracked fixtures lost
//! their guard (the `open` fails loudly), tests on corpus files are `#[ignore]`
//! with a hard assertion. The debt list below is empty and stays so.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn crate_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Files still carrying the idiom, and therefore still able to pass without
/// asserting. **This list is debt and must only shrink**; it reached empty
/// and a new entry is a regression. Converting a file means giving each
/// affected test `#[ignore]` and a hard assertion (corpus fixture), or
/// dropping the guard where the fixture is tracked.
const NOT_YET_CONVERTED: &[&str] = &[];

/// The shapes that turn a missing input into a pass:
///
/// - `if !<check> { … return; }` within a few lines, where the check asks
///   whether something is there — `.exists()`, `.is_file()`, or a helper
///   such as `models_present()` / `have(…)`;
/// - a `return` just after a message saying the input was skipped, missing,
///   absent or unavailable — the `let … else` and `None => return` forms,
///   which print instead of testing a path.
fn self_skipping_sites(text: &str) -> Vec<usize> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::new();
    let asks_presence = |t: &str| {
        t.contains(".exists()")
            || t.contains(".is_file()")
            || t.contains("_present()")
            || t.contains("have(")
            || t.contains("available")
    };
    let says_skipped = |t: &str| {
        let l = t.to_lowercase();
        (l.contains("println!") || l.contains("eprintln!"))
            && [
                "skip",
                "missing",
                "absent",
                "unavailable",
                "not available",
                "not provisioned",
            ]
            .iter()
            .any(|w| l.contains(w))
    };
    for (i, line) in lines.iter().enumerate() {
        let t = line.trim_start();
        let window = |n: usize| lines[i..(i + n).min(lines.len())].join("\n");
        let guard = t.starts_with("if !") && asks_presence(t) && window(6).contains("return");
        let message = says_skipped(t) && window(4).contains("return");
        if guard || message {
            out.push(i + 1);
        }
    }
    out.dedup_by(|a, b| a.abs_diff(*b) <= 4);
    out
}

/// Every test source: the integration tests (with their helper modules)
/// and the test code of the library — a `_tests/` file whole, any other
/// `src/` file from its first `#[cfg(test)]` on, the lines before it blanked so line numbers stay
/// true. `src/bin` is left out: a tool that checks its input exists is
/// doing its job.
fn test_files() -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut stack = vec![crate_root().join("tests"), crate_root().join("src")];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let rel = path
                .strip_prefix(crate_root())
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            if path.is_dir() {
                if rel != "src/bin" && rel != "tests/fixtures" {
                    stack.push(path);
                }
                continue;
            }
            if path.extension().is_none_or(|e| e != "rs") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            let text = if rel.starts_with("src/") && !rel.contains("/_tests/") {
                let mut seen = false;
                text.lines()
                    .map(|l| {
                        seen |= l.trim_start().starts_with("#[cfg(test)]");
                        if seen {
                            l
                        } else {
                            ""
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            } else {
                text
            };
            out.push((rel, text));
        }
    }
    out
}

#[test]
fn test_no_new_test_passes_because_its_fixture_is_absent() {
    let files = test_files();
    // Premise: the scan must see the suite, or every assertion is vacuous.
    assert!(
        files.len() > 50,
        "premise: expected many integration tests, found {}",
        files.len()
    );

    assert!(
        files
            .iter()
            .any(|(rel, text)| rel.contains("/_tests/") && text.contains("#[test]")),
        "premise: the library's unit tests, in `_tests/`, are read"
    );

    let listed: BTreeSet<&str> = NOT_YET_CONVERTED.iter().copied().collect();
    let mut offenders = Vec::new();
    let mut still_offending: BTreeSet<String> = BTreeSet::new();

    for (rel, text) in &files {
        // This file is *about* the idiom; its own strings describe it.
        if rel == "tests/test_no_test_passes_because_its_fixture_is_absent.rs" {
            continue;
        }
        let sites = self_skipping_sites(text);
        if sites.is_empty() {
            continue;
        }
        still_offending.insert(rel.clone());
        if !listed.contains(rel.as_str()) {
            offenders.push(format!(
                "{rel}: {} site(s) at line(s) {}",
                sites.len(),
                sites
                    .iter()
                    .map(|l| l.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    }

    assert!(
        offenders.is_empty(),
        "these tests return early — reporting a PASS — when a fixture is \
         missing, and are not on the known-debt list. A test that is green \
         because its input is absent is a name asserting a property nothing \
         checked (CONTRIBUTING §7). Use `#[ignore]` and a hard \
         assertion instead, so the runner reports a skip:\n  {}",
        offenders.join("\n  ")
    );

    // The shrink assertion: a converted file must leave the list, or the list
    // stops describing the tree and starts excusing it.
    let stale: Vec<&str> = NOT_YET_CONVERTED
        .iter()
        .copied()
        .filter(|f| !still_offending.contains(*f))
        .collect();
    assert!(
        stale.is_empty(),
        "these files are listed as not-yet-converted but no longer self-skip — \
         remove them so the list keeps shrinking:\n  {}",
        stale.join("\n  ")
    );
}

#[test]
fn test_tests_guarding_this_release_are_ignored_not_self_skipping() {
    // Each guards a defect class under active work in this release, so each
    // was reporting "protected" precisely where it protected nothing. (The
    // others once listed here were real-page tests, since replaced by
    // synthetic ones that need no corpus.)
    const CONVERTED: &[(&str, &str)] = &[(
        "tests/test_page_classification_accuracy.rs",
        "real_japanese_article_is_not_misclassified_scanned",
    )];

    for (file, func) in CONVERTED {
        let path = crate_root().join(file);
        assert!(Path::new(&path).exists(), "premise: {file} must exist");
        let text = std::fs::read_to_string(&path).expect("read");
        let needle = format!("fn {func}()");
        let at = text
            .find(&needle)
            .unwrap_or_else(|| panic!("{file} must still define {func}"));
        // The attributes sit immediately above the fn.
        let head = &text[at.saturating_sub(400)..at];
        assert!(
            head.contains("#[ignore"),
            "{func} must be #[ignore]d, so a corpus-less run reports it as \
             skipped rather than passed"
        );
        let body_end = text[at..]
            .find("\n#[")
            .map(|o| at + o)
            .unwrap_or(text.len());
        let body = &text[at..body_end];
        assert!(
            self_skipping_sites(body).is_empty(),
            "{func} still returns early on a missing fixture; with #[ignore] in \
             place the check should assert instead, so running it with \
             --ignored on a machine without the corpus fails loudly"
        );
    }
}
