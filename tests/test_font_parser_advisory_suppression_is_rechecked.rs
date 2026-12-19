//! The unmaintained-font-parser suppression is re-checked every week, and it
//! cannot outlive the dependency it covers.
//!
//! `osv-scanner.toml` suppresses the "unmaintained" advisory for `ttf-parser`
//! while our own font code still calls it. The suppression's retirement is a
//! port of those call sites to `skrifa`. The weekly Advisory Review lists
//! what still pulls the crate in and how many call sites remain. It must
//! resolve every feature of every workspace member, because a crate that comes
//! in only under `rendering` is still in the shipped bindings.
//!
//! The suppression is kept in step with the lock file: it stays while
//! `ttf-parser` is locked, and it must go in the same change that removes the
//! crate.

use std::path::PathBuf;

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read(rel: &str) -> String {
    let path = repo().join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

const ADVISORY: &str = "RUSTSEC-2026-0192";

#[test]
fn test_suppression_is_present_exactly_while_the_crate_is_locked() {
    let lock = read("Cargo.lock");
    let locked = lock.contains("\nname = \"ttf-parser\"\n");
    let osv = read("osv-scanner.toml");
    let suppressed = osv.contains(&format!("id = \"{ADVISORY}\""));
    assert_eq!(
        suppressed, locked,
        "ttf-parser locked: {locked}, its advisory suppressed: {suppressed}. Remove the suppression \
         in the change that removes the crate, and never suppress it while the crate is locked \
         without a retirement note"
    );
    if suppressed {
        let entry = &osv[osv.find(ADVISORY).unwrap()..];
        let entry = &entry[..entry.find("[[IgnoredVulns]]").unwrap_or(entry.len())];
        assert!(entry.contains("RETIRES WHEN"), "the suppression does not say when it retires");
        assert!(
            !entry.contains("upstream-gated"),
            "the suppression still calls the port upstream-gated"
        );
    }
}

#[test]
fn test_weekly_review_lists_dependents_under_every_feature_and_member() {
    let wf = read(".github/workflows/advisory-review.yml");
    assert!(wf.contains("schedule:"), "advisory-review.yml is not scheduled");
    let tree = wf
        .lines()
        .find(|l| l.contains("cargo tree") && l.contains("ttf-parser"))
        .expect("advisory-review.yml does not list the crates that pull ttf-parser in");
    for flag in ["--workspace", "--all-features"] {
        assert!(
            tree.contains(flag),
            "the dependents listing misses {flag}, so a path that exists only under some \
             feature or workspace member goes unseen: {tree}"
        );
    }
    assert!(
        wf.contains("grep -rn 'ttf_parser::' src"),
        "advisory-review.yml does not count the remaining call sites"
    );
}
