//! Mechanical guards for the class an earlier report reports: a comment that states the
//! negation of the code beneath it.
//!
//! **A comment is not unit-testable, and pretending otherwise would be the same
//! class of defect this issue is about.** What *is* testable is the small set of
//! claims a comment can make that a machine can check against the tree. Two of
//! them are checked here, chosen because they are exactly the two claims that
//! went wrong:
//!
//! 1. A comment says a symbol is **stubbed** while that symbol has a real
//!    implementation. This is the worse of the two, because it does not merely
//!    misinform — it *supplies a rationale* for the code beneath it. At
//!    `ffi.rs:3571` a reader was told the silent degradation to raw-DER parsing
//!    was a deliberate accommodation for a missing feature, when it is the
//!    defect tracked as an earlier report. The comment converted a bug into an apparent
//!    design decision.
//! 2. A comment states a default that the declared signature contradicts. At
//!    `python.rs:826` the comment read *"Default (`include_artifacts=False`…)"*
//!    twenty lines below `include_artifacts=true`, and every other pyo3
//!    signature in the file agrees on `true`.
//!
//! Neither test can catch a comment that is merely stale in prose. They catch
//! the two shapes that misdirect triage, which is what the issue asks for.

use std::path::{Path, PathBuf};

fn crate_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn rust_sources(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            rust_sources(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// Identifiers written in backticks on this line.
fn backticked(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = line;
    while let Some(open) = rest.find('`') {
        rest = &rest[open + 1..];
        let Some(close) = rest.find('`') else { break };
        let name = &rest[..close];
        rest = &rest[close + 1..];
        if !name.is_empty()
            && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
            && name.chars().next().is_some_and(|c| !c.is_ascii_digit())
        {
            out.push(name.to_string());
        }
    }
    out
}

#[test]
fn test_no_comment_calls_an_implemented_symbol_stubbed() {
    let src = crate_root().join("src");
    let mut files = Vec::new();
    rust_sources(&src, &mut files);
    assert!(!files.is_empty(), "premise: src/ must contain Rust sources");

    // Every `fn <name>` defined anywhere in the crate. A name here is
    // implemented; a comment calling it stubbed is contradicting the tree.
    let mut defined: Vec<String> = Vec::new();
    let mut comment_claims: Vec<(String, String, usize)> = Vec::new();
    for path in &files {
        let Ok(text) = std::fs::read_to_string(path) else {
            continue;
        };
        for (i, line) in text.lines().enumerate() {
            let t = line.trim_start();
            if let Some(rest) = t.strip_prefix("fn ").or_else(|| {
                t.strip_prefix("pub fn ")
                    .or_else(|| t.strip_prefix("pub(crate) fn "))
            }) {
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if !name.is_empty() {
                    defined.push(name);
                }
            }
            // "stubbed", not "stub": `xycut.rs` uses the latter in its
            // typographic sense (a stub line), which is not a claim about a
            // symbol at all.
            if (t.starts_with("//") || t.starts_with("///")) && t.contains("stubbed") {
                for name in backticked(line) {
                    let rel = path
                        .strip_prefix(crate_root())
                        .unwrap_or(path)
                        .display()
                        .to_string();
                    comment_claims.push((rel, name, i + 1));
                }
            }
        }
    }

    let offenders: Vec<String> = comment_claims
        .iter()
        .filter(|(_, name, _)| defined.iter().any(|d| d == name))
        .map(|(file, name, line)| format!("{file}:{line} calls `{name}` a stub, but it is defined"))
        .collect();

    assert!(
        offenders.is_empty(),
        "a comment claims an implemented symbol is stubbed. Such a \
         comment supplies a false rationale for the code beneath it, which is \
         how a silent degradation read as a deliberate design choice:\n  {}",
        offenders.join("\n  ")
    );
}

#[test]
fn test_python_include_artifacts_default_is_true_everywhere() {
    // The claim the deleted comment got backwards. Pinned against the
    // signatures rather than the prose, so the next drift is caught even if
    // nobody reads the comment.
    let path = crate_root().join("src/python.rs");
    let text = std::fs::read_to_string(&path).expect("src/python.rs must be readable");

    let defaults: Vec<(usize, String)> = text
        .lines()
        .enumerate()
        // Signature lines only. Prose that *quotes* a default — including the
        // corrected comment this issue produced — is not a declaration of one,
        // and reading it as such is the same confusion in the opposite
        // direction.
        .filter(|(_, l)| l.contains("#[pyo3(signature") && l.contains("include_artifacts="))
        .map(|(i, l)| {
            let after = &l[l.find("include_artifacts=").unwrap() + "include_artifacts=".len()..];
            let value: String = after
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric())
                .collect();
            (i + 1, value)
        })
        .collect();

    assert!(
        !defaults.is_empty(),
        "premise: src/python.rs must declare include_artifacts defaults"
    );
    let wrong: Vec<String> = defaults
        .iter()
        .filter(|(_, v)| v != "true")
        .map(|(line, v)| format!("python.rs:{line} declares include_artifacts={v}"))
        .collect();
    assert!(
        wrong.is_empty(),
        "the include_artifacts default is documented as true and must stay \
         consistent across every signature:\n  {}",
        wrong.join("\n  ")
    );
}
