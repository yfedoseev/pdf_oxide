//! An unused-dependency exemption must not be hiding an unused dependency.
//!
//! `cargo-shear` reports an optional dependency as unused whenever the default
//! feature set does not activate it, which is a false positive for every
//! `dep:X` behind a feature. `Cargo.toml`'s
//! `[workspace.metadata.cargo-shear] ignored` list exists to silence those.
//!
//! One entry on that list was not a false positive. `pdfium-render` — a
//! binding to a second, C++ PDF engine — was reachable only through a
//! `table-ml` feature that gated no code at all: three mentions in the whole
//! repository, all three of them inside `Cargo.toml`. It had been there since
//! the initial commit, and the exemption was the reason: the one tool that
//! would have reported it had been told in advance to ignore it.
//!
//! So the exemption list needs a gate of its own. An entry earns its place by
//! naming a dependency the tree actually reaches — through Rust code, or, for
//! the handful that are link-time only, through an explicit note here saying
//! so. Silencing a linter is a claim, and a claim is a thing to check.

use std::path::{Path, PathBuf};

fn crate_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// The names inside `[workspace.metadata.cargo-shear] ignored = [ … ]`.
fn exempted_dependencies(manifest: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_table = false;
    let mut in_list = false;
    for line in manifest.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            in_table = trimmed == "[workspace.metadata.cargo-shear]";
            in_list = false;
            continue;
        }
        if !in_table {
            continue;
        }
        // `ignored-paths` is a different list in the same table.
        if trimmed.starts_with("ignored") && trimmed.contains('[') {
            let key = trimmed.split('=').next().unwrap_or("").trim();
            if key != "ignored" {
                continue;
            }
            in_list = true;
            continue;
        }
        if in_list {
            if trimmed.starts_with(']') {
                in_list = false;
                continue;
            }
            if let Some(name) = trimmed.trim_start_matches('"').split('"').next() {
                if !name.is_empty() && !name.starts_with('#') {
                    out.push(name.to_string());
                }
            }
        }
    }
    out
}

/// Dependencies whose presence is a link-time or build-time requirement with
/// no `use` to find: naming them in a feature IS the whole point of declaring
/// them. Each needs the reason, or it is indistinguishable from the defect
/// this file exists to catch.
const LINKED_NOT_CALLED: &[(&str, &str)] = &[
    (
        "getrandom_02",
        "a second copy of getrandom, pinned at 0.2 with the `js` feature, so the wasm build has an RNG \
         backend. Nothing calls it by that name — activating the feature IS the dependency's whole job.",
    ),
    (
        "web-sys",
        "`console` bindings for the wasm build, reached through `console_log`'s own feature rather than \
         by a path in this crate.",
    ),
];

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

/// Every Rust source in the crate, concatenated. Comments included: a name
/// that survives only in prose is exactly the case that needs reading.
fn all_rust_code() -> String {
    let mut files = Vec::new();
    for dir in ["src", "tests", "examples", "benches"] {
        rust_sources(&crate_root().join(dir), &mut files);
    }
    let mut out = String::new();
    for f in &files {
        if let Ok(text) = std::fs::read_to_string(f) {
            out.push_str(&text);
            out.push('\n');
        }
    }
    out
}

/// A crate is named `foo-bar` on crates.io and `foo_bar` in Rust.
fn is_referenced(code: &str, dep: &str) -> bool {
    let ident = dep.replace('-', "_");
    code.contains(&format!("{ident}::"))
        || code.contains(&format!("use {ident}"))
        || code.contains(&format!("extern crate {ident}"))
        || code.contains(&format!("::{ident}::"))
}

#[test]
fn test_every_shear_exemption_names_a_dependency_the_code_reaches() {
    let manifest = std::fs::read_to_string(crate_root().join("Cargo.toml")).expect("Cargo.toml");
    let exempted = exempted_dependencies(&manifest);

    // Premise: the parse must find the list, or the assertion below passes
    // because it examined nothing.
    assert!(
        exempted.len() > 5,
        "premise: expected the cargo-shear exemption list to hold several \
         names, parsed {exempted:?}"
    );

    let code = all_rust_code();
    let documented: Vec<&str> = LINKED_NOT_CALLED.iter().map(|(n, _)| *n).collect();

    let unused: Vec<&String> = exempted
        .iter()
        .filter(|d| !documented.contains(&d.as_str()))
        .filter(|d| !is_referenced(&code, d))
        .collect();

    assert!(
        unused.is_empty(),
        "these dependencies are exempted from the unused-dependency check and \
         no Rust source in the crate names them. Either the code that needed \
         them is gone — delete the dependency, as `table-ml`/`pdfium-render` \
         was — or the dependency is link-time only, in which case say \
         so in LINKED_NOT_CALLED with the reason:\n  {unused:?}"
    );
}

/// The second half: an entry in `LINKED_NOT_CALLED` for a dependency that is
/// no longer exempted (or no longer declared) describes a tree that is gone.
#[test]
fn test_the_link_time_list_still_describes_this_manifest() {
    let manifest = std::fs::read_to_string(crate_root().join("Cargo.toml")).expect("Cargo.toml");
    let exempted = exempted_dependencies(&manifest);

    let stale: Vec<&str> = LINKED_NOT_CALLED
        .iter()
        .map(|(n, _)| *n)
        .filter(|n| !exempted.iter().any(|e| e == n))
        .collect();

    assert!(
        stale.is_empty(),
        "these are documented as link-time-only exemptions but are no longer \
         on the cargo-shear exemption list — remove them so the list keeps \
         describing the manifest:\n  {stale:?}"
    );
}

/// The defect itself, as a gate: nothing may reintroduce a second PDF engine
/// as a dependency of this one.
#[test]
fn test_no_second_pdf_engine_is_a_dependency_of_this_crate() {
    let manifest = std::fs::read_to_string(crate_root().join("Cargo.toml")).expect("Cargo.toml");
    for line in manifest.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with('#') {
            continue;
        }
        assert!(
            !trimmed.starts_with("pdfium-render"),
            "pdfium belongs to the comparison panel, which runs it from outside \
             as a separate process, not to this crate's dependency graph \
            . Line: {line}"
        );
    }
}
