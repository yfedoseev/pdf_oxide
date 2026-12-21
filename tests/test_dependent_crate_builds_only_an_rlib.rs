//! A cargo dependent must not be made to build the FFI artifacts.
//!
//! `[lib] crate-type` used to read `["cdylib", "rlib", "staticlib"]`, and cargo
//! builds **every** declared crate-type whenever the crate is built — including
//! as a *dependency* of a downstream Rust project. In a debug build the
//! staticlib is ~444 MB and the cdylib ~153 MB, so every cold build, CI cache
//! archive and Docker layer of a downstream project carried roughly 600 MB of
//! artifacts it can never use, plus the codegen and link time to produce them.
//!
//! **And there is no downstream knob.** an earlier report: *"Cargo gives dependents no way
//! to override a dependency's declared crate-types, so the manifest default
//! decides for everyone."* The reporter's workaround is a public rlib-only fork
//! branch consumed through `[patch.crates-io]`, rebased every release.
//!
//! So the manifest declares `["rlib"]` — the only type a cargo dependent can
//! use — and the binding pipelines that need the FFI artifacts ask for them per
//! invocation with `cargo rustc --crate-type cdylib --crate-type staticlib`,
//! stable since Rust 1.64. That flag overrides the declaration for one build,
//! which is exactly the knob a dependent does not have and a pipeline does.
//!
//! **Why a test rather than a comment.** The manifest line is one word away
//! from undoing this, the damage lands on downstream projects rather than on
//! this repository's own builds, and nothing in this crate's CI would notice —
//! its own artifacts would simply be built twice over. The pairing below is the
//! part that has to hold together: if the declaration is narrowed, every
//! pipeline that consumes a `.so` or a `.a` must be asking for it explicitly,
//! or the release silently ships no library at all.

use std::path::{Path, PathBuf};

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// The `[lib]` section of the manifest.
fn lib_section(manifest: &str) -> String {
    let start = manifest
        .find("\n[lib]")
        .expect("the manifest has a [lib] section");
    let rest = &manifest[start + 1..];
    let end = rest[1..].find("\n[").map(|i| i + 1).unwrap_or(rest.len());
    rest[..end].to_string()
}

#[test]
fn test_manifest_declares_rlib_only() {
    let manifest = std::fs::read_to_string(repo().join("Cargo.toml")).expect("read Cargo.toml");
    let lib = lib_section(&manifest);
    let decl = lib
        .lines()
        .find(|l| l.trim_start().starts_with("crate-type"))
        .expect("[lib] declares a crate-type");

    assert!(decl.contains("rlib"), "cargo dependents need the rlib: {decl}");
    for unwanted in ["cdylib", "staticlib", "dylib"] {
        assert!(
            !decl.contains(unwanted),
            "`{unwanted}` in `[lib] crate-type` makes every cargo dependent \
             build it — roughly 600 MB of artifacts a Rust consumer cannot use, \
             with no way to opt out. The binding pipelines ask for it \
             per build with `cargo rustc --crate-type {unwanted}` instead.\n{decl}"
        );
    }
}

/// Every workflow that consumes an FFI artifact asks for one.
///
/// This is the other half of the pairing, and the half that fails loudly if the
/// declaration is narrowed without it: a pipeline still running plain
/// `cargo build --lib` would produce only an rlib and then copy a `.so` that is
/// not there.
#[test]
fn test_every_workflow_that_consumes_an_ffi_artifact_asks_for_one() {
    let dir = repo().join(".github/workflows");
    let mut checked = 0usize;
    let mut offenders = Vec::new();

    for entry in std::fs::read_dir(&dir).expect("read workflows") {
        let path = entry.expect("dir entry").path();
        if path.extension().is_none_or(|e| e != "yml") {
            continue;
        }
        let mut text = std::fs::read_to_string(&path).expect("read workflow");
        // The steps of this repository's own actions are the workflow's too.
        let own: Vec<String> = text
            .lines()
            .filter_map(|l| l.trim().strip_prefix("uses: ./.github/actions/"))
            .map(|name| format!(".github/actions/{}/action.yml", name.trim()))
            .collect();
        for action in own {
            text += &std::fs::read_to_string(repo().join(&action))
                .unwrap_or_else(|e| panic!("cannot read {action}: {e}"));
        }

        // Does this workflow use a built FFI artifact of *this* crate?
        let consumes = ["libpdf_oxide.so", "libpdf_oxide.a", "libpdf_oxide.dylib"]
            .iter()
            .any(|n| text.contains(n))
            || text.contains("pdf_oxide.dll")
            || text.contains("PDF_OXIDE_LIB_DIR");
        if !consumes {
            continue;
        }
        checked += 1;

        // Then it must build with an explicit `--crate-type`, because the
        // manifest no longer supplies one.
        if !text.contains("--crate-type") {
            offenders.push(
                path.file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("?")
                    .to_string(),
            );
        }
    }

    assert!(
        checked > 0,
        "no workflow appears to consume an FFI artifact — if the bindings moved \
         elsewhere, this test needs re-pointing rather than deleting"
    );
    assert!(
        offenders.is_empty(),
        "these workflows use a built FFI artifact but never pass \
         `--crate-type`, so with `[lib] crate-type = [\"rlib\"]` the file they \
         copy will not exist: {offenders:?}"
    );
}

/// maturin is the one FFI consumer that is not a workflow step passing
/// `--crate-type`: it reads the manifest itself. With `["rlib"]` declared and
/// no bindings named, it inferred `bin` bindings and built a wheel of the
/// crate's nine `src/bin` executables (509 MB) with no `pdf_oxide.pdf_oxide`
/// extension in it, so `import pdf_oxide` failed at once. Naming the bindings
/// makes maturin add `--crate-type cdylib` to its own cargo invocation.
#[test]
fn test_pyproject_names_its_bindings_so_maturin_builds_the_cdylib() {
    let text = std::fs::read_to_string(repo().join("pyproject.toml")).expect("read pyproject");
    let section = text
        .split("[tool.maturin]")
        .nth(1)
        .expect("pyproject has a [tool.maturin] table")
        .split("\n[")
        .next()
        .unwrap_or("");
    let names_pyo3 = section
        .lines()
        .map(str::trim)
        .filter(|l| !l.starts_with('#'))
        .any(|l| l.starts_with("bindings") && l.contains("\"pyo3\""));
    assert!(
        names_pyo3,
        "[tool.maturin] must declare `bindings = \"pyo3\"`: with `[lib] crate-type = \
         [\"rlib\"]` maturin otherwise infers bin bindings and ships a wheel with no \
         extension module"
    );
}

/// A compile-only job may keep plain `cargo build --lib` — it wants the rlib
/// and nothing else, and making it link two more artifacts would be the very
/// waste an earlier report is about.
///
/// Asserted so the sweep above is not read as "every build site must change".
#[test]
fn test_compile_only_job_does_not_ask_for_the_ffi_artifacts() {
    let msrv =
        std::fs::read_to_string(repo().join(".github/workflows/ci.yml")).expect("read ci.yml");
    assert!(
        msrv.contains("run: cargo build --lib\n"),
        "the MSRV compile check should still be a plain lib build; if it was \
         changed deliberately, update this test"
    );
}

/// The scratch crate the issue asks for, built in a temp dir: a dependent of
/// this crate must end up with no `.so` and no `.a` in its own target.
///
/// `#[ignore]` by default — it runs a nested cargo build, which needs the
/// network for the dependency graph and several minutes. The two manifest
/// assertions above are what run in CI; this is the end-to-end confirmation,
/// runnable with `cargo test -- --ignored a_dependent_crate`.
#[test]
#[ignore = "nested cargo build; run explicitly"]
fn test_dependent_crate_builds_no_ffi_artifacts() {
    let tmp = tempfile::tempdir().expect("temp dir");
    let root = tmp.path();
    std::fs::create_dir_all(root.join("src")).expect("src");
    std::fs::write(
        root.join("Cargo.toml"),
        format!(
            "[package]\nname = \"dependent_probe\"\nversion = \"0.0.0\"\nedition = \"2021\"\n\
             [dependencies]\npdf_oxide = {{ path = {:?} }}\n",
            repo()
        ),
    )
    .expect("manifest");
    std::fs::write(
        root.join("src/lib.rs"),
        "pub fn probe() -> bool { let _ = pdf_oxide::PdfDocument::from_bytes(Vec::new()); true }\n",
    )
    .expect("lib.rs");

    let out = std::process::Command::new(env!("CARGO"))
        .arg("build")
        .current_dir(root)
        .output()
        .expect("run cargo");
    assert!(
        out.status.success(),
        "the dependent must build:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );

    let mut found = Vec::new();
    fn walk(d: &Path, found: &mut Vec<String>) {
        if let Ok(rd) = std::fs::read_dir(d) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk(&p, found);
                } else if p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("libpdf_oxide.") && !n.ends_with(".rlib"))
                {
                    found.push(p.display().to_string());
                }
            }
        }
    }
    walk(&root.join("target"), &mut found);
    assert!(
        found.is_empty(),
        "a cargo dependent built FFI artifacts it cannot use: {found:?}"
    );
}
