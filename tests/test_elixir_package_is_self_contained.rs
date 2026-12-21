//! The published Elixir package carries the header it `#include`s.
//!
//! An external reporter followed the documented installation steps and got:
//!
//! ```text
//! c_src/pdf_oxide_nif.c:11:10: fatal error: 'pdf_oxide_c/pdf_oxide.h' file not found
//! ```
//!
//! `elixir/mix.exs`'s `files:` list is what Hex publishes, and every path in it
//! is relative to `elixir/`. `include/pdf_oxide_c/pdf_oxide.h` is neither in the
//! list nor reachable from it, and the Makefile resolved the header through
//! `PDF_OXIDE_INCLUDE_DIR ?= ../include` — a path that exists in this
//! repository and in nothing Hex ships. So the package was not self-contained,
//! and nothing said so.
//!
//! ## Why it shipped
//!
//! Every `elixir-*` job in `.github/workflows/bindings.yml` sets
//! `PDF_OXIDE_INCLUDE_DIR: ${{ github.workspace }}/include` at the job
//! `env:` level, and `release.yml`'s `publish-elixir` sets the same two
//! variables so `mix hex.publish` can compile *during packaging*. Every path
//! that ever compiled this NIF compiled it from the monorepo, where
//! `../include` resolves. The published artifact was never the thing under
//! test.
//!
//! ## What this file asserts, and what it does not
//!
//! These are assertions about the **file set**: the header travels with the
//! package, it is byte-identical to the canonical one, the Makefile resolves it
//! from inside the package, and no published path escapes the package root.
//! They hold on any machine.
//!
//! The end-to-end proof — `mix hex.build`, extract outside the repository, then
//! compile with the monorepo variables unset — needs `mix`, `erl` and a C
//! compiler, so it lives in `bindings.yml` as `elixir-package-compiles-standalone`. It
//! is **not** silently skipped here: this file does not attempt it at all, and
//! says so. (a test that passes because its fixture is absent is worse
//! than no test.)
//!
//! Measured before and after, by hand, on the real artifact: the pre-fix
//! package reproduces the reporter's error verbatim, and the post-fix package
//! compiles and links `priv/pdf_oxide_nif.so`.
//!
//! ## The native library is a separate question, deliberately left separate
//!
//! `libpdf_oxide` is a per-platform binary and is not in the package either —
//! it cannot be, and a Hex source package is the wrong carrier for it. That
//! half is fixed as the Dart binding fixes it: stated in the README before the
//! install step, and enforced by a `check-native-lib` target that stops with an
//! actionable message instead of a linker error. It is deliberately not a
//! downloader; `php/scripts/download-native-lib.php` is the only one in the
//! tree and an earlier report proposes one shared release-asset mechanism, so a third
//! implementation here would be the thing that issue is about.

use std::path::{Path, PathBuf};

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read(rel: &str) -> String {
    let path = repo().join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

/// The `files:` list from `elixir/mix.exs`, i.e. exactly what Hex publishes.
///
/// Parses the `~w(...)` sigil rather than a hand-maintained copy of the list,
/// so adding a path to `mix.exs` is what makes these assertions notice it.
fn published_paths(mix_exs: &str) -> Vec<String> {
    // Hex's default file set omits c_src/ and the Makefile, so dropping this
    // list republishes an earlier report in a different shape.
    let start = mix_exs
        .find("files: ~w(")
        .expect("elixir/mix.exs no longer declares `files: ~w(...)`");
    let rest = &mix_exs[start + "files: ~w(".len()..];
    let end = rest
        .find(')')
        .expect("unterminated `files: ~w(` sigil in elixir/mix.exs");
    rest[..end].split_whitespace().map(str::to_string).collect()
}

/// Every file the package ships, with directories in `files:` expanded.
fn published_files(mix_exs: &str) -> Vec<PathBuf> {
    let root = repo().join("elixir");
    let mut out = vec![];
    for entry in published_paths(mix_exs) {
        let path = root.join(&entry);
        if path.is_dir() {
            let mut stack = vec![path];
            while let Some(dir) = stack.pop() {
                for child in std::fs::read_dir(&dir).expect("readable directory") {
                    let child = child.expect("readable entry").path();
                    if child.is_dir() {
                        stack.push(child);
                    } else {
                        out.push(child);
                    }
                }
            }
        } else if path.is_file() {
            out.push(path);
        }
    }
    out
}

/// The `?=` default of a variable in `elixir/Makefile`.
fn makefile_default(makefile: &str, var: &str) -> String {
    makefile
        .lines()
        .find_map(|line| {
            let line = line.trim();
            line.strip_prefix(var)?
                .trim_start()
                .strip_prefix("?=")
                .map(|v| v.trim().to_string())
        })
        .unwrap_or_else(|| panic!("elixir/Makefile declares no `{var} ?=` default"))
}

/// The parsers see what is there and not what is not.
///
/// Without this, every assertion below could pass because a parser silently
/// returned nothing.
#[test]
fn test_the_parsers_read_a_planted_manifest() {
    let planted = r#"
      package: [
        files: ~w(lib c_src Makefile mix.exs)
      ]
    "#;
    assert_eq!(published_paths(planted), vec!["lib", "c_src", "Makefile", "mix.exs"],);
    assert_eq!(
        makefile_default("PDF_OXIDE_INCLUDE_DIR ?= c_src\nOTHER := x\n", "PDF_OXIDE_INCLUDE_DIR"),
        "c_src",
    );
}

#[test]
fn test_the_nif_includes_the_header_this_file_is_about() {
    // Everything below is about `pdf_oxide_c/pdf_oxide.h`. If the NIF stopped
    // including it, those assertions would be true of a file nobody needs.
    let nif = read("elixir/c_src/pdf_oxide_nif.c");
    assert!(
        nif.contains("#include <pdf_oxide_c/pdf_oxide.h>"),
        "elixir/c_src/pdf_oxide_nif.c no longer includes <pdf_oxide_c/pdf_oxide.h>"
    );
}

#[test]
fn test_the_published_file_set_contains_the_header() {
    let mix_exs = read("elixir/mix.exs");
    let shipped = published_files(&mix_exs);
    let header = repo().join("elixir/c_src/pdf_oxide_c/pdf_oxide.h");
    assert!(
        shipped.contains(&header),
        "the Hex package does not ship pdf_oxide_c/pdf_oxide.h, so `mix compile` \
         fails on a consumer's machine at c_src/pdf_oxide_nif.c:11. \
         Published files: {:?}",
        shipped
            .iter()
            .map(|p| p.strip_prefix(repo()).unwrap_or(p).display().to_string())
            .collect::<Vec<_>>()
    );
}

#[test]
fn test_no_published_path_escapes_the_package_root() {
    // The general form of the defect: `files:` is resolved relative to
    // `elixir/`, so a `..` entry is published as nothing at all.
    let mix_exs = read("elixir/mix.exs");
    for entry in published_paths(&mix_exs) {
        assert!(
            !Path::new(&entry)
                .components()
                .any(|c| c.as_os_str() == ".."),
            "elixir/mix.exs publishes `{entry}`, which is outside the package \
             root; Hex resolves `files:` relative to elixir/ and such an entry \
             ships nothing"
        );
    }
}

#[test]
fn test_the_makefile_resolves_the_header_from_inside_the_package() {
    let makefile = read("elixir/Makefile");
    let include_dir = makefile_default(&makefile, "PDF_OXIDE_INCLUDE_DIR");
    assert!(
        !Path::new(&include_dir)
            .components()
            .any(|c| c.as_os_str() == ".."),
        "elixir/Makefile defaults PDF_OXIDE_INCLUDE_DIR to `{include_dir}`, which \
         points outside the published package — that is exactly the path that \
         failed for the reporter"
    );
    let header = repo()
        .join("elixir")
        .join(&include_dir)
        .join("pdf_oxide_c/pdf_oxide.h");
    assert!(
        header.is_file(),
        "PDF_OXIDE_INCLUDE_DIR defaults to `{include_dir}`, but {} does not exist",
        header.display()
    );
}

#[test]
fn test_the_vendored_header_matches_the_canonical_one() {
    // A vendored copy is a copy, and copies drift — which is what an earlier report and
    // Are about elsewhere in this tree. Nothing regenerates this one, so
    // this assertion is what keeps it current.
    let canonical = read("include/pdf_oxide_c/pdf_oxide.h");
    let vendored = read("elixir/c_src/pdf_oxide_c/pdf_oxide.h");
    assert_eq!(
        canonical, vendored,
        "elixir/c_src/pdf_oxide_c/pdf_oxide.h has drifted from \
         include/pdf_oxide_c/pdf_oxide.h. The Elixir NIF compiles against the \
         vendored copy, so a stale copy means the binding is built against an \
         older C ABI than the library it links. Re-copy it: \
         cp include/pdf_oxide_c/pdf_oxide.h elixir/c_src/pdf_oxide_c/pdf_oxide.h"
    );
}

#[test]
fn test_a_missing_native_library_stops_the_build_with_an_explanation() {
    // The header half of an earlier report is fixed in the package; the library half cannot
    // be, so it must fail legibly. The behaviour is exercised in
    // bindings.yml's `elixir-package-compiles-standalone`; this pins the wiring, which
    // is the part a refactor drops.
    let makefile = read("elixir/Makefile");
    assert!(
        makefile.contains("all: check-native-lib $(NIF)"),
        "elixir/Makefile's `all` target no longer depends on check-native-lib, \
         so a missing libpdf_oxide is reported as a raw linker error"
    );
    for expected in [
        "PDF_OXIDE_LIB_DIR",
        "https://github.com/yfedoseev/pdf_oxide/releases",
        "cargo build --release",
    ] {
        assert!(
            makefile.contains(expected),
            "the check-native-lib message must name `{expected}`; a message that \
             does not say how to fix the problem is a linker error with more \
             words"
        );
    }
}

#[test]
fn test_the_readme_states_the_prerequisite_before_the_install_step() {
    // CONTRIBUTING §7: the reporter followed the documentation and it did not
    // work. Ordering is the whole point — a prerequisite documented after the
    // step it precedes is not documented.
    let readme = read("elixir/README.md");
    let prereq = readme
        .find("### Native library prerequisite")
        .expect("elixir/README.md no longer documents the native library prerequisite");
    let build_and_test = readme
        .find("## Build & test")
        .expect("elixir/README.md has no `## Build & test` section");
    assert!(
        prereq < build_and_test,
        "the native library prerequisite must come before the monorepo build \
         instructions, which are not the path a Hex consumer takes"
    );
    assert!(
        readme.contains("PDF_OXIDE_LIB_DIR"),
        "elixir/README.md must name PDF_OXIDE_LIB_DIR, the variable the build \
         stops on"
    );
}
