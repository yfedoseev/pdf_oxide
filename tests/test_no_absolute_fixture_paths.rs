//! A test that cannot find its fixture must not report success.
//!
//! Found 41 sites across 11 files reading fixtures from absolute paths
//! outside the repository, in this shape:
//!
//! ```ignore
//! let Some(bytes) = read_pdf("/home/…/warning_01_cmap_miss.pdf") else {
//!     return;          // <- silently passes
//! };
//! ```
//!
//! On any other machine, and in CI, that is a no-op reporting green. As the
//! issue puts it: *"The failure mode is worse than a missing test. A missing
//! test is visibly absent; this one reports success, so it actively certifies
//! behaviour it never checked."*
//!
//! It is not hypothetical. An earlier report pinned a v0.3.54 behaviour that v0.3.71
//! **deliberately reversed** — the CID-as-Unicode guess was removed because it
//! emitted plausible-but-wrong characters — and nobody noticed the test had
//! gone stale, because it only ever executed on one machine. Some of the
//! `/tmp/gt_*.txt` ground-truth files it reads do not exist even there, so
//! those assertions have not run anywhere in a long time.
//!
//! **This began as a ratchet, and the ratchet has closed.** Converting 56
//! sites at once is a change nobody can review; leaving the class ungated
//! while this release adds well over a hundred tests wastes the effort, which
//! is why it was done first. So the counts below were asserted exactly —
//! a new offending file, or a higher count in an existing one, failed
//! immediately, and every conversion had to lower a number — until the list
//! reached empty. It is empty now: the last 49 sites in six files were either
//! rebuilt in code (the JBIG2 scan, the OCR temp file) or moved behind the
//! `corpus-tests` gate below (the extraction quality gates, the form
//! round-trips, the older repros, the ICC swatch). With nothing left on the
//! list, the gate is simply: no test file names an absolute fixture path.
//!
//! **The allowed pattern** for a test that genuinely needs a corpus file —
//! never a bare `else { return }`:
//!
//! ```ignore
//! #[test]
//! #[cfg_attr(not(feature = "corpus-tests"), ignore)]
//! fn ... {
//!     let root = std::env::var("PDF_OXIDE_CORPUS")
//!         .expect("PDF_OXIDE_CORPUS must be set for corpus tests");
//!     let p = std::path::Path::new(&root).join("sample.pdf");
//!     assert!(p.exists(), "corpus file missing: {}", p.display());
//! }
//! ```

use std::collections::BTreeMap;
use std::path::Path;

/// Files still reading fixtures from an absolute path, with how many such
/// literals each holds. **These numbers may only go down**, and the list is
/// now empty: a file that appears here for the first time is a new instance of
/// the defect and fails the test. Nothing may be added.
const KNOWN_ABSOLUTE_PATH_SITES: &[(&str, usize)] = &[];

fn tests_dir() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// Count `"/home/…"` and `"/tmp/…"` string literals in a source file.
///
/// Counted on string literals rather than on any occurrence, so a path named
/// in a comment — this file's own doc comment, for one — is not miscounted as
/// a site.
fn absolute_literal_count(src: &str) -> usize {
    let mut n = 0;
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            let start = i + 1;
            let mut j = start;
            while j < bytes.len() && bytes[j] != b'"' {
                if bytes[j] == b'\\' {
                    j += 1;
                }
                j += 1;
            }
            let lit = &src[start..j.min(src.len())];
            if lit.starts_with("/home/") || lit.starts_with("/tmp/") {
                n += 1;
            }
            i = j + 1;
        } else {
            i += 1;
        }
    }
    n
}

/// String literals that are absolute paths without being fixtures, each with
/// why: the file and the literal.
const NOT_FIXTURES: &[(&str, &str)] = &[
    // The path an earlier implementation wrote form data to; the test takes
    // it with a directory to prove the export no longer touches the disk.
    ("src/_tests/wasm__tests.rs", "/tmp/pdf_oxide_form_export_wasm.tmp"),
    // A hostile OCR language code, checked never to name a file, and the
    // path its doc comment shows it would have named.
    ("src/extractors/_tests/auto__tests.rs", "/tmp/evil"),
    ("src/extractors/_tests/auto__tests.rs", "/tmp/evil_dict.txt"),
];

/// Every test file and the test code of the library — a `_tests/` file whole,
/// any other `src/` file from its first `#[cfg(test)]` on — with its count of absolute literals.
/// `src/bin` is left out: a tool is given its paths.
fn scan() -> BTreeMap<String, usize> {
    let mut found = scan_dir(&tests_dir().join("tests"));
    let mut stack = vec![tests_dir().join("src")];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).expect("src/ is readable") {
            let path = entry.expect("dir entry").path();
            let rel = path
                .strip_prefix(tests_dir())
                .expect("under the crate")
                .to_string_lossy()
                .replace('\\', "/");
            if path.is_dir() {
                if rel != "src/bin" {
                    stack.push(path);
                }
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                continue;
            }
            let src = std::fs::read_to_string(&path).expect("source is readable");
            let start = if rel.contains("/_tests/") {
                0
            } else if let Some(at) = src.find("#[cfg(test)]") {
                at
            } else {
                continue;
            };
            let mut test_code = src[start..].to_string();
            for (file, literal) in NOT_FIXTURES {
                if *file == rel {
                    assert!(test_code.contains(literal), "{file} no longer names {literal}");
                    test_code = test_code.replace(&format!("\"{literal}\""), "\"\"");
                }
            }
            let n = absolute_literal_count(&test_code);
            if n > 0 {
                found.insert(rel, n);
            }
        }
    }
    found
}

fn scan_dir(dir: &Path) -> BTreeMap<String, usize> {
    let mut found = BTreeMap::new();
    for entry in std::fs::read_dir(dir).expect("tests/ is readable") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .expect("utf-8 file name")
            .to_string();
        // This file names the pattern in order to forbid it.
        if name == "test_no_absolute_fixture_paths.rs" {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("source is readable");
        let n = absolute_literal_count(&src);
        if n > 0 {
            found.insert(name, n);
        }
    }
    found
}

/// The premise: the scanner can see the thing it forbids. Without this a
/// broken reader would report an empty set and the gate would pass forever.
#[test]
fn test_scanner_detects_an_absolute_path_literal() {
    assert_eq!(absolute_literal_count(r#"let p = "/home/x/a.pdf";"#), 1);
    assert_eq!(absolute_literal_count(r#"let p = "/tmp/gt_x.txt";"#), 1);
    assert_eq!(absolute_literal_count(r#"let a = "/home/x"; let b = "/tmp/y";"#), 2);
    // A repo-relative path, and a mention in prose, are not sites.
    assert_eq!(absolute_literal_count(r#"let p = "tests/data/a.pdf";"#), 0);
    assert_eq!(absolute_literal_count("// see /home/x/a.pdf for the original"), 0);

    // And the directory walk reaches the files: a planted offender in a
    // scratch directory is found with its count. The real `tests/` holds none
    // now, so this is the only way to show an empty scan means "no sites"
    // rather than "read nothing".
    let dir = tempfile::tempdir().expect("scratch dir");
    std::fs::write(dir.path().join("planted.rs"), r#"let p = "/home/x/a.pdf";"#).unwrap();
    std::fs::write(dir.path().join("clean.rs"), r#"let p = "tests/a.pdf";"#).unwrap();
    std::fs::write(dir.path().join("notes.txt"), r#""/tmp/not-rust""#).unwrap();
    let found = scan_dir(dir.path());
    assert_eq!(found.get("planted.rs"), Some(&1), "{found:?}");
    assert_eq!(found.len(), 1, "only the planted .rs file is a site: {found:?}");
}

/// No test file may read a fixture from an absolute path outside the repo,
/// except the ones already known to — and those may not grow.
#[test]
fn test_absolute_fixture_paths_do_not_spread() {
    let found = scan();
    let known: BTreeMap<&str, usize> = KNOWN_ABSOLUTE_PATH_SITES.iter().copied().collect();

    let mut problems = Vec::new();
    for (file, count) in &found {
        match known.get(file.as_str()) {
            None => problems.push(format!(
                "{file}: {count} absolute fixture path(s) in a file that had none.\n    \
                 A test that cannot find its fixture must fail or be ignored, never \
                 return quietly — see this file's header for the allowed pattern."
            )),
            Some(&expected) if *count > expected => problems
                .push(format!("{file}: {count} absolute fixture paths, up from {expected}.")),
            _ => {},
        }
    }
    assert!(problems.is_empty(), "\n{}", problems.join("\n"));
}

/// And the known list must stay honest: a file that has been converted comes
/// off it, so the count here can only fall.
#[test]
fn test_known_list_is_not_stale() {
    let found = scan();
    let mut stale = Vec::new();
    for (file, expected) in KNOWN_ABSOLUTE_PATH_SITES {
        match found.get(*file) {
            None => stale.push(format!(
                "{file} no longer reads any absolute fixture path — remove it from \
                 KNOWN_ABSOLUTE_PATH_SITES."
            )),
            Some(&count) if count < *expected => stale.push(format!(
                "{file} is down to {count} absolute fixture paths from {expected} — \
                 lower the number in KNOWN_ABSOLUTE_PATH_SITES so the ratchet holds."
            )),
            _ => {},
        }
    }
    assert!(stale.is_empty(), "\n{}", stale.join("\n"));
}

// ---------------------------------------------------------------------------
// No reference to a private corpus folder, in any form
// ---------------------------------------------------------------------------

/// Fragments that name where the project's private corpora sit on one
/// machine — the home directory, the `projects/` tree, the corpus folder
/// names, the sub-folders of the third-party collections kept there. (A
/// public dataset's own layout, which the benchmark harness downloads, is
/// not private and is not listed.) The corpora are not distributed (CONTRIBUTING, "Prove no corpus regression"),
/// so a folder of one is nothing a reader of this repository can follow and
/// nothing the code may depend on. A gated test that needs a document finds
/// it under `PDF_OXIDE_CORPUS` by its file name (`tests/common/corpus.rs`).
///
/// Unlike the absolute-literal gate above, this one reads comments too: a
/// folder named in prose is the same information leak and the same dead
/// pointer.
const PRIVATE_FOLDER_FRAGMENTS: &[&str] = &[
    "/home/",
    "~/projects",
    "projects/",
    "pdf_oxide_corpora",
    "pdf_oxide_tests/",
    "pdf_oxide_fixes",
    "pdf_benches",
    "olmocr-bench-full",
    "A_golden",
    "pdfjs/test/pdfs",
];

/// Every line under `src/`, `tests/` and `tools/` that names a private
/// corpus folder, as `path:line: text`.
fn private_folder_references(root: &Path) -> Vec<String> {
    let mut hits = Vec::new();
    for top in ["src", "tests", "tools"] {
        walk_sources(&root.join(top), &mut |path, src| {
            if path.file_name().and_then(|n| n.to_str())
                == Some("test_no_absolute_fixture_paths.rs")
            {
                return;
            }
            for (i, line) in src.lines().enumerate() {
                if PRIVATE_FOLDER_FRAGMENTS.iter().any(|f| line.contains(f)) {
                    let rel = path.strip_prefix(root).unwrap_or(path);
                    // `/` between components on every system.
                    let rel = rel
                        .components()
                        .map(|c| c.as_os_str().to_string_lossy())
                        .collect::<Vec<_>>()
                        .join("/");
                    hits.push(format!("{}:{}: {}", rel, i + 1, line.trim()));
                }
            }
        });
    }
    hits
}

fn walk_sources(dir: &Path, visit: &mut dyn FnMut(&Path, &str)) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            walk_sources(&path, visit);
            continue;
        }
        let text_source = matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("rs" | "tsv" | "md" | "txt" | "toml" | "py" | "sh")
        );
        if !text_source {
            continue;
        }
        if let Ok(src) = std::fs::read_to_string(&path) {
            visit(&path, &src);
        }
    }
}

/// The premise for the gate below: the walk reads nested directories and
/// non-Rust sources, and the fragments catch a folder named in a comment.
#[test]
fn test_scanner_detects_a_private_folder_reference() {
    let dir = tempfile::tempdir().expect("scratch dir");
    std::fs::create_dir_all(dir.path().join("src/deep")).unwrap();
    std::fs::create_dir_all(dir.path().join("tests/fixtures")).unwrap();
    std::fs::write(
        dir.path().join("src/deep/a.rs"),
        "// measured on pdf_benches/x/y.pdf\nfn f() {}\n",
    )
    .unwrap();
    std::fs::write(dir.path().join("tests/fixtures/g.tsv"), "# from ~/projects/corpus\n1\t2\n")
        .unwrap();
    std::fs::write(dir.path().join("tests/clean.rs"), "// a test suite's `sample.pdf`\n").unwrap();
    let hits = private_folder_references(dir.path());
    assert_eq!(hits.len(), 2, "{hits:?}");
    assert!(hits.iter().any(|h| h.starts_with("src/deep/a.rs:1:")), "{hits:?}");
    assert!(
        hits.iter()
            .any(|h| h.starts_with("tests/fixtures/g.tsv:1:")),
        "{hits:?}"
    );
}

/// Nothing under `src/`, `tests/` or `tools/` names a private corpus folder.
#[test]
fn test_no_source_names_a_private_corpus_folder() {
    let hits = private_folder_references(tests_dir());
    assert!(
        hits.is_empty(),
        "{} reference(s) to a private corpus folder. Describe the document instead \
         and, in a gated test, find it under PDF_OXIDE_CORPUS by file name with \
         tests/common/corpus.rs:\n{}",
        hits.len(),
        hits.join("\n")
    );
}
