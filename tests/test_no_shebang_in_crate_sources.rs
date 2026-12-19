//! No file under `src/` may begin with a shebang.
//!
//! `syn` reads `#!` at the start of a file as an **inner attribute**
//! (`#![...]`) and then requires `[`. Two files under `src/bin/` opened with
//! one:
//!
//! | file | line 1 |
//! |---|---|
//! | `src/bin/analyze_pdf_features.rs` | `#!/usr/bin/env rust` |
//! | `src/bin/benchmark_all_pdfs.rs` | `#!/usr/bin/env cargo` |
//!
//! so every `syn`-based tool failed on the crate at **enumeration**, before any
//! build:
//!
//! ```text
//! $ cargo mutants --list
//! Error: failed to parse src/bin/analyze_pdf_features.rs
//!
//! Caused by:
//!     expected square brackets
//! ```
//!
//! `cargo mutants --in-diff` is a planned phase that never ran because of this,
//! and the error names a file that has nothing to do with mutation testing —
//! which is why it went unattributed. Neither shebang did anything: these are
//! `[[bin]]` targets that cargo compiles, not scripts anyone executes, and
//! `#!/usr/bin/env rust` is not a real interpreter.
//!
//! The check is on `src/` because that is what cargo compiles and what `syn`
//! tools walk. `tools/debug/` carries three more shebangs and is deliberately
//! outside the crate (see `tools/probes/README.md`), so it is not covered here.

use std::path::{Path, PathBuf};

fn rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            rs_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

#[test]
fn test_no_source_file_starts_with_a_shebang() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rs_files(&root, &mut files);
    // Premise: the walk must actually find the crate, or an empty list passes
    // this test while proving nothing.
    assert!(
        files.len() > 100,
        "premise: expected the crate's sources under {}, found {}",
        root.display(),
        files.len()
    );

    let offenders: Vec<String> = files
        .iter()
        .filter_map(|p| {
            let text = std::fs::read_to_string(p).ok()?;
            let first = text.lines().next()?;
            first.starts_with("#!").then(|| {
                format!(
                    "{}: {first}",
                    p.strip_prefix(env!("CARGO_MANIFEST_DIR"))
                        .unwrap_or(p)
                        .display()
                )
            })
        })
        .collect();

    assert!(
        offenders.is_empty(),
        "a shebang at the start of a crate source makes the whole crate \
         unparseable to `syn`, so every `syn`-based tool (cargo-mutants among \
         them) fails at enumeration before any build:\n  {}",
        offenders.join("\n  ")
    );
}
