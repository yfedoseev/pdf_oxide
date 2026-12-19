//! `docs/spec-deviations.md` names only files and tests that exist.
//!
//! The document lists where the library knowingly departs from ISO 32000-1,
//! each entry pointing at the code and the tests that pin the behaviour. A
//! renamed test or a moved file would leave it pointing at nothing, silently;
//! this keeps it honest.

use std::path::Path;

fn doc() -> String {
    std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/spec-deviations.md"))
        .expect("docs/spec-deviations.md")
}

/// Every backticked token of the document.
fn quoted(doc: &str) -> Vec<String> {
    doc.split('`')
        .skip(1)
        .step_by(2)
        .map(str::to_string)
        .collect()
}

#[test]
fn test_every_file_the_deviations_document_names_exists() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let files: Vec<String> = quoted(&doc())
        .into_iter()
        .filter(|t| {
            (t.starts_with("src/") || t.starts_with("tests/") || t.starts_with("docs/"))
                && !t.contains(' ')
        })
        .collect();
    assert!(!files.is_empty());
    for f in files {
        assert!(
            root.join(&f).exists(),
            "docs/spec-deviations.md names `{f}`, which does not exist"
        );
    }
}

#[test]
fn test_every_test_the_deviations_document_names_exists() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let names: Vec<String> = quoted(&doc())
        .into_iter()
        .filter(|t| t.starts_with("test_") && !t.ends_with(".rs"))
        .collect();
    assert!(!names.is_empty());
    let mut sources = String::new();
    for dir in ["tests", "src"] {
        let mut stack = vec![root.join(dir)];
        while let Some(d) = stack.pop() {
            for entry in std::fs::read_dir(&d).into_iter().flatten().flatten() {
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|e| e == "rs") {
                    sources.push_str(&std::fs::read_to_string(&p).unwrap_or_default());
                }
            }
        }
    }
    for n in names {
        assert!(
            sources.contains(&format!("fn {n}(")),
            "docs/spec-deviations.md names `{n}`, no such test"
        );
    }
}
