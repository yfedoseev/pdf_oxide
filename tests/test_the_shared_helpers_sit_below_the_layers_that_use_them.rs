//! The crate's shared helpers — float comparison, medians, row-band ordering
//! of boxes, the script-size constants — live in a module of their own below
//! every layer that uses them, not inside `lib.rs`, and they name no run of
//! text and no pipeline stage. The row snapping that does work on runs lives
//! with the pipeline that calls it.
//!
//! `lib.rs` held some four thousand lines of these, the run-level ones calling
//! up into the converters (`has_horizontal_gap`) and down into layout's text
//! runs, so the crate root sat in the middle of a cycle.

#[path = "common/use_paths.rs"]
mod use_paths;

use std::path::Path;
use use_paths::{rust_files, uses_of};

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|_| panic!("{} is missing", path.display()))
}

#[test]
fn test_lib_rs_holds_no_shared_helper_module() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let lib = read(&root.join("lib.rs"));
    assert!(!lib.contains("pub(crate) mod utils {"), "lib.rs still holds the helpers inline");
}

/// Every layer above the foundation and the crate's error type.
const ABOVE: &[&str] = &[
    "crate::extractors",
    "crate::structure",
    "crate::pipeline",
    "crate::document",
    "crate::layout",
    "crate::writer",
    "crate::converters",
    "crate::fonts",
    "crate::elements",
    "crate::text",
    "crate::utils",
    "crate::api",
    "crate::rendering",
    "crate::editor",
    "crate::ocr",
    "crate::model",
];

#[test]
fn test_the_shared_helpers_name_no_run_of_text_and_no_pipeline() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let files = rust_files(&root.join("foundation"));
    assert!(files.len() >= 3, "the foundation layer is missing its files");
    let mut found = uses_of(&root, &files, ABOVE);
    for file in &files {
        for (n, line) in read(file).lines().enumerate() {
            let code = line.trim_start();
            if !code.starts_with("//") && code.contains("TextSpan") {
                found.push(format!("{}:{}: {code}", file.display(), n + 1));
            }
        }
    }
    assert!(found.is_empty(), "the helpers reach up:\n{}", found.join("\n"));
}

/// The crate's error type is below every layer too: each layer returns it, so
/// a payload type it names must not live in one of them.
#[test]
fn test_the_error_type_names_no_layer_that_returns_it() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let found = uses_of(&root, &[root.join("error.rs")], ABOVE);
    assert!(found.is_empty(), "the error type reaches up:\n{}", found.join("\n"));
}

/// The OCR-unavailable reason keeps its public paths.
#[test]
fn test_the_ocr_unavailable_reason_keeps_its_paths() {
    let a = pdf_oxide::extractors::OcrUnavailableReason::DylibMissing;
    let b: pdf_oxide::extractors::status::OcrUnavailableReason = a.clone();
    assert_eq!(b.kind_str(), "dylib_missing");
}
