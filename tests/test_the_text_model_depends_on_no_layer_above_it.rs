//! The text model — a run of text, a glyph, their styling, the marked-content
//! scope a run belongs to, the artifact kind, how a code was mapped to Unicode
//! — and the document metadata the reader and the writer share depend on no
//! layer that reads or lays out a page.
//!
//! These types are what every layer passes around: the content stream
//! interpreter produces them, the layout and structure code reads them, the
//! converters and the writer consume them. Defined in `layout`, which imported
//! its own consumers' types to build them (the artifact kind from the text
//! extractor, the marked-content scope from the structure tree), they tied
//! every layer to every other in a cycle.
//!
//! The scans read every crate path a file names (`use` trees expanded,
//! `super::` resolved, inline paths included, test modules left out).

#[path = "common/use_paths.rs"]
mod use_paths;

use std::path::{Path, PathBuf};
use use_paths::{paths_in_text, rust_files, uses_of};

/// The layers the text model sits under.
const ABOVE: &[&str] = &[
    "crate::extractors",
    "crate::structure",
    "crate::pipeline",
    "crate::document",
    "crate::writer",
    "crate::converters",
    "crate::layout",
    "crate::fonts",
    "crate::elements",
    "crate::text",
    "crate::utils",
    "crate::api",
    "crate::rendering",
    "crate::editor",
];

/// What the text model may take from `crate::text`: the Unicode direction
/// classes a run's right-to-left test reads, and nothing else.
const ALLOWED: &[&str] = &["crate::text::bidi"];

fn src() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

fn module(path: &str) -> Vec<String> {
    path.split("::").map(String::from).collect()
}

#[test]
fn test_the_text_model_depends_on_no_layer_above_it() {
    let src = src();
    let model = rust_files(&src.join("model"));
    assert!(!model.is_empty(), "there is no text model module (src/model)");
    let found: Vec<String> = uses_of(&src, &model, ABOVE)
        .into_iter()
        .filter(|hit| {
            let path = hit.rsplit(": ").next().unwrap_or("");
            !ALLOWED
                .iter()
                .any(|a| path == *a || path.starts_with(&format!("{a}::")))
        })
        .collect();
    assert!(found.is_empty(), "the text model reaches up:\n{}", found.join("\n"));
}

#[test]
fn test_the_layout_types_take_the_text_model_from_below() {
    let src = src();
    let files = vec![
        src.join("layout").join("text_block.rs"),
        src.join("layout").join("compact_spans.rs"),
    ];
    let found = uses_of(&src, &files, &["crate::extractors", "crate::structure"]);
    assert!(
        found.is_empty(),
        "the layout types reach the reading layers:\n{}",
        found.join("\n")
    );
}

/// The write side takes the document's metadata types (page labels, XMP)
/// from the model too, not from the code that reads them out of a file; the
/// content elements take nothing from the extractors.
#[test]
fn test_the_write_side_takes_its_types_from_the_model() {
    let src = src();
    let writer = rust_files(&src.join("writer"));
    let mut found =
        uses_of(&src, &writer, &["crate::extractors::page_labels", "crate::extractors::xmp"]);
    found.extend(uses_of(&src, &rust_files(&src.join("elements")), &["crate::extractors"]));
    assert!(found.is_empty(), "the write side reaches the readers:\n{}", found.join("\n"));
}

/// The scan sees every way a file can name a path, so a layer cannot come
/// back through a form it misses.
#[test]
fn test_the_scan_reads_every_form_of_a_path() {
    let at = module("crate::writer::page_labels");
    let names = |code: &str| paths_in_text(code, &at);
    // A grouped import, with a path of several segments inside it.
    assert!(names("use crate::{extractors::xmp::X, geometry::Rect};")
        .contains(&"crate::extractors::xmp::X".to_string()));
    // A nested group, the layer after it.
    assert!(names("use crate::{geometry::{Point, Rect}, extractors::Y};")
        .contains(&"crate::extractors::Y".to_string()));
    // A relative path.
    assert!(names("use super::super::extractors::Z;").contains(&"crate::extractors::Z".to_string()));
    // Code after a test module in the middle of the file.
    let after = names("fn f() {}\n#[cfg(test)]\nmod tests {\n    use crate::extractors::T;\n}\nuse crate::extractors::After;\n");
    assert_eq!(after, vec!["crate::extractors::After".to_string()]);
    // An inline path in code, past a quote character.
    assert!(names("let q = '\"'; let w = crate::extractors::warnings::push(1);")
        .contains(&"crate::extractors::warnings::push".to_string()));
    // Comments and strings name nothing.
    assert!(names("// use crate::extractors::A;\n/* crate::extractors::B */ let s = \"crate::extractors::C\"; let r = r#\"crate::extractors::D\"#;").is_empty());
}
