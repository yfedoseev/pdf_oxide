//! The five extraction surfaces name the artifact switch in their own docs.
//!
//! **an earlier report is invalid as a bug report and live as a documentation defect, and
//! the two halves must not be confused.**
//!
//! The report says `ConversionOptions::include_artifacts` defaulting to `true`
//! "changes behavior of `to_markdown` / `extract_text`". It does, and
//! deliberately: v0.3.77's entry (`CHANGELOG.md`) records that these methods
//! previously *"unconditionally dropped content tagged `/Artifact` … with no
//! override"*, and that all five now default to including it with
//! `include_artifacts = false` available for the spec-correct exclusion.
//! The commit the reporter blames is the v0.3.77 release squash that folded
//! In.
//!
//! The default is `true` for backward compatibility, not because including
//! artifacts is spec-correct. §14.8.2.2.1 makes running heads and feet, page
//! numbers and watermarks artifacts, and a structure consumer should exclude
//! them — which `include_artifacts = false` still does. Flipping the default
//! would surface as content loss on PDFs whose running-artifact heuristic
//! over-triggers on real content: a repeated footer carrying a section
//! identifier is not decoration.
//!
//! ## What was actually wrong
//!
//! The switch was announced in the changelog and documented on
//! `ConversionOptions::include_artifacts` itself — and named in **none** of the
//! five method docstrings a caller actually reads. The reporter read the
//! release, went looking for the override, and did not find it. That is a real
//! defect with a real cost, and it is the part this fixes.
//!
//! A changelog entry is read once, by whoever is upgrading. A method's
//! docstring is read by everyone who calls it, which is why the entry existing
//! did not help.

use std::path::Path;

const DOCUMENT: &str = include_str!("../src/document.rs");

/// The five surfaces v0.3.77's entry names, with the signature that anchors
/// each one in `src/document.rs`.
const SURFACES: &[(&str, &str)] = &[
    (
        "extract_text",
        "pub fn extract_text(&self, page_index: usize) -> Result<String> {",
    ),
    ("to_markdown", "pub fn to_markdown(\n"),
    ("to_html", "pub fn to_html(\n"),
    ("extract_words", "pub fn extract_words(&self, page_index: usize)"),
    ("extract_text_lines", "pub fn extract_text_lines(&self, page_index: usize)"),
];

/// The doc comment attached to `signature`, i.e. the run of `///` lines
/// immediately above it, skipping any attributes.
fn doc_comment_above(signature: &str) -> String {
    let idx = DOCUMENT
        .find(signature)
        .unwrap_or_else(|| panic!("{signature} is no longer in src/document.rs"));
    // `DOCUMENT[..idx]` ends mid-line — `idx` points at `pub`, not at the
    // start of its line — so splitting it directly yields the signature's own
    // indentation as a final element, which is neither `///` nor `#[` and ends
    // the walk before it starts. Cut at the line boundary instead.
    let line_start = DOCUMENT[..idx].rfind('\n').map_or(0, |p| p + 1);
    let mut lines: Vec<&str> = DOCUMENT[..line_start].lines().collect();
    let mut doc: Vec<&str> = Vec::new();
    while let Some(line) = lines.pop() {
        let t = line.trim_start();
        if t.starts_with("#[") {
            continue;
        }
        if t.starts_with("///") {
            doc.push(line);
            continue;
        }
        break;
    }
    doc.reverse();
    doc.join("\n")
}

/// The reader sees a doc comment when there is one, and stops at the item
/// above.
///
/// Without this, every assertion below could pass on an empty string — which is
/// what a renamed method or a moved attribute would produce.
#[test]
fn test_the_doc_reader_finds_a_real_comment() {
    for (name, signature) in SURFACES {
        let doc = doc_comment_above(signature);
        assert!(
            doc.lines().count() >= 3,
            "{name}: expected a doc comment above `{signature}`, found \
             {} line(s). A reader that finds nothing passes every assertion \
             below",
            doc.lines().count()
        );
    }
    // And it must not run away into the previous item.
    let doc = doc_comment_above(SURFACES[0].1);
    assert!(
        !doc.contains("pub fn"),
        "the reader swallowed the item above; it is reading more than one \
         doc comment"
    );
}

#[test]
fn test_every_extraction_surface_names_the_artifact_switch() {
    let missing: Vec<&str> = SURFACES
        .iter()
        .filter(|(_, signature)| !doc_comment_above(signature).contains("include_artifacts"))
        .map(|(name, _)| *name)
        .collect();
    assert!(
        missing.is_empty(),
        "these surfaces include /Artifact-tagged content by default and do not \
         say so in their own docs: {missing:?}. A changelog entry is read once \
         by whoever upgrades, a docstring by everyone who calls the method."
    );
}

/// The documentation must describe the default the code actually has.
///
/// A docstring that named the switch but got its default backwards would pass
/// the assertion above and mislead exactly the reader it is there for.
#[test]
fn test_the_documented_default_matches_the_declared_one() {
    let options = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/converters/mod.rs"),
    )
    .expect("read converters/mod.rs");
    assert!(
        options.contains("pub include_artifacts: bool"),
        "ConversionOptions no longer declares `include_artifacts`; the docs \
         that name it now point at nothing"
    );
    assert!(
        options.contains("Default **`true`**"),
        "the declared default moved; every docstring that names the switch says \
         artifacts are included by default and must be corrected with it"
    );
    for (name, signature) in SURFACES {
        let doc = doc_comment_above(signature);
        assert!(
            doc.contains("included** by default") || doc.contains("**included**"),
            "{name}: the note must state that artifacts are included by \
             default, which is the fact the reporter could not find"
        );
    }
}
