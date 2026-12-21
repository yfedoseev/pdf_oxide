//! Every declared diagnostic is either raised by some code path, or listed here
//! as knowingly unimplemented.
//!
//! `UaErrorCode::FontNotEmbedded` was declared, mapped to `UA-TEXT-001`, and
//! constructed nowhere — so a file with unembedded fonts validated as
//! PDF/UA-conforming while the *same file* correctly failed PDF/A-2b for that
//! exact reason. It is now raised.
//!
//! It was not alone: **36 of the 40 declared variants were never constructed.**
//! (The report says 34. The extra two are `FigureMissingAlt` and
//! `TableMissingHeaders`, which *look* raised because the enum's own unit tests
//! construct them — a grep that does not exclude `#[cfg(test)]` counts those.
//! `validate_figures` and `validate_tables` add a `PartialCheck` warning and
//! return without traversing anything.)
//! A conformance validator that reports success without checking is worse than
//! no validator — it converts an open question into a false assurance, and the
//! caller cannot tell the difference.
//!
//! The issue asks for "a meta-test asserting that every declared `UaErrorCode`
//! variant is constructed by at least one code path". Asserting that outright
//! would fail today for the 33 rules still unwritten, so this test asserts
//! something landable and strictly stronger than nothing:
//!
//! * a variant that is neither raised nor listed below fails the test — so a
//!   **new** unraised rule cannot be added silently;
//! * a variant that is listed below but *is* raised also fails — so the list
//!   must shrink as rules are implemented, and cannot rot.
//!
//! The lists are the debt, written down and enforced. They live in the
//! library (`PDFA_UNCHECKED_RULES`, `PDFX_UNCHECKED_RULES`,
//! `PDFUA_UNCHECKED_RULES`), where each validator reports them as the rules it
//! did not check, so a document is `Incomplete` rather than `Compliant` while
//! any remain. It is expected to reach
//! empty, at which point this becomes exactly the test the issue asked for.
//!
//! Generalises an earlier report: *"It is not one rule — it is a pattern."* It is, and
//! it spans three enums, so the same rule is applied to all of them:
//!
//! | enum | declared | never raised |
//! |---|---:|---:|
//! | `UaErrorCode` | 40 | 35 |
//!
//! `WarningCategory` reached zero during this milestone, which is the shape the
//! other three are aiming at: the list shrinks, and the test fails if it does
//! not.
//! | `XErrorCode` (PDF/X) | 43 | **18** |
//! | `WarningCategory` | 13 | **0** |
//! | `ErrorCode` (PDF/A) | 32 | **1** |
//!
//! PDF/A is the near-control: one unraised rule out of 32, against PDF/X's 18
//! of 43. That contrast is what makes the others a deficit rather than a house
//! style — and the one PDF/A miss was found by this test, not by an earlier report, which
//! reports PDF/A as clean.
//!
//! Counting this correctly is fiddly, and it is where an earlier report's own warning
//! figures go wrong: a variant's mapping arm may be written `Self::X` or
//! `EnumName::X` depending on the file, so a grep for `EnumName::X` matches no
//! arms in one enum and one arm per variant in another. `raised_variants_of`
//! subtracts match arms explicitly instead of assuming a fixed offset.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Warning categories declared but not yet raised. **Empty.**
///
/// Lists five: `NoTextLayer`, `XrefRecovery`, `Layout`, `ImageSuppressed`
/// and `Font`. All five are now raised — the first three by fixes in this
/// milestone, `ImageSuppressed` already, and `Font` by an earlier report's substitution
/// warning. This list emptying is what the other three are aiming at.
///
/// One qualification on `Font`: it is raised from the text rasteriser, which
/// lives behind the `rendering` feature. This test scans source text, so it
/// counts the raise either way — but in a text-only build that warning cannot
/// fire, because the code that would fire it is not compiled.
const WARNING_NOT_YET_IMPLEMENTED: &[&str] = &[];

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

/// The declared variants, read from the enum itself so the test cannot drift
/// from the source.
fn declared_variants_of(source: &str, enum_name: &str) -> Vec<String> {
    let start = source
        .find(&format!("pub enum {enum_name} {{"))
        .unwrap_or_else(|| panic!("enum {enum_name} must exist"));
    let body = &source[start..];
    let end = body.find("\n}").expect("the enum must close");
    body[..end]
        .lines()
        .filter_map(|l| {
            let t = l.trim();
            let name = t.strip_suffix(',')?;
            (!name.is_empty()
                && name.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                && name.chars().all(|c| c.is_ascii_alphanumeric()))
            .then(|| name.to_string())
        })
        .collect()
}

/// A source file without its unit-test modules: each `#[cfg(test)] mod`
/// block, to its closing brace. Other test-only items (a counter a test
/// reads) are left, and the code after them is still scanned.
fn without_test_modules(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(at) = rest.find("#[cfg(test)]") {
        let after = &rest[at + "#[cfg(test)]".len()..];
        let item = after.trim_start();
        let is_mod = item.starts_with("mod ") || item.starts_with("pub mod ");
        let open = item.find('{');
        match (is_mod, open) {
            (true, Some(open)) if !item[..open].contains(';') => {
                out.push_str(&rest[..at]);
                let body = &item[open..];
                let mut depth = 0usize;
                let mut end = body.len();
                for (i, c) in body.char_indices() {
                    match c {
                        '{' => depth += 1,
                        '}' => {
                            depth -= 1;
                            if depth == 0 {
                                end = i + 1;
                                break;
                            }
                        },
                        _ => {},
                    }
                }
                rest = &body[end..];
            },
            _ => {
                out.push_str(&rest[..at + "#[cfg(test)]".len()]);
                rest = after;
            },
        }
    }
    out.push_str(rest);
    out
}

/// Variants that some non-test code path actually constructs.
fn raised_variants_of(variants: &[String], enum_name: &str) -> BTreeSet<String> {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rs_files(&src, &mut files);
    // The unit tests' own files hold no production code.
    files.retain(|f| !f.components().any(|c| c.as_os_str() == "_tests"));
    let mut all = String::new();
    for f in &files {
        if let Ok(t) = std::fs::read_to_string(f) {
            // Drop unit-test modules: a variant constructed only by a test of
            // the enum itself is not a rule anyone evaluates.
            all.push_str(&without_test_modules(&t));
        }
    }
    variants
        .iter()
        .filter(|v| {
            // A pattern is not a construction. An occurrence followed by `=>`
            // ends a match arm, and one followed by `|` is part of an
            // or-pattern — counting the latter as raised made a variant's
            // status depend on where in `A | B | C =>` it happened to sit.
            let needle = format!("{enum_name}::{v}");
            all.match_indices(&needle).any(|(at, _)| {
                let rest = &all[at + needle.len()..];
                let next = rest.trim_start();
                // `ErrorCode::Font` must not match inside `ErrorCode::FontX`.
                let whole = !rest.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_');
                whole && !next.starts_with("=>") && !next.starts_with('|')
            })
        })
        .cloned()
        .collect()
}

/// One enum's inventory: read its variants, find which are raised, and require
/// every unraised one to be listed as debt (and every listed one to be unraised).
fn check_inventory(rel_path: &str, enum_name: &str, listed: &[&str], min_variants: usize) {
    let source = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(rel_path))
        .unwrap_or_else(|e| panic!("read {rel_path}: {e}"));
    let variants = declared_variants_of(&source, enum_name);
    // Premise: the enum must actually be found, or every assertion is vacuous.
    assert!(
        variants.len() >= min_variants,
        "premise: expected at least {min_variants} {enum_name} variants, found {}",
        variants.len()
    );

    let raised = raised_variants_of(&variants, enum_name);
    let listed: BTreeSet<String> = listed.iter().map(|s| s.to_string()).collect();

    let silent: Vec<&String> = variants
        .iter()
        .filter(|v| !raised.contains(*v) && !listed.contains(*v))
        .collect();
    assert!(
        silent.is_empty(),
        "{enum_name}: these are declared and never raised, and are not listed as \
         known debt. A validator that declares a rule and never evaluates it \
         reports success without checking:\n  {}",
        silent
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join("\n  ")
    );

    let stale: Vec<&String> = listed.iter().filter(|v| raised.contains(*v)).collect();
    assert!(
        stale.is_empty(),
        "{enum_name}: these are listed as not-yet-implemented but ARE raised — \
         remove them so the list keeps shrinking:\n  {}",
        stale
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join("\n  ")
    );
}

#[test]
fn test_every_declared_ua_rule_is_raised_or_listed_as_debt() {
    check_inventory(
        "src/compliance/pdf_ua.rs",
        "UaErrorCode",
        pdf_oxide::compliance::PDFUA_UNCHECKED_RULES,
        30,
    );
}

#[test]
fn test_every_declared_pdfx_rule_is_raised_or_listed_as_debt() {
    // 18 of 43 never raised: a file violating any of them validates as PDF/X
    // compliant. This is an earlier report's headline, and the largest of the three.
    check_inventory(
        "src/compliance/pdf_x/types.rs",
        "XErrorCode",
        pdf_oxide::compliance::PDFX_UNCHECKED_RULES,
        40,
    );
}

#[test]
fn test_every_warning_category_is_raised_or_listed_as_debt() {
    check_inventory(
        "src/extractors/warnings.rs",
        "WarningCategory",
        WARNING_NOT_YET_IMPLEMENTED,
        10,
    );
}

#[test]
fn test_pdfa_validator_inventory_holds() {
    // PDF/A declares 33 rules and raises 19. It read as the near-control —
    // "misses one" — while the count took a variant listed in an or-pattern of
    // the converter's unfixable-errors arm for a construction.
    check_inventory(
        "src/compliance/types.rs",
        "ErrorCode",
        pdf_oxide::compliance::PDFA_UNCHECKED_RULES,
        30,
    );
}

#[test]
fn test_font_not_embedded_is_raised() {
    // The specific rule an earlier report names, asserted directly so it cannot regress
    // into the debt list.
    let source = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/compliance/pdf_ua.rs"),
    )
    .expect("read pdf_ua.rs");
    let variants = declared_variants_of(&source, "UaErrorCode");
    assert!(
        raised_variants_of(&variants, "UaErrorCode").contains("FontNotEmbedded"),
        "UaErrorCode::FontNotEmbedded is declared and mapped to UA-TEXT-001 but \
         constructed nowhere, so a file with unembedded fonts validates as \
         PDF/UA-conforming while the same file fails PDF/A-2b for that reason"
    );
}

#[test]
fn test_a_test_only_item_before_the_code_leaves_the_code_scanned() {
    // A test-only item set early in a file (a counter for tests) is not the
    // file's test module: the code after it is still code that raises.
    let source = "#[cfg(test)]\nstatic COUNT: u8 = 0;\nfn raise() { Kind::Raised; }\n\
                  #[cfg(test)]\nmod tests {\n    fn t() { Kind::OnlyInTests; }\n}\n";
    let kept = without_test_modules(&format!("\n{source}"));
    assert!(kept.contains("Kind::Raised"), "the code is scanned: {kept}");
    assert!(!kept.contains("Kind::OnlyInTests"), "the test module is not: {kept}");
}
