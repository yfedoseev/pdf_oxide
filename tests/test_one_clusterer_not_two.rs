//! `src/layout/clustering.rs` declares one implementation of each clusterer,
//! not one per feature tier.
//!
//! `cluster_chars_into_words` and `cluster_words_into_lines` each existed
//! twice: a `#[cfg(feature = "ml")]` variant and a `#[cfg(not(feature =
//! "ml"))]` fallback that answered the same question differently. Two of the
//! module's own tests — ungated, in a shared `#[cfg(test)]` block — encoded the
//! fallback's numbers, so they could not pass under `--features ml`:
//!
//! ```text
//! test_pdx2_clustering_scales_on_large_input           2500 clusters, got 2475
//! test_column_gap_threshold_is_font_relative_not_flat     3 cells,     got 1
//! ```
//!
//! The `ml` variants were incomplete rather than differently valid:
//! `cluster_words_into_lines` had **no column-gap split at all**, so three
//! words on one line became one cluster, and `cluster_chars_into_words` banded
//! lines on the clustering `epsilon` instead of on font size, merging adjacent
//! lines at epsilon 20 with a 20 pt pitch. CONTRIBUTING §7 settles it: a test
//! whose name says what it proves, proves that, and
//! `test_column_gap_threshold_is_font_relative_not_flat` names a property that
//! a variant with no threshold does not merely answer differently — it fails.
//! So the `ml` variants were deleted and the gates removed.
//!
//! ## Why this test is a source scan
//!
//! The divergence cannot be caught by running the clusterers, because after
//! the fix there is only one of each to run — a differential test asserting
//! that the two tiers agree would be trivially green and would prove nothing.
//! What the fix actually established is a property of the source: **no
//! feature-gated variant exists.** Reverting the deletion turns this red;
//! nothing else in the default suite would notice.
//!
//! It is also the only gate available here. **No workflow in
//! `.github/workflows/` builds with `--features ml`** — not `cargo test`, not
//! `cargo check`, not `ci.yml`'s feature matrix (`cargo-deny --all-features`
//! resolves dependencies and compiles nothing). The one net was
//! `revert-check.yml`, which derives `--features <every cfg(feature) in the
//! changed files>` for the tests a PR touches, and so would have reached these
//! two only on a PR that edited that very file. A tier whose tests are never
//! run is a tier with no tests.
//!
//! The two doctests in the module were gated the same way — wrapped in
//! `# #[cfg(feature = "ml")] # { … # }`, which strips the body *before* the
//! doctest is type-checked — and both had rotted, missing the `is_italic`,
//! `is_monospace`, `ascent` and `descent` fields `TextChar` has carried for
//! several releases. That is why the scan below counts doctest-hidden gates
//! too.

const CLUSTERING: &str = include_str!("../src/layout/clustering.rs");
/// The module's unit tests, which sit in a file beside it.
const CLUSTERING_TESTS: &str = include_str!("../src/layout/_tests/clustering__tests.rs");

/// Lines that gate code on the `ml` feature, as `(1-based line, text)`.
///
/// Counts both a real attribute and a doctest-hidden one (`/// # #[cfg(…)]`),
/// because both hid broken code. Prose that *mentions* a gate — a `//!` line
/// quoting one in backticks, as this module and that one both do — is not a
/// gate and is not counted.
fn ml_gates(src: &str) -> Vec<(usize, &str)> {
    src.lines()
        .enumerate()
        .filter(|(_, line)| {
            let mut t = line.trim_start();
            for doc in ["///", "//!"] {
                if let Some(rest) = t.strip_prefix(doc) {
                    t = rest.trim_start();
                }
            }
            if let Some(rest) = t.strip_prefix("# ") {
                t = rest.trim_start();
            }
            t.starts_with("#[cfg(") && t.contains("feature = \"ml\"")
        })
        .map(|(i, line)| (i + 1, line.trim()))
        .collect()
}

/// The scan finds a gate when there is one to find.
///
/// Without this, `test_neither_clusterer_is_gated_on_the_ml_feature` could
/// pass because the detector is broken rather than because the file is clean.
#[test]
fn test_the_scan_finds_a_gate_in_all_three_shapes() {
    let planted = "\
use std::fmt;
#[cfg(feature = \"ml\")]
fn gated() {}
#[cfg(not(feature = \"ml\"))]
fn fallback() {}
/// # #[cfg(feature = \"ml\")]
/// # {
//! prose about `#[cfg(feature = \"ml\")]` is not a gate
fn ungated() {}
";
    let found = ml_gates(planted);
    let lines: Vec<usize> = found.iter().map(|(n, _)| *n).collect();
    assert_eq!(
        lines,
        vec![2, 4, 6],
        "expected the attribute, the negated attribute and the doctest-hidden \
         gate, and not the prose mention; found {found:?}"
    );
}

#[test]
fn test_neither_clusterer_is_gated_on_the_ml_feature() {
    let found = ml_gates(CLUSTERING);
    assert!(
        found.is_empty(),
        "src/layout/clustering.rs gates code on the `ml` feature again. \
         Each clusterer must have one implementation, not one per tier, because \
         no CI job builds `--features ml` and the module's own tests encode the \
         numbers of exactly one of them. Gates found: {found:?}"
    );
}

#[test]
fn test_each_clusterer_is_declared_exactly_once() {
    for signature in [
        "pub fn cluster_chars_into_words(",
        "pub fn cluster_words_into_lines(",
    ] {
        let count = CLUSTERING.matches(signature).count();
        assert_eq!(
            count, 1,
            "expected exactly one `{signature}` in src/layout/clustering.rs, \
             found {count}"
        );
    }
}

#[test]
fn test_the_tests_that_encode_the_clustering_numbers_still_exist() {
    // These two are what made the divergence a defect rather than a
    // preference: they name the numbers, and only one implementation produced
    // them. Deleting or gating either would silently reopen an earlier report.
    for name in [
        "fn test_pdx2_clustering_scales_on_large_input(",
        "fn test_column_gap_threshold_is_font_relative_not_flat(",
    ] {
        assert!(
            CLUSTERING_TESTS.contains(name),
            "src/layout/_tests/clustering__tests.rs no longer declares `{name}` — the test \
             that pins the clustering counts the design was decided by"
        );
    }
    assert!(
        !CLUSTERING.contains("cfg_attr") && !CLUSTERING_TESTS.contains("cfg_attr"),
        "a `cfg_attr` in src/layout/clustering.rs can ignore those tests per \
         tier, which is the same hole as a gated implementation"
    );
}

#[test]
fn test_the_module_examples_are_compiled() {
    // The examples were dead for as long as they were gated, and rotted. An
    // example that the doctest harness strips is a comment; `cargo test --doc`
    // must actually type-check these, which it does only while no `# #[cfg`
    // wrapper hides them — asserted by `ml_gates` above — and while they still
    // assert something rather than computing a value and dropping it.
    let example_count = CLUSTERING.matches("/// ```\n").count();
    assert!(
        example_count >= 2,
        "expected the two clusterer examples to still be present, found \
         {example_count} code-fence delimiters"
    );
    let asserting = CLUSTERING
        .lines()
        .filter(|l| l.trim_start().starts_with("/// assert"))
        .count();
    assert!(
        asserting >= 2,
        "the clusterer examples must assert their result, not discard it; \
         found {asserting} asserting lines (CONTRIBUTING §7)"
    );
}
