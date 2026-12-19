//! Every benchmark claim in the README says which corpus it is from.
//!
//! The README's headline called the benchmark corpus **"3,830 real-world
//! PDFs"**. It is ~95% PDF/A conformance and regression fixtures with a **4.4 KB
//! median** file size, against 102.5 KB for real documents.
//!
//! **The README already contradicted itself, in the same file.** The headline
//! said "real-world"; line 90 said, accurately, "3,830 PDFs from three
//! independent public test suites (veraPDF, Mozilla pdf.js, DARPA SafeDocs)";
//! and the Corpus table listed all three as conformance or regression suites:
//!
//! | Suite | PDFs |
//! |---|---|
//! | veraPDF (PDF/A compliance) | 2,907 |
//! | Mozilla pdf.js | 897 |
//! | SafeDocs (targeted edge cases) | 26 |
//!
//! 2,907 + 897 + 26 = 3,830. No re-measurement was needed to settle it.
//!
//! ## Four issues, one correction
//!
//! These had to be corrected together or not at all, because each one is
//! another face of the same problem — a figure quoted without its corpus:
//!
//! - The corpus is not real-world.
//! - The 99.5% parity figure is *from that corpus*. On a
//!   real-world-weighted panel of 712 documents we are 5th of 7 on
//!   faithfulness and tied 4th on coverage. Both numbers are true of their own
//!   corpus; the disagreement is corpus, not arithmetic.
//! - The speed claim survives and strengthens (lowest CPU cost
//!   measured, 47.7× less than the summed best-of-breed trio, 58 of 58 paired
//!   wins) but **the mean had to go**: median 0.0260 s against a 23.9499 s
//!   maximum is a 920× spread, and at p90 poppler is ~4× cheaper.
//! - The README *under*-claimed. Our Markdown beats `pymupdf4llm`
//!   and our HTML beats `pdftohtml`, and neither was mentioned. CONTRIBUTING §7
//!   cuts both ways: a claim must be true of the code, and this was a true
//!   claim the project was not making.
//! - The faithfulness metric is `1 − symmetric_jaccard` over token
//!   sets, so it is **order-blind by construction**. Permuting every word in a
//!   document changes it by zero. Any rank from it is a content audit and a
//!   lower bound, and quoting one without that reads as a correctness claim the
//!   instrument cannot make. Its other half — a second gate over `lcs_ratio`,
//!   which the harness already computes and throws away — needs
//!   `harness/panel_static.py`, which is not in this checkout.
//!
//! ## Why a test rather than a review
//!
//! The analysis for all four says the gate is "a reviewer reading the corrected
//! sentence against the measurement it cites". That gate does not survive the
//! next edit. These assertions are mechanical and cheap, and they fail if the
//! qualifications are removed — which is the only failure mode that matters
//! here, since nobody re-adds a caveat by accident.
//!
//! Deliberately **not** asserted: any specific figure. Pinning "73.7%" would
//! make this test a second copy of a number measured elsewhere, and the sweep
//! tooling is not even vendored in this checkout. What is asserted is that the
//! *qualifications* are present.

const README: &str = include_str!("../README.md");

/// The line the qualifications attach to, so a wholesale rewrite fails loudly
/// rather than silently passing every check below.
#[test]
fn test_the_readme_still_has_a_performance_section() {
    assert!(
        README.contains("## Performance"),
        "the Performance section is gone; the assertions in this file no longer \
         guard anything and should be re-pointed rather than deleted"
    );
}

#[test]
fn test_the_conformance_corpus_is_not_called_real_world() {
    // The exact phrase the headline used. `1.2 % real-world prevalence` and
    // "not a claim about typical real-world PDFs" are fine — what must not
    // return is the corpus being *described* as real-world.
    for phrase in [
        "3,830 real-world PDFs",
        "3,830 real world PDFs",
        "real-world PDFs. MIT",
    ] {
        assert!(
            !README.contains(phrase),
            "the README calls the conformance corpus real-world again \
             ({phrase:?}); it is ~95% PDF/A conformance and regression fixtures \
             with a 4.4 KB median"
        );
    }
}

#[test]
fn test_the_corpus_is_described_as_conformance_and_regression() {
    // The positive half: the qualification is present, not merely the bad
    // phrase absent. A README that said nothing at all about the corpus would
    // pass the test above.
    assert!(
        README.contains("conformance and regression"),
        "the note explaining what the benchmark corpus is has been removed \
        "
    );
    assert!(
        README.contains("4.4 KB median"),
        "the median file size is what makes the distinction concrete rather \
         than a hedge"
    );
}

#[test]
fn test_the_parity_figure_names_its_corpus() {
    // An earlier report. The figure may stay; it must not float free of the corpus it was
    // measured on.
    let Some(i) = README.find("99.5% text parity") else {
        return; // the claim was removed entirely, which also satisfies an earlier report
    };
    let window = &README[i..(i + 400).min(README.len())];
    assert!(
        window.contains("conformance corpus"),
        "the 99.5% parity figure no longer says which corpus it is from; on a \
         real-world-weighted panel we are 5th of 7.\nContext: {window}"
    );
}

#[test]
fn test_the_real_world_ranking_is_stated() {
    // An earlier report's substance: the mid-field result must be present, not just the
    // favourable one.
    assert!(
        README.contains("5th of 7"),
        "the real-world faithfulness ranking has been removed; the README then \
         quotes only the corpus that flatters it"
    );
    assert!(
        README.contains("agreement with the field, not truth"),
        "the caveat that the metric measures agreement rather than correctness \
         must travel with the ranking — an extractor can be uniquely right \
        "
    );
}

#[test]
fn test_the_cpu_tail_is_disclosed_next_to_the_speed_claim() {
    // An earlier report. "Lowest CPU cost" is supported; a mean is not, and the tail is
    // the honest counterweight.
    assert!(
        README.contains("920× spread") || README.contains("920x spread"),
        "the CPU spread has been removed; median 0.0260 s against a 23.9499 s \
         maximum is what makes 'fastest' a median claim rather than a \
         distributional one"
    );
    assert!(
        README.contains("p90 poppler"),
        "the p90 comparison has been removed — it is the axis where we lose, \
         and the claim requires it to travel with the speed claim"
    );
    assert!(
        !README.contains("0.8ms mean per document"),
        "the mean is back as a headline; a mean is not a \
         useful summary of a 920× spread"
    );
}

#[test]
fn test_the_markdown_result_is_quoted_as_a_range() {
    // An earlier report's confidence caveat, and the reason it is medium-high rather than
    // high: the sweep stopped at 305 of 729 documents, and split-half the
    // Markdown figure drifts ~10 points (55.5% / 65.1%) while HTML is flat
    // (74.3% / 73.1%). So HTML may be a point and Markdown may not.
    if !README.contains("pymupdf4llm`") && !README.contains("pymupdf4llm ") {
        return; // the comparison was removed; nothing to over-claim
    }
    assert!(
        README.contains("55–65%") || README.contains("55-65%"),
        "the Markdown comparison must be a range: the sweep covered 305 of 729 \
         documents and the figure drifts about ten points between halves, so a \
         single number would be over-precise"
    );
    assert!(
        !README.contains("60.3%"),
        "60.3% is an over-precise figure that must not be quoted"
    );
}

#[test]
fn test_the_order_blindness_of_the_metric_is_disclosed() {
    // An earlier report. The faithfulness distance is `1 - symmetric_jaccard` over token
    // sets, which is permutation-invariant: permuting every word in a document
    // changes it by exactly zero. That is not a threshold-calibration problem —
    // the gate cannot detect reordering *even in principle*.
    //
    // So the ranking is a content audit and a lower bound, and saying "5th of
    // 7" without that is a claim about correctness the instrument cannot
    // support in either direction.
    //
    // An earlier report's other half — a second gate over `lcs_ratio`, which the harness
    // already computes and discards — cannot be done from this checkout:
    // `harness/panel_static.py` is not in the tree.
    assert!(
        README.contains("blind to word order"),
        "the faithfulness metric compares token sets and is order-invariant by \
         construction; a ranking quoted without that reads as a correctness \
         claim the instrument cannot make"
    );
    assert!(
        README.contains("lower bound"),
        "the content audit bounds correctness defects from below; that is what \
         makes the rank quotable at all"
    );
}

#[test]
fn test_the_unvendored_instrument_is_disclosed() {
    // Notes the sweep tooling is not in this checkout, so the figures are
    // reported rather than reproducible. Saying so is the difference between a
    // citation and an assertion.
    assert!(
        README.contains("reported, not reproducible from this checkout"),
        "the real-world figures come from a sweep whose tooling is not vendored \
         here; that has to be said next to them"
    );
}

/// The same figure is published in every package manifest, the binding
/// READMEs and the LLM/wiki summaries, which registries show before the
/// README. Only the README was guarded, so the copies kept the old wording.
const PUBLISHED_COPIES: &[(&str, &str)] = &[
    ("Cargo.toml", include_str!("../Cargo.toml")),
    ("pyproject.toml", include_str!("../pyproject.toml")),
    ("js/package.json", include_str!("../js/package.json")),
    ("wasm-pkg/package.json", include_str!("../wasm-pkg/package.json")),
    ("php/composer.json", include_str!("../php/composer.json")),
    ("r/DESCRIPTION", include_str!("../r/DESCRIPTION")),
    ("ruby/pdf_oxide.gemspec", include_str!("../ruby/pdf_oxide.gemspec")),
    ("kotlin/build.gradle.kts", include_str!("../kotlin/build.gradle.kts")),
    (
        "csharp/PdfOxide/PdfOxide.csproj",
        include_str!("../csharp/PdfOxide/PdfOxide.csproj"),
    ),
    ("objc/PdfOxide.podspec", include_str!("../objc/PdfOxide.podspec")),
    ("java/pom.xml", include_str!("../java/pom.xml")),
    ("llms.txt", include_str!("../llms.txt")),
    (".devin/wiki.json", include_str!("../.devin/wiki.json")),
    ("python/README.md", include_str!("../python/README.md")),
    ("js/README.md", include_str!("../js/README.md")),
    ("go/README.md", include_str!("../go/README.md")),
    ("csharp/README.md", include_str!("../csharp/README.md")),
    ("java/README.md", include_str!("../java/README.md")),
    ("wasm-pkg/README.md", include_str!("../wasm-pkg/README.md")),
    ("pdf_oxide_cli/README.md", include_str!("../pdf_oxide_cli/README.md")),
    ("pdf_oxide_mcp/README.md", include_str!("../pdf_oxide_mcp/README.md")),
    ("src/lib.rs", CRATE_DOCS),
];

/// The crate documentation is the docs.rs front page.
const CRATE_DOCS: &str = include_str!("../src/lib.rs");

#[test]
fn test_the_crate_docs_carry_no_versioned_speed_table_or_speed_up_factor() {
    // A version-stamped table and a bare speed-up factor are figures quoted
    // without a reproducible run behind them; the crate docs point at the
    // README's Performance section, which names the corpus of each figure.
    assert!(
        !CRATE_DOCS.contains("## Performance (v"),
        "src/lib.rs carries a version-stamped performance table again"
    );
    for factor in ["× faster", "x faster"] {
        assert!(
            !CRATE_DOCS.contains(factor),
            "src/lib.rs quotes a speed-up factor ({factor:?}); link the README's \
             Performance section, which names the corpus, instead"
        );
    }
    assert!(
        CRATE_DOCS.contains("pdf_oxide#performance"),
        "the crate docs no longer link the Performance section"
    );
}

#[test]
fn test_published_copies_name_the_corpus_and_quote_no_mean() {
    for (path, text) in PUBLISHED_COPIES
        .iter()
        .chain(std::iter::once(&("README.md", README)))
    {
        for phrase in [
            "3,830 real-world PDFs",
            "3,830 real world PDFs",
            "0.8ms mean",
            "0.8 ms mean",
            "| Mean |",
        ] {
            assert!(
                !text.contains(phrase),
                "{path} still says {phrase:?}: the 3,830 PDFs are a conformance \
                 and regression corpus, and no mean is quoted for it"
            );
        }
    }
}
