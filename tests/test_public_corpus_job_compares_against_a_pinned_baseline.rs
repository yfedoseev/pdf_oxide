//! Public CI reads real documents: a pinned, checksummed, openly licensed
//! corpus, compared against a committed baseline.
//!
//! Every PDF the test suite opens is a synthetic fixture built in code, and the
//! project's real-document gate (`corpus_sig` over a contributor's own corpus)
//! is private and manual. `public-corpus.yml` adds a public signal from what
//! can be public:
//!
//! - `tests/public_corpus/manifest.json` lists openly licensed PDFs. Each entry
//!   has a URL pinned to a commit, its SHA-256, its license and its source. The
//!   PDFs are downloaded at run time and never committed.
//! - `scripts/public_corpus.py fetch` refuses any file whose digest differs.
//!   It derives damaged-xref variants from the fetched files with a fixed
//!   recipe, so the cross-reference recovery path is covered too.
//! - `corpus_sig --sketch` adds a bottom-k sketch of each document's word set.
//!   From it, `compare` estimates word-Jaccard against the baseline without the
//!   repository holding any document's text. Spacing outliers show up as
//!   changes in the longest-word column.
//! - The baseline lists exactly the manifest's documents and their variants.
//!
//! What stays manual is the private corpus: `corpus_sig` over a contributor's
//! own documents, diffed against `main` and the latest release.

use std::collections::BTreeSet;
use std::path::PathBuf;

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read(rel: &str) -> String {
    let path = repo().join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

/// The licenses a public-corpus document may carry: each lets anyone fetch and
/// read the file. The corpus is never redistributed by this repository.
const OPEN_LICENSES: &[&str] = &["CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0", "public-domain"];

fn manifest() -> serde_json::Value {
    serde_json::from_str(&read("tests/public_corpus/manifest.json"))
        .expect("manifest.json is not JSON")
}

fn documents(m: &serde_json::Value) -> &Vec<serde_json::Value> {
    m["documents"]
        .as_array()
        .expect("manifest has no `documents` array")
}

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

#[test]
fn test_every_corpus_document_is_pinned_checksummed_and_openly_licensed() {
    let m = manifest();
    let docs = documents(&m);
    assert!(docs.len() >= 20, "the public corpus has only {} documents", docs.len());
    let mut names = BTreeSet::new();
    for d in docs {
        let name = d["name"].as_str().expect("an entry has no name");
        assert!(names.insert(name.to_string()), "`{name}` is listed twice");
        assert!(
            name.ends_with(".pdf") && !name.contains(".."),
            "`{name}` is not a plain .pdf path"
        );
        let url = d["url"]
            .as_str()
            .unwrap_or_else(|| panic!("`{name}` has no url"));
        let pinned = url
            .strip_prefix("https://raw.githubusercontent.com/")
            .and_then(|rest| rest.split('/').nth(2))
            .is_some_and(|rev| is_hex(rev, 40));
        assert!(pinned, "`{name}`: the URL is not pinned to a commit: {url}");
        let sha = d["sha256"].as_str().unwrap_or("");
        assert!(is_hex(sha, 64), "`{name}` has no SHA-256");
        let license = d["license"].as_str().unwrap_or("");
        assert!(
            OPEN_LICENSES.contains(&license),
            "`{name}` has license `{license}`, not an open one"
        );
        assert!(
            d["source"].as_str().is_some_and(|s| !s.is_empty()),
            "`{name}` does not say where it comes from"
        );
        assert!(
            d["category"].as_str().is_some_and(|s| !s.is_empty()),
            "`{name}` has no category"
        );
    }
}

#[test]
fn test_the_corpus_covers_producers_fonts_encryption_and_damaged_xref() {
    let m = manifest();
    let categories: BTreeSet<&str> = documents(&m)
        .iter()
        .filter_map(|d| d["category"].as_str())
        .collect();
    for wanted in ["producer", "fonts", "encrypted", "images", "structure"] {
        assert!(
            categories.contains(wanted),
            "no document in category `{wanted}`: {categories:?}"
        );
    }
    let variants = m["damaged_variants"]
        .as_array()
        .expect("manifest has no `damaged_variants`");
    let kinds: BTreeSet<&str> = variants.iter().filter_map(|v| v["kind"].as_str()).collect();
    for kind in ["wrong-startxref", "no-xref-table"] {
        assert!(kinds.contains(kind), "no damaged variant of kind `{kind}`");
    }
}

/// Names the baseline must carry: every document, and every damaged variant.
fn expected_names(m: &serde_json::Value) -> BTreeSet<String> {
    let mut names: BTreeSet<String> = documents(m)
        .iter()
        .map(|d| d["name"].as_str().unwrap().to_string())
        .collect();
    for v in m["damaged_variants"].as_array().unwrap() {
        let of = v["of"].as_str().expect("a variant has no `of`");
        let kind = v["kind"].as_str().unwrap();
        assert!(names.contains(of), "variant of unknown document `{of}`");
        names.insert(format!("damaged/{kind}/{of}"));
    }
    names
}

#[test]
fn test_baseline_lists_exactly_the_corpus() {
    let m = manifest();
    let baseline = read("tests/public_corpus/baseline.tsv");
    let mut seen = BTreeSet::new();
    for line in baseline
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 6, "baseline line without the sketch column: {line}");
        assert!(seen.insert(cols[0].to_string()), "`{}` is in the baseline twice", cols[0]);
    }
    assert_eq!(
        seen,
        expected_names(&m),
        "the baseline and the manifest list different documents"
    );
}

#[test]
fn test_fetch_refuses_a_file_whose_digest_differs() {
    let script = read("scripts/public_corpus.py");
    for needle in [
        "hashlib.sha256",
        "def fetch",
        "def compare",
        "def derive_damaged",
        "--min-jaccard",
    ] {
        assert!(script.contains(needle), "scripts/public_corpus.py lacks `{needle}`");
    }
    assert!(
        script.contains("checksum mismatch"),
        "public_corpus.py does not refuse a document whose SHA-256 differs"
    );
}

#[test]
fn test_corpus_sig_can_print_a_word_sketch() {
    let src = read("src/bin/corpus_sig.rs");
    assert!(src.contains("--sketch"), "corpus_sig has no --sketch mode");
}

#[test]
fn test_public_corpus_workflow_fetches_runs_and_compares() {
    let wf: String = read(".github/workflows/public-corpus.yml")
        .lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .collect::<Vec<_>>()
        .join("\n");
    for trigger in ["schedule:", "workflow_dispatch:", "pull_request:"] {
        assert!(wf.contains(trigger), "public-corpus.yml has no `{trigger}` trigger");
    }
    let fetch = wf
        .find("scripts/public_corpus.py fetch")
        .expect("the workflow does not fetch the corpus");
    let sig = wf
        .find("corpus_sig --sketch")
        .expect("the workflow does not run corpus_sig --sketch");
    let compare = wf
        .find("scripts/public_corpus.py compare")
        .expect("the workflow does not compare against the baseline");
    assert!(fetch < sig && sig < compare, "fetch, sign and compare run out of order");
    assert!(
        wf.contains("scripts/public_corpus.py selftest"),
        "the workflow does not check the estimator and the damage recipes first"
    );
    assert!(
        wf.contains("tests/public_corpus/baseline.tsv"),
        "the compare does not read the committed baseline"
    );
    assert!(
        wf.contains("runner.temp"),
        "the corpus must be fetched outside the checkout, never into tests/"
    );
}

#[test]
fn test_contributing_explains_the_public_corpus_and_its_refresh() {
    let doc = read("CONTRIBUTING.md");
    for needle in [
        "public-corpus.yml",
        "scripts/public_corpus.py",
        "--write-baseline",
        "private",
    ] {
        assert!(doc.contains(needle), "CONTRIBUTING.md does not mention `{needle}`");
    }
}
