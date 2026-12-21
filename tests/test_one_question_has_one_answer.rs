//! Two mechanical gates for the class an earlier report reports: one question with several
//! answers, and a comment naming a constant that is not there.
//!
//! ISO 32000-1 defines no column gutter, no page-count ceiling, no XObject
//! nesting cap. §14.8.2.5 NOTE 2 (`pdf.md:37479`) says a conforming reader
//! *"does not need to guess about word breaks based on information such as
//! glyph positioning on the page"* — so these thresholds are entirely ours.
//! **That is exactly why each must have one definition:** there is no external
//! authority to reconcile competing answers against, so a second answer is
//! simply a second behaviour, and the caller cannot tell which they got.
//!
//! The debt list is empty. `MIN_GUTTER_PT`'s four values did not collapse to
//! one — reading the five detectors showed they measure different quantities
//! over different populations, which is a finding and not an excuse — but the
//! shared *name* did go, to `src/layout/column_thresholds.rs`, where the five
//! sit side by side under names that say which question each answers. The
//! three office exporters' page ceilings went the same way, to
//! `DOCX_`/`PPTX_`/`XLSX_LAYOUT_MAX_PAGES`. Neither rename moves a byte of
//! output; what they remove is a reader having to `grep` to discover that one
//! decision has four answers.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn crate_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn rust_sources(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            rust_sources(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

fn sources() -> Vec<(String, String)> {
    let mut files = Vec::new();
    rust_sources(&crate_root().join("src"), &mut files);
    files
        .into_iter()
        .filter_map(|p| {
            let text = std::fs::read_to_string(&p).ok()?;
            let rel = p
                .strip_prefix(crate_root())
                .unwrap_or(&p)
                .display()
                .to_string();
            Some((rel, text))
        })
        .collect()
}

/// Every `const` / `static` item, as `(line, name, value)`.
///
/// `value` is `None` when the initialiser does not close on the same line —
/// `pub const TJ_HEAVY: Self = Self { … };` spans a dozen. Those names are
/// still *defined*, which is what the correspondence test needs; only the
/// same-name-different-value test needs the value, and it simply cannot
/// compare two multi-line initialisers, which is stated rather than hidden.
fn const_definitions(text: &str) -> Vec<(usize, String, Option<String>)> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let t = line.trim_start();
        let t = t
            .strip_prefix("pub(crate) ")
            .or_else(|| t.strip_prefix("pub(super) "))
            .or_else(|| t.strip_prefix("pub "))
            .unwrap_or(t);
        let Some(rest) = t
            .strip_prefix("const ")
            .or_else(|| t.strip_prefix("static "))
        else {
            continue;
        };
        let name: String = rest
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if name.len() < 3
            || !name
                .chars()
                .all(|c| c.is_ascii_uppercase() || c == '_' || c.is_ascii_digit())
        {
            continue;
        }
        let value = rest.find('=').and_then(|eq| {
            let tail = &rest[eq + 1..];
            tail.find(';').map(|semi| tail[..semi].trim().to_string())
        });
        out.push((i + 1, name, value.filter(|v| !v.is_empty())));
    }
    out
}

/// Names that legitimately recur with different values, each with the reason.
/// **This list is not debt.** These are different questions that happen to
/// share a short name; collapsing them would be the mistake.
const DIFFERENT_QUESTIONS: &[(&str, &str)] = &[
    ("EPS", "per-function float epsilons in unrelated colour and layout maths"),
    ("TOL", "same — a local tolerance, scoped to one comparison"),
    ("Y_BAND", "page-layout row banding (2.0 pt) vs OCR line grouping (10.0 px)"),
    ("LEFT", "a page x-coordinate in xycut vs the PyAlign::Left enum in python.rs — different types"),
    ("RIGHT", "as LEFT"),
    (
        "MAX_CANDIDATES",
        "the work bound of two unrelated searches: the whitespace cover's split candidates (a page built to make \
         every split a candidate) and the stamp detector's candidate runs",
    ),
    (
        "MAX_DEPTH",
        "the recursion limit of walks over different structures: a number tree (PDF/UA), a /Parent inheritance \
         chain (annotation appearances), the AcroForm field tree (signing target); each is sized to its own \
         structure. The page tree is one structure with one answer: MAX_PAGE_TREE_DEPTH",
    ),
    (
        "SLACK",
        "a tolerance scoped to one comparison: f32 rounding for quad points against a rectangle, vs a 2 pt \
         allowance for a table's box around the runs it holds",
    ),
    (
        "NAME",
        "the crate's name (`pdf_oxide::NAME`) vs each FFI handle kind's name (`FfiHandle::NAME`, an associated \
         constant the C ABI's refusal messages use to say which kind of handle was passed)",
    ),
    (
        "READ_ONLY",
        "two different PDF flag sets, both named ReadOnly by the spec: annotation flag bit 1 (Table 165) and \
         field flag bit 7 (Table 226). Making these agree would misrepresent the format.",
    ),
    (
        "BAND",
        "the height of a different band in each of four places: the share of a page its running artifacts are \
         read from, the band a region's rows are grouped in, the band a form field's label is looked for in, and \
         the band a ruled table's shading is ignored in; each is scoped to its own type or function",
    ),
    (
        "BLOCKS",
        "a test's page size (block count) vs the HTML block tags a right-to-left paragraph mark is added to",
    ),
    (
        "KEPT",
        "the entries a press-colour cache keeps vs the content streams the parser's fast path remembers",
    ),
    (
        "MIN_LINES",
        "the lines a ruled table's band gutter needs vs the lines an OCR page needs to be judged fixed-pitch",
    ),
    (
        "ROW",
        "a CCITT test's coded row (a bit string) vs the row height a glyph-centre grid buckets by (points)",
    ),
    (
        "DEJAVU",
        "one fixture file, named by the path relative to the file that includes it: a unit-test module moved \
         into a `_tests/` directory is one level deeper than the module it came from",
    ),
    (
        "STEPS",
        "two test-only work counters, each scoped to the module it counts",
    ),
];

/// Names where one question really does have several answers. **This list is
/// debt and must only shrink** — an entry that no longer conflicts has to be
/// removed, which the second assertion enforces.
///
/// It is empty, and adding to it is the thing this file exists to make
/// deliberate.
const KNOWN_DRIFT: &[(&str, &str)] = &[];

#[test]
fn test_no_two_consts_share_a_name_with_different_values() {
    let mut by_name: BTreeMap<String, BTreeMap<String, Vec<String>>> = BTreeMap::new();
    for (file, text) in sources() {
        for (line, name, value) in const_definitions(&text) {
            // Only comparable values participate; see `const_definitions`.
            let Some(value) = value else { continue };
            by_name
                .entry(name)
                .or_default()
                .entry(value)
                .or_default()
                .push(format!("{file}:{line}"));
        }
    }
    // Premise: the scan must actually find constants, or every assertion below
    // passes vacuously.
    assert!(
        by_name.len() > 100,
        "premise: expected the crate to define many constants, found {}",
        by_name.len()
    );

    let conflicting: Vec<&String> = by_name
        .iter()
        .filter(|(_, values)| values.len() > 1)
        .map(|(name, _)| name)
        .collect();

    let allowed: Vec<&str> = DIFFERENT_QUESTIONS
        .iter()
        .chain(KNOWN_DRIFT)
        .map(|(n, _)| *n)
        .collect();

    let unlisted: Vec<String> = conflicting
        .iter()
        .filter(|n| !allowed.contains(&n.as_str()))
        .map(|n| {
            let values = &by_name[*n];
            let detail: Vec<String> = values
                .iter()
                .map(|(v, sites)| format!("{v} at {}", sites.join(", ")))
                .collect();
            format!("{n}: {}", detail.join(" | "))
        })
        .collect();

    assert!(
        unlisted.is_empty(),
        "these constants are defined more than once with different values, and \
         are neither documented as different questions nor listed as known \
         drift. One threshold with two values is two behaviours, and no caller \
         can tell which they got:\n  {}",
        unlisted.join("\n  ")
    );

    // The shrink assertion: an entry that no longer conflicts must leave the
    // list, or the list stops describing the tree.
    let stale: Vec<&str> = KNOWN_DRIFT
        .iter()
        .map(|(n, _)| *n)
        .filter(|n| !conflicting.iter().any(|c| c.as_str() == *n))
        .collect();
    assert!(
        stale.is_empty(),
        "these are listed as known drift but no longer conflict — remove them \
         so the list keeps shrinking:\n  {}",
        stale.join("\n  ")
    );
}

#[test]
fn test_comment_claiming_correspondence_names_a_real_constant() {
    // The narrow, checkable shape of an earlier report's class: a comment that says this
    // value mirrors/matches some named constant. `sidecar.rs` claimed to mirror
    // MAX_FORM_XOBJECT_DEPTH, which does not exist anywhere in the crate — so a
    // reader was told two caps agreed when one of them was imaginary.
    //
    // Backticks are the signal. A name in backticks is a claim that the symbol
    // is in the tree; the corrected comment in sidecar.rs deliberately writes
    // the phantom name without them.
    const RELATIONAL: &[&str] = &[
        "mirror",
        "mirrors",
        "mirrored",
        "matches",
        "kept in sync",
        "in sync with",
        "same as",
    ];

    let sources = sources();
    let mut defined: Vec<String> = Vec::new();
    for (_, text) in &sources {
        for (_, name, _) in const_definitions(text) {
            defined.push(name);
        }
    }
    assert!(defined.len() > 100, "premise: expected many constants, found {}", defined.len());

    // Whole comment blocks, not single lines: the claim and the name it names
    // are routinely wrapped apart, and a gate that only looked at one line
    // would miss every comment whose author happened to break it differently.
    let mut offenders = Vec::new();
    for (file, text) in &sources {
        let lines: Vec<&str> = text.lines().collect();
        let mut i = 0;
        while i < lines.len() {
            let is_comment = |l: &str| {
                let t = l.trim_start();
                t.starts_with("//") || t.starts_with("///") || t.starts_with("//!")
            };
            if !is_comment(lines[i]) {
                i += 1;
                continue;
            }
            let start = i;
            while i < lines.len() && is_comment(lines[i]) {
                i += 1;
            }
            let block = lines[start..i].join("\n");
            let lower = block.to_ascii_lowercase();
            if !RELATIONAL.iter().any(|w| lower.contains(w)) {
                continue;
            }
            for name in backticked_screaming(&block) {
                if !defined.contains(&name) {
                    offenders.push(format!("{file}:{} names `{name}`", start + 1));
                }
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "a comment claims this value corresponds to a named constant that does \
         not exist. The reader is told two things agree, and cannot check \
        :\n  {}",
        offenders.join("\n  ")
    );
}

/// SCREAMING_SNAKE identifiers in backticks on this line.
fn backticked_screaming(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = line;
    while let Some(open) = rest.find('`') {
        rest = &rest[open + 1..];
        let Some(close) = rest.find('`') else { break };
        let name = &rest[..close];
        rest = &rest[close + 1..];
        if name.len() >= 4
            && name
                .chars()
                .all(|c| c.is_ascii_uppercase() || c == '_' || c.is_ascii_digit())
            && name.contains('_')
        {
            out.push(name.to_string());
        }
    }
    out
}
