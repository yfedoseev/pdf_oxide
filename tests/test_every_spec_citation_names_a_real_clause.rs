//! No source comment may cite an ISO 32000-1 clause the standard does not have.
//!
//! Opened on a single invented citation in `font_dict.rs`:
//!
//! ```ignore
//! // Per PDF Spec ISO 32000-1:2008 Section 9.7.6.3:
//! // "Type0 fonts REQUIRE ToUnicode CMaps for proper character mapping"
//! ```
//!
//! The quoted sentence is in no edition of the standard, §9.7.6.3 is *Handling
//! Undefined Characters*, and the stated requirement does not exist — §9.10.2
//! lists `ToUnicode` as one of several ways to derive Unicode and obliges only
//! Tagged PDF. Auditing the rest found 28 citations naming a clause the
//! vendored spec does not contain.
//!
//! **Why this is worth a gate when a wrong comment usually is not.** A
//! fabricated citation does not merely fail to help — it actively misleads,
//! because it reads as authority. The next person to meet the surrounding code
//! treats it as spec-mandated and writes a workaround instead of a fix. The
//! audit bore that out: most of the 28 were not inventions but
//! over-specification carried in from ISO 32000-2's finer numbering
//! (`§11.3.5.3` where this document's `§11.3.5`, "Blend Mode", has no numbered
//! sub-clauses) or from PDF Reference 1.7 (`Table 5.20`, `§5.2`), and two of
//! them — `spatial_table_detector.rs` and the line-break rule in
//! `extractors/text.rs` — cited a clause for a heuristic that ISO 32000-1 does
//! not specify at all and could not have. Those two now say so in as many
//! words and cite nothing.
//!
//! It is also the rare comment defect a machine can settle outright: the clause
//! either is a heading in `docs/spec/pdf.md` or it is not. So it is gated at
//! zero rather than counted like the advisory lints, which is the only steady
//! state that stops the backlog growing back one plausible number at a time.
//!
//! What no gate can check is whether a paraphrase is *faithful* — `§9.7.6.3`
//! would have passed this test. Quoting the sentence relied on is the
//! convention that keeps that part reviewable by a person.
//!
//! The check itself is `scripts/check_spec_citations.py`, shared with the CI
//! job so there is one implementation and not two to drift apart. This test
//! runs it twice: once over the real `src/`, and once over a tree built here
//! that contains a citation known to be bad. A gate that has only ever been
//! seen to pass is not known to work — the second run is what distinguishes
//! "no fabricated citations" from "the check silently matched nothing".

use std::path::Path;
use std::process::Command;

/// Run the checker over `root`, returning `(exit code, stdout+stderr)`.
fn check(root: &Path) -> (i32, String) {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/check_spec_citations.py");
    assert!(script.is_file(), "missing {}", script.display());

    let out = match Command::new("python3").arg(&script).arg(root).output() {
        Ok(out) => out,
        Err(e) => panic!(
            "could not run python3 for {}: {e}.\n\
             This gate is shared with CI and is not skipped when the interpreter \
             is missing: a citation check that quietly does not run is exactly \
             the failure this test guards against.",
            script.display()
        ),
    };

    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    (out.status.code().unwrap_or(-1), text)
}

#[test]
fn test_no_source_comment_cites_a_clause_the_spec_does_not_have() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let (code, text) = check(&root);
    assert_eq!(
        code, 0,
        "a source comment cites an ISO 32000-1 clause the vendored spec does \
         not contain.\n\n{text}\n\
         Look the number up in docs/spec/pdf.md. If the clause exists only in \
         ISO 32000-2, name that document on the same line. If the rule is ours \
         rather than the standard's, say so and cite nothing — that is what \
         as was found twice."
    );
}

#[test]
fn test_check_catches_a_fabricated_citation_and_leaves_the_controls_alone() {
    let dir = tempfile::tempdir().expect("temp dir");
    let src = dir.path();

    // The one line that must be caught: §9.7.6.3 exists, so the number alone is
    // not the tell — the file below uses a number that is in no edition.
    std::fs::write(
        src.join("fabricated.rs"),
        "// Per PDF Spec ISO 32000-1:2008 Section 99.7.6: widths are big-endian.\n\
         fn a() {}\n",
    )
    .unwrap();

    // The second rule: ISO 32000-1 numbers its tables 1..370, flat. A dotted
    // number is PDF Reference 1.7's scheme, so the form settles it with no
    // lookup — which is what the table titles cannot offer, since only 323 of
    // the 370 headings survived the markdown conversion. `object.rs` was still
    // citing `Table 3.7` for the LZW/Flate parameters, which ISO 32000-1 puts
    // in Table 8; its own Table 10 is the *Predictor values* enumeration, so
    // the stale number is not even harmlessly off by a renumbering.
    std::fs::write(
        src.join("old_numbering.rs"),
        "// Per PDF Spec Table 3.7, the predictor defaults to 1.\n",
    )
    .unwrap();

    // Controls. Each is a way the check could produce a false positive, and
    // each is a shape that really occurs in this codebase.
    std::fs::write(
        src.join("controls.rs"),
        concat!(
            // A clause that is genuinely a heading in the vendored spec.
            "// ISO 32000-1:2008 §9.10.2, \"Mapping Character Codes to Unicode Values\".\n",
            // Only ISO 32000-2 has this one, and the line says which document.
            "// ISO 32000-2:2020 §8.6.5.9 adds a black-point-compensation entry.\n",
            // A clause number with no PDF standard named on the line: another
            // document's numbering, and none of this check's business.
            "// See RFC 3447 §9.2 for the padding.\n",
            // Not a comment at all: a string literal. Error messages and
            // `format!` templates in this codebase quote clause numbers
            // freely, and the check must not read one as a citation.
            "fn b() -> &'static str { \"ISO 32000-1 Section 99.9.9\" }\n",
            // A clause the spec heads only through its children, e.g. **8.9.5.4**
            // exists so its parent must resolve too.
            "// ISO 32000-1:2008 §8.9.5 image dictionaries.\n",
            // A flat table number, which is the only form this document uses.
            // Table *titles* stay unchecked, so a wrong flat number still gets
            // through — the dotted rule is not a table check, only a check that
            // the citation is using this standard's numbering at all.
            "// ISO 32000-1:2008 Table 8, LZWDecode and FlateDecode parameters.\n",
        ),
    )
    .unwrap();

    let (code, text) = check(src);

    assert_eq!(
        code, 1,
        "the checker passed a tree containing `Section 99.7.6`, which no \
         edition of ISO 32000 has. Whatever it is matching, it is not what \
         the check needs it to match.\n\n{text}"
    );
    assert!(
        text.contains("fabricated.rs") && text.contains("99.7.6"),
        "the fabricated citation was not the thing reported:\n{text}"
    );
    assert!(
        text.contains("old_numbering.rs") && text.contains("Table 3.7"),
        "`Table 3.7` went unreported. ISO 32000-1 has no dotted table \
         numbers, so this one cannot be a typo for one of its own — it is a \
         PDF Reference 1.7 number that survived the migration:\n{text}"
    );
    assert!(
        !text.contains("controls.rs"),
        "a control was reported as a fabricated citation. A real clause, an \
         explicit ISO 32000-2 reference, another standard's numbering, a \
         string literal and a flat table number must all pass untouched, or \
         the gate cannot be left on:\n{text}"
    );
}
