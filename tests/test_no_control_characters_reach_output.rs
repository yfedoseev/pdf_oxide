//! No surface emits a C0 control character other than tab, LF or CR.
//!
//! `/ActualText` is taken verbatim — that is the point of it (ISO 32000-1:2008
//! §14.9.4: the string *replaces* the glyphs it spans). So when a producer
//! writes a control character as the replacement text, the control is what
//! reaches output. `economic-fables.pdf` does exactly that at every
//! contents-leader and every table separator:
//!
//! ```text
//! /Span << /ActualText <FEFF0008> >> BDC
//! /Span << /ActualText <FEFF0007> >> BDC
//! ```
//!
//! giving `"Chapter 0: Introduction \u{8}"`. C0 controls other than tab, LF and
//! CR are **not valid in XML**, so the HTML surface was emitting a document a
//! conforming parser must reject.
//!
//! Measured on `economic-fables.pdf`, all pages:
//!
//! | | `.text` | `.md` | `.html` |
//! |---|---:|---:|---:|
//! | before | 25 | 25 | 25 |
//! | after | **0** | **0** | **0** |
//!
//! The report gives the before row as 25 / 14 / 25 against 0.3.78 — Markdown
//! stripping some of them and the other two none. On 0.3.79 the three agree
//! before the fix as well as after it, so that half of the report is already
//! closed; `test_surfaces_agree` is what keeps it closed.
//!
//! Dropping rather than substituting U+FFFD is the codebase's existing
//! decision, not a new one: `show_text`'s `should_skip` guard already skips
//! exactly these codes when it builds `TextChar`s, so `extract_chars` has never
//! emitted one. Only the span path did.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

/// `/ActualText` whose replacement string is U+0008, between two words —
/// the shape `economic-fables.pdf` writes on every contents line.
fn page_with_a_control_in_actualtext() -> Vec<u8> {
    let content = "BT /F1 12 Tf 1 0 0 1 60 700 Tm (before) Tj\n\
                   /Span << /ActualText <FEFF0008> >> BDC (X) Tj EMC\n\
                   (after) Tj ET\n";
    build_pdf(content)
}

/// The counter-case: a tab, in the same `/ActualText` position.
/// `economic-fables.pdf` writes `<FEFF0009>` too, and it is real text.
fn page_with_a_tab_in_actualtext() -> Vec<u8> {
    let content = "BT /F1 12 Tf 1 0 0 1 60 700 Tm (before) Tj\n\
                   /Span << /ActualText <FEFF0009> >> BDC (X) Tj EMC\n\
                   (after) Tj ET\n";
    build_pdf(content)
}

fn build_pdf(content: &str) -> Vec<u8> {
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ])
}

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

/// C0 controls other than the three that are legitimate text.
fn illegal_controls(s: &str) -> Vec<char> {
    s.chars()
        .filter(|c| (*c as u32) < 0x20 && !matches!(*c, '\t' | '\n' | '\r'))
        .collect()
}

fn all_surfaces(pdf: Vec<u8>) -> [(&'static str, String); 3] {
    let doc = PdfDocument::from_bytes(pdf).expect("open fixture");
    let o = ConversionOptions::default();
    [
        ("extract_text", doc.extract_text(0).unwrap_or_default()),
        ("to_markdown", doc.to_markdown(0, &o).unwrap_or_default()),
        ("to_html", doc.to_html(0, &o).unwrap_or_default()),
    ]
}

#[test]
fn test_no_surface_emits_a_c0_control() {
    let surfaces = all_surfaces(page_with_a_control_in_actualtext());
    // Premise: the page's real text must arrive, or "no controls" is satisfied
    // by output that lost everything.
    assert!(
        surfaces[0].1.contains("before") && surfaces[0].1.contains("after"),
        "premise: the fixture's text must extract.\nGot: {:?}",
        surfaces[0].1
    );
    for (name, text) in &surfaces {
        let bad = illegal_controls(text);
        assert!(
            bad.is_empty(),
            "{name} emitted {} C0 control character(s) {:?}. An /ActualText \
             string is taken verbatim (§14.9.4), so a producer that writes a \
             control as the replacement text puts it straight into the output; \
             C0 controls other than tab/LF/CR are not valid in XML.\n\
             Got: {text:?}",
            bad.len(),
            bad
        );
    }
}

#[test]
fn test_surfaces_agree() {
    // The report's second defect: whatever the answer, all three surfaces must
    // apply it. Markdown stripped some of them and the other two none in the
    // report's 0.3.78 measurement, which is filtering by accident rather than
    // by decision.
    let surfaces = all_surfaces(page_with_a_control_in_actualtext());
    let counts: Vec<usize> = surfaces
        .iter()
        .map(|(_, t)| illegal_controls(t).len())
        .collect();
    assert!(
        counts.iter().all(|c| *c == counts[0]),
        "the three surfaces disagree about control characters: {:?} for {:?}",
        counts,
        surfaces.iter().map(|(n, _)| *n).collect::<Vec<_>>()
    );
}

#[test]
fn test_tab_in_actualtext_survives() {
    // The counter-case, in the exact position the dropped control occupied.
    // Tab is legitimate text and the same file writes it; a filter that took
    // it too would corrupt every document rather than fix one.
    let surfaces = all_surfaces(page_with_a_tab_in_actualtext());
    assert!(
        surfaces[0].1.contains('\t'),
        "a tab written as /ActualText <FEFF0009> must survive.\nGot: {:?}",
        surfaces[0].1
    );
}

/// Dropping the control must not fuse its neighbours (an earlier report's defect).
///
/// Reports exactly this shape from the other direction: a separator
/// encoded as an unmapped control is discarded, the two words abut in page
/// space, and they fuse — `SystemFeatures`. A fix that drops control characters
/// is one step away from causing that, so the property is pinned here rather
/// than left to be discovered on a corpus.
///
/// It holds because the dropped span still occupied advance width: removing the
/// text does not remove the gap the separator rule reads. Measured
/// `"System Features"`, not `"SystemFeatures"`.
#[test]
fn test_dropping_a_control_does_not_fuse_its_neighbours() {
    let content = "BT /F1 12 Tf 1 0 0 1 60 700 Tm (System) Tj\n\
                   /Span << /ActualText <FEFF0008> >> BDC (X) Tj EMC\n\
                   (Features) Tj ET\n";
    let text = {
        let doc = PdfDocument::from_bytes(build_pdf(content)).expect("open fixture");
        doc.extract_text(0).unwrap_or_default()
    };
    assert!(
        !text.contains("SystemFeatures"),
        "the words fused across the dropped control — the defect this test guards against.\nGot: {text:?}"
    );
    assert!(
        text.contains("System") && text.contains("Features"),
        "premise: both words must extract.\nGot: {text:?}"
    );
}

#[test]
fn test_character_surface_already_agreed() {
    // Why dropping, not U+FFFD: `extract_chars` has never emitted these codes
    // (`show_text`'s should_skip guard). Pin that the two surfaces now give the
    // same answer, so a future change to one has to face the other.
    let doc = PdfDocument::from_bytes(page_with_a_control_in_actualtext()).expect("open fixture");
    let chars = doc.extract_chars(0).unwrap_or_default();
    let from_chars: String = chars.iter().map(|c| c.char).collect();
    assert!(
        illegal_controls(&from_chars).is_empty(),
        "extract_chars emitted a control: {from_chars:?}"
    );
    let from_text = doc.extract_text(0).unwrap_or_default();
    assert_eq!(
        illegal_controls(&from_chars).len(),
        illegal_controls(&from_text).len(),
        "extract_chars and extract_text must agree about control characters"
    );
}
