//! A raised marker at the start of a line belongs to that line.
//!
//! ISO 32000-1:2008 §9.4.4 puts a glyph's position in text space; nothing in
//! the format says which neighbour a superscript belongs to, so the binding is
//! a geometric judgement. The one the reporter states for an affiliation block
//! is: **a raised marker at the start of a run binds forward, not backward —
//! its x is at the left edge of the following block, not the right edge of the
//! preceding one.**
//!
//! Reported on `PMC7493668/source.pdf`, where the numeral that should lead the
//! next affiliation is emitted at the end of the previous one:
//!
//! ```text
//! …Baltimore, MD, United States, 1
//! ```
//!
//! The fixture is the issue's own synthetic: three affiliation lines, each led
//! by a raised numeral, the whole block left-aligned.

use pdf_oxide::PdfDocument;

/// A page of `lines`, each drawn as a raised numeral followed by body text at
/// a common left margin.
///
/// The numeral is set at 6 pt and raised 3 pt by `Ts`; the body is 10 pt. Each
/// line sits 14 pt below the last, so the numerals cannot be confused with a
/// superscript of the line above by vertical distance alone.
fn affiliation_block(bodies: [&str; 3]) -> Vec<u8> {
    let mut ops = String::from("BT /F1 10 Tf\n");
    for (i, body) in bodies.iter().enumerate() {
        let y = 700.0 - (i as f32) * 14.0;
        let n = i + 1;
        // The raised numeral, then the body on the same baseline.
        ops.push_str(&format!(
            "1 0 0 1 72 {y} Tm /F1 6 Tf 3 Ts ({n}) Tj 0 Ts /F1 10 Tf ( {body}) Tj\n"
        ));
    }
    ops.push_str("ET\n");
    let content = ops.into_bytes();

    let mut pdf: Vec<u8> = Vec::new();
    let last = 5usize;
    let mut off = vec![0usize; last + 1];
    let obj = |pdf: &mut Vec<u8>, off: &mut Vec<usize>, id: usize, body: &str| {
        off[id] = pdf.len();
        pdf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    };
    pdf.extend_from_slice(b"%PDF-1.7\n");
    obj(&mut pdf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut pdf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut pdf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>",
    );
    off[4] = pdf.len();
    pdf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    pdf.extend_from_slice(&content);
    pdf.extend_from_slice(b"endstream\nendobj\n");
    obj(
        &mut pdf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \r\n", last + 1).as_bytes());
    for id in 1..=last {
        pdf.extend_from_slice(format!("{:010} 00000 n \r\n", off[id]).as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", last + 1)
            .as_bytes(),
    );
    pdf
}

fn page_text(bodies: [&str; 3]) -> String {
    let doc = PdfDocument::from_bytes(affiliation_block(bodies)).expect("synthetic PDF parses");
    doc.extract_text(0).expect("text extracts")
}

/// Long bodies: each line runs well past the next line's leading marker.
const LONG: [&str; 3] = ["Affiliation Alpha", "Affiliation Beta", "Affiliation Gamma"];
/// Short bodies: every line ends near the left margin, so the previous line's
/// advance edge falls within a quarter-em of the next line's marker — which is
/// the geometry `merge_sub_superscript_spans` actually gates on.
const SHORT: [&str; 3] = ["Aa", "Bb", "Cc"];

#[test]
fn test_fixture_emits_all_three_affiliations() {
    // Premise: without this the assertions below could pass on empty output.
    let t = page_text(LONG);
    for body in ["Alpha", "Beta", "Gamma"] {
        assert!(t.contains(body), "fixture lost {body}; got {t:?}");
    }
}

#[test]
fn test_each_marker_leads_its_own_affiliation() {
    let t = page_text(LONG);
    for (n, body) in [(1, "Alpha"), (2, "Beta"), (3, "Gamma")] {
        let lead = format!("{n} Affiliation {body}");
        assert!(t.contains(&lead), "marker {n} should lead its own line as {lead:?}; got {t:?}");
    }
}

#[test]
fn test_no_marker_trails_the_previous_affiliation() {
    // The reported failure shape: the numeral emitted at the END of the
    // preceding affiliation ("…United States, 1"). Asserted separately from
    // the positive case because a fix that duplicated the marker — leading its
    // own line *and* trailing the previous one — would satisfy that one alone.
    let t = page_text(LONG);
    for (n, prev) in [(2, "Alpha"), (3, "Beta")] {
        let trailing = format!("{prev} {n}");
        assert!(
            !t.contains(&trailing),
            "marker {n} trails the previous affiliation as {trailing:?}; got {t:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// The geometry the backward base search actually gates on.
//
// `merge_sub_superscript_spans` accepts a base only when the marker sits within
// `[-0.1, +0.25]` em of that base's advance edge. A left-aligned block of long
// lines never meets that test, which is why the issue's own synthetic passes.
// Short lines do meet it: each one ends near the left margin, putting the
// previous line's advance edge right where the next line's marker begins.
// ---------------------------------------------------------------------------

#[test]
fn test_marker_after_a_short_line_still_leads_its_own_affiliation() {
    let t = page_text(SHORT);
    for (n, body) in [(1, "Aa"), (2, "Bb"), (3, "Cc")] {
        let lead = format!("{n} {body}");
        assert!(t.contains(&lead), "marker {n} should lead its own line as {lead:?}; got {t:?}");
    }
}

#[test]
fn test_marker_after_a_short_line_does_not_trail_the_previous_one() {
    let t = page_text(SHORT);
    for (n, prev) in [(2, "Aa"), (3, "Bb")] {
        let trailing = format!("{prev} {n}");
        assert!(
            !t.contains(&trailing),
            "marker {n} trails the previous affiliation as {trailing:?}; got {t:?}"
        );
    }
}
