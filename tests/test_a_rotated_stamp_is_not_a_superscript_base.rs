//! A run on another writing axis cannot be the base of a superscript.
//!
//! On a two-column paper with a rotated identifier stamp in its margin, the
//! tail of a citation run was spliced into the middle of the *next* sentence
//! on all three surfaces, while every other extractor read the run in order.
//!
//! ## Where the cause is
//!
//! It looked like a baseline recorded several points low, and widening
//! `ROW_BAND_TOLERANCE_PT` was proposed. In fact the wrong baseline is copied
//! verbatim from the page's rotated stamp — no glyph on the page is drawn
//! there, and `extract_chars` reports the true baseline for every one. Tracing
//! `postprocess_spans` shows the span arriving from `extract_spans_raw`
//! **already carrying** the stamp's baseline: the copy is in the extractor, in
//! the superscript baseline snapper. Every gate of the snapper passes
//! *because* the candidate is the rotated stamp:
//!
//! * a 20 pt stamp clears `bfs <= sfs * 1.15` against a 10 pt body, which is
//!   what makes it a "base" at all;
//! * half of its 20 pt em admits a baseline difference a body-sized base
//!   would have rejected;
//! * its `bbox.width` is an advance along its **own vertical** baseline, and
//!   the x adjacency test reads it as a page-x extent, putting a nominal right
//!   edge a few points from a fragment that is nowhere near it on the page.
//!
//! ## The clause
//!
//! ISO 32000-1:2008 §9.4.4 (`docs/spec/pdf.md`):
//!
//! > Both the glyph's shape and its displacement (horizontal or vertical)
//! > shall be interpreted in text space.
//!
//! A run at 90° to another advances along a different page axis, so its width
//! is not an extent the other's x arithmetic may compare against. The same
//! sentence already governs `utils::row_band_then_x_axis`, which exists
//! because a rotated marginal stamp once sorted into the middle of a body
//! line. This is the same fact reaching the same conclusion one stage earlier.
//!
//! Nothing in ISO 32000-1 requires a consumer to detect superscripts at all —
//! that is our heuristic, and the clause is cited for the geometry it settles,
//! not as a rule the old behaviour broke.

use pdf_oxide::PdfDocument;

/// Every glyph 500/1000 em wide, so each run's advance is exactly
/// `chars × 0.5 × size` and the fixtures below can be placed by arithmetic
/// rather than by measurement.
fn uniform_font() -> String {
    let widths = (32u8..=126).map(|_| "500").collect::<Vec<_>>().join(" ");
    format!(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
         /Encoding /WinAnsiEncoding /FirstChar 32 /LastChar 126 /Widths [{widths}] >>"
    )
}

fn build(content: String) -> Vec<u8> {
    let content = content.into_bytes();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        uniform_font().into_bytes(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn upright(text: &str, size: f32, x: f32, y: f32) -> String {
    format!("BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
}

/// A 90° run: the text matrix rotates the writing axis, so the run advances up
/// the page and its `width` is an extent along *that* axis.
fn rotated(text: &str, size: f32, x: f32, y: f32) -> String {
    format!("BT /F1 {size} Tf 0 1 -1 0 {x} {y} Tm ({text}) Tj ET\n")
}

/// The stamp is 25 characters at 20 pt with 0.5 em glyphs, so it advances
/// 250 pt from x = 32 and its **nominal** right edge — the one the x
/// arithmetic computes, not one the page has — lands at 282.
const STAMP: &str = "STAMPSTAMPSTAMPSTAMPSTAMP";
const STAMP_X: f32 = 32.0;
const STAMP_Y: f32 = 220.0;
/// 4.0 pt beyond the stamp's nominal right edge of 282: inside the adjacency
/// window of `[-5.0, +20.0]`, which is what made the fragment look attached.
const TAIL_X: f32 = 286.0;
const LINE_Y: f32 = 229.5;
const NEXT_Y: f32 = 218.5;

fn page(with_stamp: bool) -> Vec<u8> {
    let mut c = String::new();
    if with_stamp {
        c.push_str(&rotated(STAMP, 20.0, STAMP_X, STAMP_Y));
    }
    c.push_str(&upright("PARTONE", 10.0, 108.0, LINE_Y));
    c.push_str(&upright("PARTTWO", 10.0, TAIL_X, LINE_Y));
    c.push_str(&upright("NEXTLINE", 10.0, 108.0, NEXT_Y));
    build(c)
}

/// The line of `text` that contains `needle`.
fn line_with<'a>(text: &'a str, needle: &str) -> &'a str {
    text.lines()
        .find(|l| l.contains(needle))
        .unwrap_or_else(|| panic!("{needle} is not in the output:\n{text}"))
}

/// **The control.** Without the stamp the two fragments share a line, so the
/// fixture's own geometry is sound and the assertion below is about the stamp.
#[test]
fn test_without_the_stamp_the_two_fragments_share_a_line() {
    let doc = PdfDocument::from_bytes(page(false)).expect("opens");
    let text = doc.extract_text(0).expect("extract");
    assert!(
        line_with(&text, "PARTONE").contains("PARTTWO"),
        "the fixture must put both fragments on one line before the stamp is \
         added, or this file measures nothing:\n{text}"
    );
}

/// The defect: adding a rotated stamp elsewhere on the page moves a body
/// fragment onto the stamp's baseline.
#[test]
fn test_a_rotated_stamp_does_not_move_a_body_fragment() {
    let doc = PdfDocument::from_bytes(page(true)).expect("opens");
    let text = doc.extract_text(0).expect("extract");
    assert!(
        line_with(&text, "PARTONE").contains("PARTTWO"),
        "a 90° stamp at x={STAMP_X} claimed a body fragment at x={TAIL_X} as \
         its superscript and wrote its own baseline onto it, so the fragment \
         left its line. §9.4.4 puts a glyph's displacement in text space, so \
         the stamp's width is an advance along its own vertical baseline and \
         not a page-x extent:\n{text}"
    );
}

/// And the fragment keeps the baseline the page draws it on.
#[test]
fn test_the_fragment_keeps_the_baseline_the_page_draws() {
    let doc = PdfDocument::from_bytes(page(true)).expect("opens");
    let tail = doc
        .extract_spans(0)
        .expect("spans")
        .into_iter()
        .find(|s| s.text.contains("PARTTWO"))
        .expect("the fragment is extracted");
    assert!(
        (tail.bbox.y - LINE_Y).abs() < 0.5,
        "the fragment reports y={:.2}; the page draws it at {LINE_Y} and the \
         stamp at {STAMP_Y}, and no glyph is drawn in between",
        tail.bbox.y
    );
}

/// **The guard.** The rotation test must not switch superscript detection off.
///
/// An upright 8 pt run sitting on the advance edge of an upright 20 pt run,
/// three points above its baseline, is the case the snapper exists for, and it
/// is green on both builds: 20 pt clears the size gate, 3.0 is inside the
/// 10.0 pt half-em, and the two runs share a writing axis.
#[test]
fn test_a_genuine_superscript_still_snaps_to_its_base() {
    // "BASE" is 4 characters at 20 pt with 0.5 em glyphs: 40 pt of advance
    // from x = 100, so the marker sits exactly on its edge.
    let mut c = String::new();
    c.push_str(&upright("BASE", 20.0, 100.0, 400.0));
    c.push_str(&upright("7", 8.0, 140.0, 403.0));
    let doc = PdfDocument::from_bytes(build(c)).expect("opens");
    let marker = doc
        .extract_spans(0)
        .expect("spans")
        .into_iter()
        .find(|s| s.text.trim() == "7")
        .expect("the marker is extracted as its own span");
    // The span reports where the marker is drawn (§9.4.4); the snap decides
    // the line it reads on, so the marker reads on its base's line.
    assert!(
        (marker.bbox.y - 403.0).abs() < 0.5,
        "the marker is reported where it is drawn: y={:.2}, drawn at 403.0",
        marker.bbox.y
    );
    let text = doc.extract_text(0).expect("text");
    assert_eq!(
        text.trim().lines().count(),
        1,
        "a genuine superscript must still read on its base's line; if it does not, \
         the writing-axis gate has switched the snap off rather than narrowing it: {text:?}"
    );
}
